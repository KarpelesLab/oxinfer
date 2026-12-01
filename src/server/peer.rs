//! Peers ([`super::ServerOptions::peers`]): other oxinfer servers this one sends requests to, so
//! that clients talk to one endpoint and get every machine's models and capacity (docs/cluster.md).
//!
//! Each peer is an ordinary `oxinfer serve` with an API key. This server polls its `GET
//! /v1/cluster` (its models with the requests they are running, its free memory), lists the union
//! of the models, and for each model request picks where it runs: the only machine that lists the
//! model, else the machine that holds the conversation ([`Peers::plan`]), else the least loaded
//! one. A request for a peer is forwarded as it came (plain HTTP/1.1 over TCP, the shared key in
//! `Authorization`), its response passed through as it arrives, server-sent events included. A
//! forwarded request carries [`FORWARDED`] and is never forwarded again, so two servers may name
//! each other.

use super::cluster::{Cluster, link::Link, place};
use super::tls_client::{self, Https, Known, Scheme, Target};
use super::{Api, ApiError, ApiRequest, ApiResponse, Kind, Output, activity, learn};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Shutdown, TcpStream, ToSocketAddrs};
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, RwLock, Weak};
use std::time::{Duration, Instant};

/// The header of a request another oxinfer server forwarded (its value: that server's name for
/// the request, which `POST /v1/cluster/cancel` takes).
pub(crate) const FORWARDED: &str = "X-Oxinfer-Forwarded";

/// What ends the name of a request forwarded for a user key ([`super::keys::Role::User`]): the
/// server that takes it gives it a user key's rights, whatever key or link it came with. It
/// rides in the name, which every release passes on and gives back to cancel, so that a server
/// that does not know of keys still takes the request (and does not hold it to the user key's
/// limits: docs/cluster.md).
const FOR_USER: &str = "/user";

/// Whether a forwarded request's name says it was taken with a user key.
pub(crate) fn for_user(name: &str) -> bool {
    name.ends_with(FOR_USER)
}

/// The server a forwarded request's name is from (`Peers::me`: the name is that, a dash and
/// the server's number for the request).
fn sender_of(name: &str) -> &str {
    let name = name.strip_suffix(FOR_USER).unwrap_or(name);
    name.rsplit_once('-').map_or(name, |(server, _)| server)
}

/// The longest a connection to a peer may take to open.
const CONNECT: Duration = Duration::from_secs(2);
/// The longest a peer may take to answer `GET /v1/cluster`, and to take a request's bytes.
const ANSWER: Duration = Duration::from_secs(3);
/// How often a peer is asked for its state: a static peer always, a cluster member while
/// something is in motion ([`Peer::pace`]: an idle cluster settles to a slower heartbeat).
pub(crate) const POLL: Duration = Duration::from_secs(2);
/// The longest [`Peers::refresh`] waits for the polls it asked for.
const REFRESH: Duration = Duration::from_secs(30);
/// A peer that has not answered for this long has the requests forwarded to it ended.
const STALLED: Duration = Duration::from_secs(30);
/// Connections to a peer kept open after a forwarded request, and for how long: a request sent
/// within that time of another's end takes one of them, and does not wait for the peer to
/// accept a connection (its listener looks for new ones every 25 ms). Not for longer: a peer
/// that is being stopped waits for its open connections.
const IDLE_MAX: usize = 4;
const IDLE_FOR: Duration = Duration::from_secs(2);
/// The same for a cluster member's links, whose listener does not wait for idle connections.
const IDLE_FOR_MEMBER: Duration = Duration::from_secs(30);
/// Conversations remembered ([`Routes`]).
const MEMORY: usize = 8192;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// A connection to a peer: plain TCP or TLS to a static peer, the cluster's authenticated link
/// to a member.
pub(crate) enum Wire {
    Plain(TcpStream),
    /// HTTPS to a server's HTTP port ([`super::tls_client`]).
    Https(Box<Https>),
    Tls(Box<Link>),
}

impl Wire {
    /// The socket underneath (timeouts, and ending the connection from another thread).
    pub fn tcp(&self) -> &TcpStream {
        match self {
            Wire::Plain(s) => s,
            Wire::Https(s) => s.tcp(),
            Wire::Tls(l) => l.tcp(),
        }
    }
}

impl Read for Wire {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Wire::Plain(s) => s.read(buf),
            Wire::Https(s) => s.read(buf),
            Wire::Tls(l) => l.read(buf),
        }
    }
}

impl Write for Wire {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self {
            Wire::Plain(s) => s.write(buf),
            Wire::Https(s) => s.write(buf),
            Wire::Tls(l) => l.write(buf),
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            Wire::Plain(s) => s.flush(),
            Wire::Https(s) => s.flush(),
            Wire::Tls(l) => l.flush(),
        }
    }
}

/// How a peer is reached.
pub(crate) enum Via {
    /// `--peer [https://]HOST:PORT`: HTTP or HTTPS ([`connect_target`]) with the peer's API key.
    Static(Target, Known),
    /// A member of the cluster (the peer's `addr` is its node id): the cluster's links.
    Member(Weak<Cluster>),
}

/// One peer of [`super::ServerOptions::peers`]: `[https://]ADDR[,key=KEY][,fingerprint=SHA256]`.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct PeerSpec {
    /// `HOST:PORT` of the peer's listener (without the `http://` or `https://` given in front).
    pub addr: String,
    /// The peer's API key (default: this server's own [`super::ServerOptions::api_key`]).
    pub key: Option<String>,
    /// How its port is spoken to: `https://` in front for TLS, `http://` for plain HTTP;
    /// neither: plain HTTP to a local address, TLS to any other ([`Scheme::Auto`]).
    pub scheme: Scheme,
    /// The SHA-256 its certificate (or its public key) must have (`fingerprint=`): what the
    /// peer printed at start. Without it a certificate no public authority vouches for is
    /// trusted on first use ([`super::tls_client`]).
    pub fingerprint: Option<[u8; 32]>,
}

impl PeerSpec {
    /// Parses `[http://|https://]ADDR[,key=KEY][,fingerprint=SHA256]`.
    pub fn parse(s: &str) -> anyhow::Result<Self> {
        let mut items = s.split(',').map(str::trim);
        let mut target = Target::parse(items.next().unwrap_or_default())
            .map_err(|_| anyhow::anyhow!("peer {s:?}: expected [https://]HOST:PORT[,key=KEY][,fingerprint=SHA256]"))?;
        let mut key = None;
        for item in items.filter(|i| !i.is_empty()) {
            match item.split_once('=') {
                Some(("key", v)) if !v.is_empty() => key = Some(v.to_string()),
                Some(("fingerprint", v)) => target.set_pin(v)?,
                _ => anyhow::bail!("peer {s:?}: unknown option {item:?} (key=KEY, fingerprint=SHA256)"),
            }
        }
        Ok(Self {
            addr: target.addr,
            key,
            scheme: target.scheme,
            fingerprint: target.pin,
        })
    }

    /// From a configuration file entry: a spec string, or `{"addr": ..., "key": ...,
    /// "fingerprint": ...}`.
    pub fn from_json(v: &Value) -> anyhow::Result<Self> {
        if let Some(s) = v.as_str() {
            return Self::parse(s);
        }
        let o = v
            .as_object()
            .ok_or_else(|| anyhow::anyhow!("peer: expected a string or an object"))?;
        let addr = o
            .get("addr")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow::anyhow!("peer: no \"addr\""))?;
        let mut p = Self::parse(addr)?;
        for (k, v) in o {
            match (k.as_str(), v.as_str()) {
                ("addr", _) => {}
                ("key", Some(key)) if !key.is_empty() => p.key = Some(key.to_string()),
                ("fingerprint", Some(f)) => {
                    let mut t = p.target();
                    t.set_pin(f)?;
                    (p.scheme, p.fingerprint) = (t.scheme, t.pin);
                }
                _ => anyhow::bail!("peer: unknown key {k:?} (addr, key, fingerprint)"),
            }
        }
        Ok(p)
    }

    /// Where the peer is, and how it is spoken to.
    pub fn target(&self) -> Target {
        let mut t = Target::default();
        (t.addr, t.scheme, t.pin) = (self.addr.clone(), self.scheme, self.fingerprint);
        t
    }
}

/// A model of a peer, from its `GET /v1/cluster`.
#[derive(Clone, Debug)]
struct PeerModel {
    id: String,
    loaded: bool,
    /// Requests it is running or has waiting.
    requests: usize,
    /// Those of them that are not this server's (when it was asked), for a peer that does not
    /// say whose its requests are ([`PeerModel::others`]): its count less the requests this
    /// server had there when the answer came, two figures of two moments.
    others: usize,
    /// Conversations it runs at once.
    parallel: usize,
    profiles: Vec<String>,
    /// Its `/v1/models` entry.
    entry: Value,
}

impl PeerModel {
    /// The requests it had, when it last said, that server `me` (this one) did not send it.
    ///
    /// By what the peer says of whose they are (`forwarded`, by server): one answer, of one
    /// moment. This server's own requests there are counted here, as they are sent and as they
    /// end (`Peer::inflight`); taking that count off the peer's total instead is wrong
    /// whenever the two disagree, and they do each time a request ends here before the peer
    /// has dropped it (a cancel, a client that left: the peer stops at its next step), or
    /// before the peer's answer of a moment earlier arrives: the peer then seemed to run one
    /// request of somebody else's until its next answer, and a model that runs one request at
    /// a time seemed busy there. A peer of a release that does not say: as before.
    fn others(&self, me: &str) -> usize {
        match self.entry.get("forwarded").and_then(Value::as_object) {
            Some(by) => {
                let mine = by.get(me).and_then(Value::as_u64).unwrap_or(0) as usize;
                self.requests.saturating_sub(mine)
            }
            None => self.others,
        }
    }
}

/// What a peer last said of itself.
#[derive(Clone, Debug, Default)]
struct Info {
    version: String,
    models: Vec<PeerModel>,
    auto_models: bool,
    /// Memory it can still give to models, and its budget for them.
    free: Option<u64>,
    budget: Option<u64>,
    /// A member that sends its own state with its polls and takes this server's with ours
    /// (`node.push`): it need not be asked every two seconds to be current.
    pushes: bool,
    /// It said something is in motion on it (`node.moving`): a request, a load, a download, a
    /// split, an update.
    moving: bool,
    /// Which of its states this is (`node.seq`: its start, a count): an older one that arrives
    /// after a newer one is dropped.
    seq: Option<(u64, u64)>,
    /// All it said (a cluster member's advertisement: docs/cluster.md).
    raw: Value,
}

#[derive(Debug, Default)]
struct State {
    info: Option<Info>,
    /// Usable: it answered its last poll, with the key, and refuses requests without one.
    up: bool,
    /// Why it is not usable (one line; logged once per change).
    error: Option<String>,
    /// When it last answered, and since when it does not.
    seen: Option<Instant>,
    silent_since: Option<Instant>,
    /// Checked to refuse requests without a key (again after each outage).
    key_checked: bool,
    /// When it last went from answering to not answering or back (None: not polled yet).
    changed: Option<Instant>,
}

/// What paces a peer's polls. Its worker thread waits here for the next one; `want`, `begun`
/// and `done` count the polls asked for now ([`Peer::kick`]), so that who asks can wait for the
/// answer ([`Peer::wait`]).
struct Pace {
    want: u64,
    begun: u64,
    done: u64,
    /// The worker thread exists.
    running: bool,
    /// The peer left (its worker ends until it is back), or is no more.
    gone: bool,
    stop: bool,
    /// The interval after the last poll, and when the next one is due.
    every: Duration,
    due: Option<Instant>,
    polls: u64,
    /// The thread that made the last poll.
    thread: Option<std::thread::ThreadId>,
}

struct Beat {
    st: Mutex<Pace>,
    cv: Condvar,
}

/// Counts of the peers' background work (`cluster.traffic` of `GET /v1/cluster`).
#[derive(Default)]
pub(crate) struct Tally {
    /// Poll threads started: one per peer, for as long as the peer is there.
    pub workers: AtomicU64,
    pub polls: AtomicU64,
    /// Polls made at once to tell the members of a change here.
    pub pushes: AtomicU64,
    /// Polls made at once because a decision needed a member's state now.
    pub on_demand: AtomicU64,
}

pub(crate) struct Peer {
    pub addr: String,
    key: String,
    via: Via,
    /// A member that left the cluster: never chosen, kept so that the others keep their place.
    gone: AtomicBool,
    st: Mutex<State>,
    /// Requests forwarded to it and not finished, by model.
    inflight: Mutex<HashMap<String, usize>>,
    /// Their connections, to end them when the peer is gone.
    conns: Mutex<HashMap<u64, TcpStream>>,
    /// Connections whose last response was read to its end, with when.
    idle: Mutex<Vec<(Wire, Instant)>>,
    forwarded: AtomicU64,
    beat: Arc<Beat>,
    tally: Arc<Tally>,
    log: bool,
}

impl Drop for Peer {
    fn drop(&mut self) {
        lock(&self.beat.st).stop = true;
        self.beat.cv.notify_all();
    }
}

/// A machine a request may run on, as [`Peers::plan`] ranks it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Cand {
    /// The machine is draining (see [`Standing::draining`]).
    pub draining: bool,
    /// The model does not fit in the machine's memory budget (it would have to be loaded).
    pub never: bool,
    /// 0: loaded with a free session, 1: to load, 2: loaded, the request would wait.
    pub class: u8,
    /// To load, and it does not fit in the memory free now (idle models would be unloaded).
    pub no_room: bool,
    /// To load, and its files are not on the machine's disk.
    pub no_files: bool,
    /// To load: the machine's place in the placement's order
    /// ([`super::cluster::place::rank`]: the time to be ready and the speed expected there for
    /// this model); 0 for all when there is nothing to choose between.
    pub pref: u16,
    pub version: [u64; 4],
    /// 0: a GPU backend, 1: the CPU.
    pub device: u8,
    pub requests: usize,
    /// How far the machine is, by its link's round trip (0: here).
    pub far: u8,
    /// 0: this machine, `i + 1`: peer `i`.
    pub at: usize,
}

/// What the placement is told of a listed model: its source, kind and options.
type About = (String, Option<String>, Vec<(String, String)>);

/// A machine a model listed on request may go to ([`Peers::plan_auto`]): does not fit the
/// budget, no room now, no files, version, device, free memory, far, machine.
type AutoCand = (bool, bool, bool, [u64; 4], u8, u64, u8, usize);

/// Orders the machines a request may run on (see [`Peers::plan`]): among those that would load
/// the model, the placement's order ([`Cand::pref`]) decides before the rest.
fn rank(cands: &mut Vec<Cand>) {
    cands.sort_by_key(|c| {
        (
            c.draining,
            c.never,
            c.class,
            c.pref,
            c.no_room,
            c.no_files,
            std::cmp::Reverse(c.version),
            c.device,
            c.requests,
            c.far,
            c.at,
        )
    });
    // Left out when another machine can take the request: one that is draining, one whose
    // memory the model does not fit in.
    for skip in [|c: &Cand| c.draining, |c: &Cand| c.never] {
        if cands.iter().any(|c| !skip(c)) {
            cands.retain(|c| !skip(c));
        }
    }
}

/// A version as numbers to compare (`0.0.24` and `v0.0.24-rc1` alike: the first four runs of
/// digits).
pub(crate) fn version_fields(v: &str) -> [u64; 4] {
    let mut out = [0u64; 4];
    let parts = v.split(|c: char| !c.is_ascii_digit()).filter(|p| !p.is_empty());
    for (o, part) in out.iter_mut().zip(parts) {
        *o = part.parse().unwrap_or(u64::MAX);
    }
    out
}

/// What the planner knows of a peer beside its models.
pub(crate) struct Standing {
    /// About to restart into a newer version: used only when no other machine can take the
    /// request.
    pub draining: bool,
    /// The memory it holds that it cannot unload now, and the most its models may hold
    /// (`memory.held`, `memory.limit` of its state; None: it does not say).
    pub held: Option<u64>,
    pub limit: Option<u64>,
    pub version: [u64; 4],
    pub device: u8,
    pub far: u8,
    pub free: Option<u64>,
    pub budget: Option<u64>,
}

/// Where conversations ran last: a key of the conversation ([`conversation_key`]) to its machine
/// (0: this one, `i + 1`: peer `i`).
#[derive(Default)]
struct Routes {
    last: HashMap<u64, (usize, u64)>,
    /// Requests of each conversation in flight.
    inflight: HashMap<u64, usize>,
    tick: u64,
}

pub(crate) struct Peers {
    /// Only ever appended to: a machine keeps its index (`i + 1` in a [`Plan`]).
    list: RwLock<Vec<Arc<Peer>>>,
    routes: Mutex<Routes>,
    /// Requests of each model the plans sent to this machine and that are not finished.
    local: Mutex<HashMap<String, usize>>,
    /// Held while a request's machine is chosen and counted.
    planning: Mutex<()>,
    next_conn: AtomicU64,
    /// This server's name in the names it gives the requests it forwards ([`FORWARDED`]): its
    /// address and when it started.
    me: String,
    log: bool,
    pub(crate) tally: Arc<Tally>,
}

/// Where a request may run, in the order to try.
pub(crate) struct Plan {
    /// 0: this machine, `i + 1`: peer `i`.
    pub order: Vec<usize>,
    /// The model's id without its profile.
    pub model: String,
    key: Option<u64>,
    /// The model is listed nowhere and may be listed on request: a machine that cannot take it
    /// (no memory, no disk, cannot fetch it) passes it on.
    pub auto: bool,
    /// The request is a user key's: it goes only where the model is downloaded, and is
    /// forwarded as such.
    pub user: bool,
    /// The request counted on the first machine of `order` from the moment it was chosen, so
    /// that requests arriving together do not all see it idle.
    first: std::cell::RefCell<Option<KeyGuard>>,
}

/// Counts a request on its machine, and its conversation's request in flight, until dropped.
pub(crate) struct KeyGuard {
    peers: Arc<Peers>,
    key: Option<u64>,
    at: usize,
    model: String,
}

impl Drop for KeyGuard {
    fn drop(&mut self) {
        self.peers.counts(self.at, |f| {
            if let Some(n) = f.get_mut(&self.model) {
                *n -= 1;
                if *n == 0 {
                    f.remove(&self.model);
                }
            }
        });
        if let Some(k) = self.key {
            let mut r = lock(&self.peers.routes);
            if let Some(n) = r.inflight.get_mut(&k) {
                *n -= 1;
                if *n == 0 {
                    r.inflight.remove(&k);
                }
            }
        }
    }
}

/// A request forwarded to a peer, until its response is done.
struct Flight {
    peer: Arc<Peer>,
    conn: u64,
    /// The request's name on the peer.
    name: String,
    /// The connection the request went out on.
    stream: Option<TcpStream>,
    /// The response was read to its end: the connection stays open for the next request.
    done: bool,
    /// The peer may be running the request: told to stop it when the response is not read to
    /// its end.
    tell: bool,
}

impl Drop for Flight {
    fn drop(&mut self) {
        if !self.done {
            // (Every clone of the socket: the peer sees the connection end.)
            if let Some(s) = &self.stream {
                let _ = s.shutdown(Shutdown::Both);
            }
            // A response that is not streamed is not written until it is done: the peer would
            // not see the connection end before. Told, it stops at once.
            if self.tell {
                let (peer, name) = (self.peer.clone(), std::mem::take(&mut self.name));
                let _ = std::thread::Builder::new()
                    .name("oxinfer-peer-cancel".into())
                    .spawn(move || peer.cancel(&name));
            }
        }
        lock(&self.peer.conns).remove(&self.conn);
    }
}

// ---- a small HTTP/1.1 client ------------------------------------------------------------------

fn io_err(msg: impl Into<String>) -> std::io::Error {
    std::io::Error::other(msg.into())
}

fn connect(addr: &str) -> std::io::Result<TcpStream> {
    let mut last = io_err(format!("{addr} resolves to nothing"));
    for a in addr.to_socket_addrs()? {
        match TcpStream::connect_timeout(&a, CONNECT) {
            Ok(s) => {
                s.set_nodelay(true)?;
                s.set_write_timeout(Some(ANSWER))?;
                return Ok(s);
            }
            Err(e) => last = e,
        }
    }
    Err(last)
}

enum Framing {
    Length(usize),
    Chunked { left: usize },
    Close,
    Done,
}

/// A response whose head was read.
struct Reply {
    status: u16,
    content_type: String,
    r: BufReader<Wire>,
    framing: Framing,
    /// The peer closes the connection after this response.
    close: bool,
}

fn read_line(r: &mut BufReader<Wire>) -> std::io::Result<String> {
    let mut line = Vec::new();
    r.by_ref().take(16 << 10).read_until(b'\n', &mut line)?;
    if !line.ends_with(b"\n") {
        return Err(io_err("the connection ended in a header"));
    }
    Ok(String::from_utf8_lossy(&line).trim_end().to_string())
}

/// Sends a request and reads the response's head.
fn request(mut s: Wire, method: &str, target: &str, headers: &[(&str, &str)], body: &[u8]) -> std::io::Result<Reply> {
    let mut head = format!("{method} {target} HTTP/1.1\r\nContent-Length: {}\r\n", body.len());
    for (k, v) in headers {
        // (Header values come from this server's options and the client's request line.)
        if !v.contains(['\r', '\n']) {
            head.push_str(&format!("{k}: {v}\r\n"));
        }
    }
    head.push_str("\r\n");
    // (One write: the request leaves in one go.)
    let mut out = head.into_bytes();
    out.extend_from_slice(body);
    s.write_all(&out)?;
    let mut r = BufReader::with_capacity(64 << 10, s);
    let status_line = read_line(&mut r)?;
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|c| c.parse().ok())
        .ok_or_else(|| io_err(format!("not an HTTP response: {status_line:?}")))?;
    let (mut content_type, mut framing, mut close) = (String::new(), Framing::Close, false);
    for _ in 0..200 {
        let line = read_line(&mut r)?;
        if line.is_empty() {
            return Ok(Reply {
                status,
                content_type,
                r,
                framing,
                close,
            });
        }
        let Some((k, v)) = line.split_once(':') else { continue };
        let v = v.trim();
        match k.to_ascii_lowercase().as_str() {
            "content-type" => content_type = v.to_string(),
            "content-length" => {
                if let (Framing::Close, Ok(n)) = (&framing, v.parse()) {
                    framing = Framing::Length(n);
                }
            }
            "transfer-encoding" if v.to_ascii_lowercase().contains("chunked") => framing = Framing::Chunked { left: 0 },
            "connection" if v.eq_ignore_ascii_case("close") => close = true,
            _ => {}
        }
    }
    Err(io_err("too many response headers"))
}

impl Reply {
    /// Appends the body bytes that have arrived (waiting for some); false at the body's end.
    fn read(&mut self, out: &mut Vec<u8>) -> std::io::Result<bool> {
        loop {
            let left = match &mut self.framing {
                Framing::Done => return Ok(false),
                Framing::Length(0) => {
                    self.framing = Framing::Done;
                    return Ok(false);
                }
                Framing::Length(n) => n,
                Framing::Close => {
                    let buf = self.r.fill_buf()?;
                    if buf.is_empty() {
                        self.framing = Framing::Done;
                        return Ok(false);
                    }
                    let n = buf.len();
                    out.extend_from_slice(buf);
                    self.r.consume(n);
                    return Ok(true);
                }
                Framing::Chunked { left } if *left == 0 => {
                    let line = read_line(&mut self.r)?;
                    let size = line.split(';').next().unwrap_or_default().trim();
                    let n = usize::from_str_radix(size, 16).map_err(|_| io_err(format!("bad chunk size {line:?}")))?;
                    if n == 0 {
                        // The trailers, to the empty line.
                        while !read_line(&mut self.r)?.is_empty() {}
                        self.framing = Framing::Done;
                        return Ok(false);
                    }
                    *left = n;
                    continue;
                }
                Framing::Chunked { left } => left,
            };
            let buf = self.r.fill_buf()?;
            if buf.is_empty() {
                return Err(io_err("the peer closed the connection in the middle of its response"));
            }
            let n = buf.len().min(*left);
            out.extend_from_slice(&buf[..n]);
            self.r.consume(n);
            *left -= n;
            if matches!(self.framing, Framing::Chunked { left: 0 }) {
                let mut crlf = [0u8; 2];
                self.r.read_exact(&mut crlf)?;
            }
            return Ok(true);
        }
    }

    /// The connection, when the response was read to its end and the peer keeps it open.
    fn into_idle(self) -> Option<Wire> {
        (matches!(self.framing, Framing::Done) && !self.close && self.r.buffer().is_empty()).then(|| self.r.into_inner())
    }

    fn read_all(&mut self, cap: usize) -> std::io::Result<Vec<u8>> {
        let mut out = Vec::new();
        while self.read(&mut out)? {
            if out.len() > cap {
                return Err(io_err("the peer's response is too large"));
            }
        }
        Ok(out)
    }
}

/// One request on `w` and its whole response (at most `cap` bytes), answered within `timeout`.
pub(crate) fn call(
    w: Wire,
    method: &str,
    target: &str,
    body: &[u8],
    timeout: Duration,
    cap: usize,
) -> std::io::Result<(u16, Vec<u8>, Option<Wire>)> {
    w.tcp().set_read_timeout(Some(timeout))?;
    let headers: &[(&str, &str)] = if body.is_empty() {
        &[]
    } else {
        &[("Content-Type", "application/json")]
    };
    let mut r = request(w, method, target, headers, body)?;
    let body = r.read_all(cap)?;
    Ok((r.status, body, r.into_idle()))
}

/// One request to a server's HTTP listener, with its API key when it has one.
pub(crate) fn call_with_key(
    w: Wire,
    method: &str,
    target: &str,
    key: Option<&str>,
    body: &[u8],
    host: &str,
) -> std::io::Result<(u16, Vec<u8>)> {
    w.tcp().set_read_timeout(Some(Duration::from_secs(30)))?;
    let auth = key.map(|k| format!("Bearer {k}"));
    let mut headers = vec![("Host", host), ("Content-Type", "application/json"), ("Connection", "close")];
    if let Some(a) = &auth {
        headers.push(("Authorization", a));
    }
    let mut r = request(w, method, target, &headers, body)?;
    let body = r.read_all(16 << 20)?;
    Ok((r.status, body))
}

/// A plain TCP connection to `addr` (`HOST:PORT`).
pub(crate) fn connect_plain(addr: &str) -> std::io::Result<Wire> {
    connect(addr).map(Wire::Plain)
}

/// What the servers named without a scheme said of themselves, by address: true when one
/// serves HTTPS (asked once per process, and again after a failure to connect).
fn said_https() -> &'static Mutex<HashMap<String, bool>> {
    static MAP: std::sync::OnceLock<Mutex<HashMap<String, bool>>> = std::sync::OnceLock::new();
    MAP.get_or_init(Default::default)
}

/// A connection to a server's HTTP port, as `target` says: `http://` plain, `https://` TLS
/// with the certificate verified, pinned or trusted on first use ([`tls_client::connect`]).
/// Without a scheme: plain HTTP to a loopback or local-network address (which a server serves
/// it to), TLS to any other.
pub(crate) fn connect_target(target: &Target, known: &Known) -> std::io::Result<Wire> {
    let local = target
        .addr
        .to_socket_addrs()
        .ok()
        .and_then(|mut a| a.next())
        .is_none_or(|a| super::tls::is_local(a.ip()));
    connect_as(target, known, local)
}

/// [`connect_target`], `local` saying whether the address is a local one. A server that is not
/// local and has no scheme is first asked, in plain HTTP, what a joining node asks (`GET
/// /v1/cluster/hello`, answered to everyone): one that says it serves TLS is spoken to over
/// TLS from then on; one that does not say so is an oxinfer from before HTTPS (or one started
/// with `--no-tls`) and is spoken to in plain HTTP, which is said once. A server whose
/// certificate was recorded before is never spoken to in plain HTTP.
pub(crate) fn connect_as(target: &Target, known: &Known, local: bool) -> std::io::Result<Wire> {
    let addr = target.addr.as_str();
    let https = || tls_client::connect(target, known, &|| connect(addr)).map(|s| Wire::Https(Box::new(s)));
    match target.scheme {
        Scheme::Http => connect_plain(addr),
        Scheme::Https => https(),
        Scheme::Auto if local => connect_plain(addr),
        Scheme::Auto if known.get(addr).is_some() => https(),
        Scheme::Auto => {
            let said = lock(said_https()).get(addr).copied();
            let tls = match said {
                Some(t) => t,
                None => {
                    let hello = call(connect_plain(addr)?, "GET", "/v1/cluster/hello", &[], ANSWER, 1 << 16)?;
                    let tls = hello.0 == 200 && serde_json::from_slice::<Value>(&hello.1).is_ok_and(|v| v["tls"] == true);
                    lock(said_https()).insert(addr.to_string(), tls);
                    if !tls {
                        eprintln!(
                            "[{addr} does not say it serves HTTPS (an oxinfer from before it, or --no-tls): plain HTTP is used, \
                             which anyone on the way can read. Name it https://{addr} to refuse that]"
                        );
                    }
                    tls
                }
            };
            let w = if tls { https() } else { connect_plain(addr) };
            if w.is_err() {
                // (Asked again next time: the server there may have been replaced.)
                lock(said_https()).remove(addr);
            }
            w
        }
    }
}

// ---- the peers' state ------------------------------------------------------------------------

impl Peer {
    fn new(addr: &str, key: String, via: Via, tally: &Arc<Tally>, log: bool) -> Arc<Peer> {
        Arc::new(Peer {
            addr: addr.to_string(),
            key,
            via,
            gone: AtomicBool::new(false),
            st: Mutex::new(State::default()),
            inflight: Mutex::new(HashMap::new()),
            conns: Mutex::new(HashMap::new()),
            idle: Mutex::new(Vec::new()),
            forwarded: AtomicU64::new(0),
            beat: Arc::new(Beat {
                st: Mutex::new(Pace {
                    want: 0,
                    begun: 0,
                    done: 0,
                    running: false,
                    gone: false,
                    stop: false,
                    every: POLL,
                    due: None,
                    polls: 0,
                    thread: None,
                }),
                cv: Condvar::new(),
            }),
            tally: tally.clone(),
            log,
        })
    }

    /// Starts the peer's poll thread when it has none: one thread for as long as the peer is
    /// there, which polls it and then again at the pace of [`Peer::pace`], or when asked
    /// ([`Peer::kick`]). It ends when the peer leaves or the server is dropped.
    ///
    /// A static peer is polled at once. A member a moment later (a fast interval, a quarter of
    /// a second at most): it is often met by a connection of its own, on which its first poll
    /// of this server is about to arrive, and which this server's poll would otherwise race.
    fn work(self: &Arc<Self>) {
        let mut p = lock(&self.beat.st);
        if p.running || p.stop || p.gone {
            return;
        }
        let first = self
            .member()
            .map_or(Duration::ZERO, |c| c.timing.poll.min(Duration::from_millis(250)));
        let (beat, peer, tally) = (self.beat.clone(), Arc::downgrade(self), self.tally.clone());
        p.running = std::thread::Builder::new()
            .name("oxinfer-peer-poll".into())
            .spawn(move || Self::worker(beat, peer, tally, first))
            .is_ok();
        if p.running {
            self.tally.workers.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn worker(beat: Arc<Beat>, peer: Weak<Peer>, tally: Arc<Tally>, first: Duration) {
        let mut due = Instant::now() + first;
        let mut every = POLL;
        loop {
            let goal = {
                let mut p = lock(&beat.st);
                loop {
                    if p.stop || p.gone {
                        (p.running, p.done) = (false, p.want);
                        beat.cv.notify_all();
                        return;
                    }
                    let now = Instant::now();
                    if p.want > p.begun || now >= due {
                        break;
                    }
                    p = beat.cv.wait_timeout(p, due - now).unwrap_or_else(|e| e.into_inner()).0;
                }
                p.begun = p.want;
                p.want
            };
            // (Not held while it waits: an idle peer does not keep a dropped server's state.)
            let Some(x) = peer.upgrade() else {
                lock(&beat.st).running = false;
                return;
            };
            x.prune();
            let (change, flipped) = x.poll();
            match change {
                Some(Some(why)) => eprintln!("[WARNING: {} {why}]", x.label()),
                Some(None) if x.log => eprintln!("[{} is up]", x.label()),
                _ => {}
            }
            // A member that stops or starts answering: the others are asked sooner for a while.
            if flipped && let Some(c) = x.member() {
                c.heat();
            }
            every = x.pace(every);
            drop(x);
            tally.polls.fetch_add(1, Ordering::Relaxed);
            let mut p = lock(&beat.st);
            p.done = p.done.max(goal);
            p.polls += 1;
            due = Instant::now() + every;
            (p.every, p.due) = (every, Some(due));
            p.thread = Some(std::thread::current().id());
            drop(p);
            beat.cv.notify_all();
        }
    }

    /// Has the peer polled now (once, however many ask before the poll begins); returns what
    /// [`Peer::wait`] takes to wait for that poll's end.
    pub(crate) fn kick(&self) -> u64 {
        let mut p = lock(&self.beat.st);
        if !p.running {
            return 0;
        }
        if p.want == p.begun {
            p.want += 1;
        }
        self.beat.cv.notify_all();
        p.want
    }

    /// Waits until the poll [`Peer::kick`] asked for is done, at most until `until`.
    fn wait(&self, goal: u64, until: Instant) {
        let mut p = lock(&self.beat.st);
        while p.done < goal && p.running {
            let now = Instant::now();
            if now >= until {
                break;
            }
            p = self.beat.cv.wait_timeout(p, until - now).unwrap_or_else(|e| e.into_inner()).0;
        }
    }

    /// How long until the next poll, `prev` being the interval before this one.
    ///
    /// A static peer: every [`POLL`]. A cluster member: that often while something is in
    /// motion (here: [`Cluster::in_motion`]; there: it says so; a request forwarded to it; it
    /// stopped or started answering lately), and while it is a member that does not send its
    /// state by itself (an older release). Else twice the interval before, up to the cluster's
    /// idle heartbeat: what changes on a member in between, it tells at once
    /// ([`Peers::push`]).
    fn pace(&self, prev: Duration) -> Duration {
        let Some(c) = self.member() else { return POLL };
        let t = &c.timing;
        let fresh = |st: &State| st.changed.is_none_or(|at| at.elapsed() < t.settle);
        let motion = !c.pushes()
            || !lock(&self.inflight).is_empty()
            || {
                let st = lock(&self.st);
                match st.info.as_ref().filter(|_| st.up) {
                    Some(i) => !i.pushes || i.moving || fresh(&st),
                    None => fresh(&st),
                }
            }
            || c.api().is_none_or(|api| c.in_motion(&api));
        if motion { t.poll } else { (prev.max(t.poll) * 2).min(t.idle) }
    }

    /// The interval after the last poll, the polls made, and the thread that made the last.
    pub(crate) fn beat(&self) -> (Duration, u64, Option<std::thread::ThreadId>) {
        let p = lock(&self.beat.st);
        (p.every, p.polls, p.thread)
    }

    /// How long until the next poll by the clock (None before the first one is done).
    #[cfg(test)]
    pub(crate) fn due_in(&self) -> Option<Duration> {
        lock(&self.beat.st).due.map(|d| d.saturating_duration_since(Instant::now()))
    }

    /// Whether its state, which it answers with now, was last heard longer ago than `max`.
    fn stale(&self, max: Duration) -> bool {
        let st = lock(&self.st);
        st.up && st.seen.is_none_or(|t| t.elapsed() > max)
    }

    /// Whether it is a member that takes this server's state with a poll ([`Info::pushes`]).
    fn takes_push(&self) -> bool {
        let st = lock(&self.st);
        st.up && st.info.as_ref().is_some_and(|i| i.pushes)
    }

    /// Takes in what the peer said of itself, unless it is older than what is held.
    fn ingest(&self, st: &mut State, mut info: Info) {
        if let (Some(new), Some(old)) = (info.seq, st.info.as_ref().and_then(|i| i.seq))
            && new.0 == old.0
            && new.1 < old.1
        {
            return;
        }
        // What it runs for others: this server's own requests there are counted as they are
        // sent and as they end, not at each poll. (For a peer that does not say whose its
        // requests are: [`PeerModel::others`].)
        for m in &mut info.models {
            m.others = m.requests.saturating_sub(self.inflight(&m.id));
        }
        st.info = Some(info);
    }

    /// What a member said of itself with its own poll of this server (`node` of its `POST
    /// /v1/cluster/gossip`): taken as its answer to a poll would be. Also while this server
    /// has no link to it: what it is (its name, version, addresses, models) is then known and
    /// shown, though nothing is sent to it; whether it can be reached from here stays this
    /// server's own finding, and it is not "up" by this.
    pub(crate) fn pushed(&self, node: &Value) -> bool {
        let Some(info) = parse_info(node) else { return false };
        let mut st = lock(&self.st);
        if self.is_gone() {
            return false;
        }
        self.ingest(&mut st, info);
        st.seen = Some(Instant::now());
        true
    }

    /// Whether it does not answer now (and has not left).
    pub(crate) fn is_down(&self) -> bool {
        !self.is_gone() && !lock(&self.st).up
    }

    fn member(&self) -> Option<Arc<Cluster>> {
        match &self.via {
            Via::Static(..) => None,
            Via::Member(c) => c.upgrade(),
        }
    }

    pub fn is_member(&self) -> bool {
        matches!(self.via, Via::Member(_))
    }

    fn open(&self) -> std::io::Result<Wire> {
        match &self.via {
            Via::Static(target, known) => {
                let w = connect_target(target, known)?;
                w.tcp().set_write_timeout(Some(ANSWER))?;
                Ok(w)
            }
            Via::Member(c) => {
                let c = c.upgrade().ok_or_else(|| io_err("the cluster is gone"))?;
                let l = c.dial(&self.addr, "http", &Value::Null)?;
                l.tcp().set_write_timeout(Some(ANSWER))?;
                Ok(Wire::Tls(Box::new(l)))
            }
        }
    }

    /// Usable now.
    pub fn is_up(&self) -> bool {
        !self.gone.load(Ordering::Relaxed) && lock(&self.st).up
    }

    pub fn is_gone(&self) -> bool {
        self.gone.load(Ordering::Relaxed)
    }

    pub fn error(&self) -> Option<String> {
        lock(&self.st).error.clone()
    }

    /// What it last said of itself (None before its first answer).
    pub fn raw(&self) -> Option<Value> {
        lock(&self.st).info.as_ref().map(|i| i.raw.clone())
    }

    pub fn seen_secs(&self) -> Option<u64> {
        lock(&self.st).seen.map(|t| t.elapsed().as_secs())
    }

    pub fn counters(&self) -> (u64, usize) {
        (self.forwarded.load(Ordering::Relaxed), lock(&self.inflight).values().sum())
    }

    /// Marks a member as gone (it left) or back; its connections end.
    pub fn set_gone(self: &Arc<Self>, gone: bool) {
        self.gone.store(gone, Ordering::Relaxed);
        lock(&self.beat.st).gone = gone;
        self.beat.cv.notify_all();
        if gone {
            let mut st = lock(&self.st);
            st.up = false;
            st.info = None;
            st.changed = None;
            drop(st);
            self.end_flights();
        } else {
            self.work();
        }
        lock(&self.idle).clear();
    }

    /// Sends a request on a connection kept from an earlier one, else on a new one, and reads
    /// the response's head. `each` sees every connection tried, before it is used. The error
    /// says whether the peer took a connection.
    fn exchange(
        &self,
        method: &str,
        target: &str,
        headers: &[(&str, &str)],
        body: &[u8],
        answer_in: Option<Duration>,
        each: &mut dyn FnMut(&TcpStream),
    ) -> Result<Reply, (bool, std::io::Error)> {
        if self.is_gone() {
            return Err((false, io_err("the member left the cluster")));
        }
        // (A server whose part in the cluster ended asks nothing of the members, not even over
        // a link kept from before.)
        if self.member().is_some_and(|c| !c.enabled()) {
            self.close_idle();
            return Err((false, io_err("this server takes no part in a cluster now")));
        }
        // (A poll, which closes its connection, takes a new one.)
        let kept = if headers.iter().any(|h| h.0 == "Connection") {
            None
        } else {
            self.prune();
            lock(&self.idle).pop().map(|(s, _)| s)
        };
        let mut fresh = kept.is_none();
        let mut s = match kept {
            Some(s) => s,
            None => self.open().map_err(|e| (false, e))?,
        };
        loop {
            each(s.tcp());
            let r = s
                .tcp()
                .set_read_timeout(answer_in)
                .and_then(|()| request(s, method, target, headers, body));
            match r {
                Ok(r) => return Ok(r),
                // A kept connection the peer had closed: once more on a new one.
                Err(_) if !fresh => {
                    fresh = true;
                    s = self.open().map_err(|e| (false, e))?;
                }
                Err(e) => return Err((true, e)),
            }
        }
    }

    /// `peer ADDR`, or `member NAME` for a cluster member (its host name when it gave one).
    pub fn label(&self) -> String {
        if !self.is_member() {
            return format!("peer {}", self.addr);
        }
        let name = lock(&self.st)
            .info
            .as_ref()
            .and_then(|i| i.raw.pointer("/node/name").and_then(Value::as_str).map(str::to_string));
        match name {
            Some(n) => format!("member {n}"),
            None => format!("member {}", &self.addr[..self.addr.len().min(8)]),
        }
    }

    /// The peer as a place to run requests now: None while it is down, has left or speaks
    /// another protocol.
    pub(crate) fn standing(&self, api: &Api) -> Option<Standing> {
        if self.is_gone() {
            return None;
        }
        // (Before this peer's state is locked: the cluster reads the peers' states under its
        // own lock, never the other way round.)
        let far = if self.is_member() { api.cluster.far(&self.addr) } else { 1 };
        let st = lock(&self.st);
        let info = st.info.as_ref().filter(|_| st.up)?;
        Some(Standing {
            draining: info.raw.pointer("/node/draining").and_then(Value::as_bool) == Some(true),
            held: info.raw.pointer("/memory/held").and_then(Value::as_u64),
            limit: info.raw.pointer("/memory/limit").and_then(Value::as_u64),
            version: version_fields(&info.version),
            device: (info.raw.pointer("/device/backend").and_then(Value::as_str) == Some("cpu")) as u8,
            far,
            free: info.free,
            budget: info.budget,
        })
    }

    /// Closes the kept connections that were idle for too long.
    fn prune(&self) {
        let keep = if self.is_member() { IDLE_FOR_MEMBER } else { IDLE_FOR };
        lock(&self.idle).retain(|(_, t)| t.elapsed() < keep);
    }

    /// Keeps the response's connection for the next request, when it can be.
    fn keep(&self, reply: Reply) -> bool {
        let Some(s) = reply.into_idle() else { return false };
        let mut idle = lock(&self.idle);
        if idle.len() < IDLE_MAX {
            idle.push((s, Instant::now()));
        }
        true
    }

    /// Tells the peer to stop the request forwarded to it as `name` (if it still runs).
    fn cancel(&self, name: &str) {
        let auth = format!("Bearer {}", self.key);
        let headers = [
            ("Host", self.addr.as_str()),
            ("Authorization", auth.as_str()),
            ("Content-Type", "application/json"),
            (FORWARDED, "cancel"),
            ("Connection", "close"),
        ];
        let body = json!({ "request": name }).to_string();
        if let Ok(mut r) = self.exchange("POST", "/v1/cluster/cancel", &headers, body.as_bytes(), Some(ANSWER), &mut |_| {}) {
            let _ = r.read_all(1 << 16);
        }
    }

    /// `GET /v1/cluster`: the status and the body, or the error with whether the peer took the
    /// connection.
    fn get_cluster(&self, with_key: bool) -> Result<(u16, Vec<u8>), (bool, std::io::Error)> {
        let auth = format!("Bearer {}", self.key);
        let mut headers = vec![("Host", self.addr.as_str()), (FORWARDED, "poll"), ("Connection", "close")];
        if with_key {
            headers.push(("Authorization", auth.as_str()));
        }
        let mut r = self.exchange("GET", "/v1/cluster", &headers, &[], Some(ANSWER), &mut |_| {})?;
        let body = r.read_all(4 << 20).map_err(|e| (true, e))?;
        Ok((r.status, body))
    }

    /// Asks the peer for its state; returns what changed, to log (`Some(None)`: it is back),
    /// and whether it went from answering to not answering or back.
    fn poll(&self) -> (Option<Option<String>>, bool) {
        let was_up = lock(&self.st).up;
        let change = self.poll_once();
        let mut st = lock(&self.st);
        let flipped = st.up != was_up;
        if flipped || st.changed.is_none() {
            st.changed = Some(Instant::now());
        }
        (change, flipped)
    }

    fn poll_once(&self) -> Option<Option<String>> {
        let fail = |st: &mut State, connected: bool, msg: String| {
            let now = Instant::now();
            st.silent_since.get_or_insert(now);
            st.key_checked &= connected;
            let was = st.error.replace(msg.clone());
            st.up = false;
            (was.as_deref() != Some(msg.as_str())).then_some(Some(msg))
        };
        let member = self.member();
        let got = match &member {
            Some(c) => self.gossip(c),
            None => self.get_cluster(true),
        };
        let (status, body) = match got {
            Ok(r) => r,
            Err((connected, e)) => {
                let change = fail(&mut lock(&self.st), connected, format!("unreachable ({e})"));
                // Silent for too long: the requests forwarded to it will get no answer. (Not at
                // the first poll that cannot connect: a request in flight has a connection of
                // its own, which says so itself when the peer's process is gone, and a link
                // that fails for a moment, or changes between an address and reverse links,
                // is not the request's end.)
                let _ = connected;
                let stalled = lock(&self.st).silent_since.is_some_and(|t| t.elapsed() > STALLED);
                if stalled {
                    self.end_flights();
                }
                return change;
            }
        };
        let answer = serde_json::from_slice::<Value>(&body).ok();
        // What a member knows of the other members rides with its own state (taken in before
        // this peer's state is locked: the cluster reads the peers' states under its own lock).
        if let (Some(c), Some(v), 200, false) = (&member, &answer, status, self.is_gone()) {
            c.merge(&self.addr, v);
        }
        let mut st = lock(&self.st);
        if status == 401 || status == 403 {
            return fail(
                &mut st,
                true,
                "refuses this server's key (give the peer's --api-key as key=KEY)".into(),
            );
        }
        // A member whose protocol this one cannot speak says so (and is shown as incompatible).
        if let (Some(_), Some(msg)) = (
            &member,
            answer.as_ref().and_then(|v| v.pointer("/error/message")).and_then(Value::as_str),
        ) {
            return fail(&mut st, true, msg.to_string());
        }
        let info = answer.as_ref().filter(|_| status == 200).and_then(|v| match &member {
            Some(_) => v.get("node").and_then(parse_info),
            None => parse_info(v),
        });
        let Some(info) = info else {
            return fail(
                &mut st,
                true,
                format!("answered GET /v1/cluster with status {status}: not an oxinfer server with peers support?"),
            );
        };
        if !st.key_checked && member.is_none() {
            drop(st);
            // The link is not an open door: a peer that answers without the key is not used.
            let open = matches!(self.get_cluster(false), Ok((200, _)));
            st = lock(&self.st);
            if open {
                return fail(
                    &mut st,
                    true,
                    "answers requests without an API key: start it with --api-key KEY (it is not used until then)".into(),
                );
            }
            st.key_checked = true;
        }
        self.ingest(&mut st, info);
        st.seen = Some(Instant::now());
        st.silent_since = None;
        let was_down = !st.up;
        st.up = true;
        st.error = None;
        was_down.then_some(None)
    }

    /// A member's poll: this node's view of the cluster out, the member's state and view back.
    /// To a member that takes it, this node's own state goes out with it (`node`): one exchange
    /// brings both sides up to date, and a change here is told by polling ([`Peers::push`]).
    fn gossip(&self, c: &Arc<Cluster>) -> Result<(u16, Vec<u8>), (bool, std::io::Error)> {
        let mut body = c.gossip_to(&self.addr);
        if c.pushes()
            && self.takes_push()
            && let Some(api) = c.api()
        {
            body["node"] = node_json(&api);
        }
        let body = body.to_string();
        let headers = [("Content-Type", "application/json"), (FORWARDED, "poll")];
        let mut r = self.exchange("POST", "/v1/cluster/gossip", &headers, body.as_bytes(), Some(ANSWER), &mut |_| {})?;
        let out = r.read_all(4 << 20).map_err(|e| (true, e))?;
        let status = r.status;
        self.keep(r);
        Ok((status, out))
    }

    pub(crate) fn end_flights(&self) {
        for s in lock(&self.conns).values() {
            let _ = s.shutdown(Shutdown::Both);
        }
    }

    /// Closes the connections kept for the next request.
    pub(crate) fn close_idle(&self) {
        lock(&self.idle).clear();
    }

    /// Whether the peer, which does not answer now, listed the model when it last did.
    fn had(&self, id: &str) -> bool {
        let st = lock(&self.st);
        !st.up && st.info.as_ref().is_some_and(|i| i.models.iter().any(|m| m.id == id))
    }

    fn inflight(&self, model: &str) -> usize {
        lock(&self.inflight).get(model).copied().unwrap_or(0)
    }

    fn model(&self, id: &str) -> Option<PeerModel> {
        let st = lock(&self.st);
        if !st.up {
            return None;
        }
        st.info.as_ref()?.models.iter().find(|m| m.id == id).cloned()
    }

    fn status_json(&self) -> Value {
        let st = lock(&self.st);
        let info = st.info.as_ref();
        json!({
            "addr": self.addr,
            "up": st.up,
            "error": st.error,
            "version": info.map(|i| i.version.clone()),
            "seen_secs": st.seen.map(|t| t.elapsed().as_secs()),
            "memory_free": info.and_then(|i| i.free),
            "memory_budget": info.and_then(|i| i.budget),
            "auto_models": info.map(|i| i.auto_models),
            "forwarded": self.forwarded.load(Ordering::Relaxed),
            "inflight": lock(&self.inflight).values().sum::<usize>(),
            "models": info.map(|i| i.models.iter().map(|m| json!({
                "id": m.id,
                "kind": m.entry.get("kind"),
                "loaded": m.loaded,
                "requests": m.requests,
            })).collect::<Vec<_>>()).unwrap_or_default(),
        })
    }
}

/// The bytes of `model` in the cache a machine advertises (`disk` of its `GET /v1/cluster`);
/// None when it is not there.
fn cached_bytes(raw: &Value, model: &str) -> Option<u64> {
    raw.get("disk")
        .and_then(Value::as_array)
        .and_then(|d| d.iter().find(|e| e.get("model").and_then(Value::as_str) == Some(model)))
        .and_then(|e| e.get("bytes").and_then(Value::as_u64))
}

fn parse_info(v: &Value) -> Option<Info> {
    if v.get("object")?.as_str()? != "cluster.node" {
        return None;
    }
    let models = v
        .get("models")?
        .as_array()?
        .iter()
        .filter_map(|m| {
            Some(PeerModel {
                id: m.get("id")?.as_str()?.to_string(),
                loaded: m.get("loaded").and_then(Value::as_bool).unwrap_or(false),
                requests: m.get("requests").and_then(Value::as_u64).unwrap_or(0) as usize,
                others: 0,
                parallel: m.get("parallel").and_then(Value::as_u64).unwrap_or(1).max(1) as usize,
                profiles: m
                    .get("profiles")
                    .and_then(Value::as_array)
                    .map(|a| a.iter().filter_map(|p| p.as_str().map(str::to_string)).collect())
                    .unwrap_or_default(),
                entry: m.clone(),
            })
        })
        .collect();
    Some(Info {
        version: v.get("version").and_then(Value::as_str).unwrap_or_default().to_string(),
        models,
        auto_models: v.get("auto_models").and_then(Value::as_bool).unwrap_or(false),
        free: v.pointer("/memory/free").and_then(Value::as_u64),
        budget: v.pointer("/memory/budget").and_then(Value::as_u64),
        pushes: v.pointer("/node/push").and_then(Value::as_bool) == Some(true),
        moving: v.pointer("/node/moving").and_then(Value::as_bool) != Some(false),
        seq: v
            .pointer("/node/seq")
            .and_then(|s| Some((s.get(0)?.as_u64()?, s.get(1)?.as_u64()?))),
        raw: v.clone(),
    })
}

fn fnv(h: &mut u64, bytes: &[u8]) {
    for b in bytes {
        *h ^= *b as u64;
        *h = h.wrapping_mul(0x100000001b3);
    }
    // (A separator, so that ("ab", "c") and ("a", "bc") differ.)
    *h ^= 0xff;
    *h = h.wrapping_mul(0x100000001b3);
}

/// What tells a conversation from the others across its requests: the name its client gives it
/// (`X-Session-Id`), else how it starts (the system prompt and the first message, which every
/// later request of the conversation repeats).
fn conversation_key(req: &ApiRequest, path: &str, model: &str) -> Option<u64> {
    let mut h = 0xcbf29ce484222325u64;
    fnv(&mut h, model.as_bytes());
    if let Some(name) = learn::session_name(req.session.as_deref()) {
        fnv(&mut h, b"session");
        fnv(&mut h, name.as_bytes());
        return Some(h);
    }
    if !matches!(path, "/v1/chat/completions" | "/v1/messages") {
        return None;
    }
    let v: Value = serde_json::from_slice(&req.body).ok()?;
    let messages = v.get("messages")?.as_array()?;
    if let Some(sys) = v.get("system") {
        fnv(&mut h, sys.to_string().as_bytes());
    }
    // Up to the first message that is not the system's.
    let mut any = false;
    for m in messages {
        fnv(&mut h, m.to_string().as_bytes());
        any = true;
        if !matches!(m.get("role").and_then(Value::as_str), Some("system" | "developer")) {
            break;
        }
    }
    any.then_some(h)
}

impl Peers {
    pub fn new(opts: &super::ServerOptions) -> anyhow::Result<Arc<Self>> {
        let mut list = Vec::new();
        let tally = Arc::new(Tally::default());
        for p in &opts.peers {
            let key = p.key.clone().or_else(|| opts.api_key.clone()).ok_or_else(|| {
                anyhow::anyhow!(
                    "peer {}: no key. Peers only take requests with their API key: give it as --peer {},key=KEY (or start both servers with the same --api-key)",
                    p.addr,
                    p.addr
                )
            })?;
            if list.iter().any(|q: &Arc<Peer>| q.addr == p.addr) {
                anyhow::bail!("peer {} is listed twice", p.addr);
            }
            list.push(Peer::new(
                &p.addr,
                key,
                Via::Static(p.target(), Known::in_dir(opts.tls_dir.as_deref())),
                &tally,
                opts.log,
            ));
        }
        Ok(Arc::new(Self {
            list: RwLock::new(list),
            routes: Mutex::new(Routes::default()),
            local: Mutex::new(HashMap::new()),
            planning: Mutex::new(()),
            next_conn: AtomicU64::new(1),
            me: format!(
                "{}@{:x}",
                opts.listen,
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_or(0, |d| d.as_nanos() as u64)
                    ^ ((std::process::id() as u64) << 40)
            ),
            log: opts.log,
            tally,
        }))
    }

    /// Starts the static peers' poll threads (a member's starts when it is met).
    pub fn start(&self) {
        for p in self.peers().iter().filter(|p| !p.is_gone()) {
            p.work();
        }
    }

    /// The peers and members, in the order of their machine numbers.
    fn peers(&self) -> Vec<Arc<Peer>> {
        self.list.read().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn any(&self) -> bool {
        self.peers().iter().any(|p| !p.is_gone())
    }

    /// The cluster member `id` as a machine requests may go to (again, when it had left).
    pub fn member(&self, cluster: &Arc<Cluster>, id: &str) -> Arc<Peer> {
        let mut list = self.list.write().unwrap_or_else(|e| e.into_inner());
        if let Some(p) = list.iter().find(|p| p.is_member() && p.addr == id) {
            p.set_gone(false);
            return p.clone();
        }
        let p = Peer::new(id, String::new(), Via::Member(Arc::downgrade(cluster)), &self.tally, self.log);
        list.push(p.clone());
        p.work();
        p
    }

    /// Asks every peer for its state now and waits for the answers (each within [`CONNECT`] +
    /// [`ANSWER`] per address): the peers' own threads poll, at once.
    pub fn refresh(&self) {
        let asked: Vec<(Arc<Peer>, u64)> = self
            .peers()
            .into_iter()
            .filter(|p| !p.is_gone())
            .map(|p| {
                let goal = p.kick();
                (p, goal)
            })
            .collect();
        let until = Instant::now() + REFRESH;
        for (p, goal) in asked {
            p.wait(goal, until);
        }
    }

    /// Has every peer polled now, without waiting: what changed here (a key, the membership)
    /// reaches the members with the poll, and their pace is set again.
    pub fn nudge(&self) {
        for p in self.peers().iter().filter(|p| !p.is_gone()) {
            p.kick();
        }
    }

    /// Tells the members that take it of this server's state now, by polling them: a change
    /// here that the others route on or show (docs/cluster.md). A member of an older release
    /// asks by itself, every two seconds.
    pub fn push(&self) {
        for p in self.peers().iter().filter(|p| p.is_member() && !p.is_gone() && p.takes_push()) {
            p.kick();
            self.tally.pushes.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Polls now the members whose state was heard longer ago than `max`, without waiting (a
    /// GUI opened on the cluster's view).
    pub fn nudge_stale(&self, max: Duration) {
        for p in self.peers().iter().filter(|p| p.is_member() && !p.is_gone() && p.stale(max)) {
            p.kick();
        }
    }

    /// Before a decision that reads the members' state (where a request runs, where a model is
    /// loaded): a member that answers and was last heard longer ago than one and a half fast
    /// intervals is polled now, and waited for at most [`CONNECT`]. While something is in
    /// motion the members are polled that often anyway and nothing is asked here; after a
    /// quiet time, the first decision costs one exchange with each member, all at once.
    pub fn freshen(&self, api: &Api) {
        if !api.cluster.enabled() {
            return;
        }
        let max = api.cluster.timing.poll * 3 / 2;
        let asked: Vec<(Arc<Peer>, u64)> = self
            .peers()
            .into_iter()
            .filter(|p| p.is_member() && !p.is_gone() && p.stale(max))
            .map(|p| {
                let goal = p.kick();
                (p, goal)
            })
            .collect();
        self.tally.on_demand.fetch_add(asked.len() as u64, Ordering::Relaxed);
        let until = Instant::now() + CONNECT;
        for (p, goal) in asked {
            p.wait(goal, until);
        }
    }

    /// The peers that cannot be used now, one line each (`/health`).
    pub fn warnings(&self) -> Vec<String> {
        self.peers()
            .iter()
            .filter(|p| !p.is_gone())
            .filter_map(|p| {
                // (The error is taken out first: a member's label reads its state, which must
                // not be locked then. A lock taken twice by one thread is never given back.)
                let error = lock(&p.st).error.clone()?;
                Some(format!("{} {error}", p.label()))
            })
            .collect()
    }

    pub fn status_json(&self) -> Value {
        Value::Array(self.peers().iter().filter(|p| !p.is_member()).map(|p| p.status_json()).collect())
    }

    /// The peers' models as `/v1/models` entries, with the peers that list each: `(id, entry,
    /// addresses)`, in the peers' order.
    pub fn models(&self) -> Vec<(String, Value, Vec<String>)> {
        let mut out: Vec<(String, Value, Vec<String>)> = Vec::new();
        for p in self.peers().iter().filter(|p| !p.is_gone()) {
            let st = lock(&p.st);
            let Some(info) = st.info.as_ref().filter(|_| st.up) else { continue };
            // (A member is named by its host name, or its node id.)
            let name = info
                .raw
                .pointer("/node/name")
                .and_then(Value::as_str)
                .filter(|_| p.is_member())
                .unwrap_or(&p.addr)
                .to_string();
            for m in &info.models {
                match out.iter_mut().find(|(id, ..)| *id == m.id) {
                    Some((_, _, at)) => at.push(name.clone()),
                    None => out.push((m.id.clone(), m.entry.clone(), vec![name.clone()])),
                }
            }
        }
        out
    }

    /// Where the request may run (None: here, as without peers): see the module's notes.
    /// The requests counted on machine `at` (0: this one), by model.
    fn counts<R>(&self, at: usize, f: impl FnOnce(&mut HashMap<String, usize>) -> R) -> R {
        match at {
            0 => f(&mut lock(&self.local)),
            i => f(&mut lock(&self.peers()[i - 1].inflight)),
        }
    }

    /// Whether a machine that answers lists model `id` and has it loaded or on its disk (what a
    /// user key may use there). A peer that does not say whether the files are on its disk (an
    /// older release) counts only while the model is loaded.
    pub fn has_downloaded(&self, id: &str) -> bool {
        self.peers().iter().any(|p| {
            !p.is_gone()
                && p.model(id)
                    .is_some_and(|m| m.loaded || m.entry.get("on_disk").and_then(Value::as_bool) == Some(true))
        })
    }

    /// Whether a machine that answers and takes the models requests name has model `id` in its
    /// cache (unlisted).
    pub fn has_cached(&self, id: &str) -> bool {
        self.peers().iter().any(|p| {
            let st = lock(&p.st);
            st.up
                && !p.is_gone()
                && st
                    .info
                    .as_ref()
                    .is_some_and(|i| i.auto_models && cached_bytes(&i.raw, id).is_some())
        })
    }

    /// Where a request runs (None: here, as if there were no other machine). `user`: the
    /// request is a user key's, and goes only where the model is loaded or on disk.
    pub fn plan(self: &Arc<Self>, api: &Api, req: &ApiRequest, path: &str, user: bool) -> Option<Plan> {
        let list = self.peers();
        if !list.iter().any(|p| !p.is_gone())
            || req.forwarded.is_some()
            || !req.method.eq_ignore_ascii_case("POST")
            || path.starts_with("/v1/videos")
            || path.starts_with("/v1/cluster/")
        {
            return None;
        }
        let name = super::requested_model(req)?;
        // What the members said a while ago is asked again first.
        self.freshen(api);
        // (`MODEL@PROFILE`, unless a machine lists that very name.)
        let listed = |id: &str| api.models.find(id).is_ok() || list.iter().any(|p| p.model(id).is_some());
        let (model, profile) = match learn::base_model(&name) {
            base if base != name && !listed(&name) => (base.to_string(), Some(name[base.len() + 1..].to_string())),
            _ => (name.clone(), None),
        };
        let local = api.models.status().into_iter().find(|m| m.spec.id == model);
        let remote: Vec<Option<PeerModel>> = list.iter().map(|p| p.model(&model)).collect();
        if local.is_none() && remote.iter().all(Option::is_none) {
            // Only a peer that does not answer now has it: an error that says so, not a 404.
            if list.iter().any(|p| p.had(&model)) {
                return Some(Plan {
                    order: Vec::new(),
                    model,
                    key: None,
                    auto: false,
                    user,
                    first: Default::default(),
                });
            }
            return self.plan_auto(api, req, path, &model, user);
        }
        if remote.iter().all(Option::is_none) {
            return None;
        }
        // A profile lives in one machine's learn directory: always the same machine, the first
        // that has the profile, else the first that lists the model.
        if let Some(profile) = &profile {
            let has = |i: usize| match i {
                0 => local.is_some() && api.learn.profile_names(&model).contains(profile),
                i => remote[i - 1].as_ref().is_some_and(|m| m.profiles.contains(profile)),
            };
            let lists = |i: usize| if i == 0 { local.is_some() } else { remote[i - 1].is_some() };
            let all = 0..=list.len();
            let at = all.clone().find(|&i| has(i)).or_else(|| all.clone().find(|&i| lists(i)))?;
            return Some(Plan {
                order: vec![at],
                model,
                key: None,
                auto: false,
                user,
                first: Default::default(),
            });
        }
        let key = conversation_key(req, path, &model);
        // One request at a time from here to its count on the machine chosen.
        let _one = lock(&self.planning);
        // A loaded model with a free session first (class 0), then one to load (1), then one
        // whose requests would wait (2). Among machines that would load it: one with the memory
        // free now, one with the files. Then the newest oxinfer, a GPU before a CPU, fewer
        // requests, the nearest, this machine. A machine whose memory the model can never fit
        // in comes last, and is left out when another can take it.
        let class = |loaded: bool, n: usize, parallel: usize| match (loaded, n < parallel) {
            (true, true) => 0,
            (false, _) => 1,
            (true, false) => 2,
        };
        let mut cands: Vec<Cand> = Vec::new();
        if let Some(m) = &local {
            let n = api
                .activity
                .requests()
                .iter()
                .filter(|r| r.peer.is_none() && r.model.as_deref().is_some_and(|x| x == model || learn::base_model(x) == model))
                .count();
            // (Those chosen for this machine that have not reached it yet count too.)
            let n = n.max(lock(&self.local).get(&model).copied().unwrap_or(0));
            let class = class(m.loaded, n, parallel_of(api, m));
            let size = api.models.size_on_disk(&m.spec);
            let need = api.models.need_of(&m.spec);
            cands.push(Cand {
                draining: api.cluster.auto.draining(),
                never: class == 1 && (api.models.budget().is_some_and(|b| need > b) || !api.models.can_hold(need)),
                class,
                no_room: class == 1 && api.memory_free().is_some_and(|f| need > f),
                no_files: class == 1 && size.is_none(),
                pref: 0,
                version: version_fields(api.cluster.version()),
                device: api.cluster.device_rank(),
                requests: n,
                far: 0,
                at: 0,
            });
        }
        // What the model takes, for a machine that lists it without its files (it says nothing
        // of the memory then): what it takes where the files are.
        let said = |m: &PeerModel| m.entry.get("need").and_then(Value::as_u64);
        let known = remote
            .iter()
            .flatten()
            .filter_map(said)
            .chain(local.as_ref().map(|m| api.models.need_of(&m.spec)).filter(|n| *n > 0))
            .max();
        for (i, m) in remote.iter().enumerate() {
            let Some(m) = m else { continue };
            let Some(s) = list[i].standing(api) else { continue };
            let n = m.others(&self.me) + list[i].inflight(&model);
            let class = class(m.loaded, n, m.parallel);
            // (A peer that does not say, and nobody else does: as before, taken to have the
            // files and the room.)
            let size = said(m).or(known).unwrap_or(0);
            // (What it holds and cannot unload leaves no room for it: it would refuse.)
            let full = matches!((s.held, s.limit), (Some(h), Some(l)) if h.saturating_add(size) > l);
            cands.push(Cand {
                draining: s.draining,
                never: class == 1 && (s.budget.is_some_and(|b| size > b) || full),
                class,
                no_room: class == 1 && s.free.is_some_and(|f| size > f),
                no_files: class == 1 && m.entry.get("on_disk").and_then(Value::as_bool) == Some(false),
                pref: 0,
                version: s.version,
                device: s.device,
                requests: n,
                far: s.far,
                at: i + 1,
            });
        }
        // Several machines would load it: which one is the placement's to say.
        if cands.iter().filter(|c| c.class == 1).count() > 1 {
            self.prefer(api, &list, &model, local.as_ref(), &remote, &mut cands);
        }
        // A user key's request: never to a machine that would have to download the model.
        if user {
            let downloaded = |c: &Cand| match c.at {
                0 => local.as_ref().is_some_and(|m| m.loaded || api.models.downloaded(&m.spec)),
                i => remote[i - 1]
                    .as_ref()
                    .is_some_and(|m| m.loaded || m.entry.get("on_disk").and_then(Value::as_bool) == Some(true)),
            };
            cands.retain(downloaded);
        }
        rank(&mut cands);
        if std::env::var_os("OXINFER_PEER_DEBUG").is_some() {
            let r = lock(&self.routes);
            eprintln!(
                "[peers: {model}: {cands:?}, conversation {key:x?} last on {:?}, running {}]",
                key.and_then(|k| r.last.get(&k).map(|v| v.0)),
                key.is_some_and(|k| r.inflight.contains_key(&k))
            );
        }
        // The machine that holds the conversation's cache, while it can take it now and no
        // request of the same conversation is running (which would hold that cache).
        if let Some(k) = key {
            let r = lock(&self.routes);
            if let Some(&(at, _)) = r.last.get(&k)
                && !r.inflight.contains_key(&k)
                && let Some(pos) = cands.iter().position(|c| c.at == at && c.class == 0)
            {
                let c = cands.remove(pos);
                cands.insert(0, c);
            }
        }
        let order: Vec<usize> = cands.into_iter().map(|c| c.at).collect();
        let first = order.first().map(|&at| self.guard(key, at, &model));
        Some(Plan {
            order,
            model,
            key,
            auto: false,
            user,
            first: std::cell::RefCell::new(first),
        })
    }

    /// A model no machine lists, which requests may list ([`super::ServerOptions::auto_models`]):
    /// a machine the model fits in, in the placement's order
    /// ([`super::cluster::place::rank`]: the time until it is ready there, a download
    /// included, and the speed expected of it), then as before: one with the room now, one
    /// that has the files, the newest oxinfer, a GPU before a CPU, this machine, the peer with
    /// the most free memory. A model whose size no machine knows (nobody has its files) is
    /// tried here first.
    ///
    /// A chat model that fits no machine whole and whose files two machines of one version
    /// have goes to the one the placement makes the front of a split
    /// ([`super::cluster::auto`]), which passes the request on when it cannot.
    fn plan_auto(&self, api: &Api, req: &ApiRequest, path: &str, model: &str, user: bool) -> Option<Plan> {
        if !api.may_admit(req) || !super::registry::auto_name(model) {
            return None;
        }
        let list = self.peers();
        let on_disk = |raw: &Value| cached_bytes(raw, model);
        let here = api.models.estimate_id(model);
        let there: Vec<Option<u64>> = list
            .iter()
            .map(|p| {
                let st = lock(&p.st);
                st.info.as_ref().filter(|_| st.up && !p.is_gone()).and_then(|i| on_disk(&i.raw))
            })
            .collect();
        let need = if here > 0 {
            here
        } else {
            there.iter().flatten().copied().max().unwrap_or(0)
        };
        let fits = |free: Option<u64>, budget: Option<u64>| (free.is_none_or(|f| need <= f), budget.is_none_or(|b| need <= b));
        // (does not fit the budget, no room now, no files, version, device, free memory, far, machine)
        let mut cands: Vec<AutoCand> = Vec::new();
        let (now, ever) = fits(api.memory_free(), api.models.budget());
        cands.push((
            !ever,
            !now,
            here == 0 && need > 0,
            version_fields(api.cluster.version()),
            api.cluster.device_rank(),
            u64::MAX,
            0,
            0,
        ));
        for (i, p) in list.iter().enumerate() {
            let Some(s) = p.standing(api).filter(|s| !s.draining) else {
                continue;
            };
            if !lock(&p.st).info.as_ref().is_some_and(|i| i.auto_models) {
                continue;
            }
            let (now, ever) = fits(s.free, s.budget);
            cands.push((
                !ever,
                !now,
                there[i].is_none() && need > 0,
                s.version,
                s.device,
                s.free.unwrap_or(0),
                s.far,
                i + 1,
            ));
        }
        // A user key's request: only where the files are (no machine downloads for it).
        if user {
            cands.retain(|c| !c.2);
            if !cands.iter().any(|c| c.7 != 0) {
                return None;
            }
        } else if cands.len() < 2 {
            return None;
        }
        let pref = self.prefer_auto(api, &list, path, model, need, here, &there, &mut cands);
        cands.sort_by_key(|c| {
            (
                c.0,
                pref.iter().find(|(at, _)| *at == c.7).map_or(u16::MAX, |(_, pos)| *pos),
                c.1,
                c.2,
                std::cmp::Reverse(c.3),
                c.4,
                std::cmp::Reverse(c.5),
                c.6,
                c.7,
            )
        });
        Some(Plan {
            order: cands.into_iter().map(|c| c.7).collect(),
            model: model.to_string(),
            key: None,
            auto: true,
            user,
            first: Default::default(),
        })
    }

    /// Sets [`Cand::pref`] of the machines that would load `model`: their place in the
    /// placement's order for a request ([`place::rank`]), from what each last said of itself.
    /// A machine the placement makes the front of a split is not left out for its own memory.
    fn prefer(
        &self,
        api: &Api,
        list: &[Arc<Peer>],
        model: &str,
        local: Option<&super::registry::EntryStatus>,
        remote: &[Option<PeerModel>],
        cands: &mut [Cand],
    ) {
        let mine = node_json(api);
        let entry_of = |raw: &Value| -> Option<Value> {
            raw.get("models")?
                .as_array()?
                .iter()
                .find(|m| m.get("id").and_then(Value::as_str) == Some(model))
                .cloned()
        };
        let mut me = place::Node::of(&api.cluster.node_id(), &mine, true).with_entry(entry_of(&mine).as_ref(), &mine, model);
        // (What the placement is told of the model: from the first machine that lists it.)
        let mut about: Option<About> = None;
        if let Some(m) = local {
            me.hosts = true;
            me.files = api.models.size_on_disk(&m.spec);
            me.need = Some(api.models.need_of(&m.spec)).filter(|n| *n > 0);
            about = Some((
                m.spec.source.clone(),
                m.kind.map(|k| k.as_str().to_string()),
                m.spec.options.clone(),
            ));
        }
        let (mut at, mut nodes) = (vec![0usize], vec![me]);
        for (i, m) in remote.iter().enumerate() {
            let (Some(m), Some(raw)) = (m, list[i].raw()) else { continue };
            if !list[i].is_up() || list[i].is_gone() {
                continue;
            }
            let id = raw.pointer("/node/id").and_then(Value::as_str).unwrap_or(&list[i].addr).to_string();
            let mut n = place::Node::of(&id, &raw, true).with_entry(Some(&m.entry), &raw, model);
            n.hosts = true;
            // (A peer that does not say whether the files are there: taken to have them.)
            n.files = (m.entry.get("on_disk").and_then(Value::as_bool) != Some(false))
                .then(|| m.entry.get("size").and_then(Value::as_u64).unwrap_or(0));
            n.need = m.entry.get("need").and_then(Value::as_u64);
            if about.is_none() {
                let text = |k: &str| m.entry.get(k).and_then(Value::as_str).map(str::to_string);
                let options = m
                    .entry
                    .get("options")
                    .and_then(Value::as_object)
                    .map(|o| o.iter().filter_map(|(k, v)| Some((k.clone(), v.as_str()?.to_string()))).collect())
                    .unwrap_or_default();
                about = Some((text("source").unwrap_or_else(|| model.to_string()), text("kind"), options));
            }
            at.push(i + 1);
            nodes.push(n);
        }
        let Some((source, kind, options)) = about else { return };
        let files = nodes.iter().filter_map(|n| n.files).max().unwrap_or(0);
        let need = nodes.iter().filter_map(|n| n.need).max().unwrap_or(0);
        let fetched = super::registry::auto_name(super::web::base_of(&source));
        let about = place::Model::new(&source, kind.as_deref(), &options, files, need, fetched);
        let opts = place::rank(&about, &nodes, 0, place::Purpose::Request, &place::POLICY);
        if std::env::var_os("OXINFER_PEER_DEBUG").is_some() {
            eprintln!("[peers: {model}: {}]", place::line(&about, &opts, &nodes, &place::POLICY));
        }
        for c in cands.iter_mut().filter(|c| c.class == 1) {
            let Some(n) = at.iter().position(|a| *a == c.at) else { continue };
            if let Some((pos, o)) = opts.iter().enumerate().find(|(_, o)| o.at == n && !o.manual) {
                c.pref = pos.min(u16::MAX as usize) as u16;
                if o.with.is_some() && o.feasible {
                    c.never = false;
                }
            }
        }
    }

    /// [`Peers::prefer`] for a model no machine lists: the place of each machine of `cands` in
    /// the placement's order, by its index (0: this machine). A machine the placement makes
    /// the front of a split is not left out for its own memory.
    #[allow(clippy::too_many_arguments)]
    fn prefer_auto(
        &self,
        api: &Api,
        list: &[Arc<Peer>],
        path: &str,
        model: &str,
        need: u64,
        here: u64,
        there: &[Option<u64>],
        cands: &mut [AutoCand],
    ) -> Vec<(usize, u16)> {
        // A model whose size nobody knows: nothing to estimate, tried here first as before.
        if need == 0 {
            return Vec::new();
        }
        let mine = node_json(api);
        let mut me = place::Node::of(&api.cluster.node_id(), &mine, true).with_entry(None, &mine, model);
        me.hosts = true;
        me.files = Some(here).filter(|h| *h > 0);
        let mut kind = mine
            .get("disk")
            .and_then(Value::as_array)
            .and_then(|d| d.iter().find(|e| e.get("model").and_then(Value::as_str) == Some(model)))
            .and_then(|e| e.get("kind").and_then(Value::as_str).map(str::to_string));
        let (mut at, mut nodes) = (vec![0usize], vec![me]);
        for c in cands.iter().filter(|c| c.7 != 0) {
            let i = c.7 - 1;
            let Some(raw) = list[i].raw() else { continue };
            let id = raw.pointer("/node/id").and_then(Value::as_str).unwrap_or(&list[i].addr).to_string();
            let mut n = place::Node::of(&id, &raw, true).with_entry(None, &raw, model);
            n.hosts = true;
            n.files = there[i];
            if kind.is_none() {
                kind = raw
                    .get("disk")
                    .and_then(Value::as_array)
                    .and_then(|d| d.iter().find(|e| e.get("model").and_then(Value::as_str) == Some(model)))
                    .and_then(|e| e.get("kind").and_then(Value::as_str).map(str::to_string));
            }
            at.push(c.7);
            nodes.push(n);
        }
        let kind = kind.or_else(|| match activity::kind_of(path) {
            Some("chat" | "completion") => Some("chat".to_string()),
            k => k.map(str::to_string),
        });
        let about = place::Model::new(model, kind.as_deref(), &[], need, need, true);
        let opts = place::rank(&about, &nodes, 0, place::Purpose::Request, &place::POLICY);
        if std::env::var_os("OXINFER_PEER_DEBUG").is_some() {
            eprintln!("[peers: {model}: {}]", place::line(&about, &opts, &nodes, &place::POLICY));
        }
        let mut out = Vec::new();
        for c in cands.iter_mut() {
            let Some(n) = at.iter().position(|a| *a == c.7) else { continue };
            if let Some((pos, o)) = opts.iter().enumerate().find(|(_, o)| o.at == n && !o.manual) {
                out.push((c.7, pos.min(u16::MAX as usize - 1) as u16));
                if o.with.is_some() && o.feasible {
                    c.0 = false;
                }
            }
        }
        out
    }

    /// Counts the plan's request on machine `at` and remembers that its conversation runs there,
    /// until the guard is dropped.
    pub fn begin(self: &Arc<Self>, plan: &Plan, at: usize) -> KeyGuard {
        // (Counted there already when it is the machine the plan chose.)
        let first = plan.first.borrow_mut().take();
        match first {
            Some(g) if g.at == at => g,
            _ => self.guard(plan.key, at, &plan.model),
        }
    }

    fn guard(self: &Arc<Self>, key: Option<u64>, at: usize, model: &str) -> KeyGuard {
        self.counts(at, |f| *f.entry(model.to_string()).or_insert(0) += 1);
        if let Some(k) = key {
            let mut r = lock(&self.routes);
            r.tick += 1;
            let tick = r.tick;
            r.last.insert(k, (at, tick));
            *r.inflight.entry(k).or_insert(0) += 1;
            if r.last.len() > MEMORY {
                // The older half goes.
                let mut ticks: Vec<u64> = r.last.values().map(|v| v.1).collect();
                ticks.sort_unstable();
                let cut = ticks[ticks.len() / 2];
                r.last.retain(|_, v| v.1 > cut);
            }
        }
        KeyGuard {
            peers: self.clone(),
            key,
            at,
            model: model.to_string(),
        }
    }

    /// Forwards the request to peer `at - 1`. `Err(None)`: the peer could not be reached (or
    /// refused the key) before anything of a response arrived, so another machine may take the
    /// request.
    pub fn forward(self: &Arc<Self>, plan: &Plan, at: usize, req: &ApiRequest, path: &str) -> Result<Output, Option<ApiError>> {
        let peer = self.peers()[at - 1].clone();
        let unreachable = |e: &dyn std::fmt::Display| {
            let msg = format!("unreachable ({e})");
            let mut st = lock(&peer.st);
            let was_up = std::mem::replace(&mut st.up, false);
            st.silent_since.get_or_insert_with(Instant::now);
            if was_up {
                st.changed = Some(Instant::now());
            }
            let said = st.error.as_deref() == Some(msg.as_str());
            if !said {
                st.error = Some(msg.clone());
            }
            drop(st);
            if !said {
                eprintln!("[WARNING: {} {msg}]", peer.label());
            }
            // Asked again now, and the others sooner for a while.
            if was_up {
                peer.kick();
                if let Some(c) = peer.member() {
                    c.heat();
                }
            }
        };
        let conn = self.next_conn.fetch_add(1, Ordering::Relaxed);
        let name = format!("{}-{conn}{}", self.me, if plan.user { FOR_USER } else { "" });
        // A cancel (the status page's) ends the connection, and with it the peer's work; so
        // does the peer going away.
        let task = activity::current();
        if let Some(t) = &task {
            activity::set_peer(t, peer.label().trim_start_matches("peer "));
        }
        let mut ours = None;
        let mut each = |s: &TcpStream| {
            if let Ok(c) = s.try_clone() {
                lock(&peer.conns).insert(conn, c);
            }
            if let (Some(t), Ok(c)) = (&task, s.try_clone()) {
                t.on_cancel(Box::new(move || {
                    let _ = c.shutdown(Shutdown::Both);
                }));
            }
            ours = s.try_clone().ok();
        };
        let target = if req.query.is_empty() {
            path.to_string()
        } else {
            format!("{path}?{}", req.query)
        };
        let auth = format!("Bearer {}", peer.key);
        let mut headers = vec![
            ("Host", peer.addr.as_str()),
            ("Authorization", auth.as_str()),
            (FORWARDED, name.as_str()),
        ];
        if let Some(ct) = &req.content_type {
            headers.push(("Content-Type", ct));
        }
        if let Some(s) = &req.session {
            headers.push(("X-Session-Id", s));
        }
        if let Some(ua) = &req.user_agent {
            headers.push(("User-Agent", ua));
        }
        let cancelled = || task.as_ref().is_some_and(|t| t.cancelled());
        let sent = peer.exchange(&req.method, &target, &headers, &req.body, None, &mut each);
        let mut flight = Flight {
            peer: peer.clone(),
            conn,
            name: name.clone(),
            stream: ours,
            done: false,
            tell: true,
        };
        let mut reply = match sent {
            Ok(r) => r,
            Err((false, e)) => {
                flight.tell = false;
                unreachable(&e);
                return Err(None);
            }
            Err(_) if cancelled() => return Err(Some(activity::cancelled_error())),
            Err((true, e)) => {
                // (The request may have started there: not one to run again elsewhere.)
                return Err(Some(
                    ApiError::new(502, format!("{}: no response ({e})", peer.label())).code("peer_unavailable"),
                ));
            }
        };
        if reply.status == 401 || reply.status == 403 {
            flight.tell = false;
            let msg = "refuses this server's key (give the peer's --api-key as key=KEY)";
            // (The label before the state is locked: a member's reads that state.)
            let label = peer.label();
            let mut st = lock(&peer.st);
            st.up = false;
            if st.error.as_deref() != Some(msg) {
                eprintln!("[WARNING: {label} {msg}]");
                st.error = Some(msg.into());
            }
            return Err(None);
        }
        peer.forwarded.fetch_add(1, Ordering::Relaxed);
        // It ran the model: loaded there now, whatever the last poll said.
        if reply.status == 200
            && let Some(info) = lock(&peer.st).info.as_mut()
            && let Some(m) = info.models.iter_mut().find(|m| m.id == plan.model)
        {
            m.loaded = true;
        }
        let streamed = reply.status == 200 && !matches!(reply.framing, Framing::Length(_));
        if !streamed {
            let body = match reply.read_all(1 << 30) {
                Ok(b) => b,
                Err(_) if cancelled() => return Err(Some(activity::cancelled_error())),
                Err(e) => {
                    return Err(Some(
                        ApiError::new(502, format!("{}: its response ended early ({e})", peer.label())).code("peer_unavailable"),
                    ));
                }
            };
            let (status, content_type) = (reply.status, std::mem::take(&mut reply.content_type));
            flight.done = peer.keep(reply);
            drop(flight);
            return Ok(Output::Full(ApiResponse {
                status,
                content_type,
                body,
            }));
        }
        let events = reply.content_type.starts_with("text/event-stream");
        let anthropic = super::openai::is_anthropic_path(path);
        let kind = activity::kind_of(path).unwrap_or("chat");
        let addr = peer.label();
        Ok(Output::Stream {
            content_type: reply.content_type.clone(),
            producer: Box::new(move |sink| {
                let mut flight = flight;
                let mut buf = Vec::with_capacity(16 << 10);
                loop {
                    buf.clear();
                    match reply.read(&mut buf) {
                        Ok(true) => {
                            if !sink(&buf) {
                                break;
                            }
                        }
                        Ok(false) => {
                            flight.done = flight.peer.keep(reply);
                            break;
                        }
                        Err(e) => {
                            if events {
                                let e = ApiError::new(502, format!("{addr}: its response ended early ({e})")).code("peer_unavailable");
                                sink(super::error_event(&e, kind, anthropic).as_bytes());
                            }
                            break;
                        }
                    }
                }
            }),
        })
    }
}

/// The requests a model runs at once: a chat model's sessions ([`super::ServerOptions::parallel`]),
/// one for the other kinds.
fn parallel_of(api: &Api, m: &super::registry::EntryStatus) -> usize {
    if m.kind.is_some_and(|k| k != Kind::Chat) {
        return 1;
    }
    m.spec
        .option("parallel")
        .and_then(|p| p.parse::<usize>().ok())
        .unwrap_or(api.opts.parallel)
        .max(1)
}

/// `GET /v1/cluster`: what this machine tells the servers that name it as a peer.
pub(crate) fn node_json(api: &Api) -> Value {
    let requests = api.activity.requests();
    let status = api.models.status();
    let mut entries = api.models_local_json();
    for m in &mut entries {
        let id = m["id"].as_str().unwrap_or_default().to_string();
        let st = status.iter().find(|s| s.spec.id == id);
        // For the cluster's resolver: whether a load here would have to download first, how
        // much it takes, and what the loaded model runs on.
        if let Some(s) = st {
            let size = api.models.size_on_disk(&s.spec);
            m["source"] = json!(s.spec.source);
            m["on_disk"] = json!(size.is_some());
            m["size"] = json!(size);
            m["need"] = json!(size.map(|_| api.models.need_of(&s.spec)));
            m["options"] = json!(
                s.spec
                    .options
                    .iter()
                    .filter(|(k, _)| k != "split_key")
                    .map(|(k, v)| (k.clone(), json!(v)))
                    .collect::<serde_json::Map<_, _>>()
            );
            m["device"] = json!(s.details.as_ref().and_then(|d| d.device.clone()));
            // For the other members' model lists: where a load by hand stands.
            let (state, load) = super::web::load_state(api, s);
            m["state"] = json!(state);
            if let Some(l) = load {
                m["load"] = l;
            }
            if let Some(a) = api.models.local_path(&id).and_then(|p| super::web::speaks(&p)) {
                m["audio_out"] = json!(a);
            }
            // (From the moment the split is decided: the other members then leave the model
            // to this one instead of setting up a split of their own.)
            if let Some(worker) = api.cluster.auto.front_of(&id) {
                m["split"] = json!({"worker": worker, "worker_name": api.cluster.name_of(&worker)});
            }
        }
        let here = || {
            requests
                .iter()
                .filter(|r| r.peer.is_none() && r.model.as_deref().is_some_and(|x| x == id || learn::base_model(x) == id))
        };
        m["requests"] = json!(here().count());
        // Those of them other servers sent here, by server: each takes its own off the count
        // ([`PeerModel::others`]).
        let mut by = serde_json::Map::new();
        for name in here().filter_map(|r| r.origin.as_deref()) {
            let n = by.entry(sender_of(name)).or_insert(json!(0));
            *n = json!(n.as_u64().unwrap_or(0) + 1);
        }
        m["forwarded"] = Value::Object(by);
        m["parallel"] = json!(st.map_or(1, |s| parallel_of(api, s)));
        m["memory"] = json!(st.map_or(0, |s| s.bytes));
    }
    let mut node = json!({
        "object": "cluster.node",
        "version": env!("CARGO_PKG_VERSION"),
        "auto_models": api.opts.auto_models && api.admin(),
        "memory": {
            "budget": api.models.budget(),
            "models": status.iter().map(|m| m.bytes).sum::<u64>(),
            "free": api.memory_free(),
            // What it holds and cannot unload now (models in use, a load under way, the last
            // layers of other members' models), and the most its models may hold with that.
            "held": api.models.held(),
            "limit": api.models.limit,
        },
        "models": entries,
        "peers": api.peers.status_json(),
    });
    api.cluster.advert(api, &mut node);
    node
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peer_spec_syntax() {
        let p = PeerSpec::parse("10.100.80.2:8080,key=k1").unwrap();
        assert_eq!((p.addr.as_str(), p.key.as_deref()), ("10.100.80.2:8080", Some("k1")));
        assert_eq!(p.scheme, Scheme::Auto);
        let p = PeerSpec::parse("http://h:1/").unwrap();
        assert_eq!((p.addr.as_str(), p.scheme), ("h:1", Scheme::Http));
        let p = PeerSpec::parse("https://h:1").unwrap();
        assert_eq!((p.addr.as_str(), p.scheme, p.fingerprint), ("h:1", Scheme::Https, None));
        // A pinned peer is an HTTPS one.
        let pin = "AB:".repeat(31) + "ab";
        let p = PeerSpec::parse(&format!("h:1,key=k,fingerprint={pin}")).unwrap();
        assert_eq!(
            (p.scheme, p.fingerprint, p.key.as_deref()),
            (Scheme::Https, Some([0xab; 32]), Some("k"))
        );
        assert!(PeerSpec::parse(&format!("http://h:1,fingerprint={pin}")).is_err());
        assert!(PeerSpec::parse("h:1,fingerprint=abcd").is_err());
        let p = PeerSpec::from_json(&json!({"addr": "https://h:2", "fingerprint": pin})).unwrap();
        assert_eq!((p.addr.as_str(), p.scheme, p.fingerprint), ("h:2", Scheme::Https, Some([0xab; 32])));
        assert!(PeerSpec::parse("nohost").is_err());
        assert!(PeerSpec::parse("h:1,tls=1").is_err());
        let p = PeerSpec::from_json(&json!({"addr": "h:2", "key": "x"})).unwrap();
        assert_eq!((p.addr.as_str(), p.key.as_deref()), ("h:2", Some("x")));
        assert!(PeerSpec::from_json(&json!({"addr": "h:2", "port": 1})).is_err());
        // As server options: the flag's form, and a configuration file's.
        let o = super::super::ServerOptions::from_pairs("peer=h:1; peer=h:2,key=x").unwrap();
        assert_eq!(o.peers.len(), 2);
        assert_eq!((o.peers[1].addr.as_str(), o.peers[1].key.as_deref()), ("h:2", Some("x")));
        let o = super::super::ServerOptions::from_json(&json!({"peers": ["h:1,key=a", {"addr": "h:2"}], "api_key": "k"})).unwrap();
        assert_eq!((o.peers[0].key.as_deref(), o.peers[1].key.as_deref()), (Some("a"), None));
    }

    #[test]
    fn ranking() {
        let c = |at: usize, class: u8, version: &str| Cand {
            draining: false,
            never: false,
            class,
            no_room: false,
            no_files: false,
            pref: 0,
            version: version_fields(version),
            device: 0,
            requests: 0,
            far: 1,
            at,
        };
        let order = |mut v: Vec<Cand>| {
            rank(&mut v);
            v.iter().map(|c| c.at).collect::<Vec<_>>()
        };
        assert!(version_fields("0.0.24") < version_fields("0.0.25") && version_fields("v0.1.0-rc2") > version_fields("0.0.99"));
        assert_eq!(version_fields("0.0.24"), [0, 0, 24, 0]);
        // Among machines that would load the model: the newest oxinfer, whatever their order.
        assert_eq!(order(vec![c(0, 1, "0.0.7"), c(1, 1, "0.0.9"), c(2, 1, "0.0.8")]), [1, 2, 0]);
        // A model loaded on an older member is used before it is loaded afresh on a newer one;
        // loaded on both, the newer one.
        assert_eq!(order(vec![c(0, 1, "0.0.9"), c(1, 0, "0.0.7")]), [1, 0]);
        assert_eq!(order(vec![c(1, 0, "0.0.7"), c(2, 0, "0.0.9")]), [2, 1]);
        // The older member takes it when the newer one lacks the files, or the room.
        let mut newer = c(1, 1, "0.0.9");
        newer.no_files = true;
        assert_eq!(order(vec![c(0, 1, "0.0.7"), newer]), [0, 1]);
        newer.no_files = false;
        newer.no_room = true;
        assert_eq!(order(vec![c(0, 1, "0.0.7"), newer]), [0, 1]);
        // A machine the model can never fit in is left out while another can take it, as is
        // one that is draining; alone, each is still used.
        let mut small = c(0, 1, "0.0.9");
        small.never = true;
        assert_eq!(order(vec![small, c(1, 1, "0.0.7")]), [1]);
        assert_eq!(order(vec![small]), [0]);
        let mut leaving = c(0, 0, "0.0.7");
        leaving.draining = true;
        assert_eq!(order(vec![leaving, c(1, 1, "0.0.7")]), [1]);
        assert_eq!(order(vec![leaving]), [0]);
        // Then a GPU before a CPU, fewer requests, the nearest, this machine.
        let (mut cpu, mut busy, mut far) = (c(0, 0, "1"), c(1, 0, "1"), c(2, 0, "1"));
        cpu.device = 1;
        busy.requests = 2;
        far.far = 3;
        assert_eq!(order(vec![cpu, busy, far, c(3, 0, "1")]), [3, 2, 1, 0]);
        // With nothing from the placement: the member with the room now before the one with
        // the files.
        let (mut crowded, mut empty) = (c(0, 1, "1"), c(1, 1, "1"));
        crowded.no_room = true;
        empty.no_files = true;
        assert_eq!(order(vec![crowded, empty]), [1, 0]);
        // The placement's order of the machines that would load it decides before those, the
        // version and the device; not before a machine where it is loaded, nor for one that
        // is draining or that the model does not fit.
        crowded.pref = 0;
        empty.pref = 1;
        assert_eq!(order(vec![crowded, empty]), [0, 1]);
        let (mut older, mut newer) = (c(0, 1, "0.0.7"), c(1, 1, "0.0.9"));
        (older.pref, newer.pref) = (0, 1);
        assert_eq!(order(vec![older, newer]), [0, 1]);
        assert_eq!(order(vec![older, newer, c(2, 0, "0.0.1")]), [2, 0, 1]);
        newer.pref = 0;
        older.draining = true;
        assert_eq!(order(vec![older, newer]), [1]);
    }

    /// A peer's requests that are somebody else's: by what it says of whose they are, whatever
    /// this server counted there when the answer came.
    #[test]
    fn requests_of_others() {
        assert_eq!(sender_of("127.0.0.1:8080@1f-12"), "127.0.0.1:8080@1f");
        assert_eq!(sender_of("my-host:80@1f-12/user"), "my-host:80@1f");
        let said = |m: Value| {
            parse_info(&json!({"object": "cluster.node", "models": [m]}))
                .unwrap()
                .models
                .remove(0)
        };
        // One request there, this server's, which has ended here already (nothing counted
        // here when the answer came): not another server's.
        let mut m = said(json!({"id": "m", "loaded": true, "requests": 1, "forwarded": {"me@1": 1}}));
        m.others = m.requests;
        assert_eq!(m.others("me@1"), 0);
        assert_eq!(m.others("other@2"), 1);
        // Its own client's and another server's count; this server's do not.
        let m = said(json!({"id": "m", "requests": 4, "forwarded": {"me@1": 2, "other@2": 1}}));
        assert_eq!(m.others("me@1"), 2);
        // A peer that does not say (an older release): what was worked out when it answered.
        let mut m = said(json!({"id": "m", "requests": 1}));
        assert_eq!(m.others("me@1"), 0);
        m.others = 1;
        assert_eq!(m.others("me@1"), 1);
    }

    #[test]
    fn conversation_keys() {
        let chat = |body: &str, session: Option<&str>| {
            let mut r = ApiRequest::post_json("/v1/chat/completions", body);
            r.session = session.map(str::to_string);
            conversation_key(&r, "/v1/chat/completions", "m")
        };
        let first = r#"{"model":"m","messages":[{"role":"system","content":"s"},{"role":"user","content":"a"}]}"#;
        let later = r#"{"model":"m","messages":[{"role":"system","content":"s"},{"role":"user","content":"a"},{"role":"assistant","content":"b"},{"role":"user","content":"c"}]}"#;
        let other = r#"{"model":"m","messages":[{"role":"system","content":"s"},{"role":"user","content":"z"}]}"#;
        assert!(chat(first, None).is_some());
        assert_eq!(chat(first, None), chat(later, None));
        assert_ne!(chat(first, None), chat(other, None));
        // The client's own name for the conversation wins over its content.
        assert_eq!(chat(first, Some("ses_1")), chat(other, Some("ses_1")));
        assert_ne!(chat(first, Some("ses_1")), chat(first, Some("ses_2")));
        let r = ApiRequest::post_json("/v1/embeddings", r#"{"model":"m","input":"x"}"#);
        assert_eq!(conversation_key(&r, "/v1/embeddings", "m"), None);
    }
}
