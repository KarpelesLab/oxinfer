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

pub(super) mod fermion;
pub(super) mod joi;
pub(super) mod skycua;

use super::cluster::{Cluster, link::Link, place};
use super::tls_client::{self, Https, Known, Scheme, Target};
use super::watch::{self, WatchOptions};
use super::{Api, ApiError, ApiRequest, ApiResponse, ApiResult, Kind, Output, activity, learn};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::net::{Shutdown, TcpStream, ToSocketAddrs};
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, RwLock, Weak};
use std::time::{Duration, Instant};

/// The header of a request another oxinfer server forwarded (its value: that server's name for
/// the request, which `POST /v1/cluster/cancel` takes).
pub(crate) const FORWARDED: &str = "X-Oxinfer-Forwarded";

/// The header of a request a member forwarded over a cluster link: how many times it was sent
/// on, this time included ([`ApiRequest::hops`]). A release that does not know it ignores it,
/// and never sends on a request it was forwarded.
pub(crate) const HOPS: &str = "X-Oxinfer-Hops";
/// A forwarded chat request's conversation started then (seconds since the Unix epoch), by the
/// server that took its first turn from the client ([`Plan::started`]): the machine that runs
/// it dates its prompt so when it does not know the conversation itself.
pub(crate) const STARTED: &str = "X-Oxinfer-Conversation-Time";

/// The most times a request is sent on from member to member: the member that took it from
/// its client sends it on (1), and a member it waits on may move it again while it has moved
/// fewer times than this. Each move is to a machine that would answer it clearly sooner
/// ([`offload_decision`]), so it does not come back by itself; this bounds it all the same.
pub(crate) const MAX_HOPS: u8 = 3;

/// Whether a request that was sent on `hops` times may be sent on again.
pub(crate) fn moves_on(hops: u8) -> bool {
    hops < MAX_HOPS
}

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
/// How often a thread that waits for a peer's answer to a request sent on looks whether the
/// request was ended here meanwhile ([`Ended`]): how long a cancel, a client that left or the
/// watch may take to free it when nothing wakes its read.
pub(crate) const LOOK: Duration = Duration::from_millis(250);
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

#[track_caller]
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    // (In the tests: a lock that is never given back is a panic that says where.)
    super::watch::lock(m)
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
            Wire::Plain(s) => super::socket::read(s, buf),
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
    // A service starts outside oxinfer. It can answer inference requests
    // without a native load or a download into the peer's model cache.
    fn external_runtime(&self) -> bool {
        matches!(self.entry["runtime"].as_str(), Some("skycua" | "joi" | "fermion"))
    }

    fn downloaded(&self) -> bool {
        self.loaded || self.entry["on_disk"] == true
    }

    /// Earlier servers ignore unknown image parameters. Only an explicit list for this
    /// exact alias establishes adapter support, including on a standby machine.
    fn offers_loras(&self, ids: &[String]) -> bool {
        ids.is_empty()
            || self.entry["lora_ids"]
                .as_array()
                .is_some_and(|offered| self.entry["kind"] == "image" && ids.iter().all(|id| offered.iter().any(|v| v == id.as_str())))
    }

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
    raw: Arc<Value>,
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
    /// For the tests ([`Peer::hold`]): no poll by the clock, only those asked for.
    #[cfg(test)]
    held: bool,
}

impl Pace {
    /// Whether the polls by the clock are held back (never outside the tests).
    fn held(&self) -> bool {
        #[cfg(test)]
        {
            self.held
        }
        #[cfg(not(test))]
        {
            false
        }
    }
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
    /// The same requests as the watch sees them ([`Peer::watch`]).
    flown: Mutex<HashMap<u64, Arc<Flown>>>,
    /// It took requests and made no progress with them ([`Suspect`]).
    suspect: Mutex<Suspect>,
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

/// Unrounded figures behind a queue comparison. The tier used for routing can
/// promote an idle GPU with a close estimate, so report the original time.
#[derive(Clone, Copy, Debug)]
struct AnswerEstimate {
    score_seconds: f64,
    ready_seconds: f64,
    speed: f64,
    device: &'static str,
    basis: place::Basis,
    gpu_chat: bool,
}

impl AnswerEstimate {
    /// The planner treats two machines above `small_enough` as equally quick
    /// on a small model. That tie-breaker does not cap actual throughput.
    fn finish_seconds(self, candidate: &Cand) -> Option<f64> {
        if !self.speed.is_finite() || self.speed <= 0.0 {
            return None;
        }
        let per = place::POLICY.horizon_request / self.speed;
        Some(if candidate.class == 1 {
            self.ready_seconds + per
        } else {
            loaded_finish(candidate.requests, candidate.parallel, per)
        })
    }
}

/// A machine a request may run on, as [`Peers::plan`] ranks it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Cand {
    /// The machine is draining (see [`Standing::draining`]).
    pub draining: bool,
    /// The machine took requests lately and made no progress with them ([`Suspect`]): used
    /// only when no other machine can take the request.
    pub suspect: bool,
    /// The model does not fit in the machine's memory budget (it would have to be loaded).
    pub never: bool,
    /// 0: loaded with a free session, 1: to load, 2: loaded, the request would wait.
    pub class: u8,
    /// When the request would be answered there, as a step of 25% (the lower, the sooner;
    /// [`finish_step`]): the wait for a session or for the load, then the answer at the speed
    /// expected there ([`Peers::prefer`]). 0 for all when nothing tells them apart, and then
    /// the class decides as before.
    pub finish: u16,
    estimate: Option<AnswerEstimate>,
    /// The requests the model runs at once there.
    pub parallel: usize,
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
            (c.draining, c.suspect, c.never),
            c.finish,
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
    // memory the model does not fit in. (One that made no progress lately stays, last: it is
    // what a request falls back on when the others fail.)
    for skip in [|c: &Cand| c.draining, |c: &Cand| c.never] {
        if cands.iter().any(|c| !skip(c)) {
            cands.retain(|c| !skip(c));
        }
    }
}

/// A time in seconds as a step of 25%: two figures within a quarter of each other are most
/// often the same step, so that figures that move a little between two polls seldom move a
/// request (0 for none; the steps start at 1).
pub(crate) fn finish_step(secs: f64) -> u16 {
    if !secs.is_finite() {
        return u16::MAX;
    }
    (1.0 + (secs.max(0.01) / 0.01).ln() / 1.25f64.ln())
        .floor()
        .clamp(1.0, (u16::MAX - 1) as f64) as u16
}

/// When a request sent now would be answered on a machine that has the model loaded: the
/// requests ahead of it there (`requests` running, `parallel` at once) as whole rounds of
/// `per` seconds each, then its own.
pub(crate) fn loaded_finish(requests: usize, parallel: usize, per: f64) -> f64 {
    let parallel = parallel.max(1);
    let rounds = if requests < parallel {
        0
    } else {
        (requests - parallel) / parallel + 1
    };
    (rounds as f64 + 1.0) * per
}

/// Starting immediately on an idle accelerator wins a close call against
/// queueing for a session. Two close finish times can straddle a rounding
/// boundary in `finish_step`. Compare them before rounding, keeping the normal
/// order for a substantially slower copy or a machine that would need a load.
fn rank_finish(cands: &mut [Cand]) {
    if cands.iter().any(|c| c.estimate.is_none()) {
        return;
    }
    let queued = cands
        .iter()
        .filter(|c| c.class == 2 && !c.suspect && !c.draining && !c.never)
        .filter_map(|c| c.estimate.map(|e| e.score_seconds))
        .reduce(f64::min);
    for c in cands {
        let AnswerEstimate {
            score_seconds: secs,
            gpu_chat,
            ..
        } = c.estimate.unwrap();
        let time = match queued {
            Some(wait) if gpu_chat && c.class == 0 && c.requests == 0 && secs <= wait * 1.25 => wait.min(secs),
            _ => secs,
        };
        c.finish = finish_step(time);
    }
}

/// The tunables of handing a waiting request to another machine ([`Peers::offload`]).
pub(crate) struct Offload {
    /// A request that would start here within this many seconds stays.
    pub soon_s: f64,
    /// What moving a request costs before it runs there (the connection, the request sent
    /// again, its prompt read there instead of here's cache), seconds; and more for each step
    /// of distance ([`Standing::far`]: a link of 1 ms, 10 ms, 100 ms or beyond, reverse links
    /// included, which are the far ones).
    pub move_s: f64,
    pub far_s: f64,
    /// It moves when it would be answered there at least this fraction sooner.
    pub margin: f64,
    /// An answer's length when this machine has seen none of the model's, in tokens.
    pub typical_tokens: u64,
    /// The tokens per second taken when nothing was seen of the model.
    pub unknown_speed: f64,
}

pub(crate) const OFFLOAD: Offload = Offload {
    soon_s: 2.0,
    move_s: 0.5,
    far_s: 0.5,
    margin: 0.25,
    typical_tokens: 256,
    unknown_speed: 10.0,
};

/// Another machine that has the model loaded, as [`offload_decision`] weighs it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Runner {
    pub at: usize,
    /// Its requests of the model (running or waiting), and how many it runs at once.
    pub requests: usize,
    pub parallel: usize,
    /// Tokens per second of one answer there.
    pub speed: f64,
    pub far: u8,
}

/// Where a request that waits here does best: `running` holds the seconds each request that
/// runs here has left, `parallel` how many run at once, `ahead` the requests that wait ahead of
/// this one, `typical` an answer's tokens, `speed` one answer's tokens per second here. The
/// machine of `there` that answers it first and why, when it does so by more than the
/// margin and the request would not start here within [`Offload::soon_s`]; None: it stays.
pub(crate) fn offload_decision(
    running: &[f64],
    parallel: usize,
    ahead: usize,
    typical: f64,
    speed: f64,
    there: &[Runner],
    o: &Offload,
) -> Option<(usize, String)> {
    let per = typical / speed.max(1e-6);
    // The sessions here: when each frees, the requests ahead taking them in turn.
    let mut slots: Vec<f64> = running.to_vec();
    slots.resize(parallel.max(1).max(running.len()), 0.0);
    let mut start = 0.0;
    for k in 0..=ahead {
        let (i, t) = slots
            .iter()
            .copied()
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap_or((0, 0.0));
        if k == ahead {
            start = t;
        } else {
            slots[i] = t + per;
        }
    }
    if start < o.soon_s {
        return None;
    }
    let finish_here = start + per;
    let best = there
        .iter()
        .map(|r| {
            let per_there = typical / r.speed.max(1e-6);
            (
                r,
                o.move_s + o.far_s * r.far as f64 + loaded_finish(r.requests, r.parallel, per_there),
            )
        })
        .min_by(|a, b| a.1.total_cmp(&b.1).then(a.0.at.cmp(&b.0.at)))?;
    (best.1 * (1.0 + o.margin) < finish_here).then(|| {
        (
            best.0.at,
            format!(
                "it would start here in about {start:.0} s and end in {finish_here:.0} s; there in {:.0} s",
                best.1
            ),
        )
    })
}

/// The speed a test gives every answer ([`WatchOptions::offload_speed`]); none outside the
/// tests.
fn fixed_speed(o: &WatchOptions) -> Option<f64> {
    #[cfg(test)]
    {
        o.offload_speed
    }
    #[cfg(not(test))]
    {
        let _ = o;
        None
    }
}

/// The seconds a request that runs here has left, for [`offload_decision`]: what is left of an
/// answer of `typical` tokens (a tenth of one at least, once it is longer than that) at its own
/// tokens per second (`speed` before it has any), and no less than the `idle` seconds it has
/// gone without progress. Without the last, a request that produced nothing was taken to end
/// in `typical / speed` seconds for as long as it produced nothing: with a model seen at
/// thousands of tokens a second, the requests behind it "would start soon" for good, beside a
/// copy with a session free (they left after the watch's minutes, not after seconds). A
/// request that has said nothing for some time is not about to end: it is given that time
/// again.
pub(crate) fn time_left(typical: f64, tokens: u64, rate: Option<f64>, speed: f64, idle: f64) -> f64 {
    let by_rate = (typical - tokens as f64).max(typical * 0.1) / rate.filter(|x| *x > 0.0).unwrap_or(speed);
    by_rate.max(idle)
}

/// One answer's tokens per second here, for [`offload_decision`]: the mean of the answers that
/// run here (`running`), else the recent median of this model here (`recent`), else the mean of
/// what the machines that have it loaded saw there (`there`: a copy that has answered nothing
/// yet is taken to run as they do, as they are taken to run as here when they said nothing),
/// else [`Offload::unknown_speed`]. Before, a copy that had answered nothing took that guess
/// for itself against what the others had seen: a copy of 0.8B just loaded on an RTX 5080,
/// with requests waiting, took itself for 10 tokens/s and sent them back to the member they
/// came from ("start here in about 1100 s ... there in 62 s").
pub(crate) fn speed_here(running: &[f64], recent: Option<f64>, there: &[f64], o: &Offload) -> f64 {
    let mean = |v: &[f64]| (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64);
    mean(running).or(recent).or_else(|| mean(there)).unwrap_or(o.unknown_speed)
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
    /// It made no progress with requests lately ([`Suspect`]).
    pub suspect: bool,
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
    /// When each conversation started (seconds since the Unix epoch, and the tick of its
    /// latest request): the time of the request that opened it.
    started: HashMap<u64, (i64, u64)>,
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
    /// The models whose requests made no progress on this machine ([`Suspect`], by model).
    here: Mutex<HashMap<String, Suspect>>,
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
    /// How many times the request was sent on before it came here ([`ApiRequest::hops`]; 1
    /// for one another member forwarded without saying).
    pub hops: u8,
    /// When the request's conversation started, where this server knows it: it took the
    /// conversation's first turn from the client ([`Peers::started`]), or the server that
    /// forwarded the request says so ([`STARTED`]). The machine that runs the request dates a
    /// conversation it does not know itself with it (the date its chat template or the
    /// default system prompt writes), so that a conversation that moves to another machine
    /// keeps its prompt across a change of day.
    pub started: Option<i64>,
    /// The request counted on the first machine of `order` from the moment it was chosen, so
    /// that requests arriving together do not all see it idle.
    first: Mutex<Option<KeyGuard>>,
}

impl Plan {
    /// The same request handed to machine `at` ([`Peers::offload`]), and here again should
    /// that machine not be reached.
    pub fn moved_to(&self, at: usize) -> Plan {
        Plan {
            order: vec![at, 0],
            model: self.model.clone(),
            key: self.key,
            auto: false,
            user: self.user,
            hops: self.hops,
            started: self.started,
            first: Default::default(),
        }
    }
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
        lock(&self.peer.flown).remove(&self.conn);
    }
}

/// A request sent on to a peer, as the watch sees it ([`Peer::watch`]).
pub(crate) struct Flown {
    /// The request's name on the peer.
    name: String,
    /// Its connection, to end it.
    stream: Mutex<Option<TcpStream>>,
    started: Instant,
    /// 0: no response head yet; 1: the head, nothing of the answer; 2: part of the answer.
    phase: AtomicU8,
    /// When part of the answer last arrived.
    answer: Mutex<Instant>,
    /// Why it was ended: the peer made no progress with it, or stopped answering.
    ended: Mutex<Option<String>>,
    /// Its connection was ended from here (a cancel, a client that left, the request taken
    /// from its thread): the thread that reads it stops waiting ([`Flown::over`]).
    cut: AtomicBool,
    /// Its kind reports progress ([`watch::reports`]).
    reports: bool,
    /// The request here that was sent on (None: not a request of the activity's).
    task: Option<String>,
}

impl Flown {
    /// Ends the request's connection, for `why` (the thread that reads it then goes on:
    /// [`Peers::forward`]). False when it was ended already.
    fn end(&self, why: &str) -> bool {
        let mut e = lock(&self.ended);
        if e.is_some() {
            return false;
        }
        *e = Some(why.to_string());
        drop(e);
        if let Some(s) = lock(&self.stream).as_ref() {
            cut(s);
        }
        true
    }

    /// The request was ended here, for a reason ([`Flown::end`]) or by its connection
    /// ([`Flown::cut`]): what the thread that waits for its answer asks ([`Ended`]).
    fn over(&self) -> bool {
        self.cut.load(Ordering::Relaxed) || lock(&self.ended).is_some()
    }

    fn ended(&self) -> Option<String> {
        lock(&self.ended).clone()
    }

    /// Part of the answer arrived.
    fn answered(&self) {
        *lock(&self.answer) = Instant::now();
        self.phase.store(2, Ordering::Relaxed);
    }
}

/// A machine that took requests and made no progress with them: avoided, while another can
/// take a request, until `until`. Each time in a row doubles how long (up to sixteen times
/// [`WatchOptions::suspect`]); it ends early when the machine is seen to generate again, and
/// the count starts again when a request sent to it is answered.
#[derive(Default)]
pub(crate) struct Suspect {
    until: Option<Instant>,
    strikes: u32,
    why: String,
    /// The tokens the machine had generated when it was marked (None: it does not say).
    tokens: Option<u64>,
}

impl Suspect {
    fn on(&self) -> bool {
        self.until.is_some_and(|t| Instant::now() < t)
    }

    /// Marks it; returns for how long.
    fn mark(&mut self, base: Duration, why: &str, tokens: Option<u64>) -> Duration {
        self.strikes = (self.strikes + 1).min(5);
        let d = base * (1 << (self.strikes - 1));
        (self.until, self.why, self.tokens) = (Some(Instant::now() + d), why.to_string(), tokens);
        d
    }

    fn json(&self) -> Value {
        match self.until.map(|t| t.saturating_duration_since(Instant::now())) {
            Some(left) if !left.is_zero() => json!({"why": self.why, "secs_left": left.as_secs_f64().ceil(), "strikes": self.strikes}),
            _ => Value::Null,
        }
    }
}

/// Ends a connection another thread may be waiting on for a peer's answer.
///
/// Not what frees that thread: where the system wakes a read on a socket that is shut down
/// (Linux, macOS) the thread goes on at once, and where it does not (Windows, whose blocked
/// `recv` only ends when the other side closes, or when the system gives up a half-closed
/// connection after two minutes) the thread finds out by asking, every [`LOOK`] ([`Ended`]).
/// Before that, a request cancelled on a Windows front that had sent it on to a peer, and
/// whose answer is not streamed (the peer does not look at the connection while it computes),
/// went on for those two minutes, here and on the peer.
pub(crate) fn cut(s: &TcpStream) {
    // (The tests' Windows: nothing wakes the read.)
    #[cfg(test)]
    if DEAF.with(std::cell::Cell::get) {
        return;
    }
    let _ = s.shutdown(Shutdown::Both);
}

#[cfg(test)]
thread_local! {
    /// What this thread ends is ended as on Windows: shutting a connection down wakes no
    /// read that waits on it ([`cut`]).
    pub(crate) static DEAF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether the request a connection carries was ended here while its answer is waited for: the
/// read then ends with an error instead of waiting on ([`Watched`]).
pub(crate) type Ended = Arc<dyn Fn() -> bool + Send + Sync>;

/// A connection one thread reads and another may end: a copy of its socket to shut down, and
/// the flag the reader looks at ([`Watched`], through [`Cut::ended`]) where shutting the socket
/// down wakes nobody ([`cut`]). For the connections that are not a forwarded request's (which
/// has its [`Flown`]): those a member opened to this node, and the two ends of a split model.
pub(crate) struct Cut {
    tcp: TcpStream,
    flag: Arc<AtomicBool>,
}

impl Cut {
    pub(crate) fn of(tcp: &TcpStream) -> std::io::Result<Cut> {
        Ok(Cut {
            tcp: tcp.try_clone()?,
            flag: Arc::default(),
        })
    }

    /// What the thread that reads the connection asks.
    pub(crate) fn ended(&self) -> Ended {
        let flag = self.flag.clone();
        Arc::new(move || flag.load(Ordering::Relaxed))
    }

    /// Ends the connection: its reader stops within [`LOOK`], at once where the system wakes it.
    pub(crate) fn cut(&self) {
        self.flag.store(true, Ordering::Relaxed);
        cut(&self.tcp);
    }

    /// Whether anything still reads the connection (something holds what [`Cut::ended`] gave):
    /// one nobody reads is only a descriptor kept open.
    pub(crate) fn read(&self) -> bool {
        Arc::strong_count(&self.flag) > 1
    }
}

/// A connection as it is read by a thread another may want to stop: with `ended`, a read that
/// waits looks every [`LOOK`] (the socket's read timeout, which whoever makes this sets)
/// whether the connection was ended here, and no read begins once it was. `limit`: the longest
/// one read waits for its first byte, which the socket's read timeout said before it was
/// [`LOOK`] (None: for as long as it takes). Without `ended` it reads as what it wraps.
pub(crate) struct Watched<R = Wire> {
    pub(crate) wire: R,
    pub(crate) ended: Option<Ended>,
    pub(crate) limit: Option<Duration>,
}

impl<R: Read> Read for Watched<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let Some(ended) = &self.ended else {
            return self.wire.read(buf);
        };
        let began = self.limit.map(|_| Instant::now());
        loop {
            if ended() {
                return Err(io_err("the connection was ended here"));
            }
            match self.wire.read(buf) {
                // (Nothing came within `LOOK`. The TLS wires keep what they had read of a
                // record: the next read goes on from there.)
                Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted) => {
                    if let (Some(limit), Some(began)) = (self.limit, began)
                        && began.elapsed() >= limit
                    {
                        return Err(std::io::Error::new(
                            ErrorKind::TimedOut,
                            format!("nothing came within {:.0} s", limit.as_secs_f32()),
                        ));
                    }
                }
                r => return r,
            }
        }
    }
}

impl<R: Write> Write for Watched<R> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.wire.write(buf)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.wire.flush()
    }
}

/// Why a request sent on to a peer has no answer ([`Peers::forward`]).
pub(crate) enum Lost {
    /// The peer could not be reached, or refused the key, before the request was sent:
    /// another machine may take it.
    Unreachable,
    /// The peer took the request and nothing of an answer came: it made no progress (`true`),
    /// or its connection ended. Another machine may take it; else the error is the client's.
    Silent(bool, ApiError),
    /// The request's own error.
    Failed(ApiError),
}

/// What goes on with a streamed answer that ended before its first part: the request on the
/// machines left ([`super::Api`]'s `run`), written to the same sink.
pub(crate) type Rest = super::Producer;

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
    r: BufReader<Watched>,
    framing: Framing,
    /// The peer closes the connection after this response.
    close: bool,
}

fn read_line(r: &mut BufReader<Watched>) -> std::io::Result<String> {
    let mut line = Vec::new();
    r.by_ref().take(16 << 10).read_until(b'\n', &mut line)?;
    if !line.ends_with(b"\n") {
        return Err(io_err("the connection ended in a header"));
    }
    Ok(String::from_utf8_lossy(&line).trim_end().to_string())
}

/// Sends a request and reads the response's head. `ended`: asked while the response is waited
/// for, its head and its body ([`Watched`]; the socket's read timeout is then [`LOOK`]).
fn request(
    mut s: Wire,
    method: &str,
    target: &str,
    headers: &[(&str, &str)],
    body: impl AsRef<[u8]>,
    ended: Option<Ended>,
) -> std::io::Result<Reply> {
    let bytes = body.as_ref();
    let mut head = format!("{method} {target} HTTP/1.1\r\nContent-Length: {}\r\n", bytes.len());
    for (k, v) in headers {
        // (Header values come from this server's options and the client's request line.)
        if !v.contains(['\r', '\n']) {
            head.push_str(&format!("{k}: {v}\r\n"));
        }
    }
    head.push_str("\r\n");
    // Coalesce small requests. Large uploads already fill a TLS record.
    // An owned body can be freed before a long wait for the response head.
    if bytes.len() < 16 << 10 {
        let mut out = head.into_bytes();
        out.extend_from_slice(bytes);
        s.write_all(&out)?;
    } else {
        s.write_all(head.as_bytes())?;
        s.write_all(bytes)?;
    }
    drop(body);
    let mut r = BufReader::with_capacity(
        64 << 10,
        Watched {
            wire: s,
            ended,
            limit: None,
        },
    );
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
        (matches!(self.framing, Framing::Done) && !self.close && self.r.buffer().is_empty()).then(|| self.r.into_inner().wire)
    }

    fn read_all(&mut self, cap: usize) -> std::io::Result<Vec<u8>> {
        let large = || std::io::Error::new(ErrorKind::FileTooLarge, format!("the peer's response is larger than {cap} bytes"));
        if matches!(self.framing, Framing::Length(n) if n > cap) {
            return Err(large());
        }
        let mut out = Vec::new();
        while self.read(&mut out)? {
            if out.len() > cap {
                return Err(large());
            }
        }
        Ok(out)
    }
}

/// The most bytes a whole (not streamed) answer to a request for `path` with the body `body`
/// may have, a peer's as this server's own: the largest answer the endpoint gives within the
/// server's limits, with room to spare. A peer that sends more is broken or hostile, and what
/// it sent is not held.
///
/// * Images (`/v1/images/generations`, `/v1/images/edits`): `n` (1 to 10; 10 when the body is
///   not JSON) PNG files in base64 of 4096 x 4096 pixels at the most, 72 MiB each: an RGB PNG
///   of that size is 48 MiB stored without compression (64 MiB in base64), and one of noise
///   does not compress (a generated 1024 x 1024 picture is 1.5 MB, 2 MB in base64).
/// * Depth, speech and voice isolation (an answer as large as the image or the audio it was
///   asked for, which the request does not bound): 1 GiB, 93 minutes of 48 kHz float32 audio
///   or the depth of a 90-megapixel image with the float32 depth included.
/// * Embeddings: 512 MiB, the 2048 inputs a request may have of 8192 dimensions in JSON
///   (about 20 bytes a number: 335 MB).
/// * Chat and completions: 256 MiB, 100,000 tokens with the 20 most likely tokens of each
///   (about 2.3 KB a token in JSON).
/// * Anything else (transcripts, OCR, decisions, perturbations, errors): 64 MiB.
pub(crate) fn answer_cap(path: &str, body: &[u8]) -> usize {
    const MIB: usize = 1 << 20;
    match path {
        "/v1/images/generations" | "/v1/images/edits" => {
            let n = serde_json::from_slice::<Value>(body)
                .ok()
                .map_or(10, |v| v.get("n").and_then(Value::as_u64).unwrap_or(1).clamp(1, 10) as usize);
            n * 72 * MIB + MIB
        }
        "/v1/images/world"
        | "/v1/images/depth"
        | "/v1/images/segment"
        | "/v1/audio/speech"
        | "/v1/audio/isolations"
        | "/v1/audio/separations"
        | "/v1/audio/segments" => 1024 * MIB,
        "/v1/embeddings" => 512 * MIB,
        "/v1/chat/completions" | "/v1/messages" | "/v1/responses" | "/v1/completions" => 256 * MIB,
        _ => 64 * MIB,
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
    let mut r = request(w, method, target, headers, body, None)?;
    let body = r.read_all(cap)?;
    Ok((r.status, body, r.into_idle()))
}

/// A binary request on a freshly authenticated cluster link. Preserve
/// the member's status and content type, including for a file download.
pub(super) fn call_member(
    link: Link,
    method: &str,
    target: &str,
    headers: &[(&str, &str)],
    body: &[u8],
    cap: usize,
) -> std::io::Result<ApiResponse> {
    let mut reply = member_request(link, method, target, headers, body)?;
    let bytes = reply.read_all(cap)?;
    Ok(ApiResponse::new(reply.status, reply.content_type, bytes))
}

fn member_request(link: Link, method: &str, target: &str, headers: &[(&str, &str)], body: &[u8]) -> std::io::Result<Reply> {
    link.tcp().set_read_timeout(Some(Duration::from_secs(120)))?;
    request(Wire::Tls(Box::new(link)), method, target, headers, body, None)
}

/// Relay a job's event stream without buffering its lifetime of progress
/// events. Errors still reach the client as ordinary HTTP responses.
pub(super) fn member_events(link: Link, target: &str, headers: &[(&str, &str)]) -> std::io::Result<Output> {
    let mut reply = member_request(link, "GET", target, headers, &[])?;
    if reply.status != 200 || !reply.content_type.starts_with("text/event-stream") {
        let bytes = reply.read_all(1 << 20)?;
        return Ok(Output::Full(ApiResponse::new(reply.status, reply.content_type, bytes)));
    }
    Ok(Output::Stream {
        content_type: reply.content_type.clone(),
        producer: Box::new(move |sink| {
            let mut buf = Vec::new();
            while let Ok(true) = reply.read(&mut buf) {
                if !sink(&buf) {
                    break;
                }
                buf.clear();
            }
        }),
    })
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
    let mut r = request(w, method, target, &headers, body, None)?;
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
            flown: Mutex::new(HashMap::new()),
            suspect: Mutex::new(Suspect::default()),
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
                    #[cfg(test)]
                    held: false,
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
                    if p.want > p.begun || (now >= due && !p.held()) {
                        break;
                    }
                    // (Held by a test past the time: until it is let go, or asked.)
                    let pause = due.checked_duration_since(now).filter(|d| !d.is_zero()).unwrap_or(POLL);
                    p = beat.cv.wait_timeout(p, pause).unwrap_or_else(|e| e.into_inner()).0;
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

    /// Since when it does not answer, by the clock of the poll that found out (None: it answers).
    #[cfg(test)]
    pub(crate) fn silent_since(&self) -> Option<Instant> {
        lock(&self.st).silent_since
    }

    /// How long ago its state was last heard, in a poll's answer or with a poll of its own.
    #[cfg(test)]
    pub(crate) fn heard_ago(&self) -> Option<Duration> {
        lock(&self.st).seen.map(|t| t.elapsed())
    }

    /// For the tests: while `on`, the peer is polled when a poll is asked for ([`Peer::kick`]:
    /// a change to tell, a decision that needs its state) and never because the time has come.
    /// What a test then counts or reads is what the server did, not what the clock did
    /// meanwhile on a machine that took its time.
    #[cfg(test)]
    pub(crate) fn hold(&self, on: bool) {
        lock(&self.beat.st).held = on;
        self.beat.cv.notify_all();
    }

    /// Whether no poll that was asked for is waiting or under way.
    #[cfg(test)]
    pub(crate) fn at_rest(&self) -> bool {
        let p = lock(&self.beat.st);
        p.want <= p.done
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
    /// Read many fields from one advert without copying the full list of
    /// models and files under the peer lock. Updates replace the whole advert.
    pub(super) fn snapshot(&self) -> Option<Arc<Value>> {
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
    /// says whether the peer took a connection. `ended`: whether the request was ended on
    /// purpose (a cancel, the watch). It is asked while the response is waited for, the body
    /// after the head too, every [`LOOK`], instead of `answer_in`: the wait then ends by an
    /// error, whether or not the system wakes a read on a connection that is shut down
    /// ([`cut`]). And a request that was ended is not sent again on another connection.
    #[allow(clippy::too_many_arguments)]
    fn exchange(
        &self,
        method: &str,
        target: &str,
        headers: &[(&str, &str)],
        body: &[u8],
        answer_in: Option<Duration>,
        each: &mut dyn FnMut(&TcpStream),
        ended: Option<&Ended>,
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
                .set_read_timeout(if ended.is_some() { Some(LOOK) } else { answer_in })
                .and_then(|()| request(s, method, target, headers, body, ended.cloned()));
            match r {
                Ok(r) => return Ok(r),
                // A kept connection the peer had closed: once more on a new one.
                Err(_) if !fresh && !ended.is_some_and(|e| e()) => {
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
        let suspect = self.is_suspect();
        let st = lock(&self.st);
        let info = st.info.as_ref().filter(|_| st.up)?;
        Some(Standing {
            draining: info.raw.pointer("/node/draining").and_then(Value::as_bool) == Some(true),
            suspect,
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
        if let Ok(mut r) = self.exchange(
            "POST",
            "/v1/cluster/cancel",
            &headers,
            body.as_bytes(),
            Some(ANSWER),
            &mut |_| {},
            None,
        ) {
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
        let mut r = self.exchange("GET", "/v1/cluster", &headers, &[], Some(ANSWER), &mut |_| {}, None)?;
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
        let mut r = self.exchange(
            "POST",
            "/v1/cluster/gossip",
            &headers,
            body.as_bytes(),
            Some(ANSWER),
            &mut |_| {},
            None,
        )?;
        let out = r.read_all(4 << 20).map_err(|e| (true, e))?;
        let status = r.status;
        self.keep(r);
        Ok((status, out))
    }

    /// Ends the requests sent on to it, which will get no answer: it left, or stopped
    /// answering. (Each goes on to another machine when nothing of its answer went out.)
    pub(crate) fn end_flights(&self) {
        let flown: Vec<Arc<Flown>> = lock(&self.flown).values().cloned().collect();
        for f in flown {
            f.end("it stopped answering");
        }
        for s in lock(&self.conns).values() {
            cut(s);
        }
    }

    /// Whether it made no progress with requests lately, and is still avoided for it.
    pub(crate) fn is_suspect(&self) -> bool {
        lock(&self.suspect).on()
    }

    /// `suspect` of the cluster's view: why, for how long still, how many times in a row.
    pub(crate) fn suspect_json(&self) -> Value {
        lock(&self.suspect).json()
    }

    /// The tokens it said it has generated since it started.
    fn tokens_total(&self) -> Option<u64> {
        lock(&self.st)
            .info
            .as_ref()
            .and_then(|i| i.raw.pointer("/load/tokens_total").and_then(Value::as_u64))
    }

    /// It made no progress with a request: avoided for a while ([`Suspect`]).
    fn mark_suspect(&self, base: Duration, why: &str) {
        let tokens = self.tokens_total();
        let label = self.label();
        let d = lock(&self.suspect).mark(base, why, tokens);
        eprintln!(
            "[WARNING: {label} made no progress with a request ({why}): requests avoid it for {:.0} s while another machine can take them]",
            d.as_secs_f64()
        );
    }

    /// A request sent to it was answered: it is trusted again.
    fn proved(&self) {
        let mut s = lock(&self.suspect);
        if s.strikes > 0 || s.until.is_some() {
            *s = Suspect::default();
        }
    }

    /// The requests sent on to it that make no progress, each with why ([`Peers::watch`]), by
    /// what it says of them in its state (`work`: one row per request another server sent it,
    /// with its stage, its tokens and the time since its last sign of progress) and by the
    /// bytes of their answers. Nothing while it does not answer its polls (the requests end
    /// then by [`STALLED`]), and nothing for a peer that does not say what it works on (a
    /// release before this).
    ///
    /// Also: a suspect peer that is seen to generate tokens again is trusted again.
    fn watch(&self, o: &WatchOptions) -> Vec<(Arc<Flown>, String)> {
        let flown: Vec<Arc<Flown>> = lock(&self.flown).values().cloned().collect();
        let (work, seen, tokens) = {
            let st = lock(&self.st);
            let Some(info) = st.info.as_ref().filter(|_| st.up) else {
                return Vec::new();
            };
            let (Some(work), Some(seen)) = (info.raw.get("work").and_then(Value::as_array).cloned(), st.seen) else {
                return Vec::new();
            };
            (work, seen, info.raw.pointer("/load/tokens_total").and_then(Value::as_u64))
        };
        {
            let mut s = lock(&self.suspect);
            if s.on() && matches!((s.tokens, tokens), (Some(then), Some(now)) if now > then) {
                s.until = None;
                drop(s);
                if self.log {
                    eprintln!("[{} generates again: requests go to it as before]", self.label());
                }
            }
        }
        let age = seen.elapsed().as_secs_f64();
        // (The tests' clock: what the peer says it waited in a hook of theirs, and nothing for
        // the time since it said so, which is the machine's.)
        #[cfg(test)]
        let age = if o.hook_clock { 0.0 } else { age };
        let mut out = Vec::new();
        for f in flown {
            if f.ended().is_some() {
                continue;
            }
            let row = work
                .iter()
                .find(|w| w.get("origin").and_then(Value::as_str) == Some(f.name.as_str()));
            let Some(w) = row else {
                // It took the connection, and the request never became one of its requests.
                // (Its state must be of after the request was sent, by a margin: the request
                // is listed when its key is checked, a moment after it arrives.)
                if f.phase.load(Ordering::Relaxed) == 0
                    && let Some(limit) = o.accept
                    && f.started.elapsed() > limit
                    && seen.saturating_duration_since(f.started) > limit / 2
                {
                    let secs = f.started.elapsed().as_secs_f64();
                    out.push((f, format!("it took the request {secs:.0} s ago and never listed it")));
                }
                continue;
            };
            if !f.reports {
                continue;
            }
            let stage = w.get("stage").and_then(Value::as_str).unwrap_or("generating");
            let tokens = w.get("tokens").and_then(Value::as_u64).unwrap_or(0);
            let said = w.get("idle_ms").and_then(Value::as_f64).unwrap_or(0.0) / 1e3 + age;
            // (Part of the answer that arrived is progress too.)
            let idle = if f.phase.load(Ordering::Relaxed) == 2 {
                said.min(lock(&f.answer).elapsed().as_secs_f64())
            } else {
                said
            };
            if o.limit(stage, tokens).is_some_and(|l| idle > l.as_secs_f64()) {
                let what = match (stage, tokens) {
                    ("generating" | "starting", 0) => "no first token".to_string(),
                    ("generating", n) => format!("no token after the first {n}"),
                    (s, _) => format!("{s}, and nothing new"),
                };
                out.push((f, format!("{what} for {idle:.0} s")));
            }
        }
        out
    }

    /// What the peer says of request `task` of this server, which was sent on to it: its
    /// stage there, its tokens, and the seconds without progress that count there (for one
    /// that waits for its model, those of the requests ahead of it), with the time since the
    /// peer said so. None when it was not sent to this peer, or the peer has not listed it.
    fn relayed(&self, task: &str) -> Option<(String, u64, f64)> {
        let name = lock(&self.flown)
            .values()
            .find(|f| f.task.as_deref() == Some(task) && f.ended().is_none())
            .map(|f| f.name.clone())?;
        let st = lock(&self.st);
        let (info, seen) = (st.info.as_ref().filter(|_| st.up)?, st.seen?);
        let w = info
            .raw
            .get("work")?
            .as_array()?
            .iter()
            .find(|w| w.get("origin").and_then(Value::as_str) == Some(name.as_str()))?;
        Some((
            w.get("stage").and_then(Value::as_str)?.to_string(),
            w.get("tokens").and_then(Value::as_u64).unwrap_or(0),
            w.get("idle_ms").and_then(Value::as_f64).unwrap_or(0.0) / 1e3 + seen.elapsed().as_secs_f64(),
        ))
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

/// The public list is the union across copies, never the paths from a node's load options.
/// A peer can run a request only if its own advertisement has the whole selection.
pub(super) fn merge_lora_ids(model: &mut Value, advert: &Value) {
    let Some(ids) = advert["lora_ids"].as_array() else { return };
    let all: std::collections::BTreeSet<_> = ids
        .iter()
        .chain(model["lora_ids"].as_array().into_iter().flatten())
        .filter_map(Value::as_str)
        .filter(|id| super::media::valid_lora_id(id))
        .collect();
    if !all.is_empty() {
        model["lora_ids"] = json!(all);
    }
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
                // (Another machine's counts, added to here: bounded where they are read.)
                requests: m.get("requests").and_then(Value::as_u64).unwrap_or(0).min(u32::MAX as u64) as usize,
                others: 0,
                parallel: m.get("parallel").and_then(Value::as_u64).unwrap_or(1).clamp(1, u32::MAX as u64) as usize,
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
        raw: Arc::new(v.clone()),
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

/// A count may use a conversation's date and choice of machine. It must not
/// start a conversation or claim to have built the prompt cache there.
fn counting(path: &str) -> bool {
    matches!(
        path,
        "/v1/messages/count_tokens" | "/v1/responses/input_tokens" | "/v1/tokenize" | "/v1/detokenize"
    )
}

/// Derive the routing key and whether this is a continuation from a single
/// history. Explicit session names also route requests without a history.
fn conversation(req: &ApiRequest, path: &str, model: &str) -> (Option<u64>, Option<bool>) {
    let mut h = 0xcbf29ce484222325u64;
    fnv(&mut h, model.as_bytes());
    let named = learn::session_name(req.session.as_deref()).map(|name| {
        fnv(&mut h, b"session");
        fnv(&mut h, name.as_bytes());
        h
    });
    let responses = matches!(path, "/v1/responses" | "/v1/responses/input_tokens");
    if !(responses
        || matches!(
            path,
            "/v1/chat/completions" | "/v1/messages" | "/v1/messages/count_tokens" | "/v1/tokenize"
        ))
    {
        return (named, None);
    }
    let Ok(body) = serde_json::from_slice::<Value>(&req.body) else {
        return (named, None);
    };
    let converted;
    let messages = if responses {
        let Ok(items) = super::openai::responses::history(&body) else {
            return (named, None);
        };
        converted = items;
        &converted
    } else if let Some(items) = body["messages"].as_array() {
        items
    } else {
        return (named, None);
    };
    let continued = messages
        .iter()
        .any(|m| matches!(m["role"].as_str(), Some("assistant" | "tool" | "function")));
    if named.is_some() || messages.is_empty() {
        return (named, Some(continued));
    }
    // The system prompt and the first non-system message are repeated on later turns.
    if !responses && let Some(sys) = body.get("system") {
        fnv(&mut h, sys.to_string().as_bytes());
    }
    for m in messages {
        fnv(&mut h, m.to_string().as_bytes());
        if !matches!(m["role"].as_str(), Some("system" | "developer")) {
            break;
        }
    }
    (Some(h), Some(continued))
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
            here: Mutex::new(HashMap::new()),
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
    pub(crate) fn peers(&self) -> Vec<Arc<Peer>> {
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

    /// One look of the watch ([`watch::tick`]) at the requests sent on to the peers: one that
    /// makes no progress ([`Peer::watch`]) has its connection ended, and its peer is avoided
    /// for a while.
    pub(crate) fn watch(&self, o: &WatchOptions) {
        for p in self.peers().iter().filter(|p| !p.is_gone()) {
            let mut marked = false;
            for (f, why) in p.watch(o) {
                if f.end(&why) && !std::mem::replace(&mut marked, true) {
                    p.mark_suspect(o.suspect, &why);
                }
            }
        }
    }

    /// A request for `model` made no progress on this machine and was handed over: requests
    /// for it avoid this machine for a while, as they avoid a peer ([`Suspect`]).
    pub(crate) fn mark_here(&self, model: &str, base: Duration, why: &str) {
        let d = lock(&self.here).entry(model.to_string()).or_default().mark(base, why, None);
        eprintln!(
            "[WARNING: {model} made no progress here ({why}): its requests avoid this machine for {:.0} s while another can take them]",
            d.as_secs_f64()
        );
    }

    /// A request for `model` produced part of its answer here: this machine is trusted with
    /// it again.
    pub(crate) fn proved_here(&self, model: &str) {
        let mut h = lock(&self.here);
        if h.remove(model).is_some_and(|s| s.on()) && self.log {
            eprintln!("[{model} generates here again]");
        }
    }

    /// How many times in a row requests for `model` were handed over from this machine for
    /// making no progress here (it stays after the time the machine is avoided for).
    #[cfg(test)]
    pub(crate) fn strikes_here(&self, model: &str) -> u32 {
        lock(&self.here).get(model).map_or(0, |s| s.strikes)
    }

    fn suspect_here(&self, model: &str) -> bool {
        lock(&self.here).get(model).is_some_and(Suspect::on)
    }

    /// The models of this machine that requests avoid now, for `GET /v1/cluster`.
    pub(crate) fn suspects_here_json(&self) -> Value {
        Value::Object(
            lock(&self.here)
                .iter()
                .filter(|(_, s)| s.on())
                .map(|(m, s)| (m.clone(), s.json()))
                .collect(),
        )
    }

    /// The name of machine `at` of a plan, for the log (0: this one).
    pub(crate) fn label_of(&self, at: usize) -> String {
        match at {
            0 => "this machine".to_string(),
            i => self.peers().get(i - 1).map_or_else(|| "?".into(), |p| p.label()),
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
    pub fn models(&self, user: bool) -> Vec<(String, Value, Vec<String>)> {
        let mut out: Vec<(String, Value, Vec<String>)> = Vec::new();
        let mut by_id = HashMap::<String, usize>::new();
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
                let entry = match by_id.get(&m.id) {
                    Some(&idx) => {
                        let (_, entry, at) = &mut out[idx];
                        at.push(name.clone());
                        entry
                    }
                    None => {
                        let mut entry = m.entry.clone();
                        entry.as_object_mut().unwrap().remove("lora_ids");
                        by_id.insert(m.id.clone(), out.len());
                        out.push((m.id.clone(), entry, vec![name.clone()]));
                        &mut out.last_mut().unwrap().1
                    }
                };
                if !user || m.downloaded() {
                    merge_lora_ids(entry, &m.entry);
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

    /// The requests of `model` counted on this machine: those that run here and those chosen
    /// for it that have not reached it yet.
    #[cfg(test)]
    pub(crate) fn counted_here(&self, model: &str) -> usize {
        lock(&self.local).get(model).copied().unwrap_or(0)
    }

    /// Whether a machine that answers lists model `id` and has it loaded or on its disk (what a
    /// user key may use there). A peer that does not say whether the files are on its disk (an
    /// older release) counts only while the model is loaded.
    pub fn has_downloaded(&self, id: &str) -> bool {
        self.peers()
            .iter()
            .any(|p| !p.is_gone() && p.model(id).is_some_and(|m| m.downloaded()))
    }

    pub fn user_can_use(&self, id: &str) -> bool {
        self.peers()
            .iter()
            .any(|p| !p.is_gone() && p.model(id).is_some_and(|m| m.downloaded() || m.external_runtime()))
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

    /// The first turn dates a conversation. A count only consults a
    /// known date on a continuation, even when the opening matches.
    fn route_conversation(&self, req: &ApiRequest, path: &str, model: &str, now: i64) -> (Option<u64>, Option<i64>) {
        let (key, continued) = conversation(req, path, model);
        let (Some(k), Some(continued)) = (key, continued) else {
            return (key, None);
        };
        if counting(path) {
            let known = if continued {
                lock(&self.routes).started.get(&k).map(|v| v.0)
            } else {
                None
            };
            return (key, known);
        }
        (key, self.started(k, continued, now))
    }

    fn started(&self, key: u64, continued: bool, now: i64) -> Option<i64> {
        let mut r = lock(&self.routes);
        r.tick += 1;
        let tick = r.tick;
        if continued {
            let known = r.started.get_mut(&key)?;
            known.1 = tick;
            return Some(known.0);
        }
        r.started.insert(key, (now, tick));
        if r.started.len() > MEMORY {
            // The older half goes.
            let mut ticks: Vec<u64> = r.started.values().map(|v| v.1).collect();
            ticks.sort_unstable();
            let cut = ticks[ticks.len() / 2];
            r.started.retain(|_, v| v.1 > cut);
        }
        Some(now)
    }

    /// Where a request runs (None: here, as if there were no other machine). `user`: the
    /// request is a user key's, and goes only where the model is loaded or on disk.
    pub fn plan(self: &Arc<Self>, api: &Api, req: &ApiRequest, path: &str, user: bool) -> ApiResult<Option<Plan>> {
        let list = self.peers();
        if !list.iter().any(|p| !p.is_gone())
            || !req.method.eq_ignore_ascii_case("POST")
            || super::openai::responses::store::local(req, path)
            || path.starts_with("/v1/videos")
            || path.starts_with("/v1/cluster/")
        {
            return Ok(None);
        }
        if req.forwarded.is_some() {
            return Ok(self.plan_forwarded(api, req, path, user));
        }
        let Some(name) = super::requested_model(req) else { return Ok(None) };
        let loras = super::media::requested_loras(req, path)?;
        // What the members said a while ago is asked again first.
        self.freshen(api);
        // (`MODEL@PROFILE`, unless a machine lists that very name.)
        let listed = |id: &str| api.models.lookup(id).is_some() || list.iter().any(|p| p.model(id).is_some());
        let (model, profile) = match learn::base_model(&name) {
            base if loras.is_empty() && base != name && !listed(&name) => (base.to_string(), Some(name[base.len() + 1..].to_string())),
            _ => (name.clone(), None),
        };
        let local = api.models.status().into_iter().find(|m| m.spec.id == model).filter(|m| {
            if loras.is_empty() {
                return true;
            }
            let ids = api.models.sd_lora_ids(&m.spec.id);
            loras.iter().all(|id| ids.contains(&id.as_str())) && (!user || m.loaded || api.models.downloaded(&m.spec))
        });
        // Send screenshots only to peers that advertised the policy for this ID.
        let remote: Vec<Option<PeerModel>> = list
            .iter()
            .map(|p| {
                p.model(&model)
                    .filter(|m| loras.is_empty() || !user || m.downloaded())
                    .filter(|m| (path != "/v1/cua/act" || m.entry["runtime"] == "skycua") && m.offers_loras(&loras))
            })
            .collect();
        if local.is_none() && remote.iter().all(Option::is_none) {
            // Never fall back to auto-listing a bare checkpoint or forwarding to an
            // older release that would silently generate without the adapters.
            if !loras.is_empty() {
                return Err(ApiError::bad("No available server has this model with every requested LoRA. Choose IDs from lora_ids registered together on one server.").param("loras"));
            }
            // Only a peer that does not answer now has it: an error that says so, not a 404.
            if list.iter().any(|p| p.had(&model)) {
                return Ok(Some(Plan {
                    order: Vec::new(),
                    model,
                    key: None,
                    auto: false,
                    user,
                    hops: 0,
                    started: None,
                    first: Default::default(),
                }));
            }
            return Ok(self.plan_auto(api, req, path, &model, user));
        }
        // Listed here alone: here, as without peers; in a cluster, a plan of this machine all
        // the same, so that a request that waits here may still go to a copy of the model
        // another member loads meanwhile ([`Peers::offload`]).
        if remote.iter().all(Option::is_none) && (api.cluster.others() == 0 || profile.is_some()) {
            return Ok(None);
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
            let Some(at) = all.clone().find(|&i| has(i)).or_else(|| all.clone().find(|&i| lists(i))) else {
                return Ok(None);
            };
            return Ok(Some(Plan {
                order: vec![at],
                model,
                key: None,
                auto: false,
                user,
                hops: 0,
                started: None,
                first: Default::default(),
            }));
        }
        let (key, started) = self.route_conversation(req, path, &model, api.opts.prompt_clock.now());
        // One request at a time from here to its count on the machine chosen.
        let _one = lock(&self.planning);
        let mut cands = self.listed_candidates(api, &list, &model, local.as_ref(), &remote, user);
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
                && let Some(pos) = cands.iter().position(|c| c.at == at && c.class == 0 && !c.suspect)
            {
                let c = cands.remove(pos);
                cands.insert(0, c);
            }
        }
        let order: Vec<usize> = cands.into_iter().map(|c| c.at).collect();
        let key = key.filter(|_| !counting(path));
        let first = order.first().map(|&at| self.guard(key, at, &model));
        Ok(Some(Plan {
            order,
            model,
            key,
            auto: false,
            user,
            hops: 0,
            started,
            first: Mutex::new(first),
        }))
    }

    /// Candidates for a fresh request, before conversation affinity and reservation.
    /// The operator's preview follows this very path without claiming a slot.
    fn listed_candidates(
        &self,
        api: &Api,
        list: &[Arc<Peer>],
        model: &str,
        local: Option<&super::registry::EntryStatus>,
        remote: &[Option<PeerModel>],
        user: bool,
    ) -> Vec<Cand> {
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
        if let Some(m) = local {
            let n = api
                .activity
                .requests()
                .iter()
                .filter(|r| r.peer.is_none() && r.model.as_deref().is_some_and(|x| x == model || learn::base_model(x) == model))
                .count();
            // (Those chosen for this machine that have not reached it yet count too.)
            let n = n.max(lock(&self.local).get(model).copied().unwrap_or(0));
            // (The front of a split of it, its load under way: it has the model as much as a
            // machine that has it loaded. It would never fit here whole.)
            let class = class(m.loaded || m.split.is_some(), n, parallel_of(api, m));
            let size = api.models.size_on_disk(&m.spec);
            let need = api.models.need_of(&m.spec);
            // (A request of it that is stuck here, or was a moment ago.)
            let stuck =
                self.suspect_here(model)
                    || api.activity.requests().iter().any(|r| {
                        r.peer.is_none() && r.stalled.is_some() && r.model.as_deref().is_some_and(|x| learn::base_model(x) == model)
                    });
            cands.push(Cand {
                draining: api.cluster.auto.draining(),
                never: class == 1 && (api.models.budget().is_some_and(|b| need > b) || !api.models.can_hold(need)),
                class,
                finish: 0,
                estimate: None,
                parallel: parallel_of(api, m),
                suspect: stuck,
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
            .chain(local.map(|m| api.models.need_of(&m.spec)).filter(|n| *n > 0))
            .max();
        for (i, m) in remote.iter().enumerate() {
            let Some(m) = m else { continue };
            let Some(s) = list[i].standing(api) else { continue };
            let n = m.others(&self.me) + list[i].inflight(model);
            // A member that says it is the front of a split of the model has it, loaded or
            // loading (it says so from the moment the split is decided, before its load ends and
            // before its next poll says the model is loaded): the request goes there, not to a
            // member that would load it whole (the worker that holds its last layers, say, which
            // would refuse it for want of memory).
            let fronted = m.entry.get("split").is_some_and(|s| !s.is_null());
            let class = class(m.loaded || fronted || m.external_runtime(), n, m.parallel);
            // (A peer that does not say, and nobody else does: as before, taken to have the
            // files and the room.)
            let size = said(m).or(known).unwrap_or(0);
            // (What it holds and cannot unload leaves no room for it: it would refuse.)
            let full = matches!((s.held, s.limit), (Some(h), Some(l)) if h.saturating_add(size) > l);
            cands.push(Cand {
                draining: s.draining,
                never: class == 1 && (s.budget.is_some_and(|b| size > b) || full),
                class,
                finish: 0,
                estimate: None,
                parallel: m.parallel.max(1),
                suspect: s.suspect,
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
        // Several machines would load it, or have it: which one answers first is the
        // placement's to say.
        if cands.len() > 1 {
            self.prefer(api, list, model, local, remote, &mut cands);
        }
        // A user key's request: never to a machine that would have to download the model.
        if user {
            let downloaded = |c: &Cand| match c.at {
                0 => local.is_some_and(|m| m.loaded || api.models.downloaded(&m.spec)),
                i => remote[i - 1].as_ref().is_some_and(|m| m.downloaded() || m.external_runtime()),
            };
            cands.retain(downloaded);
        }
        rank(&mut cands);
        cands
    }

    /// Where a new request for a listed model would go. No profile, past turns,
    /// adapters, auto-admission, downloads or changes to the counters of a plan.
    pub(super) fn preview(&self, api: &Api, model: &str) -> Value {
        self.freshen(api);
        let list = self.peers();
        let local = api.models.status().into_iter().find(|s| s.spec.id == model);
        let remote: Vec<_> = list.iter().map(|p| p.model(model)).collect();
        let mut cands = self.listed_candidates(api, &list, model, local.as_ref(), &remote, false);
        // An actual request with a single option skips the timing calculation.
        if cands.len() == 1 {
            self.prefer(api, &list, model, local.as_ref(), &remote, &mut cands);
        }
        let rows = cands
            .iter()
            .map(|c| {
                let (id, name) = if c.at == 0 {
                    (api.cluster.node_id(), api.cluster.local_name().to_string())
                } else {
                    let p = &list[c.at - 1];
                    let raw = p.snapshot();
                    let field = |key| raw.as_ref().and_then(|v| v.pointer(key)).and_then(Value::as_str);
                    (
                        field("/node/id").unwrap_or(&p.addr).to_string(),
                        field("/node/name").map_or_else(|| p.label(), str::to_string),
                    )
                };
                let state = match c.class {
                    0 => "ready",
                    2 => "queued",
                    _ if c.no_files => "download",
                    _ => "load",
                };
                let available = if c.class == 0 { c.parallel.saturating_sub(c.requests) } else { 0 };
                json!({"id":id,"name":name,"local":c.at==0,"state":state,
                "requests":c.requests,"parallel":c.parallel,"available":available,
                "suspect":c.suspect,"draining":c.draining,"never":c.never,
                "finish_seconds":c.estimate.and_then(|e|e.finish_seconds(c)),
                "tokens_per_sec":c.estimate.map(|e|e.speed),
                "device":c.estimate.map(|e|e.device),
                "basis":c.estimate.map(|e|e.basis.as_str())})
            })
            .collect::<Vec<_>>();
        json!({"model":model,"horizon_tokens":place::POLICY.horizon_request as u64,"candidates":rows})
    }

    /// A request another server forwarded here: it runs here, as always. As a plan of this
    /// machine (which [`Api::run_here`] watches: waiting here for a session, it may go on to a
    /// machine that would answer it sooner, [`Peers::offload`]) when a member sent it over a
    /// cluster link, it moved fewer than [`MAX_HOPS`] times, and it names a model listed here
    /// (not a profile's, which lives in this machine's learn directory). None: as before, it
    /// runs here and stays.
    fn plan_forwarded(&self, api: &Api, req: &ApiRequest, path: &str, user: bool) -> Option<Plan> {
        let hops = req.hops.max(1);
        if req.cluster.is_none() || !moves_on(hops) || api.cluster.others() == 0 || activity::kind_of(path).is_none() {
            return None;
        }
        let model = super::requested_model(req)?;
        api.models.status().iter().find(|m| m.spec.id == model)?;
        Some(Plan {
            order: vec![0],
            model,
            key: None,
            auto: false,
            user,
            hops,
            started: req.conversation_time,
            first: Default::default(),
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
        let mut order: Vec<usize> = cands.into_iter().map(|c| c.7).collect();
        // (A machine that made no progress lately: after the others.)
        let suspect = |at: &usize| match *at {
            0 => self.suspect_here(model),
            i => list[i - 1].is_suspect(),
        };
        order.sort_by_key(suspect);
        Some(Plan {
            order,
            model: model.to_string(),
            key: None,
            auto: true,
            user,
            hops: 0,
            started: self.route_conversation(req, path, model, api.opts.prompt_clock.now()).1,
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
        // Keep one immutable advert per member through every lookup in this plan.
        let snapshots: Vec<_> = list.iter().map(|p| p.snapshot()).collect();
        // (What the placement is told of the model: from the first machine that lists it.)
        let mut about: Option<About> = None;
        if let Some(m) = local {
            about = Some((
                m.spec.source.clone(),
                m.kind.map(|k| k.as_str().to_string()),
                m.spec.options.clone(),
            ));
        }
        let (mut at, mut nodes) = (vec![0usize], vec![place::Node::default()]);
        for (i, m) in remote.iter().enumerate() {
            let (Some(m), Some(raw)) = (m, snapshots[i].as_deref()) else {
                continue;
            };
            if !list[i].is_up() || list[i].is_gone() {
                continue;
            }
            let id = raw.pointer("/node/id").and_then(Value::as_str).unwrap_or(&list[i].addr).to_string();
            let mut n = place::Node::of(&id, raw, true).with_entry(Some(&m.entry), raw, model);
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
        let mine = placement_json(api, model, &source);
        let adverts = || std::iter::once(&mine).chain(snapshots.iter().filter_map(Option::as_deref));
        let entry = mine
            .get("models")
            .and_then(Value::as_array)
            .and_then(|rows| rows.iter().find(|m| m.get("id").and_then(Value::as_str) == Some(model)));
        let mut me = place::Node::of(&api.cluster.node_id(), &mine, true).with_entry(entry, &mine, model);
        if let Some(m) = local {
            me.hosts = true;
            me.files = api.models.size_on_disk(&m.spec);
            me.need = Some(api.models.need_of(&m.spec)).filter(|n| *n > 0);
        }
        nodes[0] = me;
        let files = nodes.iter().filter_map(|n| n.files).max().unwrap_or(0);
        let need = nodes.iter().filter_map(|n| n.need).max().unwrap_or(0);
        let fetched = super::registry::auto_name(super::web::base_of(&source));
        let mut about = place::Model::new(&source, kind.as_deref(), &options, files, need, fetched);
        about.arch = adverts().find_map(|raw| place::arch_in(raw, model, &source));
        // (GLM-5.4's looped layers once per cycle: from its files here, else as a member that
        // has them says it.)
        let work = local
            .and_then(|m| api.models.local_path(&m.spec.id))
            .and_then(|p| place::layer_work_cached(&p))
            .or_else(|| adverts().find_map(|raw| place::layer_work_in(raw, model, &source)));
        let about = about.with_layer_work(work);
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
        // When each would answer: where it is loaded, after the requests ahead of it at the
        // speed seen (or expected) there; where it would be loaded, after the load. Only when
        // a machine has it loaded (else the placement's order above is the whole rule), and not
        // for a model split across two members: the front has it, loaded or loading, and the
        // request goes there.
        if !cands.iter().any(|c| c.class != 1) || nodes.iter().any(|n| n.split_with.is_some()) {
            return;
        }
        let horizon = place::POLICY.horizon_request;
        let enough = about.class.rule().enough;
        for c in cands.iter_mut() {
            let Some(n) = at.iter().position(|a| *a == c.at) else { continue };
            let Some(o) = opts.iter().find(|o| o.at == n && !o.manual && o.feasible) else {
                continue;
            };
            let per = horizon / o.speed.min(enough).max(1e-9);
            let t = match c.class {
                1 => o.cost,
                _ => loaded_finish(c.requests, c.parallel, per),
            };
            c.estimate = Some(AnswerEstimate {
                score_seconds: t,
                ready_seconds: o.ready_s,
                speed: o.speed,
                device: o.device,
                basis: o.basis,
                gpu_chat: kind.as_deref() == Some("chat") && o.device != "cpu",
            });
        }
        // (Every machine has a figure, or none is used: a machine without one is not put
        // before or after the others for that.)
        rank_finish(cands);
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
        let mine = placement_json(api, model, model);
        // Keep one immutable advert per member through every lookup in this plan.
        let snapshots: Vec<_> = list.iter().map(|p| p.snapshot()).collect();
        let adverts = || std::iter::once(&mine).chain(snapshots.iter().filter_map(Option::as_deref));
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
            let Some(raw) = snapshots[i].as_deref() else { continue };
            let id = raw.pointer("/node/id").and_then(Value::as_str).unwrap_or(&list[i].addr).to_string();
            let mut n = place::Node::of(&id, raw, true).with_entry(None, raw, model);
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
            Some("chat" | "completion" | "count_tokens") => Some("chat".to_string()),
            k => k.map(str::to_string),
        });
        let mut about = place::Model::new(model, kind.as_deref(), &[], need, need, true);
        about.arch = adverts().find_map(|raw| place::arch_in(raw, model, model));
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

    /// Whether the request `task` of `model`, which waits here for a session of the model, is
    /// better sent to another machine that has the model loaded (a copy that finished loading,
    /// a machine that freed up): the machine that would answer it first, and why, when it
    /// would by a clear margin ([`offload_decision`]) and the request would not start here
    /// soon. From this machine's own queue and what the others last said of theirs.
    pub(crate) fn offload(&self, api: &Api, model: &str, task: &activity::Task) -> Option<(usize, String)> {
        let me = task.snapshot();
        // Image plans have already selected the machines with all the named adapters.
        if me.stage != activity::Stage::Queued || me.cancelling || me.kind == "image" {
            return None;
        }
        let reqs = api.activity.requests();
        let mine = |r: &&activity::RequestInfo| r.peer.is_none() && r.model.as_deref().is_some_and(|x| learn::base_model(x) == model);
        let here: Vec<&activity::RequestInfo> = reqs.iter().filter(mine).collect();
        let parallel = api
            .models
            .status()
            .into_iter()
            .find(|m| m.spec.id == model)
            .map_or(1, |m| parallel_of(api, &m));
        // An answer's length here: the median of the last ones of this model, else a guess.
        let mut lengths: Vec<u64> = api
            .activity
            .recent()
            .iter()
            .filter(|v| {
                v.get("model")
                    .and_then(Value::as_str)
                    .is_some_and(|x| learn::base_model(x) == model)
            })
            .filter(|v| v.get("outcome").and_then(Value::as_str) == Some("ok"))
            .filter_map(|v| v.get("tokens").and_then(Value::as_u64))
            .filter(|t| *t > 0)
            .take(32)
            .collect();
        lengths.sort_unstable();
        let typical = lengths.get(lengths.len() / 2).copied().unwrap_or(OFFLOAD.typical_tokens) as f64;
        let rates: Vec<f64> = here.iter().filter_map(|r| r.decode_rate()).collect();
        let session = |raw: &Value| place::session_rate(raw.get("load")?, model);
        let list = self.peers();
        let seen_there: Vec<f64> = list
            .iter()
            .filter(|p| p.model(model).is_some_and(|m| m.loaded))
            .filter_map(|p| p.snapshot().as_deref().and_then(session))
            .collect();
        let recent = api.activity.session_rates().get(model).map(|s| s.0);
        let speed = speed_here(&rates, recent, &seen_there, &OFFLOAD);
        // (The tests' speed, for every answer here and there: `WatchOptions::offload_speed`.)
        let fixed = fixed_speed(&api.opts.watch);
        let speed = fixed.unwrap_or(speed);
        // The requests that run: what each has left; those that wait ahead of this one.
        let running: Vec<f64> = here
            .iter()
            .filter(|r| !matches!(r.stage, activity::Stage::Queued | activity::Stage::Starting))
            .map(|r| time_left(typical, r.tokens, r.decode_rate().filter(|_| fixed.is_none()), speed, r.idle))
            .collect();
        let ahead = here
            .iter()
            .filter(|r| r.stage == activity::Stage::Queued && r.id != me.id && r.elapsed > me.elapsed)
            .count();
        let mut there = Vec::new();
        for (i, p) in list.iter().enumerate() {
            let Some(m) = p.model(model).filter(|m| m.loaded) else { continue };
            let Some(s) = p.standing(api).filter(|s| !s.draining && !s.suspect) else {
                continue;
            };
            let speed_there = fixed.or_else(|| p.snapshot().as_deref().and_then(session)).unwrap_or(speed);
            there.push(Runner {
                at: i + 1,
                requests: m.others(&self.me) + p.inflight(model),
                parallel: m.parallel.max(1),
                speed: speed_there,
                far: s.far,
            });
        }
        let d = offload_decision(&running, parallel, ahead, typical, speed, &there, &OFFLOAD)?;
        Some((d.0, format!("{} ({})", self.label_of(d.0), d.1)))
    }

    /// [`Peer::relayed`] of the peer request `task` was sent on to.
    fn relayed(&self, task: &str) -> Option<(String, u64, f64)> {
        self.peers().iter().find_map(|p| p.relayed(task))
    }

    /// Counts the plan's request on machine `at` and remembers that its conversation runs there,
    /// until the guard is dropped.
    pub fn begin(self: &Arc<Self>, plan: &Plan, at: usize) -> KeyGuard {
        // (Counted there already when it is the machine the plan chose.)
        let first = lock(&plan.first).take();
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

    /// Forwards the request to peer `at - 1`.
    ///
    /// [`Lost::Unreachable`]: the peer could not be reached (or refused the key) before the
    /// request was sent. [`Lost::Silent`]: it took the request and nothing of an answer came
    /// (the watch ended it for making no progress, [`Peer::watch`]; or the peer stopped
    /// answering, or its connection ended): it was told to stop the request, and another
    /// machine may run it.
    ///
    /// A streamed answer is passed on as it comes, but for its opening, which is held until
    /// its first part ([`watch::Gate`]) when `rest` is given: should the peer make no progress
    /// before that part, the request goes on with `rest` (the machines left), in the same
    /// stream. Once part of the answer went out, a peer that stops ends the stream with an
    /// error event: the answer is not started again, which would repeat it.
    pub fn forward(self: &Arc<Self>, plan: &Plan, at: usize, req: &ApiRequest, path: &str, rest: Option<Rest>) -> Result<Output, Lost> {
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
        let kind = activity::kind_of(path).unwrap_or("chat");
        let label = peer.label();
        let _at = watch::at(format!("waiting for {label} to answer {path}"));
        // A cancel (the status page's) ends the connection, and with it the peer's work; so
        // does the peer going away, and the watch when the peer makes no progress.
        let task = activity::current();
        if let Some(t) = &task {
            activity::set_peer(t, label.trim_start_matches("peer "));
        }
        let flown = Arc::new(Flown {
            name: name.clone(),
            stream: Mutex::new(None),
            started: Instant::now(),
            phase: AtomicU8::new(0),
            answer: Mutex::new(Instant::now()),
            ended: Mutex::new(None),
            cut: AtomicBool::new(false),
            reports: watch::reports(kind),
            task: task.as_ref().map(|t| t.id.clone()),
        });
        lock(&peer.flown).insert(conn, flown.clone());
        let mut ours = None;
        let mut each = |s: &TcpStream| {
            if let Ok(c) = s.try_clone() {
                lock(&peer.conns).insert(conn, c);
            }
            *lock(&flown.stream) = s.try_clone().ok();
            if let (Some(t), Ok(c)) = (&task, s.try_clone()) {
                // (Run by a cancel, and when the request is taken from this thread: the
                // thread that waits for the answer is told by the flag, wherever the
                // connection's end does not wake it.)
                let flown = flown.clone();
                t.on_cancel(Box::new(move || {
                    flown.cut.store(true, Ordering::Relaxed);
                    cut(&c);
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
        // (The times it was sent on, this one included: [`MAX_HOPS`].)
        let hops = plan.hops.saturating_add(1).to_string();
        let mut headers = vec![
            ("Host", peer.addr.as_str()),
            ("Authorization", auth.as_str()),
            (FORWARDED, name.as_str()),
            (HOPS, hops.as_str()),
        ];
        if let Some(ct) = &req.content_type {
            headers.push(("Content-Type", ct));
        }
        if let Some(s) = &req.session {
            headers.push(("X-Session-Id", s));
        }
        let started = plan.started.map(|t| t.to_string());
        if let Some(t) = &started {
            headers.push((STARTED, t));
        }
        if let Some(ua) = &req.user_agent {
            headers.push(("User-Agent", ua));
        }
        let cancelled = || task.as_ref().is_some_and(|t| t.cancelled());
        // What the client is told when the peer took the request and nothing came of it.
        let silent = |flown: &Flown, e: &dyn std::fmt::Display| match flown.ended() {
            Some(why) => Lost::Silent(
                true,
                ApiError::new(504, format!("{label}: no progress ({why}); the request was cancelled there")).code("peer_stalled"),
            ),
            None => Lost::Silent(
                false,
                ApiError::new(502, format!("{label}: no response ({e})")).code("peer_unavailable"),
            ),
        };
        // The client went away while its answer was waited for: seen by the thread that waits,
        // when it is the one that serves the client's connection (`http::client_left`: a look
        // at that connection every quarter of a second). The request ends here, and the peer
        // is told to stop it on the way out, as for a cancel. Before that a client that left
        // a request whose answer is not streamed was found out when the whole answer was
        // written to it: the peer computed it to its end for nobody.
        let left = Arc::new(AtomicBool::new(false));
        let gone = || ApiError::new(499, "the client closed the request");
        let ended: Ended = {
            let (flown, task, left) = (flown.clone(), task.clone(), left.clone());
            Arc::new(move || {
                if super::http::client_left() {
                    left.store(true, Ordering::Relaxed);
                }
                left.load(Ordering::Relaxed) || flown.over() || task.as_ref().is_some_and(|t| t.cancelled())
            })
        };
        let sent = peer.exchange(&req.method, &target, &headers, &req.body, None, &mut each, Some(&ended));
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
            // (Before anything is held against the peer: it did nothing wrong.)
            Err(_) if left.load(Ordering::Relaxed) => return Err(Lost::Failed(gone())),
            Err((false, e)) => {
                flight.tell = false;
                unreachable(&e);
                if let Some(t) = &task {
                    activity::unset_peer(t);
                }
                return Err(Lost::Unreachable);
            }
            Err(_) if cancelled() => return Err(Lost::Failed(activity::cancelled_error())),
            // (The request may have started there: it is told to stop, on the way out.)
            Err((true, e)) => return Err(silent(&flown, &e)),
        };
        flown.phase.store(1, Ordering::Relaxed);
        if reply.status == 401 || reply.status == 403 {
            flight.tell = false;
            let msg = "refuses this server's key (give the peer's --api-key as key=KEY)";
            // (The label before the state is locked: a member's reads that state.)
            let mut st = lock(&peer.st);
            st.up = false;
            if st.error.as_deref() != Some(msg) {
                eprintln!("[WARNING: {label} {msg}]");
                st.error = Some(msg.into());
            }
            drop(st);
            if let Some(t) = &task {
                activity::unset_peer(t);
            }
            return Err(Lost::Unreachable);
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
            let cap = answer_cap(path, &req.body);
            let body = match reply.read_all(cap) {
                Ok(b) => b,
                Err(_) if cancelled() => return Err(Lost::Failed(activity::cancelled_error())),
                Err(_) if left.load(Ordering::Relaxed) => return Err(Lost::Failed(gone())),
                // (It answered: another machine would answer the same.)
                Err(e) if e.kind() == ErrorKind::FileTooLarge => {
                    return Err(Lost::Failed(
                        ApiError::new(502, format!("{label}: {e}, the most an answer to {path} may be")).code("peer_unavailable"),
                    ));
                }
                Err(e) => {
                    return Err(match flown.ended() {
                        Some(_) => silent(&flown, &e),
                        None => Lost::Silent(
                            false,
                            ApiError::new(502, format!("{label}: its response ended early ({e})")).code("peer_unavailable"),
                        ),
                    });
                }
            };
            flown.answered();
            if reply.status < 500 {
                peer.proved();
            }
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
        let model = plan.model.clone();
        Ok(Output::Stream {
            content_type: reply.content_type.clone(),
            producer: Box::new(move |sink| {
                let _at = watch::at(format!("reading {label}'s answer"));
                let mut flight = Some(flight);
                let mut gate = watch::Gate::new(events, rest.is_some());
                let mut buf = Vec::with_capacity(16 << 10);
                let lost = loop {
                    buf.clear();
                    match reply.read(&mut buf) {
                        Ok(true) => {
                            let (ok, moved) = gate.push(&buf, sink);
                            if moved {
                                if flown.phase.load(Ordering::Relaxed) < 2
                                    && let Some(f) = &flight
                                {
                                    f.peer.proved();
                                }
                                flown.answered();
                            }
                            if !ok {
                                return;
                            }
                        }
                        Ok(false) => {
                            gate.finish(sink);
                            if let Some(mut f) = flight.take() {
                                f.done = f.peer.keep(reply);
                            }
                            return;
                        }
                        Err(e) => break e,
                    }
                };
                // (The peer is told to stop the request, whatever follows.)
                drop(flight.take());
                // (Cancelled here: the sink ends the stream with the cancel's own event, at this
                // write.)
                if activity::cancelled() {
                    gate.finish(sink);
                    if activity::current().is_some_and(|t| t.cancelled()) {
                        sink(&[]);
                    }
                    return;
                }
                let why = flown.ended();
                // Nothing of the answer went out: the request runs on the machines left.
                if !gate.committed
                    && let Some(rest) = rest
                {
                    eprintln!(
                        "[WARNING: {model}: {label} {} before any of its answer: the request goes to another machine]",
                        why.as_deref()
                            .map_or_else(|| format!("stopped answering ({lost})"), |w| format!("made no progress ({w})"))
                    );
                    return rest(sink);
                }
                gate.finish(sink);
                if events {
                    let e = match why {
                        Some(w) => ApiError::new(
                            504,
                            format!(
                                "{label} stopped producing this answer ({w}): the request was cancelled there, and the answer ends here"
                            ),
                        )
                        .code("peer_stalled"),
                        None => ApiError::new(502, format!("{label}: its response ended early ({lost})")).code("peer_unavailable"),
                    };
                    sink(super::error_event(&e, kind, anthropic).as_bytes());
                }
            }),
        })
    }
}

/// The requests a model runs at once: a chat model's sessions ([`super::ServerOptions::parallel`]),
/// one for the other kinds.
fn parallel_of(api: &Api, m: &super::registry::EntryStatus) -> usize {
    if m.kind.is_some_and(|k| !matches!(k, Kind::Chat | Kind::Rerank)) {
        return 1;
    }
    m.spec
        .option("parallel")
        .and_then(|p| p.parse::<usize>().ok())
        .unwrap_or(api.opts.parallel)
        .max(1)
}

/// Fields shared by the placement advert and the lightweight model list.
pub(super) fn describe_availability(api: &Api, m: &mut Value, s: &super::registry::EntryStatus) {
    // For the other members' model lists: where a load by hand stands.
    let (state, load) = super::web::load_state(api, s);
    m["state"] = json!(state);
    if let Some(l) = load {
        m["load"] = l;
    }
    // (From the moment the split is decided: the other members then leave the model
    // to this one instead of setting up a split of their own.)
    if let Some(worker) = api.cluster.auto.front_of(&s.spec.id) {
        m["split"] = json!({"worker": worker, "worker_name": api.cluster.name_of(&worker)});
    }
}

/// The subset of a local announcement read by [`place::Node`] and the model lookups.
/// Other resident models contribute evictable memory and pending loads reserve memory.
/// Skip the public catalog, profile scans, peer status and progress of unrelated work.
pub(super) fn placement_json(api: &Api, model: &str, source: &str) -> Value {
    let requests = api.activity.requests();
    let mut entries = Vec::new();
    for s in api.models.status() {
        let id = &s.spec.id;
        let (state, _) = super::web::load_state(api, &s);
        let loading = matches!(state, "queued" | "waiting" | "downloading" | "loading");
        if id != model && !s.loaded && !loading {
            continue;
        }
        let mut row = json!({
            "id":id, "loaded":s.loaded, "state":state, "memory":s.bytes, "vram":s.vram,
            "idle_secs":s.idle_secs.round() as u64,
            "requests":requests.iter().filter(|r| r.peer.is_none() && r.model.as_deref().is_some_and(|m| m == id || learn::base_model(m) == id)).count(),
        });
        if loading {
            row["need"] = json!(
                api.models
                    .size_on_disk(&s.spec)
                    .map(|bytes| api.models.need_with_size(&s.spec, || bytes))
            );
        }
        if id == model {
            row["arch"] = json!(s.details.as_ref().and_then(|d| d.model_type.as_deref()));
            if let Some(worker) = api.cluster.auto.front_of(id) {
                row["split"] = json!({"worker":worker});
            }
            if let Some(c) = api
                .models
                .path_of(&s.spec)
                .as_deref()
                .and_then(super::cluster::place::layer_work_cached)
            {
                row["layer_work"] = super::cluster::place::layer_work_json(&c);
            }
        }
        entries.push(row);
    }
    let mut node = json!({
        "memory":{"budget":api.models.budget(), "free":api.memory_free(), "held":api.models.held(), "limit":api.models.limit},
        "models":entries,
    });
    api.cluster.placement(api, &mut node, model, source);
    node
}

/// `GET /v1/cluster`: what this machine tells the servers that name it as a peer.
pub(crate) fn node_json(api: &Api) -> Value {
    let requests = api.activity.requests();
    let status = api.models.status();
    let by_id: std::collections::HashMap<_, _> = status.iter().map(|s| (s.spec.id.as_str(), s)).collect();
    let mut entries = api.models_local_json();
    for m in &mut entries {
        let id = m["id"].as_str().unwrap_or_default().to_string();
        let st = by_id.get(id.as_str()).copied();
        // For the cluster's resolver: whether a load here would have to download first, how
        // much it takes, and what the loaded model runs on.
        if let Some(s) = st {
            let size = api.models.size_on_disk(&s.spec);
            m["source"] = json!(s.spec.source);
            m["on_disk"] = json!(size.is_some());
            m["size"] = json!(size);
            m["need"] = json!(size.map(|bytes| api.models.need_with_size(&s.spec, || bytes)));
            m["options"] = json!(
                s.spec
                    .options
                    .iter()
                    .filter(|(k, _)| k != "split_key")
                    .map(|(k, v)| (k.clone(), json!(v)))
                    .collect::<serde_json::Map<_, _>>()
            );
            m["device"] = json!(s.details.as_ref().and_then(|d| d.device.as_deref()).map(crate::gpu::device_now));
            // (Its architecture, for the placement: which GPU backends decode it.)
            m["arch"] = json!(s.details.as_ref().and_then(|d| d.model_type.clone()));
            // (What a token reads layer by layer, of a model whose layers do not each run once,
            // GLM-5.4: the placement on members without its files counts its layer slots; loaded
            // or not, its headers read once.)
            let path = api.models.path_of(&s.spec);
            if let Some(c) = path.as_deref().and_then(super::cluster::place::layer_work_cached) {
                m["layer_work"] = super::cluster::place::layer_work_json(&c);
            }
            describe_availability(api, m, s);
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
        // For the placement: the device memory it took (a discrete GPU), how long since it was
        // last used (unloading what someone uses costs more), its requests waiting for a session.
        m["vram"] = json!(st.map_or(0, |s| s.vram));
        m["idle_secs"] = json!(st.map_or(0, |s| s.idle_secs.round() as u64));
        m["queued"] = json!(here().filter(|r| r.stage == activity::Stage::Queued).count());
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
        // The requests other servers sent here, by the names they gave them: where each is,
        // and how long it has made no progress (what the sender's watch reads: [`Peer::watch`]).
        // One that this server sent on in turn is where the machine that has it says it is: it
        // may wait there for its model, behind requests that move, and is not stuck for it.
        // (It was "generating, no token" here from the moment it was sent on, for as long as
        // it waited there: after `stall_first` the server that sent it here took this one for
        // stuck and cancelled a request that was only waiting its turn on a third machine.)
        "work": api.activity.watched().iter().filter_map(|(_, r, idle)| {
            let origin = r.origin.as_deref()?;
            let there = r.peer.as_ref().and_then(|_| api.peers.relayed(&r.id));
            let (stage, tokens, idle) = match &there {
                Some((stage, tokens, idle)) => (stage.as_str(), *tokens, *idle),
                None => (r.stage.as_str(), r.tokens, *idle),
            };
            Some(json!({
                "origin": origin,
                "stage": stage,
                "tokens": tokens,
                "idle_ms": (idle * 1e3) as u64,
            }))
        }).collect::<Vec<_>>(),
        "peers": api.peers.status_json(),
    });
    api.cluster.advert(api, &mut node);
    node
}

#[cfg(test)]
#[path = "peer_fuzz_tests.rs"]
mod fuzz_tests;

#[cfg(test)]
mod tests {
    use super::*;

    /// Waits for `ok`, thirty seconds at most.
    fn within(what: &str, mut ok: impl FnMut() -> bool) {
        let t0 = Instant::now();
        while !ok() {
            assert!(t0.elapsed() < Duration::from_secs(30), "{what}: not after 30 s");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// A request's head and body, read from a connection (None: it ended first).
    fn read_request(s: &mut TcpStream) -> Option<(String, String)> {
        s.set_read_timeout(Some(Duration::from_secs(30))).ok()?;
        let (mut raw, mut buf) = (Vec::new(), [0u8; 4096]);
        loop {
            let text = String::from_utf8_lossy(&raw).into_owned();
            if let Some((head, body)) = text.split_once("\r\n\r\n") {
                let len = head
                    .lines()
                    .find_map(|l| {
                        l.to_ascii_lowercase()
                            .strip_prefix("content-length:")
                            .map(|v| v.trim().parse::<usize>().unwrap())
                    })
                    .unwrap_or(0);
                if body.len() >= len {
                    return Some((head.to_string(), body.to_string()));
                }
            }
            match s.read(&mut buf) {
                Ok(0) | Err(_) => return None,
                Ok(n) => raw.extend_from_slice(&buf[..n]),
            }
        }
    }

    /// A read that waits for a peer's answer ends when its request is ended, with nothing to
    /// wake it: the head, and the body after the head. Until then it waits, however long.
    #[test]
    fn a_wait_for_an_answer_ends_with_its_request() {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap().to_string();
        let (done, held) = std::sync::mpsc::channel::<()>();
        // The peer: a head that promises ten bytes and five of them to the first request,
        // nothing to the second; both connections stay open.
        let peer = std::thread::spawn(move || {
            let (mut first, _) = l.accept().unwrap();
            read_request(&mut first).unwrap();
            first.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 10\r\n\r\n12345").unwrap();
            let (mut second, _) = l.accept().unwrap();
            read_request(&mut second).unwrap();
            let _ = held.recv_timeout(Duration::from_secs(120));
        });
        for whole_head in [true, false] {
            let flag = Arc::new(AtomicBool::new(false));
            let ended: Ended = {
                let flag = flag.clone();
                Arc::new(move || flag.load(Ordering::Relaxed))
            };
            let w = connect_plain(&addr).unwrap();
            w.tcp().set_read_timeout(Some(LOOK)).unwrap();
            let t0 = Instant::now();
            let ender = std::thread::spawn(move || {
                std::thread::sleep(LOOK * 4);
                flag.store(true, Ordering::Relaxed);
            });
            let e = if whole_head {
                let mut r = request(w, "POST", "/x", &[], b"{}", Some(ended)).unwrap();
                let mut got = Vec::new();
                assert!(r.read(&mut got).unwrap());
                assert_eq!(got, b"12345");
                r.read(&mut got).unwrap_err()
            } else {
                request(w, "POST", "/x", &[], b"{}", Some(ended)).err().expect("no head came")
            };
            // (It waited through several looks, and not much longer than the last one.)
            assert!(t0.elapsed() >= LOOK * 4, "{:?}", t0.elapsed());
            assert!(t0.elapsed() < Duration::from_secs(30), "{:?}", t0.elapsed());
            assert!(e.to_string().contains("ended here"), "{e}");
            ender.join().unwrap();
        }
        done.send(()).unwrap();
        peer.join().unwrap();
    }

    /// A connection one thread reads and another ends ([`Cut`], [`Watched`]): a read keeps
    /// the time limit it is given, ends when the connection is ended with nothing to wake it,
    /// and the connection is known to have no reader once its reader is gone.
    #[test]
    fn a_watched_read_has_its_limit_and_its_end() {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let s = TcpStream::connect(l.local_addr().unwrap()).unwrap();
        // (The other side: open, and silent.)
        let _held = l.accept().unwrap();
        s.set_read_timeout(Some(LOOK)).unwrap();
        let cut = Cut::of(&s).unwrap();
        let mut w = Watched {
            wire: Wire::Plain(s),
            ended: Some(cut.ended()),
            limit: Some(LOOK * 3),
        };
        let t0 = Instant::now();
        let e = w.read(&mut [0u8; 1]).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::TimedOut, "{e}");
        assert!(
            t0.elapsed() >= LOOK * 3 && t0.elapsed() < Duration::from_secs(30),
            "{:?}",
            t0.elapsed()
        );
        assert!(cut.read());
        w.limit = None;
        let reader = std::thread::spawn(move || w.read(&mut [0u8; 1]).unwrap_err().to_string());
        std::thread::sleep(LOOK * 2);
        assert!(!reader.is_finished());
        DEAF.with(|d| d.set(true));
        cut.cut();
        DEAF.with(|d| d.set(false));
        within("the read of a connection that was ended", || reader.is_finished());
        assert!(reader.join().unwrap().contains("ended here"));
        assert!(!cut.read());
    }

    /// A peer that is a listener of the test: it lists the chat model `far`, takes the requests
    /// for it and never answers them, and notes what it is told to stop.
    struct Silent {
        addr: std::net::SocketAddr,
        /// The names of the requests it holds, and of those it was told to stop.
        taken: Arc<Mutex<Vec<String>>>,
        stopped: Arc<Mutex<Vec<String>>>,
        over: Arc<AtomicBool>,
    }

    impl Silent {
        fn start() -> Silent {
            let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = l.local_addr().unwrap();
            let (taken, stopped) = (
                Arc::new(Mutex::new(Vec::<String>::new())),
                Arc::new(Mutex::new(Vec::<String>::new())),
            );
            let over = Arc::new(AtomicBool::new(false));
            let peer = Silent {
                addr,
                taken: taken.clone(),
                stopped: stopped.clone(),
                over: over.clone(),
            };
            std::thread::spawn(move || {
                for s in l.incoming() {
                    let Ok(mut s) = s else { break };
                    if over.load(Ordering::Relaxed) {
                        break;
                    }
                    let (taken, stopped, over) = (taken.clone(), stopped.clone(), over.clone());
                    std::thread::spawn(move || {
                        let Some((head, body)) = read_request(&mut s) else { return };
                        let answer = |s: &mut TcpStream, body: &str| {
                            let _ = write!(
                                s,
                                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                                body.len()
                            );
                        };
                        if !head.contains("Authorization: Bearer k") {
                            // (A peer is asked without the key too: one that answers is not used.)
                            let _ = write!(s, "HTTP/1.1 401 Unauthorized\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}");
                        } else if head.starts_with("GET /v1/cluster ") {
                            let node = json!({"object": "cluster.node", "version": env!("CARGO_PKG_VERSION"),
                                "models": [{"id": "far", "kind": "chat", "loaded": true, "requests": 0}]});
                            answer(&mut s, &node.to_string());
                        } else if head.starts_with("POST /v1/cluster/cancel ") {
                            let v: Value = serde_json::from_str(&body).unwrap();
                            lock(&stopped).push(v["request"].as_str().unwrap().to_string());
                            answer(&mut s, "{}");
                        } else {
                            let name = head
                                .lines()
                                .find_map(|l| l.strip_prefix("X-Oxinfer-Forwarded: "))
                                .unwrap_or_default()
                                .to_string();
                            lock(&taken).push(name);
                            // (Never answered: the connection stays open until the test ends.)
                            let t0 = Instant::now();
                            while !over.load(Ordering::Relaxed) && t0.elapsed() < Duration::from_secs(120) {
                                std::thread::sleep(Duration::from_millis(10));
                            }
                        }
                    });
                }
            });
            peer
        }

        /// A server whose only peer this is.
        fn front(&self) -> Arc<Api> {
            let opts = format!(
                "listen=127.0.0.1:0; keys_dir=none; learn_dir=none; prompt_cache=none; log=0; peer={},key=k",
                self.addr
            );
            Api::new(super::super::ServerOptions::from_pairs(&opts).unwrap()).unwrap()
        }
    }

    impl Drop for Silent {
        fn drop(&mut self) {
            self.over.store(true, Ordering::Relaxed);
            let _ = TcpStream::connect(self.addr);
        }
    }

    /// A request sent on to a peer, whose answer is not streamed, is cancelled on a system
    /// that wakes no read when the connection is shut down (Windows; here [`DEAF`]): its
    /// client has the cancel's error at once, and the peer is told to stop. The peer is a
    /// listener of this test that lists a model, takes the request and never answers it.
    #[test]
    fn a_cancel_frees_a_request_no_read_wakes_for() {
        let peer = Silent::start();
        let api = peer.front();
        let asked = {
            let api = api.clone();
            std::thread::spawn(move || {
                let body = json!({"model": "far", "messages": [{"role": "user", "content": "hi"}]}).to_string();
                match api.handle(&ApiRequest::post_json("/v1/chat/completions", &body)) {
                    Output::Full(r) => (r.status, String::from_utf8_lossy(&r.body).into_owned()),
                    Output::Stream { .. } => panic!("a stream"),
                }
            })
        };
        within("the request on the peer", || lock(&peer.taken).len() == 1);
        let name = lock(&peer.taken)[0].clone();
        let reqs = api.requests();
        assert_eq!(reqs.len(), 1, "{reqs:?}");
        assert_eq!(reqs[0].peer.as_deref(), Some(peer.addr.to_string().as_str()));
        // Cancelled, and nothing wakes the thread that waits for the peer's answer.
        DEAF.with(|d| d.set(true));
        assert!(api.cancel(&reqs[0].id));
        DEAF.with(|d| d.set(false));
        within("the cancelled request's answer", || asked.is_finished());
        let (status, body) = asked.join().unwrap();
        assert_eq!(status, 499, "{body}");
        assert!(body.contains("\"cancelled\""), "{body}");
        within("the peer told to stop the request", || lock(&peer.stopped).contains(&name));
        assert!(api.requests().is_empty());
    }

    /// A client that goes away from a request sent on to a peer, whose answer is not streamed
    /// (nothing is written to the client until the answer is whole, and the peer never gives
    /// one here): the request ends on this server and the peer is told to stop it. A client
    /// that stays is left to wait.
    #[test]
    fn a_client_that_leaves_frees_the_request_sent_on_for_it() {
        let peer = Silent::start();
        let api = peer.front();
        let running = super::super::http::start(api.clone()).unwrap();
        let ask = || {
            let mut s = TcpStream::connect_timeout(&running.addr(), Duration::from_secs(5)).unwrap();
            let body = json!({"model": "far", "messages": [{"role": "user", "content": "hi"}]}).to_string();
            write!(
                s,
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            )
            .unwrap();
            s
        };
        let stays = ask();
        within("the first request on the peer", || lock(&peer.taken).len() == 1);
        let leaves = ask();
        within("the second request on the peer", || lock(&peer.taken).len() == 2);
        let name = lock(&peer.taken)[1].clone();
        assert_eq!(api.requests().len(), 2);
        drop(leaves);
        within("the peer told to stop the request of the client that left", || {
            lock(&peer.stopped).contains(&name)
        });
        within("that request to end here", || api.requests().len() == 1);
        // The other waits on, through several looks at its client.
        std::thread::sleep(LOOK * 4);
        assert_eq!(api.requests().len(), 1);
        assert_eq!(*lock(&peer.stopped), [name]);
        // And ends as its client goes.
        drop(stays);
        within("the first request to end", || api.requests().is_empty());
        running.stop().unwrap();
    }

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

    /// A request that waits here goes to another copy of its model when that copy answers it
    /// clearly sooner, and stays when it starts here soon, when the copy is as busy, or when
    /// the copy is so much slower that waiting here is better.
    #[test]
    fn offloading_a_waiting_request() {
        let o = &OFFLOAD;
        let free = |at: usize, speed: f64| Runner {
            at,
            requests: 0,
            parallel: 1,
            speed,
            far: 0,
        };
        // One session here, busy for 20 s more; 256 tokens at 20 tok/s (12.8 s) each.
        let d = offload_decision(&[20.0], 1, 0, 256.0, 20.0, &[free(1, 20.0)], o);
        assert_eq!(d.as_ref().map(|d| d.0), Some(1), "{d:?}");
        assert!(d.unwrap().1.contains("start here in about 20 s"));
        // It starts here within a second: it stays.
        assert!(offload_decision(&[0.8], 1, 0, 256.0, 20.0, &[free(1, 20.0)], o).is_none());
        // The copy runs a request of its own and as many at once: no better.
        let busy = Runner {
            requests: 1,
            ..free(1, 20.0)
        };
        assert!(offload_decision(&[5.0], 1, 0, 256.0, 20.0, &[busy], o).is_none());
        // The third in the queue moves when the first would not: its wait is longer.
        let copy = Runner {
            requests: 0,
            ..free(1, 20.0)
        };
        assert!(offload_decision(&[3.0], 1, 0, 256.0, 20.0, &[copy], o).is_none());
        assert!(offload_decision(&[3.0], 1, 2, 256.0, 20.0, &[copy], o).is_some());
        // A copy ten times slower: waiting 20 s here beats 128 s there.
        assert!(offload_decision(&[20.0], 1, 0, 256.0, 20.0, &[free(1, 2.0)], o).is_none());
        // Far away (reverse links): its distance counts, and the nearer of two equals wins.
        let far = Runner { far: 3, ..free(1, 20.0) };
        let d = offload_decision(&[30.0], 1, 0, 256.0, 20.0, &[far, free(2, 20.0)], o).unwrap();
        assert_eq!(d.0, 2);
        // Free sessions here: nothing waits.
        assert!(offload_decision(&[30.0], 2, 0, 256.0, 20.0, &[free(1, 50.0)], o).is_none());
        // What a request that runs has left: the rest of a typical answer at its speed (the
        // model's before its first token), a tenth of one when it is longer than that, and
        // never less than the time it has said nothing for.
        assert_eq!(time_left(256.0, 56, Some(20.0), 100.0, 0.1), 10.0);
        assert_eq!(time_left(256.0, 0, None, 100.0, 0.0), 2.56);
        assert_eq!(time_left(256.0, 900, Some(25.6), 100.0, 0.0), 1.0);
        assert_eq!(time_left(12.0, 0, None, 4000.0, 7.5), 7.5);
        // (So the request behind one that stopped before its first token leaves for a free
        // copy once that has lasted, however fast the model was seen to be.)
        let left = |idle| [time_left(12.0, 0, None, 4000.0, idle)];
        assert!(offload_decision(&left(0.5), 1, 0, 12.0, 4000.0, &[free(1, 4000.0)], o).is_none());
        assert!(offload_decision(&left(2.5), 1, 0, 12.0, 4000.0, &[free(1, 4000.0)], o).is_some());
        // When a request sent now would end on a machine that has it loaded.
        assert_eq!(loaded_finish(0, 1, 10.0), 10.0);
        assert_eq!(loaded_finish(1, 1, 10.0), 20.0);
        assert_eq!(loaded_finish(3, 4, 10.0), 10.0);
        assert_eq!(loaded_finish(5, 4, 10.0), 20.0);
        // Steps of a quarter: close figures share one, far ones do not.
        assert_eq!(finish_step(11.0), finish_step(11.3));
        assert!(finish_step(10.0) < finish_step(14.0));
        assert_eq!(finish_step(f64::INFINITY), u16::MAX);
        // A request is sent on at most MAX_HOPS times: by the member its client asked, then
        // by the members it waited on.
        assert_eq!((0..=4).map(moves_on).collect::<Vec<_>>(), [true, true, true, false, false]);
        assert_eq!(MAX_HOPS, 3);
    }

    /// A copy that has answered nothing yet, with requests waiting on it: it takes the speed the
    /// other copies were seen at, not 10 tokens/s, and keeps the requests a copy as fast would
    /// keep. (Seen across machines: 35 requests moved from a Mac to a copy just loaded on an
    /// RTX 5080, which sent 3 of them back with "start here in about 1100 s ... there in 62 s".)
    #[test]
    fn a_fresh_copy_is_not_taken_for_slow() {
        let o = &OFFLOAD;
        assert_eq!(speed_here(&[300.0, 340.0], Some(100.0), &[50.0], o), 320.0);
        assert_eq!(speed_here(&[], Some(100.0), &[50.0], o), 100.0);
        assert_eq!(speed_here(&[], None, &[300.0, 334.0], o), 317.0);
        assert_eq!(speed_here(&[], None, &[], o), o.unknown_speed);
        // 30 requests wait ahead of this one here (one session, one answer running); the other
        // copy has 40 of its own at 100 tokens/s.
        let other = Runner {
            at: 1,
            requests: 40,
            parallel: 1,
            speed: 100.0,
            far: 1,
        };
        let decide = |speed| offload_decision(&[2.0], 1, 30, 256.0, speed, &[other], o);
        assert!(decide(o.unknown_speed).is_some(), "the old guess sends it away");
        assert!(decide(speed_here(&[], None, &[100.0], o)).is_none(), "{:?}", decide(100.0));
    }

    fn image_peers(rows: [Value; 3]) -> Arc<Peers> {
        let peers = Peers::new(
            &crate::server::ServerOptions::from_pairs("peer=127.0.0.1:1,key=a;peer=127.0.0.1:2,key=b;peer=127.0.0.1:3,key=c").unwrap(),
        )
        .unwrap();
        for (p, row) in peers.peers().iter().zip(rows) {
            assert!(p.pushed(&json!({"object":"cluster.node","models":[row]})));
            lock(&p.st).up = true;
        }
        peers
    }

    /// A shiro-sized GPU, its four sessions full, and the same model
    /// loaded on an idle L40S. The first member may report only aggregate
    /// figures, as in a rolling upgrade.
    fn route_glimmer(files: usize, repeats: usize) {
        let api =
            Api::new(crate::server::ServerOptions::from_pairs("web=0;update_check=0;keys_dir=none;learn_dir=none;log=0").unwrap()).unwrap();
        let peers =
            Peers::new(&crate::server::ServerOptions::from_pairs("peer=127.0.0.1:1,key=a;peer=127.0.0.1:2,key=b").unwrap()).unwrap();
        let model = "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF:Q8_0";
        let bytes = 29_612_982_752u64;
        let disk: Vec<Value> = (0..files)
            .map(|i| json!({"model":format!("repo/other-{i}"),"kind":"chat","bytes":bytes}))
            .collect();
        let publish = |i: usize, requests: usize| {
            let p = &peers.peers()[i];
            let name = ["NVIDIA RTX PRO 6000 Blackwell Workstation Edition", "NVIDIA L40S"][i];
            assert!(p.pushed(&json!({
                "object":"cluster.node", "node":{"name":name}, "disk":disk,
                "device":{"backend":"cuda","name":name,"vram_total": ([96_000_000_000u64,48_000_000_000][i])},
                "models":[{"id":model,"kind":"chat","loaded":true,"source":model,"size":bytes,
                           "need":bytes,"requests":requests,"parallel":4,"forwarded":{}}],
                "load":{"requests":requests,"models":{model:{"peak_tokens_per_sec":([150.7,0.0][i])}}}
            })));
            lock(&p.st).up = true;
        };
        let path = "/v1/chat/completions";
        let req = ApiRequest::new(
            "POST",
            path,
            Some("application/json"),
            json!({"model":model}).to_string().into_bytes(),
        );
        let first = || peers.plan(&api, &req, path, false).unwrap().unwrap().order[0];
        publish(0, 3);
        publish(1, 0);
        assert_eq!(first(), 1);
        publish(0, 4);
        let route = peers.preview(&api, model);
        let lead = &route["candidates"][0];
        assert_eq!(lead["name"], "NVIDIA L40S");
        assert_eq!(lead["state"], "ready");
        assert_eq!(lead["available"], 4);
        assert!(lead["finish_seconds"].as_f64().is_some_and(|t| t > 0.0));
        assert_eq!(route["candidates"][1]["state"], "queued");
        assert_eq!(route["candidates"][1]["available"], 0);
        assert_eq!(peers.preview(&api, model), route);
        assert_eq!(first(), 2);
        let start = Instant::now();
        for _ in 0..repeats {
            assert_eq!(first(), 2);
        }
        if repeats > 0 {
            eprintln!(
                "{files} files per member, {:.1} us/plan",
                start.elapsed().as_secs_f64() * 1e6 / repeats as f64
            );
        }
        publish(1, 4);
        assert_eq!(first(), 1);
    }

    #[test]
    fn a_full_blackwell_routes_glimmer_to_an_idle_l40s() {
        route_glimmer(4, 0);
    }

    #[test]
    #[ignore = "routing benchmark"]
    fn glimmer_routing_bench() {
        for files in [0, 50, 500, 2000] {
            route_glimmer(files, 200);
        }
    }

    #[test]
    fn peer_adapters_are_public_ids_from_eligible_copies_only() {
        let peers = image_peers([
            json!({"id":"paint","kind":"image","lora_ids":["ink","/private/file",42],"on_disk":false}),
            json!({"id":"paint","kind":"image","lora_ids":["wash","ink"],"loaded":true}),
            json!({"id":"paint","kind":"image","lora_ids":["extra"],"on_disk":false}),
        ]);
        assert_eq!(peers.models(false)[0].1["lora_ids"], json!(["extra", "ink", "wash"]));
        assert_eq!(peers.models(true)[0].1["lora_ids"], json!(["ink", "wash"]));
    }

    #[test]
    fn lora_requests_never_auto_admit_a_bare_checkpoint() {
        let cache = crate::testdir::TestDir::new("unlisted-lora");
        crate::sd::tiny::write_pipeline(&cache.join("org--tiny")).unwrap();
        let opts = crate::server::ServerOptions::from_pairs(&format!(
            "web=0;update_check=0;keys_dir=none;learn_dir=none;log=0;auto_models=1;cache_dir={}",
            cache.path().display()
        ))
        .unwrap();
        let api = Api::new(opts).unwrap();
        let body = json!({"model":"org/tiny","prompt":"lake","size":"64x64","steps":1,"loras":[{"id":"ink"}]});
        for path in ["/v1/images/generations", "/images/edits/"] {
            let req = ApiRequest::new("POST", path, Some("application/json"), body.to_string().into_bytes());
            assert!(api.may_admit(&req));
            let response = api.handle(&req).collect();
            assert_eq!(response.status, 400);
            assert_eq!(serde_json::from_slice::<Value>(&response.body).unwrap()["error"]["param"], "loras");
            assert!(api.models.lookup("org/tiny").is_none());
        }
    }

    #[test]
    fn only_peers_advertising_the_whole_lora_selection_can_take_an_image_request() {
        let api =
            Api::new(crate::server::ServerOptions::from_pairs("web=0;update_check=0;keys_dir=none;learn_dir=none;log=0").unwrap()).unwrap();
        let peers = image_peers([
            // An old server, even with a load option that looks like a registration.
            json!({"id":"paint","kind":"image","loaded":true,"options":{"lora.ink":"local","lora.wash":"local"}}),
            json!({"id":"paint","kind":"image","loaded":true,"lora_ids":["ink","blue"]}),
            json!({"id":"paint","kind":"image","on_disk":true,"lora_ids":["wash","ink"]}),
        ]);
        let order = |req: ApiRequest| peers.plan(&api, &req, &req.path, true).map(|p| p.unwrap().order);
        let ask = |loras: Value| {
            let body = json!({"model":"paint","prompt":"a lake","loras":loras});
            order(ApiRequest::new(
                "POST",
                "/v1/images/generations",
                Some("application/json"),
                body.to_string().into_bytes(),
            ))
        };
        let pair = json!([{"id":"ink"},{"id":"wash","scale":-0.5}]);
        assert_eq!(ask(pair.clone()).unwrap(), [3]);
        let form = format!(
            "--B\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\npaint\r\n--B\r\nContent-Disposition: form-data; name=\"loras\"\r\n\r\n{pair}\r\n--B--\r\n"
        );
        let req = ApiRequest::new(
            "POST",
            "/v1/images/edits",
            Some("multipart/form-data; boundary=B"),
            form.into_bytes(),
        );
        assert_eq!(order(req).unwrap(), [3]);
        for ids in [json!([{"id":"blue"},{"id":"wash"}]), json!([{"id":"unknown"}])] {
            let err = ask(ids).unwrap_err();
            assert_eq!((err.status, err.param), (400, Some("loras")));
        }
        assert!(ask(json!([])).unwrap().contains(&1));
    }

    #[test]
    fn ranking() {
        let c = |at: usize, class: u8, version: &str| Cand {
            draining: false,
            suspect: false,
            never: false,
            class,
            finish: 0,
            estimate: None,
            parallel: 1,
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
        // One whole round ahead on a busy GPU. A free session on a second
        // one gives the caller a first token now, at similar total latency.
        let quick = AnswerEstimate {
            score_seconds: place::POLICY.horizon_request / place::POLICY.small_enough,
            ready_seconds: 1.25,
            speed: 500.0,
            device: "cuda",
            basis: place::Basis::Observed,
            gpu_chat: true,
        };
        assert_eq!(quick.finish_seconds(&c(0, 0, "1")), Some(4.0));
        assert_eq!(quick.finish_seconds(&c(0, 1, "1")), Some(5.25));
        assert_eq!(
            quick.finish_seconds(&Cand {
                requests: 1,
                ..c(0, 2, "1")
            }),
            Some(8.0)
        );
        let overflow = |other: Cand, seconds, gpu| {
            let mut v = vec![
                Cand {
                    requests: 1,
                    ..c(0, 2, "1")
                },
                other,
            ];
            for (c, (seconds, gpu_chat)) in v.iter_mut().zip([(10.0, true), (seconds, gpu)]) {
                c.estimate = Some(AnswerEstimate {
                    score_seconds: seconds,
                    ready_seconds: 0.0,
                    speed: 20.0,
                    device: "cuda",
                    basis: place::Basis::Estimated,
                    gpu_chat,
                });
            }
            rank_finish(&mut v);
            order(v)
        };
        let idle = c(1, 0, "1");
        assert!(finish_step(12.0) > finish_step(10.0));
        assert_eq!(overflow(idle, 12.0, true), [1, 0]);
        assert_eq!(overflow(idle, 16.0, true), [0, 1]);
        assert_eq!(overflow(idle, 12.0, false), [0, 1]);
        assert_eq!(
            overflow(
                Cand {
                    requests: 1,
                    parallel: 2,
                    ..idle
                },
                12.0,
                true
            ),
            [0, 1]
        );
        assert_eq!(overflow(Cand { suspect: true, ..idle }, 12.0, true), [0, 1]);
        assert_eq!(overflow(c(1, 1, "1"), 12.0, true), [0, 1]);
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
        // A machine that made no progress lately comes after every other, whatever it has
        // loaded, and stays in the order: it is what the request falls back on.
        let (mut stuck, fresh) = (c(0, 0, "1"), c(1, 1, "1"));
        stuck.suspect = true;
        assert_eq!(order(vec![stuck, fresh]), [1, 0]);
        assert_eq!(order(vec![stuck]), [0]);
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
    fn conversation_counts_only_read_a_continuations_date() {
        let peers = Peers::new(&Default::default()).unwrap();
        for (path, count, opening, next) in [
            (
                "/v1/chat/completions",
                "/v1/tokenize",
                json!({"messages":[{"role":"user","content":"hi"}]}),
                json!({"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"hello"},{"role":"user","content":"hi"}]}),
            ),
            (
                "/v1/messages",
                "/v1/messages/count_tokens",
                json!({"system":"s","messages":[{"role":"user","content":"hi"}]}),
                json!({"system":"s","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"hello"},{"role":"user","content":"hi"}]}),
            ),
            (
                "/v1/responses",
                "/v1/responses/input_tokens",
                json!({"instructions":"s","input":"hi"}),
                json!({"instructions":"s","input":[{"role":"user","content":"hi"},{"role":"assistant","content":"hello"},{"role":"user","content":"hi"}]}),
            ),
        ] {
            let route = |p, v: &Value, now| peers.route_conversation(&ApiRequest::post_json(p, &v.to_string()), p, "m", now);
            assert_eq!(route(count, &opening, 10).1, None);
            assert_eq!(route(count, &next, 11).1, None);
            let (key, start) = route(path, &opening, 20);
            assert!(key.is_some());
            assert_eq!(start, Some(20));
            let tick = lock(&peers.routes).tick;
            assert_eq!(route(count, &opening, 30), (key, None));
            assert_eq!(route(count, &next, 40), (key, Some(20)));
            assert_eq!(lock(&peers.routes).tick, tick);
            assert_eq!(route(path, &next, 50), (key, Some(20)));
            assert_eq!(route(path, &opening, 60), (key, Some(60)));
            assert_eq!(route(count, &next, 70), (key, Some(60)));
        }
    }

    #[test]
    fn conversation_keys() {
        let chat = |body: &str, session: Option<&str>| {
            let mut r = ApiRequest::post_json("/v1/chat/completions", body);
            r.session = session.map(str::to_string);
            conversation(&r, "/v1/chat/completions", "m").0
        };
        let first = r#"{"model":"m","messages":[{"role":"system","content":"s"},{"role":"user","content":"a"}]}"#;
        let later = r#"{"model":"m","messages":[{"role":"system","content":"s"},{"role":"user","content":"a"},{"role":"assistant","content":"b"},{"role":"user","content":"c"}]}"#;
        let other = r#"{"model":"m","messages":[{"role":"system","content":"s"},{"role":"user","content":"z"}]}"#;
        let responses = |body: &str| {
            let path = "/v1/responses";
            conversation(&ApiRequest::post_json(path, body), path, "m").0
        };
        let opening = responses(r#"{"instructions":"s","input":"a"}"#);
        let followup = responses(
            r#"{"instructions":"s","input":[{"role":"user","content":[{"type":"input_text","text":"a"}]},{"role":"assistant","content":[{"type":"output_text","text":"b"}]},{"role":"user","content":"c"}]}"#,
        );
        assert!(opening.is_some());
        assert_eq!(opening, followup);
        assert_ne!(opening, responses(r#"{"instructions":"s","input":"z"}"#));
        assert!(chat(first, None).is_some());
        assert_eq!(chat(first, None), chat(later, None));
        assert_ne!(chat(first, None), chat(other, None));
        // The client's own name for the conversation wins over its content.
        assert_eq!(chat(first, Some("ses_1")), chat(other, Some("ses_1")));
        assert_ne!(chat(first, Some("ses_1")), chat(first, Some("ses_2")));
        let r = ApiRequest::post_json("/v1/embeddings", r#"{"model":"m","input":"x"}"#);
        assert_eq!(conversation(&r, "/v1/embeddings", "m").0, None);
    }
}
