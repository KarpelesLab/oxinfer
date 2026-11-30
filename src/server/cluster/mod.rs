//! The cluster: servers that were told of one another once and then work as one, without a
//! master (docs/cluster.md).
//!
//! Every member runs the whole server. Each holds the cluster secret, from which it derives the
//! cluster's certificate authority ([`ident`]); members talk over mutual TLS 1.3 on the cluster
//! port ([`link`]), so only holders of the secret can speak to one another, and what they say is
//! encrypted. Over those links travel: HTTP requests handled by the member's ordinary request
//! handler (the member's state and its view of the membership every couple of seconds, pings,
//! and the clients' requests forwarded to the member that should run them: [`super::peer`]), a
//! bounded burst to measure a link's throughput, and the rows of a model split between two
//! members ([`auto`], [`crate::split`]).
//!
//! A member is known by its node id (of its own key) and reached at any of its addresses: those
//! it lists (its interfaces), those other members saw it connect from. Each address is probed;
//! the working one with the least cost (round trip, plus the time a megabyte takes at the
//! measured rate) carries the traffic.

pub(crate) mod auto;
pub(crate) mod ident;
pub(crate) mod link;
pub(crate) mod models;
pub(crate) mod net;
#[cfg(test)]
mod tests;

pub use ident::Secret;

use super::peer::{self, Peer, Wire};
use super::{Api, ApiError, ApiRequest, ApiResponse, ApiResult, Output};
use anyhow::{Context, Result, anyhow, bail};
use ident::Identity;
use link::Link;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{IpAddr, SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, Weak};
use std::time::{Duration, Instant};

/// The cluster protocol this build speaks, and the oldest it still understands. Members agree
/// on the highest both have; unknown fields of a message are ignored, so a field can be added
/// without a new version.
pub const PROTOCOL: u32 = 1;
pub const PROTOCOL_MIN: u32 = 1;

/// The most addresses kept for one member.
const MAX_ADDRS: usize = 16;
/// The longest a connection to a member may take to open.
const CONNECT: Duration = Duration::from_secs(2);
/// How long a member that left is remembered as gone (so that the others' view of the
/// membership does not bring it back).
const TOMB: Duration = Duration::from_secs(90);
/// How long a farewell stands against a handshake of the member that sent it: one of its
/// connections that was opening when it said it leaves completes after the farewell, and is not
/// the member coming back.
const TOMB_FIRM: Duration = Duration::from_secs(3);

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn io_err(msg: impl Into<String>) -> std::io::Error {
    std::io::Error::other(msg.into())
}

/// The cluster settings of [`super::ServerOptions`].
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct ClusterOptions {
    /// Take part in a cluster: open the cluster port and keep the membership (key `cluster`).
    /// Also turned on by [`ClusterOptions::join`], by [`ClusterOptions::resume`], and while the
    /// server runs (`POST /v1/cluster/enable`, `/v1/cluster/join`).
    pub enabled: bool,
    /// Take part again when the state directory says this server did before (key
    /// `cluster_resume`; off by default, on for `oxinfer serve` / `web`, whose `--no-cluster`
    /// turns it off): a member that restarts rejoins by itself.
    pub resume: bool,
    /// Where the cluster port listens (key `cluster_listen`, `ADDR:PORT`; default: the HTTP
    /// listener's address, its port plus one, or the port last used).
    pub listen: Option<String>,
    /// Where the secret, this node's key and the membership are kept (key `cluster_dir`;
    /// default `~/.cache/oxinfer/cluster`, private to the user).
    pub dir: Option<PathBuf>,
    /// A member to join at start: its `HOST:PORT` (the HTTP port or the cluster port; key
    /// `join`), with [`ClusterOptions::secret`].
    pub join: Option<String>,
    /// The secret of the cluster to join (key `cluster_secret`; `@FILE` reads it from a file).
    pub secret: Option<String>,
    /// More addresses (`HOST` or `HOST:PORT`) to tell the other members this node is reachable
    /// at (key `cluster_advertise`, repeatable).
    pub advertise: Vec<String>,
    /// For tests: the version and protocol range this node claims, and short intervals.
    #[doc(hidden)]
    pub version: Option<String>,
    #[doc(hidden)]
    pub protocol: Option<(u32, u32)>,
    #[doc(hidden)]
    pub fast: bool,
}

/// The intervals of the background work.
#[derive(Clone, Copy)]
pub(crate) struct Timing {
    pub tick: Duration,
    pub poll: Duration,
    pub probe: Duration,
    pub bench: Duration,
    pub tail_grace: Duration,
    pub front_grace: Duration,
    pub drain: Duration,
    pub upgrade_retry: Duration,
    /// How long a member must have been silent before what depends on it is ended (the other
    /// half of a split): a poll that got no answer once is not a member that is gone.
    pub gone: Duration,
    /// A member that was never reached, and has not connected for this long, is dropped.
    pub stranger: Duration,
}

impl Timing {
    fn of(fast: bool) -> Timing {
        let ms = Duration::from_millis;
        let s = Duration::from_secs;
        if fast {
            Timing {
                tick: ms(100),
                poll: ms(150),
                probe: s(1),
                bench: s(3600),
                tail_grace: s(1),
                front_grace: s(3),
                drain: ms(600),
                upgrade_retry: s(3600),
                gone: s(1),
                stranger: s(2),
            }
        } else {
            Timing {
                tick: s(1),
                poll: peer::POLL,
                probe: s(30),
                bench: s(600),
                tail_grace: s(20),
                front_grace: s(30),
                drain: s(6),
                upgrade_retry: s(1800),
                gone: s(20),
                stranger: s(120),
            }
        }
    }
}

/// One address of a member, with what its last probe measured.
#[derive(Clone, Debug, Default)]
struct Addr {
    /// None: not tried yet.
    ok: Option<bool>,
    error: Option<String>,
    /// The round trip of a small request, in microseconds (the least of three).
    rtt_us: Option<u64>,
    /// What a bounded burst got through the link, in bytes per second.
    bps: Option<u64>,
    /// The smaller of the two ends' interface MTUs, where both report one.
    mtu: Option<u32>,
    /// The slower of the two ends' link speeds, in Mb/s, where reported.
    link_mbps: Option<u64>,
    /// This machine's interface the address is reached through.
    iface: Option<String>,
    tried: Option<Instant>,
    benched: Option<Instant>,
    fails: u32,
    probing: bool,
    /// An address remembered from before the last start (not one given to join at): given up
    /// when nobody answers there for a while. The member, if it is one still, knows this node's
    /// address and comes back by itself.
    remembered: Option<Instant>,
}

impl Addr {
    /// What using the address costs, in microseconds: the round trip, plus the time a megabyte
    /// takes at the measured rate (else at the link's speed).
    fn cost(&self) -> Option<u64> {
        if self.ok != Some(true) {
            return None;
        }
        let rtt = self.rtt_us?;
        let rate = self.bps.or(self.link_mbps.map(|m| m * 125_000));
        Some(rtt + rate.map_or(0, |r| (1u64 << 20) * 1_000_000 / r.max(1)))
    }

    fn json(&self, addr: &str, preferred: bool) -> Value {
        json!({
            "addr": addr,
            "ok": self.ok,
            "preferred": preferred,
            "rtt_us": self.rtt_us,
            "bytes_per_sec": self.bps,
            "mtu": self.mtu,
            "link_mbps": self.link_mbps,
            "iface": self.iface,
            "cost_us": self.cost(),
            "error": self.error,
        })
    }
}

struct Member {
    addrs: BTreeMap<String, Addr>,
    peer: Arc<Peer>,
    /// It answered this node at least once.
    ever_up: bool,
    /// Since when it does not answer (None: it does).
    down_since: Option<Instant>,
    /// When it last connected to this node.
    contact: Instant,
    /// Set when the member's protocol range and this node's do not overlap.
    incompatible: Option<String>,
}

impl Member {
    /// The addresses to try, best first: the working ones by cost, then those not tried, then
    /// the failed ones.
    fn order(&self) -> Vec<String> {
        let mut v: Vec<(u8, u64, &String)> = self
            .addrs
            .iter()
            .map(|(a, s)| match (s.ok, s.cost()) {
                (Some(true), c) => (0, c.unwrap_or(u64::MAX), a),
                (None, _) => (1, 0, a),
                (Some(false), _) => (2, s.fails as u64, a),
            })
            .collect();
        v.sort();
        v.into_iter().map(|x| x.2.clone()).collect()
    }

    fn best(&self) -> Option<(&String, &Addr)> {
        self.addrs
            .iter()
            .filter_map(|(a, s)| s.cost().map(|c| (c, a, s)))
            .min_by_key(|x| x.0)
            .map(|x| (x.1, x.2))
    }
}

struct Listening {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
}

struct Inner {
    secret: Secret,
    node_seed: [u8; 32],
    ident: Arc<Identity>,
    enabled: bool,
    listening: Option<Listening>,
    /// The cluster port last used (kept across restarts: the others remember it).
    port: u16,
    members: BTreeMap<String, Member>,
    /// Addresses given to join at, whose member is not known yet.
    seeds: BTreeMap<String, Addr>,
    /// Members that left, until when they are remembered as gone.
    tombs: HashMap<String, Instant>,
    /// This node's addresses as other members saw them.
    observed: Vec<IpAddr>,
    ticking: bool,
    /// The state directory was read (it is not, for a server that takes no part).
    state_read: bool,
    /// The connections accepted on the cluster port, to end them with the server.
    accepted: Vec<TcpStream>,
    /// Counts the changes of cluster (a join, a leave): what was learned over a connection of
    /// the cluster before is not taken into the one after.
    epoch: u64,
}

/// A server's part in the cluster.
pub(crate) struct Cluster {
    opts: ClusterOptions,
    dir: PathBuf,
    version: String,
    protocol: (u32, u32),
    http_listen: String,
    log: bool,
    pub(crate) timing: Timing,
    st: Mutex<Inner>,
    api: OnceLock<Weak<Api>>,
    name: Option<String>,
    platform: OnceLock<crate::platform::Platform>,
    /// The models on disk, as last listed (the listing walks the cache).
    disk: Mutex<Option<(Instant, Value)>>,
    /// The cache folders that are not whole models, as last listed with them.
    partial: Mutex<Value>,
    pub(crate) auto: auto::Auto,
}

/// What is kept on disk.
struct Saved {
    secret: Secret,
    node_seed: [u8; 32],
    enabled: bool,
    port: u16,
    members: Vec<(String, Vec<String>)>,
}

fn state_file(dir: &std::path::Path) -> PathBuf {
    dir.join("state.json")
}

fn load(dir: &std::path::Path) -> Result<Option<Saved>> {
    let path = state_file(dir);
    let text = match std::fs::read_to_string(&path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e).with_context(|| format!("cluster state {}", path.display())),
    };
    let v: Value = serde_json::from_str(&text).with_context(|| format!("cluster state {}", path.display()))?;
    let s = |k: &str| {
        v.get(k)
            .and_then(Value::as_str)
            .with_context(|| format!("cluster state {}: no {k:?}", path.display()))
    };
    Ok(Some(Saved {
        secret: Secret::parse(s("secret")?)?,
        node_seed: ident::unhex::<32>(s("node_key")?).with_context(|| format!("cluster state {}: bad node key", path.display()))?,
        enabled: v.get("enabled").and_then(Value::as_bool).unwrap_or(false),
        port: v.get("port").and_then(Value::as_u64).unwrap_or(0) as u16,
        members: v
            .get("members")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(|m| {
                        let id = m.get("id")?.as_str()?.to_string();
                        let addrs = m
                            .get("addrs")?
                            .as_array()?
                            .iter()
                            .filter_map(|a| a.as_str().map(str::to_string))
                            .collect();
                        Some((id, addrs))
                    })
                    .collect()
            })
            .unwrap_or_default(),
    }))
}

/// The secret kept in `dir` (the default directory when None), for `oxinfer cluster secret`.
pub fn stored_secret(dir: Option<&std::path::Path>) -> Result<Option<Secret>> {
    let dir = dir.map(PathBuf::from).unwrap_or_else(default_dir);
    Ok(load(&dir)?.map(|s| s.secret))
}

/// The default state directory: `cluster` beside the prompt cache's default directory
/// (`~/.cache/oxinfer/cluster`).
pub fn default_dir() -> PathBuf {
    let pc = crate::snapshot::default_dir();
    pc.parent().map_or_else(|| pc.join("cluster"), |p| p.join("cluster"))
}

fn random_seed() -> [u8; 32] {
    use purecrypto::rng::{OsRng, RngCore};
    let mut b = [0u8; 32];
    OsRng.fill_bytes(&mut b);
    b
}

/// One line of JSON from a link (the hello and its answer), at most 8 KB.
fn read_json_line(r: &mut impl Read) -> std::io::Result<Value> {
    let mut line = Vec::new();
    let mut b = [0u8; 1];
    loop {
        if r.read(&mut b)? == 0 {
            return Err(io_err("the connection closed before the cluster hello"));
        }
        if b[0] == b'\n' {
            break;
        }
        line.push(b[0]);
        if line.len() > 8 << 10 {
            return Err(io_err("cluster hello too long"));
        }
    }
    serde_json::from_slice(&line).map_err(|e| io_err(format!("cluster hello: {e}")))
}

fn write_json_line(w: &mut impl Write, v: &Value) -> std::io::Result<()> {
    let mut s = v.to_string();
    s.push('\n');
    w.write_all(s.as_bytes())
}

/// The protocol two ranges agree on.
fn agree(mine: (u32, u32), theirs: (u32, u32)) -> Option<u32> {
    let v = mine.1.min(theirs.1);
    (v >= mine.0 && v >= theirs.0).then_some(v)
}

fn range_of(v: &Value) -> (u32, u32) {
    let n = |k: &str| v.get(k).and_then(Value::as_u64).unwrap_or(1) as u32;
    (n("protocol_min"), n("protocol"))
}

/// `HOST:PORT` with the port of `default_port` when `a` has none.
fn with_port(a: &str, default_port: u16) -> String {
    if a.parse::<IpAddr>().is_ok() {
        return SocketAddr::new(a.parse().expect("checked"), default_port).to_string();
    }
    if a.rsplit_once(':').is_some_and(|(_, p)| p.parse::<u16>().is_ok()) {
        a.to_string()
    } else {
        format!("{a}:{default_port}")
    }
}

impl Cluster {
    /// The cluster of a server with these options: its state read from disk, nothing started
    /// ([`Cluster::attach`] does that once the server exists).
    pub fn new(o: &super::ServerOptions) -> Result<Arc<Cluster>> {
        let opts = o.cluster.clone();
        let dir = opts.dir.clone().unwrap_or_else(default_dir);
        // A server that takes no part does not touch the state directory.
        let read = opts.enabled || opts.join.is_some() || opts.resume;
        let saved = if read { load(&dir)? } else { None };
        let enabled = opts.enabled || opts.join.is_some() || saved.as_ref().is_some_and(|s| s.enabled);
        let (secret, node_seed, port, members) = match saved {
            Some(s) => (s.secret, s.node_seed, s.port, s.members),
            None => (Secret::generate(), random_seed(), 0, Vec::new()),
        };
        let ident = Arc::new(Identity::derive(&secret, &node_seed)?);
        let timing = Timing::of(opts.fast);
        let c = Arc::new(Cluster {
            dir,
            version: opts.version.clone().unwrap_or_else(|| env!("CARGO_PKG_VERSION").to_string()),
            protocol: opts.protocol.unwrap_or((PROTOCOL_MIN, PROTOCOL)),
            http_listen: o.listen.clone(),
            log: o.log,
            timing,
            st: Mutex::new(Inner {
                secret,
                node_seed,
                ident,
                enabled,
                listening: None,
                port,
                members: BTreeMap::new(),
                seeds: BTreeMap::new(),
                tombs: HashMap::new(),
                observed: Vec::new(),
                ticking: false,
                state_read: read,
                accepted: Vec::new(),
                epoch: 0,
            }),
            api: OnceLock::new(),
            name: super::web::hostname(),
            platform: OnceLock::new(),
            disk: Mutex::new(None),
            partial: Mutex::new(Value::Array(Vec::new())),
            auto: auto::Auto::default(),
            opts,
        });
        // The members remembered from before are met again by their addresses.
        if enabled {
            let mut st = lock(&c.st);
            for (_, addrs) in members {
                for a in addrs {
                    st.seeds.entry(a).or_default().remembered = Some(Instant::now());
                }
            }
        }
        Ok(c)
    }

    /// Starts the cluster's part of a server that was just built: the cluster port, the join
    /// asked for at start, the background work.
    pub fn attach(self: &Arc<Self>, api: &Arc<Api>) -> Result<()> {
        let _ = self.api.set(Arc::downgrade(api));
        if !lock(&self.st).enabled {
            return Ok(());
        }
        self.start()?;
        if let Some(addr) = self.opts.join.clone() {
            let secret = self
                .opts
                .secret
                .as_deref()
                .context("join: the cluster's secret is needed (cluster_secret, --cluster-secret, or $OXINFER_CLUSTER_SECRET)")?;
            let secret = match secret.strip_prefix('@') {
                Some(file) => std::fs::read_to_string(file).with_context(|| format!("cluster secret file {file}"))?,
                None => secret.to_string(),
            };
            // A member that is not up yet is met when it is: the secret is taken either way.
            if let Err(e) = self.join(&addr, &secret, false) {
                bail!("join {addr}: {e:#}");
            }
        }
        Ok(())
    }

    pub(crate) fn api(&self) -> Option<Arc<Api>> {
        self.api.get()?.upgrade()
    }

    /// This node's version (for the members' preference of the newest).
    pub fn version(&self) -> &str {
        &self.version
    }

    pub fn node_id(&self) -> String {
        lock(&self.st).ident.node_id.clone()
    }

    pub fn enabled(&self) -> bool {
        lock(&self.st).enabled
    }

    /// How often the members (and the static peers) are asked for their state.
    pub fn poll_every(&self) -> Duration {
        self.timing.poll
    }

    fn platform(&self) -> &crate::platform::Platform {
        self.platform.get_or_init(crate::platform::detect)
    }

    /// The backend models run on here: the active one, else the one a load would pick.
    fn backend(&self) -> (&'static str, Option<&crate::platform::GpuInfo>) {
        let gpu = self.platform().auto_order().find(|g| !g.is_software());
        match (crate::gpu::active(), gpu) {
            (Some(b), g) => (b.name(), g),
            (None, Some(g)) => (g.kind.as_str(), Some(g)),
            (None, None) => ("cpu", None),
        }
    }

    /// 0 when models run on a GPU here, 1 on the CPU.
    pub fn device_rank(&self) -> u8 {
        (self.backend().0 == "cpu") as u8
    }

    /// How far member `id` is, by its best address's round trip: 0 under a millisecond, 1 under
    /// ten, 2 under a hundred, 3 beyond or unknown.
    pub fn far(&self, id: &str) -> u8 {
        let st = lock(&self.st);
        match st.members.get(id).and_then(|m| m.best()).and_then(|(_, a)| a.rtt_us) {
            Some(r) if r < 1_000 => 0,
            Some(r) if r < 10_000 => 1,
            Some(r) if r < 100_000 => 2,
            _ => 3,
        }
    }

    /// Whether member `id` is gone: known, and silent for longer than a missed poll or two.
    pub(crate) fn gone(&self, id: &str) -> bool {
        match lock(&self.st).members.get(id) {
            Some(m) => m.ever_up && m.down_since.is_some_and(|t| t.elapsed() >= self.timing.gone),
            None => true,
        }
    }

    /// What using the link to member `id` costs (see [`Addr::cost`]).
    pub(crate) fn cost(&self, id: &str) -> Option<u64> {
        lock(&self.st).members.get(id).and_then(|m| m.best()).and_then(|(_, a)| a.cost())
    }

    fn save(&self, st: &Inner) {
        let v = json!({
            "version": 1,
            "secret": st.secret.to_text(),
            "node_key": ident::hex(&st.node_seed),
            "enabled": st.enabled,
            "port": st.port,
            "members": st.members.iter().filter(|(_, m)| !m.peer.is_gone() && m.ever_up).map(|(id, m)| json!({
                "id": id,
                "addrs": m.addrs.keys().collect::<Vec<_>>(),
            })).collect::<Vec<_>>(),
        });
        let r = crate::snapshot::private_dir(&self.dir).and_then(|()| {
            let path = state_file(&self.dir);
            let tmp = self.dir.join(format!("state.json.{}.tmp", std::process::id()));
            let mut o = std::fs::OpenOptions::new();
            o.write(true).create(true).truncate(true);
            #[cfg(any(unix, target_os = "fullrust"))]
            {
                use std::os::unix::fs::OpenOptionsExt;
                o.mode(0o600);
            }
            let mut f = o.open(&tmp)?;
            f.write_all(serde_json::to_string_pretty(&v)?.as_bytes())?;
            f.sync_all().ok();
            drop(f);
            std::fs::rename(&tmp, &path)?;
            Ok(())
        });
        if let Err(e) = r {
            eprintln!("[WARNING: cluster: cannot write {}: {e:#}]", state_file(&self.dir).display());
        }
    }

    /// Opens the cluster port and starts the background work (once).
    fn start(self: &Arc<Self>) -> Result<()> {
        let mut st = lock(&self.st);
        // Turned on while running: what the state directory holds from before is this node's.
        if !st.state_read {
            st.state_read = true;
            if let Some(s) = load(&self.dir)? {
                st.ident = Arc::new(Identity::derive(&s.secret, &s.node_seed)?);
                (st.secret, st.node_seed, st.port) = (s.secret, s.node_seed, s.port);
                for a in s.members.into_iter().flat_map(|m| m.1) {
                    st.seeds.entry(a).or_default().remembered = Some(Instant::now());
                }
            }
        }
        st.enabled = true;
        if st.listening.is_none() {
            let (listener, explicit) = self.bind(st.port)?;
            let addr = listener.local_addr()?;
            st.port = addr.port();
            let stop = Arc::new(AtomicBool::new(false));
            st.listening = Some(Listening { addr, stop: stop.clone() });
            let me = Arc::downgrade(self);
            std::thread::Builder::new().name("oxinfer-cluster".into()).spawn(move || {
                for conn in listener.incoming() {
                    if stop.load(Ordering::Relaxed) {
                        break;
                    }
                    let (Ok(tcp), Some(c)) = (conn, me.upgrade()) else { break };
                    let _ = std::thread::Builder::new()
                        .name("oxinfer-cluster-conn".into())
                        .spawn(move || c.serve(tcp));
                }
            })?;
            if self.log {
                eprintln!(
                    "[cluster: node {} listening on {addr}{}]",
                    &st.ident.node_id[..8],
                    if explicit {
                        ""
                    } else {
                        " (the HTTP port plus one, or the next free one)"
                    }
                );
            }
        }
        self.save(&st);
        if !st.ticking {
            st.ticking = true;
            let me = Arc::downgrade(self);
            let tick = self.timing.tick;
            std::thread::Builder::new().name("oxinfer-cluster-tick".into()).spawn(move || {
                loop {
                    std::thread::sleep(tick);
                    let Some(c) = me.upgrade() else { break };
                    let Some(api) = c.api() else {
                        // (Before `attach`, or the server is gone.)
                        if c.api.get().is_some() {
                            break;
                        }
                        continue;
                    };
                    if !c.enabled() {
                        continue;
                    }
                    c.probe_due();
                    auto::tick(&c, &api);
                }
                // The server is gone: so is its port.
                if let Some(c) = me.upgrade() {
                    c.stop_listening();
                }
            })?;
        }
        Ok(())
    }

    /// Ends the cluster's part of the server: the port closes, the members' connections end.
    /// (A process that exits does not need it; a server stopped inside a living process does.)
    pub fn shutdown(&self) {
        self.stop_listening();
        let mut st = lock(&self.st);
        st.enabled = false;
        for t in st.accepted.drain(..) {
            let _ = t.shutdown(std::net::Shutdown::Both);
        }
        for m in st.members.values() {
            m.peer.end_flights();
        }
    }

    fn stop_listening(&self) {
        if let Some(l) = lock(&self.st).listening.take() {
            l.stop.store(true, Ordering::Relaxed);
            // (Wakes the accept.)
            let mut a = l.addr;
            if a.ip().is_unspecified() {
                a.set_ip(if a.is_ipv4() {
                    IpAddr::from([127, 0, 0, 1])
                } else {
                    IpAddr::from([0u16, 0, 0, 0, 0, 0, 0, 1])
                });
            }
            let _ = TcpStream::connect_timeout(&a, Duration::from_millis(200));
        }
    }

    /// Binds the cluster port: the one asked for, else the HTTP listener's address with the
    /// port used before, its port plus one, or the next free one.
    fn bind(&self, last: u16) -> Result<(TcpListener, bool)> {
        if let Some(l) = &self.opts.listen {
            return Ok((TcpListener::bind(l.as_str()).with_context(|| format!("cluster: bind {l}"))?, true));
        }
        let http: SocketAddr = self
            .http_listen
            .to_socket_addrs()
            .ok()
            .and_then(|mut a| a.next())
            .with_context(|| format!("cluster: listen address {:?}", self.http_listen))?;
        let mut ports: Vec<u16> = Vec::new();
        if last != 0 {
            ports.push(last);
        }
        if http.port() != 0 {
            ports.extend((1..=20).filter_map(|i| http.port().checked_add(i)));
        }
        ports.push(0);
        let mut err = None;
        for p in ports {
            match TcpListener::bind(SocketAddr::new(http.ip(), p)) {
                Ok(l) => return Ok((l, false)),
                Err(e) => err = Some(e),
            }
        }
        Err(anyhow!(
            "cluster: bind {}: {}",
            http.ip(),
            err.map(|e| e.to_string()).unwrap_or_default()
        ))
    }

    /// The addresses this node tells the others it is reachable at.
    fn my_addrs(&self, st: &Inner) -> Vec<String> {
        let Some(l) = &st.listening else { return Vec::new() };
        let port = l.addr.port();
        let mut out: Vec<String> = Vec::new();
        let mut add = |a: String| {
            if !out.contains(&a) {
                out.push(a);
            }
        };
        if l.addr.ip().is_unspecified() {
            for ip in net::local_addrs() {
                add(SocketAddr::new(ip, port).to_string());
            }
            for ip in &st.observed {
                add(SocketAddr::new(*ip, port).to_string());
            }
        } else {
            add(l.addr.to_string());
        }
        for a in &self.opts.advertise {
            add(with_port(a, port));
        }
        out
    }

    // ---- links -------------------------------------------------------------------------------

    /// Connects to `addr`, authenticates, and says what the connection is for (`kind`: `http`,
    /// `bench`, `split`). The member's answer to the hello comes back with the link.
    fn dial_addr(
        &self,
        ident: &Identity,
        addr: &str,
        expect: Option<&str>,
        kind: &str,
        extra: &Value,
        timeout: Duration,
    ) -> std::io::Result<(Link, Value)> {
        let sa = addr
            .to_socket_addrs()?
            .next()
            .ok_or_else(|| io_err(format!("{addr} resolves to nothing")))?;
        let mut link = Link::connect(ident, &sa, timeout)?;
        if link.peer == ident.node_id {
            return Err(io_err("this node itself"));
        }
        if let Some(id) = expect
            && link.peer != id
        {
            return Err(io_err(format!("another member answers there now ({})", &link.peer[..8])));
        }
        let port = lock(&self.st).listening.as_ref().map(|l| l.addr.port());
        let mut hello = json!({
            "protocol": self.protocol.1,
            "protocol_min": self.protocol.0,
            "version": self.version,
            "port": port,
            "kind": kind,
        });
        if let (Some(h), Some(e)) = (hello.as_object_mut(), extra.as_object()) {
            for (k, v) in e {
                h.insert(k.clone(), v.clone());
            }
        }
        link.tcp().set_read_timeout(Some(if kind == "split" {
            Duration::from_secs(1800)
        } else {
            Duration::from_secs(8)
        }))?;
        write_json_line(&mut link, &hello)?;
        let answer = read_json_line(&mut link)?;
        link.tcp().set_read_timeout(None)?;
        if answer.get("ok").and_then(Value::as_bool) != Some(true) {
            let msg = answer.get("error").and_then(Value::as_str).unwrap_or("refused").to_string();
            if answer.get("incompatible").and_then(Value::as_bool) == Some(true) {
                self.set_incompatible(&link.peer, Some(msg.clone()));
            }
            // (The member's own refusal: the address works.)
            return Err(std::io::Error::new(std::io::ErrorKind::PermissionDenied, msg));
        }
        Ok((link, answer))
    }

    fn set_incompatible(&self, id: &str, why: Option<String>) {
        if let Some(m) = lock(&self.st).members.get_mut(id) {
            m.incompatible = why;
        }
    }

    /// A link to member `id` over its best address (the others after it), for `kind`.
    pub fn dial(&self, id: &str, kind: &str, extra: &Value) -> std::io::Result<Link> {
        let (ident, addrs) = {
            let st = lock(&self.st);
            let m = st.members.get(id).ok_or_else(|| io_err("not a member of the cluster"))?;
            if let Some(why) = &m.incompatible {
                return Err(io_err(why.clone()));
            }
            (st.ident.clone(), m.order())
        };
        let mut last = io_err("no address known");
        for a in addrs {
            match self.dial_addr(&ident, &a, Some(id), kind, extra, CONNECT) {
                Ok((l, _)) => return Ok(l),
                Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => return Err(e),
                Err(e) => {
                    let mut st = lock(&self.st);
                    if let Some(s) = st.members.get_mut(id).and_then(|m| m.addrs.get_mut(&a)) {
                        s.ok = Some(false);
                        s.error = Some(e.to_string());
                        s.fails += 1;
                    }
                    last = e;
                }
            }
        }
        Err(last)
    }

    /// One request to member `id` over a new link, and the JSON it answers (None: no answer).
    pub(crate) fn rpc(&self, id: &str, method: &str, path: &str, body: &Value) -> Option<Value> {
        let link = self.dial(id, "http", &Value::Null).ok()?;
        let (status, out, _) = peer::call(
            Wire::Tls(Box::new(link)),
            method,
            path,
            body.to_string().as_bytes(),
            Duration::from_secs(5),
            1 << 20,
        )
        .ok()?;
        (status == 200).then(|| serde_json::from_slice(&out).ok()).flatten()
    }

    /// The host name member `id` gave (its short id before it did).
    pub(crate) fn name_of(&self, id: &str) -> String {
        let raw = lock(&self.st).members.get(id).and_then(|m| m.peer.raw());
        raw.as_ref()
            .and_then(|r| r.pointer("/node/name"))
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| id[..id.len().min(8)].to_string())
    }

    /// The member `id`, made known if it is not (and no longer gone if it had left).
    fn member<'a>(self: &Arc<Self>, st: &'a mut Inner, api: &Api, id: &str) -> &'a mut Member {
        if !st.members.contains_key(id) {
            let peer = api.peers.member(self, id);
            st.members.insert(
                id.to_string(),
                Member {
                    addrs: BTreeMap::new(),
                    peer,
                    ever_up: false,
                    down_since: None,
                    contact: Instant::now(),
                    incompatible: None,
                },
            );
            if self.log {
                eprintln!("[cluster: member {} joined the map]", &id[..id.len().min(8)]);
            }
        }
        let m = st.members.get_mut(id).expect("inserted above");
        if m.peer.is_gone() {
            m.peer.set_gone(false);
        }
        m
    }

    /// Notes addresses of member `id`, learned in the cluster of `epoch` (ignored: this node, a
    /// member that left, what was learned before this node changed cluster).
    fn learn(self: &Arc<Self>, id: &str, addrs: &[String], epoch: u64) {
        let Some(api) = self.api() else { return };
        if id.len() != 32 {
            return;
        }
        let mut st = lock(&self.st);
        if epoch != st.epoch || id == st.ident.node_id || st.tombs.get(id).is_some_and(|t| Instant::now() < *t) {
            return;
        }
        let known = st.members.get(id).is_some_and(|m| !m.peer.is_gone());
        let m = self.member(&mut st, &api, id);
        let mut new = !known;
        for a in addrs {
            if m.addrs.len() < MAX_ADDRS && !m.addrs.contains_key(a) && a.to_socket_addrs().is_ok() {
                m.addrs.insert(a.clone(), Addr::default());
                new = true;
            }
        }
        for a in addrs {
            st.seeds.remove(a);
        }
        if new {
            self.save(&st);
        }
    }

    /// The server's side of a connection to the cluster port.
    fn serve(self: Arc<Self>, tcp: TcpStream) {
        let (ident, epoch) = {
            let mut st = lock(&self.st);
            if st.listening.is_none() {
                return;
            }
            st.accepted.retain(|t| t.peer_addr().is_ok());
            if let Ok(t) = tcp.try_clone() {
                st.accepted.push(t);
            }
            (st.ident.clone(), st.epoch)
        };
        let from = tcp.peer_addr().ok();
        let local = tcp.local_addr().ok();
        let mut link = match Link::accept(&ident, tcp) {
            Ok(l) => l,
            Err(e) => {
                if self.log {
                    eprintln!(
                        "[cluster: a connection from {} was refused: {e}]",
                        from.map(|a| a.to_string()).unwrap_or_default()
                    );
                }
                return;
            }
        };
        if link.peer == ident.node_id {
            return;
        }
        let _ = link.tcp().set_read_timeout(Some(Duration::from_secs(8)));
        let Ok(hello) = read_json_line(&mut link) else { return };
        let _ = link.tcp().set_read_timeout(None);
        let theirs = range_of(&hello);
        let Some(_proto) = agree(self.protocol, theirs) else {
            let msg = format!(
                "incompatible cluster protocol: this member (oxinfer {}) speaks versions {} to {}, the other (oxinfer {}) {} to {}: update the older one",
                self.version,
                self.protocol.0,
                self.protocol.1,
                hello.get("version").and_then(Value::as_str).unwrap_or("?"),
                theirs.0,
                theirs.1
            );
            let _ = write_json_line(&mut link, &json!({"ok": false, "incompatible": true, "error": msg}));
            // (Shown on this side too.)
            if let (Some(a), Some(p)) = (from, hello.get("port").and_then(Value::as_u64)) {
                self.learn(&link.peer, &[SocketAddr::new(a.ip(), p as u16).to_string()], epoch);
            }
            if let Some(m) = lock(&self.st).members.get_mut(&link.peer) {
                m.contact = Instant::now();
            }
            self.set_incompatible(&link.peer, Some(msg));
            return;
        };
        self.set_incompatible(&link.peer, None);
        // Whoever completes the handshake holds the secret: a member, at the address it came
        // from (with the cluster port it says it listens on). Not one that said it leaves a
        // moment ago: that farewell stands (it is not learned below), an older one does not.
        {
            let mut st = lock(&self.st);
            let firm = Instant::now() + (TOMB - TOMB_FIRM);
            if st.tombs.get(&link.peer).is_some_and(|until| *until <= firm) {
                st.tombs.remove(&link.peer);
            }
            if let Some(m) = st.members.get_mut(&link.peer) {
                m.contact = Instant::now();
            }
        }
        if let (Some(a), Some(p)) = (from, hello.get("port").and_then(Value::as_u64)) {
            self.learn(&link.peer, &[SocketAddr::new(a.ip(), p as u16).to_string()], epoch);
        }
        let kind = hello.get("kind").and_then(Value::as_str).unwrap_or_default().to_string();
        let iface = local.and_then(|l| net::iface_of(l.ip()));
        let mut answer = json!({
            "ok": true,
            "protocol": self.protocol.1,
            "protocol_min": self.protocol.0,
            "version": self.version,
            "seen": from.map(|a| a.ip().to_string()),
            "mtu": iface.as_ref().and_then(|i| i.mtu),
            "link_mbps": iface.as_ref().and_then(|i| i.speed_mbps),
        });
        match kind.as_str() {
            "http" => {
                if write_json_line(&mut link, &answer).is_ok() {
                    self.serve_http(link, from);
                }
            }
            "bench" => {
                if write_json_line(&mut link, &answer).is_ok() {
                    let _ = bench_sink(&mut link);
                }
            }
            "split" => auto::serve_split(&self, link, &hello, &mut answer),
            other => {
                let _ = write_json_line(
                    &mut link,
                    &json!({"ok": false, "error": format!("unknown connection kind {other:?}")}),
                );
            }
        }
    }

    /// HTTP requests of a member, handled as the HTTP listener's are (`/v1` only), the member
    /// taking the place of the API key.
    fn serve_http(&self, link: Link, from: Option<SocketAddr>) {
        let peer = link.peer.clone();
        let tcp = link.tcp().try_clone().ok();
        let mut r = BufReader::with_capacity(64 << 10, link);
        loop {
            if let Some(t) = &tcp {
                let _ = t.set_read_timeout(Some(Duration::from_secs(120)));
            }
            let mut line = String::new();
            match r.by_ref().take(16 << 10).read_line(&mut line) {
                Ok(n) if n > 0 && line.ends_with('\n') => {}
                _ => return,
            }
            let mut parts = line.split_whitespace();
            let (Some(method), Some(target)) = (parts.next(), parts.next()) else {
                return;
            };
            let (method, target) = (method.to_string(), target.to_string());
            // (Not held between requests: an idle link does not keep a stopped server alive.)
            let Some(api) = self.api() else { return };
            let (mut length, mut ct, mut session, mut forwarded, mut ua) = (0usize, None, None, None, None);
            for _ in 0..200 {
                let mut h = String::new();
                match r.by_ref().take(16 << 10).read_line(&mut h) {
                    Ok(n) if n > 0 && h.ends_with('\n') => {}
                    _ => return,
                }
                let h = h.trim_end();
                if h.is_empty() {
                    break;
                }
                let Some((k, v)) = h.split_once(':') else { continue };
                let v = v.trim().to_string();
                match k.to_ascii_lowercase().as_str() {
                    "content-length" => length = v.parse().unwrap_or(0),
                    "content-type" => ct = Some(v),
                    "x-session-id" => session = Some(v),
                    "x-oxinfer-forwarded" => forwarded = Some(v),
                    "user-agent" => ua = Some(v),
                    _ => {}
                }
            }
            if length > api.opts.max_body.max(4 << 20) {
                return;
            }
            let mut body = vec![0u8; length];
            if r.read_exact(&mut body).is_err() {
                return;
            }
            if let Some(t) = &tcp {
                let _ = t.set_read_timeout(None);
            }
            let mut req = ApiRequest::new(&method, &target, ct.as_deref(), body);
            req.cluster = Some(peer.clone());
            req.session = session;
            req.forwarded = forwarded;
            req.user_agent = ua;
            req.peer = from.map(|a| a.to_string());
            let out = if req.path.starts_with("/v1/") {
                api.handle(&req)
            } else {
                Output::Full(ApiError::new(404, "members are served /v1 only").response())
            };
            let w = r.get_mut();
            let ok = match out {
                Output::Full(resp) => {
                    let mut head = format!(
                        "HTTP/1.1 {} X\r\nContent-Type: {}\r\nContent-Length: {}\r\n\r\n",
                        resp.status,
                        resp.content_type,
                        resp.body.len()
                    )
                    .into_bytes();
                    head.extend_from_slice(&resp.body);
                    w.write_all(&head).is_ok()
                }
                Output::Stream { content_type, producer } => {
                    let head = format!("HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nTransfer-Encoding: chunked\r\n\r\n");
                    let mut ok = w.write_all(head.as_bytes()).is_ok();
                    if ok {
                        producer(&mut |b: &[u8]| {
                            if b.is_empty() {
                                return ok;
                            }
                            let mut chunk = format!("{:x}\r\n", b.len()).into_bytes();
                            chunk.extend_from_slice(b);
                            chunk.extend_from_slice(b"\r\n");
                            ok = ok && w.write_all(&chunk).is_ok();
                            ok
                        });
                        ok = ok && w.write_all(b"0\r\n\r\n").is_ok();
                    }
                    ok
                }
            };
            if !ok {
                return;
            }
        }
    }

    // ---- probing -----------------------------------------------------------------------------

    /// Probes the addresses that are due, each on its own thread.
    fn probe_due(self: &Arc<Self>) {
        let mut due: Vec<(Option<String>, String)> = Vec::new();
        {
            let mut st = lock(&self.st);
            let every = self.timing.probe;
            let is_due = |a: &Addr| {
                !a.probing
                    && a.tried.is_none_or(|t| {
                        // A failed address is tried again a little later each time, up to the
                        // probe interval; a working one at that interval.
                        let wait = if a.ok == Some(false) { (every / 8) * a.fails.min(8) } else { every };
                        t.elapsed() >= wait
                    })
            };
            for (a, s) in st.seeds.iter_mut() {
                if is_due(s) {
                    s.probing = true;
                    due.push((None, a.clone()));
                }
            }
            for (id, m) in st.members.iter_mut().filter(|(_, m)| !m.peer.is_gone() && m.incompatible.is_none()) {
                for (a, s) in m.addrs.iter_mut() {
                    if is_due(s) {
                        s.probing = true;
                        due.push((Some(id.clone()), a.clone()));
                    }
                }
            }
            let now = Instant::now();
            st.tombs.retain(|_, t| now < *t);
            let patience = self.timing.stranger;
            st.seeds
                .retain(|_, a| a.probing || a.ok != Some(false) || a.remembered.is_none_or(|t| t.elapsed() < patience));
            // Who answers, and since when the others do not.
            let mut met = false;
            for m in st.members.values_mut() {
                if m.peer.is_up() {
                    met |= !m.ever_up;
                    (m.ever_up, m.down_since) = (true, None);
                } else {
                    m.down_since.get_or_insert(now);
                }
            }
            // (A member is kept across restarts from the moment it answered.)
            if met {
                self.save(&st);
            }
        }
        // A node that connected (it holds the secret) but was never reached, and has not been
        // heard of since: a process that came and went, not a member to keep trying.
        let strangers: Vec<String> = lock(&self.st)
            .members
            .iter()
            .filter(|(_, m)| !m.ever_up && !m.peer.is_gone() && m.contact.elapsed() > self.timing.stranger)
            .map(|(id, _)| id.clone())
            .collect();
        for id in strangers {
            self.forget(&id, false);
        }
        for (id, addr) in due {
            let c = self.clone();
            let _ = std::thread::Builder::new()
                .name("oxinfer-cluster-probe".into())
                .spawn(move || c.probe(id, addr));
        }
    }

    /// Measures one address: reachable, by whom it is answered, the round trip, the interfaces'
    /// MTU and speed, and now and then the throughput.
    fn probe(self: &Arc<Self>, id: Option<String>, addr: String) {
        let (ident, epoch) = {
            let st = lock(&self.st);
            (st.ident.clone(), st.epoch)
        };
        let mut m = Addr::default();
        let result = self.dial_addr(&ident, &addr, id.as_deref(), "http", &Value::Null, CONNECT);
        let mut found: Option<String> = None;
        match result {
            Err(e) => {
                m.ok = Some(false);
                m.error = Some(e.to_string());
            }
            Ok((link, answer)) => {
                found = Some(link.peer.clone());
                let local = link.tcp().local_addr().ok().map(|a| a.ip());
                let iface = local.and_then(net::iface_of);
                let min = |a: Option<u64>, b: Option<u64>| match (a, b) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (a, b) => a.or(b),
                };
                m.mtu = min(
                    iface.as_ref().and_then(|i| i.mtu).map(u64::from),
                    answer.get("mtu").and_then(Value::as_u64),
                )
                .map(|v| v as u32);
                m.link_mbps = min(
                    iface.as_ref().and_then(|i| i.speed_mbps),
                    answer.get("link_mbps").and_then(Value::as_u64),
                );
                m.iface = iface.map(|i| i.name);
                // What the member saw this node as: one of its addresses, as far as the member
                // is concerned.
                if let Some(ip) = answer.get("seen").and_then(Value::as_str).and_then(|s| s.parse::<IpAddr>().ok()) {
                    let mut st = lock(&self.st);
                    if !ip.is_loopback() && !st.observed.contains(&ip) && st.observed.len() < MAX_ADDRS {
                        st.observed.push(ip);
                    }
                }
                let mut wire = Some(Wire::Tls(Box::new(link)));
                let mut best: Option<u64> = None;
                for _ in 0..3 {
                    let Some(w) = wire.take() else { break };
                    let t0 = Instant::now();
                    match peer::call(w, "GET", "/v1/cluster/ping", &[], Duration::from_secs(3), 1 << 16) {
                        Ok((200, _, back)) => {
                            let us = t0.elapsed().as_micros() as u64;
                            best = Some(best.map_or(us, |b: u64| b.min(us)));
                            wire = back;
                        }
                        Ok((status, ..)) => {
                            m.error = Some(format!("ping answered with status {status}"));
                            break;
                        }
                        Err(e) => {
                            m.error = Some(e.to_string());
                            break;
                        }
                    }
                }
                m.ok = Some(best.is_some());
                m.rtt_us = best;
            }
        }
        // The throughput, when the address works and was not measured lately.
        let prev = {
            let st = lock(&self.st);
            match &id {
                Some(id) => st.members.get(id).and_then(|x| x.addrs.get(&addr)).cloned(),
                None => st.seeds.get(&addr).cloned(),
            }
        }
        .unwrap_or_default();
        (m.bps, m.benched, m.remembered) = (prev.bps, prev.benched, prev.remembered);
        if let (Some(true), Some(rtt), Some(peer_id)) = (m.ok, m.rtt_us, &found)
            && prev.benched.is_none_or(|t| t.elapsed() >= self.timing.bench)
        {
            m.benched = Some(Instant::now());
            if let Ok((link, _)) = self.dial_addr(&ident, &addr, Some(peer_id), "bench", &Value::Null, CONNECT) {
                m.bps = bench_send(link, rtt).ok().flatten().or(prev.bps);
            }
        }
        m.tried = Some(Instant::now());
        m.fails = if m.ok == Some(true) { 0 } else { prev.fails + 1 };
        if let Some(peer_id) = &found {
            self.learn(peer_id, std::slice::from_ref(&addr), epoch);
        }
        let mut st = lock(&self.st);
        if st.epoch != epoch {
            return;
        }
        let slot = match (&id, &found) {
            (Some(id), _) => st.members.get_mut(id).and_then(|x| x.addrs.get_mut(&addr)),
            (None, Some(f)) => st.members.get_mut(f).and_then(|x| x.addrs.get_mut(&addr)),
            (None, None) => st.seeds.get_mut(&addr),
        };
        if let Some(s) = slot {
            *s = m;
        }
    }

    // ---- the membership ----------------------------------------------------------------------

    /// What this node tells a member at each poll: who it is, and the members it knows.
    pub fn gossip_body(&self) -> Value {
        let st = lock(&self.st);
        json!({
            "from": {
                "addrs": self.my_addrs(&st),
                "version": self.version,
            },
            "members": st.members.iter().filter(|(_, m)| !m.peer.is_gone()).map(|(id, m)| json!({
                "id": id,
                "addrs": m.addrs.keys().collect::<Vec<_>>(),
            })).collect::<Vec<_>>(),
            "left": st.tombs.keys().collect::<Vec<_>>(),
        })
    }

    /// Takes in what member `from` said of the membership (in its poll, or its answer to one).
    pub fn merge(self: &Arc<Self>, from: &str, v: &Value) {
        let strs = |v: Option<&Value>| -> Vec<String> {
            v.and_then(Value::as_array)
                .map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect())
                .unwrap_or_default()
        };
        // Only a member of the cluster this node is in now is listened to: an exchange that was
        // under way when this node left its cluster would bring that cluster's members back.
        let epoch = {
            let st = lock(&self.st);
            if !st.members.get(from).is_some_and(|m| !m.peer.is_gone()) {
                return;
            }
            st.epoch
        };
        if let Some(f) = v.get("from") {
            self.learn(from, &strs(f.get("addrs")), epoch);
        }
        // Members that left, as long as they are not talking to this node (a member that came
        // back is believed over an old farewell).
        for id in strs(v.get("left")) {
            let seen = lock(&self.st).members.get(&id).map(|m| m.peer.is_up());
            if seen == Some(false) {
                self.forget(&id, true);
            }
        }
        for m in v.get("members").and_then(Value::as_array).into_iter().flatten() {
            if let Some(id) = m.get("id").and_then(Value::as_str) {
                self.learn(id, &strs(m.get("addrs")), epoch);
            }
        }
    }

    /// Drops member `id` from the map (`tomb`: it said it leaves, so it is not learned again
    /// from the others for a while).
    pub fn forget(&self, id: &str, tomb: bool) -> bool {
        let mut st = lock(&self.st);
        if tomb {
            st.tombs.insert(id.to_string(), Instant::now() + TOMB);
        }
        let Some(m) = st.members.remove(id) else { return false };
        m.peer.set_gone(true);
        if self.log {
            eprintln!("[cluster: member {} left the map]", &id[..id.len().min(8)]);
        }
        self.save(&st);
        true
    }

    /// Where the cluster port of the server at `addr` is: `addr` may be its HTTP address (which
    /// tells, without a key, the port alone) or the cluster port itself.
    fn cluster_addr(addr: &str) -> String {
        let found = peer::connect_plain(addr)
            .and_then(|w| peer::call(w, "GET", "/v1/cluster/hello", &[], Duration::from_secs(3), 1 << 16))
            .ok()
            .filter(|r| r.0 == 200)
            .and_then(|r| serde_json::from_slice::<Value>(&r.1).ok())
            .and_then(|v| v.get("cluster_port").and_then(Value::as_u64));
        match (found, addr.rsplit_once(':')) {
            (Some(port), Some((host, _))) => format!("{host}:{port}"),
            _ => addr.to_string(),
        }
    }

    /// Joins the cluster of the member at `addr` (its HTTP or cluster `HOST:PORT`) with that
    /// cluster's secret: this node's own secret and the members it knew are dropped. With
    /// `verify`, the member must answer now with that secret, or nothing changes; without, it
    /// is met when it is up.
    pub fn join(self: &Arc<Self>, addr: &str, secret: &str, verify: bool) -> Result<Value> {
        let secret = Secret::parse(secret)?;
        let addr = addr.strip_prefix("http://").unwrap_or(addr).trim_end_matches('/');
        if addr.is_empty() || !addr.contains(':') {
            bail!("expected HOST:PORT of a member");
        }
        let target = Self::cluster_addr(addr);
        let (seed, same) = {
            let st = lock(&self.st);
            (st.node_seed, st.secret == secret)
        };
        let ident = Arc::new(Identity::derive(&secret, &seed)?);
        let mut found = None;
        match self.dial_addr(&ident, &target, None, "http", &Value::Null, CONNECT) {
            Ok((link, _)) => found = Some(link.peer.clone()),
            Err(e) if e.to_string() == "this node itself" => bail!("{addr} is this node"),
            Err(e) if verify => bail!("{target}: {e}"),
            Err(e) => eprintln!("[cluster: {target} does not answer yet ({e}); it is joined when it does]"),
        }
        if !same {
            // The old cluster's members are told, then forgotten with its secret.
            self.farewell();
            let mut st = lock(&self.st);
            Self::clear(&mut st);
            st.secret = secret;
            st.ident = ident;
        }
        let epoch = {
            let mut st = lock(&self.st);
            st.seeds.entry(target.clone()).or_default();
            st.epoch
        };
        self.start()?;
        if let Some(id) = &found {
            self.learn(id, std::slice::from_ref(&target), epoch);
        }
        if self.log {
            eprintln!("[cluster: joined the cluster of {target}]");
        }
        Ok(json!({"joined": target, "member": found}))
    }

    /// Forgets the cluster this node was in: its members, and the connections made in it.
    fn clear(st: &mut Inner) {
        st.epoch += 1;
        for (_, m) in std::mem::take(&mut st.members) {
            m.peer.set_gone(true);
        }
        for t in st.accepted.drain(..) {
            let _ = t.shutdown(std::net::Shutdown::Both);
        }
        st.seeds.clear();
        st.tombs.clear();
    }

    /// Tells every member this node leaves.
    fn farewell(&self) {
        let ids: Vec<String> = lock(&self.st)
            .members
            .iter()
            .filter(|(_, m)| m.peer.is_up())
            .map(|(id, _)| id.clone())
            .collect();
        std::thread::scope(|s| {
            for id in &ids {
                s.spawn(move || {
                    if let Ok(l) = self.dial(id, "http", &Value::Null) {
                        let _ = peer::call(
                            Wire::Tls(Box::new(l)),
                            "POST",
                            "/v1/cluster/bye",
                            b"{}",
                            Duration::from_secs(3),
                            1 << 16,
                        );
                    }
                });
            }
        });
    }

    /// Leaves the cluster: the members are told and forgotten, and this node takes a new secret
    /// of its own (the cluster's no longer opens anything here).
    pub fn leave(self: &Arc<Self>) -> Result<()> {
        self.farewell();
        let mut st = lock(&self.st);
        Self::clear(&mut st);
        st.secret = Secret::generate();
        st.ident = Arc::new(Identity::derive(&st.secret, &st.node_seed)?);
        self.save(&st);
        if self.log {
            eprintln!("[cluster: left; this node has a new secret of its own]");
        }
        Ok(())
    }

    /// The secret, to copy to a machine that joins.
    pub fn secret(&self) -> String {
        lock(&self.st).secret.to_text()
    }

    // ---- what the node says of itself and of the cluster --------------------------------------

    /// The models in this machine's cache (listed at most every half minute).
    fn disk(&self, api: &Api) -> Value {
        let mut d = lock(&self.disk);
        let fresh = if self.opts.fast {
            Duration::from_secs(1)
        } else {
            Duration::from_secs(30)
        };
        if let Some((t, v)) = d.as_ref()
            && t.elapsed() < fresh
        {
            return v.clone();
        }
        let (mut out, mut partial) = (Vec::new(), Vec::new());
        for e in crate::model_cache::list(api.models.cache_dir()).unwrap_or_default() {
            // A folder no loader can open yet: an interrupted download, which one to this
            // member would resume.
            if !e.usable {
                partial.push(json!({"name": e.name, "bytes": e.bytes}));
                continue;
            }
            // (The kind, for the other members' pickers: a look at its configuration.)
            let kind = super::web::cache_kind(&e);
            let audio_out = super::web::speaks(&e.path);
            for spec in e.specs() {
                out.push(json!({"model": spec, "bytes": e.bytes, "name": e.name, "kind": kind, "audio_out": audio_out}));
            }
        }
        out.truncate(512);
        partial.truncate(64);
        *lock(&self.partial) = Value::Array(partial);
        let v = Value::Array(out);
        *d = Some((Instant::now(), v.clone()));
        v
    }

    /// The other members this node knows (those that left not counted): the GUI shows the
    /// cluster's models when there is one.
    pub(crate) fn others(&self) -> usize {
        let st = lock(&self.st);
        if !st.enabled {
            return 0;
        }
        st.members.values().filter(|m| !m.peer.is_gone()).count()
    }

    /// The cache changed (a download ended, a model was deleted): listed again when next asked.
    pub(crate) fn disk_changed(&self) {
        *lock(&self.disk) = None;
    }

    /// What this node adds to `GET /v1/cluster` for the other members: who it is, its device,
    /// its load, the models on its disk.
    pub fn advert(&self, api: &Api, node: &mut Value) {
        let (backend, gpu) = self.backend();
        let dm = crate::gpu::active().and_then(|b| b.device_memory());
        let plat = self.platform();
        let (id, port, addrs) = {
            let st = lock(&self.st);
            (
                st.ident.node_id.clone(),
                st.listening.as_ref().map(|l| l.addr.port()),
                self.my_addrs(&st),
            )
        };
        let total = crate::platform::total_memory();
        let available = crate::platform::available_memory();
        node["version"] = json!(self.version);
        node["node"] = json!({
            "id": id,
            "name": self.name,
            "protocol": self.protocol.1,
            "protocol_min": self.protocol.0,
            "port": port,
            "addrs": addrs,
            "draining": self.auto.draining(),
            "upgrade": self.auto.upgrade_json(self, api),
        });
        node["device"] = json!({
            "backend": backend,
            "name": gpu.map(|g| g.name.clone()),
            // One pool for the CPU and the GPU (Apple silicon, a DGX Spark): its memory is the
            // machine's, not a card's.
            "unified": gpu.map(|g| g.unified_memory),
            "vram_total": gpu.filter(|g| !g.unified_memory).and_then(|g| g.memory_bytes).or(dm.filter(|_| gpu.is_some_and(|g| !g.unified_memory)).map(|d| d.1)),
            "vram_free": dm.filter(|_| gpu.is_some_and(|g| !g.unified_memory)).map(|d| d.0),
            "cpu": plat.cpu.arch,
            "cores": plat.cpu.cores,
        });
        if let Some(m) = node.get_mut("memory").and_then(Value::as_object_mut) {
            m.insert("total".into(), json!(total));
            m.insert("available".into(), json!(available.filter(|a| Some(*a) != total)));
            m.insert("tails".into(), json!(self.auto.tail_bytes()));
        }
        node["load"] = self.auto.load_json(api);
        node["disk"] = self.disk(api);
        node["partial"] = lock(&self.partial).clone();
        let space = crate::model_cache::disk_space(api.models.cache_dir());
        node["cache"] = json!({"free": space.map(|d| d.0), "total": space.map(|d| d.1)});
        node["downloads"] = json!(super::web::downloads_brief(api));
        node["tails"] = self.auto.tails_json();
    }

    /// The cluster as `GET /v1/cluster` shows it to clients and the GUI: this node and every
    /// member with its state, its links and what it advertises, and the totals.
    pub fn view(&self, api: &Api, me: &Value) -> Value {
        struct Row {
            id: String,
            state: &'static str,
            error: Option<String>,
            raw: Option<Value>,
            links: Vec<Value>,
            seen: Option<u64>,
            forwarded: u64,
            inflight: usize,
        }
        let (enabled, listen, my_id, mut rows, seeds) = {
            let st = lock(&self.st);
            let rows: Vec<Row> = st
                .members
                .iter()
                .filter(|(_, m)| !m.peer.is_gone())
                .map(|(id, m)| {
                    let best = m.best().map(|(a, _)| a.clone());
                    let raw = m.peer.raw();
                    let draining = raw.as_ref().and_then(|r| r.pointer("/node/draining")).and_then(Value::as_bool) == Some(true);
                    let upgrading =
                        raw.as_ref().and_then(|r| r.pointer("/node/upgrade/state")).and_then(Value::as_str) == Some("upgrading");
                    let state = match (&m.incompatible, m.peer.is_up()) {
                        (Some(_), _) => "incompatible",
                        (None, true) if upgrading => "upgrading",
                        (None, true) if draining => "draining",
                        (None, true) => "up",
                        (None, false) => "down",
                    };
                    let (forwarded, inflight) = m.peer.counters();
                    Row {
                        id: id.clone(),
                        state,
                        error: m.incompatible.clone().or_else(|| m.peer.error()),
                        raw,
                        links: m
                            .addrs
                            .iter()
                            .map(|(a, s)| s.json(a, best.as_deref() == Some(a.as_str())))
                            .collect(),
                        seen: m.peer.seen_secs(),
                        forwarded,
                        inflight,
                    }
                })
                .collect();
            let seeds: Vec<Value> = st
                .seeds
                .iter()
                .map(|(a, s)| json!({"addr": a, "ok": s.ok, "error": s.error}))
                .collect();
            (
                st.enabled,
                st.listening.as_ref().map(|l| l.addr.to_string()),
                st.ident.node_id.clone(),
                rows,
                seeds,
            )
        };
        let my_state = if self.auto.upgrading() {
            "upgrading"
        } else if self.auto.draining() {
            "draining"
        } else {
            "up"
        };
        rows.insert(
            0,
            Row {
                id: my_id.clone(),
                state: my_state,
                error: None,
                raw: Some(me.clone()),
                links: Vec::new(),
                seen: Some(0),
                forwarded: 0,
                inflight: 0,
            },
        );
        let mut counts: BTreeMap<&str, u64> = BTreeMap::new();
        let (mut total, mut used, mut avail, mut for_models) = (0u64, 0u64, 0u64, 0u64);
        let (mut vram_total, mut vram_free, mut any_vram, mut free_known) = (0u64, 0u64, false, true);
        let (mut unified, mut discrete) = (0u64, 0u64);
        let mut compute: Vec<(String, Option<String>, u64)> = Vec::new();
        let (mut requests, mut rate, mut peak) = (0u64, 0f64, 0f64);
        let mut models: Vec<(String, Vec<String>, bool)> = Vec::new();
        let mut members = Vec::new();
        for (n, r) in rows.iter().enumerate() {
            *counts.entry(r.state).or_insert(0) += 1;
            let raw = r.raw.as_ref();
            let name = raw
                .and_then(|v| v.pointer("/node/name"))
                .and_then(Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| r.id[..8].to_string());
            let live = matches!(r.state, "up" | "draining" | "upgrading");
            if let (true, Some(v)) = (live, raw) {
                let u = |p: &str| v.pointer(p).and_then(Value::as_u64);
                if let Some(t) = u("/memory/total") {
                    let a = u("/memory/available").unwrap_or(t);
                    total += t;
                    avail += a;
                    used += t.saturating_sub(a);
                    for_models += u("/memory/free").unwrap_or(0);
                }
                match v.pointer("/device/unified").and_then(Value::as_bool) {
                    Some(true) => unified += 1,
                    Some(false) => discrete += 1,
                    None => {}
                }
                if let Some(t) = u("/device/vram_total") {
                    any_vram = true;
                    vram_total += t;
                    // (Known once the member's GPU backend runs.)
                    match u("/device/vram_free") {
                        Some(f) => vram_free += f,
                        None => free_known = false,
                    }
                }
                let backend = v
                    .pointer("/device/backend")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown")
                    .to_string();
                let dev = v.pointer("/device/name").and_then(Value::as_str).map(str::to_string);
                match compute.iter_mut().find(|c| c.0 == backend && c.1 == dev) {
                    Some(c) => c.2 += 1,
                    None => compute.push((backend, dev, 1)),
                }
                requests += u("/load/requests").unwrap_or(0);
                rate += v.pointer("/load/tokens_per_sec").and_then(Value::as_f64).unwrap_or(0.0);
                peak += v.pointer("/load/peak_tokens_per_sec").and_then(Value::as_f64).unwrap_or(0.0);
                for m in v.get("models").and_then(Value::as_array).into_iter().flatten() {
                    if m.get("loaded").and_then(Value::as_bool) != Some(true) {
                        continue;
                    }
                    let Some(id) = m.get("id").and_then(Value::as_str) else { continue };
                    // A split model is one model on two members: its front's entry names the
                    // member that runs the rest.
                    let other = m.pointer("/split/worker_name").and_then(Value::as_str).map(str::to_string);
                    let split = m.get("split").is_some_and(|s| !s.is_null());
                    match models.iter_mut().find(|x| x.0 == id && !(split || x.2)) {
                        Some(x) => x.1.push(name.clone()),
                        None => {
                            let mut at = vec![name.clone()];
                            at.extend(other);
                            models.push((id.to_string(), at, split));
                        }
                    }
                }
            }
            members.push(json!({
                "id": r.id,
                "name": name,
                "self": n == 0,
                "state": r.state,
                "error": r.error,
                "version": raw.and_then(|v| v.get("version")),
                "protocol": raw.and_then(|v| v.pointer("/node/protocol")),
                "seen_secs": r.seen,
                "addrs": raw.and_then(|v| v.pointer("/node/addrs")),
                "device": raw.and_then(|v| v.get("device")),
                "memory": raw.and_then(|v| v.get("memory")),
                "load": raw.and_then(|v| v.get("load")),
                "upgrade": raw.and_then(|v| v.pointer("/node/upgrade")),
                "models": raw.and_then(|v| v.get("models")).and_then(Value::as_array).map(|a| a.iter().filter(|m| m.get("loaded").and_then(Value::as_bool) == Some(true)).map(|m| json!({
                    "id": m.get("id"),
                    "kind": m.get("kind"),
                    "memory": m.get("memory"),
                    "device": m.get("device"),
                    "requests": m.get("requests"),
                    "split": m.get("split"),
                })).collect::<Vec<_>>()),
                "tails": raw.and_then(|v| v.get("tails")),
                "links": r.links,
                "forwarded": r.forwarded,
                "inflight": r.inflight,
            }));
        }
        let _ = api;
        json!({
            "enabled": enabled,
            "listen": listen,
            "id": my_id,
            "protocol": self.protocol.1,
            "dir": self.dir.display().to_string(),
            "seeds": seeds,
            "members": members,
            "totals": {
                "members": {
                    "total": rows.len(),
                    "up": counts.get("up").copied().unwrap_or(0),
                    "down": counts.get("down").copied().unwrap_or(0),
                    "draining": counts.get("draining").copied().unwrap_or(0) + counts.get("upgrading").copied().unwrap_or(0),
                    "incompatible": counts.get("incompatible").copied().unwrap_or(0),
                },
                // The machines' memory. On unified-memory machines this is also what their GPU
                // uses; `vram` is the discrete cards' own memory, apart from it.
                "memory": {"total": total, "used": used, "available": avail, "for_models": for_models, "unified_members": unified, "discrete_gpu_members": discrete},
                "vram": if any_vram { json!({"total": vram_total, "free": free_known.then_some(vram_free)}) } else { Value::Null },
                "compute": compute.iter().map(|c| json!({"backend": c.0, "name": c.1, "count": c.2})).collect::<Vec<_>>(),
                "requests": requests,
                "tokens_per_sec": (rate * 10.0).round() / 10.0,
                // The sum of each member's best rate seen since it started: observed, not a capacity.
                "peak_tokens_per_sec": (peak * 10.0).round() / 10.0,
                "models": models.iter().map(|m| json!({"id": m.0, "members": m.1, "split": m.2})).collect::<Vec<_>>(),
            },
        })
    }
}

/// The receiving side of a throughput burst: counts frames until an empty one, answers the total.
fn bench_sink(link: &mut Link) -> std::io::Result<()> {
    link.tcp().set_read_timeout(Some(Duration::from_secs(10)))?;
    let mut buf = vec![0u8; 256 << 10];
    let mut total = 0u64;
    loop {
        let mut n = [0u8; 4];
        link.read_exact(&mut n)?;
        let n = u32::from_le_bytes(n) as usize;
        if n == 0 {
            break;
        }
        if n > buf.len() {
            return Err(io_err("bench frame too large"));
        }
        link.read_exact(&mut buf[..n])?;
        total += n as u64;
    }
    link.write_all(&total.to_le_bytes())
}

/// Sends a bounded burst and returns the rate it got, in bytes per second. The budget follows
/// the round trip: a link that looks slow (a WAN, a VPN) is given little data and little time.
fn bench_send(mut link: Link, rtt_us: u64) -> std::io::Result<Option<u64>> {
    let (cap, time): (u64, Duration) = match rtt_us {
        r if r < 2_000 => (32 << 20, Duration::from_millis(300)),
        r if r < 20_000 => (4 << 20, Duration::from_millis(300)),
        r if r < 100_000 => (512 << 10, Duration::from_millis(500)),
        _ => (128 << 10, Duration::from_secs(1)),
    };
    link.tcp().set_write_timeout(Some(Duration::from_secs(5)))?;
    link.tcp().set_read_timeout(Some(Duration::from_secs(10)))?;
    let chunk = vec![0xa5u8; (64 << 10).min(cap as usize)];
    let mut frame = (chunk.len() as u32).to_le_bytes().to_vec();
    frame.extend_from_slice(&chunk);
    let t0 = Instant::now();
    let mut sent = 0u64;
    while sent < cap && t0.elapsed() < time {
        link.write_all(&frame)?;
        sent += chunk.len() as u64;
    }
    link.write_all(&0u32.to_le_bytes())?;
    let mut got = [0u8; 8];
    link.read_exact(&mut got)?;
    let us = t0.elapsed().as_micros().max(1) as u64;
    Ok((u64::from_le_bytes(got) == sent).then(|| sent * 1_000_000 / us))
}

fn json_ok(v: Value) -> ApiResult<Output> {
    Ok(Output::Full(ApiResponse::json(200, &v)))
}

/// `GET /v1/cluster/hello`, answered without a key: the cluster port, and nothing else (what a
/// port scan would find). A joining node asks the HTTP address it was given.
pub(crate) fn hello(api: &Api) -> Value {
    let st = lock(&api.cluster.st);
    json!({
        "object": "cluster.hello",
        "cluster_port": st.listening.as_ref().map(|l| l.addr.port()),
        "protocol": api.cluster.protocol.1,
    })
}

/// The `/v1/cluster/...` endpoints: the members' own (over a cluster link only), and the
/// management ones (the rules of the management API).
pub(crate) fn route(api: &Arc<Api>, req: &ApiRequest, path: &str) -> Option<ApiResult<Output>> {
    let rest = path.strip_prefix("/v1/cluster/")?;
    // (`/v1/cluster/cancel` and the like are the server's own.)
    if !matches!(
        rest,
        "ping" | "gossip" | "bye" | "probe" | "enable" | "join" | "leave" | "forget" | "secret"
    ) {
        return None;
    }
    let c = &api.cluster;
    let get = req.method.eq_ignore_ascii_case("GET");
    let post = req.method.eq_ignore_ascii_case("POST");
    let member = || {
        req.cluster
            .clone()
            .ok_or_else(|| ApiError::new(403, "this endpoint is the cluster members' own (over a cluster link)"))
    };
    let body = || -> ApiResult<Value> {
        if req.body.is_empty() {
            return Ok(json!({}));
        }
        serde_json::from_slice(&req.body).map_err(|e| ApiError::bad(format!("invalid JSON body: {e}")))
    };
    let err = |e: anyhow::Error| ApiError::bad(format!("{e:#}"));
    // Changing a server's membership is its operator's doing, not another member's.
    let manage = || -> ApiResult<()> {
        if req.cluster.is_some() {
            return Err(ApiError::new(403, "not over a cluster link"));
        }
        api.manage(req, true)
    };
    Some((|| match rest {
        "ping" if get => {
            member()?;
            json_ok(json!({"ok": true}))
        }
        "gossip" if post => {
            let from = member()?;
            c.merge(&from, &body()?);
            let mut answer = c.gossip_body();
            answer["node"] = peer::node_json(api);
            json_ok(answer)
        }
        "bye" if post => {
            let from = member()?;
            c.forget(&from, true);
            json_ok(json!({"ok": true}))
        }
        "probe" if post => {
            member()?;
            json_ok(auto::probe_answer(api, &body()?))
        }
        "enable" if post => {
            manage()?;
            c.start().map_err(|e| ApiError::new(500, format!("{e:#}")))?;
            json_ok(json!({"enabled": true}))
        }
        "join" if post => {
            manage()?;
            let b = body()?;
            let field = |k: &str| {
                b.get(k)
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| ApiError::bad(format!("{k}: needed")).param(if k == "addr" { "addr" } else { "secret" }))
            };
            json_ok(c.join(field("addr")?, field("secret")?, true).map_err(err)?)
        }
        "leave" if post => {
            manage()?;
            c.leave().map_err(err)?;
            json_ok(json!({"left": true}))
        }
        "forget" if post => {
            manage()?;
            let b = body()?;
            let id = b
                .get("id")
                .and_then(Value::as_str)
                .ok_or_else(|| ApiError::bad("id: the member's node id").param("id"))?;
            json_ok(json!({"forgotten": c.forget(id, false)}))
        }
        // (A POST: the secret is not a thing to leave in a browser's history or a proxy's log.)
        "secret" if post => {
            manage()?;
            c.start().map_err(|e| ApiError::new(500, format!("{e:#}")))?;
            json_ok(json!({"secret": c.secret()}))
        }
        "ping" | "gossip" | "bye" | "probe" | "enable" | "join" | "leave" | "forget" | "secret" => {
            Err(ApiError::new(405, format!("{} is not allowed on {path}", req.method)))
        }
        _ => Err(ApiError::new(404, format!("unknown endpoint {}", req.path))),
    })())
}

/// A request to a running server's `/v1/cluster/...` (the `oxinfer cluster` command): the
/// status and the JSON answered. `server`: `HOST:PORT` of its HTTP listener (plain HTTP).
pub fn control(server: &str, api_key: Option<&str>, method: &str, path: &str, body: Option<&Value>) -> Result<(u16, Value)> {
    let server = server.strip_prefix("http://").unwrap_or(server).trim_end_matches('/');
    if server.starts_with("https://") {
        bail!("{server}: the cluster command talks plain HTTP (use the server's loopback address)");
    }
    let w = peer::connect_plain(server).with_context(|| format!("cannot reach the server at {server}"))?;
    let (status, out) = peer::call_with_key(
        w,
        method,
        path,
        api_key,
        body.map(|b| b.to_string()).unwrap_or_default().as_bytes(),
        server,
    )?;
    let v = serde_json::from_slice(&out).unwrap_or_else(|_| json!({"error": {"message": String::from_utf8_lossy(&out)}}));
    Ok((status, v))
}
