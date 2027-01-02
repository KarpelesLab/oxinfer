//! The cluster: servers that were told of one another once and then work as one, without a
//! master (docs/cluster.md).
//!
//! Every member runs the whole server. Each holds the cluster secret, from which it derives the
//! cluster's certificate authority (`ident`); members talk over mutual TLS 1.3 on the cluster
//! port (`link`), so only holders of the secret can speak to one another, and what they say is
//! encrypted. Over those links travel: HTTP requests handled by the member's ordinary request
//! handler (the member's state and its view of the membership every few seconds, and at once when
//! its state changes: docs/cluster.md, "How often the members talk"; pings,
//! and the clients' requests forwarded to the member that should run them: `super::peer`), a
//! bounded burst to measure a link's throughput, and the rows of a model split between two
//! members (`auto`, [`crate::split`]).
//!
//! A member is known by its node id (of its own key) and reached at any of its addresses: those
//! it lists (its interfaces), those other members saw it connect from. Each address is probed;
//! the working one with the least cost (round trip, plus the time a megabyte takes at the
//! measured rate) carries the traffic.
//!
//! A member that no address reaches (behind a NAT) is told so in the answers to its own polls,
//! and keeps a few connections open to the member that cannot dial it: reverse links, which
//! that member uses, when it needs a link, as if it had dialed.

pub(crate) mod auto;
pub(crate) mod files;
pub(crate) mod ident;
pub(crate) mod link;
mod member;
pub(crate) mod models;
pub(crate) mod net;
pub(crate) mod place;
mod pool;
#[cfg(test)]
mod tests;
pub(super) mod videos;

pub use ident::Secret;

use super::peer::{self, Cut, Ended, LOOK, Peer, Watched, Wire};
use super::{Api, ApiError, ApiRequest, ApiResponse, ApiResult, Output};
use anyhow::{Context, Result, anyhow, bail};
use ident::Identity;
use link::Link;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{IpAddr, SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, Weak};
use std::time::{Duration, Instant};

/// The cluster protocol this build speaks, and the oldest it still understands. Members agree
/// on the highest both have; unknown fields of a message are ignored, so a field can be added
/// without a new version.
///
/// 2: reverse links (the hello kind `reverse`, `reverse` in the answer to a poll). A member that
/// speaks 1 only is neither asked for them nor given any.
pub const PROTOCOL: u32 = 2;
pub const PROTOCOL_MIN: u32 = 1;
/// The first protocol with reverse links.
const PROTOCOL_REVERSE: u32 = 2;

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
/// The reverse links a member that cannot dial another asks it to keep open.
const REVERSE_POOL: usize = 4;
/// The most reverse links of one member kept here (those being replaced are still usable).
const REVERSE_MAX: usize = 2 * REVERSE_POOL;
/// The longest a parked reverse link may take to say it is still there, when it is taken.
const TAKE: Duration = Duration::from_secs(3);
/// How long a member's HTTP port is given to answer the hello that names its cluster port
/// ([`Cluster::cluster_addr`]), then once more.
const HELLO_WAITS: [Duration; 2] = [Duration::from_secs(3), Duration::from_secs(12)];

/// Set to `1`, a server's cluster runs with the tests' short intervals
/// ([`ClusterOptions::fast`]) and measures nothing of itself (a test writes the figures to
/// `speed.json` of its state directory): for tests that run members as separate processes.
pub(crate) const FAST_ENV: &str = "OXINFER_CLUSTER_FAST";

#[track_caller]
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    // (In the tests: a lock that is never given back is a panic that says where.)
    super::watch::lock(m)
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
    /// Do not move a loaded model to a member much faster for it once that member is free
    /// (key `cluster_migrate`, on by default: `cluster_migrate=0` sets this).
    pub no_migrate: bool,
    /// For tests: the version and protocol range this node claims, and short intervals.
    #[doc(hidden)]
    pub version: Option<String>,
    #[doc(hidden)]
    pub protocol: Option<(u32, u32)>,
    #[doc(hidden)]
    pub fast: bool,
    /// For tests: the cluster port takes no connection, as behind a NAT (the node still connects
    /// to the others).
    #[doc(hidden)]
    pub deaf: bool,
    /// For tests: the node behaves as a release from before members told one another of their
    /// changes (oxinfer 0.0.27 and earlier): it polls every member at the fast interval, sends
    /// its state with no poll, says nothing of it, and ignores what it is sent.
    #[doc(hidden)]
    pub no_push: bool,
    /// For tests: the idle heartbeat, and how long the fast interval is kept after a member
    /// joined, left, stopped or started answering.
    #[doc(hidden)]
    pub idle: Option<Duration>,
    #[doc(hidden)]
    pub settle: Option<Duration>,
    /// For tests: how long the cluster port used before is waited for at start.
    #[doc(hidden)]
    pub rebind: Option<Duration>,
    /// For tests: how long a parked reverse link may be used.
    #[doc(hidden)]
    pub park: Option<Duration>,
}

/// The intervals of the background work.
#[derive(Clone, Copy)]
pub(crate) struct Timing {
    pub tick: Duration,
    /// How often a member is polled while something is in motion ([`peer::Peer::pace`]).
    pub poll: Duration,
    /// How often when nothing is: the heartbeat of an idle cluster. A member that died while
    /// idle is found out at the next one.
    pub idle: Duration,
    /// How long the fast interval is kept after a member joined, left, stopped or started
    /// answering.
    pub settle: Duration,
    /// How long a client that read the cluster's view (a GUI) keeps the fast interval.
    pub watch: Duration,
    /// The least time between two rounds of telling the members of a change here.
    pub debounce: Duration,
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
    /// How long a parked reverse link may be used. The member that opened it opens the next
    /// one at half that age, and closes it at one and a half.
    pub park: Duration,
    /// How long the cluster port used before is waited for at start, when it is taken (by the
    /// process this one replaces, on its way out), before another port is taken.
    pub rebind: Duration,
    /// How long a member that could not be dialed goes on being asked for reverse links once
    /// an address of it answers again: an address that works one probe in two does not open
    /// and close them by turns.
    pub reverse_hold: Duration,
}

impl Timing {
    fn of(fast: bool) -> Timing {
        let ms = Duration::from_millis;
        let s = Duration::from_secs;
        if fast {
            Timing {
                tick: ms(100),
                poll: ms(150),
                idle: ms(600),
                settle: s(1),
                watch: s(1),
                debounce: ms(30),
                probe: s(1),
                bench: s(3600),
                tail_grace: s(1),
                front_grace: s(3),
                drain: ms(600),
                upgrade_retry: s(3600),
                gone: s(1),
                stranger: s(2),
                park: s(2),
                rebind: s(1),
                reverse_hold: s(3),
            }
        } else {
            Timing {
                tick: s(1),
                poll: peer::POLL,
                idle: s(15),
                settle: s(30),
                watch: s(10),
                debounce: ms(300),
                probe: s(30),
                bench: s(600),
                tail_grace: s(20),
                front_grace: s(30),
                drain: s(6),
                upgrade_retry: s(1800),
                gone: s(20),
                stranger: s(120),
                park: s(60),
                rebind: s(5),
                reverse_hold: s(300),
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
    /// What a bounded burst got through the link, in bytes per second: the best of the bursts
    /// of the last hour ([`Addr::burst`]). A burst is a third of a second through the
    /// encrypted link, and what it gets depends on what the two machines are doing then.
    bps: Option<u64>,
    /// The last burst's rate, and the bursts kept (when, bytes per second).
    bps_last: Option<u64>,
    bursts: Vec<(Instant, u64)>,
    /// The smaller of the two ends' interface MTUs, where both report one.
    mtu: Option<u32>,
    /// The slower of the two ends' link speeds, in Mb/s, where reported.
    link_mbps: Option<u64>,
    /// This machine's interface the address is reached through.
    iface: Option<String>,
    tried: Option<Instant>,
    /// When it last answered (None: not since this server started).
    answered: Option<Instant>,
    benched: Option<Instant>,
    fails: u32,
    probing: bool,
    /// An address remembered from before the last start (not one given to join at): given up
    /// when nobody answers there for a while. The member, if it is one still, knows this node's
    /// address and comes back by itself.
    remembered: Option<Instant>,
    /// Known only as where the member's connections come from (with the cluster port it says
    /// it listens on): the member does not list it, no other member passed it on, and no
    /// handshake to it has completed. Tried like any address, but not told to the others:
    /// for a member behind a NAT it is the NAT's address, where nothing answers.
    observed: bool,
}

/// How long a burst's rate counts for an address ([`Addr::burst`]).
const BURSTS_FOR: Duration = Duration::from_secs(3600);

impl Addr {
    /// Takes in a burst's rate: the address's rate is the best of those of the last hour. One
    /// burst made while a machine was busy (it is a third of a second of one thread's
    /// encryption, on machines that may be decoding on every core) does not make a fast link
    /// a slow one for the ten minutes until the next.
    fn burst(&mut self, rate: Option<u64>) {
        self.bursts.retain(|(t, _)| t.elapsed() < BURSTS_FOR);
        if let Some(r) = rate {
            self.bursts.push((Instant::now(), r));
            self.bps_last = Some(r);
        }
        if let Some(best) = self.bursts.iter().map(|b| b.1).max() {
            self.bps = Some(best);
        }
    }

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

    /// Whether it is time to probe it again.
    fn due(&self, every: Duration) -> bool {
        !self.probing
            && self.tried.is_none_or(|t| {
                // A failed address is tried again a little later each time, up to the probe
                // interval; a working one at that interval.
                let wait = if self.ok == Some(false) {
                    (every / 8) * self.fails.min(8)
                } else {
                    every
                };
                t.elapsed() >= wait
            })
    }

    fn json(&self, addr: &str, preferred: bool) -> Value {
        json!({
            "addr": addr,
            "ok": self.ok,
            "preferred": preferred,
            "rtt_us": self.rtt_us,
            "bytes_per_sec": self.bps,
            // The last burst's rate, how many bursts the figure above is the best of, and
            // how old that best one is.
            "bytes_per_sec_last": self.bps_last,
            "bursts": self.bursts.len(),
            "burst_secs": self.bursts.iter().max_by_key(|b| b.1).map(|b| b.0.elapsed().as_secs()),
            "mtu": self.mtu,
            "link_mbps": self.link_mbps,
            "iface": self.iface,
            "cost_us": self.cost(),
            "error": self.error,
            // To tell an address that stopped answering from one that never did.
            "ok_secs": self.answered.map(|t| t.elapsed().as_secs()),
            "tried_secs": self.tried.map(|t| t.elapsed().as_secs()),
            "fails": self.fails,
        })
    }
}

/// The port of an address (`HOST:PORT`).
fn port_of(addr: &str) -> Option<u16> {
    addr.rsplit_once(':').and_then(|(_, p)| p.parse().ok())
}

/// How an address of a member came to be known ([`Cluster::learn`]).
#[derive(Clone, Copy, PartialEq)]
enum How {
    /// The member lists it itself.
    Listed,
    /// A handshake to it completed, with that member.
    Reached,
    /// A connection of the member came from there ([`Addr::observed`]).
    Seen,
    /// Another member passed it on.
    Told,
}

/// The reverse links between this node and a member: connections that the side which cannot be
/// dialed opens, and that the other side uses as if it had dialed them.
#[derive(Default)]
struct Reverse {
    /// The member's links parked here (it cannot be dialed from here), with when each came.
    parked: Vec<(Link, Instant)>,
    /// When the last one came.
    last: Option<Instant>,
    /// What that path measured, as an address's probe does.
    path: Addr,
    /// The member cannot dial this node: when it last said so, and how many links it asked for.
    /// (Kept for [`Timing::park`] after it last said so: [`Cluster::merge`].)
    wanted: Option<(Instant, usize)>,
    /// Whether this node keeps links open to it now (what the log last said).
    kept: bool,
    /// When no address of the member last worked from here: reverse links are asked of it for
    /// [`Timing::reverse_hold`] from then, whatever its addresses do meanwhile.
    needed: Option<Instant>,
    /// This node's links to it that are opening, or parked there and not yet replaced.
    slots: usize,
    /// Links that could not be opened in a row, and when to try again.
    fails: u32,
    retry: Option<Instant>,
}

impl Reverse {
    /// The member keeps links here: some are parked, or one came lately.
    fn live(&self, park: Duration) -> bool {
        self.parked.iter().any(|(_, t)| t.elapsed() < park) || self.last.is_some_and(|t| t.elapsed() < park)
    }

    /// Drops the parked links too old to be used (the member is about to close them).
    fn prune(&mut self, park: Duration) {
        self.parked.retain(|(_, t)| t.elapsed() < park);
    }
}

struct Member {
    addrs: BTreeMap<String, Addr>,
    rev: Reverse,
    peer: Arc<Peer>,
    /// It answered this node at least once.
    ever_up: bool,
    /// Since when it does not answer (None: it does).
    down_since: Option<Instant>,
    /// When it last connected to this node, or asked something of it over a link.
    contact: Instant,
    /// Set when the member's protocol range and this node's do not overlap.
    incompatible: Option<String>,
    /// The highest protocol it said it speaks (None before it said).
    proto: Option<u32>,
    /// The cluster port it last said it listens on, and those it said before (the last few): it
    /// listens there no more ([`Cluster::said_port`]).
    port: Option<u16>,
    left: Vec<u16>,
    /// The addresses it last listed itself.
    own: Vec<String>,
}

impl Member {
    /// Whether `addr` is on a port the member has left, and not one it lists itself: nothing of
    /// it answers there any more.
    fn stale(&self, addr: &str) -> bool {
        port_of(addr).is_some_and(|p| self.left.contains(&p)) && !self.own.iter().any(|a| a == addr)
    }

    /// Drops the addresses on a port the member has left that do not answer. True when some
    /// were.
    fn drop_stale(&mut self) -> bool {
        let before = self.addrs.len();
        let stale: Vec<String> = self
            .addrs
            .iter()
            .filter(|(a, s)| s.ok != Some(true) && self.stale(a))
            .map(|(a, _)| a.clone())
            .collect();
        for a in stale {
            self.addrs.remove(&a);
        }
        self.addrs.len() != before
    }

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

    /// The link in use: the working address that costs least (its name with it), else the
    /// reverse path when it works.
    fn best(&self) -> Option<(Option<&String>, &Addr)> {
        self.addrs
            .iter()
            .filter_map(|(a, s)| s.cost().map(|c| (c, a, s)))
            .min_by_key(|x| x.0)
            .map(|x| (Some(x.1), x.2))
            .or_else(|| self.rev.path.cost().map(|_| (None, &self.rev.path)))
    }

    /// An address of it works from here.
    fn direct(&self) -> bool {
        self.addrs.values().any(|a| a.ok == Some(true))
    }

    /// Every address of it was tried and none works: only its own connections reach it.
    fn undialable(&self) -> bool {
        self.addrs.values().all(|a| a.ok == Some(false))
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
    /// The members of the state file that have not answered since this start, with the
    /// addresses kept of them: written back until they answer or are given up, so that a start
    /// that ends before it met them does not lose them.
    remembered: Vec<(String, Vec<String>)>,
    /// The cluster port is not the one used before, and members remembered from then have not
    /// been met since: they know this node at a port where it no longer listens, and cannot
    /// come back by themselves. Their addresses are tried until they answer.
    moved: bool,
    /// Members that left, until when they are remembered as gone.
    /// (With whether the member said so itself, to this node: only then is it told on. What
    /// another member said of a third is taken, and not passed round.)
    tombs: HashMap<String, (Instant, bool)>,
    /// The addresses other members saw this node's connections come from.
    observed: Vec<IpAddr>,
    /// Those of them a member lists as this node's (it completed a handshake there, or was
    /// told of it): the ones this node lists itself.
    reached: Vec<IpAddr>,
    ticking: bool,
    /// The state directory was read (it is not, for a server that takes no part).
    state_read: bool,
    /// The connections being served (those accepted on the cluster port, and this node's own
    /// reverse links), to end them with the server.
    accepted: HashMap<u64, Cut>,
    next_conn: u64,
    /// Counts the changes of cluster (a join, a leave): what was learned over a connection of
    /// the cluster before is not taken into the one after.
    epoch: u64,
}

impl Inner {
    /// Takes in the members of the state file: met again by their addresses; and the
    /// addresses it holds that were given to join at and never answered: tried for as long as
    /// it takes, as before the restart.
    fn remember(&mut self, members: Vec<(String, Vec<String>)>, join: Vec<String>) {
        for a in members.iter().flat_map(|m| &m.1) {
            self.seeds.entry(a.clone()).or_default().remembered = Some(Instant::now());
        }
        for a in join {
            self.seeds.entry(a).or_default().remembered = None;
        }
        self.remembered = members;
    }

    /// Whether member `id` answered since this start.
    fn met(&self, id: &str) -> bool {
        self.members.get(id).is_some_and(|m| m.ever_up && !m.peer.is_gone())
    }

    /// Drops from [`Inner::remembered`] the members that answered, and those given up (none of
    /// their addresses is tried any more, and they did not connect). True when some were.
    fn settle_remembered(&mut self) -> bool {
        let before = self.remembered.len();
        let keep: Vec<bool> = self
            .remembered
            .iter()
            .map(|(id, addrs)| {
                !self.met(id)
                    && (self.members.get(id).is_some_and(|m| !m.peer.is_gone()) || addrs.iter().any(|a| self.seeds.contains_key(a)))
            })
            .collect();
        let mut keep = keep.into_iter();
        self.remembered.retain(|_| keep.next().unwrap_or(true));
        // (Nobody is left who knows this node at its old port only.)
        if self.remembered.is_empty() {
            self.moved = false;
        }
        self.remembered.len() != before
    }
}

/// What wakes the tick thread before its time: something changed that the members are told of.
#[derive(Default)]
struct Wake {
    stirred: Mutex<bool>,
    cv: Condvar,
}

/// What is in motion beside the requests: when the membership last changed, when a client last
/// read the cluster's view, when this node was last busy, and what it last told the members.
struct Motion {
    /// A member joined, left, stopped or started answering.
    hot: Option<Instant>,
    watched: Option<Instant>,
    busy: Option<Instant>,
    /// [`Cluster::digest`] of the state the members were last told.
    said: u64,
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
    /// This process as the member of the state directory ([`member`]): held from before the
    /// state is read as this node's until the cluster's part of the server ends. Nothing is
    /// written to the directory without it.
    member: Mutex<Option<member::Claim>>,
    /// Why this server stays out of the cluster its state directory says it is in: another
    /// running server is that directory's member ([`Cluster::stay_out`]).
    out: Mutex<Option<String>>,
    /// Signalled when a member parks a reverse link.
    parked: Condvar,
    /// The cluster port takes no connection ([`ClusterOptions::deaf`]).
    deaf: AtomicBool,
    /// For tests: how long [`Cluster::join`] waits between the member's answer and taking its
    /// secret (what telling the members of the cluster it leaves can take; a test may shorten
    /// it while the join waits), and whether a join got that far.
    #[cfg(test)]
    join_pause: Mutex<Duration>,
    #[cfg(test)]
    join_paused: AtomicBool,
    api: OnceLock<Weak<Api>>,
    name: Option<String>,
    platform: OnceLock<crate::platform::Platform>,
    /// The models on disk, as last listed (the listing walks the cache).
    disk: Mutex<Option<(Instant, Arc<Value>)>>,
    /// The cache folders that are not whole models, as last listed with them.
    partial: Mutex<Value>,
    pub(crate) auto: auto::Auto,
    wake: Arc<Wake>,
    motion: Mutex<Motion>,
    /// Counts the membership's changes ([`Cluster::heat`]) and the cache's
    /// ([`Cluster::disk_changed`]).
    heats: AtomicU64,
    disk_gen: AtomicU64,
    /// `node.seq` of what this node says of itself: when it started, and a count.
    born: u64,
    seq: AtomicU64,
    /// The threads of the connections served, the probes and the reverse links: reused.
    pool: pool::Pool,
    /// `POST /v1/cluster/gossip` requests answered.
    gossip_in: AtomicU64,
}

impl Drop for Cluster {
    fn drop(&mut self) {
        self.pool.stop();
        self.wake.cv.notify_all();
    }
}

/// A connection being served, in [`Inner::accepted`] until this is dropped. With what the
/// thread that reads it asks while it waits: whether the connection was ended from there (the
/// server stops, the node leaves its cluster), which wakes no read on Windows ([`peer::cut`]).
struct Tracked<'a>(&'a Cluster, u64, Ended);

impl Tracked<'_> {
    /// Leaves the connection noted: its number and what its reader asks, to make the guard
    /// again later.
    fn forget(self) -> (u64, Ended) {
        let n = (self.1, self.2.clone());
        std::mem::forget(self);
        n
    }
}

impl Drop for Tracked<'_> {
    fn drop(&mut self) {
        lock(&self.0.st).accepted.remove(&self.1);
    }
}

/// What is kept on disk.
struct Saved {
    secret: Secret,
    node_seed: [u8; 32],
    enabled: bool,
    port: u16,
    moved: bool,
    members: Vec<(String, Vec<String>)>,
    /// Addresses given to join at whose member has not answered yet ([`Inner::seeds`]).
    join: Vec<String>,
}

fn state_file(dir: &std::path::Path) -> PathBuf {
    dir.join("state.json")
}

/// A reader can briefly block replacement on Windows. The last change to
/// membership may be the final save until shutdown. Keep the current file
/// intact and retry the rename, with a short bound while holding the state lock.
#[cfg(any(windows, test))]
fn retry_windows_replace(mut replace: impl FnMut() -> std::io::Result<()>) -> std::io::Result<()> {
    for ms in [1, 2, 4, 8, 16, 32] {
        match replace() {
            // ERROR_ACCESS_DENIED, ERROR_SHARING_VIOLATION, ERROR_LOCK_VIOLATION
            Err(e) if matches!(e.raw_os_error(), Some(5 | 32 | 33)) => std::thread::sleep(Duration::from_millis(ms)),
            result => return result,
        }
    }
    replace()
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
        moved: v.get("moved").and_then(Value::as_bool).unwrap_or(false),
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
        join: v
            .get("join")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(|a| a.as_str().map(str::to_string)).collect())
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
pub(crate) fn read_json_line(r: &mut impl Read) -> std::io::Result<Value> {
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

pub(crate) fn range_of(v: &Value) -> (u32, u32) {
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

/// Another running server is the member of this state directory: what [`Cluster::start`]
/// fails with then (a server that only resumes takes no part instead, [`Cluster::stay_out`]).
#[derive(Debug)]
struct InUse(String);

impl std::fmt::Display for InUse {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for InUse {}

impl InUse {
    /// `how`: what shows that the directory has its member.
    fn new(dir: &std::path::Path, how: &str) -> InUse {
        InUse(format!(
            "the cluster state directory {} is that of another oxinfer server running on this machine ({how}): \
             one directory is one member. A member of its own takes a state directory of its own: --cluster-dir DIR \
             (with --cluster, or --join HOST:PORT and the cluster's secret)",
            dir.display()
        ))
    }
}

impl Cluster {
    /// The cluster of a server with these options: its state read from disk, nothing started
    /// ([`Cluster::attach`] does that once the server exists).
    pub fn new(o: &super::ServerOptions) -> Result<Arc<Cluster>> {
        let mut opts = o.cluster.clone();
        // (For tests that run members as processes of their own: the tests' short intervals.)
        opts.fast |= std::env::var_os(FAST_ENV).is_some_and(|v| v == "1");
        let dir = opts.dir.clone().unwrap_or_else(default_dir);
        // A server that takes no part does not touch the state directory.
        let read = opts.enabled || opts.join.is_some() || opts.resume;
        let mut saved = if read { load(&dir)? } else { None };
        let asked = opts.enabled || opts.join.is_some();
        let mut enabled = asked || saved.as_ref().is_some_and(|s| s.enabled);
        let mut timing = Timing::of(opts.fast);
        timing.idle = opts.idle.unwrap_or(timing.idle).max(timing.poll);
        timing.settle = opts.settle.unwrap_or(timing.settle);
        timing.rebind = opts.rebind.unwrap_or(timing.rebind);
        timing.park = opts.park.unwrap_or(timing.park);
        // The member of a state directory is one process ([`member`]): this one, from here on,
        // or it takes no part. Asked to (`cluster`, `join`), it does not start as anything else;
        // when only the state says so, another server was started beside the member, and
        // serves by itself with nothing of that state.
        let (mut claim, mut out) = (None, None);
        if enabled {
            match member::claim(&dir, timing.rebind) {
                // (The state as the member before this one left it.)
                Some(c) => (claim, saved) = (Some(c), load(&dir)?),
                None => {
                    let e = InUse::new(&dir, &Self::lock_held(&dir));
                    if asked {
                        return Err(e.into());
                    }
                    Self::say_out(&e);
                    (enabled, saved, out) = (false, None, Some(e.0));
                }
            }
        }
        // (A server that stays out reads the state when it is made the member after all.)
        let read = read && out.is_none();
        let (secret, node_seed, port, moved, members, join) = match saved {
            Some(s) => (s.secret, s.node_seed, s.port, s.moved, s.members, s.join),
            None => (Secret::generate(), random_seed(), 0, false, Vec::new(), Vec::new()),
        };
        let ident = Arc::new(Identity::derive(&secret, &node_seed)?);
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
                remembered: Vec::new(),
                moved,
                tombs: HashMap::new(),
                observed: Vec::new(),
                reached: Vec::new(),
                ticking: false,
                state_read: read,
                accepted: HashMap::new(),
                next_conn: 0,
                epoch: 0,
            }),
            member: Mutex::new(claim),
            out: Mutex::new(out),
            parked: Condvar::new(),
            deaf: AtomicBool::new(opts.deaf),
            #[cfg(test)]
            join_pause: Mutex::new(Duration::ZERO),
            #[cfg(test)]
            join_paused: AtomicBool::new(false),
            api: OnceLock::new(),
            name: super::web::hostname(),
            platform: OnceLock::new(),
            disk: Mutex::new(None),
            partial: Mutex::new(Value::Array(Vec::new())),
            auto: auto::Auto::default(),
            wake: Arc::default(),
            motion: Mutex::new(Motion {
                hot: Some(Instant::now()),
                watched: None,
                busy: None,
                said: 0,
            }),
            heats: AtomicU64::new(0),
            disk_gen: AtomicU64::new(0),
            born: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_micros() as u64),
            seq: AtomicU64::new(0),
            pool: pool::Pool::default(),
            gossip_in: AtomicU64::new(0),
            opts,
        });
        // The members remembered from before are met again by their addresses.
        if enabled {
            lock(&c.st).remember(members, join);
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
        if let Err(e) = self.start() {
            // Not asked to be a member, only so by the state: of a directory whose member runs
            // (found out at the cluster port: a member from before there was a lock).
            return match e.downcast::<InUse>() {
                Ok(u) if !self.opts.enabled && self.opts.join.is_none() => {
                    Self::say_out(&u);
                    Ok(())
                }
                Ok(u) => Err(u.into()),
                Err(e) => Err(e),
            };
        }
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

    pub(super) fn local_name(&self) -> &str {
        self.name.as_deref().unwrap_or("local")
    }

    pub fn enabled(&self) -> bool {
        lock(&self.st).enabled
    }

    /// Whether this node tells the members of its changes and takes theirs (not
    /// [`ClusterOptions::no_push`]).
    pub(crate) fn pushes(&self) -> bool {
        !self.opts.no_push
    }

    /// Something changed here that the members may have to be told: the tick thread looks now
    /// (a request began or ended).
    pub(crate) fn stir(&self) {
        *lock(&self.wake.stirred) = true;
        self.wake.cv.notify_all();
    }

    /// The membership changed (a member joined, left, stopped or started answering): every
    /// member is polled at the fast interval for [`Timing::settle`], from now.
    pub(crate) fn heat(&self) {
        lock(&self.motion).hot = Some(Instant::now());
        self.heats.fetch_add(1, Ordering::Relaxed);
        self.stir();
    }

    /// A client read the cluster's view (the GUI's pages, `oxinfer cluster status`): what it
    /// is shown is kept as current as before for [`Timing::watch`], and the members whose
    /// state is older are asked at once.
    pub(crate) fn watch(&self, api: &Api) {
        let was = lock(&self.motion).watched.replace(Instant::now());
        if was.is_none_or(|t| t.elapsed() >= self.timing.watch) && self.enabled() {
            api.peers.nudge_stale(self.timing.poll);
        }
    }

    /// Whether something is under way on this node that the others place work by or wait for:
    /// a request (run here or sent on), a load or a download, a model in use, a split set up,
    /// an update about to be made. Said to the members (`node.moving`), which then poll this
    /// node at the fast interval, as this node polls them. It stays true for one fast interval
    /// after the last of it, so that requests that follow one another do not make the node
    /// say "idle" in between.
    pub(crate) fn busy(&self, api: &Api) -> bool {
        let now = api.activity.any() || self.auto.moving() || super::web::work_running(api) || api.models.status().iter().any(|m| m.busy);
        let mut m = lock(&self.motion);
        if now {
            m.busy = Some(Instant::now());
        }
        now || m.busy.is_some_and(|t| t.elapsed() < self.timing.poll)
    }

    /// Whether the members are polled at the fast interval: this node is busy
    /// ([`Cluster::busy`]), the membership changed lately, or a client is reading the view.
    pub(crate) fn in_motion(&self, api: &Api) -> bool {
        if self.busy(api) {
            return true;
        }
        let m = lock(&self.motion);
        m.hot.is_some_and(|t| t.elapsed() < self.timing.settle) || m.watched.is_some_and(|t| t.elapsed() < self.timing.watch)
    }

    /// What of this node's state the members route on or show, as one number: a change of it
    /// is told to them at once ([`Cluster::tell`]). Not the figures that move all the time (a
    /// download's bytes, the tokens per second): while those move the node is busy, and
    /// polled at the fast interval.
    fn digest(&self, api: &Api) -> u64 {
        use std::fmt::Write;
        let mut s = String::new();
        let _ = write!(
            s,
            "{}{}{}/{}/{}",
            self.busy(api) as u8,
            self.auto.draining() as u8,
            self.auto.upgrading() as u8,
            self.auto.upgrade_state(),
            self.disk_gen.load(Ordering::Relaxed)
        );
        for m in api.models.status() {
            // (`busy` and `ready` are one state here: a model's requests come and go.)
            let state = match super::web::load_state(api, &m).0 {
                "busy" => "ready",
                other => other,
            };
            let _ = write!(s, "|{}={}{}{}", m.spec.id, m.loaded as u8, state, m.split.is_some() as u8);
        }
        for d in super::web::downloads_brief(api) {
            let _ = write!(s, "|{}:{}", d["id"], d["status"]);
        }
        let _ = write!(s, "|{}", self.auto.tail_count());
        let mut h = 0xcbf29ce484222325u64;
        for b in s.bytes() {
            h = (h ^ b as u64).wrapping_mul(0x100000001b3);
        }
        h
    }

    /// Tells the members what changed since they were last told, by polling them now: every
    /// member when the membership changed (their pace is set again too), those that take it
    /// when this node's own state did. True when anything was sent.
    fn tell(&self, api: &Api, heats: &mut u64) -> bool {
        let digest = self.digest(api);
        let changed = std::mem::replace(&mut lock(&self.motion).said, digest) != digest;
        let h = self.heats.load(Ordering::Relaxed);
        if h != *heats {
            *heats = h;
            api.peers.nudge();
            true
        } else if changed && self.pushes() {
            api.peers.push();
            true
        } else {
            false
        }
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

    /// The link in use to each member this node reaches, as measured: what the placement
    /// ([`place`]) weighs a split by, and what this node tells the others (`links` of its
    /// state), so that a third member knows the link between two.
    pub(crate) fn links(&self) -> Vec<(String, place::Link)> {
        let st = lock(&self.st);
        st.members
            .iter()
            .filter(|(_, m)| !m.peer.is_gone())
            .filter_map(|(id, m)| {
                let (addr, a) = m.best()?;
                let link = place::Link {
                    rtt_us: a.rtt_us?,
                    bps: a.bps.or(a.link_mbps.map(|m| m * 125_000)),
                    reverse: addr.is_none(),
                };
                #[cfg(test)]
                let link = place::test_link(&st.ident.node_id, id).unwrap_or(link);
                Some((id.clone(), link))
            })
            .collect()
    }

    fn save(&self, st: &Inner) {
        // Only the member of the state directory writes there.
        if lock(&self.member).is_none() {
            return;
        }
        let v = json!({
            "version": 1,
            "secret": st.secret.to_text(),
            "node_key": ident::hex(&st.node_seed),
            "enabled": st.enabled,
            "port": st.port,
            "moved": st.moved,
            // Those that answered since this start, and those of before that have not yet.
            "members": st.members.iter().filter(|(_, m)| !m.peer.is_gone() && m.ever_up).map(|(id, m)| json!({
                "id": id,
                "addrs": m.addrs.keys().collect::<Vec<_>>(),
            })).chain(st.remembered.iter().filter(|(id, _)| !st.met(id)).map(|(id, addrs)| json!({
                "id": id,
                "addrs": addrs,
            }))).collect::<Vec<_>>(),
            // Addresses given to join at whose member has not answered yet: tried again after a
            // restart, as for as long as this one runs.
            "join": st.seeds.iter().filter(|(_, s)| s.remembered.is_none()).map(|(a, _)| a).collect::<Vec<_>>(),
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
            #[cfg(windows)]
            retry_windows_replace(|| std::fs::rename(&tmp, &path))?;
            #[cfg(not(windows))]
            std::fs::rename(&tmp, &path)?;
            Ok(())
        });
        if let Err(e) = r {
            eprintln!("[WARNING: cluster: cannot write {}: {e:#}]", state_file(&self.dir).display());
        }
    }

    /// What shows that another server holds the lock of `dir`.
    fn lock_held(dir: &std::path::Path) -> String {
        format!("it holds the lock on {}", dir.join(member::FILE).display())
    }

    /// The one line of a server that takes no part in the cluster its state directory names.
    fn say_out(why: &InUse) {
        eprintln!(
            "[cluster: {why}. This server takes no part in that cluster and writes nothing to the directory; \
             --no-cluster: without a look at it]"
        );
    }

    /// Makes this process the member of its state directory ([`member`]), and what the
    /// directory holds from before this node's: before anything of the cluster is started, or
    /// its secret and key used. Fails ([`InUse`]) while another server is the member.
    fn enter(&self) -> Result<()> {
        {
            let mut m = lock(&self.member);
            if m.is_none() {
                *m = Some(member::claim(&self.dir, self.timing.rebind).ok_or_else(|| InUse::new(&self.dir, &Self::lock_held(&self.dir)))?);
            }
        }
        let mut st = lock(&self.st);
        // Turned on while running: what the state directory holds from before is this node's.
        if !st.state_read {
            st.state_read = true;
            if let Some(s) = load(&self.dir)? {
                st.ident = Arc::new(Identity::derive(&s.secret, &s.node_seed)?);
                (st.secret, st.node_seed, st.port, st.moved) = (s.secret, s.node_seed, s.port, s.moved);
                st.remember(s.members, s.join);
            }
        }
        Ok(())
    }

    /// Gives the state directory up again: this server is not its member, and holds nothing
    /// of it (a secret and a key of its own, as with no state; the directory's are read again
    /// if it is made the member later).
    fn stay_out(&self, st: &mut Inner) -> Result<()> {
        Self::clear(st);
        st.enabled = false;
        st.state_read = false;
        (st.secret, st.node_seed, st.port) = (Secret::generate(), random_seed(), 0);
        st.ident = Arc::new(Identity::derive(&st.secret, &st.node_seed)?);
        *lock(&self.member) = None;
        Ok(())
    }

    /// Opens the cluster port and starts the background work (once).
    fn start(self: &Arc<Self>) -> Result<()> {
        let r = self.enter().and_then(|()| self.start_entered());
        if let Err(e) = &r {
            self.back_out(e)?;
        }
        r
    }

    /// After a start or a join that failed: a server that is not a member for it does not
    /// keep the state directory from the one that is to be, and shows why it is none when
    /// the directory has its member.
    fn back_out(&self, why: &anyhow::Error) -> Result<()> {
        let mut st = lock(&self.st);
        if st.listening.is_none() {
            self.stay_out(&mut st)?;
            if let Some(u) = why.downcast_ref::<InUse>() {
                *lock(&self.out) = Some(u.0.clone());
            }
        }
        Ok(())
    }

    fn start_entered(self: &Arc<Self>) -> Result<()> {
        let mut st = lock(&self.st);
        if st.listening.is_none() {
            let before = st.port;
            // What answers at the cluster port of the state with this node's own key is the
            // member of this directory, running without the lock (an oxinfer from before
            // there was one). Two processes are not one node.
            if let Some(at) = self.answers_as_me(&st.ident, before) {
                let e = InUse::new(
                    &self.dir,
                    &format!("it answers as this directory's node {} at {at}", &st.ident.node_id[..8]),
                );
                return Err(e.into());
            }
            let (listener, explicit, taken) = self.bind(before)?;
            let addr = listener.local_addr()?;
            st.port = addr.port();
            // Another port than before: the members of before know this node at the old one. They
            // are told by this node's own connections to them, so it must not give them up.
            if before != 0 && addr.port() != before {
                st.moved |= !st.remembered.is_empty();
                // (Said when the port was taken: not when `cluster_listen` names another.)
                if let Some(why) = taken.filter(|_| self.log) {
                    eprintln!(
                        "[WARNING: cluster: port {before}, the cluster port used before, is still taken after {:.1} s ({why}): \
                         listening on port {} instead, from now on; the members are told as this node connects to them]",
                        self.timing.rebind.as_secs_f32(),
                        addr.port()
                    );
                }
            }
            let stop = Arc::new(AtomicBool::new(false));
            st.listening = Some(Listening { addr, stop: stop.clone() });
            let me = Arc::downgrade(self);
            std::thread::Builder::new().name("oxinfer-cluster".into()).spawn(move || {
                for conn in listener.incoming() {
                    if stop.load(Ordering::Relaxed) {
                        break;
                    }
                    let Some(c) = me.upgrade() else { break };
                    let tcp = match conn {
                        Ok(tcp) => tcp,
                        // An accept that fails (no descriptor left, for one) does not end the
                        // port: the members would find this node unreachable from then on.
                        Err(_) => {
                            drop(c);
                            std::thread::sleep(Duration::from_millis(50));
                            continue;
                        }
                    };
                    if c.deaf.load(Ordering::Relaxed) {
                        continue;
                    }
                    // (A thread of the pool: one that served a connection now closed, else a
                    // new one.)
                    let pool = c.pool.clone();
                    pool.run(Box::new(move || c.serve(tcp)));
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
        st.enabled = true;
        *lock(&self.out) = None;
        // (The GPU models run on here, told from another by its backend, name and memory; its
        // bandwidth measured while no request runs.)
        let gpu = self.backend().1.map(|g| {
            let key = format!("{}|{}|{}", g.kind.as_str(), g.name, g.memory_bytes.unwrap_or(0) >> 30);
            (g.kind, key)
        });
        let me = Arc::downgrade(self);
        let idle = Box::new(move || {
            me.upgrade()
                .and_then(|c| c.api())
                .is_some_and(|api| api.activity.requests().is_empty())
        });
        place::measure_in_background(&self.dir, self.opts.fast, gpu, idle);
        self.save(&st);
        if !st.ticking {
            st.ticking = true;
            let me = Arc::downgrade(self);
            let (tick, debounce, wake) = (self.timing.tick, self.timing.debounce, self.wake.clone());
            std::thread::Builder::new().name("oxinfer-cluster-tick".into()).spawn(move || {
                let mut next = Instant::now() + tick;
                // (A change to tell: looked at now, or as soon as the last telling allows.)
                let (mut pending, mut told, mut heats) = (false, Instant::now(), 0u64);
                loop {
                    {
                        let mut s = lock(&wake.stirred);
                        loop {
                            pending |= std::mem::take(&mut *s);
                            let until = if pending { next.min(told + debounce) } else { next };
                            let now = Instant::now();
                            if now >= until {
                                break;
                            }
                            s = wake.cv.wait_timeout(s, until - now).unwrap_or_else(|e| e.into_inner()).0;
                        }
                    }
                    let Some(c) = me.upgrade() else { break };
                    let Some(api) = c.api() else {
                        // (Before `attach`, or the server is gone.)
                        if c.api.get().is_some() {
                            break;
                        }
                        (next, pending) = (Instant::now() + tick, false);
                        continue;
                    };
                    if !c.enabled() {
                        (next, pending) = (Instant::now() + tick, false);
                        continue;
                    }
                    let due = Instant::now() >= next;
                    if due {
                        c.probe_due();
                        c.reverse_fill();
                        auto::tick(&c, &api);
                        next = Instant::now() + tick;
                    }
                    // What changed here is told to the members now, not at their next poll.
                    if (due || pending) && told.elapsed() >= debounce {
                        pending = false;
                        if c.tell(&api, &mut heats) {
                            told = Instant::now();
                        }
                    }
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
        for (_, t) in st.accepted.drain() {
            t.cut();
        }
        for m in st.members.values_mut() {
            m.peer.end_flights();
            // (Nor is anything asked of a member any more over a link kept from before.)
            m.peer.close_idle();
            m.rev = Reverse::default();
        }
        drop(st);
        self.parked.notify_all();
        // The state directory is free for the server that runs next on it.
        *lock(&self.member) = None;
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

    /// Binds `addr`, waiting up to [`Timing::rebind`] for a port that is in use: a server that
    /// is started again as the one before it ends finds its port still held for a moment.
    fn bind_patiently(&self, addr: impl ToSocketAddrs + Copy) -> std::io::Result<TcpListener> {
        let until = Instant::now() + self.timing.rebind;
        loop {
            match TcpListener::bind(addr) {
                Err(e) if e.kind() == std::io::ErrorKind::AddrInUse && Instant::now() < until => {
                    std::thread::sleep((self.timing.rebind / 20).max(Duration::from_millis(10)));
                }
                r => return r,
            }
        }
    }

    /// Where on this machine the cluster port used before (`last`) is answered with this
    /// node's own key, if it is: by another process, since this one does not listen yet. Looked
    /// at before the port is bound (where a listener on one address does not keep another
    /// from binding the same port on every address, or the reverse, both would listen), and
    /// again for up to [`Timing::rebind`] while it is so: the server this one replaces ends.
    /// Not for a port given with `cluster_listen`, which is this server's or an error.
    fn answers_as_me(&self, ident: &Identity, last: u16) -> Option<SocketAddr> {
        if last == 0 || self.opts.listen.is_some() {
            return None;
        }
        let at = match self.http_listen.to_socket_addrs().ok()?.next()?.ip() {
            IpAddr::V4(ip) if ip.is_unspecified() => IpAddr::from([127, 0, 0, 1]),
            IpAddr::V6(ip) if ip.is_unspecified() => IpAddr::from([0u16, 0, 0, 0, 0, 0, 0, 1]),
            ip => ip,
        };
        let at = SocketAddr::new(at, last);
        let until = Instant::now() + self.timing.rebind;
        loop {
            if !Link::connect_within(ident, &at, CONNECT, CONNECT).is_ok_and(|l| l.peer == ident.node_id) {
                return None;
            }
            if Instant::now() >= until {
                return Some(at);
            }
            std::thread::sleep((self.timing.rebind / 20).max(Duration::from_millis(10)));
        }
    }

    /// Binds the cluster port: the one asked for, else the HTTP listener's address with the
    /// port used before (waited for a few seconds when it is taken), its port plus one, or the
    /// next free one. With the listener: whether the port was asked for, and why the port used
    /// before was not taken, when it was not.
    fn bind(&self, last: u16) -> Result<(TcpListener, bool, Option<String>)> {
        if let Some(l) = &self.opts.listen {
            let listener = self.bind_patiently(l.as_str()).with_context(|| format!("cluster: bind {l}"))?;
            return Ok((listener, true, None));
        }
        let http: SocketAddr = self
            .http_listen
            .to_socket_addrs()
            .ok()
            .and_then(|mut a| a.next())
            .with_context(|| format!("cluster: listen address {:?}", self.http_listen))?;
        let mut taken = None;
        if last != 0 {
            match self.bind_patiently(SocketAddr::new(http.ip(), last)) {
                Ok(l) => return Ok((l, false, None)),
                Err(e) => taken = Some(e.to_string()),
            }
        }
        let mut ports: Vec<u16> = Vec::new();
        if http.port() != 0 {
            ports.extend((1..=20).filter_map(|i| http.port().checked_add(i)).filter(|p| *p != last));
        }
        ports.push(0);
        let mut err = None;
        for p in ports {
            match TcpListener::bind(SocketAddr::new(http.ip(), p)) {
                Ok(l) => return Ok((l, false, taken)),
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
            for ip in &st.reached {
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
    /// `bench`, `split`, `reverse`). The member's answer to the hello comes back with the link.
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
        let link = Link::connect(ident, &sa, timeout)?;
        if link.peer == ident.node_id {
            return Err(io_err("this node itself"));
        }
        if let Some(id) = expect
            && link.peer != id
        {
            return Err(io_err(format!("another member answers there now ({})", &link.peer[..8])));
        }
        self.hello_on(link, kind, extra)
    }

    /// Says on a link just opened (or a reverse link just taken) what it is for, and reads the
    /// member's answer.
    fn hello_on(&self, mut link: Link, kind: &str, extra: &Value) -> std::io::Result<(Link, Value)> {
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
        write_json_line(&mut link, &hello)?;
        let answer = if kind == "split" {
            // The answer can take as long as a cold load. End the wait once the member
            // is known gone, even on the very first connection of a split.
            link.tcp().set_read_timeout(Some(LOOK))?;
            let ended = self.auto.opening(&link.peer, extra);
            let mut waiting = Watched {
                wire: &mut link,
                ended: Some(ended.clone()),
                limit: Some(crate::split::answer_timeout()),
            };
            match read_json_line(&mut waiting) {
                // As for a refusal: do not charge the address for this or start the load
                // over again at every other address, including parked reverse links.
                Err(e) if ended() || e.kind() == std::io::ErrorKind::TimedOut => {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::PermissionDenied,
                        format!("stopped waiting for the member to load its layers: {e}"),
                    ));
                }
                r => r?,
            }
        } else {
            link.tcp().set_read_timeout(Some(Duration::from_secs(8)))?;
            read_json_line(&mut link)?
        };
        link.tcp().set_read_timeout(None)?;
        if answer.get("ok").and_then(Value::as_bool) != Some(true) {
            let msg = answer.get("error").and_then(Value::as_str).unwrap_or("refused").to_string();
            if answer.get("incompatible").and_then(Value::as_bool) == Some(true) {
                self.set_incompatible(&link.peer, Some(msg.clone()));
            }
            // (The member's own refusal: the address works.)
            return Err(std::io::Error::new(std::io::ErrorKind::PermissionDenied, msg));
        }
        if let Some(p) = answer.get("protocol").and_then(Value::as_u64)
            && let Some(m) = lock(&self.st).members.get_mut(&link.peer)
        {
            m.proto = Some(p as u32);
        }
        Ok((link, answer))
    }

    fn set_incompatible(&self, id: &str, why: Option<String>) {
        if let Some(m) = lock(&self.st).members.get_mut(id) {
            m.incompatible = why;
        }
    }

    /// A link to member `id`, for `kind`: over its best address (the others after it), or, when
    /// none works, over a reverse link the member keeps open to this node.
    pub fn dial(&self, id: &str, kind: &str, extra: &Value) -> std::io::Result<Link> {
        let (direct, reverse) = {
            let st = lock(&self.st);
            // (A server whose part in the cluster ended opens no link.)
            if !st.enabled {
                return Err(io_err("this server takes no part in a cluster now"));
            }
            let m = st.members.get(id).ok_or_else(|| io_err("not a member of the cluster"))?;
            if let Some(why) = &m.incompatible {
                return Err(io_err(why.clone()));
            }
            (m.direct(), m.rev.live(self.timing.park))
        };
        let denied = |e: &std::io::Error| e.kind() == std::io::ErrorKind::PermissionDenied;
        if reverse && !direct {
            match self.dial_reverse(id, kind, extra) {
                Ok((l, _)) => return Ok(l),
                Err(e) if denied(&e) => return Err(e),
                // (An address may work again.)
                Err(_) => return self.dial_direct(id, kind, extra).map(|x| x.0),
            }
        }
        match self.dial_direct(id, kind, extra) {
            Ok((l, _)) => Ok(l),
            Err(e) if denied(&e) || !reverse => Err(e),
            Err(e) => self.dial_reverse(id, kind, extra).map(|x| x.0).map_err(|_| e),
        }
    }

    /// A link to member `id` over one of its addresses, the best first.
    fn dial_direct(&self, id: &str, kind: &str, extra: &Value) -> std::io::Result<(Link, Value)> {
        let (ident, addrs) = {
            let st = lock(&self.st);
            // (A server whose part in the cluster ended opens no link.)
            if !st.enabled {
                return Err(io_err("this server takes no part in a cluster now"));
            }
            let m = st.members.get(id).ok_or_else(|| io_err("not a member of the cluster"))?;
            if let Some(why) = &m.incompatible {
                return Err(io_err(why.clone()));
            }
            (st.ident.clone(), m.order())
        };
        let mut last = io_err("no address known");
        for a in addrs {
            match self.dial_addr(&ident, &a, Some(id), kind, extra, CONNECT) {
                Ok(x) => {
                    // An address that had failed answers again: in use from now, and measured
                    // again at the next tick.
                    let mut st = lock(&self.st);
                    if let Some(s) = st.members.get_mut(id).and_then(|m| m.addrs.get_mut(&a)) {
                        s.observed = false;
                        s.answered = Some(Instant::now());
                        if s.ok == Some(false) {
                            s.tried = None;
                            if s.rtt_us.is_some() {
                                (s.ok, s.error, s.fails) = (Some(true), None, 0);
                            }
                        }
                    }
                    return Ok(x);
                }
                Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => return Err(e),
                // This process has no descriptor left: nothing is known of the address, and
                // the next one would fail the same way. (Held against the member, it would be
                // asked for reverse links: more connections still.)
                Err(e) if super::fdlimit::exhausted(&e) => return Err(e),
                Err(e) => {
                    let mut st = lock(&self.st);
                    if let Some(m) = st.members.get_mut(id) {
                        if let Some(s) = m.addrs.get_mut(&a) {
                            s.ok = Some(false);
                            s.error = Some(e.to_string());
                            s.fails += 1;
                        }
                        // (An address on a port the member has left, that answered until now.)
                        if m.drop_stale() {
                            self.save(&st);
                        }
                    }
                    last = e;
                }
            }
        }
        Err(last)
    }

    /// A link to member `id` over a reverse link it parked here: the newest one that still
    /// answers (waiting a moment for one when the member is replacing those just used). The
    /// link was authenticated when the member opened it, and is parked under the node id of its
    /// certificate: it reaches that member and no other.
    fn dial_reverse(&self, id: &str, kind: &str, extra: &Value) -> std::io::Result<(Link, Value)> {
        let r = self.dial_parked(id, kind, extra);
        // (As an address that fails: not the link in use until it is measured again.)
        if let Err(e) = &r
            && e.kind() != std::io::ErrorKind::PermissionDenied
            && let Some(m) = lock(&self.st).members.get_mut(id)
            && m.rev.path.ok == Some(true)
        {
            m.rev.path.ok = Some(false);
            m.rev.path.error = Some(e.to_string());
            m.rev.path.fails += 1;
        }
        r
    }

    fn dial_parked(&self, id: &str, kind: &str, extra: &Value) -> std::io::Result<(Link, Value)> {
        let deadline = Instant::now() + CONNECT;
        let mut last = None;
        for _ in 0..REVERSE_POOL {
            let mut st = lock(&self.st);
            let link = loop {
                let m = st.members.get_mut(id).ok_or_else(|| io_err("not a member of the cluster"))?;
                m.rev.prune(self.timing.park);
                if let Some((l, _)) = m.rev.parked.pop() {
                    break l;
                }
                let left = deadline.saturating_duration_since(Instant::now());
                if left.is_zero() || !st.enabled {
                    return Err(last.unwrap_or_else(|| io_err("the member keeps no reverse link open to this one")));
                }
                st = self.parked.wait_timeout(st, left).unwrap_or_else(|e| e.into_inner()).0;
            };
            drop(st);
            if link.peer != id {
                continue;
            }
            match self.take(link).and_then(|l| self.hello_on(l, kind, extra)) {
                Ok(x) => return Ok(x),
                Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => return Err(e),
                Err(e) => last = Some(e),
            }
        }
        Err(last.unwrap_or_else(|| io_err("the member's reverse links do not answer")))
    }

    /// Wakes a parked reverse link: the member answers that it is there (it closes a link it
    /// has given up on), and from then on serves the link as one it accepted.
    fn take(&self, mut link: Link) -> std::io::Result<Link> {
        link.tcp().set_read_timeout(Some(TAKE))?;
        write_json_line(&mut link, &json!({"take": true}))?;
        let ack = read_json_line(&mut link)?;
        if ack.get("ok").and_then(Value::as_bool) != Some(true) {
            return Err(io_err("the member did not take the reverse link up"));
        }
        Ok(link)
    }

    /// How many reverse links this node asks of member `id`: some when every address of it was
    /// tried and none works from here (and the member knows what a reverse link is).
    fn wants_reverse(&self, id: &str) -> usize {
        if self.protocol.1 < PROTOCOL_REVERSE {
            return 0;
        }
        let hold = self.timing.reverse_hold;
        match lock(&self.st).members.get_mut(id) {
            Some(m) if m.incompatible.is_none() && m.proto.is_some_and(|p| p >= PROTOCOL_REVERSE) => {
                if m.undialable() {
                    m.rev.needed = Some(Instant::now());
                }
                // (Also for a while after an address answered again: it may not for long.)
                if m.rev.needed.is_some_and(|t| t.elapsed() < hold) {
                    REVERSE_POOL
                } else {
                    0
                }
            }
            _ => 0,
        }
    }

    /// Opens the reverse links that are missing, each on a thread of the pool: to the members
    /// that said lately that they cannot dial this node.
    fn reverse_fill(self: &Arc<Self>) {
        let mut open: Vec<(String, u64)> = Vec::new();
        {
            let mut st = lock(&self.st);
            if !st.enabled || st.listening.is_none() || self.api().is_none() {
                return;
            }
            let (epoch, now) = (st.epoch, Instant::now());
            for (id, m) in st.members.iter_mut().filter(|(_, m)| !m.peer.is_gone() && m.incompatible.is_none()) {
                let Some((at, n)) = m.rev.wanted else { continue };
                // (It asks again at every poll: silent for this long, it is not there to use them.)
                if at.elapsed() >= self.timing.park {
                    m.rev.wanted = None;
                    continue;
                }
                if m.rev.retry.is_some_and(|t| now < t) {
                    continue;
                }
                while m.rev.slots < n {
                    m.rev.slots += 1;
                    open.push((id.clone(), epoch));
                }
            }
        }
        for (id, epoch) in open {
            let me = Arc::downgrade(self);
            let id2 = id.clone();
            if !self.pool.run(Box::new(move || Self::reverse_keep(me, id2, epoch))) {
                self.reverse_release(&id, epoch, true);
            }
        }
    }

    /// Gives back the place of a reverse link to member `id` (`failed`: it could not be opened,
    /// or did not last: the next one waits a little longer each time).
    fn reverse_release(&self, id: &str, epoch: u64, failed: bool) {
        let mut st = lock(&self.st);
        if st.epoch != epoch {
            return;
        }
        let tick = self.timing.tick;
        if let Some(m) = st.members.get_mut(id) {
            m.rev.slots = m.rev.slots.saturating_sub(1);
            if failed {
                m.rev.fails += 1;
                m.rev.retry = Some(Instant::now() + tick * (1u32 << m.rev.fails.min(5)));
            } else {
                (m.rev.fails, m.rev.retry) = (0, None);
            }
        }
    }

    /// One reverse link to member `id`, which cannot dial this node: opened and authenticated
    /// as any link, then left idle until the member takes it, and served from then on as a
    /// connection it would have opened. Replaced at half the time it may be used for (the
    /// member is never without a fresh one), and closed when the member will no longer use it.
    fn reverse_keep(me: Weak<Cluster>, id: String, epoch: u64) {
        let Some(c) = me.upgrade() else { return };
        let link = match c.dial_direct(&id, "reverse", &Value::Null) {
            Ok((l, _)) => l,
            Err(_) => return c.reverse_release(&id, epoch, true),
        };
        let open = c.track(link.tcp());
        {
            let st = lock(&c.st);
            if st.epoch != epoch || !st.enabled {
                drop(st);
                return c.reverse_release(&id, epoch, false);
            }
        }
        let (park, tick) = (c.timing.park, c.timing.tick);
        let (conn, ended) = open.forget();
        // (Not held while it waits: an idle link does not keep a stopped server's cluster.)
        drop(c);
        let since = Instant::now();
        // Waited for with a look every `LOOK` at whether the link was ended here (the server
        // stops, the node leaves the cluster): where the system does not wake the read, this
        // thread waited the rest of `park / 2` and then `park`, a minute and a half as a
        // server comes.
        let _ = link.tcp().set_read_timeout(Some(LOOK));
        let mut link = Watched {
            wire: link,
            ended: Some(ended.clone()),
            limit: Some(park / 2),
        };
        let mut asked = read_json_line(&mut link);
        let mut held = true;
        let idle = |e: &std::io::Error| matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut);
        if asked.as_ref().is_err_and(idle) {
            // Not taken yet: the next one is opened, and this one stays for as long as the
            // member may still take it.
            let Some(c) = me.upgrade() else { return };
            c.reverse_release(&id, epoch, false);
            c.reverse_fill();
            held = false;
            drop(c);
            link.limit = Some(park);
            asked = read_json_line(&mut link);
        }
        let Some(c) = me.upgrade() else { return };
        let _open = Tracked(&c, conn, ended.clone());
        let taken = asked.is_ok_and(|v| v.get("take").and_then(Value::as_bool) == Some(true));
        if held {
            c.reverse_release(&id, epoch, !taken && since.elapsed() < tick);
            c.reverse_fill();
        }
        if taken && write_json_line(&mut link, &json!({"ok": true})).is_ok() {
            c.serve_link(link.wire, epoch, true, &ended);
        }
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
        let raw = lock(&self.st).members.get(id).and_then(|m| m.peer.snapshot());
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
                    rev: Reverse::default(),
                    peer,
                    ever_up: false,
                    down_since: None,
                    contact: Instant::now(),
                    incompatible: None,
                    proto: None,
                    port: None,
                    left: Vec::new(),
                    own: Vec::new(),
                },
            );
            if self.log {
                eprintln!("[cluster: member {} joined the map]", &id[..id.len().min(8)]);
            }
            self.heat();
        }
        let m = st.members.get_mut(id).expect("inserted above");
        if m.peer.is_gone() {
            m.peer.set_gone(false);
        }
        m
    }

    /// Notes addresses of member `id`, learned in the cluster of `epoch` (ignored: this node, a
    /// member that left, what was learned before this node changed cluster), and `how`: the
    /// member lists them, a handshake completed to them, a connection of the member came from
    /// there ([`Addr::observed`]), or another member passed them on.
    ///
    /// What another member passes on is not taken when it is on a port the member has left
    /// ([`Member::stale`]): a member that has not heard yet would bring back what this one
    /// dropped. When the member has as many addresses as are kept, one that does not answer
    /// (and that it does not list) makes room for one the member lists, was reached at or
    /// connected from: where it is now is never left out for where it was.
    fn learn(self: &Arc<Self>, id: &str, addrs: &[String], epoch: u64, how: How) {
        let observed = how == How::Seen;
        let Some(api) = self.api() else { return };
        if id.len() != 32 {
            return;
        }
        let mut st = lock(&self.st);
        if epoch != st.epoch || id == st.ident.node_id || st.tombs.get(id).is_some_and(|t| Instant::now() < t.0) {
            return;
        }
        let known = st.members.get(id).is_some_and(|m| !m.peer.is_gone());
        let m = self.member(&mut st, &api, id);
        let mut new = !known;
        if how == How::Listed {
            m.own = addrs.to_vec();
        }
        for a in addrs {
            if let Some(s) = m.addrs.get_mut(a) {
                // (Listed, passed on or reached now: an address like the others.)
                s.observed &= observed;
                continue;
            }
            if how == How::Told && m.stale(a) {
                continue;
            }
            if m.addrs.len() >= MAX_ADDRS && how != How::Told {
                let worst = m
                    .addrs
                    .iter()
                    .filter(|(x, s)| s.ok == Some(false) && !s.probing && !m.own.contains(x) && !addrs.contains(x))
                    .max_by_key(|(_, s)| (s.answered.is_none(), s.fails))
                    .map(|(x, _)| x.clone());
                if let Some(x) = worst {
                    m.addrs.remove(&x);
                }
            }
            if m.addrs.len() < MAX_ADDRS && a.to_socket_addrs().is_ok() {
                m.addrs.insert(
                    a.clone(),
                    Addr {
                        observed,
                        ..Addr::default()
                    },
                );
                new = true;
            }
        }
        // (An address given to join at is kept in the state file until its member is known.)
        let joined = addrs.iter().any(|a| st.seeds.get(a).is_some_and(|s| s.remembered.is_none()));
        for a in addrs {
            st.seeds.remove(a);
        }
        if new || joined {
            self.save(&st);
        }
    }

    /// Member `id` says its cluster port is `port` (in the hello of a connection it opened, or
    /// in its state). When that is not the port it said before, it was started again on
    /// another one: its addresses on the old port that do not answer are dropped, and are not
    /// taken again from a member that has not heard ([`Member::stale`]).
    fn said_port(&self, id: &str, port: u16, epoch: u64) {
        let mut st = lock(&self.st);
        if st.epoch != epoch || port == 0 {
            return;
        }
        let Some(m) = st.members.get_mut(id) else { return };
        let Some(old) = m.port.replace(port).filter(|o| *o != port) else {
            return;
        };
        m.left.retain(|p| *p != port && *p != old);
        m.left.push(old);
        if m.left.len() > 8 {
            m.left.remove(0);
        }
        let dropped = m.drop_stale();
        if self.log {
            eprintln!(
                "[cluster: member {} listens on port {port} now, not {old}{}]",
                &id[..id.len().min(8)],
                if dropped {
                    ": its addresses on the old port are dropped"
                } else {
                    ""
                }
            );
        }
        if dropped {
            self.save(&st);
        }
    }

    /// Notes a connection being served (to end it with the server) until what is returned is
    /// dropped.
    fn track(&self, tcp: &TcpStream) -> Tracked<'_> {
        let mut st = lock(&self.st);
        st.next_conn += 1;
        let n = st.next_conn;
        let ended: Ended = match Cut::of(tcp) {
            Ok(t) => {
                let ended = t.ended();
                st.accepted.insert(n, t);
                ended
            }
            // (No descriptor for the copy: the connection ends with its other side.)
            Err(_) => Arc::new(|| false),
        };
        Tracked(self, n, ended)
    }

    /// The server's side of a connection to the cluster port.
    fn serve(self: Arc<Self>, tcp: TcpStream) {
        let (ident, epoch) = {
            let st = lock(&self.st);
            if st.listening.is_none() {
                return;
            }
            (st.ident.clone(), st.epoch)
        };
        let open = self.track(&tcp);
        let from = tcp.peer_addr().ok();
        let link = match Link::accept(&ident, tcp) {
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
        self.serve_link(link, epoch, false, &open.2);
    }

    /// Serves an authenticated link whose other end says what it is for: a connection accepted
    /// on the cluster port, or (`reversed`) a reverse link of this node that the member took.
    /// The member is the one of the link's certificate, whatever its hello says. `ended`:
    /// whether the connection was ended here ([`Tracked`]), asked by the reads that wait long.
    fn serve_link(self: &Arc<Self>, mut link: Link, epoch: u64, reversed: bool, ended: &Ended) {
        let from = link.tcp().peer_addr().ok();
        let local = link.tcp().local_addr().ok();
        let _ = link.tcp().set_read_timeout(Some(Duration::from_secs(8)));
        let Ok(hello) = read_json_line(&mut link) else { return };
        let _ = link.tcp().set_read_timeout(None);
        let theirs = range_of(&hello);
        let Some(proto) = agree(self.protocol, theirs) else {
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
                self.learn(&link.peer, &[SocketAddr::new(a.ip(), p as u16).to_string()], epoch, How::Seen);
            }
            if let Some(m) = lock(&self.st).members.get_mut(&link.peer) {
                m.contact = Instant::now();
            }
            self.set_incompatible(&link.peer, Some(msg));
            return;
        };
        self.set_incompatible(&link.peer, None);
        // Whoever completes the handshake holds the secret: a member, at the address it came
        // from (with the cluster port it says it listens on; an address to try, not one to
        // tell the others before it answered: [`Addr::observed`]). Not one that said it leaves
        // a moment ago: that farewell stands (it is not learned below), an older one does not.
        {
            let mut st = lock(&self.st);
            let firm = Instant::now() + (TOMB - TOMB_FIRM);
            if st.tombs.get(&link.peer).is_some_and(|until| until.0 <= firm) {
                st.tombs.remove(&link.peer);
            }
        }
        if let (Some(a), Some(p)) = (from, hello.get("port").and_then(Value::as_u64)) {
            self.learn(&link.peer, &[SocketAddr::new(a.ip(), p as u16).to_string()], epoch, How::Seen);
            self.said_port(&link.peer, p as u16, epoch);
        }
        self.heard(&link.peer);
        if let Some(m) = lock(&self.st).members.get_mut(&link.peer) {
            m.proto = Some(theirs.1);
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
                    self.serve_http(link, from, ended);
                }
            }
            "bench" => {
                if write_json_line(&mut link, &answer).is_ok() {
                    let _ = bench_sink(&mut link);
                }
            }
            "split" => auto::serve_split(self, link, &hello, &mut answer, ended),
            "reverse" if !reversed && proto >= PROTOCOL_REVERSE => self.park(link, &answer, epoch),
            other => {
                let _ = write_json_line(
                    &mut link,
                    &json!({"ok": false, "error": format!("unknown connection kind {other:?}")}),
                );
            }
        }
    }

    /// A member's reverse link: kept, under the node id of its certificate, until this node
    /// needs a link to that member ([`Cluster::dial_reverse`]).
    fn park(&self, mut link: Link, answer: &Value, epoch: u64) {
        let park = self.timing.park;
        let room = |st: &mut Inner, id: &str| -> Result<(), &'static str> {
            let same = st.epoch == epoch && st.enabled;
            let Some(m) = st.members.get_mut(id).filter(|m| same && !m.peer.is_gone()) else {
                return Err("this node does not know the member that connects (it said no cluster port)");
            };
            m.rev.prune(park);
            if m.rev.parked.len() >= REVERSE_MAX {
                return Err("enough reverse links of this member are open");
            }
            Ok(())
        };
        if let Err(why) = room(&mut lock(&self.st), &link.peer) {
            let _ = write_json_line(&mut link, &json!({"ok": false, "error": why}));
            return;
        }
        if write_json_line(&mut link, answer).is_err() {
            return;
        }
        let mut st = lock(&self.st);
        if room(&mut st, &link.peer).is_err() {
            return;
        }
        let now = Instant::now();
        let mut first = None;
        if let Some(m) = st.members.get_mut(&link.peer) {
            // (The first of them, from a member that answered before: if it does not answer
            // now, it can be polled at once. One that never did is polled often as it is.)
            if m.ever_up && !m.rev.live(park) {
                first = Some(m.peer.clone());
            }
            if self.log && !m.rev.live(park) {
                eprintln!(
                    "[cluster: member {} keeps reverse links open to this node{}]",
                    &link.peer[..link.peer.len().min(8)],
                    if m.direct() {
                        ""
                    } else {
                        ": it is reached over them (none of its addresses answers from here)"
                    }
                );
            }
            m.rev.last = Some(now);
            m.rev.parked.push((link, now));
        }
        drop(st);
        self.parked.notify_all();
        if let Some(p) = first.filter(|p| p.is_down()) {
            p.kick();
        }
    }

    /// Member `id` asked something of this node just now. One that answered this node's polls
    /// before, does not now, and speaks after a silence (it is back) is polled at once.
    fn heard(&self, id: &str) {
        let back = {
            let mut st = lock(&self.st);
            let Some(m) = st.members.get_mut(id) else { return };
            let silent = std::mem::replace(&mut m.contact, Instant::now()).elapsed() >= self.timing.poll * 2;
            (silent && m.ever_up).then(|| m.peer.clone())
        };
        if let Some(p) = back.filter(|p| p.is_down()) {
            p.kick();
        }
    }

    /// HTTP requests of a member, handled as the HTTP listener's are (`/v1` only), the member
    /// taking the place of the API key. The next request is waited for 120 s, with a look
    /// every [`LOOK`] at whether the connection was ended here (`ended`): where the system does
    /// not wake a read on a connection that is shut down, a server that stopped, or left its
    /// cluster, kept this thread and the connection for what was left of those 120 s.
    fn serve_http(&self, link: Link, from: Option<SocketAddr>, ended: &Ended) {
        let peer = link.peer.clone();
        let _ = link.tcp().set_read_timeout(Some(LOOK));
        let link = Watched {
            wire: link,
            ended: Some(ended.clone()),
            limit: Some(Duration::from_secs(120)),
        };
        let mut r = BufReader::with_capacity(64 << 10, link);
        loop {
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
            self.heard(&peer);
            // (Not held between requests: an idle link does not keep a stopped server alive.)
            let Some(api) = self.api() else { return };
            let (mut length, mut ct, mut session, mut forwarded, mut ua, mut hops) = (0usize, None, None, None, None, 0u8);
            let mut started = None;
            let mut owner = None;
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
                    files::OWNER => {
                        if owner.replace(v).is_some() {
                            return;
                        }
                    }
                    "x-oxinfer-forwarded" => forwarded = Some(v),
                    "x-oxinfer-hops" => hops = v.parse().unwrap_or(u8::MAX),
                    "x-oxinfer-conversation-time" => started = v.parse().ok(),
                    "user-agent" => ua = Some(v),
                    _ => {}
                }
            }
            if length > api.opts.max_body.max(4 << 20) || (target.starts_with(files::INTERNAL) && length > super::files::MAX_BYTES) {
                return;
            }
            let mut body = vec![0u8; length];
            if r.read_exact(&mut body).is_err() {
                return;
            }
            let mut req = ApiRequest::new(&method, &target, ct.as_deref(), body);
            req.cluster = Some(peer.clone());
            req.session = session;
            req.forwarded = forwarded;
            req.hops = hops;
            req.conversation_time = started;
            req.user_agent = ua;
            req.peer = from.map(|a| a.to_string());
            let out = if req.path.starts_with(files::INTERNAL) {
                // Only this parser knows the authenticated member. Public
                // HTTP headers can never designate another file owner.
                files::receive(&api, req, owner.as_deref()).unwrap_or_else(|e| Output::Full(e.response()))
            } else if req.path.starts_with(videos::INTERNAL) {
                videos::receive(&api, req, owner.as_deref()).unwrap_or_else(|e| Output::Full(e.response()))
            } else if req.path.starts_with("/v1/") {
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
                    // Avoid copying a whole download into the header buffer.
                    if resp.body.len() < 16 << 10 {
                        head.extend_from_slice(&resp.body);
                        w.write_all(&head).is_ok()
                    } else {
                        w.write_all(&head).is_ok() && w.write_all(&resp.body).is_ok()
                    }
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

    /// Probes the addresses that are due (and the reverse path of a member that has only that),
    /// each on a thread of the pool.
    fn probe_due(self: &Arc<Self>) {
        let mut due: Vec<(Option<String>, String)> = Vec::new();
        let mut reverse: Vec<String> = Vec::new();
        {
            let mut st = lock(&self.st);
            let (every, park) = (self.timing.probe, self.timing.park);
            for (a, s) in st.seeds.iter_mut() {
                if s.due(every) {
                    s.probing = true;
                    due.push((None, a.clone()));
                }
            }
            for (id, m) in st.members.iter_mut().filter(|(_, m)| !m.peer.is_gone() && m.incompatible.is_none()) {
                for (a, s) in m.addrs.iter_mut() {
                    if s.due(every) {
                        s.probing = true;
                        due.push((Some(id.clone()), a.clone()));
                    }
                }
                m.rev.prune(park);
                if m.rev.parked.is_empty() {
                    // (Its last links were used up or grew old, and none came since.)
                    if !m.rev.live(park) && m.rev.path.ok == Some(true) {
                        m.rev.path.ok = Some(false);
                        m.rev.path.error = Some("the member keeps no reverse link open to this one any more".into());
                    }
                } else if !m.direct() && m.rev.path.due(every) {
                    m.rev.path.probing = true;
                    reverse.push(id.clone());
                }
            }
            let now = Instant::now();
            st.tombs.retain(|_, t| now < t.0);
            // (Not while this node listens on another port than the members of before know: they
            // cannot come back by themselves, and are told by this node's connection to them.)
            let (patience, moved) = (self.timing.stranger, st.moved);
            st.seeds
                .retain(|_, a| a.probing || a.ok != Some(false) || a.remembered.is_none_or(|t| moved || t.elapsed() < patience));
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
            // (A member is kept across restarts from the moment it answered; one of before the
            // last start, until its addresses are given up.)
            if st.settle_remembered() || met {
                self.save(&st);
            }
        }
        // A node that connected (it holds the secret) but was never reached, and has not been
        // heard of since: a process that came and went, not a member to keep trying. Not one
        // with an address that answers or is yet to be tried: a member this node dials (the
        // one it joined) is not met again through its own connections when this node cannot
        // be dialed.
        let strangers: Vec<String> = lock(&self.st)
            .members
            .iter()
            .filter(|(_, m)| !m.ever_up && !m.peer.is_gone() && m.contact.elapsed() > self.timing.stranger)
            .filter(|(_, m)| m.undialable() || m.incompatible.is_some())
            .map(|(id, _)| id.clone())
            .collect();
        for id in strangers {
            self.forget(&id, false);
        }
        for (id, addr) in due {
            let c = self.clone();
            self.pool.run(Box::new(move || c.probe(id, addr)));
        }
        for id in reverse {
            let c = self.clone();
            self.pool.run(Box::new(move || c.probe_reverse(id)));
        }
    }

    /// What a link just opened for requests measures: the interfaces' MTU and speed, the
    /// address the member saw this node at, and the round trip of a small request (the least of
    /// three).
    fn measure(&self, link: Link, answer: &Value, m: &mut Addr) {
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
        // What the member saw this node as: an address of this node's if a member reaches it
        // there ([`Cluster::reached`]).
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

    /// Measures one address: reachable, by whom it is answered, the round trip, the interfaces'
    /// MTU and speed, and now and then the throughput.
    fn probe(self: &Arc<Self>, id: Option<String>, addr: String) {
        let (ident, epoch, given) = {
            let st = lock(&self.st);
            let given = id.is_none() && st.seeds.get(&addr).is_some_and(|s| s.remembered.is_none());
            (st.ident.clone(), st.epoch, given)
        };
        // An address given to join at may be the member's HTTP port, which did not answer then
        // (nothing told its cluster port): it is asked again each time, until it does (a
        // cluster port, or nothing, answers that at once).
        let target = match given {
            true => Self::cluster_addr_within(&addr, &HELLO_WAITS[..1]).unwrap_or_else(|_| addr.clone()),
            false => addr.clone(),
        };
        let result = self.dial_addr(&ident, &target, id.as_deref(), "http", &Value::Null, CONNECT);
        if target != addr
            && let Ok((link, _)) = &result
        {
            let peer = link.peer.clone();
            drop(result);
            // (Its cluster port is from now on an address of the member's, measured as any
            // other; the address given is done with.)
            self.learn(&peer, std::slice::from_ref(&target), epoch, How::Reached);
            let mut st = lock(&self.st);
            if st.epoch == epoch && st.seeds.remove(&addr).is_some() {
                self.save(&st);
            }
            return;
        }
        let mut m = Addr::default();
        let mut found: Option<String> = None;
        match result {
            // (No descriptor left in this process: the address was not tried.)
            Err(e) if super::fdlimit::exhausted(&e) => {
                let mut st = lock(&self.st);
                let slot = match &id {
                    Some(id) => st.members.get_mut(id).and_then(|x| x.addrs.get_mut(&addr)),
                    None => st.seeds.get_mut(&addr),
                };
                if let Some(s) = slot {
                    (s.probing, s.tried) = (false, Some(Instant::now()));
                }
                return;
            }
            Err(e) => {
                m.ok = Some(false);
                m.error = Some(e.to_string());
            }
            Ok((link, answer)) => {
                found = Some(link.peer.clone());
                self.measure(link, &answer, &mut m);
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
        (m.bps_last, m.bursts) = (prev.bps_last, prev.bursts.clone());
        m.answered = if found.is_some() { Some(Instant::now()) } else { prev.answered };
        // (A handshake completed there: an address of the member's like the others.)
        m.observed = prev.observed && found.is_none();
        if let (Some(true), Some(rtt), Some(peer_id)) = (m.ok, m.rtt_us, &found)
            && prev.benched.is_none_or(|t| t.elapsed() >= self.timing.bench)
        {
            m.benched = Some(Instant::now());
            if let Ok((link, _)) = self.dial_addr(&ident, &addr, Some(peer_id), "bench", &Value::Null, CONNECT) {
                m.burst(bench_send(link, rtt).ok().flatten());
            }
        }
        m.tried = Some(Instant::now());
        m.fails = if m.ok == Some(true) { 0 } else { prev.fails + 1 };
        if let Some(peer_id) = &found {
            self.learn(peer_id, std::slice::from_ref(&addr), epoch, How::Reached);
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
        // (An address on a port the member has left, that answered until now.)
        if let Some(x) = id.as_ref().and_then(|id| st.members.get_mut(id))
            && x.drop_stale()
        {
            self.save(&st);
        }
    }

    /// Measures the reverse path to member `id` as [`Cluster::probe`] does an address: over
    /// links the member parked here, the same requests and the same burst.
    fn probe_reverse(self: &Arc<Self>, id: String) {
        let epoch = lock(&self.st).epoch;
        let mut m = Addr::default();
        match self.dial_reverse(&id, "http", &Value::Null) {
            Err(e) => {
                m.ok = Some(false);
                m.error = Some(e.to_string());
            }
            Ok((link, answer)) => self.measure(link, &answer, &mut m),
        }
        let prev = lock(&self.st).members.get(&id).map(|x| x.rev.path.clone()).unwrap_or_default();
        (m.bps, m.benched) = (prev.bps, prev.benched);
        (m.bps_last, m.bursts) = (prev.bps_last, prev.bursts.clone());
        m.answered = if m.ok == Some(true) { Some(Instant::now()) } else { prev.answered };
        if let (Some(true), Some(rtt)) = (m.ok, m.rtt_us)
            && prev.benched.is_none_or(|t| t.elapsed() >= self.timing.bench)
        {
            m.benched = Some(Instant::now());
            if let Ok((link, _)) = self.dial_reverse(&id, "bench", &Value::Null) {
                m.burst(bench_send(link, rtt).ok().flatten());
            }
        }
        m.tried = Some(Instant::now());
        m.fails = if m.ok == Some(true) { 0 } else { prev.fails + 1 };
        let mut st = lock(&self.st);
        if st.epoch != epoch {
            return;
        }
        if let Some(x) = st.members.get_mut(&id) {
            x.rev.path = m;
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
            // Not the addresses only seen as the source of a member's connections, nor a
            // member that has no other: where nothing may answer (a NAT's address).
            "members": st.members.iter().filter(|(_, m)| !m.peer.is_gone()).filter_map(|(id, m)| {
                let addrs: Vec<&String> = m.addrs.iter().filter(|(_, s)| !s.observed).map(|(a, _)| a).collect();
                (!addrs.is_empty()).then(|| json!({"id": id, "addrs": addrs}))
            }).collect::<Vec<_>>(),
            // (Those that said so to this node. A farewell heard from another member is not
            // told on: passed round, it would be renewed by each member that hears it for as
            // long as the member it names is not up everywhere, which is what a member that
            // comes back is.)
            "left": st.tombs.iter().filter(|(_, t)| t.1).map(|(id, _)| id).collect::<Vec<_>>(),
        })
    }

    /// [`Cluster::gossip_body`] for member `to`, with this server's API keys
    /// ([`super::keys::Keys::gossip_for`]): their hashes and what the list shows of them, never
    /// a key. A member of a release that has no keys passes the field over. And which write of
    /// the Hugging Face token it has ([`super::hf_token::HfToken::gossip_for`]), with the token
    /// for a member that said it has an older one: this is said to members only, over their
    /// authenticated links ([`route`]'s `gossip`, [`peer::Peer`]'s poll of a member).
    pub fn gossip_to(&self, to: &str) -> Value {
        let mut v = self.gossip_body();
        if let Some(api) = self.api() {
            v["keys"] = api.keys.gossip_for(to);
            v["hf_token"] = api.hf_token.gossip_for(to);
            // (The CivitAI API key, by the same rules.)
            v["civitai_key"] = api.civitai_key.gossip_for(to);
        }
        v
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
        let (epoch, me) = {
            let st = lock(&self.st);
            if !st.members.get(from).is_some_and(|m| !m.peer.is_gone()) {
                return;
            }
            (st.epoch, st.ident.node_id.clone())
        };
        if let Some(f) = v.get("from") {
            self.learn(from, &strs(f.get("addrs")), epoch, How::Listed);
        }
        // (Its state rides with its answer to a poll, and with its own polls.)
        if let Some(p) = v.pointer("/node/node/port").and_then(Value::as_u64) {
            self.said_port(from, p as u16, epoch);
        }
        // Its API keys: the cluster's are every member's.
        if let (Some(k), Some(api)) = (v.get("keys"), self.api()) {
            api.keys.merge(from, k);
        }
        // The Hugging Face token: the newest write is every member's.
        if let (Some(t), Some(api)) = (v.get("hf_token"), self.api()) {
            api.hf_token.merge(from, t);
        }
        if let (Some(t), Some(api)) = (v.get("civitai_key"), self.api()) {
            api.civitai_key.merge(from, t);
        }
        // The member says whether it can dial this node (in its answer to this node's poll):
        // when it cannot, this node keeps reverse links open to it.
        if let Some(n) = v.get("reverse").and_then(Value::as_u64) {
            let asked = (n > 0 && self.protocol.1 >= PROTOCOL_REVERSE).then(|| (Instant::now(), (n as usize).min(REVERSE_POOL)));
            let park = self.timing.park;
            // A member that asked for links a moment ago and says now that it reaches this
            // node keeps them until it has not asked for that long: one whose probes of this
            // node's addresses succeed and fail by turns does not have its links closed and
            // opened at each (a member of a release that stops asking the moment an address
            // answers; a current one goes on asking for a while by itself).
            let (was, keeps) = match lock(&self.st).members.get_mut(from) {
                Some(m) => {
                    if asked.is_some() || !m.rev.wanted.is_some_and(|(at, _)| at.elapsed() < park) {
                        m.rev.wanted = asked;
                    }
                    let keeps = m.rev.wanted.is_some();
                    (std::mem::replace(&mut m.rev.kept, keeps), keeps)
                }
                None => (false, false),
            };
            if self.log && was != keeps {
                let id = &from[..from.len().min(8)];
                if was {
                    eprintln!("[cluster: member {id} reaches this node at one of its addresses again: no more reverse links to it]");
                } else {
                    eprintln!("[cluster: member {id} cannot dial this node: keeping reverse links open to it]");
                }
            }
            self.reverse_fill();
        }
        // Members that left, as long as they are not talking to this node: neither answering
        // its polls nor connecting to it (a member that came back is believed over an old
        // farewell, also while this node has no link to it yet).
        let quiet = self.timing.gone.max(self.timing.idle * 2);
        for id in strs(v.get("left")) {
            let silent = lock(&self.st)
                .members
                .get(&id)
                .map(|m| !m.peer.is_up() && m.contact.elapsed() >= quiet);
            if silent == Some(true) {
                self.forget_as(&id, Some(false));
            }
        }
        for m in v.get("members").and_then(Value::as_array).into_iter().flatten() {
            match m.get("id").and_then(Value::as_str) {
                Some(id) if id == me => self.reached(&strs(m.get("addrs"))),
                Some(id) => self.learn(id, &strs(m.get("addrs")), epoch, How::Told),
                None => {}
            }
        }
    }

    /// The addresses other members saw this node's connections come from (the listeners' TLS
    /// puts them, and their g-dns.net names, in the self-signed certificate: [`super::tls`]).
    pub(crate) fn observed_addrs(&self) -> Vec<IpAddr> {
        lock(&self.st).observed.clone()
    }

    /// Takes in what a member lists as this node's addresses: one this node was seen at
    /// ([`Inner::observed`]), with its cluster port, is from now on one it lists itself. (A
    /// member lists an address it only saw connections from once a handshake to it completed.)
    fn reached(&self, addrs: &[String]) {
        let mut st = lock(&self.st);
        let Some(port) = st.listening.as_ref().map(|l| l.addr.port()) else {
            return;
        };
        for a in addrs.iter().filter_map(|a| a.parse::<SocketAddr>().ok()) {
            if a.port() == port && st.observed.contains(&a.ip()) && !st.reached.contains(&a.ip()) {
                st.reached.push(a.ip());
            }
        }
    }

    /// Drops member `id` from the map (`tomb`: it said it leaves, so it is not learned again
    /// from the others for a while).
    pub fn forget(&self, id: &str, tomb: bool) -> bool {
        self.forget_as(id, tomb.then_some(true))
    }

    /// [`Cluster::forget`]; `tomb`: it left, as it said itself to this node (true) or as
    /// another member said (false: remembered here, for as long as an earlier farewell of it
    /// is, and not told on).
    fn forget_as(&self, id: &str, tomb: Option<bool>) -> bool {
        let mut st = lock(&self.st);
        // (An address given to join at, by hand, whose member never answered: no longer tried.)
        if tomb.is_none() && st.seeds.get(id).is_some_and(|s| s.remembered.is_none()) {
            st.seeds.remove(id);
            self.save(&st);
            return true;
        }
        match tomb {
            Some(true) => {
                st.tombs.insert(id.to_string(), (Instant::now() + TOMB, true));
            }
            Some(false) => {
                st.tombs.entry(id.to_string()).or_insert((Instant::now() + TOMB, false));
            }
            None => {}
        }
        // (One of before the last start that has not answered since: no longer looked for.)
        let addrs: Vec<String> = st.remembered.iter().filter(|m| m.0 == id).flat_map(|m| m.1.clone()).collect();
        let waited = st.remembered.len();
        st.remembered.retain(|m| m.0 != id);
        let waited = st.remembered.len() != waited;
        for a in &addrs {
            if st.seeds.get(a).is_some_and(|s| s.remembered.is_some()) {
                st.seeds.remove(a);
            }
        }
        let Some(m) = st.members.remove(id) else {
            if waited {
                st.settle_remembered();
                self.save(&st);
            }
            return waited;
        };
        m.peer.set_gone(true);
        if self.log {
            eprintln!("[cluster: member {} left the map]", &id[..id.len().min(8)]);
        }
        self.save(&st);
        drop(st);
        self.heat();
        true
    }

    /// Where the cluster port of the server at `addr` is: `addr` may be its HTTP address (which
    /// tells, without a key, the port alone) or the cluster port itself.
    ///
    /// A port that takes the connection and does not answer the hello in time is an HTTP port
    /// too busy to (a cluster port closes at once on what is not its TLS): it is asked again,
    /// longer, and then it is an error, not a TLS handshake with an HTTP port (which fails as
    /// if the secret were another cluster's).
    fn cluster_addr(addr: &str) -> Result<String> {
        Self::cluster_addr_within(addr, &HELLO_WAITS)
    }

    fn cluster_addr_within(addr: &str, waits: &[Duration]) -> Result<String> {
        for wait in waits {
            let t0 = Instant::now();
            let r = peer::connect_plain(addr).and_then(|w| peer::call(w, "GET", "/v1/cluster/hello", &[], *wait, 1 << 16));
            let r = match r {
                Ok(r) => r,
                // (Whatever error a read that timed out comes as.)
                Err(_) if t0.elapsed() >= wait.mul_f64(0.9) => continue,
                // Refused, closed, not HTTP: the cluster port itself, or nothing (said by the
                // dial that follows).
                Err(_) => return Ok(addr.to_string()),
            };
            let found = Some(r)
                .filter(|r| r.0 == 200)
                .and_then(|r| serde_json::from_slice::<Value>(&r.1).ok())
                .and_then(|v| v.get("cluster_port").and_then(Value::as_u64));
            return Ok(match (found, addr.rsplit_once(':')) {
                (Some(port), Some((host, _))) => format!("{host}:{port}"),
                _ => addr.to_string(),
            });
        }
        bail!(
            "{addr} took the connection but did not answer GET /v1/cluster/hello within {:.0} s (a server too busy to answer): try again, or give its cluster port",
            waits.iter().map(Duration::as_secs_f64).sum::<f64>()
        )
    }

    /// Joins the cluster of the member at `addr` (its HTTP or cluster `HOST:PORT`) with that
    /// cluster's secret: this node's own secret and the members it knew are dropped. With
    /// `verify`, the member must answer now with that secret, or nothing changes; without, it
    /// is met when it is up.
    pub fn join(self: &Arc<Self>, addr: &str, secret: &str, verify: bool) -> Result<Value> {
        let r = self.join_as_member(addr, secret, verify);
        if let Err(e) = &r {
            self.back_out(e)?;
        }
        r
    }

    fn join_as_member(self: &Arc<Self>, addr: &str, secret: &str, verify: bool) -> Result<Value> {
        let secret = Secret::parse(secret)?;
        // (The member's HTTP address is only asked for its cluster port, in plain HTTP; the
        // link itself is the cluster's own TLS.)
        let addr = addr
            .strip_prefix("http://")
            .or_else(|| addr.strip_prefix("https://"))
            .unwrap_or(addr)
            .trim_end_matches('/');
        if addr.is_empty() || !addr.contains(':') {
            bail!("expected HOST:PORT of a member");
        }
        let target = Self::cluster_addr(addr)?;
        // (The key this node joins with is its state directory's: as that directory's member.)
        self.enter()?;
        let (seed, same) = {
            let st = lock(&self.st);
            (st.node_seed, st.secret == secret)
        };
        let ident = Arc::new(Identity::derive(&secret, &seed)?);
        let mut found = None;
        // This first link only shows that the member answers with that secret: while this node
        // still holds its own (until the old cluster's members are told, below), its cluster
        // port answers nobody of the new cluster. So the hello names no port, and the member
        // does not take this node in from it: it would poll a node that refuses it, find its
        // one address failing, and drop it as a stranger if the farewells take long. It learns
        // this node from the first connection made once the secret is in place.
        let quiet = if same { Value::Null } else { json!({"port": null}) };
        match self.dial_addr(&ident, &target, None, "http", &quiet, CONNECT) {
            Ok((link, _)) => found = Some(link.peer.clone()),
            Err(e) if e.to_string() == "this node itself" => bail!("{addr} is this node"),
            Err(e) if verify => bail!("{target}: {e}"),
            Err(e) => eprintln!("[cluster: {target} does not answer yet ({e}); it is joined when it does]"),
        }
        #[cfg(test)]
        {
            self.join_paused.store(true, Ordering::Relaxed);
            let since = Instant::now();
            loop {
                let pause = *lock(&self.join_pause);
                if since.elapsed() >= pause {
                    break;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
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
            self.learn(id, std::slice::from_ref(&target), epoch, How::Reached);
            // Kept at once: a member is saved once it answered a poll, which a node that
            // restarts within the tick after joining would not have seen (it would come back
            // with the cluster's secret and no member to meet). Until then, as one of before.
            let mut st = lock(&self.st);
            if st.epoch == epoch && !st.met(id) && !st.remembered.iter().any(|m| &m.0 == id) {
                st.remembered.push((id.clone(), vec![target.clone()]));
                self.save(&st);
            }
        }
        if self.log {
            eprintln!("[cluster: joined the cluster of {target}]");
        }
        Ok(json!({"joined": target, "member": found}))
    }

    /// Dials `addr` (a member's HTTP or cluster `HOST:PORT`) with the secret this node holds: for
    /// a member of this node's cluster that the others do not lead to (another network). The
    /// member that answers is noted at that address, which is then kept, tried and measured as
    /// any other of its addresses. Nothing changes when the handshake fails.
    pub fn connect(self: &Arc<Self>, addr: &str) -> Result<Value> {
        // (The member's HTTP address is only asked for its cluster port, in plain HTTP; the
        // link itself is the cluster's own TLS.)
        let addr = addr
            .strip_prefix("http://")
            .or_else(|| addr.strip_prefix("https://"))
            .unwrap_or(addr)
            .trim_end_matches('/');
        if addr.is_empty() || !addr.contains(':') {
            bail!("expected HOST:PORT of a member");
        }
        // (Whether the member was known is of before this dial: the handshake tells it this
        // node, which it may then dial and be met by, before the answer below is made.)
        let (ident, epoch, known) = {
            let st = lock(&self.st);
            if !st.enabled || st.listening.is_none() {
                bail!("this server takes no part in a cluster");
            }
            let known: std::collections::HashSet<String> = st
                .members
                .iter()
                .filter(|(_, m)| !m.peer.is_gone())
                .map(|(id, _)| id.clone())
                .collect();
            (st.ident.clone(), st.epoch, known)
        };
        let target = Self::cluster_addr(addr)?;
        let link = match self.dial_addr(&ident, &target, None, "http", &Value::Null, CONNECT) {
            Ok((link, _)) => link,
            Err(e) if e.to_string() == "this node itself" => bail!("{addr} is this node"),
            Err(e) => bail!("{target}: {e}"),
        };
        let id = link.peer.clone();
        // Its name, from what it says of itself (none when it does not say).
        let name = peer::call(
            Wire::Tls(Box::new(link)),
            "GET",
            "/v1/cluster",
            &[],
            Duration::from_secs(5),
            4 << 20,
        )
        .ok()
        .filter(|r| r.0 == 200)
        .and_then(|r| serde_json::from_slice::<Value>(&r.1).ok())
        .and_then(|v| v.pointer("/node/name").and_then(Value::as_str).map(str::to_string));
        let known = known.contains(&id);
        self.learn(&id, std::slice::from_ref(&target), epoch, How::Reached);
        if self.log {
            eprintln!("[cluster: connected to member {} at {target}]", &id[..id.len().min(8)]);
        }
        Ok(json!({"connected": target, "member": {"id": id, "name": name, "known": known}}))
    }

    /// Forgets the cluster this node was in: its members, and the connections made in it.
    fn clear(st: &mut Inner) {
        st.epoch += 1;
        for (_, m) in std::mem::take(&mut st.members) {
            m.peer.set_gone(true);
        }
        for (_, t) in st.accepted.drain() {
            t.cut();
        }
        st.seeds.clear();
        st.remembered.clear();
        st.moved = false;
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
    fn disk(&self, api: &Api) -> Arc<Value> {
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
            // Components are neither runnable models nor interrupted downloads.
            if e.component.is_some() {
                continue;
            }
            // A folder no loader can open yet: an interrupted download, which one to this
            // member would resume.
            let checkpoints = e.checkpoints();
            if !e.usable || checkpoints.is_empty() {
                partial.push(json!({"name": e.name, "bytes": e.bytes}));
                continue;
            }
            // (The kind, for the other members' pickers: a look at its configuration.)
            let mut model = json!({"name":e.name, "audio_out":null, "world_mode":null, "video_pipeline":null});
            let Some(kind) = super::capabilities::describe_cache(&mut model, &e) else {
                continue;
            };
            // (Its architecture, for the placement: which GPU backends decode it,
            // [`crate::advisor::family_decodes`].)
            let arch = (kind == super::Kind::Chat).then(|| arch_of(&e)).flatten();
            // (What a token reads layer by layer, of a model whose layers do not each run once,
            // GLM-5.4: [`place::layer_work_json`].)
            let work = arch
                .as_deref()
                .filter(|a| crate::glm5::is_model_type(a))
                .and_then(|_| place::layer_work_cached(&e.path))
                .map(|c| place::layer_work_json(&c));
            model["arch"] = json!(arch);
            if let Some(w) = work {
                model["layer_work"] = w;
            }
            for (spec, bytes) in checkpoints {
                let mut row = model.clone();
                row["model"] = json!(spec);
                row["bytes"] = json!(bytes);
                out.push(row);
            }
        }
        out.truncate(512);
        partial.truncate(64);
        *lock(&self.partial) = Value::Array(partial);
        let v = Arc::new(Value::Array(out));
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
        self.disk_gen.fetch_add(1, Ordering::Relaxed);
        self.stir();
    }

    /// Local request planning needs the same hardware, load, links and memory estimates
    /// as other members. Keep these fields in one place. Only an actual announcement
    /// advances the push sequence or collects addresses, downloads and transfer state.
    fn placement_fields(&self, api: &Api, node: &mut Value) {
        let (backend, gpu) = self.backend();
        let dm = crate::gpu::active().and_then(|b| b.device_memory());
        let plat = self.platform();
        let total = crate::platform::total_memory();
        let available = crate::platform::available_memory();
        node["version"] = json!(self.version);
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
            // For the placement: the GPU's memory bandwidth, GB/s (this member's table's figure
            // for its device: [`crate::advisor::GPU_BANDWIDTH`]).
            "bandwidth_gbps": gpu.and_then(|g| crate::advisor::gpu_bandwidth(&g.name)),
            // And as this member measured it, once (null until then; an older member does not
            // say): the placement takes it before the table's.
            "measured_gbps": gpu.and(place::gpu_gbps()),
        });
        if let Some(m) = node.get_mut("memory").and_then(Value::as_object_mut) {
            m.insert("total".into(), json!(total));
            m.insert("available".into(), json!(available.filter(|a| Some(*a) != total)));
            m.insert("tails".into(), json!(self.auto.tail_bytes()));
        }
        node["load"] = self.auto.load_json(api);
        // For the placement ([`place`]): what this machine measured of itself, and its links.
        node["speed"] = place::speed_json();
        node["links"] = self
            .links()
            .iter()
            .map(|(id, l)| json!({"id": id, "rtt_us": l.rtt_us, "bytes_per_sec": l.bps, "reverse": l.reverse}))
            .collect();
        let space = crate::model_cache::disk_space(api.models.cache_dir());
        node["cache"] = json!({"free": space.map(|d| d.0), "total": space.map(|d| d.1)});
    }

    /// Include the cache rows for either spelling, in listing order (see [`place::arch_in`]).
    pub(super) fn placement(&self, api: &Api, node: &mut Value, id: &str, source: &str) {
        self.placement_fields(api, node);
        node["node"] = json!({"name":self.name, "draining":self.auto.draining()});
        node["disk"] = self
            .disk(api)
            .as_array()
            .into_iter()
            .flatten()
            .filter(|row| matches!(row.get("model").and_then(Value::as_str), Some(m) if m == id || m == source))
            .cloned()
            .collect();
    }

    /// What this node adds to `GET /v1/cluster` for the other members: who it is, its device,
    /// its load, the models on its disk.
    pub fn advert(&self, api: &Api, node: &mut Value) {
        self.placement_fields(api, node);
        let (id, port, addrs) = {
            let st = lock(&self.st);
            (
                st.ident.node_id.clone(),
                st.listening.as_ref().map(|l| l.addr.port()),
                self.my_addrs(&st),
            )
        };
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
        // For the members that tell one another of their changes: this one does, whether
        // something is in motion here, and which of its states this is.
        if self.pushes() {
            node["node"]["push"] = json!(true);
            node["node"]["moving"] = json!(self.busy(api));
            node["node"]["seq"] = json!([self.born, self.seq.fetch_add(1, Ordering::Relaxed)]);
        }
        node["disk"] = (*self.disk(api)).clone();
        node["partial"] = lock(&self.partial).clone();
        node["downloads"] = json!(super::web::downloads_brief(api));
        node["tails"] = self.auto.tails_json();
        // (The models loaded here as copies another member asked for: [`auto::replicas`].)
        node["copies"] = self.auto.copies_json();
        // (The models being moved from here to a member much faster for them: [`auto::migrate`].)
        node["moving"] = self.auto.moving_json();
        // (The certificate of its HTTPS port: a member's word for it comes over the cluster's
        // own authenticated link.)
        node["tls"] = json!(api.tls().map(|t| t.brief()));
    }

    /// The cluster as `GET /v1/cluster` shows it to clients and the GUI: this node and every
    /// member with its state, its links and what it advertises, and the totals.
    pub fn view(&self, api: &Api, me: &Value) -> Value {
        struct Row {
            id: String,
            state: &'static str,
            error: Option<String>,
            raw: Option<Arc<Value>>,
            links: Vec<Value>,
            reverse: Value,
            seen: Option<u64>,
            every: Option<Duration>,
            forwarded: u64,
            inflight: usize,
            suspect: Value,
        }
        let (enabled, listen, my_id, mut rows, seeds) = {
            let st = lock(&self.st);
            let rows: Vec<Row> = st
                .members
                .iter()
                .filter(|(_, m)| !m.peer.is_gone())
                .map(|(id, m)| {
                    let best = m.best().map(|(a, _)| a.cloned());
                    let park = self.timing.park;
                    let raw = m.peer.snapshot();
                    let draining = raw.as_ref().and_then(|r| r.pointer("/node/draining")).and_then(Value::as_bool) == Some(true);
                    let upgrading =
                        raw.as_ref().and_then(|r| r.pointer("/node/upgrade/state")).and_then(Value::as_str) == Some("upgrading");
                    let state = match (&m.incompatible, m.peer.is_up()) {
                        (Some(_), _) => "incompatible",
                        (None, true) if upgrading => "upgrading",
                        (None, true) if draining => "draining",
                        (None, true) => "up",
                        // Alive (it connects to this node, which is proof of it), but no link
                        // to it: not a member that is down.
                        (None, false) if !m.direct() && m.contact.elapsed() < self.timing.gone.max(self.timing.idle * 2) => "unreachable",
                        (None, false) => "down",
                    };
                    let error = match state {
                        "unreachable" if self.protocol.1.min(m.proto.unwrap_or(1)) >= PROTOCOL_REVERSE => Some(
                            "it connects to this member, but none of its addresses answers from here: waiting for it to open reverse links"
                                .to_string(),
                        ),
                        "unreachable" => Some(format!(
                            "it connects to this member, but none of its addresses answers from here, and members of cluster protocol {} do not open reverse links: update the older one, or make one of its addresses reachable",
                            self.protocol.1.min(m.proto.unwrap_or(1))
                        )),
                        _ => m.incompatible.clone().or_else(|| m.peer.error()),
                    };
                    let (forwarded, inflight) = m.peer.counters();
                    let mut links: Vec<Value> = m
                        .addrs
                        .iter()
                        .map(|(a, s)| s.json(a, best.as_ref().and_then(|b| b.as_deref()) == Some(a.as_str())))
                        .collect();
                    // The reverse path, while the member keeps links here: measured as an
                    // address is, and in use when no address works.
                    if m.rev.live(park) {
                        let mut l = m.rev.path.json("reverse", best == Some(None));
                        l["reverse"] = json!(true);
                        l["parked"] = json!(m.rev.parked.len());
                        links.push(l);
                    }
                    Row {
                        id: id.clone(),
                        state,
                        error,
                        raw,
                        links,
                        reverse: json!({
                            "parked": m.rev.parked.len(),
                            "kept": m.rev.slots,
                            "asked": m.rev.wanted.is_some(),
                        }),
                        seen: m.peer.seen_secs(),
                        every: Some(m.peer.beat().0),
                        forwarded,
                        inflight,
                        suspect: m.peer.suspect_json(),
                    }
                })
                .collect();
            let seeds: Vec<Value> = st
                .seeds
                .iter()
                .map(|(a, s)| {
                    // (A member of before the last start, looked for at the addresses kept of it.)
                    let id = st.remembered.iter().find(|m| m.1.contains(a)).map(|m| &m.0);
                    json!({"addr": a, "ok": s.ok, "error": s.error, "id": id})
                })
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
                raw: None, // The first row borrows `me` directly.
                links: Vec::new(),
                reverse: Value::Null,
                seen: Some(0),
                every: None,
                forwarded: 0,
                inflight: 0,
                // (Of this member: the models whose requests made no progress here.)
                suspect: match api.peers.suspects_here_json() {
                    Value::Object(o) if o.is_empty() => Value::Null,
                    o => json!({"models": o}),
                },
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
            let raw = if n == 0 { Some(me) } else { r.raw.as_deref() };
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
                "poll_ms": r.every.map(|d| d.as_millis() as u64),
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
                    "vram": m.get("vram"),
                    "requests": m.get("requests"),
                    "parallel": m.get("parallel"),
                    "queued": m.get("queued"),
                    "replica": raw.and_then(|r| r.get("copies")).and_then(Value::as_array)
                        .is_some_and(|copies| copies.contains(&m["id"])),
                    "split": m.get("split"),
                })).collect::<Vec<_>>()),
                "tails": raw.and_then(|v| v.get("tails")),
                "links": r.links,
                "reverse": r.reverse,
                "forwarded": r.forwarded,
                "inflight": r.inflight,
                "suspect": r.suspect,
            }));
        }
        let tally = &api.peers.tally;
        let n = |a: &AtomicU64| a.load(Ordering::Relaxed);
        let (threads, jobs) = self.pool.counts();
        json!({
            "enabled": enabled,
            "listen": listen,
            "id": my_id,
            "protocol": self.protocol.1,
            "dir": self.dir.display().to_string(),
            // Why this server takes no part in the cluster its state directory names.
            "in_use": lock(&self.out).clone(),
            "seeds": seeds,
            "members": members,
            "traffic": {
                "polls": n(&tally.polls),
                "pushes": n(&tally.pushes),
                "on_demand": n(&tally.on_demand),
                "gossip_in": n(&self.gossip_in),
                "poll_threads": n(&tally.workers),
                "work_threads": threads,
                "work_jobs": jobs,
            },
            "totals": {
                "members": {
                    "total": rows.len(),
                    "up": counts.get("up").copied().unwrap_or(0),
                    "down": counts.get("down").copied().unwrap_or(0),
                    "unreachable": counts.get("unreachable").copied().unwrap_or(0),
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

/// `GET /v1/cluster/hello`, answered without a key: the cluster port and whether the HTTP port
/// takes TLS, and nothing else (what a port scan would find). A joining node asks the HTTP
/// address it was given.
pub(crate) fn hello(api: &Api) -> Value {
    let st = lock(&api.cluster.st);
    json!({
        "object": "cluster.hello",
        "cluster_port": st.listening.as_ref().map(|l| l.addr.port()),
        "protocol": api.cluster.protocol.1,
        // The HTTP port also takes TLS: what a client without a scheme for this server asks
        // before it sends anything else ([`peer::connect_as`]).
        "tls": api.tls().is_some_and(|t| t.enabled()),
    })
}

/// The `/v1/cluster/...` endpoints: the members' own (over a cluster link only), and the
/// management ones (the rules of the management API).
pub(crate) fn route(api: &Arc<Api>, req: &ApiRequest, path: &str) -> Option<ApiResult<Output>> {
    let rest = path.strip_prefix("/v1/cluster/")?;
    // (`/v1/cluster/cancel` and the like are the server's own.)
    if !matches!(
        rest,
        "ping" | "gossip" | "bye" | "probe" | "enable" | "join" | "connect" | "leave" | "forget" | "secret"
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
            let b = body()?;
            c.gossip_in.fetch_add(1, Ordering::Relaxed);
            c.merge(&from, &b);
            // The member's own state, when it sends it with its poll: taken as its answer to
            // a poll of it would be.
            if let (true, Some(node)) = (c.pushes(), b.get("node")) {
                let peer = lock(&c.st).members.get(&from).map(|m| m.peer.clone());
                if let Some(p) = peer {
                    p.pushed(node);
                }
            }
            let mut answer = c.gossip_to(&from);
            answer["node"] = peer::node_json(api);
            if c.protocol.1 >= PROTOCOL_REVERSE {
                answer["reverse"] = json!(c.wants_reverse(&from));
            }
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
        // (No secret in the request: the one this server holds is used, and stays here.)
        "connect" if post => {
            manage()?;
            let b = body()?;
            let addr = b
                .get("addr")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| ApiError::bad("addr: needed").param("addr"))?;
            json_ok(c.connect(addr).map_err(err)?)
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
        "ping" | "gossip" | "bye" | "probe" | "enable" | "join" | "connect" | "leave" | "forget" | "secret" => {
            Err(ApiError::new(405, format!("{} is not allowed on {path}", req.method)))
        }
        _ => Err(ApiError::new(404, format!("unknown endpoint {}", req.path))),
    })())
}

/// A request to a running server's `/v1/cluster/...` (the `oxinfer cluster` command): the
/// status and the JSON answered. `server`: `[http://|https://]HOST:PORT[,fingerprint=SHA256]`
/// of its HTTP listener ([`super::tls_client::Target`]): plain HTTP to this machine and its
/// local networks, HTTPS to any other, with the certificate verified, pinned or trusted on
/// first use.
pub fn control(server: &str, api_key: Option<&str>, method: &str, path: &str, body: Option<&Value>) -> Result<(u16, Value)> {
    let target = super::tls_client::Target::parse_spec(server)?;
    let server = target.addr.as_str();
    let w = peer::connect_target(&target, &super::tls_client::Known::default_store())
        .with_context(|| format!("cannot reach the server at {server}"))?;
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

/// A cache entry's `model_type` (its `config.json`, or its first GGUF file's header).
fn arch_of(e: &crate::model_cache::Entry) -> Option<String> {
    let path = match e.ggufs.first() {
        Some(g) if !e.path.join("config.json").is_file() => e.path.join(g),
        _ => e.path.clone(),
    };
    crate::config::model_type(&path).ok()
}
