//! [`Api`] over HTTP and HTTPS with [httpsd](https://crates.io/crates/httpsd)'s protocol engine:
//! streamed responses (server-sent events, raw audio) are written from their own thread, a
//! client that goes away stops the generation, and CORS headers are added when
//! [`super::ServerOptions::cors`] is set.
//!
//! The listeners are this module's own: every one of them ([`super::ServerOptions::listen`]
//! and [`super::ServerOptions::listen_more`]) takes plain HTTP and TLS on the same port. The
//! first byte of a connection tells which: a TLS handshake record starts with `0x16`, which no
//! HTTP request does. A TLS connection gets the certificate [`super::tls`] chooses for the name
//! it asks for; a plain one is served as before when its client is local, and sent to
//! `https://` otherwise (`super::tls::Tls::plain_http`).

use super::tls::{self, Bound, PlainRequest, Tls, Verdict};
use super::{Api, ApiError, ApiRequest, Output};
use anyhow::{Context, Result, anyhow, bail};
use httpsd::session::{Session, SessionConfig};
use httpsd::{Body, Request, Response, StatusCode};
use std::io::{ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, SyncSender};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// A read or a write that makes no progress for this long ends its connection (httpsd's own
/// bound for its blocking listeners): an idle keep-alive connection, and a connection that
/// never sends its first byte, hold a worker no longer than this.
const IO_TIMEOUT: Duration = Duration::from_secs(30);
/// The fewest bytes a client must send within each [`IO_TIMEOUT`] (a byte now and then does not
/// keep a connection).
const MIN_PROGRESS: usize = 256;
/// The longest a TLS client may take to send its whole first message, and the most it may be.
const HELLO_DEADLINE: Duration = Duration::from_secs(10);
const MAX_HELLO: usize = 16 << 10;
/// How often an idle listener looks whether the server is stopping (see [`await_connection`]).
const ACCEPT_POLL: Duration = Duration::from_millis(25);
/// While a body streams: how long the producer is waited for before the socket is looked at,
/// and how long that look may take.
const STREAM_INPUT_POLL: Duration = Duration::from_millis(50);
const STREAM_READ_PROBE: Duration = Duration::from_millis(1);
/// How often the self-signed certificate is checked against the machine's addresses.
const REFRESH: Duration = Duration::from_secs(300);

/// A running server ([`start`]).
pub struct Running {
    addr: SocketAddr,
    listeners: Vec<Bound>,
    tls: Arc<Tls>,
    shutdown: Arc<AtomicBool>,
    threads: Vec<std::thread::JoinHandle<()>>,
    /// The API's writes after its responses, waited for once the threads have ended.
    writes: Arc<super::Writes>,
}

impl Running {
    /// The address the first listener is bound to (with the port chosen when the configured
    /// one was 0).
    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    /// The addresses of all the listeners, the first one first.
    pub fn addrs(&self) -> Vec<SocketAddr> {
        self.listeners.iter().map(|l| l.addr).collect()
    }

    /// `http://ADDR` of the first listener (`https://ADDR` is served on the same port:
    /// [`Running::https_url`]).
    pub fn url(&self) -> String {
        format!("http://{}", self.addr)
    }

    /// `https://ADDR` of the first listener (None when TLS is off).
    pub fn https_url(&self) -> Option<String> {
        self.tls.enabled().then(|| format!("https://{}", self.addr))
    }

    /// The listeners' TLS: the certificate, its fingerprint.
    pub fn tls(&self) -> &Arc<Tls> {
        &self.tls
    }

    /// Blocks until the server stops ([`Running::stop`] from another handle) and the writes
    /// its requests left to do in the background (their prompt-cache snapshots) are done.
    pub fn wait(mut self) -> Result<()> {
        let mut panicked = false;
        for t in self.threads.drain(..) {
            panicked |= t.join().is_err();
        }
        self.writes.wait();
        if panicked {
            bail!("a server thread panicked");
        }
        Ok(())
    }

    /// Whether the server has stopped ([`Running::stop`], or the idle shutdown of
    /// [`super::ServerOptions::idle_shutdown`]); [`Running::wait`] then returns at once.
    pub fn is_stopped(&self) -> bool {
        self.threads.iter().all(|t| t.is_finished())
    }

    /// Stops accepting connections, lets the requests in flight finish, waits for the writes
    /// they left to do in the background (their prompt-cache snapshots) and returns.
    pub fn stop(self) -> Result<()> {
        self.shutdown.store(true, Ordering::SeqCst);
        self.wait()
    }
}

/// While connections wait for a worker, one that sends nothing is looked at this often, and
/// closed when it has sent nothing for [`BUSY_GRACE`] (it is between two requests, or has not
/// sent its first) or for [`BUSY_STALL`] (it stopped in the middle of one).
const BUSY_POLL: Duration = Duration::from_millis(100);
const BUSY_GRACE: Duration = Duration::from_secs(1);
const BUSY_STALL: Duration = Duration::from_secs(5);

thread_local! {
    /// The requests this thread's connections handed to the handler (it runs on the thread
    /// that feeds the session): how [`serve`] knows that a whole request was just answered.
    static ANSWERED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// How often a handler that waits looks whether its client is still there ([`client_left`]).
const CLIENT_LOOK: Duration = Duration::from_millis(250);

thread_local! {
    /// The socket of the connection this thread serves, for as long as it does ([`serve`]), and
    /// when a handler last looked at it ([`client_left`]).
    static CLIENT: std::cell::Cell<(*const TcpStream, Option<Instant>)> = const { std::cell::Cell::new((std::ptr::null(), None)) };
}

/// [`CLIENT`] is this thread's connection until dropped.
struct Serving;

impl Serving {
    fn of(stream: &TcpStream) -> Serving {
        CLIENT.with(|c| c.set((std::ptr::from_ref(stream), None)));
        Serving
    }
}

impl Drop for Serving {
    fn drop(&mut self) {
        CLIENT.with(|c| c.set((std::ptr::null(), None)));
    }
}

/// Whether the client whose request this thread is answering has gone away: it closed its
/// connection, or the connection was reset. For a handler that waits long for something it
/// can give up (a request sent on to a peer, whose answer is not streamed): while a handler
/// runs nothing reads the connection, and a client that left was found out when the answer
/// was written to it. Looked at once per [`CLIENT_LOOK`] at most (false in between), and false
/// on a thread that serves no connection (a member's request, a streamed body's producer).
///
/// A look is a peek of one byte that waits [`STREAM_READ_PROBE`]: nothing is taken from the
/// connection, so nothing can be lost by it on any system. A client is gone when the peek
/// reads the end of the connection, as [`serve`] has it for a streamed response. Not seen: a
/// client that sent something more before it closed (the next request already; over TLS, the
/// alert that says it closes), whose bytes are what the peek finds.
pub(crate) fn client_left() -> bool {
    CLIENT.with(|c| {
        let (stream, looked) = c.get();
        if stream.is_null() || looked.is_some_and(|t| t.elapsed() < CLIENT_LOOK) {
            return false;
        }
        c.set((stream, Some(Instant::now())));
        // SAFETY: `serve` set the pointer, on this thread, from the shared borrow of the socket
        // it holds until it returns, and its `Serving` clears it before that borrow ends.
        let stream = unsafe { &*stream };
        let Ok(before) = stream.read_timeout() else { return false };
        if stream.set_read_timeout(Some(STREAM_READ_PROBE)).is_err() {
            return false;
        }
        let peeked = super::socket::receive(stream, || stream.peek(&mut [0u8; 1]));
        let _ = stream.set_read_timeout(before);
        match peeked {
            Ok(n) => n == 0,
            Err(e) => !matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted),
        }
    })
}

thread_local! {
    /// The body this thread produces, for as long as it does ([`streamed`]).
    static STREAM: std::cell::RefCell<Option<std::sync::Weak<httpsd::BodySender>>> = const { std::cell::RefCell::new(None) };
}

/// A look at whether the client of this thread's request is still there, for a request that
/// runs long and may write nothing to it for a while ([`super::activity::Task::watch_client`]):
/// on the thread that produces a streamed body, whether the connection still takes it (its
/// own thread reads the connection, and drops the body when the client closes it); on the
/// thread that serves the connection, a look at the socket itself (a peek that waits for
/// nothing, on a copy of the socket: it may be asked from another thread). None on a thread
/// that serves no client.
///
/// Not seen on the socket, as by [`client_left`]: a client that sent something more before it
/// closed (over TLS, the alert that says it closes).
///
/// On Windows only the streamed body is watched: a copy of the socket there (a second handle
/// held by the request's task) made the server's answers end with a reset the clients saw
/// (os error 10054, `tests/cluster.rs` on the Windows CI job), so an answer that is not
/// streamed is found out at its write, as before.
pub(crate) fn client_probe() -> Option<super::activity::ClientProbe> {
    if let Some(tx) = STREAM.with(|s| s.borrow().clone()) {
        return Some(Box::new(move || tx.upgrade().is_none_or(|tx| !tx.is_closed())));
    }
    #[cfg(windows)]
    return None;
    #[cfg(not(windows))]
    {
        let stream = CLIENT.with(|c| c.get().0);
        if stream.is_null() {
            return None;
        }
        // SAFETY: as in `client_left`: set by `serve` on this thread, from a borrow it holds
        // until its `Serving` clears the pointer.
        let copy = unsafe { &*stream }.try_clone().ok()?;
        Some(Box::new(move || still_there(&copy)))
    }
}

/// Whether the peer of `tcp` has not closed it: a peek that waits for nothing (bytes waiting,
/// or none yet, say it is there; the end of the connection or an error, that it is not).
#[cfg(unix)]
fn still_there(tcp: &TcpStream) -> bool {
    use std::os::fd::AsRawFd;
    let mut byte = 0u8;
    // SAFETY: one writable byte; the socket is borrowed for the whole call.
    let n = unsafe { libc::recv(tcp.as_raw_fd(), (&raw mut byte).cast(), 1, libc::MSG_PEEK | libc::MSG_DONTWAIT) };
    match n {
        0 => false,
        n if n > 0 => true,
        _ => matches!(
            std::io::Error::last_os_error().kind(),
            ErrorKind::WouldBlock | ErrorKind::Interrupted
        ),
    }
}

/// [`still_there`] elsewhere: a peek that waits [`STREAM_READ_PROBE`] (the socket's timeout
/// is set back after it).
#[cfg(not(any(unix, windows)))]
fn still_there(tcp: &TcpStream) -> bool {
    let Ok(before) = tcp.read_timeout() else { return true };
    if tcp.set_read_timeout(Some(STREAM_READ_PROBE)).is_err() {
        return true;
    }
    let peeked = tcp.peek(&mut [0u8; 1]);
    let _ = tcp.set_read_timeout(before);
    match peeked {
        Ok(n) => n > 0,
        Err(e) => matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted),
    }
}

fn answered() -> u64 {
    ANSWERED.with(std::cell::Cell::get)
}

/// What the workers share.
struct Shared {
    tls: Arc<Tls>,
    cfg: SessionConfig,
    /// The connections accepted that wait for a worker. A worker serves one connection at a
    /// time, to its end: while some wait, a connection that is between two requests (or has
    /// not sent its first) is closed instead of being waited on. Otherwise as many clients
    /// that keep their connection open (a GUI that polls, an SDK's pool) as there are workers
    /// hold the server: every later connection waits in the queue, unanswered and, each being
    /// a descriptor, until none is left.
    waiting: Arc<AtomicUsize>,
    /// The server is stopping ([`Running::stop`], the idle shutdown): the requests under way
    /// are answered, and a connection that is between two requests is closed as when others
    /// wait for its worker. Otherwise a client that keeps its connection open (a browser, an
    /// SDK's pool) held its worker, and the server that waits for its workers, for what was
    /// left of [`IO_TIMEOUT`]: up to 30 s.
    stopping: Arc<AtomicBool>,
}

impl Shared {
    fn new(tls: Arc<Tls>, mut cfg: SessionConfig) -> Shared {
        let handler = cfg.handler.clone();
        cfg.handler = Arc::new(move |req: &Request| {
            ANSWERED.with(|n| n.set(n.get().wrapping_add(1)));
            handler.handle(req)
        });
        Shared {
            tls,
            cfg,
            waiting: Arc::default(),
            stopping: Arc::default(),
        }
    }

    /// Whether other connections wait for a worker, or the server is stopping: a connection
    /// that asks nothing is not waited on.
    fn busy(&self) -> bool {
        self.waiting.load(Ordering::Relaxed) > 0 || self.stopping.load(Ordering::Relaxed)
    }
}

/// How many accepted connections may wait for a worker: each holds a descriptor, so never more
/// than a quarter of those the process may have.
fn queue_len(workers: usize) -> usize {
    let n = workers.saturating_mul(64).clamp(256, 4096);
    match super::fdlimit::limits() {
        Some((soft, _)) => n.min((soft / 4).clamp(16, 4096) as usize),
        None => n,
    }
}

/// Starts serving `api` on [`super::ServerOptions::listen`] and
/// [`super::ServerOptions::listen_more`] in background threads: HTTP and HTTPS on each port.
pub fn start(api: Arc<Api>) -> Result<Running> {
    // (A connection is a descriptor: as many as the system lets this process have.)
    super::fdlimit::raise_for_server();
    let o = api.options().clone();
    let mut specs = vec![tls::ListenSpec {
        addr: o.listen.clone(),
        public: o.listen_public,
    }];
    specs.extend(o.listen_more.iter().cloned());
    let mut sockets = Vec::new();
    let mut listeners = Vec::new();
    for spec in &specs {
        let addr: SocketAddr = std::net::ToSocketAddrs::to_socket_addrs(&spec.addr)
            .with_context(|| format!("listen address {:?}", spec.addr))?
            .next()
            .with_context(|| format!("listen address {:?} resolves to nothing", spec.addr))?;
        let l = TcpListener::bind(addr).map_err(|e| anyhow!("bind {addr}: {e}"))?;
        // (The port chosen when it was 0.)
        let addr = l.local_addr().map_err(|e| anyhow!("bind {addr}: {e}"))?;
        l.set_nonblocking(true)?;
        listeners.push(Bound {
            addr,
            public: spec.public.unwrap_or(addr.port()),
        });
        sockets.push(l);
    }
    let tls = Tls::new(&o, listeners.clone())?;
    api.set_tls(&tls);
    let (handler_api, handler_tls) = (api.clone(), tls.clone());
    let mut cfg = SessionConfig::new(Arc::new(move |req: &Request| handle(&handler_api, &handler_tls, req)));
    cfg.limits.max_body_bytes = o.listener_body();
    cfg.server_name = Some(format!("oxinfer/{}", env!("CARGO_PKG_VERSION")));
    let shutdown = Arc::new(AtomicBool::new(false));
    let shared = Arc::new(Shared {
        stopping: shutdown.clone(),
        ..Shared::new(tls.clone(), cfg)
    });
    let workers = o.workers.max(2);
    // Accepted connections that wait for a worker: bounded, since each holds a descriptor.
    let (tx, rx) = std::sync::mpsc::sync_channel::<TcpStream>(queue_len(workers));
    let rx = Arc::new(Mutex::new(rx));
    let mut pool = Vec::new();
    for i in 0..workers {
        let (rx, shared) = (rx.clone(), shared.clone());
        pool.push(
            std::thread::Builder::new()
                .name(format!("oxinfer-http-{i}"))
                .spawn(move || worker(rx, shared))?,
        );
    }
    let mut accepting = Vec::new();
    for l in sockets {
        let (tx, shutdown, waiting) = (tx.clone(), shutdown.clone(), shared.waiting.clone());
        accepting.push(
            std::thread::Builder::new()
                .name("oxinfer-http".into())
                .spawn(move || accept(l, tx, waiting, shutdown))?,
        );
    }
    drop(tx);
    // One thread to wait for: the listeners stop first, then the workers finish what they have
    // (their queue closes with the last listener).
    let ender = std::thread::Builder::new().name("oxinfer-http-end".into()).spawn(move || {
        let mut panicked = false;
        for t in accepting.into_iter().chain(pool) {
            panicked |= t.join().is_err();
        }
        if panicked {
            panic!("a listener or a worker panicked");
        }
    })?;
    upkeep(&api, &tls, &shutdown);
    idle_shutdown(&api, &shutdown);
    Ok(Running {
        addr: listeners[0].addr,
        listeners,
        tls,
        shutdown,
        threads: vec![ender],
        writes: api.writes().clone(),
    })
}

/// [`super::ServerOptions::idle_shutdown`]: polled every second, from the start; the listeners
/// stop once the API has been idle that long ([`Api::active`]).
fn idle_shutdown(api: &Arc<Api>, shutdown: &Arc<AtomicBool>) {
    let Some(after) = api.options().idle_shutdown else { return };
    let (weak, stop, log) = (Arc::downgrade(api), shutdown.clone(), api.options().log);
    let _ = std::thread::Builder::new().name("oxinfer-idle".into()).spawn(move || {
        let mut since = std::time::Instant::now();
        loop {
            std::thread::sleep(Duration::from_secs(1));
            let Some(api) = weak.upgrade() else { break };
            if stop.load(Ordering::SeqCst) {
                break;
            }
            if api.active() {
                since = std::time::Instant::now();
            } else if since.elapsed() >= after {
                if log {
                    let s = after.as_secs_f64();
                    let t = if s < 120.0 {
                        format!("{s:.0} s")
                    } else {
                        format!("{:.0} min", s / 60.0)
                    };
                    eprintln!("[idle for {t}: shutting down]");
                }
                stop.store(true, Ordering::SeqCst);
                break;
            }
        }
    });
}

/// The background work of the listeners' TLS: the self-signed certificate follows the machine's
/// addresses, and a certificate is asked of a public authority when a listener serves public
/// port 443 or 80 ([`super::acme`]).
fn upkeep(api: &Arc<Api>, tls: &Arc<Tls>, shutdown: &Arc<AtomicBool>) {
    if !tls.enabled() {
        return;
    }
    let (weak_api, weak_tls, stop) = (Arc::downgrade(api), Arc::downgrade(tls), shutdown.clone());
    let _ = std::thread::Builder::new().name("oxinfer-tls".into()).spawn(move || {
        let mut since = Instant::now();
        loop {
            std::thread::sleep(Duration::from_millis(500));
            if stop.load(Ordering::Relaxed) {
                break;
            }
            if since.elapsed() < REFRESH {
                continue;
            }
            since = Instant::now();
            let (Some(api), Some(tls)) = (weak_api.upgrade(), weak_tls.upgrade()) else {
                break;
            };
            tls.set_observed(api.cluster.observed_addrs());
            if let Err(e) = tls.refresh() {
                eprintln!("[TLS: the self-signed certificate could not be made again: {e:#}]");
            }
        }
    });
    #[cfg(feature = "hf")]
    super::acme::spawn(api, tls, shutdown);
}

/// How long a listener waits after an accept that failed, at first and at most.
const ACCEPT_BACKOFF: (Duration, Duration) = (Duration::from_millis(50), Duration::from_secs(1));

fn accept(listener: TcpListener, tx: SyncSender<TcpStream>, waiting: Arc<AtomicUsize>, shutdown: Arc<AtomicBool>) {
    let mut last_error = None::<Instant>;
    let mut backoff = ACCEPT_BACKOFF.0;
    // A descriptor kept in reserve for the day none is left ([`shed`]).
    let mut spare = listener.try_clone().ok();
    let mut last_accept = None::<Instant>;
    while !shutdown.load(Ordering::Relaxed) {
        match listener.accept() {
            Ok((stream, _)) => {
                backoff = ACCEPT_BACKOFF.0;
                last_accept = Some(Instant::now());
                // (Winsock hands the listener's non-blocking flag to the accepted socket.)
                let _ = stream.set_nonblocking(false);
                // (Counted before it is queued: the workers see it wait from now.)
                waiting.fetch_add(1, Ordering::Relaxed);
                if tx.send(stream).is_err() {
                    waiting.fetch_sub(1, Ordering::Relaxed);
                    break;
                }
            }
            Err(e) if e.kind() == ErrorKind::WouldBlock => await_connection(&listener, &mut last_accept),
            Err(e) => {
                // (Out of descriptors, for one: the listener stays readable. Not a line per try.)
                if last_error.is_none_or(|t| t.elapsed() > Duration::from_secs(5)) {
                    eprintln!("[HTTP: accept: {e}]");
                    last_error = Some(Instant::now());
                }
                if super::fdlimit::exhausted(&e) {
                    shed(&listener, &mut spare);
                }
                // Not a busy loop: each failure in a row waits twice as long, up to a second.
                std::thread::sleep(backoff);
                backoff = (backoff * 2).min(ACCEPT_BACKOFF.1);
            }
        }
    }
}

/// Nothing to accept: waits for a connection, for [`ACCEPT_POLL`] at most (the listener then
/// looks whether the server is stopping). The wait ends as soon as a connection comes: a
/// plain sleep of that length kept every new connection waiting 12 ms on average before it
/// was accepted, as long as a short reply's first token takes.
#[cfg(unix)]
fn await_connection(listener: &TcpListener, _last: &mut Option<Instant>) {
    use std::os::fd::AsRawFd;
    let mut fd = libc::pollfd {
        fd: listener.as_raw_fd(),
        events: libc::POLLIN,
        revents: 0,
    };
    // SAFETY: one `pollfd`, of a descriptor this thread owns for the call.
    let n = unsafe { libc::poll(&mut fd, 1, ACCEPT_POLL.as_millis() as libc::c_int) };
    // (An error other than a signal: not a busy loop.)
    if n < 0 && std::io::Error::last_os_error().kind() != ErrorKind::Interrupted {
        std::thread::sleep(ACCEPT_POLL);
    }
}

/// Without `poll(2)`: looked at every millisecond for [`ACCEPT_BUSY`] after a connection came
/// (a server in use takes the next one at once), every [`ACCEPT_POLL`] once it is idle.
#[cfg(not(unix))]
fn await_connection(_listener: &TcpListener, last: &mut Option<Instant>) {
    const ACCEPT_BUSY: Duration = Duration::from_secs(10);
    let busy = last.is_some_and(|t| t.elapsed() < ACCEPT_BUSY);
    std::thread::sleep(if busy { Duration::from_millis(1) } else { ACCEPT_POLL });
}

/// No descriptor is left: the clients that wait are told so, by closing their connections,
/// instead of being left to wait for a server that cannot take them. The descriptor kept in
/// reserve is given up for the time it takes to accept and close them, then taken again.
fn shed(listener: &TcpListener, spare: &mut Option<TcpListener>) {
    if spare.take().is_none() {
        // (No reserve: it could not be taken back last time.)
        *spare = listener.try_clone().ok();
        return;
    }
    for _ in 0..64 {
        match listener.accept() {
            Ok(stream) => drop(stream),
            Err(_) => break,
        }
    }
    *spare = listener.try_clone().ok();
}

fn worker(rx: Arc<Mutex<Receiver<TcpStream>>>, shared: Arc<Shared>) {
    loop {
        let next = match rx.lock() {
            Ok(g) => g.recv(),
            Err(_) => return,
        };
        let Ok(stream) = next else { return };
        shared.waiting.fetch_sub(1, Ordering::Relaxed);
        // A panic while serving one client does not take the worker with it.
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| connection(stream, &shared, IO_TIMEOUT))).is_err() {
            eprintln!("[HTTP: a worker recovered from a panic while serving a connection]");
        }
    }
}

/// Serves one connection: TLS when its first byte is a handshake record's, plain HTTP
/// otherwise. `idle`: how long it may stay without sending ([`IO_TIMEOUT`]).
fn connection(mut stream: TcpStream, shared: &Shared, idle: Duration) -> std::io::Result<()> {
    stream.set_nodelay(true).ok();
    let _ = stream.set_read_timeout(Some(idle));
    let _ = stream.set_write_timeout(Some(IO_TIMEOUT));
    if !shared.tls.enabled() {
        return serve(&mut stream, &mut Session::plain(shared.cfg.clone()), &[], idle, shared);
    }
    // The first bytes, read (not peeked: every platform's sockets can) and handed on. A
    // connection that sends none within the idle time ends here.
    let mut first = vec![0u8; MAX_HELLO];
    let n = read_idle(&stream, shared, &mut first, idle, BUSY_GRACE)?;
    if n == 0 {
        return Ok(());
    }
    first.truncate(n);
    if first[0] != 0x16 {
        return serve(&mut stream, &mut Session::plain(shared.cfg.clone()), &first, idle, shared);
    }
    // TLS: the whole first message, to know the name asked for before a certificate is shown.
    let deadline = Instant::now() + HELLO_DEADLINE.min(idle);
    let hello = loop {
        match purecrypto::tls::peek_client_hello(&first) {
            Ok(Some(h)) => break h,
            Ok(None) => {}
            // (Not a ClientHello after all: nothing to answer.)
            Err(_) => return Ok(()),
        }
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() || first.len() >= MAX_HELLO {
            return Ok(());
        }
        let _ = stream.set_read_timeout(Some(left));
        let mut buf = [0u8; 4096];
        let n = stream.read(&mut buf)?;
        if n == 0 {
            return Ok(());
        }
        first.extend_from_slice(&buf[..n]);
    };
    let _ = stream.set_read_timeout(Some(idle));
    let sni = hello.server_name.as_deref();
    // A certificate authority checking that this server holds the name (TLS-ALPN-01).
    if hello.alpn_protocols.iter().any(|p| p == b"acme-tls/1") {
        return match shared.tls.alpn01(sni) {
            Some(config) => challenge(&mut stream, &config, &first),
            None => Ok(()),
        };
    }
    let (identity, trusted) = match shared.tls.choose(sni) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("[TLS: no certificate to serve: {e:#}]");
            return Ok(());
        }
    };
    let mut cfg = shared.cfg.clone();
    // (Only for the name a public authority certified: a browser told to insist on HTTPS for a
    // name whose certificate it does not accept could no longer be let in.)
    cfg.hsts = trusted.then(|| tls::HSTS.to_string());
    let tls_stream = identity.acceptor.accept().map_err(|e| std::io::Error::other(e.to_string()))?;
    serve(&mut stream, &mut Session::tls(cfg, tls_stream), &first, idle, shared)
}

/// The next bytes of a connection, waited for `idle` at most. While other connections wait for
/// a worker ([`Shared::busy`]) it is not waited on beyond `grace`: 0 comes back, as when the
/// client closes, and the connection ends. A client that kept it open for its next request
/// opens another, as it does when a server closes an idle connection, and takes its turn.
fn read_idle(stream: &TcpStream, shared: &Shared, buf: &mut [u8], idle: Duration, grace: Duration) -> std::io::Result<usize> {
    let began = Instant::now();
    let r = loop {
        let left = idle.saturating_sub(began.elapsed());
        if left.is_zero() {
            break Err(ErrorKind::TimedOut.into());
        }
        stream.set_read_timeout(Some(left.min(BUSY_POLL)))?;
        match super::socket::read(stream, buf) {
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted) => {
                if shared.busy() && began.elapsed() >= grace {
                    break Ok(0);
                }
            }
            r => break r,
        }
    };
    let _ = stream.set_read_timeout(Some(idle));
    r
}

/// The handshake of a TLS-ALPN-01 challenge (RFC 8737): the certificate of `config` is shown
/// for the protocol `acme-tls/1`, and the connection ends.
fn challenge(stream: &mut TcpStream, config: &purecrypto::tls::Config, first: &[u8]) -> std::io::Result<()> {
    use purecrypto::tls::{Connection, Step};
    let err = |e: purecrypto::tls::Error| std::io::Error::other(format!("TLS: {e}"));
    let mut conn = Connection::server(config).map_err(err)?;
    let _ = stream.set_read_timeout(Some(HELLO_DEADLINE));
    let mut pending = first.to_vec();
    let mut buf = [0u8; 4096];
    loop {
        while !pending.is_empty() {
            match conn.feed(&pending).map_err(err)? {
                0 => break,
                k => drop(pending.drain(..k)),
            }
        }
        match conn.drive().map_err(err)? {
            Step::Complete => break,
            Step::WantWrite => stream.write_all(&conn.pop().map_err(err)?)?,
            Step::WantRead => {
                let n = stream.read(&mut buf)?;
                if n == 0 {
                    return Ok(());
                }
                pending.extend_from_slice(&buf[..n]);
            }
            _ => {}
        }
    }
    if conn.close().is_ok()
        && let Ok(out) = conn.pop()
    {
        let _ = stream.write_all(&out);
    }
    Ok(())
}

/// A wake-up a streamed body's producer sets and the connection's loop waits on.
#[derive(Default)]
struct Wake {
    flag: Mutex<bool>,
    cond: Condvar,
}

impl Wake {
    fn notify(&self) {
        *self.flag.lock().unwrap_or_else(|e| e.into_inner()) = true;
        self.cond.notify_one();
    }

    fn wait(&self, timeout: Duration) {
        let mut flag = self.flag.lock().unwrap_or_else(|e| e.into_inner());
        if !*flag {
            flag = self.cond.wait_timeout(flag, timeout).unwrap_or_else(|e| e.into_inner()).0;
        }
        *flag = false;
    }
}

/// Drives one connection to its end over a blocking socket, `initial` being what was read of
/// it already: httpsd's own loop for its blocking listeners (`rt::common::serve_blocking`,
/// which it keeps to itself). TLS is inside the session, so the same loop serves both. A client
/// must send [`MIN_PROGRESS`] bytes within each `window`, except while it waits (the handler
/// runs, a body streams). While others wait for a worker, a connection that is between two
/// requests is not kept, and one that falls silent in the middle of a request is not waited on
/// for long ([`read_idle`]).
fn serve(stream: &mut TcpStream, session: &mut Session, initial: &[u8], window: Duration, shared: &Shared) -> std::io::Result<()> {
    // (Shared from here on: a handler, which runs on this thread, may look at it.)
    let stream: &TcpStream = stream;
    let _serving = Serving::of(stream);
    session.set_addrs(stream.peer_addr().ok(), stream.local_addr().ok());
    let wake = Arc::new(Wake::default());
    {
        let wake = wake.clone();
        session.set_waker(move || wake.notify());
    }
    let mut buf = vec![0u8; 16 << 10];
    let mut pending = initial;
    let mut probing = false;
    // When a streaming response's socket was last looked at.
    let mut probed = Instant::now();
    let mut window_deadline = Instant::now() + window;
    let mut window_bytes = 0usize;
    // Nothing is under way: no request was begun, or the last one was answered (its response
    // may still stream). `asked`: a request was answered in this turn of the loop.
    let mut between = true;
    // (The handler runs inside `received`: its time is not the client's.)
    let feed = |session: &mut Session, data: &[u8], deadline: &mut Instant, between: &mut bool, asked: &mut bool| {
        let started = Instant::now();
        let (before, shaking) = (answered(), session.handshaking());
        let r = session.received(data);
        *deadline += started.elapsed();
        // A whole request went to the handler, or the TLS handshake just ended: the client
        // owes nothing and is owed nothing. Anything else is a part of something.
        *asked = answered() != before;
        *between = *asked || (shaking && !session.handshaking());
        r
    };
    loop {
        let mut asked = false;
        let received = if !pending.is_empty() {
            let r = feed(session, pending, &mut window_deadline, &mut between, &mut asked);
            window_bytes = window_bytes.saturating_add(pending.len());
            pending = &[];
            r
        } else if session.is_streaming() {
            // The producer's next bytes (it wakes this at once) go out first: the look at the
            // socket that follows waits for up to `STREAM_READ_PROBE`, which every piece of a
            // reply (a token) would otherwise spend queued here. While pieces keep coming the
            // socket is looked at once per `STREAM_INPUT_POLL`, as when none comes.
            wake.wait(STREAM_INPUT_POLL);
            let sent = send_queued(session, stream)?;
            window_deadline = Instant::now() + window;
            window_bytes = 0;
            if sent && probed.elapsed() < STREAM_INPUT_POLL {
                Ok(())
            } else {
                if !probing {
                    let _ = stream.set_read_timeout(Some(STREAM_READ_PROBE));
                    probing = true;
                }
                probed = Instant::now();
                match super::socket::read(stream, &mut buf) {
                    // The client is gone: the stream is dropped, and its producer sees it.
                    Ok(0) => break,
                    Ok(n) => {
                        window_bytes = n;
                        feed(session, &buf[..n], &mut window_deadline, &mut between, &mut asked)
                    }
                    Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted) => Ok(()),
                    Err(e) => return Err(e),
                }
            }
        } else {
            if probing {
                let _ = stream.set_read_timeout(Some(window));
                probing = false;
            }
            let grace = if between { BUSY_GRACE } else { BUSY_STALL };
            let n = read_idle(stream, shared, &mut buf, window, grace)?;
            if n == 0 {
                break;
            }
            window_bytes = window_bytes.saturating_add(n);
            feed(session, &buf[..n], &mut window_deadline, &mut between, &mut asked)
        };
        if window_bytes >= MIN_PROGRESS {
            window_deadline = Instant::now() + window;
            window_bytes = 0;
        } else if Instant::now() >= window_deadline {
            break;
        }
        // What is queued goes out before an error ends the connection (a TLS alert, for one).
        send_queued(session, stream)?;
        received.map_err(|e| std::io::Error::other(e.to_string()))?;
        if session.wants_close() {
            break;
        }
        // A request was answered in full and others wait for a worker: they are not made to
        // wait for this client's next one.
        if asked && !session.is_streaming() && shared.busy() {
            break;
        }
    }
    Ok(())
}

/// Writes what the session has queued, until the engine has no more (a body is handed over in
/// pieces). Whether anything went out.
fn send_queued(session: &mut Session, mut stream: &TcpStream) -> std::io::Result<bool> {
    let mut sent = false;
    loop {
        match session.to_send() {
            Ok(out) if !out.is_empty() => {
                stream.write_all(&out)?;
                stream.flush()?;
                sent = true;
                if !session.has_output() {
                    break;
                }
            }
            _ => break,
        }
    }
    Ok(sent)
}

fn status(code: u16) -> StatusCode {
    let reason = match code {
        200 => "OK",
        202 => "Accepted",
        204 => "No Content",
        308 => "Permanent Redirect",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        409 => "Conflict",
        405 => "Method Not Allowed",
        413 => "Payload Too Large",
        415 => "Unsupported Media Type",
        499 => "Client Closed Request",
        500 => "Internal Server Error",
        502 => "Bad Gateway",
        507 => "Insufficient Storage",
        503 => "Service Unavailable",
        _ => "Error",
    };
    StatusCode::new(code, reason)
}

fn with_cors(api: &Api, mut r: Response) -> Response {
    if let Some(origin) = &api.options().cors {
        r = r
            .header("Access-Control-Allow-Origin", origin.clone())
            .header("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS")
            .header(
                "Access-Control-Allow-Headers",
                "Authorization, Content-Type, X-Api-Key, Anthropic-Version, Anthropic-Beta, MCP-Protocol-Version, Mcp-Method, Mcp-Name",
            )
            .header("Access-Control-Max-Age", "86400");
        if origin != "*" {
            r = r.header("Vary", "Origin");
        }
    }
    r
}

/// What a plain-HTTP request gets instead of being served: None when it is served
/// ([`Tls::plain_http`]). The status, the `Location` of a redirect, the content type, the body.
pub(crate) fn gate(tls: &Tls, r: &PlainRequest) -> Option<(u16, Option<String>, &'static str, Vec<u8>)> {
    match tls.plain_http(r) {
        Verdict::Serve => None,
        Verdict::Challenge(key_auth) => Some((200, None, "application/octet-stream", key_auth.into_bytes())),
        Verdict::Redirect(url) => {
            let body = format!("This server is reached over HTTPS from outside its local network: {url}\n");
            Some((308, Some(url), "text/plain; charset=utf-8", body.into_bytes()))
        }
        Verdict::Refuse(url) => {
            let e = ApiError::new(
                403,
                format!(
                    "plain HTTP is served to local addresses only: send this request to {url} (the server's \
                     certificate may be self-signed: see docs/server.md, HTTPS; --allow-plain-http on the server serves everyone)"
                ),
            )
            .code("https_required");
            let path = r.target.split('?').next().unwrap_or_default();
            let resp = if super::openai::is_anthropic_path(path) {
                super::openai::anthropic_error_response(&e)
            } else {
                e.response()
            };
            Some((resp.status, None, "application/json", resp.body))
        }
    }
}

/// The headers by which a reverse proxy names the client it passes a request on for. Their
/// presence is all that is read ([`ApiRequest::proxied`]), never an address.
const PROXY_HEADERS: [&str; 9] = [
    "x-forwarded-for",
    "forwarded",
    "x-real-ip",
    "via",
    "x-forwarded-host",
    "x-forwarded-proto",
    "x-forwarded-server",
    "cf-connecting-ip",
    "true-client-ip",
];

fn handle(api: &Arc<Api>, tls: &Tls, req: &Request) -> Response {
    let method = req.method().as_str().to_string();
    let h = req.headers();
    let full = match req.query() {
        Some(q) if !q.is_empty() => format!("{}?{q}", req.path()),
        _ => req.path().to_string(),
    };
    if !req.is_secure() {
        let plain = PlainRequest {
            method: &method,
            target: &full,
            host: h.get("host"),
            peer: req.peer_addr(),
            local: req.local_addr(),
        };
        if let Some((code, location, content_type, body)) = gate(tls, &plain) {
            let mut resp = Response::new(status(code)).header("Content-Type", content_type);
            if let Some(l) = location {
                resp = resp.header("Location", l).header("Cache-Control", "no-store");
            }
            if api.options().log && code != 200 {
                eprintln!(
                    "[{method} {} -> {code} (plain HTTP from {}: https only)]",
                    req.path(),
                    plain.peer.map_or_else(|| "?".into(), |p| p.ip().to_string())
                );
            }
            return with_cors(api, resp.body(body));
        }
    }
    if method == "OPTIONS" {
        return with_cors(api, Response::new(status(204)));
    }
    let mut r = ApiRequest::new(&method, &full, h.get("content-type"), req.body().to_vec());
    // Anthropic's clients send the key as x-api-key.
    r.authorization = h
        .get("authorization")
        .map(str::to_string)
        .or_else(|| h.get("x-api-key").map(|k| format!("Bearer {k}")));
    let mcp = matches!(r.path.trim_end_matches('/'), "/mcp" | "/v1/mcp");
    if mcp {
        r.mcp_version = h.get("mcp-protocol-version").map(str::to_string);
        r.mcp_method = h.get("mcp-method").map(str::to_string);
        r.mcp_name = h.get("mcp-name").map(str::to_string);
    }
    r.origin = h.get("origin").map(str::to_string);
    r.host = h.get("host").map(str::to_string);
    r.peer = req.peer_addr().map(|a| a.to_string());
    r.user_agent = h.get("user-agent").map(str::to_string);
    r.session = h.get("x-session-id").or_else(|| h.get("x-opencode-session-id")).map(str::to_string);
    r.forwarded = h.get("x-oxinfer-forwarded").map(str::to_string);
    r.conversation_time = h.get("x-oxinfer-conversation-time").and_then(|t| t.trim().parse().ok());
    // (What a reverse proxy adds: the connection is then the proxy's, not the client's.)
    r.proxied = PROXY_HEADERS.iter().any(|k| h.get(k).is_some());
    let resp = match api.handle(&r) {
        Output::Full(full) => {
            let files =
                r.path.starts_with("/v1/files/") || r.path.starts_with("/files/") || matches!(r.path.as_str(), "/files" | "/v1/files");
            let download = files && r.path.ends_with("/content") && r.method.eq_ignore_ascii_case("GET") && full.status == 200;
            // A client chooses the MIME type at upload time. Never let that
            // turn a signed download into executable content on the UI origin.
            let mime = full.content_type.as_str();
            let safe = mime.starts_with("audio/")
                || mime.starts_with("video/")
                || matches!(
                    mime,
                    "image/png" | "image/jpeg" | "image/webp" | "image/bmp" | "image/gif" | "text/plain"
                );
            let ct = if download && !safe { "application/octet-stream" } else { mime };
            let mut resp = Response::new(status(full.status)).header("Content-Type", ct.to_string());
            if let Some(ext) = super::world::extension(mime).filter(|_| !files) {
                resp = resp
                    .header("Content-Disposition", format!("attachment; filename=world.{ext}"))
                    .header("Cache-Control", "private, no-store");
            }
            if files {
                resp = resp.header("Cache-Control", "private, no-store");
                if download {
                    resp = resp
                        .header("Content-Security-Policy", "default-src 'none'; sandbox")
                        .header("Content-Disposition", "attachment");
                }
            } else if mcp {
                resp = resp.header("Cache-Control", "no-store");
                if full.status == 405 {
                    resp = resp.header("Allow", "POST");
                }
                if full.status == 401 {
                    resp = resp.header("WWW-Authenticate", "Bearer");
                }
            } else if matches!(r.path.trim_end_matches('/'), "/catalog" | "/v1/catalog") {
                resp = resp.header("Cache-Control", "private, no-store");
            } else if api.options().web && !req.path().starts_with("/v1/") && !req.path().starts_with("/api/") {
                // The GUI's files: those under assets/ have their hash in their name.
                let cc = if req.path().starts_with("/assets/") {
                    "public, max-age=31536000, immutable"
                } else {
                    "no-cache"
                };
                resp = resp.header("Cache-Control", cc);
            }
            if files || api.options().web {
                resp = resp
                    .header("X-Content-Type-Options", "nosniff")
                    .header("Referrer-Policy", "no-referrer");
            }
            resp.body(full.body)
        }
        Output::Stream { content_type, producer } => streamed(content_type, producer),
    };
    with_cors(api, resp)
}

/// A 200 response whose body `producer` writes from its own thread.
fn streamed(content_type: String, producer: super::Producer) -> Response {
    let (tx, body) = Body::channel();
    std::thread::spawn(move || {
        // (Shared with the request's look at its client, `client_probe`, which holds it weakly:
        // the body ends when this thread lets it go.)
        let tx = Arc::new(tx);
        STREAM.with(|s| *s.borrow_mut() = Some(Arc::downgrade(&tx)));
        producer(&mut |b: &[u8]| tx.send(b.to_vec()).is_ok());
        STREAM.with(|s| *s.borrow_mut() = None);
        // (A look under way holds it a moment longer: the body ends when that look lets it go.)
        if let Ok(tx) = Arc::try_unwrap(tx) {
            tx.finish();
        }
    });
    Response::new(status(200))
        .header("Content-Type", content_type)
        .header("Cache-Control", "no-cache")
        .body(body)
}

#[cfg(test)]
#[path = "tls_tests.rs"]
pub(crate) mod tls_tests;
