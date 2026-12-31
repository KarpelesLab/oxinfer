//! Peers (`ServerOptions::peers`, docs/cluster.md): two servers of this process on loopback
//! ports, one naming the other as its peer, with tiny random checkpoints on the CPU.

#![cfg(feature = "server")]

mod isolate;

use oxinfer::server::{Api, ServerOptions, http};
use serde_json::{Value, json};
use std::io::{Read, Write};
use std::net::SocketAddr;
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

/// The longest one wait of these tests lasts (a condition, a server that stops, an answer that
/// was asked to end): what takes a second on a developer's machine has two minutes on a loaded
/// runner. A wait that is not over by then fails its test, saying what it waited for and what
/// the servers were doing ([`state`]), instead of holding the whole run until it is cancelled.
const WAIT: Duration = Duration::from_secs(120);
/// The longest a request that is answered by itself takes (a model loaded, a few tokens or
/// steps).
const ANSWER: Duration = Duration::from_secs(300);
/// The longest a test lasts, and with it a request the test holds until it cancels it
/// ([`held`]): past it the process ends ([`watchdog`]).
const TEST: Duration = Duration::from_secs(900);
/// A connection to a loopback port, and a request written to it.
const CONNECT: Duration = Duration::from_secs(10);

/// A server a test started: its loopback address, its handler while the test holds it, its
/// API key.
struct Seen {
    addr: SocketAddr,
    api: Weak<Api>,
    key: Option<String>,
}

/// What a test's thread knows of its servers, for the message of a wait that fails.
#[derive(Default)]
struct Ctx {
    /// The servers started by the test.
    nodes: Mutex<Vec<Seen>>,
    /// What the test waits for now, and since when.
    doing: Mutex<Option<(String, Instant)>>,
}

thread_local! {
    static CTX: Arc<Ctx> = Arc::default();
}

fn ctx() -> Arc<Ctx> {
    CTX.with(Arc::clone)
}

fn locked<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Notes what the test's thread waits for from now on (what [`watchdog`] says of a test that
/// never ended).
fn doing(what: &str) {
    *locked(&ctx().doing) = Some((what.to_string(), Instant::now()));
}

/// Writes `msg` to the process's standard error itself, which the test harness does not hold
/// back: a failure is then in the log at once, whatever its test does afterwards (a panic's
/// own message is only shown when the test is over).
fn say(msg: &str) {
    let _ = writeln!(std::io::stderr(), "\n[tests/cluster.rs] {msg}");
}

/// Fails the test with `msg` and what its servers were doing.
fn fail(msg: &str) -> ! {
    let msg = format!("{msg}{}", state(&ctx()));
    say(&msg);
    panic!("{msg}");
}

/// `GET path` with nothing waited for longer than five seconds: for [`state`], which must
/// not itself wait on a server that is stuck.
fn peek(addr: SocketAddr, key: Option<&str>, path: &str) -> Option<String> {
    let limit = Some(Duration::from_secs(5));
    let mut s = std::net::TcpStream::connect_timeout(&addr, Duration::from_secs(5)).ok()?;
    s.set_read_timeout(limit).ok()?;
    s.set_write_timeout(limit).ok()?;
    let auth = key.map(|k| format!("Authorization: Bearer {k}\r\n")).unwrap_or_default();
    write!(s, "GET {path} HTTP/1.1\r\nHost: localhost\r\n{auth}Connection: close\r\n\r\n").ok()?;
    let mut raw = Vec::new();
    let _ = s.read_to_end(&mut raw);
    let text = String::from_utf8_lossy(&raw).into_owned();
    let (head, rest) = text.split_once("\r\n\r\n")?;
    Some(dechunk(head, rest))
}

/// What the servers of the test are doing, for the message of a wait that failed: each one's
/// requests in flight and its view of its peers, and what the threads of the process say they
/// wait on (`GET /v1/debug/threads`). Read from another thread and waited for ten seconds: a
/// server that is stuck on a lock would hold the message too.
fn state(ctx: &Ctx) -> String {
    let nodes: Vec<(SocketAddr, Arc<Api>, Option<String>)> = locked(&ctx.nodes)
        .iter()
        .filter_map(|n| Some((n.addr, n.api.upgrade()?, n.key.clone())))
        .collect();
    if nodes.is_empty() {
        return String::new();
    }
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let mut out = String::new();
        for (addr, api, _) in &nodes {
            let reqs: Vec<Value> = api.requests().iter().map(|r| r.to_json()).collect();
            out.push_str(&format!("\n  {addr}: requests {}", Value::from(reqs)));
            let _ = tx.send(std::mem::take(&mut out));
            out.push_str(&format!("\n  {addr}: peers {}", api.status()["peers"]));
            let _ = tx.send(std::mem::take(&mut out));
        }
        // (One process: the threads are the same whichever server is asked.)
        let threads = nodes.iter().find_map(|(addr, _, key)| {
            let v: Value = serde_json::from_str(&peek(*addr, key.as_deref(), "/v1/debug/threads")?).ok()?;
            Some(v["threads"].clone()).filter(|t| t.is_array())
        });
        let _ = tx.send(match threads {
            Some(t) => format!("\n  threads: {t}"),
            None => "\n  threads: no server answered GET /v1/debug/threads within 5 s".to_string(),
        });
    });
    let (mut out, until) = (String::from("\nthe servers:"), Instant::now() + Duration::from_secs(10));
    loop {
        match rx.recv_timeout(until.saturating_duration_since(Instant::now())) {
            Ok(part) => out.push_str(&part),
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                out.push_str("\n  (the rest was not read within 10 s: a server's state is held by a thread that is stuck)");
                break;
            }
        }
    }
    out
}

/// Ends the process when the test that holds it is not over after [`TEST`], with what the test
/// was waiting for and what its servers were doing: the last resort, for a wait no deadline of
/// this file covers (a call into the server that never returns). Every other test of the run
/// ends with it, which a run cancelled after an hour and a half loses too, without a word.
struct Watchdog(Arc<(Mutex<bool>, std::sync::Condvar)>);

impl Drop for Watchdog {
    fn drop(&mut self) {
        *locked(&self.0.0) = true;
        self.0.1.notify_all();
    }
}

fn watchdog(test: &'static str) -> Watchdog {
    let over = Arc::new((Mutex::new(false), std::sync::Condvar::new()));
    let (o, ctx, t0) = (over.clone(), ctx(), Instant::now());
    std::thread::spawn(move || {
        let mut done = locked(&o.0);
        while !*done {
            let left = TEST.saturating_sub(t0.elapsed());
            if left.is_zero() {
                let at = match &*locked(&ctx.doing) {
                    Some((what, since)) => format!("its last wait: {what}, begun {:.0} s ago", since.elapsed().as_secs_f64()),
                    None => "it had not waited for anything".to_string(),
                };
                say(&format!(
                    "{test} is not over after {TEST:?} ({at}): the process ends here{}",
                    state(&ctx)
                ));
                std::process::exit(101);
            }
            done = o.1.wait_timeout(done, left).unwrap_or_else(|e| e.into_inner()).0;
        }
    });
    Watchdog(over)
}

/// A running server and its handler.
struct Node {
    api: Arc<Api>,
    http: Option<http::Running>,
}

impl Node {
    fn addr(&self) -> SocketAddr {
        self.http.as_ref().unwrap().addr()
    }

    /// Stops the server, which lets its requests in flight finish.
    fn stop(&mut self) {
        self.end(false);
    }

    /// [`Node::stop`], waited for [`WAIT`] at most. `cancelling`: the requests in flight, and
    /// those that arrive while the server stops, are cancelled.
    fn end(&mut self, cancelling: bool) {
        let Some(h) = self.http.take() else { return };
        let addr = h.addr();
        doing(&format!("the server at {addr} to stop"));
        let stopping = std::thread::spawn(move || h.stop());
        let t0 = Instant::now();
        while !stopping.is_finished() {
            if cancelling {
                for r in self.api.requests() {
                    self.api.cancel(&r.id);
                }
            }
            if t0.elapsed() > WAIT {
                let msg = format!("the server at {addr} did not stop within {WAIT:?}");
                if std::thread::panicking() {
                    // (The test failed already: said, and the server's threads are left.)
                    say(&format!("{msg}{}", state(&ctx())));
                    return;
                }
                fail(&msg);
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let stopped = stopping.join();
        if !std::thread::panicking() {
            stopped.expect("the thread that stops the server").unwrap();
        }
    }
}

impl Drop for Node {
    fn drop(&mut self) {
        // (A failed test leaves requests running: the listener would wait for them.)
        self.end(true);
    }
}

fn node_at(listen: &str, opts: &str) -> Node {
    node_dated(listen, opts, &Default::default())
}

/// [`node_at`] for a server whose models date their conversations by `clock`.
fn node_dated(listen: &str, opts: &str, clock: &oxinfer::clock::PromptClock) -> Node {
    let mut o = ServerOptions::from_pairs(opts).unwrap();
    o.prompt_clock = clock.clone();
    o.set("listen", listen).unwrap();
    o.set("log", "0").unwrap();
    if !opts.contains("learn_dir") {
        o.set("learn_dir", "none").unwrap();
    }
    // (No snapshots in the user's prompt cache.)
    if !opts.contains("prompt_cache") {
        o.set("prompt_cache", "none").unwrap();
    }
    let api = Api::new(o).unwrap();
    let http = http::start(api.clone()).unwrap();
    let key = opts.split(';').find_map(|p| p.trim().strip_prefix("api_key=")).map(str::to_string);
    locked(&ctx().nodes).push(Seen {
        addr: SocketAddr::from(([127, 0, 0, 1], http.addr().port())),
        api: Arc::downgrade(&api),
        key,
    });
    Node { api, http: Some(http) }
}

fn node(opts: &str) -> Node {
    node_at("127.0.0.1:0", opts)
}

/// A loopback port nothing listens on.
fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

/// A thread's result, waited for [`WAIT`] at most: `what` is what the thread was to bring (an
/// answer the test asked to end, a command's output).
fn joined<T>(what: &str, t: std::thread::JoinHandle<T>) -> T {
    doing(what);
    let t0 = Instant::now();
    while !t.is_finished() {
        if t0.elapsed() > WAIT {
            fail(&format!("{what}: not after {WAIT:?}"));
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    t.join().unwrap_or_else(|p| std::panic::resume_unwind(p))
}

/// A process of a test, killed when the test is done with it, however that is.
struct Killed(std::process::Child);

impl Drop for Killed {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// `oxinfer cluster ARGS` as a command of this machine: its exit status, and what it printed
/// on standard output and on standard error. It has [`WAIT`] to end.
fn cluster_command(args: &[&str]) -> (Option<i32>, String, String) {
    let what = format!("oxinfer cluster {}", args.join(" "));
    let mut child = Killed(
        std::process::Command::new(env!("CARGO_BIN_EXE_oxinfer"))
            .arg("cluster")
            .args(args)
            .env_remove("OXINFER_API_KEY")
            .env_remove("OXINFER_CLUSTER_SECRET")
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap(),
    );
    // (Read while it runs: a full pipe would hold the command.)
    fn reader(pipe: Option<impl Read + Send + 'static>) -> std::thread::JoinHandle<String> {
        let mut pipe = pipe.unwrap();
        std::thread::spawn(move || {
            let mut raw = Vec::new();
            let _ = pipe.read_to_end(&mut raw);
            String::from_utf8_lossy(&raw).into_owned()
        })
    }
    let (out, err) = (reader(child.0.stdout.take()), reader(child.0.stderr.take()));
    doing(&format!("`{what}` to end"));
    let t0 = Instant::now();
    let status = loop {
        if let Some(status) = child.0.try_wait().unwrap() {
            break status;
        }
        if t0.elapsed() > WAIT {
            // (Killed: its pipes end, and what it had printed is in the message.)
            let _ = child.0.kill();
            let _ = child.0.wait();
            let (out, err) = (joined("its standard output", out), joined("its standard error", err));
            fail(&format!(
                "`{what}` did not end within {WAIT:?}; it had printed {out:?} and, on standard error, {err:?}"
            ));
        }
        std::thread::sleep(Duration::from_millis(5));
    };
    (
        status.code(),
        joined(&format!("the standard output of `{what}`"), out),
        joined(&format!("the standard error of `{what}`"), err),
    )
}

/// The `oxinfer cluster` command ends with status 1 and the server's message when the server
/// answers an error or nothing answers, and with 0 otherwise. Run on the server's machine it
/// manages a server that listens on every address without a key; a server with `--api-key`
/// wants that key from it too.
#[test]
fn the_cluster_command_and_its_exit_status() {
    let _over = watchdog("the_cluster_command_and_its_exit_status");
    // A server on every address, without a key: read-only to the network, managed from here.
    let open = node_at("0.0.0.0:0", "keys_dir=none");
    assert!(!open.api.options().loopback_only());
    let at = format!("127.0.0.1:{}", open.addr().port());
    let (status, out, err) = cluster_command(&["forget", "0123456789abcdef0123456789abcdef", "--server", &at]);
    assert_eq!((status, out.trim()), (Some(0), "no such member"), "{err}");
    let (status, out, err) = cluster_command(&["status", "--server", &at]);
    assert_eq!(status, Some(0), "{err}");
    assert!(out.contains("takes no part in a cluster"), "{out}");
    // An error the server answers: status 1, the message on standard error, nothing printed.
    let (status, out, err) = cluster_command(&["connect", "127.0.0.1:1", "--server", &at]);
    assert_eq!((status, out.as_str()), (Some(1), ""), "{err}");
    assert!(err.contains("answered 400") && err.contains("takes no part in a cluster"), "{err}");
    // A server with its own key: its machine needs none either.
    let keyed = node_at("0.0.0.0:0", "api_key=k; keys_dir=none");
    let at = format!("127.0.0.1:{}", keyed.addr().port());
    let (status, out, err) = cluster_command(&["forget", "0123", "--server", &at]);
    assert_eq!((status, out.trim()), (Some(0), "no such member"), "{err}");
    // Started with --no-local-admin (behind a proxy on its machine): 401 without the key, and
    // the command says that a key is needed, and why here.
    let keyed = node_at("0.0.0.0:0", "api_key=k; keys_dir=none; local_admin=0");
    let at = format!("127.0.0.1:{}", keyed.addr().port());
    for command in [&["status"][..], &["forget", "0123"], &["leave"], &["connect", "127.0.0.1:1"]] {
        let mut args = command.to_vec();
        args.extend(["--server", &at]);
        let (status, out, err) = cluster_command(&args);
        assert_eq!((status, out.as_str()), (Some(1), ""), "{command:?}: {err}");
        assert!(
            err.contains("answered 401") && err.contains("--no-local-admin") && err.contains("--api-key KEY"),
            "{command:?}: {err}"
        );
    }
    let (status, out, err) = cluster_command(&["forget", "0123", "--server", &at, "--api-key", "k"]);
    assert_eq!((status, out.trim()), (Some(0), "no such member"), "{err}");
    // Nothing answers; a command that is not one.
    let (status, _, err) = cluster_command(&["status", "--server", &format!("127.0.0.1:{}", free_port())]);
    assert_eq!(status, Some(1), "{err}");
    assert!(err.contains("cannot reach the server"), "{err}");
    assert_eq!(cluster_command(&["no-such-command"]).0, Some(1));
}

fn dechunk(head: &str, rest: &str) -> String {
    if !head.to_ascii_lowercase().contains("transfer-encoding: chunked") {
        return rest.to_string();
    }
    let (mut out, mut rest) = (String::new(), rest);
    while let Some((size, after)) = rest.split_once("\r\n") {
        let Ok(n) = usize::from_str_radix(size.trim(), 16) else { break };
        if n == 0 || after.len() < n + 2 {
            break;
        }
        out.push_str(&after[..n]);
        rest = &after[n + 2..];
    }
    out
}

/// One HTTP/1.1 request with an optional key; the status and the body. The answer has
/// [`ANSWER`] to come.
fn request(addr: SocketAddr, method: &str, path: &str, key: Option<&str>, body: &str) -> (u16, String) {
    request_as(addr, method, path, key.map(|k| format!("Authorization: Bearer {k}\r\n")), body)
}

/// [`request`] with its own header lines (each ending with CRLF).
fn request_as(addr: SocketAddr, method: &str, path: &str, headers: Option<String>, body: &str) -> (u16, String) {
    request_within(ANSWER, addr, method, path, headers, body)
}

/// A request its test holds until it cancels it, or until something else of the test ends it:
/// the answer may take as long as the test does ([`TEST`]); the test waits for it with
/// [`joined`] from the moment it is due.
fn held(addr: SocketAddr, headers: Option<String>, body: &str) -> (u16, String) {
    request_within(TEST, addr, "POST", "/v1/images/generations", headers, body)
}

/// [`request_as`] whose whole answer comes within `limit` of the connection: else the test
/// fails with what had come of the answer and what the servers were doing.
fn request_within(limit: Duration, addr: SocketAddr, method: &str, path: &str, headers: Option<String>, body: &str) -> (u16, String) {
    let what = format!("{method} {path} at {addr}");
    doing(&format!("the answer to {what}"));
    let t0 = Instant::now();
    let mut s = std::net::TcpStream::connect_timeout(&addr, CONNECT).unwrap_or_else(|e| fail(&format!("{what}: no connection: {e}")));
    s.set_write_timeout(Some(CONNECT)).unwrap();
    let auth = headers.unwrap_or_default();
    write!(
        s,
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\n{auth}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap_or_else(|e| fail(&format!("{what}: the request was not taken: {e}")));
    let (mut raw, mut buf) = (Vec::new(), [0u8; 16 << 10]);
    let so_far = |raw: &[u8]| {
        let text = String::from_utf8_lossy(raw);
        let cut = text.char_indices().nth(600).map_or(text.len(), |(i, _)| i);
        format!("{} bytes of an answer had come: {:?}", raw.len(), &text[..cut])
    };
    loop {
        // (One timeout for all that is left, not a short one many times over: a read that
        // times out leaves a Windows socket in a state that may lose what arrives then.)
        let left = limit.saturating_sub(t0.elapsed());
        if left.is_zero() {
            fail(&format!("{what}: the answer did not end within {limit:?}; {}", so_far(&raw)));
        }
        s.set_read_timeout(Some(left)).unwrap();
        match s.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => raw.extend_from_slice(&buf[..n]),
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut | std::io::ErrorKind::Interrupted
                ) => {}
            Err(e) => fail(&format!("{what}: the connection failed ({e}); {}", so_far(&raw))),
        }
    }
    let text = String::from_utf8_lossy(&raw).into_owned();
    let Some((head, rest)) = text.split_once("\r\n\r\n") else {
        fail(&format!("{what}: the connection ended without a response; {}", so_far(&raw)))
    };
    let status = head.split(' ').nth(1).and_then(|c| c.parse().ok());
    let Some(status) = status else {
        fail(&format!("{what}: not an HTTP response; {}", so_far(&raw)))
    };
    (status, dechunk(head, rest))
}

fn json_of(body: &str) -> Value {
    serde_json::from_str(body).unwrap_or_else(|e| panic!("{e}: {body}"))
}

fn ids(v: &Value) -> Vec<String> {
    v["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap().to_string())
        .collect()
}

fn tiny_chat(tag: &str) -> std::path::PathBuf {
    let dir = oxinfer::testdir::path(&format!("cluster-{tag}"));
    oxinfer::inkling::tiny::write_tiny(&dir, 5).unwrap();
    dir
}

/// Waits for `ok`, [`WAIT`] at most; then fails with what the servers were doing.
fn wait_for(what: &str, mut ok: impl FnMut() -> bool) {
    doing(what);
    let t0 = Instant::now();
    while !ok() {
        if t0.elapsed() >= WAIT {
            fail(&format!("{what}: not after {WAIT:?}"));
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// The model list is the union, a model only the peer has is run there (a complete response
/// and a streamed one), a model both have keeps a conversation on one machine, and requests
/// without the peer's key are refused by it.
#[test]
fn union_proxying_and_auth() {
    let _over = watchdog("union_proxying_and_auth");
    let dir = tiny_chat("union");
    let m = dir.display();
    let b = node(&format!(
        "api_key=link; local_admin=0; model=both={m},device=cpu; model=only-b={m},device=cpu"
    ));
    let a = node(&format!(
        "model=both={m},device=cpu; model=only-a=/nonexistent/model; peer={},key=link",
        b.addr()
    ));
    let peer = b.addr().to_string();

    // The peer takes nothing without its key: not from clients, not as a peer.
    let chat = |model: &str, text: &str| {
        json!({"model": model, "messages": [{"role": "user", "content": text}], "max_tokens": 8, "temperature": 0}).to_string()
    };
    assert_eq!(request(b.addr(), "GET", "/v1/models", None, "").0, 401);
    assert_eq!(request(b.addr(), "GET", "/v1/cluster", None, "").0, 401);
    assert_eq!(
        request(b.addr(), "POST", "/v1/chat/completions", Some("wrong"), &chat("only-b", "hi")).0,
        401
    );

    // The union, with where each model is listed.
    let (st, body) = request(a.addr(), "GET", "/v1/models", None, "");
    assert_eq!(st, 200, "{body}");
    let v = json_of(&body);
    assert_eq!(ids(&v), ["both", "only-a", "only-b"], "{v}");
    let nodes = |id: &str| v["data"].as_array().unwrap().iter().find(|m| m["id"] == id).unwrap()["nodes"].clone();
    assert_eq!(nodes("both"), json!(["local", peer]));
    assert_eq!(nodes("only-a"), json!(["local"]));
    assert_eq!(nodes("only-b"), json!([peer]));
    let (st, body) = request(a.addr(), "GET", "/v1/models/only-b", None, "");
    assert_eq!((st, &json_of(&body)["kind"]), (200, &json!("chat")), "{body}");

    // A model only the peer has: the same reply as from the peer itself.
    let (st, direct) = request(b.addr(), "POST", "/v1/chat/completions", Some("link"), &chat("only-b", "hello"));
    assert_eq!(st, 200, "{direct}");
    let (st, via) = request(a.addr(), "POST", "/v1/chat/completions", None, &chat("only-b", "hello"));
    assert_eq!(st, 200, "{via}");
    let (d, v) = (json_of(&direct), json_of(&via));
    assert_eq!(d["choices"][0]["message"], v["choices"][0]["message"]);
    assert_eq!(d["usage"]["completion_tokens"], v["usage"]["completion_tokens"]);
    assert_eq!(a.api.status()["peers"][0]["forwarded"], 1);
    assert_eq!(a.api.status()["peers"][0]["up"], true);
    // Streamed: the peer's events as they are, to the end.
    let mut req = json_of(&chat("only-b", "hello"));
    req["stream"] = json!(true);
    let (st, sse) = request(a.addr(), "POST", "/v1/chat/completions", None, &req.to_string());
    assert_eq!(st, 200, "{sse}");
    assert!(sse.trim_end().ends_with("data: [DONE]"), "{sse}");
    let text: String = sse
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .filter_map(|d| json_of(d)["choices"][0]["delta"]["content"].as_str().map(str::to_string))
        .collect();
    assert_eq!(text, d["choices"][0]["message"]["content"].as_str().unwrap_or_default());
    // Its errors too, as the peer words them.
    let bad = json!({"model": "only-b", "messages": "nope"}).to_string();
    let (st, body) = request(a.addr(), "POST", "/v1/chat/completions", None, &bad);
    let (st_b, body_b) = request(b.addr(), "POST", "/v1/chat/completions", Some("link"), &bad);
    assert_eq!((st, json_of(&body)), (st_b, json_of(&body_b)));
    assert_eq!(st, 400, "{body}");
    // Other endpoints with a model go the same way (the tokens of a prompt, counted there).
    let count = json!({"model": "only-b", "messages": [{"role": "user", "content": "hello there"}]}).to_string();
    let (st, body) = request(a.addr(), "POST", "/v1/messages/count_tokens", None, &count);
    assert_eq!(st, 200, "{body}");
    assert!(json_of(&body)["input_tokens"].as_u64() > Some(0), "{body}");

    // A model both have: the first request runs here (nothing is loaded anywhere, this machine
    // first), and the conversation stays here.
    let before = a.api.status()["peers"][0]["forwarded"].as_u64().unwrap();
    let turn1 = json!({"model": "both", "max_tokens": 4, "temperature": 0, "messages": [
        {"role": "system", "content": "You are terse."}, {"role": "user", "content": "one"}]});
    let (st, body) = request(a.addr(), "POST", "/v1/chat/completions", None, &turn1.to_string());
    assert_eq!(st, 200, "{body}");
    let mut turn2 = turn1.clone();
    let msgs = turn2["messages"].as_array_mut().unwrap();
    msgs.push(json!({"role": "assistant", "content": "x"}));
    msgs.push(json!({"role": "user", "content": "two"}));
    for _ in 0..3 {
        let (st, body) = request(a.addr(), "POST", "/v1/chat/completions", None, &turn2.to_string());
        assert_eq!(st, 200, "{body}");
    }
    assert_eq!(
        a.api.status()["peers"][0]["forwarded"].as_u64().unwrap(),
        before,
        "the conversation left its machine"
    );
    assert!(a.api.models().iter().any(|(id, _, loaded)| id == "both" && *loaded));

    // The peer's view of itself, and the front's view of the peer.
    let (st, body) = request(b.addr(), "GET", "/v1/cluster", Some("link"), "");
    let v = json_of(&body);
    assert_eq!((st, &v["object"]), (200, &json!("cluster.node")), "{body}");
    assert_eq!(v["models"][1]["id"], "only-b");
    assert_eq!(
        (&v["models"][1]["loaded"], &v["models"][1]["parallel"]),
        (&json!(true), &json!(4)),
        "{v}"
    );
    a.api.refresh_peers();
    let p = &a.api.status()["peers"][0];
    assert_eq!((&p["addr"], &p["error"]), (&json!(peer), &Value::Null), "{p}");
    assert_eq!(
        p["models"][1],
        json!({"id": "only-b", "kind": "chat", "loaded": true, "requests": 0}),
        "{p}"
    );
    std::fs::remove_dir_all(&dir).ok();
}

/// A peer that is not there costs one warning and no waiting; a model only it listed is
/// answered with a 502 while it is away; it is used again once it answers.
#[test]
fn dead_peer_and_recovery() {
    let _over = watchdog("dead_peer_and_recovery");
    let dir = tiny_chat("dead");
    let m = dir.display();
    let port = free_port();
    let t0 = Instant::now();
    let a = node(&format!(
        "api_key=link; local_admin=0; model=both={m},device=cpu; peer=127.0.0.1:{port}"
    ));
    assert!(
        t0.elapsed() < Duration::from_secs(10),
        "starting with a dead peer took {:?}",
        t0.elapsed()
    );
    let health = || json_of(&request(a.addr(), "GET", "/health", None, "").1);
    let h = health();
    assert_eq!(h["degraded"], true, "{h}");
    let w = h["warnings"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|w| w.as_str().unwrap().contains("peer 127.0.0.1"))
        .count();
    assert_eq!(w, 1, "{h}");
    let p = &a.api.status()["peers"][0];
    assert_eq!(p["up"], false, "{p}");
    assert!(p["error"].as_str().unwrap().contains("unreachable"), "{p}");
    // Its own models are served as without peers.
    let chat = |model: &str| json!({"model": model, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}).to_string();
    let t0 = Instant::now();
    let (st, body) = request(a.addr(), "POST", "/v1/chat/completions", Some("link"), &chat("both"));
    assert_eq!(st, 200, "{body}");
    assert!(t0.elapsed() < Duration::from_secs(60));
    assert_eq!(ids(&json_of(&request(a.addr(), "GET", "/v1/models", Some("link"), "").1)), ["both"]);

    // The peer starts: listed and used from the next poll on.
    let mut b = node_at(
        &format!("127.0.0.1:{port}"),
        &format!("api_key=link; local_admin=0; model=both={m},device=cpu; model=only-b={m},device=cpu"),
    );
    a.api.refresh_peers();
    assert_eq!(health()["degraded"], oxinfer::gpu::degraded());
    assert_eq!(
        ids(&json_of(&request(a.addr(), "GET", "/v1/models", Some("link"), "").1)),
        ["both", "only-b"]
    );
    let (st, body) = request(a.addr(), "POST", "/v1/chat/completions", Some("link"), &chat("only-b"));
    assert_eq!(st, 200, "{body}");

    // It goes away again, without a poll in between: the request that finds it gone runs here
    // when the model is here too, and says so when it is not.
    b.stop();
    drop(b);
    let (st, body) = request(a.addr(), "POST", "/v1/chat/completions", Some("link"), &chat("only-b"));
    assert_eq!((st, &json_of(&body)["error"]["code"]), (502, &json!("peer_unavailable")), "{body}");
    assert_eq!(a.api.status()["peers"][0]["up"], false);
    let (st, body) = request(a.addr(), "POST", "/v1/chat/completions", Some("link"), &chat("only-b"));
    assert_eq!((st, &json_of(&body)["error"]["type"]), (502, &json!("peer_error")), "{body}");
    let (st, body) = request(a.addr(), "POST", "/v1/chat/completions", Some("link"), &chat("both"));
    assert_eq!(st, 200, "{body}");
    assert_eq!(ids(&json_of(&request(a.addr(), "GET", "/v1/models", Some("link"), "").1)), ["both"]);
    std::fs::remove_dir_all(&dir).ok();
}

/// A peer without an API key, and one with another key, are not used; a server with peers and
/// no key for them does not start.
#[test]
fn peers_need_the_key() {
    let _over = watchdog("peers_need_the_key");
    let open = node("model=m=/nonexistent/model");
    let keyed = node("api_key=theirs; local_admin=0; model=k=/nonexistent/model");
    let a = node(&format!(
        "model=mine=/nonexistent/model; peer={},key=x; peer={},key=not-theirs",
        open.addr(),
        keyed.addr()
    ));
    let v = json_of(&request(a.addr(), "GET", "/v1/models", None, "").1);
    assert_eq!(ids(&v), ["mine"], "{v}");
    let peers = a.api.status()["peers"].clone();
    assert_eq!((&peers[0]["up"], &peers[1]["up"]), (&json!(false), &json!(false)), "{peers}");
    assert!(peers[0]["error"].as_str().unwrap().contains("without an API key"), "{peers}");
    assert!(peers[1]["error"].as_str().unwrap().contains("refuses this server's key"), "{peers}");
    let chat = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]}).to_string();
    let (st, body) = request(a.addr(), "POST", "/v1/chat/completions", None, &chat);
    assert_eq!((st, &json_of(&body)["error"]["code"]), (404, &json!("model_not_found")), "{body}");

    let mut o = ServerOptions::from_pairs("peer=127.0.0.1:9").unwrap();
    o.set("log", "0").unwrap();
    let e = Api::new(o).err().expect("a peer without a key").to_string();
    assert!(e.contains("no key"), "{e}");
    // The front's own key is the peers' when none is given.
    let both = node(&format!("api_key=theirs; local_admin=0; peer={}", keyed.addr()));
    assert_eq!(both.api.status()["peers"][0]["up"], true);
    // Two servers that name each other do not send a request back and forth.
    let x_port = free_port();
    let y = node(&format!(
        "api_key=s; local_admin=0; model=only-y=/nonexistent/model; peer=127.0.0.1:{x_port}"
    ));
    let x = node_at(
        &format!("127.0.0.1:{x_port}"),
        &format!("api_key=s; local_admin=0; peer={}", y.addr()),
    );
    y.api.refresh_peers();
    let chat = json!({"model": "only-y", "messages": [{"role": "user", "content": "hi"}]}).to_string();
    let (st, body) = request(x.addr(), "POST", "/v1/chat/completions", Some("s"), &chat);
    assert_eq!(st, 500, "the peer's own failure to load a model that does not exist: {body}");
}

/// Requests for a model both machines have are spread by load, a cancel on the front stops the
/// peer's work, and so does a client that goes away. With a tiny random SD 3.5, whose requests
/// last as long as they are given steps.
#[test]
fn balancing_and_cancel() {
    let _over = watchdog("balancing_and_cancel");
    let dir = oxinfer::testdir::path("cluster-sd3");
    oxinfer::sd3::tiny::write_tiny_release(&dir).unwrap();
    let m = dir.display();
    let mut b = node(&format!("api_key=link; local_admin=0; model=sd3={m},device=cpu"));
    let a = node(&format!("model=sd3={m},device=cpu; peer={},key=link", b.addr()));
    let addr = a.addr();
    let slow = |stream: bool| {
        json!({"model": "sd3", "prompt": "a fox", "size": "256x256", "steps": 100000, "seed": 1, "stream": stream}).to_string()
    };
    let spawn = |body: String| std::thread::spawn(move || held(addr, None, &body));
    let running = |api: &Arc<Api>| api.requests().into_iter().filter(|r| r.step.is_some_and(|s| s.0 > 0)).count();

    // The first runs here; the second, while this machine's model is busy, on the peer.
    let first = spawn(slow(false));
    wait_for("the first request denoising here", || running(&a.api) == 1);
    assert!(a.api.requests()[0].peer.is_none());
    assert_eq!(b.api.requests().len(), 0);
    let second = spawn(slow(true));
    wait_for("the second request denoising on the peer", || running(&b.api) == 1);
    let reqs = a.api.requests();
    let fwd = reqs.iter().find(|r| r.peer.is_some()).expect("a forwarded request");
    assert_eq!(fwd.peer.as_deref(), Some(b.addr().to_string().as_str()));
    assert_eq!(a.api.status()["peers"][0]["inflight"], 1);

    // Cancelled on the front: its client gets the error event, and the peer stops.
    assert!(a.api.cancel(&fwd.id));
    let (st, body) = joined("the end of the stream cancelled on the front", second);
    assert_eq!(st, 200, "{body}");
    assert!(body.contains("\"cancelled\""), "{body}");
    wait_for("the peer's request to stop", || b.api.requests().is_empty());
    assert_eq!(a.api.status()["peers"][0]["inflight"], 0);

    // A client that goes away in the middle of a forwarded stream: the peer stops too.
    let mut s = std::net::TcpStream::connect_timeout(&addr, CONNECT).unwrap();
    s.set_write_timeout(Some(CONNECT)).unwrap();
    s.set_read_timeout(Some(WAIT)).unwrap();
    let body = slow(true);
    write!(
        s,
        "POST /v1/images/generations HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    wait_for("the third request denoising on the peer", || running(&b.api) == 1);
    let mut some = [0u8; 64];
    doing("the first bytes of the third request's stream");
    if let Err(e) = s.read_exact(&mut some) {
        fail(&format!(
            "the first 64 bytes of the third request's stream did not come within {WAIT:?}: {e}"
        ));
    }
    drop(s);
    wait_for("the peer's request to stop after its client left", || b.api.requests().is_empty());
    wait_for("the front to forget it", || a.api.requests().len() == 1);

    // The one running here all along is cancelled as before.
    let id = a.api.requests()[0].id.clone();
    assert!(a.api.cancel(&id));
    assert_eq!(joined("the answer to the request cancelled here", first).0, 499);
    wait_for("both machines idle", || a.api.requests().is_empty() && b.api.requests().is_empty());

    // Two requests arriving together: one each (the second is counted against the first's
    // machine before the first has started there).
    for round in 0..3 {
        let go = Arc::new(std::sync::Barrier::new(2));
        let pair: Vec<_> = (0..2)
            .map(|_| {
                let (go, body) = (go.clone(), slow(false));
                std::thread::spawn(move || {
                    go.wait();
                    held(addr, None, &body)
                })
            })
            .collect();
        wait_for("two requests in flight", || a.api.requests().len() == 2);
        wait_for("one of them on the peer", || b.api.requests().len() == 1);
        let here = a.api.requests().iter().filter(|r| r.peer.is_none()).count();
        assert_eq!(here, 1, "round {round}: {:?}", a.api.requests());
        for r in a.api.requests() {
            assert!(a.api.cancel(&r.id));
        }
        for t in pair {
            let (st, body) = joined(&format!("round {round}: the answers to the two cancelled requests"), t);
            assert_eq!(st, 499, "round {round}: {body}");
        }
        wait_for("both machines idle again", || {
            a.api.requests().is_empty() && b.api.requests().is_empty()
        });
    }

    // A conversation (named by its client) that started on the peer, this machine being busy,
    // goes back there when this machine is idle again; a request without the name runs here.
    let quick = json!({"model": "sd3", "prompt": "a fox", "size": "64x64", "steps": 2, "seed": 1}).to_string();
    let named = |body: &str| request_as(addr, "POST", "/v1/images/generations", Some("X-Session-Id: ses_1\r\n".into()), body);
    let forwarded = || a.api.status()["peers"][0]["forwarded"].as_u64().unwrap();
    let node_id = |addr, key| json_of(&request(addr, "GET", "/v1/cluster/models?view=members", key, "").1)["self"].take();
    let local_id = node_id(addr, None);
    let peer_id = node_id(b.addr(), Some("link"));
    assert!(local_id.is_string() && peer_id.is_string() && local_id != peer_id);
    let hold = spawn(slow(false));
    wait_for("a request denoising here", || running(&a.api) == 1 && b.api.requests().is_empty());
    let n = forwarded();
    let (status, body) = named(&quick);
    assert_eq!(status, 200);
    let result = json_of(&body);
    assert_eq!(result["data"][0]["node_id"], peer_id);
    assert_eq!(result["data"][0]["seed"], 1);
    assert_eq!(forwarded(), n + 1, "this machine was busy");
    for r in a.api.requests() {
        assert!(a.api.cancel(&r.id));
    }
    assert_eq!(joined("the answer to the request that held this machine", hold).0, 499);
    wait_for("this machine idle", || a.api.requests().is_empty());
    assert_eq!(named(&quick).0, 200);
    assert_eq!(forwarded(), n + 2, "the conversation's machine");
    let (status, body) = request(addr, "POST", "/v1/images/generations", None, &quick);
    assert_eq!(status, 200);
    assert_eq!(json_of(&body)["data"][0]["node_id"], local_id);
    assert_eq!(forwarded(), n + 2, "no conversation: this machine first");

    // The peer goes away while this machine is busy: the next request, sent to the peer (the
    // front has not found out yet), runs here instead once this machine is free.
    let hold = spawn(slow(false));
    wait_for("a request denoising here", || running(&a.api) == 1);
    b.stop();
    let fallback = spawn(quick.clone());
    // (Back from the peer, which refuses the connection: until then it is shown as sent there.
    // The peer's server used to take up to two seconds to stop, for the connection the front
    // kept to it, and the front's poll had found it gone before this request came.)
    wait_for("the second request waiting here", || {
        let reqs = a.api.requests();
        reqs.len() == 2 && reqs.iter().all(|r| r.peer.is_none())
    });
    assert_eq!(a.api.status()["peers"][0]["up"], false);
    assert!(a.api.requests().iter().all(|r| r.peer.is_none()));
    let running_id = a.api.requests().into_iter().find(|r| r.step.is_some_and(|s| s.0 > 0)).unwrap().id;
    assert!(a.api.cancel(&running_id));
    assert_eq!(joined("the answer to the request that held this machine", hold).0, 499);
    let (st, body) = joined("the answer to the request that came back from the peer", fallback);
    assert_eq!(st, 200, "{body}");
    std::fs::remove_dir_all(&dir).ok();
}

/// A request this server sent to the peer and that has ended here is not taken for somebody
/// else's while the peer still lists it (a cancel, a client that left: the peer stops at its
/// next step, and may be asked for its state before that). The front heard the peer in that
/// moment, the peer is idle since: of two requests arriving together it takes one.
///
/// The moment is made here with a request sent to the peer under the front's name, which the
/// front does not count: what a request it has dropped is to it.
#[test]
fn a_request_ended_here_is_not_another_servers() {
    let _over = watchdog("a_request_ended_here_is_not_another_servers");
    let dir = oxinfer::testdir::path("cluster-sd3-ended");
    oxinfer::sd3::tiny::write_tiny_release(&dir).unwrap();
    let m = dir.display();
    let b = node(&format!("api_key=link; local_admin=0; model=sd3={m},device=cpu"));
    let a = node(&format!("model=sd3={m},device=cpu; peer={},key=link", b.addr()));
    let (addr, peer) = (a.addr(), b.addr());
    let slow = json!({"model": "sd3", "prompt": "a fox", "size": "256x256", "steps": 100000, "seed": 1, "stream": false}).to_string();
    let spawn = |to: SocketAddr, headers: Option<String>| {
        let body = slow.clone();
        std::thread::spawn(move || held(to, headers, &body))
    };
    let running = |api: &Arc<Api>| api.requests().into_iter().filter(|r| r.step.is_some_and(|s| s.0 > 0)).count();

    // One request here and one on the peer, which says whose it is.
    let first = spawn(addr, None);
    wait_for("the first request denoising here", || running(&a.api) == 1);
    let second = spawn(addr, None);
    wait_for("the second request denoising on the peer", || running(&b.api) == 1);
    let name = b.api.requests()[0].origin.clone().expect("the name the front gave its request");
    let front = name.rsplit_once('-').unwrap().0.to_string();
    let said = json_of(&request(peer, "GET", "/v1/cluster", Some("link"), "").1);
    assert_eq!(said["models"][0]["requests"], 1, "{said}");
    assert_eq!(said["models"][0]["forwarded"], json!({front.as_str(): 1}), "{said}");
    // One more of the front's on the peer, that the front does not count.
    let stray = spawn(
        peer,
        Some(format!("Authorization: Bearer link\r\nX-Oxinfer-Forwarded: {front}-0\r\n")),
    );
    wait_for("the stray request on the peer", || b.api.requests().len() == 2);
    for r in a.api.requests() {
        assert!(a.api.cancel(&r.id));
    }
    let (first, second) = (
        joined("the answer to the request cancelled here", first),
        joined("the answer to the request cancelled on its way to the peer", second),
    );
    assert_eq!((first.0, second.0), (499, 499), "{} / {}", first.1, second.1);
    wait_for("only the stray request left", || {
        a.api.requests().is_empty() && b.api.requests().len() == 1
    });
    // The front hears the peer now: one request there, its own by the name, none in its count.
    a.api.refresh_peers();
    assert_eq!(a.api.status()["peers"][0]["inflight"], 0);
    // The peer stops it; the front is not told before its next poll.
    let id = b.api.requests()[0].id.clone();
    assert!(b.api.cancel(&id));
    assert_eq!(joined("the answer to the stray request the peer cancelled", stray).0, 499);
    wait_for("the peer idle", || b.api.requests().is_empty());

    // Two requests arriving together: one each.
    let go = Arc::new(std::sync::Barrier::new(2));
    let pair: Vec<_> = (0..2)
        .map(|_| {
            let (go, body) = (go.clone(), slow.clone());
            std::thread::spawn(move || {
                go.wait();
                held(addr, None, &body)
            })
        })
        .collect();
    wait_for("two requests in flight", || a.api.requests().len() == 2);
    wait_for("one of them on the peer", || b.api.requests().len() == 1);
    let here = a.api.requests().iter().filter(|r| r.peer.is_none()).count();
    assert_eq!(here, 1, "{:?}", a.api.requests());
    for r in a.api.requests() {
        assert!(a.api.cancel(&r.id));
    }
    for t in pair {
        assert_eq!(joined("the answers to the two cancelled requests", t).0, 499);
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// A model no machine lists goes to the machine with the memory for it; a profile always to the
/// machine that has it.
#[test]
fn models_on_request_and_profiles() {
    let _over = watchdog("models_on_request_and_profiles");
    // A repo in the cache both machines read (its weights are not real: loading it fails, on
    // the machine that was chosen).
    let base = oxinfer::testdir::path("cluster-auto");
    let _ = std::fs::remove_dir_all(&base);
    let m = base.join("hub/org--model");
    std::fs::create_dir_all(&m).unwrap();
    std::fs::write(m.join("config.json"), r#"{"model_type": "bert"}"#).unwrap();
    std::fs::write(m.join("modules.json"), "[]").unwrap();
    std::fs::write(m.join("model.safetensors"), vec![0u8; 3 << 20]).unwrap();
    let cache = format!("cache_dir={}; auto_models=1", base.join("hub").display());
    let embed = json!({"model": "org/model", "input": "hi"}).to_string();
    let listed = |n: &Node| n.api.models().iter().any(|(id, ..)| id == "org/model");
    {
        // The front has no memory for it, the peer has.
        let b = node(&format!("api_key=k; local_admin=0; {cache}"));
        let a = node(&format!("{cache}; memory_gb=0.001; peer={},key=k", b.addr()));
        let (st, body) = request(a.addr(), "POST", "/v1/embeddings", None, &embed);
        assert_eq!(st, 500, "{body}");
        assert!(body.contains("load org/model"), "{body}");
        assert!(listed(&b) && !listed(&a));
    }
    {
        // Both have: the front takes it.
        let b = node(&format!("api_key=k; local_admin=0; {cache}"));
        let a = node(&format!("{cache}; peer={},key=k", b.addr()));
        let (st, body) = request(a.addr(), "POST", "/v1/embeddings", None, &embed);
        assert_eq!(st, 500, "{body}");
        assert!(listed(&a) && !listed(&b));
    }
    {
        // Neither has: the last machine's refusal.
        let b = node(&format!("api_key=k; local_admin=0; {cache}; memory_gb=0.001"));
        let a = node(&format!("{cache}; memory_gb=0.001; peer={},key=k", b.addr()));
        let (st, body) = request(a.addr(), "POST", "/v1/embeddings", None, &embed);
        assert_eq!(st, 507, "{body}");
        assert!(!listed(&a) && !listed(&b));
    }

    // Profiles: `p1` exists on the peer only, `p2` nowhere (it is then the front's).
    let dir = tiny_chat("profiles");
    let (la, lb) = (base.join("learn-a"), base.join("learn-b"));
    std::fs::create_dir_all(lb.join("both/p1")).unwrap();
    let mdl = format!("model=both={},device=cpu", dir.display());
    let b = node(&format!("api_key=k; local_admin=0; {mdl}; learn_dir={}", lb.display()));
    let a = node(&format!(
        "api_key=k; local_admin=0; {mdl}; learn_dir={}; peer={}",
        la.display(),
        b.addr()
    ));
    let chat = |model: &str| {
        let body = json!({"model": model, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}).to_string();
        let (st, body) = request(a.addr(), "POST", "/v1/chat/completions", Some("k"), &body);
        assert_eq!(st, 200, "{model}: {body}");
    };
    let forwarded = || a.api.status()["peers"][0]["forwarded"].as_u64().unwrap();
    for n in 1..=3 {
        chat("both@p1");
        assert_eq!(forwarded(), n, "both@p1 runs where the profile is");
    }
    for _ in 0..3 {
        chat("both@p2");
    }
    assert_eq!(forwarded(), 3, "both@p2 stays on the front");
    assert!(la.join("both/p2").is_dir() && !lb.join("both/p2").exists());
    assert!(!la.join("both/p1").exists());
    drop((a, b));
    std::fs::remove_dir_all(&base).ok();
    std::fs::remove_dir_all(&dir).ok();
}

/// A conversation keeps the date of its first turn on whichever machine runs it (Muse
/// Glimmer, whose chat template writes the date). A front server without the model sends it to
/// one of two that have it: two days later the second turn goes to the machine that holds the
/// conversation, which renders the prompt of that turn on the first day, reuses its cache and
/// gives that day's reply; that machine gone, the third turn runs on the other one, which
/// never saw the conversation and dates it as the front server says it started
/// (`X-Oxinfer-Conversation-Time`): the prompt and the reply of a server that ran all three
/// turns on the first day. A new conversation on the later day has the later date.
#[test]
fn a_conversation_keeps_its_date_on_another_machine() {
    let _over = watchdog("a_conversation_keeps_its_date_on_another_machine");
    let dir = oxinfer::testdir::path("cluster-kept-date");
    oxinfer::glimmer::tiny::write_engine_model(&dir).unwrap();
    let m = dir.display();
    let noon = {
        let t = 1_800_000_000;
        let (now, _, _, _) = oxinfer::tools::local_at(t);
        let secs = |r: std::ops::Range<usize>| now[r].parse::<i64>().unwrap();
        t - (secs(11..13) * 3600 + secs(14..16) * 60 + secs(17..19)) + 12 * 3600
    };
    let user = |text: &str| json!({"role": "user", "content": text});
    // One request: the prompt's tokens, what the cache held of it, the reply with its log
    // probabilities, the reply's text.
    let ask = |addr: SocketAddr, convo: &[Value]| {
        let mut messages = vec![json!({"role": "system", "content": "You answer briefly."})];
        messages.extend(convo.iter().cloned());
        let req = json!({"model": "g", "messages": messages, "max_tokens": 6, "temperature": 0,
            "return_token_ids": true, "logprobs": true, "top_logprobs": 5});
        let (st, body) = request(addr, "POST", "/v1/chat/completions", Some("link"), &req.to_string());
        assert_eq!(st, 200, "{body}");
        let v = json_of(&body);
        let choice = &v["choices"][0];
        (
            v["prompt_token_ids"].clone(),
            v["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap(),
            json!([choice["token_ids"], choice["logprobs"]]),
            choice["message"]["content"].as_str().unwrap_or_default().to_string(),
        )
    };
    let member = |clock: &oxinfer::clock::PromptClock| {
        node_dated(
            "127.0.0.1:0",
            &format!("api_key=link; local_admin=0; model=g={m},device=cpu"),
            clock,
        )
    };
    let next = |convo: &mut Vec<Value>, reply: &str, text: &str| {
        convo.push(json!({"role": "assistant", "content": reply}));
        convo.push(user(text));
    };

    // One server, one day: the three turns.
    let clock = oxinfer::clock::PromptClock::at(noon);
    let mut alone = member(&clock);
    let mut convo = vec![user("Name a famous library.")];
    let first = ask(alone.addr(), &convo);
    next(&mut convo, &first.3, "And another one?");
    let second = ask(alone.addr(), &convo);
    next(&mut convo, &second.3, "And a third?");
    let mut third = ask(alone.addr(), &convo);
    assert!(second.1 > 0 && third.1 > 0, "{} {}", second.1, third.1);
    // (Another conversation on the first day, for the one that opens so on a later day.)
    let other = ask(alone.addr(), &[user("Name a famous bridge.")]);
    alone.stop();
    drop(alone);

    // Three servers, three days.
    let clock = oxinfer::clock::PromptClock::at(noon);
    let mut members = [member(&clock), member(&clock)];
    let front = node_dated(
        "127.0.0.1:0",
        &format!(
            "api_key=link; local_admin=0; peer={},key=link; peer={},key=link",
            members[0].addr(),
            members[1].addr()
        ),
        &clock,
    );
    let forwarded = |i: usize| front.api.status()["peers"][i]["forwarded"].as_u64().unwrap();
    let mut convo = vec![user("Name a famous library.")];
    assert!(ask(front.addr(), &convo) == first, "the first turn");
    let held = (0..2).find(|&i| forwarded(i) == 1).unwrap();
    clock.set(noon + 2 * 86400);
    next(&mut convo, &first.3, "And another one?");
    let before = forwarded(held);
    assert!(ask(front.addr(), &convo) == second, "the second turn, two days later");
    assert_eq!(forwarded(held), before + 1, "the second turn did not go where the conversation is");
    // A new conversation that day, on either machine: the later date.
    let new = ask(front.addr(), &[user("Name a famous bridge.")]);
    assert!(new.0 != other.0, "a new conversation two days later has the first day's prompt");
    assert_eq!(new.0.as_array().map(Vec::len), other.0.as_array().map(Vec::len));
    // The machine that holds the conversation goes away: the other one takes its third turn.
    clock.set(noon + 3 * 86400);
    members[held].stop();
    next(&mut convo, &second.3, "And a third?");
    let moved = ask(front.addr(), &convo);
    assert!(forwarded(1 - held) >= 1, "{}", front.api.status()["peers"]);
    // (What that machine's cache holds is another conversation's, or nothing.)
    third.1 = moved.1;
    assert!(
        moved.0 == third.0,
        "the third turn's prompt, on a machine that never saw the conversation"
    );
    assert!(
        moved == third,
        "the third turn's reply, on a machine that never saw the conversation"
    );
    std::fs::remove_dir_all(&dir).ok();
}
