//! A cluster of separate `oxinfer serve` processes on loopback ports (docs/cluster.md): each
//! with its own state directory, model cache and secret, made one cluster by joins over HTTP,
//! with tiny random checkpoints on the CPU. The processes run with the tests' short intervals
//! (`OXINFER_CLUSTER_FAST=1`); what makes one member faster than another is the CPU rates
//! written to its `speed.json`, which a member publishes and the others' placement reads.
//!
//! What runs in one process in `src/server/cluster/tests.rs` is shown here across processes:
//! a loaded model that moves to a much faster member, and a request one member forwarded that
//! moves on from the member it waits on to a third.

#![cfg(feature = "server")]

mod isolate;

use serde_json::{Value, json};
use std::io::{Read, Write};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

/// A member: an `oxinfer serve` process of its own.
struct Member {
    name: &'static str,
    child: Child,
    http: SocketAddr,
    dir: PathBuf,
}

impl Member {
    /// Starts `oxinfer serve` on a free loopback port, a member of a cluster of its own, with
    /// its state, model cache and log in `dir`, and `args` besides.
    fn start(name: &'static str, dir: &Path, args: &[&str]) -> Member {
        std::fs::create_dir_all(dir).unwrap();
        let (http, cluster) = (free_port(), free_port());
        let log = std::fs::File::create(dir.join("serve.log")).unwrap();
        let child = Command::new(env!("CARGO_BIN_EXE_oxinfer"))
            .arg("serve")
            .args(["--host", "127.0.0.1", "--port", &http.to_string()])
            .args(["--cluster", "--cluster-dir", &dir.join("state").display().to_string()])
            .args(["--cluster-listen", &format!("127.0.0.1:{cluster}")])
            .args(["--learn-dir", "none", "--no-update-check", "--no-auto-update"])
            .args(args)
            .env("OXINFER_CLUSTER_FAST", "1")
            // These tiny models fit one worker. Giving every process a full set of
            // decode workers makes the measured link cost include CPU contention.
            .env("OXINFER_DECODE_THREADS", "1")
            // (Nothing of this machine's caches, tokens or keys.)
            .env("OXINFER_CACHE", dir.join("hub"))
            .env("HF_HOME", dir.join("hf"))
            .env_remove("HF_TOKEN")
            .env_remove("OXINFER_CLUSTER_SECRET")
            .env_remove("OXINFER_API_KEY")
            .stdin(Stdio::null())
            .stdout(log.try_clone().unwrap())
            .stderr(log)
            .spawn()
            .unwrap();
        let m = Member {
            name,
            child,
            http: SocketAddr::from(([127, 0, 0, 1], http)),
            dir: dir.to_path_buf(),
        };
        m.wait("its HTTP port answers", || {
            std::net::TcpStream::connect(m.http).is_ok() && request(m.http, "GET", "/v1/cluster/hello", "").0 == 200
        });
        m
    }

    /// Waits for `ok`, at most two minutes; then fails with this member's log.
    fn wait(&self, what: &str, mut ok: impl FnMut() -> bool) {
        let t0 = Instant::now();
        while !ok() {
            if t0.elapsed() > Duration::from_secs(120) {
                panic!("{}: {what}: not after 120 s\n{}", self.name, self.log());
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    fn log(&self) -> String {
        std::fs::read_to_string(self.dir.join("serve.log")).unwrap_or_default()
    }

    fn view(&self) -> Value {
        let (status, body) = request(self.http, "GET", "/v1/cluster", "");
        assert_eq!(status, 200, "{}: {body}", self.name);
        serde_json::from_str(&body).unwrap()
    }

    fn id(&self) -> String {
        self.view()["cluster"]["id"].as_str().unwrap().to_string()
    }

    /// This member's row of the map another member keeps.
    fn row_of(&self, other: &Member) -> Option<Value> {
        let id = other.id();
        self.view()["cluster"]["members"]
            .as_array()?
            .iter()
            .find(|m| m["id"] == id.as_str())
            .cloned()
    }

    fn sees_up(&self, other: &Member) -> bool {
        self.row_of(other).is_some_and(|m| m["state"] == "up")
    }

    /// The requests this member sent to `other`.
    fn forwarded_to(&self, other: &Member) -> u64 {
        self.row_of(other).and_then(|m| m["forwarded"].as_u64()).unwrap_or(0)
    }

    /// Joins the cluster of `other` (its HTTP address and secret).
    fn join(&self, other: &Member) {
        let (status, body) = request(other.http, "POST", "/v1/cluster/secret", "{}");
        assert_eq!(status, 200, "{body}");
        let secret = serde_json::from_str::<Value>(&body).unwrap()["secret"]
            .as_str()
            .unwrap()
            .to_string();
        let body = json!({"addr": other.http.to_string(), "secret": secret}).to_string();
        let (status, out) = request(self.http, "POST", "/v1/cluster/join", &body);
        assert_eq!(status, 200, "{}: {out}", self.name);
    }

    /// Model `id` as this member tells the others of it: whether it is loaded, its requests
    /// and those that wait for a session (`/v1/models` lists the cluster's).
    fn own_entry(&self, id: &str) -> Option<Value> {
        self.view()["models"].as_array()?.iter().find(|m| m["id"] == id).cloned()
    }

    fn loaded(&self, id: &str) -> bool {
        self.own_entry(id).is_some_and(|m| m["loaded"] == true)
    }

    /// Whether this member's map has model `id` loaded on `other`.
    fn knows_loaded(&self, other: &Member, id: &str) -> bool {
        self.row_of(other)
            .and_then(|r| r["models"].as_array().cloned())
            .is_some_and(|ms| ms.iter().any(|m| m["id"] == id))
    }
}

impl Drop for Member {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        if std::thread::panicking() {
            eprintln!("---- {} ----\n{}", self.name, self.log());
        }
    }
}

/// A directory of this test's, removed when dropped.
struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Scratch {
        let dir = std::env::temp_dir().join(format!("oxinfer-cluster-proc-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Scratch(dir)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// One test at a time: the split's test times tokens to tens of microseconds, which another
/// test's burst of requests on the same cores would swamp.
fn one_at_a_time() -> std::sync::MutexGuard<'static, ()> {
    static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

/// A loopback port nothing listens on.
fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

/// One HTTP/1.1 request; the status and the body (chunks joined).
fn request(addr: SocketAddr, method: &str, path: &str, body: &str) -> (u16, String) {
    let Ok(mut s) = std::net::TcpStream::connect(addr) else {
        return (0, String::new());
    };
    // (Generous: a burst of 40 answers that each take their session for half a second here
    // waits 90 s and more on a slow 4-core CI runner.)
    let _ = s.set_read_timeout(Some(Duration::from_secs(300)));
    write!(
        s,
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut raw = Vec::new();
    let _ = s.read_to_end(&mut raw);
    let text = String::from_utf8_lossy(&raw).into_owned();
    let Some((head, rest)) = text.split_once("\r\n\r\n") else {
        return (0, text);
    };
    let status = head.split(' ').nth(1).and_then(|s| s.parse().ok()).unwrap_or(0);
    if !head.to_ascii_lowercase().contains("transfer-encoding: chunked") {
        return (status, rest.to_string());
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
    (status, out)
}

/// The CPU rates a member is taken to stream weights at (GB/s, every format), as its own
/// measurement would leave them in `speed.json` of its state directory.
fn write_rates(dir: &Path, gbps: f64) {
    let state = dir.join("state");
    std::fs::create_dir_all(&state).unwrap();
    std::fs::write(
        state.join("speed.json"),
        json!({"key": "test", "cpu_gbps": vec![gbps; 7]}).to_string(),
    )
    .unwrap();
}

/// The moments the tokens of a streamed greedy answer to `prompt` arrived.
fn token_times(addr: SocketAddr, model: &str, prompt: &str) -> Vec<Instant> {
    let body = json!({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 200,
        "temperature": 0,
        "stream": true,
    })
    .to_string();
    let mut s = std::net::TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(120))).unwrap();
    s.set_nodelay(true).unwrap();
    write!(
        s,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let (mut times, mut buf, mut seen) = (Vec::new(), [0u8; 65536], String::new());
    loop {
        let n = s.read(&mut buf).unwrap_or(0);
        if n == 0 {
            break;
        }
        let now = Instant::now();
        seen.push_str(&String::from_utf8_lossy(&buf[..n]));
        // (Each event that carries a piece of the answer is a token.)
        while let Some(i) = seen.find("\n\n") {
            let event: String = seen.drain(..i + 2).collect();
            if event.contains("\"content\":\"") && !event.contains("\"content\":\"\"") {
                times.push(now);
            }
        }
    }
    times
}

/// Seconds a decoded token takes: over each streamed answer, from its second token to its last
/// (several tokens may come in one read: the ends of a long answer are what counts), the median
/// over answers to a few prompts, three times each.
fn per_token_secs(addr: SocketAddr, model: &str) -> f64 {
    let mut each = Vec::new();
    for prompt in ["hello there", "tell me a story", "what is the weather like", "count to ten", "abc"] {
        for _ in 0..3 {
            let t = token_times(addr, model, prompt);
            if t.len() >= 40 {
                each.push((t[t.len() - 1] - t[1]).as_secs_f64() / (t.len() - 2) as f64);
            }
        }
    }
    assert!(each.len() >= 5, "enough long answers to time: {}", each.len());
    each.sort_by(f64::total_cmp);
    each[each.len() / 2]
}

fn chat(addr: SocketAddr, model: &str, text: &str) -> (u16, String) {
    let body = json!({
        "model": model,
        "messages": [{"role": "user", "content": text}],
        "max_tokens": 8,
        "temperature": 0,
    });
    request(addr, "POST", "/v1/chat/completions", &body.to_string())
}

/// A chat model loaded on a member that another member, idle and far faster by its published
/// rates, would run: the other loads it, the first unloads its copy, and a request asked of
/// the first is answered by the other. Nothing moves back.
#[test]
fn a_loaded_model_moves_to_a_faster_process() {
    let _serial = one_at_a_time();
    let tmp = Scratch::new("migrate");
    let model = tmp.0.join("model");
    oxinfer::inkling::tiny::write_tiny(&model, 5).unwrap();
    let (slow, fast) = (tmp.0.join("slow"), tmp.0.join("fast"));
    // (A thousand times as fast: far past the factor of two, whatever the tiny model's costs
    // per layer make of the rates.)
    write_rates(&slow, 0.1);
    write_rates(&fast, 100.0);
    let spec = format!("m={},device=cpu,parallel=1", model.display());
    let a = Member::start("slow", &slow, &["--no-auto-models", "--model", &spec, "--preload"]);
    let b = Member::start("fast", &fast, &["--auto-models"]);
    b.join(&a);
    a.wait("each sees the other up", || a.sees_up(&b) && b.sees_up(&a));
    a.wait("m is loaded here", || a.loaded("m"));
    b.wait("the faster member loads m", || b.loaded("m"));
    a.wait("the slower member unloads its copy", || !a.loaded("m"));
    a.wait("nothing is moving any more", || a.view()["moving"] == json!({}));
    a.wait("a knows b has m", || a.knows_loaded(&b, "m"));
    let before = a.forwarded_to(&b);
    let (status, out) = chat(a.http, "m", "hello");
    assert_eq!(status, 200, "{out}");
    assert!(
        serde_json::from_str::<Value>(&out).unwrap()["choices"][0]["message"]["content"].is_string(),
        "{out}"
    );
    assert_eq!(
        a.forwarded_to(&b),
        before + 1,
        "what is asked of the slower member goes to the faster"
    );
    assert!(a.log().contains("moves to"), "{}", a.log());
    // Nothing moves back (the faster member is the faster), nor is loaded again here.
    std::thread::sleep(Duration::from_secs(4));
    assert!(b.loaded("m") && !a.loaded("m"));
}

/// Check the placement, the actual layer cut and the greedy reply across processes.
/// Return the estimated link time and the measured end-to-end overhead in ms per token.
fn check_split() -> (f64, f64) {
    let _serial = one_at_a_time();
    let tmp = Scratch::new("split");
    let model = tmp.0.join("q");
    oxinfer::qwen::tiny::write(&model, false, false).unwrap();
    // The whole model in one process: what a token costs without the link.
    let alone = Member::start(
        "alone",
        &tmp.0.join("alone"),
        &[
            "--no-auto-models",
            "--model",
            &format!("q={},device=cpu,prompt_cache=none", model.display()),
            "--preload",
        ],
    );
    let answer = |addr| {
        let (status, body) = chat(addr, "q", "tell me a story");
        assert_eq!(status, 200, "{body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        assert!(v["usage"]["completion_tokens"].as_u64().is_some_and(|n| n > 0), "{body}");
        v["choices"][0].clone()
    };
    let reference = answer(alone.http);
    let whole = per_token_secs(alone.http, "q");
    drop(alone);
    let spec = format!("q={},device=cpu,memory_gb=1,prompt_cache=none", model.display());
    let (fd, td) = (tmp.0.join("front"), tmp.0.join("tail"));
    // (The same rates: the share is the memory's.)
    write_rates(&fd, 50.0);
    write_rates(&td, 50.0);
    let a = Member::start("front", &fd, &["--no-auto-models", "--memory-gb", "0.3", "--model", &spec]);
    let b = Member::start("tail", &td, &["--no-auto-models", "--memory-gb", "0.9", "--model", &spec]);
    b.join(&a);
    a.wait("each sees the other up", || a.sees_up(&b) && b.sees_up(&a));
    let placement = || {
        let (status, body) = request(a.http, "GET", "/v1/cluster/models", "");
        assert_eq!(status, 200, "{body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        v["models"]
            .as_array()
            .and_then(|ms| ms.iter().find(|m| m["id"] == "q").cloned())
            .map(|m| m["placement"]["options"][0].clone())
            .unwrap_or(Value::Null)
    };
    a.wait("the placement is a split over a measured link", || {
        let o = placement();
        o["split"] == true && o["link"]["measured"] == true && o["link"]["bytes_per_sec"].as_u64().is_some()
    });
    let o = placement();
    assert_eq!(o["members"][0]["self"], true, "{o}");
    let share = o["share"].as_f64().unwrap();
    let est_ms = o["link"]["per_token_ms"].as_f64().unwrap();
    assert_eq!(answer(a.http), reference, "split and whole greedy answers differ");
    let split = per_token_secs(a.http, "q");
    // The cut made is the share placed: layers 0..1 of 4 here.
    let tails = b.view()["tails"].clone();
    let from = tails[0]["from"].as_u64().expect("the worker must hold the tail");
    assert!((1..4).contains(&from), "both members must run layers: {tails}");
    assert_eq!(from, (share * 4.0).round() as u64, "share {share}, tails {tails}");
    // The estimator uses the measured round trip plus the row and logits at the
    // measured bandwidth. The API rounds to the nearest microsecond.
    let rtt_ms = o["link"]["rtt_us"].as_f64().unwrap() / 1e3;
    let bps = o["link"]["bytes_per_sec"].as_f64().unwrap();
    let bytes = (oxinfer::qwen::tiny::H + oxinfer::qwen::tiny::VOCAB) * size_of::<f32>();
    let expected_ms = rtt_ms + bytes as f64 * 1e3 / bps;
    assert!((est_ms - expected_ms).abs() <= 0.000_501, "expected {expected_ms} ms: {o}");
    let link_ms = (split - whole) * 1e3;
    eprintln!(
        "whole {:.3} ms a token, split {:.3} ms: overhead {link_ms:.3} ms, estimated link {est_ms:.3} ms ({o})",
        whole * 1e3,
        split * 1e3
    );
    (est_ms, link_ms)
}

#[test]
fn a_split_costs_what_its_estimate_says() {
    check_split();
}

/// Subtracting two separate wall-clock measurements includes scheduling and
/// contention on the host. Keep the strict latency check for an idle machine.
#[test]
#[ignore = "requires an idle host for microsecond latency comparisons"]
fn split_latency_on_an_idle_host() {
    let (est_ms, link_ms) = check_split();
    assert!(
        est_ms >= link_ms / 3.0 - 0.05 && est_ms <= link_ms * 3.0 + 0.05,
        "split overhead per token: {link_ms:.3} ms, estimated link {est_ms:.3} ms"
    );
}

/// Requests one member forwards to a second, where they wait for the model's one session,
/// move on from there to a third member once that one has a copy: sent on twice in all, and
/// answered by the third; the first member sent none there itself. A burst of 40 requests of
/// a tiny chat model, each of which takes its session for about half a second.
#[test]
fn a_forwarded_request_moves_on_between_processes() {
    let _serial = one_at_a_time();
    const N: usize = 40;
    let tmp = Scratch::new("onward");
    let model = tmp.0.join("model");
    oxinfer::inkling::tiny::write_tiny(&model, 5).unwrap();
    let spec = format!("m={},device=cpu,parallel=1", model.display());
    // a lists nothing and takes nothing on request: what it is asked goes to b.
    let a = Member::start("front", &tmp.0.join("a"), &["--no-auto-models", "--workers", "64"]);
    let b = Member::start(
        "holder",
        &tmp.0.join("b"),
        &["--no-auto-models", "--workers", "64", "--model", &spec, "--preload"],
    );
    let c = Member::start("third", &tmp.0.join("c"), &["--no-auto-models"]);
    b.join(&a);
    c.join(&a);
    a.wait("everyone sees everyone", || {
        a.sees_up(&b) && b.sees_up(&a) && a.sees_up(&c) && c.sees_up(&a) && b.sees_up(&c) && c.sees_up(&b)
    });
    b.wait("m is loaded on b", || b.loaded("m"));
    a.wait("a knows b has m", || a.knows_loaded(&b, "m"));
    // (The same question each time: an answer of about 700 tokens, half a second.)
    let answer = |addr, _| {
        let body = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 2000, "temperature": 0});
        request(addr, "POST", "/v1/chat/completions", &body.to_string())
    };
    let asked: Vec<_> = (0..N)
        .map(|i| {
            let addr = a.http;
            std::thread::spawn(move || answer(addr, i))
        })
        .collect();
    // A late client could go straight to c if the front hasn't routed the whole
    // burst. Count finished clients before sampling b's active requests so a
    // reply finishing between the two observations can't count twice.
    b.wait("all requests reached b and at least ten are queued", || {
        let finished = asked.iter().filter(|t| t.is_finished()).count();
        b.own_entry("m")
            .is_some_and(|m| m["requests"] == N - finished && m["queued"].as_u64().is_some_and(|q| q >= N as u64 / 4))
    });
    // c loads a copy: requests that wait on b go there, sent on by b.
    let body = json!({"model": model.display().to_string(), "id": "m", "options": "device=cpu,parallel=1", "member": "self"});
    let (status, out) = request(c.http, "POST", "/v1/cluster/models/load", &body.to_string());
    assert_eq!(status, 200, "{out}");
    for t in asked {
        let (status, out) = t.join().unwrap();
        assert_eq!(status, 200, "{out}");
        assert!(
            serde_json::from_str::<Value>(&out).unwrap()["choices"][0]["message"]["content"].is_string(),
            "{out}"
        );
    }
    assert!(c.loaded("m"));
    let moved = b.forwarded_to(&c);
    assert!(moved >= 1, "b sent on requests that waited there: {moved}\n{}", b.log());
    assert!(b.log().contains("a request waiting here goes to"), "{}", b.log());
    assert_eq!(a.forwarded_to(&c), 0, "a sent none to c");
    a.wait("a counts all as sent to b", || a.forwarded_to(&b) == N as u64);
    eprintln!("{moved} of {N} requests moved on from b to c");
}

/// An `oxinfer serve` process on the state directory `state`, on a free loopback port, with
/// its log in `dir`: `flags` say whether it is asked to be a member.
struct Plain {
    child: Child,
    http: SocketAddr,
    log: PathBuf,
}

impl Plain {
    fn start(dir: &Path, name: &str, state: &Path, flags: &[&str]) -> Plain {
        let http = free_port();
        let path = dir.join(format!("{name}.log"));
        let log = std::fs::File::create(&path).unwrap();
        let child = Command::new(env!("CARGO_BIN_EXE_oxinfer"))
            .arg("serve")
            .args(["--host", "127.0.0.1", "--port", &http.to_string()])
            .args(["--cluster-dir", &state.display().to_string()])
            .args(["--keys-dir", "none", "--learn-dir", "none", "--tls-dir", "none"])
            .args(["--no-update-check", "--no-auto-update"])
            .args(flags)
            .env("OXINFER_CLUSTER_FAST", "1")
            .env("OXINFER_DECODE_THREADS", "1")
            .env("OXINFER_CACHE", dir.join("hub"))
            .env("HF_HOME", dir.join("hf"))
            .env_remove("HF_TOKEN")
            .env_remove("OXINFER_CLUSTER_SECRET")
            .env_remove("OXINFER_API_KEY")
            .stdin(Stdio::null())
            .stdout(log.try_clone().unwrap())
            .stderr(log)
            .spawn()
            .unwrap();
        Plain {
            child,
            http: SocketAddr::from(([127, 0, 0, 1], http)),
            log: path,
        }
    }

    fn log(&self) -> String {
        std::fs::read_to_string(&self.log).unwrap_or_default()
    }

    /// Waits for `ok`, at most two minutes; then fails with the log.
    fn wait(&mut self, what: &str, mut ok: impl FnMut(&mut Plain) -> bool) {
        let t0 = Instant::now();
        while !ok(self) {
            if t0.elapsed() > Duration::from_secs(120) {
                panic!("{what}: not after 120 s\n{}", self.log());
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    fn up(mut self) -> Plain {
        self.wait("its HTTP port answers", |p| {
            assert!(p.child.try_wait().unwrap().is_none(), "the server ended\n{}", p.log());
            request(p.http, "GET", "/v1/cluster/hello", "").0 == 200
        });
        self
    }

    fn cluster(&self) -> Value {
        let (status, body) = request(self.http, "GET", "/v1/cluster", "");
        assert_eq!(status, 200, "{body}");
        serde_json::from_str::<Value>(&body).unwrap()["cluster"].clone()
    }
}

impl Drop for Plain {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        if std::thread::panicking() {
            eprintln!("---- {} ----\n{}", self.log.display(), self.log());
        }
    }
}

/// The files of a directory: their names and bytes. The lock file is listed by name only:
/// Windows refuses to read a file another process holds a lock on, and it is empty anyway.
fn files(dir: &Path) -> std::collections::BTreeMap<String, Vec<u8>> {
    std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap())
        .map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            let bytes = if name == "member.lock" {
                Vec::new()
            } else {
                std::fs::read(e.path()).unwrap()
            };
            (name, bytes)
        })
        .collect()
}

/// A second `oxinfer serve` on the machine of a running member, on the member's state
/// directory and with no cluster flag (a test server started beside the real one): it takes
/// no part in the cluster, says so in one line, answers its requests, and the state
/// directory's files stay what they were, to the byte. With `--cluster` it does not start.
/// When the member has ended, a server started the same way is that member again.
#[test]
fn a_second_process_on_a_state_directory_stays_out() {
    let _serial = one_at_a_time();
    let tmp = Scratch::new("member");
    let model = tmp.0.join("model");
    oxinfer::inkling::tiny::write_tiny(&model, 5).unwrap();
    let spec = format!("m={},device=cpu,parallel=1", model.display());
    let state = tmp.0.join("state");
    std::fs::create_dir_all(&state).unwrap();
    std::fs::write(
        state.join("speed.json"),
        json!({"key": "test", "cpu_gbps": vec![1.0; 7]}).to_string(),
    )
    .unwrap();
    // The member, and another on a directory of its own that joins it.
    let first = Plain::start(&tmp.0, "first", &state, &["--cluster"]).up();
    let mut other = Plain::start(&tmp.0, "other", &tmp.0.join("other-state"), &["--cluster"]).up();
    let (status, body) = request(first.http, "POST", "/v1/cluster/secret", "{}");
    assert_eq!(status, 200, "{body}");
    let secret = serde_json::from_str::<Value>(&body).unwrap()["secret"]
        .as_str()
        .unwrap()
        .to_string();
    let (status, body) = request(
        other.http,
        "POST",
        "/v1/cluster/join",
        &json!({"addr": first.http.to_string(), "secret": secret}).to_string(),
    );
    assert_eq!(status, 200, "{body}");
    let id = first.cluster()["id"].as_str().unwrap().to_string();
    let two_up = |p: &Plain| {
        let c = p.cluster();
        c["members"]
            .as_array()
            .is_some_and(|m| m.len() == 2 && m.iter().all(|m| m["state"] == "up"))
    };
    other.wait("the two see each other", |o| two_up(o) && two_up(&first));
    let other_id = other.cluster()["id"].as_str().unwrap().to_string();
    other.wait("the member's state file names the other", |_| {
        std::fs::read_to_string(state.join("state.json")).is_ok_and(|s| s.contains(&other_id))
    });
    std::thread::sleep(Duration::from_secs(2));
    let before = files(&state);
    assert_eq!(
        before.keys().map(String::as_str).collect::<Vec<_>>(),
        ["member.lock", "speed.json", "state.json"]
    );

    // A server beside it, as a test of something else starts one: no cluster flag.
    let second = Plain::start(&tmp.0, "second", &state, &["--model", &spec]).up();
    let c = second.cluster();
    assert_eq!(c["enabled"], false, "{c}");
    assert!(c["listen"].is_null(), "{c}");
    assert_ne!(c["id"], id.as_str(), "{c}");
    assert!(c["in_use"].as_str().is_some_and(|w| w.contains("member.lock")), "{c}");
    let log = second.log();
    assert_eq!(log.matches("takes no part in that cluster").count(), 1, "{log}");
    assert!(log.contains("--cluster-dir") && !log.contains("[cluster: node"), "{log}");
    let (status, out) = chat(second.http, "m", "hello");
    assert_eq!(status, 200, "{out}");
    assert!(
        serde_json::from_str::<Value>(&out).unwrap()["choices"][0]["message"]["content"].is_string(),
        "{out}"
    );
    // Nor does `oxinfer cluster enable` (or the GUI) make it one while the member runs.
    let (status, out) = request(second.http, "POST", "/v1/cluster/enable", "{}");
    assert!(status >= 400 && out.contains("--cluster-dir"), "{status} {out}");
    // With --cluster it is an error, and no server.
    let mut third = Plain::start(&tmp.0, "third", &state, &["--cluster"]);
    third.wait("it ends", |p| p.child.try_wait().unwrap().is_some());
    assert!(!third.child.try_wait().unwrap().unwrap().success());
    assert!(
        third.log().contains("member.lock") && third.log().contains("--cluster-dir"),
        "{}",
        third.log()
    );
    // The cluster is the two it was, and the directory as it was.
    std::thread::sleep(Duration::from_secs(2));
    assert!(two_up(&first) && two_up(&other), "{} {}", first.cluster(), other.cluster());
    assert!(files(&state) == before, "the state directory is as it was");
    drop(second);
    drop(third);

    // The member ends (killed: the lock goes with the process): the next server on its
    // directory, started with no flag, is the member.
    drop(first);
    let again = Plain::start(&tmp.0, "again", &state, &[]).up();
    let c = again.cluster();
    assert_eq!((c["enabled"].as_bool(), c["id"].as_str()), (Some(true), Some(id.as_str())), "{c}");
    assert!(c["in_use"].is_null(), "{c}");
    other.wait("the two see each other again", |o| two_up(o) && two_up(&again));
}
