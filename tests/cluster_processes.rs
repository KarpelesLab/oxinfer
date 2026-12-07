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

/// Requests one member forwards to a second, where they wait for the model's one session,
/// move on from there to a third member once that one has a copy: sent on twice in all, and
/// answered by the third; the first member sent none there itself. A burst of 40 requests of
/// a tiny chat model, each of which takes its session for about half a second.
#[test]
fn a_forwarded_request_moves_on_between_processes() {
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
    b.wait("ten of them wait on b", || {
        b.own_entry("m")
            .is_some_and(|m| m["queued"].as_u64().is_some_and(|q| q >= N as u64 / 4))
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
