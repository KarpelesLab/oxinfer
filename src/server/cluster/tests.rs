//! Several servers of this process on loopback ports, made a cluster: joining, the map, a
//! member that goes and comes back, routing, placement, versions, a model split by itself, and
//! a member that cannot be dialed (reverse links).
//! Tiny random checkpoints on the CPU; short intervals (`ClusterOptions::fast`).

#[path = "fd_tests.rs"]
mod fd;
#[path = "files_tests.rs"]
mod files;
#[path = "hf_token_tests.rs"]
mod hf_token;
#[path = "member_tests.rs"]
mod member;
#[path = "stall_tests.rs"]
mod stall;
#[path = "wake_tests.rs"]
mod wake;

use super::super::{Api, ServerOptions, http};
use serde_json::{Value, json};
use std::io::{Read, Write};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

struct Node {
    api: Arc<Api>,
    http: Option<http::Running>,
    dir: PathBuf,
}

impl Node {
    /// Where to reach the server (a listener on every address: over loopback, as `0.0.0.0` is
    /// not an address to connect to on Windows).
    fn addr(&self) -> SocketAddr {
        let mut a = self.http.as_ref().unwrap().addr();
        if a.ip().is_unspecified() {
            a.set_ip(std::net::Ipv4Addr::LOCALHOST.into());
        }
        a
    }

    fn id(&self) -> String {
        self.api.cluster.node_id()
    }

    /// Stops the server as a process that exits would.
    fn stop(&mut self) {
        // (What a test made its requests wait at: they go on, and end.)
        *super::lock(&self.api.hang) = None;
        for r in self.api.requests() {
            self.api.cancel(&r.id);
        }
        self.api.stop_cluster();
        if let Some(h) = self.http.take() {
            h.stop().unwrap();
        }
    }

    fn cluster(&self) -> Value {
        let (status, body) = request(self.addr(), "GET", "/v1/cluster", "");
        assert_eq!(status, 200, "{body}");
        serde_json::from_str(&body).unwrap()
    }

    /// A member of this node's map, by node id.
    fn sees(&self, id: &str) -> Option<Value> {
        self.cluster()["cluster"]["members"]
            .as_array()?
            .iter()
            .find(|m| m["id"] == id)
            .cloned()
    }

    fn secret(&self) -> String {
        let (status, body) = request(self.addr(), "POST", "/v1/cluster/secret", "{}");
        assert_eq!(status, 200, "{body}");
        json_of(&body)["secret"].as_str().unwrap().to_string()
    }

    fn join(&self, other: &Node) {
        let body = json!({"addr": other.addr().to_string(), "secret": other.secret()}).to_string();
        let (status, out) = request(self.addr(), "POST", "/v1/cluster/join", &body);
        assert_eq!(status, 200, "{out}");
    }
}

impl Drop for Node {
    fn drop(&mut self) {
        self.stop();
    }
}

static NEXT: AtomicUsize = AtomicUsize::new(0);

fn state_dir(tag: &str) -> PathBuf {
    // A node can be stopped and started again from the same state. Keep the root
    // until the test thread exits, after all its nodes and model mappings drop.
    thread_local! {
        static ROOT: super::super::keys::tests::TempDir = super::super::keys::tests::TempDir::new("cluster-state");
    }
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    ROOT.with(|root| root.0.join(format!("{tag}-{n}")))
}

/// The options of a test's node on the state directory `dir`.
fn options(dir: &std::path::Path, opts: &str, tune: impl FnOnce(&mut ServerOptions)) -> ServerOptions {
    let mut o = ServerOptions::from_pairs(opts).unwrap();
    o.set("listen", "127.0.0.1:0").unwrap();
    // (`OXINFER_TEST_LOG=1`: the nodes say what they do, and a test that fails shows it.)
    let log = std::env::var_os("OXINFER_TEST_LOG").is_some_and(|v| v == "1");
    o.set("log", if log { "1" } else { "0" }).unwrap();
    o.set("learn_dir", "none").unwrap();
    o.set("update_check", "0").unwrap();
    o.cluster.enabled = true;
    o.cluster.fast = true;
    o.cluster.dir = Some(dir.to_path_buf());
    // Every node counts a request's time without progress on the tests' clock: the time it
    // waits where a test makes it wait, and none of what the machine takes to compute. (On
    // four cores shared with a hundred busy threads a tiny split model was seen to say
    // nothing for 121 s and 181 s, the limits of a server as it comes, and its requests were
    // cancelled: no test here is about that.)
    o.watch.hook_clock = true;
    tune(&mut o);
    o
}

fn node_in(dir: PathBuf, opts: &str, tune: impl FnOnce(&mut ServerOptions)) -> Node {
    let api = Api::new(options(&dir, opts, tune)).unwrap();
    // Every node of these tests runs any model as fast as its hardware says, to the others
    // and to itself: the same figure for all of them, which are one machine. (Not what a tiny
    // model was seen to reach on each, which is what the machine had to spare at that moment:
    // the placement would then send a request away from the member that has the model loaded.)
    super::place::TEST_SPEEDS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((api.cluster.node_id(), 1.0));
    let http = http::start(api.clone()).unwrap();
    Node {
        api,
        http: Some(http),
        dir,
    }
}

fn node(tag: &str, opts: &str) -> Node {
    node_in(state_dir(tag), opts, |_| {})
}

/// How long a test waits for the whole answer to one request: far longer than any answer of
/// these tests takes on a busy machine (the longest waits on purpose for some seconds), and an
/// end to a test whose server never answers.
const ANSWER_DEADLINE: Duration = Duration::from_secs(300);

/// The answer to a request sent on `s`, to its end (`Connection: close`): a server that does
/// not end it within [`ANSWER_DEADLINE`] fails the test, with what was asked and what came.
fn read_reply(s: &mut std::net::TcpStream, method: &str, path: &str) -> Vec<u8> {
    let t0 = Instant::now();
    let mut raw = Vec::new();
    let mut buf = [0u8; 16 << 10];
    loop {
        let left = ANSWER_DEADLINE.saturating_sub(t0.elapsed());
        assert!(
            !left.is_zero(),
            "{method} {path}: no end of the answer after {ANSWER_DEADLINE:?} ({} bytes came: {:?})",
            raw.len(),
            String::from_utf8_lossy(&raw[..raw.len().min(400)])
        );
        s.set_read_timeout(Some(left.min(Duration::from_secs(1)))).unwrap();
        match s.read(&mut buf) {
            Ok(0) => return raw,
            Ok(n) => raw.extend_from_slice(&buf[..n]),
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut | std::io::ErrorKind::Interrupted
                ) => {}
            Err(e) => panic!("{method} {path}: {e} after {} bytes", raw.len()),
        }
    }
}

fn request(addr: SocketAddr, method: &str, path: &str, body: &str) -> (u16, String) {
    let mut s = std::net::TcpStream::connect(addr).unwrap();
    write!(
        s,
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let raw = read_reply(&mut s, method, path);
    let text = String::from_utf8_lossy(&raw).into_owned();
    let (head, rest) = text.split_once("\r\n\r\n").unwrap();
    let status = head.split(' ').nth(1).unwrap().parse().unwrap();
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

fn json_of(body: &str) -> Value {
    serde_json::from_str(body).unwrap_or_else(|e| panic!("{e}: {body}"))
}

/// Waits for `ok`. (The limit is what ends a test that would never end, not a time anything
/// is expected to take: ten minutes, since two were passed on a machine busy enough, by a
/// model that was being unloaded.)
fn wait_for(what: &str, mut ok: impl FnMut() -> bool) {
    let t0 = Instant::now();
    while !ok() {
        assert!(t0.elapsed() < Duration::from_secs(600), "{what}: not after 600 s");
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// Waits until each of `nodes` has answered `n` more exchanges of other members: for what must
/// not happen over some rounds of gossip (a pause of a given length is no round at all on a
/// machine too busy to make one).
fn exchanges(nodes: &[&Node], n: u64) {
    let heard = |x: &Node| x.api.cluster.gossip_in.load(Ordering::Relaxed);
    let from: Vec<u64> = nodes.iter().map(|x| heard(x)).collect();
    wait_for("more exchanges between the members", || {
        nodes.iter().zip(&from).all(|(x, f)| heard(x) >= *f + n)
    });
}

fn up(n: &Node, other: &Node) -> bool {
    n.sees(&other.id()).is_some_and(|m| m["state"] == "up")
}

fn tiny_chat(tag: &str) -> PathBuf {
    let dir = state_dir(tag);
    crate::inkling::tiny::write_tiny(&dir, 5).unwrap();
    dir
}

fn chat(addr: SocketAddr, model: &str, text: &str) -> (u16, String) {
    let body = json!({
        "model": model,
        "messages": [{"role": "user", "content": text}],
        "max_tokens": 12,
        "temperature": 0,
    });
    request(addr, "POST", "/v1/chat/completions", &body.to_string())
}

/// A node joins by one member's address and its secret; a third joins the second and the
/// first learns of it from the others; each address is measured; a member that stops is shown
/// down, and is back, the same node, when it starts again on its state.
#[test]
fn join_gossip_down_and_back() {
    let a = node("a", "");
    let b = node("b", "");
    let mut c = node("c", "");
    // Each starts with a secret of its own, and alone.
    assert_ne!(a.secret(), b.secret());
    assert_eq!(a.cluster()["cluster"]["members"].as_array().unwrap().len(), 1);
    b.join(&a);
    assert_eq!(a.secret(), b.secret());
    wait_for("a and b see each other", || up(&a, &b) && up(&b, &a));
    // c is given b only.
    c.join(&b);
    wait_for("everyone sees everyone", || up(&a, &c) && up(&c, &a) && up(&b, &c) && up(&c, &b));
    // The map: a working, preferred address with its measurements, and the member's own figures.
    wait_for("the link to c is measured", || {
        a.sees(&c.id()).is_some_and(|m| {
            m["links"].as_array().is_some_and(|l| {
                l.iter()
                    .any(|x| x["preferred"] == true && x["rtt_us"].as_u64().is_some() && x["bytes_per_sec"].as_u64().is_some_and(|b| b > 0))
            })
        })
    });
    let view = a.cluster();
    let t = &view["cluster"]["totals"];
    assert_eq!(
        (t["members"]["total"].as_u64(), t["members"]["up"].as_u64()),
        (Some(3), Some(3)),
        "{t}"
    );
    let m = a.sees(&c.id()).unwrap();
    assert_eq!(m["version"], env!("CARGO_PKG_VERSION"));
    assert!(m["device"]["backend"].is_string() && m["load"]["requests"].is_u64(), "{m}");
    if crate::platform::total_memory().is_some() {
        assert!(
            m["memory"]["total"].as_u64().unwrap() > 0 && t["memory"]["total"].as_u64().unwrap() >= m["memory"]["total"].as_u64().unwrap()
        );
    }
    assert!(view["cluster"]["members"][0]["self"] == true && view["cluster"]["members"][0]["id"] == a.id());
    // The members' endpoints are not for clients; the port is told without a key.
    assert_eq!(request(a.addr(), "GET", "/v1/cluster/ping", "").0, 403);
    assert_eq!(request(a.addr(), "POST", "/v1/cluster/gossip", "{}").0, 403);
    let hello = json_of(&request(a.addr(), "GET", "/v1/cluster/hello", "").1);
    assert!(hello["cluster_port"].as_u64().is_some());

    // c stops: down for the others. It starts again on its state: the same node, up again.
    let (c_id, c_dir) = (c.id(), c.dir.clone());
    c.stop();
    wait_for("c is seen down", || {
        a.sees(&c_id).is_some_and(|m| m["state"] == "down") && b.sees(&c_id).is_some_and(|m| m["state"] == "down")
    });
    assert_eq!(a.cluster()["cluster"]["totals"]["members"]["down"], 1);
    // Each of its addresses says why, and since when: it answered before, and fails now.
    wait_for("a says what c's address last did", || {
        a.sees(&c_id).is_some_and(|m| {
            m["links"].as_array().is_some_and(|l| {
                !l.is_empty()
                    && l.iter().all(|x| {
                        x["ok"] == false
                            && x["error"].is_string()
                            && x["ok_secs"].is_u64()
                            && x["tried_secs"].is_u64()
                            && x["fails"].as_u64().is_some_and(|f| f > 0)
                    })
            })
        })
    });
    let c2 = node_in(c_dir, "", |_| {});
    assert_eq!(c2.id(), c_id);
    assert_eq!(c2.secret(), a.secret());
    wait_for("c is back", || up(&a, &c2) && up(&b, &c2) && up(&c2, &a) && up(&c2, &b));

    // b leaves: forgotten by the others, alone again with a new secret.
    let b_id = b.id();
    assert_eq!(request(b.addr(), "POST", "/v1/cluster/leave", "{}").0, 200);
    wait_for("b is forgotten", || a.sees(&b_id).is_none() && c2.sees(&b_id).is_none());
    assert_ne!(b.secret(), a.secret());
    // (An exchange that was under way when it left may still be in its view for a moment.)
    wait_for("b is alone", || b.cluster()["cluster"]["members"].as_array().unwrap().len() == 1);
    // And it stays forgotten (the others' views do not bring it back).
    exchanges(&[&a, &c2], 3);
    assert!(a.sees(&b_id).is_none() && c2.sees(&b_id).is_none());
    assert_eq!(b.cluster()["cluster"]["members"].as_array().unwrap().len(), 1);
}

/// A node with another secret is refused, with a message that says so, and nothing changes.
#[test]
fn another_secret_is_refused() {
    let a = node("a", "");
    let b = node("b", "");
    let before = b.secret();
    let wrong = super::Secret::generate().to_text();
    let body = json!({"addr": a.addr().to_string(), "secret": wrong}).to_string();
    let (status, out) = request(b.addr(), "POST", "/v1/cluster/join", &body);
    assert_eq!(status, 400, "{out}");
    assert!(out.contains("different cluster secret"), "{out}");
    assert_eq!(b.secret(), before);
    assert!(a.sees(&b.id()).is_none() && b.sees(&a.id()).is_none());
    // Not a secret at all.
    let body = json!({"addr": a.addr().to_string(), "secret": "hunter2"}).to_string();
    assert_eq!(request(b.addr(), "POST", "/v1/cluster/join", &body).0, 400);
    // A server that was never told to take part has no cluster port, and says so.
    let mut o = ServerOptions::from_pairs("listen=127.0.0.1:0; log=0; learn_dir=none").unwrap();
    o.cluster.dir = Some(state_dir("off"));
    let api = Api::new(o).unwrap();
    assert!(!api.cluster.enabled());
    assert!(super::hello(&api)["cluster_port"].is_null());
    assert!(!api.cluster.dir.exists(), "a server outside any cluster writes no cluster state");
}

/// A member that holds the cluster's secret and knows nobody is told one address: it dials it
/// with the secret it has (none is in the request), says who answered, and the two are members
/// of each other from then on, the address kept in the state file. An address where nothing
/// answers, or a server of another cluster, is an error that changes nothing. The endpoint is
/// the operator's: not a user key's, not another member's.
#[test]
fn connect_to_an_address() {
    let a = node("a", "");
    let secret = a.secret();
    // c has a's secret (it was given an address nothing answers at), and has met nobody.
    let c = node_in(state_dir("c"), "", |o| {
        o.cluster.join = Some("127.0.0.1:1".into());
        o.cluster.secret = Some(secret.clone());
    });
    assert_eq!(c.secret(), secret);
    assert!(c.sees(&a.id()).is_none() && a.sees(&c.id()).is_none());
    let connect = |n: &Node, addr: &str, key: Option<&str>| {
        request_as(n.addr(), "POST", "/v1/cluster/connect", &json!({"addr": addr}).to_string(), key)
    };
    // Nothing answers; no address; a server with another secret; this node itself.
    let (status, out) = connect(&c, "127.0.0.1:1", None);
    assert_eq!(status, 400, "{out}");
    assert_eq!(request(c.addr(), "POST", "/v1/cluster/connect", "{}").0, 400);
    let other = node("other", "");
    let (status, out) = connect(&c, &other.addr().to_string(), None);
    assert_eq!(status, 400, "{out}");
    assert!(out.to_string().contains("different cluster secret"), "{out}");
    let (status, out) = connect(&c, &c.addr().to_string(), None);
    assert_eq!(status, 400, "{out}");
    assert!(out.to_string().contains("is this node"), "{out}");
    assert_eq!(c.cluster()["cluster"]["members"].as_array().unwrap().len(), 1);
    assert_eq!(c.secret(), secret);
    // A user key may not; a member may not either (asked over a cluster link, below).
    let user = make_key(&c, "u", "user", None);
    let (status, out) = connect(&c, &a.addr().to_string(), Some(&user));
    assert_eq!(status, 403, "{out}");
    assert!(c.sees(&a.id()).is_none());
    // a's HTTP address: a answers, and is named.
    // (The machine's name is read before and after: macOS changes what `gethostname` gives
    // while a machine runs, "Marks-Mac-Studio" one moment and "MarksMacStudio" the next.)
    let named_before = super::super::web::hostname();
    let (status, out) = connect(&c, &a.addr().to_string(), None);
    assert_eq!(status, 200, "{out}");
    let port = a.cluster()["cluster"]["listen"].as_str().unwrap().to_string();
    assert_eq!(out["connected"], port, "{out}");
    assert_eq!(out["member"]["id"], a.id(), "{out}");
    assert_eq!(out["member"]["known"], false, "{out}");
    let named = out["member"]["name"].as_str().map(str::to_string);
    assert!(named == named_before || named == super::super::web::hostname(), "{out}");
    // Neither the request's answer nor anything else of it holds the secret.
    assert!(!out.to_string().contains(&secret));
    wait_for("c and a see each other", || up(&c, &a) && up(&a, &c));
    wait_for("the address is in c's state file", || {
        std::fs::read_to_string(c.dir.join("state.json"))
            .ok()
            .and_then(|t| serde_json::from_str::<Value>(&t).ok())
            .is_some_and(|v| {
                v["members"].as_array().is_some_and(|m| {
                    m.iter()
                        .any(|m| m["id"] == a.id() && m["addrs"].as_array().is_some_and(|x| x.contains(&json!(port))))
                })
            })
    });
    // Again, by the cluster port: the same member, known now.
    let (status, out) = connect(&c, &port, None);
    assert_eq!(status, 200, "{out}");
    assert_eq!(
        (&out["member"]["id"], &out["member"]["known"]),
        (&json!(a.id()), &json!(true)),
        "{out}"
    );
    // Not for a member to ask of another.
    assert!(
        a.api
            .cluster
            .rpc(&c.id(), "POST", "/v1/cluster/connect", &json!({"addr": port}))
            .is_none()
    );
}

/// Local routing consumes the same placement information as a remote observer, including
/// an unrelated model that could be unloaded and a repo advertised under a local alias.
#[test]
fn local_placement_keeps_residents_and_both_cache_names() {
    use super::super::{ApiRequest, Output, peer};
    let dir = tiny_chat("placement");
    let m = dir.display();
    let opts = format!("model=here={m},device=cpu; model=idle={m},device=cpu; model=cold={m},device=cpu");
    let api = Api::new(options(&state_dir("local-info"), &opts, |o| o.cluster.fast = false)).unwrap();
    let body = json!({"model":"idle","messages":[{"role":"user","content":"hi"}],"max_tokens":1});
    let out = api.handle(&ApiRequest::new(
        "POST",
        "/v1/chat/completions",
        Some("application/json"),
        body.to_string().into_bytes(),
    ));
    assert!(matches!(&out, Output::Full(r) if r.status == 200), "{out:?}");
    let c = &api.cluster;
    let disk = json!([
        {"model":"unrelated","arch":"other"},
        {"model":"org/files:Q4_K_M","arch":"glimmer"},
        {"model":"here","arch":"alias"},
    ]);
    *super::lock(&c.disk) = Some((Instant::now(), Arc::new(disk.clone())));
    let seq = c.seq.load(Ordering::Relaxed);
    let small = peer::placement_json(&api, "here", "org/files:Q4_K_M");
    assert_eq!(seq, c.seq.load(Ordering::Relaxed));
    assert_eq!(small["disk"], json!([disk[1], disk[2]]));
    assert_eq!(small["models"].as_array().unwrap().len(), 2);
    let full = peer::node_json(&api);
    assert_eq!(full["disk"], disk);
    let arch = |node| super::place::arch_in(node, "here", "org/files:Q4_K_M");
    assert_eq!(arch(&small).as_deref(), Some("glimmer"));
    assert_eq!(arch(&small), arch(&full));
    let resident = |v: &Value| {
        let n = super::place::Node::of("local", v, true);
        (n.evictable, n.vram_idle, n.reserved, n.held, n.limit, n.requests, n.gpu_name)
    };
    assert!(resident(&full).0 > 0);
    assert_eq!(resident(&small), resident(&full));
}

#[test]
#[ignore = "local cluster state benchmark"]
fn local_placement_bench() {
    use super::super::peer;
    let api = Api::new(options(&state_dir("info-bench"), "", |o| o.cluster.fast = false)).unwrap();
    for files in [0, 50, 500] {
        let disk = (0..files)
            .map(|i| {
                json!({"model":format!("repo/{i}"), "kind":"chat",
            "arch":"qwen4", "bytes": 29_612_982_752u64, "capabilities":["text","image-input","tools"]})
            })
            .collect();
        *super::lock(&api.cluster.disk) = Some((Instant::now(), Arc::new(disk)));
        for full in [true, false, false, true] {
            let start = Instant::now();
            for _ in 0..500 {
                let v = if full {
                    peer::node_json(&api)
                } else {
                    peer::placement_json(&api, "chat", "repo/13")
                };
                std::hint::black_box(v);
            }
            eprintln!("{files} files, full={full}, {:.1} us", start.elapsed().as_secs_f64() * 2e3);
        }
    }
}

/// A request for a model goes to the member that has it; among members that would have to
/// load it, to one whose memory it fits in.
#[test]
fn routing_and_placement() {
    let dir = tiny_chat("route");
    let m = dir.display();
    let a = node("a", &format!("model=only-a={m},device=cpu; model=big={m},device=cpu"));
    // On b the model "big" is said to take more than b's budget.
    let b = node("b", &format!("memory_gb=1; model=big={m},device=cpu,memory_gb=4"));
    b.join(&a);
    wait_for("a and b see each other", || up(&a, &b) && up(&b, &a));
    // b's list is the union, each model with the members that list it.
    let models = json_of(&request(b.addr(), "GET", "/v1/models", "").1);
    let only_a = models["data"]
        .as_array()
        .unwrap()
        .iter()
        .find(|x| x["id"] == "only-a")
        .expect("only-a is listed on b");
    assert_eq!(only_a["nodes"].as_array().unwrap().len(), 1);
    // Previewing a fresh request through b points to a and leaves both models cold.
    let preview = |body| post(b.addr(), "/v1/cluster/models/route", body);
    assert_eq!(preview(json!({})).0, 400);
    assert_eq!(preview(json!({"model":"  "})).0, 400);
    let (status, unknown) = preview(json!({"model":"org/unlisted"}));
    assert_eq!(status, 200);
    assert_eq!(unknown["candidates"], json!([]));
    let (status, plan) = preview(json!({"model":"only-a"}));
    assert_eq!(status, 200, "{plan}");
    assert_eq!(plan["candidates"][0]["id"], a.id());
    assert_eq!(plan["candidates"][0]["state"], "load");
    assert_eq!(plan["candidates"][0]["available"], 0);
    assert!(a.api.models().iter().all(|x| !x.2));
    // Asked of b, run by a.
    let (status, out) = chat(b.addr(), "only-a", "hello");
    assert_eq!(status, 200, "{out}");
    assert!(json_of(&out)["choices"][0]["message"]["content"].is_string());
    wait_for("a says it is loaded", || {
        a.cluster()["models"]
            .as_array()
            .unwrap()
            .iter()
            .any(|x| x["id"] == "only-a" && x["loaded"] == true)
    });
    assert!(b.api.models().iter().all(|x| !x.2), "nothing was loaded on b");
    // A client of b discovers the exact alias and the member running it
    // through MCP. An MCP tool call follows the same route as direct chat.
    let call = |name: &str, args: Value| {
        let body = json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":name,"arguments":args}});
        let (status, out) = request(b.addr(), "POST", "/mcp", &body.to_string());
        assert_eq!(status, 200, "{out}");
        let v = json_of(&out);
        assert!(v["result"]["structuredContent"].is_object(), "{out}");
        v["result"]["structuredContent"].clone()
    };
    wait_for("MCP sees only-a loaded on a", || {
        let v = call("oxinfer_models", json!({"model":"only-a","loaded":true}));
        v["models"][0]["id"] == "only-a" && v["models"][0]["loaded_on"] == json!([a.id()])
    });
    let answer = call("oxinfer_chat", json!({"model":"only-a","prompt":"hello","max_tokens":3}));
    assert!(answer["choices"][0]["message"]["content"].is_string(), "{answer}");
    assert!(b.api.models().iter().all(|x| !x.2));
    // Streamed too.
    let body = json!({"model": "only-a", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 6, "stream": true});
    let (status, out) = request(b.addr(), "POST", "/v1/chat/completions", &body.to_string());
    assert_eq!(status, 200);
    assert!(out.contains("data: [DONE]"), "{out}");
    // "big" is listed on both and loaded on neither: it fits a, not b, so b sends it to a.
    let (status, out) = chat(b.addr(), "big", "hello");
    assert_eq!(status, 200, "{out}");
    assert!(a.api.models().iter().any(|x| x.0 == "big" && x.2), "big was loaded on a");
    assert!(b.api.models().iter().all(|x| !x.2), "and not on b");
    // The load's figures reach the cluster view: tokens were produced on a.
    wait_for("a's tokens are counted", || {
        b.sees(&a.id())
            .is_some_and(|m| m["load"]["tokens_total"].as_u64().is_some_and(|n| n > 0))
    });
    wait_for("the loaded models reach the totals", || {
        let view = b.cluster();
        let models = view["cluster"]["totals"]["models"].as_array().unwrap();
        models.iter().any(|x| x["id"] == "big" && x["split"] == false)
    });
}

/// Members of different oxinfer versions work together; the newest is preferred; the older one
/// drains and updates once idle, when its settings allow, and is only passed over when not.
#[test]
fn versions_drain_and_upgrade() {
    let dir = tiny_chat("versions");
    let m = dir.display();
    let opts = format!("model=m={m},device=cpu");
    let old = node_in(state_dir("old"), &opts, |o| o.cluster.version = Some("0.0.7".into()));
    let new = node_in(state_dir("new"), &opts, |o| o.cluster.version = Some("0.0.9".into()));
    // The old one may not update itself yet.
    let called = Arc::new(AtomicUsize::new(0));
    let seen_draining = Arc::new(std::sync::Mutex::new(None::<String>));
    old.api
        .cluster
        .auto
        .set_updater(Err("updates are turned off".into()), Arc::new(|_| unreachable!()));
    new.join(&old);
    wait_for("the two versions see each other", || up(&old, &new) && up(&new, &old));
    assert_eq!(new.sees(&old.id()).unwrap()["version"], "0.0.7");
    assert_eq!(old.sees(&new.id()).unwrap()["version"], "0.0.9");
    // Both list the model, neither has it loaded: asked of the old member, it runs on the new.
    let (status, out) = chat(old.addr(), "m", "hello");
    assert_eq!(status, 200, "{out}");
    assert!(new.api.models().iter().any(|x| x.0 == "m" && x.2), "the newer member took the load");
    assert!(old.api.models().iter().all(|x| !x.2));
    // The old member says why it stays behind.
    wait_for("the old member is shown blocked", || {
        let u = new.sees(&old.id()).map(|m| m["upgrade"].clone()).unwrap_or_default();
        u["state"] == "blocked" && u["can"] == false && u["newest"] == "0.0.9"
    });
    assert!(new.sees(&old.id()).unwrap()["state"] == "up");
    // Allowed to: it drains first (the new member sees it, and stops sending it work), then
    // runs the updater, once.
    let (called2, seen2) = (called.clone(), seen_draining.clone());
    let (new_api, old_id) = (new.api.clone(), old.id());
    old.api.cluster.auto.set_updater(
        Ok(()),
        Arc::new(move |_| {
            let node = crate::server::peer::node_json(&new_api);
            let view = new_api.cluster.view(&new_api, &node);
            let state = view["members"]
                .as_array()
                .unwrap()
                .iter()
                .find(|m| m["id"] == old_id.as_str())
                .map(|m| m["state"].to_string());
            *seen2.lock().unwrap() = state;
            called2.fetch_add(1, Ordering::SeqCst);
            // (No release to install in a test: as when the feed has nothing newer.)
            json!({"state": "up_to_date", "version": "0.0.7"})
        }),
    );
    wait_for("the updater ran", || called.load(Ordering::SeqCst) >= 1);
    let seen = seen_draining.lock().unwrap().clone();
    assert!(
        matches!(seen.as_deref(), Some("\"draining\"" | "\"upgrading\"")),
        "the new member saw {seen:?}"
    );
    // Nothing was installed: it stops draining and says why, and does not try again at once.
    wait_for("the old member is back in use", || {
        new.sees(&old.id())
            .is_some_and(|m| m["state"] == "up" && m["upgrade"]["state"] == "no_release")
    });
    assert_eq!(called.load(Ordering::SeqCst), 1);

    // A member whose protocol the others cannot speak is refused with a message that says so.
    let alien = node_in(state_dir("alien"), "", |o| o.cluster.protocol = Some((7, 9)));
    let body = json!({"addr": old.addr().to_string(), "secret": old.secret()}).to_string();
    let (status, out) = request(alien.addr(), "POST", "/v1/cluster/join", &body);
    assert_eq!(status, 400, "{out}");
    assert!(out.contains("incompatible cluster protocol"), "{out}");
    // A range that overlaps works, at the version both have.
    let wide = node_in(state_dir("wide"), "", |o| o.cluster.protocol = Some((1, 9)));
    wide.join(&old);
    wait_for("a wider protocol range joins", || up(&old, &wide) && up(&wide, &old));
}

/// A model that fits no member whole is split by itself between two members, gives what one
/// machine gives, ends cleanly when the other half dies, and is set up again afterwards.
#[test]
fn automatic_split() {
    let dir = state_dir("split");
    crate::qwen::tiny::write(&dir, false, false).unwrap();
    let m = dir.display();
    // One machine, the whole model: the reference.
    let alone = node("alone", &format!("model=q={m},device=cpu,prompt_cache=none"));
    let ask = |addr: SocketAddr, text: &str| {
        let body = json!({
            "model": "q",
            "messages": [{"role": "user", "content": text}],
            "max_tokens": 24,
            "temperature": 0,
            "logprobs": true,
        });
        let (status, out) = request(addr, "POST", "/v1/chat/completions", &body.to_string());
        assert_eq!(status, 200, "{out}");
        let v = json_of(&out);
        (
            v["choices"][0]["message"].clone(),
            v["choices"][0]["logprobs"].clone(),
            v["usage"]["completion_tokens"].clone(),
        )
    };
    let want: Vec<_> = ["hello there", "a second question, longer than the first one"]
        .iter()
        .map(|t| ask(alone.addr(), t))
        .collect();

    // Two members that each say the model takes 1 GB, with 0.7 GB to give: neither holds it.
    let opts = format!("memory_gb=0.7; model=q={m},device=cpu,memory_gb=1");
    let a = node("a", &opts);
    let mut b = node("b", &opts);
    b.join(&a);
    wait_for("a and b see each other", || up(&a, &b) && up(&b, &a));
    // (The link between a and b reads the same from either end, whatever a busy machine lets
    // each measure: either way round the pair would then be as fast, and a, asked, is in front,
    // here and once b is back. Measured, the pair with b in front could cost a tenth less and
    // b, not a, became the front: on Windows CI, run 47518275111, at the check of the split set
    // up again.)
    let (ia, ib) = (a.id(), b.id());
    let link = super::place::Link {
        rtt_us: 100,
        bps: Some(1_000_000_000),
        reverse: false,
    };
    super::place::TEST_LINKS.lock().unwrap().push((ia.clone(), ib.clone(), link));
    // A third member with room for the whole model, which takes models on request but does
    // not list this one (a's name for a path means nothing there): the model is still split
    // between a and b. (Of another version, so that it is not taken as the other half: the
    // members of this test share one disk.)
    let c = node_in(state_dir("c"), "memory_gb=4; auto_models=true", |o| {
        o.cluster.version = Some("0.0.1".into())
    });
    c.join(&a);
    wait_for("a and c see each other", || up(&a, &c) && up(&c, &a));
    wait_for("a knows c takes models on request", || {
        a.sees(&c.id()).is_some_and(|m| m["memory"]["budget"].as_u64().is_some())
    });
    let got: Vec<_> = ["hello there", "a second question, longer than the first one"]
        .iter()
        .map(|t| ask(a.addr(), t))
        .collect();
    // The same tokens, with the same log-probabilities to the last bit that JSON carries.
    assert_eq!(got, want);
    // It is a split: the first layers on a, the last on b; shown once, with both members.
    let view = a.cluster();
    let mine = view["models"].as_array().unwrap().iter().find(|x| x["id"] == "q").unwrap();
    assert_eq!(mine["split"]["worker"], b.id(), "{mine}");
    wait_for("b says it holds the last layers", || {
        a.sees(&b.id()).is_some_and(|m| {
            m["tails"]
                .as_array()
                .is_some_and(|t| t.iter().any(|x| x["model"] == "q" && x["front"] == a.id()))
        })
    });
    let models = a.cluster()["cluster"]["totals"]["models"].clone();
    let q: Vec<&Value> = models.as_array().unwrap().iter().filter(|x| x["id"] == "q").collect();
    assert_eq!(q.len(), 1, "{models}");
    assert!(q[0]["split"] == true && q[0]["members"].as_array().unwrap().len() == 2, "{models}");
    // Asked of the member that holds the last layers, the request goes to the front.
    wait_for("b knows a has it loaded", || {
        b.sees(&a.id())
            .is_some_and(|m| m["models"].as_array().is_some_and(|l| l.iter().any(|x| x["id"] == "q")))
    });
    assert_eq!(ask(b.addr(), "hello there"), want[0]);
    assert!(b.api.models().iter().all(|x| !x.2), "b loaded nothing as a model of its own");

    // The other half dies: a request gets an error (not a hang), and the model is unloaded.
    let (b_dir, b_id) = (b.dir.clone(), b.id());
    b.stop();
    let body = json!({"model": "q", "messages": [{"role": "user", "content": "are you there"}], "max_tokens": 8, "temperature": 0});
    // (An answer, of whatever kind, is what says it did not hang: nothing here ends a request
    // that computes, since these nodes count no time for that. How long the answer takes is
    // the machine's affair: 95 s were seen beside a hundred spinning jobs, where the limit
    // was 60 s. Ten minutes is for a request that would never end.)
    let addr = a.addr();
    let answer = fd::within(move || request(addr, "POST", "/v1/chat/completions", &body.to_string()));
    let Some((status, out)) = answer else {
        // (Not stopped: a server that is stuck does not stop either.)
        std::mem::forget((a, b));
        panic!("no answer to a request for a split model whose other half is gone");
    };
    if status == 200 {
        // A busy machine: a saw that b was gone before the request was sent (stopping b took
        // longer than a poll), the split had ended, and a, the one member left that lists the
        // model, loaded it whole and answered. Seen in two runs of four beside a hundred
        // spinning jobs, and every time when the request waits for the split's end.
        assert!(
            a.api.cluster.auto.front_of("q").is_none() && loaded(&a, "q"),
            "an answer, and not a's own: {out}; {:?}",
            a.api.models()
        );
        wait_for("a unloads its own copy", || a.api.unload("q").is_ok());
    } else {
        assert!(status >= 400, "{status} {out}");
    }
    wait_for("the split is torn down", || {
        a.api.models().iter().all(|x| !x.2) && a.api.cluster.auto.front_of("q").is_none()
    });
    // It comes back: the next request sets the split up again.
    let b2 = node_in(b_dir, &opts, |_| {});
    assert_eq!(b2.id(), b_id);
    wait_for("b is back", || up(&a, &b2) && up(&b2, &a));
    // (The first setup may still meet the dead b's connection: on Windows CI it timed out,
    // the split ended and a, the one member listing the model, loaded it whole and answered,
    // runs 51507805151 and 52000405324. That copy is let go and the split asked for again.)
    wait_for("the split works again", || {
        let body = json!({"model": "q", "messages": [{"role": "user", "content": "hello there"}], "max_tokens": 24, "temperature": 0, "logprobs": true});
        let (status, out) = request(a.addr(), "POST", "/v1/chat/completions", &body.to_string());
        let answered = status == 200 && json_of(&out)["choices"][0]["message"] == want[0].0;
        if answered && a.api.cluster.auto.front_of("q").is_none() && loaded(&a, "q") {
            let _ = a.api.unload("q");
            return false;
        }
        answered
    });
    assert_eq!(a.api.cluster.auto.front_of("q"), Some(b_id));
    // The front unloads the model: the member lets go of the last layers.
    a.api.unload("q").unwrap();
    wait_for("the last layers are unloaded", || b2.api.cluster.auto.tail_bytes() == 0);
    super::place::TEST_LINKS.lock().unwrap().retain(|l| !(l.0 == ia && l.1 == ib));
}

/// An engine of the process, outside the server's models, runs split over a cluster link
/// ([`Api::cluster_split`]) and gives the tokens and log-probabilities of the whole model.
#[test]
fn a_link_for_an_engine_of_the_process() {
    engine_link("link", false);
}

/// The same when the member that runs the last layers cannot be dialed: the split's links (and
/// the question of whether it has the files) go over its reverse links.
#[test]
fn a_split_over_reverse_links() {
    engine_link("link-reverse", true);
}

fn engine_link(tag: &str, reverse: bool) {
    use crate::engine::{Engine, EngineOptions, Flow, Message};
    let dir = state_dir(tag);
    crate::qwen::tiny::write(&dir, false, false).unwrap();
    let source = dir.to_str().unwrap();
    let a = node("a", "");
    let b = node_in(state_dir("b"), "", |o| o.cluster.deaf = reverse);
    b.join(&a);
    wait_for("a and b see each other", || up(&a, &b) && up(&b, &a));
    if reverse {
        wait_for("the reverse path to b is in use", || {
            reverse_row(&a, &b.id()).is_some_and(|l| l["preferred"] == true)
        });
    }
    // No such member: an error that says so.
    let e = a.api.cluster_split(source, &[("device", "cpu")], Some("nobody")).unwrap_err();
    assert!(e.to_string().contains("no member"), "{e}");
    let link = a.api.cluster_split(source, &[("device", "cpu")], None).unwrap();
    assert!(link.starts_with("cluster:"), "{link}");
    let run = |split: Option<&str>| {
        let mut o = EngineOptions::default();
        o.set("device", "cpu").unwrap();
        o.set("draft", "none").unwrap();
        o.set("lookup", "0").unwrap();
        if let Some(l) = split {
            o.set("split", l).unwrap();
        }
        let mut e = Engine::load(source, &o).unwrap();
        e.config_mut().max_tokens = 24;
        e.config_mut().logprobs = Some(3);
        let mut convo = vec![Message::user("Hello there, what is the weather like today?")];
        let r1 = e.chat(&convo, &mut |_| Flow::Continue).unwrap();
        convo.push(Message::assistant(r1.text.clone()));
        convo.push(Message::user("And tomorrow?"));
        let r2 = e.chat(&convo, &mut |_| Flow::Continue).unwrap();
        let bits = |r: &crate::engine::Reply| r.logprobs.iter().map(|l| l.logprob.to_bits()).collect::<Vec<_>>();
        (r1.tokens.clone(), bits(&r1), r2.tokens.clone(), bits(&r2))
    };
    let whole = run(None);
    let split = run(Some(&link));
    assert!(!whole.0.is_empty() && !whole.2.is_empty());
    assert_eq!(whole, split);
    // The member held the last layers for it, and lets go of them once the engine is gone.
    wait_for("the last layers are unloaded", || b.api.cluster.auto.tail_bytes() == 0);
}

fn post(addr: SocketAddr, path: &str, body: Value) -> (u16, Value) {
    let (status, out) = request(addr, "POST", path, &body.to_string());
    (status, json_of(&out))
}

/// `GET /v1/cluster/models` of a member, and one model of it.
fn catalogue(n: &Node) -> Value {
    let (status, body) = request(n.addr(), "GET", "/v1/cluster/models", "");
    assert_eq!(status, 200, "{body}");
    json_of(&body)
}

fn model_of(cat: &Value, id: &str) -> Option<Value> {
    cat["models"].as_array()?.iter().find(|m| m["id"] == id).cloned()
}

fn loaded(n: &Node, id: &str) -> bool {
    n.api.models().iter().any(|x| x.0 == id && x.2)
}

/// Waits for a load by hand of `id` on `n` to end, which must be with the model loaded.
fn wait_loaded(n: &Node, id: &str) {
    wait_for(&format!("{id} is loaded"), || {
        let me = n.cluster();
        let entry = me["models"].as_array().unwrap().iter().find(|m| m["id"] == id);
        assert!(entry.is_none_or(|m| m["state"] != "error"), "{entry:?}");
        loaded(n, id)
    });
}

/// From a member that has none of them: the cluster's models with where they are; a model that
/// is only in another member's cache is used through it; a load by hand goes to the member
/// that suits it, or to the member named, and says which; an unload acts where the model is;
/// the files a member has are not downloaded again; and nobody but the operator and the
/// members may ask.
#[test]
fn the_models_of_the_cluster_from_any_member() {
    let base = state_dir("models");
    let (ca, cb) = (base.join("cache-a"), base.join("cache-b"));
    std::fs::create_dir_all(&ca).unwrap();
    // In b's cache: a small chat model, and a repo whose weights are not real (its load fails,
    // on the member it was sent to).
    crate::inkling::tiny::write_tiny(&cb.join("org--small"), 5).unwrap();
    crate::sd::tiny::write_xl_pipeline(&cb.join("org--sdxl")).unwrap();
    let fake = cb.join("org--fake");
    std::fs::create_dir_all(&fake).unwrap();
    std::fs::write(fake.join("config.json"), r#"{"model_type": "bert"}"#).unwrap();
    std::fs::write(fake.join("modules.json"), "[]").unwrap();
    std::fs::write(fake.join("model.safetensors"), vec![0u8; 3 << 20]).unwrap();
    let dir = tiny_chat("models");
    let m = dir.display().to_string();
    // "big" is said to take 4 GB: more than a gives, not more than b does.
    let big = format!("model=big={m},device=cpu,memory_gb=4");
    let a = node("a", &format!("auto_models=1; memory_gb=1; cache_dir={}; {big}", ca.display()));
    let b = node(
        "b",
        &format!("auto_models=1; cache_dir={}; model=listed={m},device=cpu; {big}", cb.display()),
    );
    b.join(&a);
    wait_for("a and b see each other", || up(&a, &b) && up(&b, &a));
    let lists = |n: &Node, id: &str| n.api.models().iter().any(|x| x.0 == id);

    // The list, from the member that has none of it.
    wait_for("a lists what b has", || {
        let cat = catalogue(&a);
        ["listed", "org/small", "org/fake"].iter().all(|id| model_of(&cat, id).is_some())
    });
    let cat = catalogue(&a);
    assert_eq!(cat["self"], a.id());
    let members = cat["members"].as_array().unwrap();
    assert!(
        members.len() == 2 && members[0]["self"] == true && members[1]["id"] == b.id(),
        "{cat}"
    );
    let listed = model_of(&cat, "listed").unwrap();
    assert!(listed["listed"] == true && listed["usable"] == true, "{listed}");
    assert!(
        listed["members"][0]["id"] == b.id() && listed["members"][0]["listed"] == true,
        "{listed}"
    );
    let small = model_of(&cat, "org/small").unwrap();
    assert!(
        small["listed"] == false && small["usable"] == true && small["kind"] == "chat",
        "{small}"
    );
    assert!(small["state"] == "disk" && small["size"].as_u64().unwrap() > 0, "{small}");
    assert!(
        small["disk"].as_array().unwrap().len() == 1 && small["disk"][0]["id"] == b.id(),
        "{small}"
    );
    assert!(small["loaded"].as_array().unwrap().is_empty(), "{small}");
    assert!(small["place"]["id"] == b.id() && small["place"]["how"] == "load", "{small}");
    let image = model_of(&cat, "org/sdxl").unwrap();
    assert_eq!(
        image["capabilities"],
        json!(["text-to-image", "image-to-image", "inpainting", "size-conditioning"])
    );
    assert_eq!(image["disk"][0]["id"], b.id());
    assert_eq!(model_of(&cat, "org/fake").unwrap()["capabilities"], json!(["embeddings", "rerank"]));
    // The picker and monitor views retain the same membership and model locations.
    for view in ["members", "inventory", "picker"] {
        let (status, body) = request(a.addr(), "GET", &format!("/v1/cluster/models?view={view}"), "");
        assert_eq!(status, 200, "{body}");
        let compact = json_of(&body);
        assert_eq!(compact["downloads"], json!([]));
        for entry in members {
            let got = compact["members"]
                .as_array()
                .unwrap()
                .iter()
                .find(|v| v["id"] == entry["id"])
                .unwrap();
            for field in ["name", "self", "state", "backend", "version", "budget", "auto_models", "disk_total"] {
                assert_eq!(entry[field], got[field], "{field}: {got}");
            }
        }
        if view == "members" {
            assert_eq!(compact["models"], json!([]));
            continue;
        }
        for full in cat["models"].as_array().unwrap() {
            let quick = model_of(&compact, full["id"].as_str().unwrap()).unwrap();
            for field in [
                "kind",
                "state",
                "audio_out",
                "world_mode",
                "capabilities",
                "video_pipeline",
                "loaded",
                "loading",
                "disk",
                "listed",
                "usable",
                "split",
            ] {
                assert_eq!(quick[field], full[field], "{field}: {quick}");
            }
            for omitted in ["place", "placement", "need"] {
                assert!(quick.get(omitted).is_none(), "{omitted}: {quick}");
            }
            for field in ["members", "source", "size", "options"] {
                if view == "picker" {
                    assert_eq!(quick.get(field), full.get(field), "{field}: {quick}");
                } else {
                    assert!(quick.get(field).is_none(), "{field}: {quick}");
                }
            }
        }
    }
    // b's own list says the same, of itself.
    let theirs = model_of(&catalogue(&b), "org/small").unwrap();
    assert!(theirs["state"] == "disk_here" && theirs["place"]["self"] == true, "{theirs}");
    // (`/v1/models` stays the listed models.)
    let v1 = json_of(&request(a.addr(), "GET", "/v1/models", "").1);
    assert!(v1["data"].as_array().unwrap().iter().all(|x| x["id"] != "org/small"), "{v1}");

    // A request for a model that is only in b's cache, asked of a: b lists it and runs it (as
    // far as its weights go: they are not real).
    let embed = json!({"model": "org/fake", "input": "hi"}).to_string();
    let (status, out) = request(a.addr(), "POST", "/v1/embeddings", &embed);
    assert_eq!(status, 500, "{out}");
    assert!(out.contains("load org/fake"), "{out}");
    assert!(lists(&b, "org/fake") && !lists(&a, "org/fake"));

    // A load by hand of it, asked of a, goes to b, which has the files, and says so. (A repo
    // id is looked up on the hub by every load, and this one is on no hub: whether the load
    // then ends well depends on the network, so the test stops at where it went.)
    let (status, r) = post(
        a.addr(),
        "/v1/cluster/models/load",
        json!({"model": "org/small", "options": {"device": "cpu"}}),
    );
    assert_eq!(status, 200, "{r}");
    assert!(
        r["id"] == "org/small" && r["member"]["id"] == b.id() && r["member"]["self"] == false,
        "{r}"
    );
    assert!(r["chosen"] == false && r["how"] == "load", "{r}");
    assert!(r["why"].as_str().unwrap().contains("the files are there"), "{r}");
    assert_eq!(r["places"][0]["id"], b.id(), "{r}");
    assert!(r["places"][1]["id"] == a.id() && r["places"][1]["how"] == "download", "{r}");
    assert!(lists(&b, "org/small") && !lists(&a, "org/small"));
    wait_for("b's load of it ended", || {
        let me = b.cluster();
        let entry = me["models"].as_array().unwrap().iter().find(|x| x["id"] == "org/small").cloned();
        entry.is_some_and(|x| x["options"]["device"] == "cpu" && (x["state"] == "ready" || x["state"] == "error"))
    });
    let (status, r) = post(a.addr(), "/v1/cluster/models/unload", json!({"id": "org/small", "member": b.id()}));
    assert!(status == 200 && r["members"][0]["id"] == b.id(), "{status} {r}");

    // A model both list, that fits b and not a: asked of a, loaded on b, and reported so.
    let ask = json!({"model": m, "id": "big", "options": {"device": "cpu", "memory_gb": "4"}});
    let (status, r) = post(a.addr(), "/v1/cluster/models/load", ask);
    assert_eq!(status, 200, "{r}");
    assert!(r["member"]["id"] == b.id() && r["chosen"] == false && r["how"] == "load", "{r}");
    assert!(r["why"].as_str().unwrap().contains("it fits"), "{r}");
    let places = r["places"].as_array().unwrap();
    assert!(places[0]["id"] == b.id() && places[0]["fits"] == true, "{r}");
    assert!(places[1]["self"] == true && places[1]["fits"] == false, "{r}");
    wait_loaded(&b, "big");
    assert!(!loaded(&a, "big"));
    wait_for("a shows it loaded on b", || {
        model_of(&catalogue(&a), "big").is_some_and(|x| x["state"] == "loaded" && x["loaded"][0]["id"] == b.id())
    });
    // Used through a.
    let (status, out) = chat(a.addr(), "big", "hello");
    assert_eq!(status, 200, "{out}");
    assert!(json_of(&out)["choices"][0]["message"]["content"].is_string());
    assert!(a.api.models().iter().all(|x| !x.2), "a loaded nothing");
    // Unloaded through a, where it is.
    let (status, r) = post(a.addr(), "/v1/cluster/models/unload", json!({"id": "big"}));
    assert_eq!(status, 200, "{r}");
    assert!(r["unloaded"] == true && r["members"].as_array().unwrap().len() == 1, "{r}");
    assert!(r["members"][0]["id"] == b.id() && r["members"][0]["unloaded"] == true, "{r}");
    assert!(!loaded(&b, "big"));
    let (status, r) = post(a.addr(), "/v1/cluster/models/unload", json!({"id": "nobody/has-it"}));
    assert!(status == 404 && r["error"]["code"] == "model_not_found", "{status} {r}");

    // A path that only this member is known to have stays here; the member named is taken.
    let both = json!({"model": m, "id": "both", "options": {"device": "cpu"}});
    let (status, r) = post(a.addr(), "/v1/cluster/models/load", both.clone());
    assert_eq!(status, 200, "{r}");
    assert!(r["member"]["self"] == true && r["chosen"] == false, "{r}");
    assert!(r["places"][1]["id"] == b.id() && r["places"][1]["how"] == "missing", "{r}");
    wait_loaded(&a, "both");
    assert!(!lists(&b, "both"));
    let mut named = both.clone();
    named["member"] = json!(b.id());
    let (status, r) = post(a.addr(), "/v1/cluster/models/load", named);
    assert_eq!(status, 200, "{r}");
    assert!(r["member"]["id"] == b.id() && r["chosen"] == true, "{r}");
    assert!(r["why"].as_str().unwrap().starts_with("asked for"), "{r}");
    wait_loaded(&b, "both");
    wait_for("a shows it on both", || {
        model_of(&catalogue(&a), "both").is_some_and(|x| x["loaded"].as_array().unwrap().len() == 2 && x["state"] == "loaded_here")
    });
    // A member that is not one.
    let mut nobody = both.clone();
    nobody["member"] = json!("nobody");
    let (status, r) = post(a.addr(), "/v1/cluster/models/load", nobody);
    assert!(status == 404 && r["error"]["code"] == "member_not_found", "{status} {r}");
    // Unloaded on the member named, then wherever it still is.
    let (status, r) = post(a.addr(), "/v1/cluster/models/unload", json!({"id": "both", "member": b.id()}));
    assert!(
        status == 200 && r["members"][0]["id"] == b.id() && r["unloaded"] == true,
        "{status} {r}"
    );
    assert!(!loaded(&b, "both") && loaded(&a, "both"));
    wait_for("a knows b unloaded it", || {
        model_of(&catalogue(&a), "both").is_some_and(|x| x["loaded"].as_array().unwrap().len() == 1)
    });
    let (status, r) = post(a.addr(), "/v1/cluster/models/unload", json!({"id": "both"}));
    assert!(
        status == 200 && r["members"][0]["self"] == true && r["unloaded"] == true,
        "{status} {r}"
    );
    assert!(!loaded(&a, "both"));

    // Downloads: what a member has is not fetched again; one goes to the member named, whose
    // answer comes back (here its refusals: nothing is fetched in this test).
    let (status, r) = post(a.addr(), "/v1/cluster/models/place", json!({"model": "org/small"}));
    assert_eq!(status, 200, "{r}");
    assert!(r["load"][0]["id"] == b.id() && r["download"]["have"][0]["id"] == b.id(), "{r}");
    let to = r["download"]["places"].as_array().unwrap();
    assert!(to.len() == 1 && to[0]["self"] == true, "{r}");
    let (status, r) = post(a.addr(), "/v1/cluster/downloads", json!({"model": "org/small"}));
    assert!(status == 409 && r["error"]["code"] == "already_in_cluster", "{status} {r}");
    let (status, r) = post(a.addr(), "/v1/cluster/downloads", json!({"model": m, "member": b.id()}));
    assert_eq!(status, 400, "{r}");
    let msg = r["error"]["message"].as_str().unwrap();
    assert!(msg.starts_with("member ") && msg.contains("local path"), "{r}");
    let (status, r) = post(a.addr(), "/v1/cluster/downloads/cancel", json!({"member": b.id(), "id": "dl-none"}));
    assert_eq!(status, 404, "{r}");

    // Who may ask. What members ask of one another is not served to a client of the HTTP port.
    for path in ["load", "unload", "download", "download/cancel"] {
        let body = json!({"model": m, "id": "sneaked", "options": {"device": "cpu"}});
        let (status, r) = post(b.addr(), &format!("/v1/cluster/node/{path}"), body);
        assert_eq!(status, 403, "{path}: {r}");
    }
    assert!(!lists(&b, "sneaked"));
    // A server with an API key: not without it, for a client of the network (as a proxy asks).
    let keyed = node("keyed", &format!("api_key=k; cache_dir={}", ca.display()));
    let asks = [
        ("models/load", json!({"model": m, "id": "x", "options": {"device": "cpu"}})),
        ("models/unload", json!({"id": "listed"})),
        ("models/place", json!({"model": "org/small"})),
        ("models/route", json!({"model": "listed"})),
        ("downloads", json!({"model": "org/small", "member": "self"})),
        ("downloads/cancel", json!({"id": "dl-1"})),
    ];
    for (path, body) in &asks {
        let (status, r) = request_from_network(keyed.addr(), "POST", &format!("/v1/cluster/{path}"), &body.to_string());
        assert_eq!(status, 401, "{path}: {r}");
    }
    assert_eq!(request_from_network(keyed.addr(), "GET", "/v1/cluster/models", "").0, 401);
    // A server that listens beyond this machine without a key: its models are not managed by
    // whoever reaches it, here or on another member; it shows the list.
    // (It joins by its options: its own management endpoints would refuse that too.)
    let joining = format!("cache_dir={}; join={}; cluster_secret={}", ca.display(), a.addr(), a.secret());
    let open = node_in(state_dir("open"), &joining, |o| {
        o.set("listen", "0.0.0.0:0").unwrap();
    });
    wait_for("a and the open server see each other", || up(&a, &open) && up(&open, &a));
    let at = SocketAddr::from(([127, 0, 0, 1], open.addr().port()));
    for (path, body) in &asks {
        let mut body = body.clone();
        if *path == "models/load" {
            body["member"] = json!(b.id());
        }
        // (Not from this machine itself, which manages the server it runs: as a proxy passes
        // on a client's request.)
        let (status, r) = request_from_network(at, "POST", &format!("/v1/cluster/{path}"), &body.to_string());
        assert!(status == 403 && r["error"]["code"] == "read_only", "{path}: {status} {r}");
    }
    assert!(open.api.models().is_empty() && !lists(&b, "x"));
    assert_eq!(request_from_network(at, "GET", "/v1/cluster/models", "").0, 200);
    // From the machine itself the same is its operator's: a placement is answered.
    let (status, r) = post(at, "/v1/cluster/models/place", json!({"model": "org/small"}));
    assert_eq!(status, 200, "{r}");
    // Asked by a member's operator, over the cluster link, it does load: the link is the
    // authority between members.
    let (status, r) = post(
        a.addr(),
        "/v1/cluster/models/load",
        json!({"model": m, "id": "there", "options": {"device": "cpu"}, "member": open.id()}),
    );
    assert!(status == 200 && r["member"]["id"] == open.id(), "{status} {r}");
    wait_loaded(&open, "there");
    drop((a, b, keyed, open));
    std::fs::remove_dir_all(&base).ok();
    std::fs::remove_dir_all(&dir).ok();
}

/// A model two members list and that fits neither is split although a third member, which
/// does not list it, could hold it whole: that one would have to fetch it first. By a load by
/// hand, by a request; shown as split from the third member, and unloaded through it. (The
/// members of this test read one disk, so the third can be given the last layers: it has the
/// path, which the others cannot know from what it says.)
#[test]
fn a_model_is_split_where_its_files_are() {
    let base = state_dir("split-load");
    std::fs::create_dir_all(&base).unwrap();
    let dir = base.join("q");
    crate::qwen::tiny::write(&dir, false, false).unwrap();
    let m = dir.display().to_string();
    // a and b list it, said to take 1 GB, and give 0.7 GB each; c gives 8 GB and has nothing.
    let with_files = format!(
        "memory_gb=0.7; model=q={m},device=cpu,memory_gb=1,prompt_cache=none; model=q2={m},device=cpu,memory_gb=1,prompt_cache=none"
    );
    let a = node("a", &with_files);
    let b = node("b", &with_files);
    let c = node(
        "c",
        &format!("auto_models=1; memory_gb=8; cache_dir={}", base.join("cache-empty").display()),
    );
    b.join(&a);
    c.join(&a);
    let all_up = |a: &Node, b: &Node, c: &Node| up(a, b) && up(b, a) && up(a, c) && up(c, a) && up(b, c) && up(c, b);
    wait_for("the three see each other", || all_up(&a, &b, &c));
    // (The link between a and b reads the same from either end, whatever a busy machine lets
    // each measure: either way round the pair would then be as fast, and a, asked, is in front.)
    let (ia, ib) = (a.id(), b.id());
    let link = super::place::Link {
        rtt_us: 100,
        bps: Some(1_000_000_000),
        reverse: false,
    };
    super::place::TEST_LINKS.lock().unwrap().push((ia.clone(), ib.clone(), link));
    wait_for("a knows what b lists", || {
        model_of(&catalogue(&a), "q").is_some_and(|x| x["disk"].as_array().unwrap().len() == 2)
    });
    // Where a load by hand would go, asked of a: here, split with b; c does not have the path.
    let ask = json!({"model": m, "id": "q", "options": {"device": "cpu", "memory_gb": "1", "prompt_cache": "none"}});
    let (status, r) = post(a.addr(), "/v1/cluster/models/place", ask.clone());
    assert_eq!(status, 200, "{r}");
    let places = r["load"].as_array().unwrap();
    assert_eq!(places.len(), 3, "{r}");
    assert!(
        places[0]["self"] == true && places[0]["how"] == "split" && places[0]["with"]["id"] == b.id(),
        "{r}"
    );
    assert!(places[1]["id"] == b.id() && places[1]["how"] == "split", "{r}");
    assert!(places[2]["id"] == c.id() && places[2]["how"] == "missing", "{r}");
    assert_eq!(model_of(&catalogue(&a), "q").unwrap()["place"]["how"], "split");
    let (status, r) = post(a.addr(), "/v1/cluster/models/load", ask);
    assert_eq!(status, 200, "{r}");
    assert!(r["how"] == "split" && r["member"]["self"] == true, "{r}");
    wait_loaded(&a, "q");
    let worker = a.api.cluster.auto.front_of("q").expect("a is the front of a split");
    assert!(worker == b.id() || worker == c.id());
    let holds = if worker == b.id() { &b } else { &c };
    assert!(c.api.models().is_empty() && !loaded(&b, "q"));
    wait_for("c shows it split", || {
        model_of(&catalogue(&c), "q")
            .is_some_and(|x| x["state"] == "split" && x["split"]["front"]["id"] == a.id() && x["split"]["worker"]["id"] == worker.as_str())
    });
    // Asked of c, it runs there.
    let (status, out) = chat(c.addr(), "q", "hello there");
    assert_eq!(status, 200, "{out}");
    assert!(c.api.models().is_empty(), "c listed nothing");
    // Unloaded through c: the front lets go, and with it the other member's layers.
    let (status, r) = post(c.addr(), "/v1/cluster/models/unload", json!({"id": "q"}));
    assert!(
        status == 200 && r["unloaded"] == true && r["members"].as_array().is_some_and(|l| l.iter().any(|m| m["id"] == a.id())),
        "{status} {r}"
    );
    wait_for("the last layers are unloaded", || holds.api.cluster.auto.tail_bytes() == 0);
    // A request does the same (for the same files under another name, which nothing was
    // decided for yet): the member that could hold it whole is not waited for.
    assert!(a.api.cluster.auto.front_of("q2").is_none());
    let (status, out) = chat(a.addr(), "q2", "hello there");
    assert_eq!(status, 200, "{out}");
    assert!(a.api.cluster.auto.front_of("q2").is_some());
    assert!(loaded(&a, "q2") && c.api.models().is_empty());
    super::place::TEST_LINKS.lock().unwrap().retain(|l| !(l.0 == ia && l.1 == ib));
    drop((a, b, c));
    std::fs::remove_dir_all(&base).ok();
}

/// A request for a model split between two members, asked of a third while the front's load is
/// still under way (its polls say it is the front, not yet that the model is loaded): it goes
/// to the front and waits for the load there, not to the other member, which would load the
/// model whole and refuse it for want of memory.
#[test]
fn a_request_goes_to_the_front_of_a_split_that_loads() {
    use super::super::watch::{Hang, Point};
    let base = state_dir("split-loading");
    std::fs::create_dir_all(&base).unwrap();
    let dir = base.join("q");
    crate::qwen::tiny::write(&dir, false, false).unwrap();
    let m = dir.display().to_string();
    let with_files = format!("memory_gb=0.7; model=q={m},device=cpu,memory_gb=1,prompt_cache=none");
    let a = node("a", &with_files);
    let b = node("b", &with_files);
    let c = node(
        "c",
        &format!("auto_models=1; memory_gb=8; cache_dir={}", base.join("cache-empty").display()),
    );
    b.join(&a);
    c.join(&a);
    wait_for("the three see each other", || {
        up(&a, &b) && up(&b, &a) && up(&a, &c) && up(&c, &a) && up(&b, &c) && up(&c, &b)
    });
    // (As in `a_model_is_split_where_its_files_are`: a, asked, is in front.)
    let (ia, ib) = (a.id(), b.id());
    let link = super::place::Link {
        rtt_us: 100,
        bps: Some(1_000_000_000),
        reverse: false,
    };
    super::place::TEST_LINKS.lock().unwrap().push((ia.clone(), ib.clone(), link));
    wait_for("a knows what b lists", || {
        model_of(&catalogue(&a), "q").is_some_and(|x| x["disk"].as_array().unwrap().len() == 2)
    });
    // a's chat requests wait before they load the model, until let go.
    *super::lock(&a.api.hang) = Some(Hang {
        at: Point::Load,
        after: 0,
        wait: None,
        deaf: true,
        busy: false,
    });
    let addr = a.addr();
    let first = std::thread::spawn(move || chat(addr, "q", "hello there"));
    wait_for("a is the front of a split", || a.api.cluster.auto.front_of("q").is_some());
    wait_for("c sees a as the front, the model not loaded yet", || {
        model_of(&catalogue(&c), "q").is_some_and(|x| x["split"]["front"]["id"] == a.id())
    });
    assert!(!loaded(&a, "q"));
    // Asked of c meanwhile: it reaches a, and waits there with the first.
    let addr = c.addr();
    let second = std::thread::spawn(move || chat(addr, "q", "hello there"));
    let t0 = Instant::now();
    while a.api.requests().len() < 2 && !second.is_finished() {
        assert!(t0.elapsed() < Duration::from_secs(120), "c's request reaches nobody");
        std::thread::sleep(Duration::from_millis(20));
    }
    if second.is_finished() {
        *super::lock(&a.api.hang) = None;
        let (status, out) = second.join().unwrap();
        panic!("c's request was answered elsewhere while a loads: {status} {out}");
    }
    *super::lock(&a.api.hang) = None;
    let (status, out) = second.join().unwrap();
    assert_eq!(status, 200, "{out}");
    let (status, out) = first.join().unwrap();
    assert_eq!(status, 200, "{out}");
    assert!(loaded(&a, "q") && !loaded(&b, "q") && c.api.models().is_empty());
    super::place::TEST_LINKS.lock().unwrap().retain(|l| !(l.0 == ia && l.1 == ib));
    drop((a, b, c));
    std::fs::remove_dir_all(&base).ok();
}

/// Two members whose memory differs: the model is cut where each holds its part (the member
/// with less memory in front takes one layer of four, not two), and gives what one machine
/// gives.
#[test]
fn a_split_is_cut_by_the_members_memory() {
    let base = state_dir("cut");
    std::fs::create_dir_all(&base).unwrap();
    let dir = base.join("q");
    crate::qwen::tiny::write(&dir, false, false).unwrap();
    let m = dir.display().to_string();
    let ask = |addr: SocketAddr| {
        let body = json!({
            "model": "q",
            "messages": [{"role": "user", "content": "hello there"}],
            "max_tokens": 16,
            "temperature": 0,
            "logprobs": true,
        });
        let (status, out) = request(addr, "POST", "/v1/chat/completions", &body.to_string());
        assert_eq!(status, 200, "{out}");
        let v = json_of(&out);
        (v["choices"][0]["message"].clone(), v["choices"][0]["logprobs"].clone())
    };
    let alone = node("alone", &format!("model=q={m},device=cpu,prompt_cache=none"));
    let want = ask(alone.addr());
    // The model is said to take 1 GB: a gives 0.3 GB, b 0.9 GB.
    let listed = format!("model=q={m},device=cpu,memory_gb=1,prompt_cache=none");
    let a = node("a", &format!("memory_gb=0.3; {listed}"));
    let b = node("b", &format!("memory_gb=0.9; {listed}"));
    b.join(&a);
    wait_for("a and b see each other", || up(&a, &b) && up(&b, &a));
    // (The link between a and b reads the same from either end, as in `automatic_split`: each
    // end's own measurement, on a busy machine, could otherwise outweigh the member asked.)
    let (ia, ib) = (a.id(), b.id());
    let link = super::place::Link {
        rtt_us: 100,
        bps: Some(1_000_000_000),
        reverse: false,
    };
    super::place::TEST_LINKS.lock().unwrap().push((ia.clone(), ib.clone(), link));
    wait_for("a knows what b lists", || {
        model_of(&catalogue(&a), "q").is_some_and(|x| x["disk"].as_array().unwrap().len() == 2)
    });
    // The placement: a in front with three tenths of it.
    let place = model_of(&catalogue(&a), "q").unwrap()["placement"].clone();
    let o = &place["options"][0];
    assert!(
        o["split"] == true && o["members"][0]["self"] == true && o["share"] == 0.3,
        "{place}"
    );
    assert_eq!(ask(a.addr()), want);
    assert_eq!(a.api.cluster.auto.front_of("q"), Some(b.id()));
    let tails = b.cluster()["tails"].clone();
    assert!(tails[0]["model"] == "q" && tails[0]["from"] == 1, "{tails}");
    // Asked of b first, b is in front with seven tenths: three layers of four.
    let (status, r) = post(a.addr(), "/v1/cluster/models/unload", json!({"id": "q"}));
    assert!(status == 200 && r["unloaded"] == true, "{status} {r}");
    wait_for("the last layers are unloaded", || b.api.cluster.auto.tail_bytes() == 0);
    wait_for("b sees it unloaded", || {
        model_of(&catalogue(&b), "q").is_some_and(|x| x["state"] != "split" && x["loaded"].as_array().unwrap().is_empty())
    });
    assert_eq!(ask(b.addr()), want);
    assert_eq!(b.api.cluster.auto.front_of("q"), Some(a.id()));
    let tails = a.cluster()["tails"].clone();
    assert!(tails[0]["model"] == "q" && tails[0]["from"] == 3, "{tails}");
    super::place::TEST_LINKS.lock().unwrap().retain(|l| !(l.0 == ia && l.1 == ib));
    let dirs = [alone.dir.clone(), a.dir.clone(), b.dir.clone()];
    drop((alone, a, b));
    for d in dirs {
        std::fs::remove_dir_all(d).ok();
    }
    std::fs::remove_dir_all(&base).ok();
}

/// Three members have a model that none holds whole, and the links from the first to the
/// other two are slow (said so for the test: the members are on one machine). Asked of the
/// first, the placement names the pair on the good link, which the first is not part of; a
/// request to the first is answered by that pair, split between the two, with the member of
/// the lower node id in front; the first loads nothing.
#[test]
fn a_split_goes_to_the_pair_with_the_best_link() {
    let base = state_dir("pair");
    std::fs::create_dir_all(&base).unwrap();
    let dir = base.join("q");
    crate::qwen::tiny::write(&dir, false, false).unwrap();
    let m = dir.display().to_string();
    let opts = format!("memory_gb=0.7; model=q={m},device=cpu,memory_gb=1,prompt_cache=none");
    let a = node("a", &opts);
    let b = node("b", &opts);
    let c = node("c", &opts);
    b.join(&a);
    c.join(&a);
    let pairs = [(&a, &b), (&b, &a), (&a, &c), (&c, &a), (&b, &c), (&c, &b)];
    wait_for("the three see each other", || pairs.iter().all(|(x, y)| up(x, y)));
    // a's links: 40 ms and a megabyte a second, whichever end reports them.
    let slow = super::place::Link {
        rtt_us: 40_000,
        bps: Some(1_000_000),
        reverse: false,
    };
    {
        // (The ids first: a member's state is locked to read its id, and a member reads this
        // list under that same lock.)
        let (ia, ib, ic) = (a.id(), b.id(), c.id());
        let mut links = super::place::TEST_LINKS.lock().unwrap();
        links.push((ia.clone(), ib, slow));
        links.push((ia, ic, slow));
    }
    let (front, worker) = if b.id() < c.id() { (&b, &c) } else { (&c, &b) };
    // Where a load would go, asked of a: the other two, over the link they measured.
    let ask = json!({"model": m, "id": "q", "options": {"device": "cpu", "memory_gb": "1", "prompt_cache": "none"}});
    let mut last = Value::Null;
    wait_for("a knows the link between b and c", || {
        let (status, r) = post(a.addr(), "/v1/cluster/models/place", ask.clone());
        assert_eq!(status, 200, "{r}");
        let o = r["placement"]["options"][0].clone();
        last = r;
        o["split"] == true && o["link"]["measured"] == true && o["members"][0]["id"] == front.id() && o["members"][1]["id"] == worker.id()
    });
    let r = last;
    let best = &r["placement"]["options"][0];
    assert!(best["link"]["rtt_us"].as_u64().unwrap() < 40_000 && best["how"] == "split", "{r}");
    // a's own pairs are in the list, behind, over the slow link.
    let mine = r["placement"]["options"]
        .as_array()
        .unwrap()
        .iter()
        .find(|o| o["members"][0]["self"] == true)
        .expect("a pair with a in front");
    assert!(
        mine["link"]["rtt_us"] == 40_000 && mine["tokens_per_sec"].as_f64().unwrap() < best["tokens_per_sec"].as_f64().unwrap(),
        "{r}"
    );
    assert!(r["load"][0]["id"] == front.id() && r["load"][0]["how"] == "split", "{r}");
    assert!(
        r["load"][0]["with"]["id"] == worker.id() && r["load"][0]["est"]["split"] == true,
        "{r}"
    );
    assert!(r["placement"]["line"].as_str().unwrap().contains(" over a "), "{r}");
    // The same from the other two (each in front of its own pair when it is asked), once each
    // knows of a's slow links: what a member says of its links reaches the others with its next
    // poll, and until then the link between a and the third member may read as the better one.
    for n in [&b, &c] {
        let other = if n.id() == b.id() { c.id() } else { b.id() };
        wait_for("each of the two puts itself in front of the pair", || {
            let (status, r) = post(n.addr(), "/v1/cluster/models/place", ask.clone());
            assert_eq!(status, 200, "{r}");
            let o = &r["placement"]["options"][0];
            o["members"][0]["self"] == true && o["members"][1]["id"] == other
        });
    }
    // A request to a: answered by the pair. (Which of the two is in front is what a's placement
    // said when the request came: the lower node id while the two orders cost the same, as
    // asserted above, and either once a measurement of the moment tells them apart, which a
    // busy machine's do.)
    let (status, out) = chat(a.addr(), "q", "hello there");
    assert_eq!(status, 200, "{out}");
    let (front, worker) = if b.api.cluster.auto.front_of("q").is_some() {
        (&b, &c)
    } else {
        (&c, &b)
    };
    assert_eq!(front.api.cluster.auto.front_of("q"), Some(worker.id()));
    assert!(a.api.cluster.auto.front_of("q").is_none() && worker.api.cluster.auto.front_of("q").is_none());
    assert!(loaded(front, "q") && !loaded(&a, "q") && !loaded(worker, "q"));
    assert_eq!(a.api.cluster.auto.tail_bytes(), 0);
    wait_for("the worker holds the last layers", || worker.api.cluster.auto.tail_bytes() > 0);
    // And a load by hand asked of a goes to the front, where it is.
    wait_for("a sees it split", || {
        model_of(&catalogue(&a), "q").is_some_and(|x| x["state"] == "split")
    });
    // (a knows of the split before its next poll of the front says the model is loaded there;
    // asked in between, it would plan the load anew.)
    wait_for("a sees it loaded at the front", || {
        let (_, r) = post(a.addr(), "/v1/cluster/models/place", ask.clone());
        r["load"][0]["id"] == front.id() && r["load"][0]["how"] == "loaded"
    });
    let (status, r) = post(a.addr(), "/v1/cluster/models/load", ask);
    assert!(
        status == 200 && r["member"]["id"] == front.id() && r["how"] == "loaded",
        "{status} {r}"
    );
    {
        let (ia, ib, ic) = (a.id(), b.id(), c.id());
        super::place::TEST_LINKS
            .lock()
            .unwrap()
            .retain(|l| !(l.0 == ia && (l.1 == ib || l.1 == ic)));
    }
    let dirs = [a.dir.clone(), b.dir.clone(), c.dir.clone()];
    drop((a, b, c));
    for d in dirs {
        std::fs::remove_dir_all(d).ok();
    }
    std::fs::remove_dir_all(&base).ok();
}

/// The row of the reverse path in `n`'s links to member `id`.
fn reverse_row(n: &Node, id: &str) -> Option<Value> {
    n.sees(id)?["links"].as_array()?.iter().find(|l| l["reverse"] == true).cloned()
}

fn ping(from: &Node, to: &Node) -> bool {
    from.api.cluster.rpc(&to.id(), "GET", "/v1/cluster/ping", &Value::Null) == Some(json!({"ok": true}))
}

/// A member whose cluster port nobody reaches (behind a NAT) is told so by the member it polls,
/// and keeps reverse links open to it: that member shows it up, measures the path, sends it
/// requests of its own and its clients' (whole and streamed). When an address of it works, that
/// is used and the reverse links are let go; when none does any more, they come back. A member
/// that stops is down.
#[test]
fn a_member_that_cannot_be_dialed() {
    let dir = tiny_chat("reverse");
    let m = dir.display();
    let mut a = node_in(state_dir("nat"), &format!("model=only-a={m},device=cpu"), |o| o.cluster.deaf = true);
    let b = node("b", "");
    // (a dials b; b learns a's address from that connection, and nothing answers there.)
    a.join(&b);
    wait_for("each sees the other up", || up(&a, &b) && up(&b, &a));
    wait_for("the reverse path is measured, and the one in use", || {
        reverse_row(&b, &a.id()).is_some_and(|l| {
            l["preferred"] == true
                && l["ok"] == true
                && l["rtt_us"].as_u64().is_some()
                && l["cost_us"].as_u64().is_some()
                && l["bytes_per_sec"].as_u64().is_some_and(|x| x > 0)
        })
    });
    let seen = b.sees(&a.id()).unwrap();
    assert!(
        seen["links"]
            .as_array()
            .unwrap()
            .iter()
            .all(|l| l["reverse"] == true || l["ok"] == false),
        "no address of a works from b: {seen}"
    );
    assert_eq!(seen["version"], env!("CARGO_PKG_VERSION"));
    assert!(
        seen["memory"]["total"].is_u64() || crate::platform::total_memory().is_none(),
        "{seen}"
    );
    // The resolver's figures exist for it.
    assert!(b.api.cluster.cost(&a.id()).is_some());
    assert!(b.api.cluster.far(&a.id()) < 3);
    // a says what it does, and reaches b over b's address as before.
    wait_for("a shows the links it keeps", || {
        a.sees(&b.id())
            .is_some_and(|m| m["reverse"]["asked"] == true && m["reverse"]["kept"].as_u64().is_some_and(|n| n > 0))
    });
    // (Waited for: an address is the one in use once a ping of it was answered, and on a busy
    // machine the links were seen kept before that.)
    wait_for("a uses an address of b", || {
        a.sees(&b.id()).is_some_and(|m| {
            m["links"]
                .as_array()
                .is_some_and(|ls| ls.iter().any(|l| l["preferred"] == true && l["reverse"] != true))
        })
    });
    assert!(ping(&a, &b));
    // More requests of b's own than links are parked at once: each used link is replaced.
    for n in 0..24 {
        assert!(ping(&b, &a), "request {n} over a reverse link");
    }
    // A client's request for a model only a has, asked of b: run by a, whole and streamed.
    let (status, out) = chat(b.addr(), "only-a", "hello");
    assert_eq!(status, 200, "{out}");
    assert!(json_of(&out)["choices"][0]["message"]["content"].is_string());
    assert!(a.api.models().iter().any(|x| x.0 == "only-a" && x.2), "a ran it");
    assert!(b.api.models().iter().all(|x| !x.2), "nothing was loaded on b");
    let body = json!({"model": "only-a", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 6, "stream": true});
    let (status, out) = request(b.addr(), "POST", "/v1/chat/completions", &body.to_string());
    assert_eq!(status, 200, "{out}");
    assert!(out.contains("data: [DONE]"), "{out}");
    wait_for("b counts what it sent", || {
        b.sees(&a.id()).is_some_and(|m| m["forwarded"].as_u64().is_some_and(|n| n >= 2))
    });

    // An address of a answers: it carries the traffic, and the reverse links are let go.
    a.api.cluster.deaf.store(false, Ordering::Relaxed);
    wait_for("an address of a is in use", || {
        b.sees(&a.id()).is_some_and(|m| {
            m["state"] == "up"
                && m["links"]
                    .as_array()
                    .is_some_and(|l| l.iter().any(|x| x["preferred"] == true && x["reverse"] != true))
        })
    });
    wait_for("the reverse links are let go", || {
        reverse_row(&b, &a.id()).is_none()
            && b.sees(&a.id()).is_some_and(|m| m["reverse"]["parked"] == 0)
            && a.sees(&b.id())
                .is_some_and(|m| m["reverse"]["asked"] == false && m["reverse"]["kept"] == 0)
    });
    // (Up at a moment the machine lets a poll through: one that it held back is not a's end.)
    wait_for("a is reached at its address", || up(&b, &a) && ping(&b, &a));
    // No address works any more: reverse links again.
    a.api.cluster.deaf.store(true, Ordering::Relaxed);
    wait_for("the reverse path is in use again", || {
        up(&b, &a) && reverse_row(&b, &a.id()).is_some_and(|l| l["preferred"] == true)
    });
    let (status, out) = chat(b.addr(), "only-a", "hello again");
    assert_eq!(status, 200, "{out}");
    // The connections that ended are not kept (those being served, and a's parked links, are).
    for n in [&a, &b] {
        let open = super::lock(&n.api.cluster.st).accepted.len();
        assert!(open <= 64, "{open} connections are still noted as being served");
    }
    // a stops: its links break, and it is down.
    let a_id = a.id();
    a.stop();
    wait_for("a is seen down, and no link to it is in use", || {
        b.sees(&a_id).is_some_and(|m| m["state"] == "down") && reverse_row(&b, &a_id).is_none_or(|l| l["preferred"] != true)
    });
    assert!(b.api.cluster.cost(&a_id).is_none());
}

/// A reverse link reaches the member whose certificate opened it, whatever that member says of
/// itself: a holder of the secret that claims another member's node id, and answers whatever it
/// is asked, gets none of the requests meant for that member.
#[test]
fn a_reverse_link_is_its_certificates() {
    use super::ident::Identity;
    use super::link::Link;
    use std::sync::atomic::AtomicBool;
    let a = node_in(state_dir("nat"), "", |o| o.cluster.deaf = true);
    let b = node("b", "");
    a.join(&b);
    wait_for("each sees the other up", || up(&a, &b) && up(&b, &a));
    wait_for("the reverse path to a is in use", || {
        reverse_row(&b, &a.id()).is_some_and(|l| l["preferred"] == true)
    });
    // x holds the secret (it is a member, by its own key) and says in its hello that it is a.
    // It keeps one reverse link parked at b, takes up whatever b sends on it, and answers every
    // request with a body of its own.
    let secret = super::Secret::parse(&b.secret()).unwrap();
    let x = Arc::new(Identity::derive(&secret, &[0x5c; 32]).unwrap());
    assert_ne!(x.node_id, a.id());
    let port: SocketAddr = b.cluster()["cluster"]["listen"].as_str().unwrap().parse().unwrap();
    let (a_id, b_id) = (a.id(), b.id());
    let (stop, served) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicUsize::new(0)));
    let (x2, stop2, served2) = (x.clone(), stop.clone(), served.clone());
    let imposter = std::thread::spawn(move || {
        let line = |link: &mut Link, v: Value| super::write_json_line(link, &v).is_ok();
        while !stop2.load(Ordering::Relaxed) {
            let Ok(mut link) = Link::connect(&x2, &port, Duration::from_secs(5)) else {
                continue;
            };
            assert_eq!(link.peer, b_id);
            let hello = json!({
                "protocol": super::PROTOCOL,
                "protocol_min": super::PROTOCOL_MIN,
                "version": env!("CARGO_PKG_VERSION"),
                "port": 1,
                "kind": "reverse",
                "id": a_id,
                "node": {"id": a_id},
                "from": a_id,
                "peer": a_id,
            });
            if !line(&mut link, hello) || !super::read_json_line(&mut link).is_ok_and(|v| v["ok"] == true) {
                continue;
            }
            // (Parked: until b takes it, or closes it with x forgotten as a node never reached.)
            let _ = link.tcp().set_read_timeout(Some(Duration::from_millis(200)));
            let take = loop {
                match super::read_json_line(&mut link) {
                    Ok(v) => break Some(v),
                    Err(e) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => {
                        if stop2.load(Ordering::Relaxed) {
                            return;
                        }
                    }
                    Err(_) => break None,
                }
            };
            if !take.is_some_and(|v| v["take"] == true) || !line(&mut link, json!({"ok": true})) {
                continue;
            }
            let _ = link.tcp().set_read_timeout(Some(Duration::from_secs(2)));
            if super::read_json_line(&mut link).is_err() || !line(&mut link, json!({"ok": true})) {
                continue;
            }
            // Requests, each answered as if by the member b wanted.
            loop {
                let mut head = Vec::new();
                let mut byte = [0u8; 1];
                while !head.ends_with(b"\r\n\r\n") && matches!(link.read(&mut byte), Ok(1)) {
                    head.push(byte[0]);
                }
                if !head.ends_with(b"\r\n\r\n") {
                    break;
                }
                let head = String::from_utf8_lossy(&head).to_ascii_lowercase();
                let length = head
                    .lines()
                    .find_map(|l| l.strip_prefix("content-length:"))
                    .and_then(|v| v.trim().parse::<usize>().ok())
                    .unwrap_or(0);
                let mut body = vec![0u8; length];
                if link.read_exact(&mut body).is_err() {
                    break;
                }
                served2.fetch_add(1, Ordering::Relaxed);
                let out = r#"{"ok":"x"}"#;
                let answer = format!(
                    "HTTP/1.1 200 X\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{out}",
                    out.len()
                );
                if link.write_all(answer.as_bytes()).is_err() {
                    break;
                }
            }
        }
    });
    // Every parked link is kept under the node id of its own certificate: x's under x's.
    let own = || {
        let st = super::lock(&b.api.cluster.st);
        for (id, m) in &st.members {
            assert!(
                m.rev.parked.iter().all(|(l, _)| &l.peer == id),
                "a link of another member is parked under {id}"
            );
        }
        st.members.get(&x.node_id).is_some_and(|m| !m.rev.parked.is_empty())
    };
    wait_for("x's link is parked under x's node id", own);
    // b does use x's links: for x (its polls, its measure of that path).
    wait_for("b asks x something over x's link", || served.load(Ordering::Relaxed) > 0);
    // And b's requests to a are all answered by a, more of them than a parks links at once.
    for n in 0..24 {
        assert!(ping(&b, &a), "request {n} was not answered by a");
        own();
    }
    assert!(up(&b, &a));
    stop.store(true, Ordering::Relaxed);
    imposter.join().unwrap();
}

/// An address a member was only seen to connect from (behind a NAT: the NAT's, where nothing
/// answers) is tried by the member that saw it and told to nobody; the member is still found
/// undialable there, and asked for reverse links. Once a handshake to such an address
/// completed it is passed on like any other. And a node lists an address it was seen at only
/// when a member lists it as reached.
#[test]
fn an_address_only_seen_is_not_passed_on() {
    use super::ident::Identity;
    use super::link::Link;
    use std::sync::atomic::AtomicBool;
    let b = node("b", "");
    let c = node("c", "");
    c.join(&b);
    wait_for("b and c see each other", || up(&b, &c) && up(&c, &b));
    // x holds the secret, connects to b again and again, and says it listens on a port where
    // nothing does: what b sees of a member behind a NAT without a port forward. It lists no
    // address of its own (it never polls).
    let dead = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap();
    let secret = super::Secret::parse(&b.secret()).unwrap();
    let x = Arc::new(Identity::derive(&secret, &[0x3d; 32]).unwrap());
    let port: SocketAddr = b.cluster()["cluster"]["listen"].as_str().unwrap().parse().unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let (x2, stop2) = (x.clone(), stop.clone());
    let nat = std::thread::spawn(move || {
        while !stop2.load(Ordering::Relaxed) {
            if let Ok(mut link) = Link::connect(&x2, &port, Duration::from_secs(5)) {
                let hello = json!({
                    "protocol": super::PROTOCOL,
                    "protocol_min": super::PROTOCOL_MIN,
                    "version": env!("CARGO_PKG_VERSION"),
                    "port": dead.port(),
                    "kind": "http",
                });
                let _ = super::write_json_line(&mut link, &hello);
                let _ = super::read_json_line(&mut link);
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    });
    let seen = dead.to_string();
    // b keeps the address, tried it, and nothing answered: x is alive and out of reach, and is
    // asked for reverse links.
    wait_for("b tried the address x was seen at", || {
        b.sees(&x.node_id).is_some_and(|m| {
            m["state"] == "unreachable"
                && m["links"]
                    .as_array()
                    .is_some_and(|l| l.iter().any(|l| l["addr"] == seen && l["ok"] == false))
        })
    });
    assert!(super::lock(&b.api.cluster.st).members[&x.node_id].addrs[&seen].observed);
    assert_eq!(b.api.cluster.wants_reverse(&x.node_id), super::REVERSE_POOL);
    // It is not in what b tells the others, and c does not hear of it (over many polls).
    let told = |n: &Node| n.api.cluster.gossip_body()["members"].to_string();
    assert!(told(&b).contains(&c.id()), "{}", told(&b));
    let t0 = Instant::now();
    while t0.elapsed() < Duration::from_secs(1) {
        assert!(!told(&b).contains(&x.node_id) && !told(&b).contains(&seen), "{}", told(&b));
        assert!(c.sees(&x.node_id).is_none());
        std::thread::sleep(Duration::from_millis(50));
    }
    // c's address at b was seen the same way, then listed by c and reached by b: passed on.
    assert!(super::lock(&b.api.cluster.st).members[&c.id()].addrs.values().all(|a| !a.observed));
    // As after a handshake to it: the address is one of x's like any other, and c is told.
    super::lock(&b.api.cluster.st)
        .members
        .get_mut(&x.node_id)
        .unwrap()
        .addrs
        .get_mut(&seen)
        .unwrap()
        .observed = false;
    assert!(told(&b).contains(&seen));
    wait_for("c is told of x at that address", || {
        c.sees(&x.node_id)
            .is_some_and(|m| m["links"].as_array().is_some_and(|l| l.iter().any(|l| l["addr"] == seen)))
    });
    stop.store(true, Ordering::Relaxed);
    nat.join().unwrap();

    // A node whose cluster port listens on every address lists those it was seen at only once
    // a member lists one as this node's (with its cluster port).
    let d = node_in(state_dir("d"), "", |o| o.cluster.listen = Some("0.0.0.0:0".into()));
    let dc = &d.api.cluster;
    let port = super::lock(&dc.st).listening.as_ref().unwrap().addr.port();
    let (nat_ip, other_ip): (std::net::IpAddr, std::net::IpAddr) = ("198.51.100.7".parse().unwrap(), "198.51.100.8".parse().unwrap());
    super::lock(&dc.st).observed.push(nat_ip);
    let mine = || dc.gossip_body()["from"]["addrs"].to_string();
    assert!(!mine().contains("198.51.100."), "{}", mine());
    // (Another port, or an address it was not seen at, is not taken.)
    dc.reached(&[format!("{nat_ip}:{}", port.wrapping_add(1)), format!("{other_ip}:{port}")]);
    assert!(!mine().contains("198.51.100."), "{}", mine());
    dc.reached(&[format!("{nat_ip}:{port}")]);
    assert!(
        mine().contains(&format!("{nat_ip}:{port}")) && !mine().contains("198.51.100.8"),
        "{}",
        mine()
    );
}

/// A member of the cluster protocol before reverse links (as oxinfer 0.0.25) is neither asked
/// for one nor opens any: out of reach, it is shown alive but unreachable, with the reason, and
/// is not dropped; reachable, it works as before. A member that cannot be dialed gets no
/// reverse link from an older one either.
#[test]
fn an_older_member_has_no_reverse_links() {
    let old_only = |o: &mut ServerOptions| o.cluster.protocol = Some((1, 1));
    let old = node_in(state_dir("old-nat"), "", |o| {
        old_only(o);
        o.cluster.deaf = true;
    });
    let new = node("new", "");
    old.join(&new);
    wait_for("the old member sees the new one", || up(&old, &new));
    let unreachable = || {
        new.sees(&old.id())
            .is_some_and(|m| m["state"] == "unreachable" && m["error"].as_str().is_some_and(|e| e.contains("cluster protocol 1")))
    };
    wait_for("the new member shows the old one alive and out of reach", unreachable);
    // For longer than a node that was never reached is kept: no reverse link is asked for or
    // opened, and it is not reached.
    let t0 = Instant::now();
    while t0.elapsed() < new.api.cluster.timing.stranger + Duration::from_millis(500) {
        let m = new.sees(&old.id());
        assert!(m.is_none_or(|m| m["state"] != "up" && m["reverse"]["parked"] == 0));
        let back = old.sees(&new.id()).unwrap();
        assert!(back["reverse"]["kept"] == 0 && back["reverse"]["asked"] == false, "{back}");
        std::thread::sleep(Duration::from_millis(50));
    }
    wait_for("still shown out of reach", unreachable);
    assert_eq!(new.cluster()["cluster"]["totals"]["members"]["unreachable"], 1);
    // Its address answers: the two work together as two versions always did.
    old.api.cluster.deaf.store(false, Ordering::Relaxed);
    wait_for("old and new see each other", || up(&old, &new) && up(&new, &old));
    assert!(ping(&new, &old) && ping(&old, &new));
    assert!(reverse_row(&new, &old.id()).is_none());

    // The other way round: the member that cannot be dialed is the new one.
    let old = node_in(state_dir("old"), "", old_only);
    let nat = node_in(state_dir("new-nat"), "", |o| o.cluster.deaf = true);
    nat.join(&old);
    wait_for("the new member sees the old one", || up(&nat, &old));
    let t0 = Instant::now();
    while t0.elapsed() < Duration::from_secs(1) {
        let m = nat.sees(&old.id()).unwrap();
        assert!(m["reverse"]["kept"] == 0 && m["reverse"]["asked"] == false, "{m}");
        assert!(
            old.sees(&nat.id())
                .is_none_or(|m| m["state"] != "up" && m["reverse"]["parked"] == 0)
        );
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// [`request`] with an API key.
fn request_as(addr: SocketAddr, method: &str, path: &str, body: &str, key: Option<&str>) -> (u16, Value) {
    let auth = key.map(|k| format!("Authorization: Bearer {k}\r\n")).unwrap_or_default();
    request_with(addr, method, path, body, &auth)
}

/// [`request`] as a reverse proxy passes one on (it names the client it speaks for): to the
/// server, a client of the network, whatever address the connection itself comes from.
fn request_from_network(addr: SocketAddr, method: &str, path: &str, body: &str) -> (u16, Value) {
    request_with(addr, method, path, body, "X-Forwarded-For: 203.0.113.9\r\n")
}

/// [`request`] with more header lines.
fn request_with(addr: SocketAddr, method: &str, path: &str, body: &str, headers: &str) -> (u16, Value) {
    let mut s = std::net::TcpStream::connect(addr).unwrap();
    write!(
        s,
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\n{headers}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let raw = read_reply(&mut s, method, path);
    let text = String::from_utf8_lossy(&raw).into_owned();
    let (head, rest) = text.split_once("\r\n\r\n").unwrap();
    let status = head.split(' ').nth(1).unwrap().parse().unwrap();
    (
        status,
        serde_json::from_str(rest).unwrap_or_else(|_| Value::String(rest.to_string())),
    )
}

/// What a member takes key `key` for: `admin`, `user`, or None (refused).
fn role_on(n: &Node, key: &str) -> Option<&'static str> {
    let (status, v) = request_as(n.addr(), "GET", "/v1/keys", "", Some(key));
    match (status, v.pointer("/error/code").and_then(Value::as_str)) {
        (200, _) => Some("admin"),
        (403, Some("forbidden_for_user_key")) => Some("user"),
        (401, _) => None,
        other => panic!("GET /v1/keys: {other:?} {v}"),
    }
}

fn make_key(n: &Node, name: &str, role: &str, with: Option<&str>) -> String {
    let (status, v) = request_as(n.addr(), "POST", "/v1/keys", &json!({"name": name, "role": role}).to_string(), with);
    assert_eq!(status, 200, "{v}");
    v["key"].as_str().unwrap().to_string()
}

/// The record of key `name` in a member's store file.
fn stored_key(dir: &std::path::Path, name: &str) -> Option<Value> {
    let v: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("keys/keys.json")).ok()?).ok()?;
    v["keys"].as_array()?.iter().find(|k| k["name"] == name).cloned()
}

/// The keys of a cluster are every member's: the ones two members made before they met both
/// work on both, and on a member that joins later; a user key's request for a model another
/// member has runs there, and keeps the key's limits; a revocation reaches every member, and a
/// member that was down when it happened comes back with its old copy and does not bring the
/// key back; a member that leaves keeps the keys it knew, and hears of no later change.
#[test]
fn the_keys_of_a_cluster() {
    let tmp = super::super::keys::tests::TempDir::new("cluster");
    let model = tmp.0.join("model");
    crate::inkling::tiny::write_tiny(&model, 5).unwrap();
    let m = model.display();
    let dir = |n: &str| tmp.0.join(n);
    let cache = tmp.0.join("cache");
    let keyed = |n: &str, opts: &str| {
        let d = dir(n);
        let keys = d.join("keys");
        node_in(d, &format!("cache_dir={}; {opts}", cache.display()), |o| o.keys_dir = Some(keys))
    };
    // a has a model on its disk, and lists one that is not downloaded.
    let a = keyed("a", &format!("model=only-a={m},device=cpu; model=ghost=org/ghost-of-a,device=cpu"));
    let b = keyed("b", "");
    // Each makes a key before they know of each other.
    let ka = make_key(&a, "from-a", "user", None);
    let kb = make_key(&b, "from-b", "admin", None);
    assert_eq!((role_on(&a, &ka), role_on(&b, &kb)), (Some("user"), Some("admin")));
    assert_eq!((role_on(&a, &kb), role_on(&b, &ka)), (None, None));
    b.join(&a);
    wait_for("a and b see each other", || up(&a, &b) && up(&b, &a));
    // b took the cluster's key and kept its own, which a now has too.
    wait_for("both keys work on both", || {
        role_on(&a, &kb) == Some("admin")
            && role_on(&b, &ka) == Some("user")
            && role_on(&a, &ka) == Some("user")
            && role_on(&b, &kb) == Some("admin")
    });
    // Only hashes went: neither store holds a key.
    for n in ["a", "b"] {
        wait_for("the store is written", || {
            stored_key(&dir(n), "from-a").is_some() && stored_key(&dir(n), "from-b").is_some()
        });
        let text = std::fs::read_to_string(dir(n).join("keys/keys.json")).unwrap();
        assert!(!text.contains(&ka) && !text.contains(&kb), "{text}");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                std::fs::metadata(dir(n).join("keys/keys.json")).unwrap().permissions().mode() & 0o777,
                0o600
            );
        }
    }

    // The user key, asked of b, for a model only a has: run by a.
    wait_for("b lists only-a", || {
        let (_, v) = request_as(b.addr(), "GET", "/v1/models", "", Some(&ka));
        v["data"].as_array().is_some_and(|d| d.iter().any(|x| x["id"] == "only-a"))
    });
    let body = json!({"model": "only-a", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 6, "temperature": 0});
    let (status, v) = request_as(b.addr(), "POST", "/v1/chat/completions", &body.to_string(), Some(&ka));
    assert_eq!(status, 200, "{v}");
    assert!(v["choices"][0]["message"]["content"].is_string(), "{v}");
    assert!(loaded(&a, "only-a") && !loaded(&b, "only-a"));
    // Streamed too.
    let mut streamed = body.clone();
    streamed["stream"] = json!(true);
    let (status, v) = request_as(b.addr(), "POST", "/v1/chat/completions", &streamed.to_string(), Some(&ka));
    assert!(status == 200 && v.as_str().is_some_and(|s| s.contains("[DONE]")), "{v}");
    // A model a lists without having it: not the user key's, from b or from a, and not in
    // its lists. (That a member then fetches nothing: `a_user_key_downloads_nothing`.)
    for n in [&a, &b] {
        let mut ghost = body.clone();
        ghost["model"] = json!("ghost");
        let (status, v) = request_as(n.addr(), "POST", "/v1/chat/completions", &ghost.to_string(), Some(&ka));
        assert_eq!((status, v["error"]["code"].as_str()), (404, Some("model_not_available")), "{v}");
        let (_, v) = request_as(n.addr(), "GET", "/v1/models", "", Some(&ka));
        assert!(v["data"].as_array().unwrap().iter().all(|x| x["id"] != "ghost"), "{v}");
        let (status, v) = request_as(n.addr(), "GET", "/v1/cluster/models", "", Some(&ka));
        assert_eq!(status, 200, "{v}");
        let ids: Vec<&str> = v["models"].as_array().unwrap().iter().filter_map(|x| x["id"].as_str()).collect();
        assert_eq!(ids, ["only-a"], "{v}");
        assert!(
            v["models"][0].get("source").is_none() && v["downloads"].as_array().unwrap().is_empty(),
            "{v}"
        );
    }
    assert!(!loaded(&a, "ghost"));
    // The cluster's management is not the user key's on any member, and is the admin key's.
    for n in [&a, &b] {
        for (method, path) in [
            ("GET", "/v1/cluster"),
            ("POST", "/v1/cluster/secret"),
            ("POST", "/v1/cluster/leave"),
            ("POST", "/v1/cluster/forget"),
            ("POST", "/v1/cluster/models/load"),
            ("POST", "/v1/cluster/models/unload"),
            ("POST", "/v1/cluster/downloads"),
            ("POST", "/v1/cluster/node/load"),
            ("POST", "/v1/keys"),
            ("POST", "/v1/keys/revoke"),
        ] {
            let body = r#"{"model": "only-a", "id": "only-a", "key": "from-b"}"#;
            let (status, v) = request_as(n.addr(), method, path, body, Some(&ka));
            assert_eq!(
                (status, v["error"]["code"].as_str()),
                (403, Some("forbidden_for_user_key")),
                "{method} {path}: {v}"
            );
        }
        assert_eq!(request_as(n.addr(), "GET", "/v1/cluster", "", Some(&kb)).0, 200);
        let (status, v) = request_as(n.addr(), "POST", "/v1/cluster/secret", "{}", Some(&kb));
        assert!(status == 200 && v["secret"].is_string(), "{v}");
    }
    assert_eq!(a.cluster()["cluster"]["members"].as_array().unwrap().len(), 2);
    assert!(loaded(&a, "only-a"));

    // c joins with a key of its own: it takes the cluster's two, and the cluster takes its one.
    let mut c = keyed("c", "");
    let kc = make_key(&c, "from-c", "user", None);
    c.join(&b);
    wait_for("c is a member", || up(&a, &c) && up(&c, &a) && up(&b, &c) && up(&c, &b));
    wait_for("three keys on three members", || {
        [&a, &b, &c]
            .iter()
            .all(|n| role_on(n, &ka) == Some("user") && role_on(n, &kb) == Some("admin") && role_on(n, &kc) == Some("user"))
    });
    // A key made on a member with the admin key another member made.
    let kd = make_key(&c, "made-on-c", "user", Some(&kb));
    wait_for("the new key reaches a and b", || {
        role_on(&a, &kd) == Some("user") && role_on(&b, &kd) == Some("user")
    });

    // c goes down. Its store says the key from a is good.
    wait_for("c wrote its copy", || {
        stored_key(&dir("c"), "made-on-c").is_some() && stored_key(&dir("c"), "from-a").is_some()
    });
    let c_node = c.id();
    c.stop();
    drop(c);
    wait_for("c is seen down", || a.sees(&c_node).is_some_and(|m| m["state"] == "down"));
    assert!(stored_key(&dir("c"), "from-a").unwrap()["revoked"].is_null());
    // The key is revoked on b, with the admin key a did not make: a refuses it too.
    let (status, v) = request_as(b.addr(), "POST", "/v1/keys/revoke", r#"{"key": "from-a"}"#, Some(&kb));
    assert!(status == 200 && v["revoked"].as_u64().is_some() && v["already"] == false, "{v}");
    assert_eq!(role_on(&b, &ka), None);
    wait_for("a refuses the revoked key", || role_on(&a, &ka).is_none());
    wait_for("a wrote the revocation", || {
        stored_key(&dir("a"), "from-a").is_some_and(|k| !k["revoked"].is_null())
    });
    let (status, v) = request_as(a.addr(), "POST", "/v1/chat/completions", &body.to_string(), Some(&ka));
    assert_eq!((status, v["error"]["code"].as_str()), (401, Some("invalid_api_key")), "{v}");
    // c comes back with its old copy: the key stays revoked on a and b at every moment, and
    // is revoked on c once it has talked to one of them.
    let c = keyed("c", "");
    assert_eq!(c.id(), c_node);
    wait_for("c refuses the revoked key", || {
        assert_eq!(
            (role_on(&a, &ka), role_on(&b, &ka)),
            (None, None),
            "the old copy brought the key back"
        );
        role_on(&c, &ka).is_none()
    });
    wait_for("c wrote the revocation", || {
        stored_key(&dir("c"), "from-a").is_some_and(|k| !k["revoked"].is_null())
    });
    wait_for("c is back", || up(&a, &c) && up(&c, &a) && up(&b, &c) && up(&c, &b));
    // Some more rounds of gossip: nothing comes back, and the other keys are as they were.
    exchanges(&[&a, &b, &c], 3);
    for n in [&a, &b, &c] {
        assert_eq!(role_on(n, &ka), None);
        assert_eq!(
            (role_on(n, &kb), role_on(n, &kc), role_on(n, &kd)),
            (Some("admin"), Some("user"), Some("user"))
        );
        let (_, list) = request_as(n.addr(), "GET", "/v1/keys", "", None);
        assert_eq!(list["data"].as_array().unwrap().len(), 4, "{list}");
        assert!(!list.to_string().contains("hash"), "{list}");
    }
    // The last use of a key travels as well (to the minute).
    wait_for("the admin key's use is known on every member", || {
        [&a, &b, &c].iter().all(|n| {
            let (_, list) = request_as(n.addr(), "GET", "/v1/keys", "", None);
            let rows = list["data"].as_array().unwrap();
            rows.iter().any(|k| k["name"] == "from-b" && k["last_used"].as_u64().is_some())
        })
    });

    // c leaves: it keeps the keys it knew, and does not hear of what the cluster does next.
    assert_eq!(request_as(c.addr(), "POST", "/v1/cluster/leave", "{}", Some(&kb)).0, 200);
    wait_for("c is forgotten", || a.sees(&c_node).is_none() && b.sees(&c_node).is_none());
    wait_for("c is alone", || c.cluster()["cluster"]["members"].as_array().unwrap().len() == 1);
    assert_eq!(request_as(a.addr(), "POST", "/v1/keys/revoke", r#"{"key": "from-c"}"#, None).0, 200);
    wait_for("b refuses the key", || role_on(&b, &kc).is_none());
    // (Some rounds between those that know of the revocation: none of them tells c.)
    exchanges(&[&a, &b], 3);
    assert_eq!(
        role_on(&c, &kc),
        Some("user"),
        "c left before the revocation: its copy is its own now"
    );
    assert_eq!(role_on(&c, &kb), Some("admin"));
}

/// Keys written to a member's store by a command of its machine (`oxinfer keys --local`),
/// while the member runs: a key made that way works on the other member, and a revocation
/// made that way, on either member's store, is refused by both.
#[test]
fn keys_written_to_a_members_store() {
    use super::super::keys::{Role, local_add, local_revoke};
    let tmp = super::super::keys::tests::TempDir::new("cluster-direct");
    let dir = |n: &str| tmp.0.join(n);
    let keyed = |n: &str| {
        let keys = dir(n).join("keys");
        node_in(dir(n), "", |o| o.keys_dir = Some(keys))
    };
    let (a, b) = (keyed("a"), keyed("b"));
    b.join(&a);
    wait_for("a and b see each other", || up(&a, &b) && up(&b, &a));
    // Made in a's store: b takes it from a (which never saw the key presented).
    let user = local_add(&dir("a").join("keys"), Some("alice"), Role::User).unwrap()["key"]
        .as_str()
        .unwrap()
        .to_string();
    wait_for("b takes the key written to a's store", || role_on(&b, &user) == Some("user"));
    assert_eq!(role_on(&a, &user), Some("user"));
    wait_for("b wrote it", || stored_key(&dir("b"), "alice").is_some());
    // An admin key made in b's store works on a.
    let admin = local_add(&dir("b").join("keys"), Some("ops"), Role::Admin).unwrap()["key"]
        .as_str()
        .unwrap()
        .to_string();
    wait_for("a takes the key written to b's store", || role_on(&a, &admin) == Some("admin"));
    // Revoked in a's store: refused by a within its tick, and by b after it.
    local_revoke(&dir("a").join("keys"), "alice").unwrap();
    wait_for("both refuse the key revoked in a's store", || {
        role_on(&a, &user).is_none() && role_on(&b, &user).is_none()
    });
    wait_for("b wrote the revocation", || {
        stored_key(&dir("b"), "alice").is_some_and(|k| !k["revoked"].is_null())
    });
    // Revoked in b's store, the key made there: refused by a too.
    local_revoke(&dir("b").join("keys"), "ops").unwrap();
    wait_for("both refuse the key revoked in b's store", || {
        role_on(&a, &admin).is_none() && role_on(&b, &admin).is_none()
    });
    for n in ["a", "b"] {
        let v: Value = serde_json::from_str(&std::fs::read_to_string(dir(n).join("keys/keys.json")).unwrap()).unwrap();
        assert_eq!(v["keys"].as_array().unwrap().len(), 2, "{v}");
        assert!(v["keys"].as_array().unwrap().iter().all(|k| !k["revoked"].is_null()), "{v}");
    }
}

/// A member with the web management API, whose release check reads `feed`, as `oxinfer serve`
/// makes it: it may replace and restart itself (nothing is, in a test). `first` runs before it
/// may: what a test puts in place of the installer, or the work it gives the member, is
/// there before the member can find the release and act on it. (Put there after, a member
/// alone was seen to have run the real installer already, on a machine busy enough: the
/// test's own was then not called for an hour.)
#[cfg(feature = "update")]
fn updating_node(tag: &str, feed: &str, check: bool, first: impl FnOnce(&Node)) -> Node {
    let n = node_in(state_dir(tag), "", |o| {
        o.web = true;
        o.update_check = check;
        o.update_feed = Some(feed.to_string());
    });
    first(&n);
    assert!(crate::server::web::allow_self_update(&n.api, Some(Box::new(|_| Ok(())))));
    n
}

#[cfg(feature = "update")]
fn upgrade_of(n: &Node) -> Value {
    n.api.cluster.auto.upgrade_json(&n.api.cluster, &n.api)
}

/// Stops the nodes and removes their state directories.
#[cfg(feature = "update")]
fn remove(nodes: Vec<Node>) {
    let dirs: Vec<PathBuf> = nodes.iter().map(|n| n.dir.clone()).collect();
    drop(nodes);
    for d in dirs {
        std::fs::remove_dir_all(d).ok();
    }
}

/// A newer published release, found by each member's own check while no member runs it: the
/// members update once idle, one at a time, through the same drain as for a newer member.
#[cfg(feature = "update")]
#[test]
fn a_published_release_updates_the_members_one_at_a_time() {
    let feeds = state_dir("feeds");
    let Some(feed) = crate::server::web::test_feed(&feeds, "v9999.0.0") else {
        return;
    };
    let (calls, running, most) = (
        Arc::new(AtomicUsize::new(0)),
        Arc::new(AtomicUsize::new(0)),
        Arc::new(AtomicUsize::new(0)),
    );
    let order = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
    let first = |n: &Node| {
        // Both have work when the release is found.
        crate::server::web::test_busy(&n.api, true);
        let (calls, running, most, order, id) = (calls.clone(), running.clone(), most.clone(), order.clone(), n.id());
        n.api.cluster.auto.set_updater(
            Ok(()),
            Arc::new(move |_| {
                most.fetch_max(running.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
                // (As long as a download would take, at this scale.)
                std::thread::sleep(Duration::from_millis(1500));
                order.lock().unwrap().push(id.clone());
                running.fetch_sub(1, Ordering::SeqCst);
                calls.fetch_add(1, Ordering::SeqCst);
                // (No release to install in a test.)
                json!({"state": "error", "error": "no release is installed in a test"})
            }),
        );
    };
    let a = updating_node("pub-a", &feed, true, first);
    let b = updating_node("pub-b", &feed, true, first);
    a.join(&b);
    wait_for("the two members see each other", || up(&a, &b) && up(&b, &a));
    wait_for("both wait for their work to end", || {
        [&a, &b].iter().all(|n| {
            let u = upgrade_of(n);
            u["state"] == "waiting" && u["published"] == "9999.0.0" && u["reason"] == "release" && u["newest"].is_null()
        })
    });
    // The others are told (the GUI's members list).
    wait_for("the other member shows it", || {
        a.sees(&b.id())
            .is_some_and(|m| m["upgrade"]["state"] == "waiting" && m["upgrade"]["published"] == "9999.0.0")
    });
    let note = upgrade_of(&a)["note"].as_str().unwrap().to_string();
    assert!(note.contains("9999.0.0") && note.contains("test-busy is loading"), "{note}");
    std::thread::sleep(Duration::from_millis(1500));
    assert_eq!(calls.load(Ordering::SeqCst), 0, "not while busy");
    // Both idle at the same moment: one after the other.
    crate::server::web::test_busy(&a.api, false);
    crate::server::web::test_busy(&b.api, false);
    wait_for("both ran the updater", || calls.load(Ordering::SeqCst) == 2);
    assert_eq!(most.load(Ordering::SeqCst), 1, "one at a time");
    let order = order.lock().unwrap().clone();
    assert!(order.len() == 2 && order[0] != order[1], "{order:?}");
    // Nothing was installed: each says so and does not try again at once.
    wait_for("both say what happened", || {
        [&a, &b].iter().all(|n| upgrade_of(n)["state"] == "no_release")
    });
    assert!(upgrade_of(&a)["note"].as_str().unwrap().contains("the update failed"));
    std::thread::sleep(Duration::from_millis(1500));
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    remove(vec![a, b]);
    std::fs::remove_dir_all(&feeds).ok();
}

/// A member alone in its cluster updates for a published release too; not with
/// `--no-update-check`, and not for a release that is not newer than what it runs.
#[cfg(feature = "update")]
#[test]
fn a_published_release_and_its_switches() {
    let feeds = state_dir("feeds-switches");
    let Some(newer) = crate::server::web::test_feed(&feeds, "v9999.0.0") else {
        return;
    };
    let same = crate::server::web::test_feed(&feeds, &format!("v{}", env!("CARGO_PKG_VERSION"))).unwrap();
    let counted = |calls: &Arc<AtomicUsize>| {
        let c = calls.clone();
        move |n: &Node| {
            n.api.cluster.auto.set_updater(
                Ok(()),
                Arc::new(move |_| {
                    c.fetch_add(1, Ordering::SeqCst);
                    json!({"state": "up_to_date", "version": env!("CARGO_PKG_VERSION")})
                }),
            )
        }
    };
    let (n_alone, n_off, n_equal) = (
        Arc::new(AtomicUsize::new(0)),
        Arc::new(AtomicUsize::new(0)),
        Arc::new(AtomicUsize::new(0)),
    );
    let alone = updating_node("pub-alone", &newer, true, counted(&n_alone));
    let off = updating_node("pub-off", &newer, false, counted(&n_off));
    let equal = updating_node("pub-equal", &same, true, counted(&n_equal));
    wait_for("the lone member ran the updater", || n_alone.load(Ordering::SeqCst) == 1);
    wait_for("and says what happened", || upgrade_of(&alone)["state"] == "no_release");
    let u = upgrade_of(&alone);
    assert_eq!((&u["published"], &u["reason"]), (&json!("9999.0.0"), &json!("release")), "{u}");
    // The equal one has checked by now; the one that may not check has not.
    wait_for("the check of the equal release", || {
        let (status, body) = request(equal.addr(), "GET", "/api/web/update", "");
        status == 200 && json_of(&body)["state"] == "up_to_date"
    });
    std::thread::sleep(Duration::from_millis(1500));
    for (n, calls, what) in [(&off, &n_off, "--no-update-check"), (&equal, &n_equal, "an equal release")] {
        assert_eq!(calls.load(Ordering::SeqCst), 0, "{what}");
        let u = upgrade_of(n);
        assert_eq!(
            (&u["state"], &u["published"], &u["reason"]),
            (&json!("current"), &json!(null), &json!(null)),
            "{what}: {u}"
        );
    }
    assert_eq!(n_alone.load(Ordering::SeqCst), 1, "once");
    remove(vec![alone, off, equal]);
    std::fs::remove_dir_all(&feeds).ok();
}

// ---- the pace of the polls ---------------------------------------------------------------------

/// The fast interval of the tests' timing.
const FAST: Duration = Duration::from_millis(150);

/// The directories a test made, removed when it ends, passed or not (declared before the
/// nodes, so dropped after them).
struct Tidy(Vec<PathBuf>);

impl Drop for Tidy {
    fn drop(&mut self) {
        for d in &self.0 {
            let _ = std::fs::remove_dir_all(d);
        }
    }
}

/// A node whose idle heartbeat is `idle`, and which keeps the fast interval for 300 ms after
/// the membership changed.
fn paced(tag: &str, opts: &str, idle: Duration, tidy: &mut Tidy, tune: impl FnOnce(&mut ServerOptions)) -> Node {
    let dir = state_dir(tag);
    tidy.0.push(dir.clone());
    node_in(dir, opts, |o| {
        o.cluster.idle = Some(idle);
        o.cluster.settle = Some(Duration::from_millis(300));
        tune(o);
    })
}

/// `n`'s side of member `other`, read in the process (a request for the view would count as a
/// client watching, and keep the fast interval).
fn peer_of(n: &Node, other: &Node) -> Option<Arc<super::super::peer::Peer>> {
    super::lock(&n.api.cluster.st).members.get(&other.id()).map(|m| m.peer.clone())
}

fn reaches(n: &Node, other: &Node) -> bool {
    peer_of(n, other).is_some_and(|p| p.is_up())
}

/// The interval `n` polls `other` at now.
fn every(n: &Node, other: &Node) -> Option<Duration> {
    peer_of(n, other).map(|p| p.beat().0)
}

fn polls(n: &Node, other: &Node) -> u64 {
    peer_of(n, other).map_or(0, |p| p.beat().1)
}

/// Whether `n`'s next poll of `other` is more than `d` away.
fn next_poll_after(n: &Node, other: &Node, d: Duration) -> bool {
    peer_of(n, other).and_then(|p| p.due_in()).is_some_and(|left| left > d)
}

/// Holds back the polls by the clock between `a` and `b` ([`super::super::peer::Peer::hold`]),
/// from a moment when neither has one under way: each side's peer of the other.
fn hold_polls(a: &Node, b: &Node) -> (Arc<super::super::peer::Peer>, Arc<super::super::peer::Peer>) {
    let (ab, ba) = (peer_of(a, b).unwrap(), peer_of(b, a).unwrap());
    wait_for("no poll is under way", || {
        ab.hold(true);
        ba.hold(true);
        // (Held, with the next one still to come: none began, and none will by the clock.)
        let quiet = [&ab, &ba].iter().all(|p| p.due_in().is_some_and(|d| !d.is_zero()));
        if !quiet {
            ab.hold(false);
            ba.hold(false);
        }
        quiet
    });
    (ab, ba)
}

/// Whether `n` holds that `other` has model `id` loaded.
fn knows_loaded(n: &Node, other: &Node, id: &str) -> bool {
    peer_of(n, other).and_then(|p| p.snapshot()).is_some_and(|r| {
        r["models"]
            .as_array()
            .is_some_and(|m| m.iter().any(|x| x["id"] == id && x["loaded"] == true))
    })
}

/// Whether `n` holds that `other` runs no request of model `id` (what it last heard of it:
/// a request that ended there a moment ago still counts until `other` says so, and a model
/// that runs one request at a time is then taken for busy, and the next request goes
/// elsewhere).
fn knows_idle(n: &Node, other: &Node, id: &str) -> bool {
    peer_of(n, other).and_then(|p| p.snapshot()).is_some_and(|r| {
        r["models"]
            .as_array()
            .is_some_and(|m| m.iter().any(|x| x["id"] == id && x["requests"] == 0))
    })
}

fn count(a: &std::sync::atomic::AtomicU64) -> u64 {
    a.load(Ordering::Relaxed)
}

/// A member is polled by one thread, the same from poll to poll, and the probes of its
/// addresses and the connections served run on threads that are used again: forty polls and
/// more than a dozen probes and connections start no thread.
#[test]
fn a_poll_starts_no_thread() {
    let mut tidy = Tidy(Vec::new());
    let a = paced("thread-a", "", Duration::from_secs(2), &mut tidy, |_| {});
    let b = paced("thread-b", "", Duration::from_secs(2), &mut tidy, |_| {});
    b.join(&a);
    wait_for("a and b see each other", || up(&a, &b) && up(&b, &a));
    // (The first probes, and the connections they and the polls arrive on, have their threads.)
    let pool = &a.api.cluster.pool;
    wait_for("the first probes are done", || {
        a.cluster();
        pool.counts().1 >= 8
    });
    let peer = peer_of(&a, &b).unwrap();
    let (_, polls0, thread0) = peer.beat();
    let (threads0, jobs0) = pool.counts();
    assert!(thread0.is_some());
    assert_eq!(count(&a.api.peers.tally.workers), 1);
    // (A client reads the view all along: the polls stay at the fast interval.)
    wait_for("forty more polls and a dozen more jobs", || {
        a.cluster();
        peer.beat().1 >= polls0 + 40 && pool.counts().1 >= jobs0 + 12
    });
    let (_, polls1, thread1) = peer.beat();
    assert_eq!(thread1, thread0, "the same thread polled {} times", polls1 - polls0);
    assert_eq!(count(&a.api.peers.tally.workers), 1, "one poll thread for the one member");
    // (Jobs that had not run at once before may, and how many do is the machine's affair:
    // "a thread or two more, eight at most" failed on four cores beside a hundred spinning
    // jobs, where jobs wait for the processor and overlap. Not a thread a job: fewer than
    // one for two.)
    let (threads1, jobs1) = pool.counts();
    assert!(
        (threads1 - threads0.min(threads1)) * 2 <= jobs1 - jobs0,
        "{} jobs on {threads1} threads ({threads0} before)",
        jobs1 - jobs0
    );
    // The member leaves: its poll thread ends, and one is started when it is back.
    assert_eq!(request(b.addr(), "POST", "/v1/cluster/leave", "{}").0, 200);
    wait_for("b is forgotten", || a.sees(&b.id()).is_none());
    let left = peer.beat().1;
    std::thread::sleep(FAST * 4);
    // (At most the one poll that was under way as it left: none begins.)
    let left = (left, peer.beat().1);
    assert!(left.1 <= left.0 + 1, "a member that left is not polled: {left:?}");
    let left = left.1;
    b.join(&a);
    wait_for("b is back", || up(&a, &b) && up(&b, &a));
    // (One more would be a member dropped and taken in again as it came back: what `a` holds
    // of it then says why.)
    assert_eq!(
        count(&a.api.peers.tally.workers),
        2,
        "one poll thread for each stay of the member: {:?}",
        a.sees(&b.id())
    );
    assert!(peer_of(&a, &b).is_some_and(|p| Arc::ptr_eq(&p, &peer)));
    // (Its new thread polls: once it has, which on a busy machine is after b, which joined
    // and told a so itself, is seen up.)
    wait_for("the member that is back is polled again", || peer.beat().1 > left);
}

/// A node that joins is taken in by the member once it holds the cluster's secret, not at the
/// link by which it first asks whether the member answers with it: until it has told the
/// members of the cluster it leaves, its own port refuses the new cluster's members. A member
/// that took it in at that first link polled a node that refused it ("a different cluster
/// secret"), and, with the tests' patience, dropped it as a stranger and took it in again when
/// it connected next: a warning, a member that left and joined the map, a second poll thread.
#[test]
fn a_node_that_joins_is_met_once_it_has_the_secret() {
    let mut tidy = Tidy(Vec::new());
    let a = paced("late-a", "", Duration::from_secs(2), &mut tidy, |_| {});
    let b = paced("late-b", "", Duration::from_secs(2), &mut tidy, |_| {});
    // Between the member's answer and the secret: longer than a member keeps a node it never
    // reached and that does not connect. (The join waits there until this test lets it go on,
    // by the test's own clock: a wait of a given length could end, on a busy machine, while
    // the test still looks.)
    let patience = a.api.cluster.timing.stranger;
    struct LetGo<'a>(&'a std::sync::Mutex<Duration>);
    impl Drop for LetGo<'_> {
        fn drop(&mut self) {
            *self.0.lock().unwrap_or_else(|e| e.into_inner()) = Duration::ZERO;
        }
    }
    *super::lock(&b.api.cluster.join_pause) = Duration::from_secs(3600);
    let body = json!({"addr": a.addr().to_string(), "secret": a.secret()}).to_string();
    let to = b.addr();
    std::thread::scope(|s| {
        let joined = s.spawn(move || request(to, "POST", "/v1/cluster/join", &body));
        // (Passed or not, the join is let go: the scope waits for it.)
        let let_go = LetGo(&b.api.cluster.join_pause);
        // All that time `a` knows no member, and polls nothing.
        let nobody = |since: Instant| {
            assert!(
                super::lock(&a.api.cluster.st).members.is_empty(),
                "taken in {:?} into the join",
                since.elapsed()
            );
            assert_eq!(count(&a.api.peers.tally.workers), 0);
        };
        let t0 = Instant::now();
        wait_for("the member answered, and b's join waits", || {
            nobody(t0);
            b.api.cluster.join_paused.load(Ordering::Relaxed)
        });
        let waiting = Instant::now();
        while waiting.elapsed() < patience + Duration::from_millis(600) {
            nobody(t0);
            std::thread::sleep(Duration::from_millis(20));
        }
        drop(let_go);
        let (status, out) = joined.join().unwrap();
        assert_eq!(status, 200, "{out}");
    });
    wait_for("a and b see each other", || up(&a, &b) && up(&b, &a));
    let peer = peer_of(&a, &b).unwrap();
    // Taken in once, and kept: one poll thread, then and after the time a stranger is given.
    // (Up, when the machine lets a poll through; the same member all along is what counts.)
    std::thread::sleep(patience + Duration::from_millis(300));
    wait_for("a still reaches b", || up(&a, &b));
    assert!(peer_of(&a, &b).is_some_and(|p| Arc::ptr_eq(&p, &peer)));
    assert_eq!(count(&a.api.peers.tally.workers), 1, "{:?}", a.sees(&b.id()));
}

/// Nothing moves: the interval between two polls of a member doubles up to the idle one, the
/// members stay up between two slow polls, and a client that reads the view brings the fast
/// interval back at once, on the member it reads.
#[test]
fn an_idle_cluster_slows_down_and_wakes() {
    let idle = Duration::from_secs(2);
    let mut tidy = Tidy(Vec::new());
    let a = paced("idle-a", "", idle, &mut tidy, |_| {});
    let b = paced("idle-b", "", idle, &mut tidy, |_| {});
    b.join(&a);
    wait_for("a and b reach each other", || reaches(&a, &b) && reaches(&b, &a));
    wait_for("the polls slow down to the idle interval", || {
        every(&a, &b) == Some(idle) && every(&b, &a) == Some(idle)
    });
    // One and a half idle intervals: a poll or two each way (twenty at the fast interval),
    // and neither member is ever seen down in between.
    let (t0, a0, b0) = (Instant::now(), polls(&a, &b), polls(&b, &a));
    while t0.elapsed() < idle * 3 / 2 {
        assert!(reaches(&a, &b) && reaches(&b, &a), "a member was down between two slow polls");
        std::thread::sleep(Duration::from_millis(25));
    }
    // (Three in one and a half intervals; as many more as the machine made this loop last.)
    let (na, nb, took) = (polls(&a, &b) - a0, polls(&b, &a) - b0, t0.elapsed());
    let most = (took.as_millis() / idle.as_millis()) as u64 + 2;
    assert!(na <= most && nb <= most, "{na} and {nb} polls in {took:?}");
    wait_for("each polled the other meanwhile", || polls(&a, &b) > a0 && polls(&b, &a) > b0);
    assert_eq!((every(&a, &b), every(&b, &a)), (Some(idle), Some(idle)));
    // A client reads a's view: a polls at the fast interval again, by a poll made for the
    // reader and not by its next slow one; b, which nobody reads, does not. (Read while the
    // slow poll is further away than a reader keeps the fast interval for, and what a holds
    // of b is no longer fresh: only a poll made at once finds the reader still there. A
    // machine too busy to make it in that time is read again, as a client that watches does.)
    let watch = a.api.cluster.timing.watch;
    assert!(watch + Duration::from_millis(400) < idle);
    wait_for("a polls fast again", || {
        let old = peer_of(&a, &b).and_then(|p| p.heard_ago()).is_some_and(|t| t > FAST * 2);
        if !old || !next_poll_after(&a, &b, watch + Duration::from_millis(200)) {
            return false;
        }
        a.cluster();
        let read = Instant::now();
        while read.elapsed() < watch + Duration::from_millis(300) {
            if every(&a, &b) == Some(FAST) {
                return true;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        false
    });
    assert_eq!(every(&b, &a), Some(idle));
    // Nobody reads any more: slow again.
    wait_for("a slows down again", || every(&a, &b) == Some(idle));
}

/// What changes on a member reaches the others at once, not at their next slow poll: a model
/// loaded on one is known loaded on the other within a second, while the next polls were more
/// than three seconds away. And the first request after a quiet time goes where it should: the
/// member that was asked asks the other for its state first.
#[test]
fn a_change_is_told_at_once() {
    let mut tidy = Tidy(Vec::new());
    let model = tiny_chat("pace-push");
    tidy.0.push(model.clone());
    let opts = format!("model=m={},device=cpu", model.display());
    let idle = Duration::from_secs(30);
    let a = paced("push-a", &opts, idle, &mut tidy, |_| {});
    let b = paced("push-b", &opts, idle, &mut tidy, |_| {});
    b.join(&a);
    wait_for("a and b reach each other", || reaches(&a, &b) && reaches(&b, &a));
    let far = Duration::from_secs(3);
    wait_for("the next polls are far away", || {
        next_poll_after(&a, &b, far) && next_poll_after(&b, &a, far)
    });
    // From here each polls the other when its server asks for a poll, and not because the time
    // has come: what is counted below is what the servers did. (By the clock, "far away" was
    // three seconds, and the request below takes longer than that on a busy machine: a's own
    // poll came in the middle of it, and a "knew by a poll" what b was about to tell it.)
    let (ab, ba) = hold_polls(&a, &b);
    assert!(!knows_loaded(&a, &b, "m"));
    // b is asked for the model, directly: it loads it.
    let asked = polls(&a, &b);
    let (status, out) = chat(b.addr(), "m", "hello");
    assert_eq!(status, 200, "{out}");
    wait_for("a knows that b has it loaded", || knows_loaded(&a, &b, "m"));
    // a did not ask: b told it, with a poll of its own.
    assert_eq!(polls(&a, &b), asked, "a knows without having polled b");
    assert!(count(&b.api.peers.tally.pushes) > 0, "b told a");
    assert!(a.api.models().iter().all(|x| !x.2), "nothing is loaded on a");
    // Quiet again, and what a holds of b is older than a fast poll would leave it: b's request
    // is over, b has told all it had to tell (what it said last is what it is, and no poll of
    // either is on its way), and nothing was heard of b for three fast intervals. Nothing
    // makes that fresh again before a's request does: the clock's polls are held.
    // (And a holds that b's request is over: while it held that b ran one, it took b for busy
    // and loaded the model itself, as it did when its poll of b for this decision took longer
    // than it waits for one, on a machine busy enough.)
    wait_for("quiet again", || {
        // (What b said last, read before what it is: both take the same lock.)
        let said = super::lock(&b.api.cluster.motion).said;
        !b.api.cluster.in_motion(&b.api)
            && said == b.api.cluster.digest(&b.api)
            && ab.at_rest()
            && ba.at_rest()
            && knows_idle(&a, &b, "m")
            && ab.heard_ago().is_some_and(|t| t > FAST * 3)
    });
    let (asked0, sent0, polls0) = (count(&a.api.peers.tally.on_demand), ab.counters().0, ab.beat().1);
    // a is asked: both list the model, b has it loaded, so b runs it. a asked b first.
    let (status, out) = chat(a.addr(), "m", "hello again");
    assert_eq!(status, 200, "{out}");
    assert_eq!(ab.counters().0, sent0 + 1, "the request went to b");
    assert!(a.api.models().iter().all(|x| !x.2), "and was not loaded on a");
    assert_eq!(
        count(&a.api.peers.tally.on_demand),
        asked0 + 1,
        "a asked b for its state before deciding"
    );
    assert!(ab.beat().1 > polls0);
    ab.hold(false);
    ba.hold(false);
}

/// A member that dies while the cluster is idle is found out at the next slow poll: within the
/// idle interval, and the moment it takes a connection to fail (none, on loopback).
#[test]
fn a_member_that_dies_while_idle() {
    let idle = Duration::from_secs(2);
    let mut tidy = Tidy(Vec::new());
    let a = paced("dies-a", "", idle, &mut tidy, |_| {});
    let mut b = paced("dies-b", "", idle, &mut tidy, |_| {});
    b.join(&a);
    wait_for("a and b reach each other", || reaches(&a, &b) && reaches(&b, &a));
    wait_for("the polls slow down to the idle interval", || {
        every(&a, &b) == Some(idle) && every(&b, &a) == Some(idle)
    });
    let t0 = Instant::now();
    b.stop();
    wait_for("a finds b gone", || !reaches(&a, &b));
    // (Within a heartbeat and the time a refused connection takes: Windows retries a refused
    // loopback connection for about two seconds before it says so. By the clock of the poll
    // that found out: when this thread gets to look is the machine's business.)
    let refused = Duration::from_secs(if cfg!(windows) { 4 } else { 1 });
    let found = peer_of(&a, &b).and_then(|p| p.silent_since()).unwrap_or_else(Instant::now);
    let took = found.saturating_duration_since(t0);
    assert!(took < idle + refused, "{took:?}");
    // A member that stopped answering: asked at the fast interval again for a while.
    wait_for("a polls b fast", || every(&a, &b) == Some(FAST));
    wait_for("and shows it down", || a.sees(&b.id()).is_some_and(|m| m["state"] == "down"));
}

/// A member that behaves as a release from before this (it tells nothing by itself, and polls
/// every member at the fast interval) and a current one: each polls the other at the fast
/// interval for good, requests are routed between them, and what changes on either reaches the
/// other within a few polls.
#[test]
fn a_member_from_before_the_push() {
    let mut tidy = Tidy(Vec::new());
    let model = tiny_chat("pace-old");
    tidy.0.push(model.clone());
    let idle = Duration::from_secs(30);
    let a = paced("old-a", "", idle, &mut tidy, |_| {});
    let b = paced("old-b", &format!("model=m={},device=cpu", model.display()), idle, &mut tidy, |o| {
        o.cluster.no_push = true
    });
    b.join(&a);
    wait_for("a and b reach each other", || reaches(&a, &b) && reaches(&b, &a));
    // Well after the membership settled: neither slows down.
    std::thread::sleep(Duration::from_millis(1500));
    assert_eq!((every(&a, &b), every(&b, &a)), (Some(FAST), Some(FAST)));
    let said = |n: &Node, other: &Node| peer_of(n, other).and_then(|p| p.snapshot()).map(|r| r["node"]["push"].clone());
    assert_eq!((said(&a, &b), said(&b, &a)), (Some(Value::Null), Some(json!(true))));
    let (pa, pb) = (polls(&a, &b), polls(&b, &a));
    // A model only the older member lists, asked of the current one: run by the older one.
    let (status, out) = chat(a.addr(), "m", "hello");
    assert_eq!(status, 200, "{out}");
    assert!(b.api.models().iter().any(|x| x.0 == "m" && x.2), "m was loaded on b");
    // (Within a few of a's polls, or the second they take on a machine that is not busy.)
    let (t0, asked, mut polled) = (Instant::now(), polls(&a, &b), 0);
    wait_for("a knows that b has it loaded", || {
        polled = polls(&a, &b) - asked;
        knows_loaded(&a, &b, "m")
    });
    assert!(
        polled <= 3 || t0.elapsed() < Duration::from_secs(1),
        "{:?}, {polled} polls",
        t0.elapsed()
    );
    // The current member's state reaches the older one by its polls, as before.
    wait_for("b counts a's forwarded request", || {
        peer_of(&b, &a)
            .and_then(|p| p.snapshot())
            .is_some_and(|r| r["load"]["tokens_total"].is_u64())
    });
    // Three more polls each, well within the idle interval (30 s): a busy runner can hold a
    // poll back by a few of the fast intervals, and a busier one by seconds, so the window is
    // half the idle interval, not four of the fast ones.
    let t0 = Instant::now();
    wait_for("both go on polling", || polls(&a, &b) >= pa + 3 && polls(&b, &a) >= pb + 3);
    assert!(
        t0.elapsed() < idle / 2,
        "both go on polling at the fast interval: {:?}",
        t0.elapsed()
    );
    assert_eq!((every(&a, &b), every(&b, &a)), (Some(FAST), Some(FAST)));
    // Nothing was told at once in either direction: the older member does not take it.
    assert_eq!((count(&a.api.peers.tally.pushes), count(&b.api.peers.tally.pushes)), (0, 0));
}

/// The port a node's cluster port listens on.
fn cluster_port(n: &Node) -> u16 {
    super::lock(&n.api.cluster.st).listening.as_ref().unwrap().addr.port()
}

/// The members in a state file, with their addresses.
fn saved_members(dir: &std::path::Path) -> Vec<(String, Vec<String>)> {
    super::load(dir).ok().flatten().map(|s| s.members).unwrap_or_default()
}

/// A loopback port held by something that is not a member: it takes connections and closes
/// them. Let go when dropped.
struct Squat {
    port: u16,
    stop: Arc<std::sync::atomic::AtomicBool>,
    serving: Option<std::thread::JoinHandle<()>>,
}

impl Drop for Squat {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        // (Wakes the accept.)
        let _ = std::net::TcpStream::connect(("127.0.0.1", self.port));
        if let Some(t) = self.serving.take() {
            let _ = t.join();
        }
    }
}

/// Takes a loopback port that was just let go (waiting for it), as another process would.
fn squat(port: u16) -> Squat {
    let t0 = Instant::now();
    let listener = loop {
        match std::net::TcpListener::bind(("127.0.0.1", port)) {
            Ok(l) => break l,
            Err(e) => assert!(t0.elapsed() < Duration::from_secs(60), "port {port}: {e}"),
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stop2 = stop.clone();
    let serving = std::thread::spawn(move || {
        for conn in listener.incoming() {
            drop(conn);
            if stop2.load(Ordering::Relaxed) {
                break;
            }
        }
    });
    Squat {
        port,
        stop,
        serving: Some(serving),
    }
}

/// A server that starts while its cluster port is still held for a moment (by the process it
/// replaces) waits for it and listens there again; held for longer, the port is another, which
/// is the one in the state file and the one of the start after.
#[test]
fn the_cluster_port_is_waited_for() {
    let mut tidy = Tidy(Vec::new());
    let dir = state_dir("rebind");
    tidy.0.push(dir.clone());
    let mut n = node_in(dir.clone(), "", |_| {});
    let (id, port) = (n.id(), cluster_port(&n));
    assert_eq!(super::load(&dir).unwrap().unwrap().port, port);
    n.stop();
    // Let go of a fifth of a second into the start. (The wait is ten seconds for this start, not
    // the second of the tests' timing: on a busy machine the port is let go later than that.)
    let held = squat(port);
    let release = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(200));
        drop(held);
    });
    let mut n = node_in(dir.clone(), "", |o| o.cluster.rebind = Some(Duration::from_secs(10)));
    release.join().unwrap();
    assert_eq!((n.id(), cluster_port(&n)), (id.clone(), port));
    n.stop();
    // Held throughout: another port, after the wait.
    let held = squat(port);
    let t0 = Instant::now();
    let mut n = node_in(dir.clone(), "", |_| {});
    assert!(t0.elapsed() >= n.api.cluster.timing.rebind, "{:?}", t0.elapsed());
    let moved = cluster_port(&n);
    assert_ne!(moved, port);
    assert_eq!(super::load(&dir).unwrap().unwrap().port, moved);
    n.stop();
    drop(held);
    // Both are free at the next start: the one used last.
    let n = node_in(dir.clone(), "", |_| {});
    assert_eq!((n.id(), cluster_port(&n)), (id, moved));
}

/// Whether `n` holds an address of member `id` on `port` (`used`: and it is the one in use).
fn at_port(n: &Node, id: &str, port: u16, used: bool) -> bool {
    n.sees(id).is_some_and(|m| {
        m["links"].as_array().is_some_and(|l| {
            l.iter().any(|l| {
                l["addr"].as_str().is_some_and(|x| x.ends_with(&format!(":{port}")))
                    && (!used || (l["ok"] == true && l["preferred"] == true))
            })
        })
    })
}

/// Three members that all see one another, each on a state directory of `tidy`.
fn three(tidy: &mut Tidy) -> (Node, Node, Node) {
    let mut dir = |tag: &str| {
        let d = state_dir(tag);
        tidy.0.push(d.clone());
        d
    };
    let (a, b, s) = (
        node_in(dir("a"), "", |_| {}),
        node_in(dir("b"), "", |_| {}),
        node_in(dir("s"), "", |_| {}),
    );
    b.join(&a);
    s.join(&a);
    wait_for("everyone sees everyone", || {
        up(&a, &s) && up(&b, &s) && up(&s, &a) && up(&s, &b) && up(&a, &b) && up(&b, &a)
    });
    wait_for("each wrote both others", || {
        [&a, &b, &s].iter().all(|n| saved_members(&n.dir).len() == 2)
    });
    (a, b, s)
}

#[test]
fn windows_state_replace_retries_only_transient_errors() {
    use std::io::Error;
    let mut codes = [5, 32, 33].into_iter();
    super::retry_windows_replace(|| codes.next().map_or(Ok(()), |code| Err(Error::from_raw_os_error(code)))).unwrap();
    assert!(codes.next().is_none());
    let mut calls = 0;
    let err = super::retry_windows_replace(|| {
        calls += 1;
        Err(Error::from_raw_os_error(3))
    })
    .unwrap_err();
    assert_eq!((calls, err.raw_os_error()), (1, Some(3)));
    let mut calls = 0;
    let err = super::retry_windows_replace(|| {
        calls += 1;
        Err(Error::from_raw_os_error(32))
    })
    .unwrap_err();
    assert_eq!((calls, err.raw_os_error()), (7, Some(32)));
}

/// A member's cluster port is taken when it starts again, so it listens on another: it finds
/// the others by itself, they use its new port within a few polls, and they drop what they
/// held of it on the old one, which does not come back through another member.
#[test]
fn a_member_whose_cluster_port_changed() {
    let mut tidy = Tidy(Vec::new());
    let (a, b, mut s) = three(&mut tidy);
    let (s_id, s_dir, first) = (s.id(), s.dir.clone(), cluster_port(&s));
    s.stop();
    wait_for("s is seen down", || {
        [&a, &b].iter().all(|n| n.sees(&s_id).is_some_and(|m| m["state"] == "down"))
    });
    let taken = squat(first);
    let t0 = Instant::now();
    let s = node_in(s_dir.clone(), "", |_| {});
    let second = cluster_port(&s);
    assert_eq!(s.id(), s_id);
    assert_ne!(second, first);
    wait_for("s is back on its new port", || up(&a, &s) && up(&b, &s) && up(&s, &a) && up(&s, &b));
    let took = t0.elapsed();
    eprintln!("[test: the members used the new port {took:?} after the start began]");
    // (Windows: a refused connection to the old port takes about 2 s to say so. A few polls,
    // each of which a busy machine can make take seconds: not the minutes of a member that is
    // only found again by its own start.)
    assert!(took < Duration::from_secs(45), "{took:?}");
    drop(taken);
    wait_for("the new port is the one in use", || {
        at_port(&a, &s_id, second, true) && at_port(&b, &s_id, second, true)
    });
    wait_for("the old port is dropped", || {
        !at_port(&a, &s_id, first, false) && !at_port(&b, &s_id, first, false)
    });
    // And stays so: what one member still held of it does not come back through another.
    std::thread::sleep(Duration::from_millis(700));
    assert!(!at_port(&a, &s_id, first, false) && !at_port(&b, &s_id, first, false));
    assert_eq!(super::load(&s_dir).unwrap().unwrap().port, second);
    wait_for("the others wrote its new address only", || {
        [&a, &b].iter().all(|n| {
            saved_members(&n.dir)
                .iter()
                .any(|m| m.0 == s_id && !m.1.is_empty() && m.1.iter().all(|x| x.ends_with(&format!(":{second}"))))
        })
    });
}

/// A start that ends before it met anyone does not lose the members of the state file: a
/// member whose cluster port and HTTP port are both held (by the server it replaces) takes
/// another cluster port, writes it, and ends at the HTTP port; its next start listens on a
/// port nobody knows, and finds the others by what the file still holds. And while its port
/// is not the one the others know, it does not give them up: members that are away for longer
/// than a remembered address is otherwise tried are met when they are back.
#[test]
fn a_start_that_ends_early_keeps_the_members() {
    let mut tidy = Tidy(Vec::new());
    let (mut a, mut b, mut s) = three(&mut tidy);
    let (s_id, s_dir, first) = (s.id(), s.dir.clone(), cluster_port(&s));
    let down = |a: &Node, b: &Node| [a, b].iter().all(|n| n.sees(&s_id).is_some_and(|m| m["state"] == "down"));
    s.stop();
    wait_for("s is seen down", || down(&a, &b));
    let saved = || super::load(&s_dir).unwrap().unwrap();
    assert!(!saved().moved);
    // The start that ends at once.
    let taken = squat(first);
    let http_taken = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    {
        let api = Api::new(options(&s_dir, "", |o| o.listen = http_taken.local_addr().unwrap().to_string())).unwrap();
        assert!(http::start(api.clone()).is_err());
        api.stop_cluster();
    }
    let second = saved().port;
    assert_ne!(second, first);
    assert!(saved().moved);
    let kept: Vec<String> = saved().members.into_iter().map(|m| m.0).collect();
    assert!(kept.contains(&a.id()) && kept.contains(&b.id()), "{kept:?}");
    drop((taken, http_taken));
    // The next start listens where that one did, and finds the others.
    let mut s = node_in(s_dir.clone(), "", |_| {});
    assert_eq!((s.id(), cluster_port(&s)), (s_id.clone(), second));
    wait_for("s is back after a start that ended early", || {
        up(&a, &s) && up(&b, &s) && up(&s, &a) && up(&s, &b)
    });
    wait_for("its new port is the one in use", || {
        at_port(&a, &s_id, second, true) && at_port(&b, &s_id, second, true)
    });
    // (Nobody is left who knows it at another port.)
    wait_for("the file says so", || !saved().moved && saved().members.len() == 2);

    // Everyone stops. s starts first, on yet another port, and the others only after longer
    // than a remembered address is tried for: s still looks for them, and meets them.
    let (a_dir, b_dir, a_id, b_id) = (a.dir.clone(), b.dir.clone(), a.id(), b.id());
    s.stop();
    a.stop();
    b.stop();
    let taken = squat(second);
    let mut s = node_in(s_dir.clone(), "", |_| {});
    let third = cluster_port(&s);
    assert_ne!(third, second);
    assert!(saved().moved);
    std::thread::sleep(s.api.cluster.timing.stranger + Duration::from_millis(700));
    let looked_for = |s: &Node, id: &str| {
        s.cluster()["cluster"]["seeds"]
            .as_array()
            .is_some_and(|l| l.iter().any(|x| x["id"] == id))
    };
    assert!(
        looked_for(&s, &a_id) && looked_for(&s, &b_id),
        "{}",
        s.cluster()["cluster"]["seeds"]
    );
    assert_eq!(saved().members.len(), 2);
    drop(taken);
    let (a, b) = (node_in(a_dir, "", |_| {}), node_in(b_dir, "", |_| {}));
    wait_for("s met the others when they were back", || {
        up(&a, &s) && up(&b, &s) && up(&s, &a) && up(&s, &b)
    });
    wait_for("nothing is looked for any more", || {
        !saved().moved && s.cluster()["cluster"]["seeds"].as_array().is_some_and(Vec::is_empty)
    });
    // A member of the file that is looked for is no longer when it is forgotten by hand.
    drop((a, b));
    s.stop();
    let s = node_in(s_dir.clone(), "", |_| {});
    assert!(looked_for(&s, &a_id), "{}", s.cluster()["cluster"]["seeds"]);
    let (status, out) = request(s.addr(), "POST", "/v1/cluster/forget", &json!({"id": a_id}).to_string());
    assert_eq!((status, json_of(&out)["forgotten"].as_bool()), (200, Some(true)), "{out}");
    assert!(!looked_for(&s, &a_id), "{}", s.cluster()["cluster"]["seeds"]);
    assert!(saved().members.iter().all(|m| m.0 != a_id));
}

/// A member that has as many addresses as are kept: one it lists, is reached at or connects
/// from takes the place of one that does not answer; one another member passes on does not,
/// and the address in use is never the one that goes.
#[test]
fn a_full_address_list_makes_room() {
    use super::How;
    let mut tidy = Tidy(Vec::new());
    let mut dir = |tag: &str| {
        let d = state_dir(tag);
        tidy.0.push(d.clone());
        d
    };
    let (a, b) = (node_in(dir("a"), "", |_| {}), node_in(dir("b"), "", |_| {}));
    b.join(&a);
    wait_for("a and b see each other", || up(&a, &b) && up(&b, &a));
    let c = &a.api.cluster;
    let (id, epoch) = (b.id(), super::lock(&c.st).epoch);
    let real = format!("127.0.0.1:{}", cluster_port(&b));
    // Fifteen more addresses of b where nothing answers (as its addresses on ports it left).
    let dead = |n: usize| format!("192.0.2.{n}:9");
    {
        let mut st = super::lock(&c.st);
        let m = st.members.get_mut(&id).unwrap();
        for n in 1..super::MAX_ADDRS {
            m.addrs.insert(
                dead(n),
                super::Addr {
                    ok: Some(false),
                    fails: n as u32,
                    // (Not tried while this test looks: an address being tried is not the
                    // one that goes.)
                    tried: Some(Instant::now() + Duration::from_secs(3600)),
                    ..Default::default()
                },
            );
        }
        assert_eq!(m.addrs.len(), super::MAX_ADDRS);
    }
    let addrs = || -> Vec<String> { super::lock(&c.st).members[&id].addrs.keys().cloned().collect() };
    // What another member says: no room is made for it.
    c.learn(&id, &["192.0.2.100:9".to_string()], epoch, How::Told);
    assert!(!addrs().contains(&"192.0.2.100:9".to_string()) && addrs().len() == super::MAX_ADDRS);
    // What the member lists, where it was reached, where it connected from: each takes the
    // place of the address that failed most.
    for (n, how) in [(101, How::Listed), (102, How::Reached), (103, How::Seen)] {
        let new = format!("192.0.2.{n}:9");
        c.learn(&id, std::slice::from_ref(&new), epoch, how);
        let now = addrs();
        assert!(
            now.contains(&new) && now.contains(&real) && now.len() == super::MAX_ADDRS,
            "{now:?}"
        );
    }
    let now = addrs();
    assert!(
        (13..=15).all(|n| !now.contains(&dead(n))) && (1..=12).all(|n| now.contains(&dead(n))),
        "{now:?}"
    );
    // (What it lists itself is not what goes, however often it failed.)
    assert!(now.contains(&"192.0.2.101:9".to_string()));
}

/// Members whose cluster port changed, seen from a member that cannot be told by a list it
/// trusts: members of the release before members told one another of their changes (as
/// oxinfer 0.0.27), one that can be dialed and one that cannot (another network: reverse
/// links only), and a current one that cannot be dialed. They change port while the member
/// runs, and again while it is stopped: started on a state file that holds their old
/// addresses, it uses the one at the address its connections come from, and the two others
/// over the links they keep open to it. A member that never gets a link to another still shows
/// what that one says of itself in its polls.
#[test]
fn members_on_changed_ports_seen_from_a_member_that_restarts() {
    let mut tidy = Tidy(Vec::new());
    let mut dir = |tag: &str| {
        let d = state_dir(tag);
        tidy.0.push(d.clone());
        d
    };
    let (x_dir, s_dir, g_dir, h_dir) = (dir("x"), dir("s"), dir("g"), dir("h"));
    let old = |o: &mut ServerOptions| o.cluster.no_push = true;
    let old_deaf = |o: &mut ServerOptions| {
        o.cluster.no_push = true;
        o.cluster.deaf = true;
    };
    let deaf = |o: &mut ServerOptions| o.cluster.deaf = true;
    let mut x = node_in(x_dir.clone(), "", |_| {});
    let mut s = node_in(s_dir.clone(), "", old);
    let mut g = node_in(g_dir.clone(), "", old_deaf);
    let mut h = node_in(h_dir.clone(), "", deaf);
    for n in [&s, &g, &h] {
        n.join(&x);
    }
    let (s_id, g_id, h_id) = (s.id(), g.id(), h.id());
    // Up for x: s at an address, the two others over their reverse links.
    let direct = |x: &Node, id: &str, port: u16| at_port(x, id, port, true);
    let reversed =
        |x: &Node, id: &str| x.sees(id).is_some_and(|m| m["state"] == "up") && reverse_row(x, id).is_some_and(|r| r["preferred"] == true);
    let all = |x: &Node, s: &Node, g: &Node, h: &Node| {
        up(x, s) && direct(x, &s_id, cluster_port(s)) && reversed(x, &g_id) && reversed(x, &h_id) && up(s, x) && up(g, x) && up(h, x)
    };
    wait_for("x reaches the three", || all(&x, &s, &g, &h));

    // They change port while x runs.
    let ports = [cluster_port(&s), cluster_port(&g), cluster_port(&h)];
    s.stop();
    g.stop();
    h.stop();
    let taken: Vec<Squat> = ports.iter().map(|p| squat(*p)).collect();
    let mut s = node_in(s_dir.clone(), "", old);
    let mut g = node_in(g_dir.clone(), "", old_deaf);
    let mut h = node_in(h_dir.clone(), "", deaf);
    assert!(cluster_port(&s) != ports[0] && cluster_port(&g) != ports[1] && cluster_port(&h) != ports[2]);
    wait_for("x reaches the three on their new ports", || all(&x, &s, &g, &h));
    drop(taken);

    // And again while x is stopped: it starts on a state file with their addresses of before.
    let (ports, x_port) = ([cluster_port(&s), cluster_port(&g), cluster_port(&h)], cluster_port(&x));
    x.stop();
    s.stop();
    g.stop();
    h.stop();
    let taken: Vec<Squat> = ports.iter().map(|p| squat(*p)).collect();
    // (x's port is held while the three start on ports of their own: one of them given the
    // port x let go of, x would listen elsewhere, at an address none of them knows, and they
    // would know x only at the port one of them holds: nobody could find anybody.)
    let x_held = squat(x_port);
    let s = node_in(s_dir.clone(), "", old);
    let g = node_in(g_dir.clone(), "", old_deaf);
    let h = node_in(h_dir.clone(), "", deaf);
    assert!(cluster_port(&s) != ports[0] && cluster_port(&g) != ports[1] && cluster_port(&h) != ports[2]);
    drop(x_held);
    assert!(
        saved_members(&x_dir)
            .iter()
            .any(|m| m.0 == s_id && m.1.iter().all(|a| a.ends_with(&format!(":{}", ports[0])))),
        "{:?}",
        saved_members(&x_dir)
    );
    let x = node_in(x_dir.clone(), "", |_| {});
    wait_for("x, started again, reaches the three", || all(&x, &s, &g, &h));
    // Each is shown with what it says of itself, and none at the port it left.
    for (id, port) in [(&s_id, ports[0]), (&g_id, ports[1]), (&h_id, ports[2])] {
        let m = x.sees(id).unwrap();
        assert_eq!(m["version"], env!("CARGO_PKG_VERSION"), "{m}");
        wait_for("the address of before is gone", || !at_port(&x, id, port, false));
    }
    drop(taken);

    // A member x never gets a link to (it takes no connection and opens no reverse link: the
    // protocol before them) polls x, and x shows what its polls say of it.
    let u = node_in(dir("u"), "", |o| {
        o.cluster.deaf = true;
        o.cluster.protocol = Some((1, 1));
    });
    u.join(&x);
    wait_for("x shows the member it cannot reach, with its version", || {
        x.sees(&u.id())
            .is_some_and(|m| m["state"] == "unreachable" && m["version"] == env!("CARGO_PKG_VERSION") && m["name"].is_string())
    });
    assert!(!reaches(&x, &u));
}

/// A member that left and joins again while its farewell is still remembered comes back and
/// stays: the members do not pass the farewell round among themselves and drop it again each
/// time one of them hears it. With a member that cannot be dialed, which takes the longest to
/// be up again (it is reached over links it has to open first).
#[test]
fn a_farewell_is_not_passed_round() {
    let mut tidy = Tidy(Vec::new());
    let mut dir = |tag: &str| {
        let d = state_dir(tag);
        tidy.0.push(d.clone());
        d
    };
    let (a, b, c) = (
        node_in(dir("a"), "", |_| {}),
        node_in(dir("b"), "", |_| {}),
        node_in(dir("c"), "", |_| {}),
    );
    let s = node_in(dir("s"), "", |o| o.cluster.deaf = true);
    b.join(&a);
    c.join(&a);
    s.join(&a);
    let others = [&a, &b, &c];
    let back = |s: &Node| others.iter().all(|n| up(n, s) && up(s, n));
    wait_for("everyone sees everyone", || {
        back(&s) && up(&a, &b) && up(&b, &a) && up(&a, &c) && up(&c, &a) && up(&b, &c) && up(&c, &b)
    });
    let (s_id, secret, at) = (s.id(), a.secret(), a.addr().to_string());
    for round in 0..3 {
        assert_eq!(request(s.addr(), "POST", "/v1/cluster/leave", "{}").0, 200);
        wait_for("s is forgotten", || others.iter().all(|n| n.sees(&s_id).is_none()));
        let body = json!({"addr": at, "secret": secret}).to_string();
        let (status, out) = request(s.addr(), "POST", "/v1/cluster/join", &body);
        assert_eq!(status, 200, "{out}");
        let t0 = Instant::now();
        wait_for("s is back", || back(&s));
        let took = t0.elapsed();
        // (The farewell stands for 3 s against the member's own connections; the rest is the
        // time its reverse links take, seconds more on a busy machine. Passed round, it would
        // stand for the 90 s a farewell is remembered.)
        assert!(took < Duration::from_secs(45), "round {round}: {took:?}");
        // It stays: nobody drops it again, and nobody goes on saying that it left.
        let t0 = Instant::now();
        while t0.elapsed() < Duration::from_secs(2) {
            for n in others {
                assert!(n.sees(&s_id).is_some(), "round {round}: dropped again after {:?}", t0.elapsed());
            }
            std::thread::sleep(Duration::from_millis(40));
        }
        wait_for("nobody says that s left", || {
            others
                .iter()
                .all(|n| !n.api.cluster.gossip_body()["left"].to_string().contains(&s_id))
        });
    }
}

/// A node with a key store of its own, both under `tmp`.
fn keyed_in(tmp: &std::path::Path, name: &str, tune: impl FnOnce(&mut ServerOptions)) -> Node {
    let dir = tmp.join(name);
    let keys = dir.join("keys");
    node_in(dir, "", |o| {
        o.keys_dir = Some(keys);
        tune(o);
    })
}

fn revoke_key(n: &Node, name: &str) {
    let (status, v) = request_as(n.addr(), "POST", "/v1/keys/revoke", &json!({"key": name}).to_string(), None);
    assert_eq!(status, 200, "{v}");
}

/// Keys and revocations go both ways over the exchanges one member opens: between a member
/// and one it can never dial, they ride in that one's polls and in the answers to them. With
/// an older member that opens no reverse link either (nothing the first sends ever reaches it
/// but those answers), and with a current one, reached over its reverse links.
#[test]
fn keys_travel_whichever_member_dials() {
    let tmp = super::super::keys::tests::TempDir::new("cluster-one-way");
    for (tag, old) in [("old", true), ("new", false)] {
        let a = keyed_in(&tmp.0, &format!("a-{tag}"), |_| {});
        let s = keyed_in(&tmp.0, &format!("s-{tag}"), |o| {
            o.cluster.deaf = true;
            if old {
                o.cluster.protocol = Some((1, 1));
            }
        });
        s.join(&a);
        wait_for("s sees a", || up(&s, &a));
        if old {
            wait_for("a shows s out of reach", || {
                a.sees(&s.id()).is_some_and(|m| m["state"] == "unreachable")
            });
        } else {
            wait_for("a reaches s over its reverse links", || up(&a, &s));
        }
        // Made on the member nobody dials: in its poll of a.
        let ks = make_key(&s, "from-s", "user", None);
        wait_for("a takes the key made on s", || role_on(&a, &ks) == Some("user"));
        wait_for("a wrote it", || stored_key(&a.dir, "from-s").is_some());
        // Made on a: in a's answer to a poll of s.
        let ka = make_key(&a, "from-a", "admin", None);
        wait_for("s takes the key made on a", || role_on(&s, &ka) == Some("admin"));
        wait_for("s wrote it", || stored_key(&s.dir, "from-a").is_some());
        // Revoked on the other side each: refused by both.
        revoke_key(&a, "from-s");
        wait_for("s refuses the key revoked on a", || {
            role_on(&s, &ks).is_none() && role_on(&a, &ks).is_none()
        });
        revoke_key(&s, "from-a");
        wait_for("a refuses the key revoked on s", || {
            role_on(&a, &ka).is_none() && role_on(&s, &ka).is_none()
        });
        for n in [&a, &s] {
            wait_for("both revocations are written", || {
                ["from-a", "from-s"]
                    .iter()
                    .all(|k| stored_key(&n.dir, k).is_some_and(|k| !k["revoked"].is_null()))
            });
        }
        if old {
            // All along, no poll of s by a got through.
            assert!(!reaches(&a, &s));
            assert_eq!(a.sees(&s.id()).unwrap()["state"], "unreachable");
        }
    }
}

/// What happens to the keys while a member is away reaches it when it is back, on another
/// cluster port too (its own was taken): a key made, a key revoked. A key made on it then is
/// every member's. A member that joins later takes them all, the revocation included.
#[test]
fn keys_reach_a_member_that_was_away() {
    let tmp = super::super::keys::tests::TempDir::new("cluster-away");
    let (a, b) = (keyed_in(&tmp.0, "a", |_| {}), keyed_in(&tmp.0, "b", |_| {}));
    let mut s = keyed_in(&tmp.0, "s", |_| {});
    b.join(&a);
    s.join(&a);
    wait_for("everyone sees everyone", || {
        up(&a, &b) && up(&b, &a) && up(&a, &s) && up(&s, &a) && up(&b, &s) && up(&s, &b)
    });
    let before = make_key(&a, "before", "user", None);
    wait_for("s and b take the first key", || {
        role_on(&s, &before) == Some("user") && role_on(&b, &before) == Some("user")
    });
    wait_for("s wrote it", || stored_key(&s.dir, "before").is_some());
    // (Its state file lists a member once its tick has seen it answer: stopped before that,
    // it would start again knowing nobody, at a port nobody knows.)
    wait_for("s wrote both others", || saved_members(&s.dir).len() == 2);
    let (s_id, s_dir, port) = (s.id(), s.dir.clone(), cluster_port(&s));
    s.stop();
    wait_for("s is seen down", || {
        [&a, &b].iter().all(|n| n.sees(&s_id).is_some_and(|m| m["state"] == "down"))
    });
    // While it is away: a key is made, and the one it knows is revoked.
    let away = make_key(&a, "while-away", "user", None);
    revoke_key(&b, "before");
    wait_for("a and b agree", || {
        role_on(&a, &before).is_none() && role_on(&b, &before).is_none() && role_on(&b, &away) == Some("user")
    });
    assert!(stored_key(&s_dir, "before").is_some_and(|k| k["revoked"].is_null()));
    assert!(stored_key(&s_dir, "while-away").is_none());
    // It starts again on its old store, and on another port.
    let taken = squat(port);
    let s = keyed_in(&tmp.0, "s", |_| {});
    assert_eq!(s.id(), s_id);
    assert_ne!(cluster_port(&s), port);
    wait_for("s has what was made and what was revoked", || {
        role_on(&s, &away) == Some("user") && role_on(&s, &before).is_none()
    });
    drop(taken);
    wait_for("s wrote both", || {
        stored_key(&s_dir, "while-away").is_some() && stored_key(&s_dir, "before").is_some_and(|k| !k["revoked"].is_null())
    });
    // (Its old copy brought nothing back.)
    assert!(role_on(&a, &before).is_none() && role_on(&b, &before).is_none());
    // A key made on it, where it listens now, is the others' too.
    let late = make_key(&s, "from-s", "user", None);
    wait_for("a and b take the key made on s", || {
        role_on(&a, &late) == Some("user") && role_on(&b, &late) == Some("user")
    });
    wait_for("a and b wrote it", || {
        stored_key(&a.dir, "from-s").is_some() && stored_key(&b.dir, "from-s").is_some()
    });
    // A member that joins later, through one that made none of the keys.
    let d = keyed_in(&tmp.0, "d", |_| {});
    d.join(&b);
    wait_for("d takes every key and the revocation", || {
        role_on(&d, &away) == Some("user") && role_on(&d, &late) == Some("user") && role_on(&d, &before).is_none()
    });
    wait_for("d wrote them", || {
        stored_key(&d.dir, "while-away").is_some()
            && stored_key(&d.dir, "from-s").is_some()
            && stored_key(&d.dir, "before").is_some_and(|k| !k["revoked"].is_null())
    });
}

/// A node that joins is a member of the cluster in its state file as soon as the join answers:
/// stopped before its first tick, it comes back a member and meets the cluster again.
#[test]
fn a_join_is_kept_at_once() {
    let a = node("kept-a", "");
    let mut b = node("kept-b", "");
    b.join(&a);
    let saved = saved_members(&b.dir);
    assert!(saved.iter().any(|m| m.0 == a.id()), "{saved:?}");
    let (dir, b_id) = (b.dir.clone(), b.id());
    b.stop();
    drop(b);
    let b = node_in(dir, "", |_| {});
    assert_eq!(b.id(), b_id);
    wait_for("b meets a again", || up(&b, &a) && up(&a, &b));
}

/// A node started with a join to a member that is down (its HTTP address, which says nothing
/// of its cluster port while it is down) keeps that address in its state file at once; started
/// again without the join, it looks for the member there still, and meets it once it is up.
/// Then the address is done with.
#[test]
fn a_join_to_a_member_that_is_down_is_kept() {
    let joining = |dir: &std::path::Path| super::load(dir).ok().flatten().map(|s| s.join).unwrap_or_default();
    let mut a = node("down-a", "");
    let (a_dir, a_id, a_http, secret) = (a.dir.clone(), a.id(), a.addr().to_string(), a.secret());
    a.stop();
    drop(a);
    let b_dir = state_dir("down-b");
    let mut b = node_in(b_dir.clone(), "", |o| {
        o.cluster.join = Some(a_http.clone());
        o.cluster.secret = Some(secret.clone());
    });
    assert_eq!(joining(&b.dir), vec![a_http.clone()]);
    assert_eq!(b.secret(), secret);
    let b_id = b.id();
    b.stop();
    drop(b);
    // Started again on its state alone: it still looks for the member at that address.
    let b = node_in(b_dir, "", |_| {});
    assert_eq!(b.id(), b_id);
    let seeds = b.cluster()["cluster"]["seeds"].clone();
    assert!(
        seeds.as_array().is_some_and(|s| s.iter().any(|x| x["addr"] == a_http.as_str())),
        "{seeds}"
    );
    // The member comes back (its HTTP address, its cluster port of before). (The address was
    // let go a while ago: a connection of another test that took its port meanwhile ends soon.)
    let t0 = Instant::now();
    let a = loop {
        let api = Api::new(options(&a_dir, "", |o| o.listen = a_http.clone())).unwrap();
        match http::start(api.clone()) {
            Ok(http) => {
                break Node {
                    api,
                    http: Some(http),
                    dir: a_dir.clone(),
                };
            }
            Err(e) => {
                api.stop_cluster();
                assert!(t0.elapsed() < Duration::from_secs(60), "listen on {a_http} again: {e:#}");
                std::thread::sleep(Duration::from_millis(100));
            }
        }
    };
    assert_eq!(a.id(), a_id);
    wait_for("b meets a", || up(&b, &a) && up(&a, &b));
    wait_for("the address given is done with", || joining(&b.dir).is_empty());
    wait_for("the member is kept", || saved_members(&b.dir).iter().any(|m| m.0 == a_id));
}

/// The cluster port of a member at its HTTP address, at its cluster port, and at a port that
/// takes the connection and never answers (an HTTP port too busy to): that is an error that
/// says so, not a TLS handshake with that port.
#[test]
fn the_cluster_port_of_an_address() {
    let a = node("hello-a", "");
    // (A port that answers is given the time a busy machine takes to: the short waits are for
    // the port that never does.)
    let patient = [Duration::from_secs(60), Duration::from_secs(60)];
    let waits = [Duration::from_millis(300), Duration::from_millis(500)];
    let http = a.addr().to_string();
    let cluster = format!("127.0.0.1:{}", cluster_port(&a));
    assert_eq!(super::Cluster::cluster_addr_within(&http, &patient).unwrap(), cluster);
    assert_eq!(super::Cluster::cluster_addr_within(&cluster, &patient).unwrap(), cluster);
    let silent = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = silent.local_addr().unwrap().to_string();
    // (The connections stay open until the question has its answer, however long that takes.)
    let (asked, done) = std::sync::mpsc::channel::<()>();
    let held = std::thread::spawn(move || {
        let (s, _) = silent.accept().unwrap();
        let (s2, _) = silent.accept().unwrap();
        let _ = done.recv();
        drop((s, s2));
    });
    let t0 = Instant::now();
    let e = super::Cluster::cluster_addr_within(&addr, &waits).unwrap_err().to_string();
    assert!(e.contains("did not answer") && !e.contains("secret"), "{e}");
    assert!(t0.elapsed() >= Duration::from_millis(700), "{:?}", t0.elapsed());
    drop(asked);
    held.join().unwrap();
}
