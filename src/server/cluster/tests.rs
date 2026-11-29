//! Several servers of this process on loopback ports, made a cluster: joining, the map, a
//! member that goes and comes back, routing, placement, versions, and a model split by itself.
//! Tiny random checkpoints on the CPU; short intervals (`ClusterOptions::fast`).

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
    fn addr(&self) -> SocketAddr {
        self.http.as_ref().unwrap().addr()
    }

    fn id(&self) -> String {
        self.api.cluster.node_id()
    }

    /// Stops the server as a process that exits would.
    fn stop(&mut self) {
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
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("oxinfer-cluster-test-{}-{tag}-{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

fn node_in(dir: PathBuf, opts: &str, tune: impl FnOnce(&mut ServerOptions)) -> Node {
    let mut o = ServerOptions::from_pairs(opts).unwrap();
    o.set("listen", "127.0.0.1:0").unwrap();
    o.set("log", "0").unwrap();
    o.set("learn_dir", "none").unwrap();
    o.set("update_check", "0").unwrap();
    o.cluster.enabled = true;
    o.cluster.fast = true;
    o.cluster.dir = Some(dir.clone());
    tune(&mut o);
    let api = Api::new(o).unwrap();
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

fn request(addr: SocketAddr, method: &str, path: &str, body: &str) -> (u16, String) {
    let mut s = std::net::TcpStream::connect(addr).unwrap();
    write!(
        s,
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).unwrap();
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

fn wait_for(what: &str, mut ok: impl FnMut() -> bool) {
    let t0 = Instant::now();
    while !ok() {
        assert!(t0.elapsed() < Duration::from_secs(120), "{what}: not after 120 s");
        std::thread::sleep(Duration::from_millis(20));
    }
}

fn up(n: &Node, other: &Node) -> bool {
    n.sees(&other.id()).is_some_and(|m| m["state"] == "up")
}

fn tiny_chat(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("oxinfer-cluster-test-model-{tag}-{}", std::process::id()));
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
    std::thread::sleep(Duration::from_millis(600));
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
    let dir = std::env::temp_dir().join(format!("oxinfer-cluster-test-split-{}", std::process::id()));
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
    let t0 = Instant::now();
    let body = json!({"model": "q", "messages": [{"role": "user", "content": "are you there"}], "max_tokens": 8, "temperature": 0});
    let (status, out) = request(a.addr(), "POST", "/v1/chat/completions", &body.to_string());
    assert!(status >= 400, "{status} {out}");
    assert!(t0.elapsed() < Duration::from_secs(60), "the error took {:?}", t0.elapsed());
    wait_for("the split is torn down", || {
        a.api.models().iter().all(|x| !x.2) && a.api.cluster.auto.front_of("q").is_none()
    });
    // It comes back: the next request sets the split up again.
    let b2 = node_in(b_dir, &opts, |_| {});
    assert_eq!(b2.id(), b_id);
    wait_for("b is back", || up(&a, &b2) && up(&b2, &a));
    wait_for("the split works again", || {
        let body = json!({"model": "q", "messages": [{"role": "user", "content": "hello there"}], "max_tokens": 24, "temperature": 0, "logprobs": true});
        let (status, out) = request(a.addr(), "POST", "/v1/chat/completions", &body.to_string());
        status == 200 && json_of(&out)["choices"][0]["message"] == want[0].0
    });
    assert_eq!(a.api.cluster.auto.front_of("q"), Some(b_id));
    // The front unloads the model: the member lets go of the last layers.
    a.api.unload("q").unwrap();
    wait_for("the last layers are unloaded", || b2.api.cluster.auto.tail_bytes() == 0);
}

/// An engine of the process, outside the server's models, runs split over a cluster link
/// ([`Api::cluster_split`]) and gives the tokens and log-probabilities of the whole model.
#[test]
fn a_link_for_an_engine_of_the_process() {
    use crate::engine::{Engine, EngineOptions, Flow, Message};
    let dir = std::env::temp_dir().join(format!("oxinfer-cluster-test-link-{}", std::process::id()));
    crate::qwen::tiny::write(&dir, false, false).unwrap();
    let source = dir.to_str().unwrap();
    let a = node("a", "");
    let b = node("b", "");
    b.join(&a);
    wait_for("a and b see each other", || up(&a, &b) && up(&b, &a));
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
