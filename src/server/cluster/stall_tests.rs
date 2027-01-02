//! A member that takes a request and produces nothing (`super::super::super::watch`): the
//! request goes to another member while nothing of its answer went out, ends with an error
//! event when part of it did, and the member is avoided until it generates again; a request
//! that is stuck on the member that was asked; a slow answer and a long load, which are not
//! cut; the memory a member holds for another's split model, beside which nothing more is
//! loaded than the member may hold; a member whose reverse links are asked for and let go by
//! turns.
//!
//! The limits are a few seconds here (the cluster's fast timing polls every 150 ms); a
//! generation is made to stop by a hook of the tests ([`Hang`]), at a point and for a time.
//! Those limits are counted on the tests' clock ([`stall_node`]): a request is without progress
//! for as long as it waits in that hook, and for no time while the machine computes, so that
//! a busy machine (a tiny model's token was seen to take seconds beside a hundred other jobs)
//! passes no limit that a test did not make it pass.

use super::super::super::activity::Stage;
use super::super::super::watch::{Hang, Point};
use super::super::lock;
use super::*;

/// Short limits: 3 s without a first token or between two, 8 s for a request that is never
/// listed, a load may say nothing for 30 s; a member that made no progress is avoided for 15 s
/// (longer than the other member takes to load the model and answer, on a slow machine: what
/// is asserted after the answer is that the member is still avoided).
/// (Seconds, not fractions of one: a tiny model's first token takes milliseconds, and was seen
/// to take more than 1.5 s while every test of this file ran at once beside the others.)
/// The time for a request to be listed is the clock's, whatever the node (the request has no
/// thread yet that could say it waits in a hook): eight seconds, four times what it was when a
/// busy machine was seen to pass it.
const LIMITS: &str = "stall_accept=8; stall_first=3; stall_token=3; stall_load=30; suspect=15; failover=2";

/// A node whose limits are counted on the tests' clock
/// ([`super::super::super::watch::WatchOptions::hook_clock`]): the time a request waits in a
/// [`Hang`], and none of what the machine takes to load, read a prompt or compute a token.
fn stall_node(dir: PathBuf, opts: &str, tune: impl FnOnce(&mut ServerOptions)) -> Node {
    node_in(dir, opts, |o| {
        o.watch.hook_clock = true;
        tune(o)
    })
}

/// For a node whose request a test holds for as long as the test takes (another member
/// loads a model meanwhile, which is the machine's time): no limit on a first token or
/// between two. (With the limits of a server as it comes, 180 s, the request held was
/// cancelled on a machine busy enough, and the test with it.)
fn no_limits(o: &mut ServerOptions) {
    o.watch.first = None;
    o.watch.token = None;
}

/// One of these tests at a time: each makes a generation wait on purpose, and what one
/// measures is not to be another's wait.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

fn hang(n: &Node, h: Option<Hang>) {
    *lock(&n.api.hang) = h;
}

fn stop_at(at: Point, after: u64, deaf: bool) -> Option<Hang> {
    Some(Hang {
        at,
        after,
        wait: None,
        deaf,
        busy: false,
    })
}

fn stream(addr: SocketAddr, path: &str, model: &str) -> (u16, String) {
    let body = json!({
        "model": model,
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 12,
        "temperature": 0,
        "stream": true,
    });
    request(addr, "POST", path, &body.to_string())
}

fn suspect_of(n: &Node, other: &Node) -> Value {
    n.sees(&other.id()).map_or(Value::Null, |m| m["suspect"].clone())
}

/// What a failed assertion says: on each node, its peers with what they were sent and
/// whether they are avoided (the node that sent the request on is the one that avoids).
fn seen_by(nodes: &[&Node], other: &Node) -> String {
    let mut out = format!("other={}", other.id());
    for n in nodes {
        let peers: Vec<String> = n
            .api
            .peers
            .peers()
            .iter()
            .map(|p| {
                format!(
                    "{} sent={:?} gone={} suspect={}",
                    p.addr,
                    p.counters(),
                    p.is_gone(),
                    p.suspect_json()
                )
            })
            .collect();
        out += &format!("; node {} loaded={} peers={peers:?}", n.id(), loaded(n, "m"));
    }
    out
}

fn forwarded_to(n: &Node, other: &Node) -> u64 {
    peer_of(n, other).map_or(0, |p| p.counters().0)
}

/// Three members, `m` listed on the last two, loaded on `b` alone: a request asked of `a` goes
/// to `b`.
fn three(tag: &str, tidy: &mut Tidy) -> (Node, Node, Node) {
    let dir = tiny_chat(tag);
    tidy.0.push(dir.clone());
    let m = dir.display();
    let mut make = |name: &str, opts: String| {
        let d = state_dir(&format!("{tag}-{name}"));
        tidy.0.push(d.clone());
        stall_node(d, &opts, |_| {})
    };
    // (Avoided for ten minutes here, not fifteen seconds: what these tests assert after the
    // other member's answer is that the member is still avoided, and on a loaded Windows
    // runner that answer was seen to take longer than the fifteen seconds. Nothing here waits
    // for the time to be over: a member is trusted again when it generates.)
    let limits = LIMITS.replace("suspect=15", "suspect=600");
    assert!(limits.contains("suspect=600"));
    let a = make("a", limits.clone());
    let b = make("b", format!("{limits}; model=m={m},device=cpu"));
    let c = make("c", format!("{limits}; model=m={m},device=cpu"));
    b.join(&a);
    c.join(&a);
    wait_for("everyone sees everyone", || {
        up(&a, &b) && up(&b, &a) && up(&a, &c) && up(&c, &a) && up(&b, &c) && up(&c, &b)
    });
    only_on_b(&a, &b, &c);
    (a, b, c)
}

/// `m` loaded on `b` and not on `c`, and `a` knowing it: the next request asked of `a` is
/// `b`'s. (And `a` knowing that `b` runs nothing: a request asked of `b` itself a moment ago,
/// which `a` still holds to run there until `b` says otherwise, makes `b`'s one session busy
/// to `a`, and the next request `c`'s, which would load the model. Seen on a busy machine,
/// where the member's word takes its time: the request these tests stop on `b` went to `c`.)
fn only_on_b(a: &Node, b: &Node, c: &Node) {
    let _ = c.api.unload("m");
    // (Loaded by hand: a request asked of b for a model loaded nowhere may go to c.)
    b.api.models.load_now("m", &mut |_| true).unwrap();
    wait_for("a knows where m is loaded, and idle", || {
        knows_loaded(a, b, "m") && !knows_loaded(a, c, "m") && knows_idle(a, b, "m")
    });
}

/// A request asked of `b` itself, which `b` runs: it generates again, and `a` trusts it again.
/// (Once nothing of the request before is left on `b`: while `b` still counts it, a moment
/// after it ended, its one session is taken and the request goes to `c`.)
fn direct(a: &Node, b: &Node, c: &Node) {
    hang(b, None);
    wait_for("b's requests ended", || {
        b.api.requests().is_empty() && b.api.peers.counted_here("m") == 0
    });
    let before = forwarded_to(b, c);
    let (status, out) = chat(b.addr(), "m", "direct");
    assert_eq!(status, 200, "{out}");
    assert_eq!(forwarded_to(b, c), before, "b ran it: {}", seen_by(&[a, b, c], b));
    wait_for("b is no longer suspect", || suspect_of(a, b).is_null());
}

/// A member takes a request and produces nothing: before any of the answer went out, the
/// request is cancelled there and answered by another member, whole or streamed (with one
/// opening); the member is avoided, and used again once it generates.
#[test]
fn a_member_that_makes_no_progress_is_passed_over() {
    let _serial = serial();
    let mut tidy = Tidy(Vec::new());
    let (a, b, c) = three("stall", &mut tidy);
    // b stops before the first token (and hears a cancel, as an engine does at its next step).
    hang(&b, stop_at(Point::Generate, 0, false));
    let t0 = Instant::now();
    let (status, out) = chat(a.addr(), "m", "hello");
    let took = t0.elapsed();
    assert_eq!(status, 200, "{out}");
    assert!(json_of(&out)["choices"][0]["message"]["content"].is_string(), "{out}");
    assert!(took >= Duration::from_millis(2900), "b was waited for: {took:?}");
    assert!(loaded(&c, "m"), "c answered");
    // b is suspect on a, with why; its request there was cancelled.
    let s = suspect_of(&a, &b);
    assert!(
        s["why"].as_str().is_some_and(|w| w.contains("no first token")),
        "{s}: {}",
        seen_by(&[&a, &b, &c], &b)
    );
    assert!(s["secs_left"].as_f64().is_some_and(|l| l > 0.0 && l <= 600.0), "{s}");
    wait_for("b's request ended", || b.api.requests().is_empty());
    // While it is: the next request does not go there.
    let before = forwarded_to(&a, &b);
    let (status, out) = chat(a.addr(), "m", "again");
    assert_eq!(status, 200, "{out}");
    assert_eq!(forwarded_to(&a, &b), before, "b was avoided");
    // b generates again (a request of its own): a trusts it again before the time is over.
    direct(&a, &b, &c);
    // Streamed: the same, in one stream with one opening and no error.
    only_on_b(&a, &b, &c);
    hang(&b, stop_at(Point::Generate, 0, false));
    let (status, out) = stream(a.addr(), "/v1/chat/completions", "m");
    assert_eq!(status, 200, "{out}");
    assert_eq!(out.matches("\"role\":\"assistant\"").count(), 1, "{out}");
    assert!(out.contains("\"content\":\"") && out.trim_end().ends_with("data: [DONE]"), "{out}");
    assert!(!out.contains("\"error\""), "{out}");
    assert!(loaded(&c, "m"), "c answered");
    assert!(!suspect_of(&a, &b).is_null());
    // Anthropic's stream: one message_start.
    direct(&a, &b, &c);
    only_on_b(&a, &b, &c);
    hang(&b, stop_at(Point::Generate, 0, false));
    let (status, out) = stream(a.addr(), "/v1/messages", "m");
    assert_eq!(status, 200, "{out}");
    assert_eq!(out.matches("event: message_start").count(), 1, "{out}");
    assert!(out.contains("event: message_stop") && !out.contains("event: error"), "{out}");
    hang(&b, None);
}

/// A member that takes the connection and never lists the request (it stops before the
/// request is one of its requests, as a server whose state is locked does): passed over
/// after the time allowed for that.
#[test]
fn a_request_that_is_never_listed_is_passed_over() {
    let _serial = serial();
    let mut tidy = Tidy(Vec::new());
    let (a, b, c) = three("accept", &mut tidy);
    // (Deaf: a thread that waits for a lock hears no cancel.)
    hang(&b, stop_at(Point::Accept, 0, true));
    let (status, out) = chat(a.addr(), "m", "hello");
    assert_eq!(status, 200, "{out}");
    assert!(loaded(&c, "m"), "c answered");
    let s = suspect_of(&a, &b);
    assert!(
        s["why"].as_str().is_some_and(|w| w.contains("never listed")),
        "{s}: {}",
        seen_by(&[&a, &b, &c], &b)
    );
    // b answered its polls all along: it is up, and was never taken for down.
    assert!(up(&a, &b));
    hang(&b, None);
}

/// Part of the answer went out, and the member stops: the stream ends with an error event in
/// the API's shape, and the answer is not started again elsewhere.
#[test]
fn an_answer_that_stops_ends_with_an_error() {
    let _serial = serial();
    let mut tidy = Tidy(Vec::new());
    let (a, b, c) = three("mid", &mut tidy);
    hang(&b, stop_at(Point::Token, 2, false));
    let (status, out) = stream(a.addr(), "/v1/chat/completions", "m");
    assert_eq!(status, 200, "{out}");
    assert!(out.contains("\"content\":\""), "tokens went out first: {out}");
    assert!(
        out.contains("\"code\":\"peer_stalled\"") && out.trim_end().ends_with("data: [DONE]"),
        "{out}"
    );
    assert_eq!(out.matches("\"role\":\"assistant\"").count(), 1, "{out}");
    assert!(!loaded(&c, "m"), "the answer was not started again on c");
    wait_for("b's request was cancelled", || b.api.requests().is_empty());
    // Anthropic's shape.
    direct(&a, &b, &c);
    only_on_b(&a, &b, &c);
    hang(&b, stop_at(Point::Token, 2, false));
    let (status, out) = stream(a.addr(), "/v1/messages", "m");
    assert_eq!(status, 200, "{out}");
    assert!(out.contains("event: content_block_delta"), "{out}");
    let error = out.split("event: error\ndata: ").nth(1).expect("an error event");
    let v = json_of(error.lines().next().unwrap());
    assert_eq!(v["type"], "error", "{v}");
    assert!(
        v["error"]["message"].as_str().is_some_and(|m| m.contains("stopped producing")),
        "{v}"
    );
    assert!(!loaded(&c, "m"), "{}", seen_by(&[&a, &b, &c], &b));
    hang(&b, None);
}

/// What is slow and moves is not cut: tokens that come every 500 ms for longer than any
/// limit, and a load that says it loads for longer than the limits of a generation. (On the
/// tests' clock, as every limit of this file: each token's 500 ms of waiting count, and the
/// time a busy machine takes to compute it does not, so that no token is three seconds after
/// the one before at any speed.)
#[test]
fn a_slow_answer_and_a_long_load_are_not_cut() {
    let _serial = serial();
    let mut tidy = Tidy(Vec::new());
    let (a, b, c) = three("slow", &mut tidy);
    hang(
        &b,
        Some(Hang {
            at: Point::Token,
            after: 0,
            wait: Some(Duration::from_millis(500)),
            deaf: false,
            busy: false,
        }),
    );
    let t0 = Instant::now();
    let (status, out) = stream(a.addr(), "/v1/chat/completions", "m");
    assert_eq!(status, 200, "{out}");
    assert!(
        t0.elapsed() > Duration::from_millis(3200),
        "longer than the limits: {:?}",
        t0.elapsed()
    );
    assert!(out.trim_end().ends_with("data: [DONE]") && !out.contains("\"error\""), "{out}");
    // The same, not streamed: the member says the tokens it makes, and that is progress.
    let (status, out) = chat(a.addr(), "m", "hello");
    assert_eq!(status, 200, "{out}");
    // A load of five seconds (the member says it is loading).
    hang(
        &b,
        Some(Hang {
            at: Point::Load,
            after: 0,
            wait: Some(Duration::from_secs(5)),
            deaf: false,
            busy: false,
        }),
    );
    let t0 = Instant::now();
    let (status, out) = chat(a.addr(), "m", "hello");
    assert_eq!(status, 200, "{out}");
    assert!(t0.elapsed() >= Duration::from_secs(5));
    assert!(suspect_of(&a, &b).is_null() && !loaded(&c, "m"), "b answered all three");
    hang(&b, None);
}

/// A request that is stuck on the member that was asked: said so in the status and the thread
/// list, and handed to another member that has the model when nothing was sent; alone, it is
/// left to run.
#[test]
fn a_request_that_is_stuck_here() {
    let _serial = serial();
    let mut tidy = Tidy(Vec::new());
    let dir = tiny_chat("here");
    tidy.0.push(dir.clone());
    let m = dir.display();
    let mut make = |name: &str| {
        let d = state_dir(&format!("here-{name}"));
        tidy.0.push(d.clone());
        stall_node(d, &format!("{LIMITS}; model=m={m},device=cpu"), |_| {})
    };
    let a = make("a");
    // Alone: nobody to hand it to. It is marked, listed, and goes on when the engine does.
    let (status, out) = chat(a.addr(), "m", "hello");
    assert_eq!(status, 200, "{out}");
    hang(&a, stop_at(Point::Generate, 0, true));
    let addr = a.addr();
    let asked = std::thread::spawn(move || chat(addr, "m", "hello"));
    wait_for("the request is marked as stuck", || {
        a.api.requests().iter().any(|r| r.stalled.is_some())
    });
    let (status, out) = request(a.addr(), "GET", "/v1/debug/threads", "");
    assert_eq!(status, 200, "{out}");
    let v = json_of(&out);
    let r = &v["requests"][0];
    assert!(
        r["stalled"].is_number() && r["stage"] == "generating" && r["waiting_on"].is_string(),
        "{v}"
    );
    assert!(r.get("client").is_none(), "{v}");
    let threads = v["threads"].as_array().unwrap();
    assert!(
        threads.iter().any(|t| t["doing"].to_string().contains("test: waiting at Generate")),
        "{v}"
    );
    assert!(!out.contains("hello"), "no prompt in it: {out}");
    hang(&a, None);
    let (status, out) = asked.join().unwrap();
    assert_eq!(status, 200, "{out}");
    // With another member that has the model: the request asked of a, loaded on a, is handed
    // over when a makes no progress, whole and streamed.
    let b = make("b");
    b.join(&a);
    wait_for("a and b see each other", || up(&a, &b) && up(&b, &a));
    wait_for("b knows a has it loaded", || knows_loaded(&b, &a, "m"));
    hang(&a, stop_at(Point::Generate, 0, true));
    let (status, out) = chat(a.addr(), "m", "hello");
    assert_eq!(status, 200, "{out}");
    assert!(loaded(&b, "m"), "b answered");
    // (It was handed over, not sent to b at first: a counts one time that it made no progress
    // with m. Counted, not read as "a's model is suspect now": it is for fifteen seconds, and
    // b's answer was seen to take longer, at three tokens a second on a busy machine.)
    assert_eq!(a.api.peers.strikes_here("m"), 1, "{}", a.cluster()["cluster"]["members"][0]);
    // (While a's own model is suspect: the next one goes to b at once. After that time: it
    // stops on a again, and is handed over again.)
    let before = forwarded_to(&a, &b);
    let (status, out) = stream(a.addr(), "/v1/chat/completions", "m");
    assert_eq!(status, 200, "{out}");
    assert_eq!(forwarded_to(&a, &b), before + 1);
    assert_eq!(out.matches("\"role\":\"assistant\"").count(), 1, "{out}");
    // Streamed, with a asked first again once its time is over.
    wait_for("a's model is no longer suspect", || {
        a.cluster()["cluster"]["members"][0]["suspect"].is_null()
    });
    let _ = b.api.unload("m");
    wait_for("a knows b unloaded it", || !knows_loaded(&a, &b, "m"));
    let (status, out) = stream(a.addr(), "/v1/chat/completions", "m");
    assert_eq!(status, 200, "{out}");
    assert_eq!(out.matches("\"role\":\"assistant\"").count(), 1, "{out}");
    assert!(out.contains("\"content\":\"") && !out.contains("\"error\""), "{out}");
    assert!(loaded(&b, "m"), "b answered the stream");
    hang(&a, None);
}

/// A member that holds the last layers of another member's split model does not load another
/// model beside them beyond what it may hold: the request goes to a member with room, a load
/// by hand is refused with the reason, and the same load is taken once the layers are let go.
#[test]
fn a_split_tail_counts_against_the_budget() {
    let _serial = serial();
    let mut tidy = Tidy(Vec::new());
    let base = state_dir("tail-models");
    tidy.0.push(base.clone());
    std::fs::create_dir_all(&base).unwrap();
    let q = base.join("q");
    crate::qwen::tiny::write(&q, false, false).unwrap();
    let other = tiny_chat("tail-other");
    tidy.0.push(other.clone());
    let (q, other) = (q.display().to_string(), other.display().to_string());
    let mut make = |name: &str, opts: String| {
        let d = state_dir(&format!("tail-{name}"));
        tidy.0.push(d.clone());
        node_in(d, &opts, |_| {})
    };
    // q is said to take 1 GB: a may hold 0.3 GB, b 0.9 GB. The last layers b holds count
    // their files' bytes (a few megabytes); the other model is said to take 0.899 GB: beside
    // them it is over b's 0.9 GB.
    let split = format!("model=q={q},device=cpu,memory_gb=1,prompt_cache=none");
    let small = format!("model=other={other},device=cpu,memory_gb=0.899");
    let a = make("a", format!("memory_gb=0.3; {split}"));
    let b = make("b", format!("memory_gb=0.9; {split}; {small}"));
    b.join(&a);
    wait_for("a and b see each other", || up(&a, &b) && up(&b, &a));
    let (status, out) = chat(a.addr(), "q", "hello there");
    assert_eq!(status, 200, "{out}");
    let tails = || b.cluster()["memory"]["tails"].as_u64().unwrap_or(0);
    assert!(tails() > 1_000_000, "b holds the last layers: {}", b.cluster()["memory"]);
    let mem = b.cluster()["memory"].clone();
    assert!(
        mem["held"].as_u64() >= mem["tails"].as_u64() && mem["limit"].as_u64() == Some(900_000_000),
        "{mem}"
    );
    // Asked of b, alone with a: nobody else can take it, and b refuses to load it.
    let (status, out) = chat(b.addr(), "other", "hello");
    assert_eq!(status, 507, "{out}");
    let e = &json_of(&out)["error"];
    assert_eq!(e["code"], "insufficient_memory", "{e}");
    assert!(
        e["message"]
            .as_str()
            .is_some_and(|m| m.contains("last layers") && m.contains("cannot unload")),
        "{e}"
    );
    assert!(!loaded(&b, "other") && tails() > 0, "nothing was loaded, and the layers stay");
    // By hand: the same.
    let by_hand = b.api.models.load_now("other", &mut |_| true).map(|_| ());
    assert_eq!(by_hand.map_err(|e| e.status), Err(507));
    // A member with room joins and lists it: the request asked of b is answered there.
    let c = make("c", small.clone());
    c.join(&a);
    wait_for("b and c see each other", || up(&b, &c) && up(&c, &b));
    let (status, out) = chat(b.addr(), "other", "hello");
    assert_eq!(status, 200, "{out}");
    assert!(loaded(&c, "other") && !loaded(&b, "other"));
    assert!(tails() > 0, "the split was not touched");
    let (status, out) = chat(a.addr(), "q", "and again");
    assert_eq!(status, 200, "{out}");
    // The front lets go of q: b's layers go after their grace, and b loads the model.
    // (Once nothing holds q on a: its last answer is the client's a moment before the
    // model is let go, and an unload in that moment is told to try again.)
    wait_for("a unloads q", || a.api.unload("q").is_ok_and(|was_loaded| was_loaded));
    wait_for("b let go of the last layers", || tails() == 0);
    assert!(b.api.models.load_now("other", &mut |_| true).is_ok());
}

/// A split whose other half is gone is ended, and its model unloaded, also when the request
/// that runs then takes longer to end than the ten seconds that are waited for it: the split
/// stays the model's until the model is unloaded, and the next request sets it up again or
/// says why not. (The split was forgotten after those ten seconds: the model stayed loaded
/// with first layers whose last ones were gone, and nothing unloaded it. Seen on four cores
/// beside a hundred spinning jobs, where a cancelled request takes that long by itself.)
#[test]
fn a_split_that_ended_is_unloaded_when_its_request_ends() {
    let _serial = serial();
    let mut tidy = Tidy(Vec::new());
    let base = state_dir("ended-models");
    tidy.0.push(base.clone());
    std::fs::create_dir_all(&base).unwrap();
    let q = base.join("q");
    crate::qwen::tiny::write(&q, false, false).unwrap();
    let split = format!("model=q={},device=cpu,memory_gb=1,prompt_cache=none", q.display());
    let mut make = |name: &str, opts: String| {
        let d = state_dir(&format!("ended-{name}"));
        tidy.0.push(d.clone());
        node_in(d, &opts, |_| {})
    };
    let a = make("a", format!("memory_gb=0.3; {split}"));
    let mut b = make("b", format!("memory_gb=0.9; {split}"));
    b.join(&a);
    wait_for("a and b see each other", || up(&a, &b) && up(&b, &a));
    let (status, out) = chat(a.addr(), "q", "hello there");
    assert_eq!(status, 200, "{out}");
    assert_eq!(a.api.cluster.auto.front_of("q"), Some(b.id()));
    // A request that does not end when it is cancelled, for as long as the test holds it.
    hang(
        &a,
        Some(Hang {
            at: Point::Token,
            after: 1,
            wait: None,
            deaf: true,
            busy: true,
        }),
    );
    let addr = a.addr();
    let held = std::thread::spawn(move || chat(addr, "q", "and again"));
    // (Where the test holds it, and not on its way there: a request that is computing when
    // the other half stops ends by itself.)
    wait_for("the request is held on a", || {
        a.api.hung.load(std::sync::atomic::Ordering::SeqCst) == 1
    });
    b.stop();
    // The second time the model is to be unloaded: the wait of the first has passed.
    wait_for("the split is ended, and its model still in use", || {
        a.api.cluster.auto.front_ending("q") >= 2
    });
    assert!(loaded(&a, "q"), "the request holds the model");
    assert!(a.api.cluster.auto.front_of("q").is_some(), "and the split is still the model's");
    hang(&a, None);
    let (status, out) = held.join().unwrap();
    assert_ne!(status, 200, "the request whose split ended: {out}");
    wait_for("the model is unloaded, and the split forgotten", || {
        !loaded(&a, "q") && a.api.cluster.auto.front_of("q").is_none()
    });
}

/// Requests that wait on a member for a session of their model go to another member as soon
/// as it has a copy of the model loaded, unless they would start soon where they are; the
/// request that runs stays where it runs. Then, with requests that keep waiting, the member
/// has another one load a copy by itself, which is unloaded once nobody uses it.
#[test]
fn waiting_requests_go_to_a_new_copy() {
    let _serial = serial();
    let mut tidy = Tidy(Vec::new());
    let dir = tiny_chat("offload");
    tidy.0.push(dir.clone());
    let m = dir.display().to_string();
    let (da, db) = (state_dir("offload-a"), state_dir("offload-b"));
    tidy.0.extend([da.clone(), db.clone()]);
    // a runs one request of m (and of m2, the same files) at a time; b lists nothing.
    // (a weighs what waits by the tests' figures, not the machine's: an answer runs at 1000
    // tokens a second wherever it runs, and a request has gone without progress for the time
    // it waited in a hook that stops it, and for none in a hook that only holds it.)
    let a = stall_node(
        da,
        &format!("model=m={m},device=cpu,parallel=1; model=m2={m},device=cpu,parallel=1"),
        |o| o.watch.offload_speed = Some(1000.0),
    );
    let b = node_in(db, "auto_models=1", |_| {});
    b.join(&a);
    wait_for("a and b see each other", || up(&a, &b) && up(&b, &a));
    // A request holds a's only session (before its first token); two more wait behind it.
    hang(&a, stop_at(Point::Generate, 0, false));
    let addr = a.addr();
    let first = std::thread::spawn(move || chat(addr, "m", "first"));
    wait_for("the first request has the session", || {
        a.api
            .requests()
            .iter()
            .any(|r| r.stage != Stage::Queued && r.stage != Stage::Starting)
    });
    let waiting: Vec<_> = (0..2)
        .map(|i| {
            let addr = a.addr();
            std::thread::spawn(move || chat(addr, "m", &format!("waiting {i}")))
        })
        .collect();
    wait_for("two requests wait on a", || {
        a.api.requests().iter().filter(|r| r.stage == Stage::Queued).count() == 2
    });
    // Nobody else has m: they stay.
    std::thread::sleep(Duration::from_millis(1200));
    assert_eq!(forwarded_to(&a, &b), 0);
    // b loads a copy of m (two sessions): both go there, and are answered.
    // (Whenever a weighs them: the request that holds a's session has said nothing for longer
    // than a request may wait to "start soon", and is given that time again
    // (`peer::time_left`). Before, once the copy had answered the first of the two, a tiny
    // model's thousands of tokens a second there said that the request `first` holds the
    // session for ends in a moment, and on a busy machine, which weighed the two that far
    // apart, the second one waited behind it for good.)
    let (status, out) = post(
        b.addr(),
        "/v1/cluster/models/load",
        json!({"model": m, "id": "m", "options": "device=cpu,parallel=2", "member": "self"}),
    );
    assert_eq!(status, 200, "{out}");
    wait_loaded(&b, "m");
    for w in waiting {
        let (status, out) = w.join().unwrap();
        assert_eq!(status, 200, "{out}");
        assert!(json_of(&out)["choices"][0]["message"]["content"].is_string(), "{out}");
    }
    assert_eq!(forwarded_to(&a, &b), 2);
    // The first is still a's, and ends there once let go.
    assert!(
        a.api.requests().iter().any(|r| r.peer.is_none() && r.stage != Stage::Queued),
        "{:?}",
        a.api.requests()
    );
    hang(&a, None);
    let (status, out) = first.join().unwrap();
    assert_eq!(status, 200, "{out}");
    assert_eq!(forwarded_to(&a, &b), 2, "the first one ran on a");
    // A request that would start soon (a's answers of m2 are short and quick, as a saw) stays,
    // though a copy with a session free appears. (m2, which b does not list while the
    // requests are sent: one sent while a copy has a session free goes to it at once.)
    // (The request ahead of it is one that moves, held where it is for the test: one that
    // says nothing for seconds is no longer about to end.)
    for _ in 0..2 {
        let (status, _) = chat(a.addr(), "m2", "warm");
        assert_eq!(status, 200);
    }
    let before = forwarded_to(&a, &b);
    hang(
        &a,
        Some(Hang {
            at: Point::Generate,
            after: 0,
            wait: None,
            deaf: false,
            busy: true,
        }),
    );
    let addr = a.addr();
    let first = std::thread::spawn(move || chat(addr, "m2", "first"));
    wait_for("the first request has the session", || {
        a.api
            .requests()
            .iter()
            .any(|r| r.stage != Stage::Queued && r.stage != Stage::Starting)
    });
    let addr = a.addr();
    let soon = std::thread::spawn(move || chat(addr, "m2", "soon"));
    wait_for("it waits on a", || a.api.requests().iter().any(|r| r.stage == Stage::Queued));
    let (status, out) = post(
        b.addr(),
        "/v1/cluster/models/load",
        json!({"model": m, "id": "m2", "options": "device=cpu,parallel=2", "member": "self"}),
    );
    assert_eq!(status, 200, "{out}");
    wait_loaded(&b, "m2");
    wait_for("a knows b has m2", || knows_loaded(&a, &b, "m2"));
    std::thread::sleep(Duration::from_millis(1500));
    assert_eq!(forwarded_to(&a, &b), before, "it stayed on a");
    hang(&a, None);
    for t in [first, soon] {
        let (status, out) = t.join().unwrap();
        assert_eq!(status, 200, "{out}");
    }
    assert_eq!(forwarded_to(&a, &b), before);
}

/// A request another member sent here, which waits here for a session, moves on to a copy of
/// the model that appears on a third member, as one taken from a client would; the request
/// that runs stays.
#[test]
fn a_forwarded_request_moves_on() {
    let _serial = serial();
    let mut tidy = Tidy(Vec::new());
    let dir = tiny_chat("onward");
    tidy.0.push(dir.clone());
    let m = dir.display().to_string();
    let mut make = |name: &str, opts: String| {
        let d = state_dir(&format!("onward-{name}"));
        tidy.0.push(d.clone());
        node_in(d, &opts, no_limits)
    };
    // a lists nothing: what it is asked goes to b, which runs one request of m at a time.
    let a = make("a", String::new());
    let b = make("b", format!("model=m={m},device=cpu,parallel=1"));
    let c = make("c", "auto_models=1".to_string());
    b.join(&a);
    c.join(&a);
    wait_for("everyone sees everyone", || {
        up(&a, &b) && up(&b, &a) && up(&a, &c) && up(&c, &a) && up(&b, &c) && up(&c, &b)
    });
    b.api.models.load_now("m", &mut |_| true).unwrap();
    wait_for("a knows b has m", || knows_loaded(&a, &b, "m"));
    hang(&b, stop_at(Point::Generate, 0, false));
    let addr = a.addr();
    let first = std::thread::spawn(move || chat(addr, "m", "first"));
    wait_for("the first request has b's session", || {
        b.api
            .requests()
            .iter()
            .any(|r| r.stage != Stage::Queued && r.stage != Stage::Starting)
    });
    let addr = a.addr();
    let waiting = std::thread::spawn(move || chat(addr, "m", "waiting"));
    wait_for("a request a sent waits on b", || {
        b.api.requests().iter().any(|r| r.stage == Stage::Queued && r.origin.is_some())
    });
    // c loads a copy: the request that waits on b goes there, sent on by b.
    let (status, out) = post(
        c.addr(),
        "/v1/cluster/models/load",
        json!({"model": m, "id": "m", "options": "device=cpu,parallel=1", "member": "self"}),
    );
    assert_eq!(status, 200, "{out}");
    wait_loaded(&c, "m");
    let (status, out) = waiting.join().unwrap();
    assert_eq!(status, 200, "{out}");
    assert!(json_of(&out)["choices"][0]["message"]["content"].is_string(), "{out}");
    assert_eq!(forwarded_to(&b, &c), 1, "b sent on the request it waited with");
    assert_eq!(forwarded_to(&a, &c), 0, "a did not");
    // The first is still b's, and ends there once let go.
    hang(&b, None);
    let (status, out) = first.join().unwrap();
    assert_eq!(status, 200, "{out}");
    assert_eq!(forwarded_to(&b, &c), 1);
    assert_eq!(forwarded_to(&a, &b), 2, "a sent both to b");
}

/// A model whose requests keep waiting on the one member that has it: that member has another
/// load a copy, the requests that wait go there, and the copy is unloaded once idle.
#[test]
fn a_model_in_demand_gets_another_copy() {
    let _serial = serial();
    let mut tidy = Tidy(Vec::new());
    let dir = tiny_chat("copies");
    tidy.0.push(dir.clone());
    let m = dir.display().to_string();
    let mut make = |name: &str, opts: String| {
        let d = state_dir(&format!("copies-{name}"));
        tidy.0.push(d.clone());
        node_in(d, &opts, no_limits)
    };
    let a = make("a", format!("model=m={m},device=cpu,parallel=1"));
    let b = make("b", "auto_models=1".to_string());
    b.join(&a);
    wait_for("a and b see each other", || up(&a, &b) && up(&b, &a));
    a.api.models.load_now("m", &mut |_| true).unwrap();
    hang(&a, stop_at(Point::Generate, 0, false));
    let addr = a.addr();
    let first = std::thread::spawn(move || chat(addr, "m", "first"));
    wait_for("the first request has the session", || {
        a.api
            .requests()
            .iter()
            .any(|r| r.stage != Stage::Queued && r.stage != Stage::Starting)
    });
    let addr = a.addr();
    let waiting = std::thread::spawn(move || chat(addr, "m", "waiting"));
    // (b has the files only by their path: the same machine. It takes models on request.)
    wait_for("b has a copy of m", || loaded(&b, "m"));
    let (status, out) = waiting.join().unwrap();
    assert_eq!(status, 200, "{out}");
    assert_eq!(forwarded_to(&a, &b), 1, "the request that waited went to the copy");
    let state = b.cluster();
    assert_eq!(state["copies"], json!(["m"]));
    let replica = &state["cluster"]["members"][0]["models"][0];
    assert_eq!(replica["id"], "m");
    assert_eq!(replica["replica"], true);
    assert_eq!(replica["parallel"], 1);
    assert_eq!(replica["queued"], 0);
    hang(&a, None);
    let (status, _) = first.join().unwrap();
    assert_eq!(status, 200);
    // Unused, the copy goes (a still has m).
    wait_for("b's copy is unloaded", || !loaded(&b, "m"));
    assert!(loaded(&a, "m"));
}

/// A model loaded on a member that another, idle one runs much faster: the other loads it, the
/// request that runs on the first ends there, then the first unloads its copy, and what is
/// asked of it goes to the other. Not with `cluster_migrate=0`, nor when the other is only a
/// little faster.
#[test]
fn a_loaded_model_moves_to_a_much_faster_member() {
    let _serial = serial();
    let mut tidy = Tidy(Vec::new());
    let dir = tiny_chat("migrate");
    tidy.0.push(dir.clone());
    let m = dir.display().to_string();
    let mut make = |name: &str, opts: String| {
        let d = state_dir(&format!("migrate-{name}"));
        tidy.0.push(d.clone());
        node_in(d, &opts, no_limits)
    };
    let speed = |n: &Node, x: f64| super::super::place::TEST_SPEEDS.lock().unwrap().push((n.id(), x));
    // Only a little faster (under the factor): nothing moves.
    let a = make("a", format!("model=m={m},device=cpu,parallel=1"));
    let b = make("b", "auto_models=1".to_string());
    speed(&b, 1.5);
    b.join(&a);
    wait_for("a and b see each other", || up(&a, &b) && up(&b, &a));
    a.api.models.load_now("m", &mut |_| true).unwrap();
    std::thread::sleep(Duration::from_secs(4));
    assert!(loaded(&a, "m") && !loaded(&b, "m"));
    drop((a, b));
    // Much faster, but a may not move what it has.
    let a = make("a2", format!("cluster_migrate=0; model=m={m},device=cpu,parallel=1"));
    let b = make("b2", "auto_models=1".to_string());
    speed(&b, 10.0);
    b.join(&a);
    wait_for("a and b see each other", || up(&a, &b) && up(&b, &a));
    a.api.models.load_now("m", &mut |_| true).unwrap();
    std::thread::sleep(Duration::from_secs(4));
    assert!(loaded(&a, "m") && !loaded(&b, "m"));
    drop((a, b));
    // Much faster: it moves, after the request that runs on a.
    let a = make("a3", format!("model=m={m},device=cpu,parallel=1"));
    let b = make("b3", "auto_models=1".to_string());
    speed(&b, 10.0);
    b.join(&a);
    wait_for("a and b see each other", || up(&a, &b) && up(&b, &a));
    a.api.models.load_now("m", &mut |_| true).unwrap();
    hang(&a, stop_at(Point::Generate, 0, false));
    let addr = a.addr();
    let first = std::thread::spawn(move || chat(addr, "m", "first"));
    wait_for("the first request runs on a", || {
        a.api
            .requests()
            .iter()
            .any(|r| r.peer.is_none() && r.stage != Stage::Queued && r.stage != Stage::Starting)
    });
    wait_for("b loads m", || loaded(&b, "m"));
    assert_eq!(a.cluster()["moving"]["m"], json!(b.id()));
    std::thread::sleep(Duration::from_millis(1500));
    assert!(loaded(&a, "m"), "a keeps it while its request runs");
    hang(&a, None);
    let (status, out) = first.join().unwrap();
    assert_eq!(status, 200, "{out}");
    wait_for("a unloads its copy", || !loaded(&a, "m"));
    assert_eq!(a.cluster()["moving"], json!({}));
    wait_for("a knows", || knows_loaded(&a, &b, "m"));
    let before = forwarded_to(&a, &b);
    let (status, out) = chat(a.addr(), "m", "after");
    assert_eq!(status, 200, "{out}");
    assert_eq!(forwarded_to(&a, &b), before + 1, "what is asked of a goes to b");
    // b does not send it back (it is the faster), nor anywhere else.
    std::thread::sleep(Duration::from_secs(3));
    assert!(loaded(&b, "m") && !loaded(&a, "m"));
}

/// A member whose port answers one probe in two: the reverse links it was asked for stay while
/// that goes on, neither side says by turns that it keeps them and that it does not, and a
/// request in flight over them ends well.
#[test]
fn reverse_links_do_not_flap() {
    let _serial = serial();
    let mut tidy = Tidy(Vec::new());
    let dir = tiny_chat("flap");
    tidy.0.push(dir.clone());
    let mut make = |name: &str, opts: String, deaf: bool| {
        let d = state_dir(&format!("flap-{name}"));
        tidy.0.push(d.clone());
        stall_node(d, &opts, |o| o.cluster.deaf = deaf)
    };
    let a = make("nat", format!("{LIMITS}; model=m={},device=cpu", dir.display()), true);
    let b = make("b", LIMITS.to_string(), false);
    a.join(&b);
    wait_for("each sees the other up", || up(&a, &b) && up(&b, &a));
    let keeps = || lock(&a.api.cluster.st).members.get(&b.id()).is_some_and(|m| m.rev.wanted.is_some());
    wait_for("a keeps reverse links to b", &keeps);
    wait_for("b reaches a over them", || {
        reverse_row(&b, &a.id()).is_some_and(|l| l["ok"] == true)
    });
    // A slow answer (200 ms a token) asked of b, run by a, while a's port is open for 400 ms
    // and closed for 1.2 s by turns (closed for longer than b's probes are apart: each time,
    // b finds that it cannot dial a), three times.
    hang(
        &a,
        Some(Hang {
            at: Point::Token,
            after: 0,
            wait: Some(Duration::from_millis(200)),
            deaf: false,
            busy: false,
        }),
    );
    let addr = b.addr();
    let asked = std::thread::spawn(move || stream(addr, "/v1/chat/completions", "m"));
    // (Each turn by the clock, not by a count of pauses: a busy machine makes a pause longer,
    // and the port must not stay open for as long as the links are held after it answered.)
    let mut dropped = 0;
    for _ in 0..3 {
        for (open, ms) in [(true, 400), (false, 1200)] {
            a.api.cluster.deaf.store(!open, Ordering::Relaxed);
            let turn = Instant::now();
            while turn.elapsed() < Duration::from_millis(ms) {
                std::thread::sleep(Duration::from_millis(50));
                dropped += !keeps() as usize;
            }
        }
    }
    assert_eq!(dropped, 0, "a went on keeping its links all along");
    let (status, out) = asked.join().unwrap();
    assert_eq!(status, 200, "{out}");
    assert!(out.trim_end().ends_with("data: [DONE]") && !out.contains("\"error\""), "{out}");
    hang(&a, None);
    // The port stays open: b uses the address, and the links are let go after the hold.
    a.api.cluster.deaf.store(false, Ordering::Relaxed);
    wait_for("the links are let go", || !keeps());
    wait_for("b reaches a at its address", || up(&b, &a));
}
