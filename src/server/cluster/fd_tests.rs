//! What leaves a server holding connections it never closes: a member that cannot be dialed
//! (the reverse links, counted over several of their lifetimes, stay within what the design
//! says), and a request that stops for good on a member that is down (every connection after
//! it then waits for ever, each one a descriptor). The process's descriptors themselves are
//! counted in `tests/descriptors.rs`, a process of its own: here the other tests of the library
//! open theirs at the same time.

use super::super::{REVERSE_MAX, REVERSE_POOL, lock};
use super::*;

/// A member behind a NAT keeps reverse links open to the one that cannot dial it. Each is
/// replaced at half the time it may be used and closed at one and a half: at most three
/// generations are open at once on the side that opens them, and the side that holds them
/// never holds more than [`REVERSE_MAX`], however long that goes on.
#[test]
fn reverse_links_are_replaced_and_closed() {
    let mut tidy = Tidy(Vec::new());
    let mut make = |tag: &str, deaf: bool| {
        let dir = state_dir(tag);
        tidy.0.push(dir.clone());
        node_in(dir, "", |o| o.cluster.deaf = deaf)
    };
    let a = make("fd-nat", true);
    let b = make("fd-b", false);
    a.join(&b);
    wait_for("each sees the other up", || up(&a, &b) && up(&b, &a));
    wait_for("b reaches a over reverse links", || {
        reverse_row(&b, &a.id()).is_some_and(|l| l["ok"] == true)
    });
    // Six times the two seconds a parked link may be used (the tests' timing).
    let park = a.api.cluster.timing.park;
    let (t0, mut most) = (Instant::now(), (0usize, 0usize, 0usize));
    while t0.elapsed() < park * 6 {
        std::thread::sleep(Duration::from_millis(100));
        // a: its own reverse links (and nothing else: nobody connects to it).
        let opened = lock(&a.api.cluster.st).accepted.len();
        let (parked, served) = {
            let st = lock(&b.api.cluster.st);
            (st.members.get(&a.id()).map_or(0, |m| m.rev.parked.len()), st.accepted.len())
        };
        most = (most.0.max(opened), most.1.max(parked), most.2.max(served));
    }
    // (At a moment the machine lets a link be taken up: it is not this one that is measured.)
    wait_for("the reverse path still works", || up(&b, &a) && ping(&b, &a));
    assert!(most.0 >= 1 && most.1 >= 1, "{most:?}");
    // (Three generations, and one more while a link that grew old is being closed.)
    assert!(most.0 <= 4 * REVERSE_POOL, "a kept {} links open at once", most.0);
    assert!(most.1 <= REVERSE_MAX, "b held {} parked links at once", most.1);
    // (b's connections being served: a's polls, and a link while it is being parked.)
    assert!(most.2 <= REVERSE_POOL + 4, "b noted {} connections as being served", most.2);
    drop((a, b));
}

/// One request on a thread of its own: None when no answer came within ten minutes (a request
/// that waits for a lock that is never given back must fail the test, not hang it; one that a
/// busy machine answers late is answered). Ten minutes, not one: what is told apart here is
/// "never" from "late", and late was seen to be more than 60 s for one request of a tiny model
/// through a member that takes no connection, on four cores beside a hundred spinning jobs
/// (3 tokens a second). A lock taken twice says so itself after 60 s (`watch::lock`), and the
/// request then ends with that error, well within this.
fn answer_of(addr: SocketAddr, path: &'static str) -> Option<(u16, String)> {
    within(move || request(addr, "GET", path, ""))
}

pub(super) fn within<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> Option<T> {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(f());
    });
    rx.recv_timeout(Duration::from_secs(600)).ok()
}

/// `GET /health` names the members that do not answer. It answers while one is down, and the
/// server goes on answering after it. (It took the lock of the member's state twice, once for
/// the error and once for the member's name: that request never ended, and neither did any
/// request, poll or cluster connection that needed the member's state after it. Their
/// connections stayed open: one descriptor each, until the process had none left.)
#[test]
fn health_answers_while_a_member_is_down() {
    let mut tidy = Tidy(Vec::new());
    let mut make = |tag: &str| {
        let dir = state_dir(tag);
        tidy.0.push(dir.clone());
        node_in(dir, "", |_| {})
    };
    let a = make("fd-health-a");
    let mut b = make("fd-health-b");
    a.join(&b);
    wait_for("each sees the other up", || up(&a, &b) && up(&b, &a));
    // (The warnings of the process are there too: other tests record some.)
    let of_members = |body: &str| -> usize {
        json_of(body)["warnings"].as_array().map_or(0, |w| {
            w.iter().filter(|x| x.as_str().is_some_and(|s| s.starts_with("member "))).count()
        })
    };
    let (status, body) = request(a.addr(), "GET", "/health", "");
    assert_eq!((status, of_members(&body)), (200, 0), "{body}");
    let b_id = b.id();
    b.stop();
    wait_for("a sees b down", || a.sees(&b_id).is_some_and(|m| m["state"] == "down"));
    let addr = a.addr();
    let mut answers = Vec::new();
    for path in ["/health", "/health", "/v1/models", "/v1/cluster"] {
        match answer_of(addr, path) {
            Some(x) => answers.push(x),
            None => {
                // (Not stopped: a server that is stuck does not stop either.)
                std::mem::forget((a, b));
                panic!("GET {path} got no answer while a member is down");
            }
        }
    }
    assert!(answers.iter().all(|x| x.0 == 200), "{answers:?}");
    let health = json_of(&answers[0].1);
    assert_eq!(health["degraded"], true, "{health}");
    assert_eq!(of_members(&answers[0].1), 1, "{health}");
    drop((a, b));
}

/// A request sent on to a member that takes no connection fails, or runs elsewhere, and the
/// server that sent it on goes on answering. (Up to 0.0.27 the warning it then wrote took the
/// lock of the member's state while holding it: the same end as above. Gone in 0.0.28; kept
/// from coming back here.) The member stops taking connections between two polls, several
/// times over, so that a request meets it before a poll does.
#[test]
fn a_member_that_takes_no_connection_does_not_stop_the_server() {
    let model = tiny_chat("fd-forward");
    let mut tidy = Tidy(vec![model.clone()]);
    let mut make = |tag: &str, opts: &str| {
        let dir = state_dir(tag);
        tidy.0.push(dir.clone());
        node_in(dir, opts, |_| {})
    };
    let a = make("fd-forward-a", "");
    let b = make("fd-forward-b", &format!("model=only-b={},device=cpu", model.display()));
    a.join(&b);
    wait_for("each sees the other up", || up(&a, &b) && up(&b, &a));
    let (status, out) = chat(a.addr(), "only-b", "hello");
    assert_eq!(status, 200, "{out}");
    let addr = a.addr();
    let mut failed = 0;
    let ab = peer_of(&a, &b).unwrap();
    for round in 0..6 {
        b.api.cluster.deaf.store(false, Ordering::Relaxed);
        ab.hold(false);
        wait_for("a reaches b", || reaches(&a, &b));
        // Between two polls, and no poll by the clock until the request is answered: one
        // under way when b stops taking connections keeps its connection, and the request
        // goes out on it (on a busy machine, all six did).
        wait_for("no poll of b is under way", || {
            ab.hold(true);
            let quiet = ab.at_rest() && ab.due_in().is_some_and(|d| !d.is_zero());
            if !quiet {
                ab.hold(false);
            }
            quiet
        });
        // b takes no connection from now, and a has none kept from before.
        b.api.cluster.deaf.store(true, Ordering::Relaxed);
        ab.close_idle();
        let Some((status, out)) = within(move || chat(addr, "only-b", "hello again")) else {
            std::mem::forget((a, b));
            panic!("round {round}: no answer to a request for a model of a member that takes no connection");
        };
        // (200: it went out on a link opened just before; else the member was found out.)
        assert!(matches!(status, 200 | 404 | 502 | 503), "{status}: {out}");
        failed += (status != 200) as u32;
    }
    for path in ["/health", "/v1/models", "/v1/cluster"] {
        if answer_of(addr, path).is_none_or(|x| x.0 != 200) {
            std::mem::forget((a, b));
            panic!("GET {path} got no answer after a member stopped taking connections");
        }
    }
    assert!(failed > 0, "no request met the member while it took no connection");
    drop((a, b));
}
