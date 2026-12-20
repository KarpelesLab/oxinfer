//! The threads that wait on a connection another thread ends, on a system that wakes no read
//! when a connection is shut down (Windows; here [`DEAF`], which leaves the shutdown out): a
//! member's connection when the server stops, this node's reverse links, and the two ends of
//! a split model. Each stops waiting because it looks, every [`LOOK`], whether its connection
//! was ended; before that each test here waited for its connection's own time limit (two
//! minutes, a minute and a half, half an hour, for ever) and failed after its 30 s.

use super::super::super::peer::{DEAF, LOOK};
use super::super::link::Link;
use super::*;

/// Waits for `ok`, thirty seconds at most: what ends a wait here takes a quarter of a second,
/// and what it took before, more than thirty.
fn soon(what: &str, mut ok: impl FnMut() -> bool) {
    let t0 = Instant::now();
    while !ok() {
        assert!(t0.elapsed() < Duration::from_secs(30), "{what}: not after 30 s");
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// Runs `end` as a system that wakes no read does.
fn deaf(end: impl FnOnce()) {
    DEAF.with(|d| d.set(true));
    end();
    DEAF.with(|d| d.set(false));
}

/// Whether a link's other side closed it within thirty seconds (a read that times out: no).
fn closed(link: &mut Link) -> bool {
    link.tcp().set_read_timeout(Some(Duration::from_secs(30))).unwrap();
    let mut b = [0u8; 1];
    match link.read(&mut b) {
        Ok(n) => n == 0,
        Err(e) => !matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut),
    }
}

/// A member's connection, idle between two requests, ends with the server it was made to.
#[test]
fn a_members_connection_ends_with_the_server() {
    let a = node("wake-http-a", "");
    let b = node("wake-http-b", "");
    b.join(&a);
    wait_for("a and b see each other", || up(&a, &b) && up(&b, &a));
    // (A link of this test's: nothing closes it on a's side, as a member whose machine went
    // away without a word.)
    let mut link = a.api.cluster.dial(&b.id(), "http", &Value::Null).unwrap();
    let t0 = Instant::now();
    deaf(|| b.api.cluster.shutdown());
    assert!(
        closed(&mut link),
        "b still serves the connection {:?} after it stopped",
        t0.elapsed()
    );
}

/// The reverse links a node keeps open to a member that cannot dial it, each on a thread that
/// waits for the member to take it up, end with the node's part in the cluster.
#[test]
fn reverse_links_end_with_the_server() {
    // (Two minutes for a parked link, as nothing of this test should wait for: the tests'
    // two seconds would end the wait by themselves.)
    let park = Some(Duration::from_secs(120));
    let a = node_in(state_dir("wake-nat"), "", |o| {
        o.cluster.deaf = true;
        o.cluster.park = park;
    });
    let b = node_in(state_dir("wake-rev-b"), "", |o| o.cluster.park = park);
    a.join(&b);
    wait_for("each sees the other up", || up(&a, &b) && up(&b, &a));
    wait_for("b reaches a over reverse links", || {
        reverse_row(&b, &a.id()).is_some_and(|l| l["ok"] == true)
    });
    // a's links as b holds them: taken from b, which would close them when it finds a gone.
    let mut parked = Vec::new();
    wait_for("links of a parked on b", || {
        if let Some(m) = super::super::lock(&b.api.cluster.st).members.get_mut(&a.id()) {
            parked.append(&mut m.rev.parked);
        }
        !parked.is_empty()
    });
    let t0 = Instant::now();
    deaf(|| a.api.cluster.shutdown());
    for (link, _) in &mut parked {
        assert!(closed(link), "a still keeps a reverse link {:?} after it stopped", t0.elapsed());
    }
}

/// The two ends of a split model: the member that runs the last layers stops waiting for a
/// front that is gone, and a request of the front stops waiting for a member that is gone.
#[test]
fn the_ends_of_a_split_stop_waiting() {
    let dir = state_dir("wake-split");
    crate::qwen::tiny::write(&dir, false, false).unwrap();
    let a = node("wake-front", "");
    let b = node("wake-tail", "");
    b.join(&a);
    wait_for("a and b see each other", || up(&a, &b) && up(&b, &a));
    a.api.cluster_split(dir.to_str().unwrap(), &[("device", "cpu")], None).unwrap();
    let (front, tail) = (&a.api.cluster.auto, &b.api.cluster.auto);

    // The front says nothing (not even the split's hello) and stays: b waits for it, and is
    // told that it is gone.
    let silent = front.open_front().unwrap();
    wait_for("b serves the front's connection", || tail.tails_active() == 1);
    deaf(|| tail.cut_tails());
    soon("b to stop waiting for the front", || tail.tails_active() == 0);
    drop(silent);

    // The member says nothing: a request waits for its answer, and the split is ended.
    let mut asked = front.open_front().unwrap();
    wait_for("b serves the second connection", || tail.tails_active() == 1);
    let waiting = std::thread::spawn(move || {
        let mut b = [0u8; 4];
        asked.read_exact(&mut b).map_err(|e| e.to_string())
    });
    // (It waits through some looks first.)
    std::thread::sleep(LOOK * 2);
    assert!(!waiting.is_finished());
    deaf(|| front.cut_fronts());
    soon("the request to stop waiting for the member", || waiting.is_finished());
    let e = waiting.join().unwrap().unwrap_err();
    assert!(e.contains("ended here"), "{e}");
    wait_for("b lets the connection go", || tail.tails_active() == 0);
}

/// The very first link, before it can be cut: the worker took the request but is
/// waiting for a load to finish. The front leaves while the worker is still waiting.
#[test]
fn a_split_ends_while_its_worker_loads() {
    let dir = state_dir("wake-opening");
    crate::qwen::tiny::write(&dir, false, false).unwrap();
    let a = node("wake-opening-a", "");
    let b = node("wake-opening-b", "");
    b.join(&a);
    wait_for("a and b see each other", || up(&a, &b) && up(&b, &a));
    a.api.cluster_split(dir.to_str().unwrap(), &[("device", "cpu")], None).unwrap();
    let loading = b.api.models.admit_outside(1, "earlier load").unwrap();
    let c = a.api.cluster.clone();
    let opening = std::thread::spawn(move || c.auto.open_front().err().map(|e| e.to_string()));
    wait_for("the worker has the request", || b.api.cluster.auto.moving());
    std::thread::sleep(LOOK * 2);
    assert!(!opening.is_finished());
    deaf(|| a.api.cluster.leave().unwrap());
    soon("the front to stop waiting for the load", || opening.is_finished());
    let e = opening.join().unwrap().expect("the member left before the load");
    assert!(e.contains("stopped waiting"), "{e}");
    drop(loading);
}
