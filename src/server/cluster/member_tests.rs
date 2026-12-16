//! One member per state directory ([`super::super::member`]): a server started on the state
//! directory of a running member stays out of its cluster and leaves the directory as it is.

use super::*;
use std::collections::BTreeMap;

/// The files of a state directory: their names and bytes.
fn files(dir: &std::path::Path) -> BTreeMap<String, Vec<u8>> {
    std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap())
        // (The lock file is empty, and on Windows a held lock refuses its readers.)
        .map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            let bytes = if name == super::super::member::FILE {
                Vec::new()
            } else {
                std::fs::read(e.path()).unwrap()
            };
            (name, bytes)
        })
        .collect()
}

/// A server as `oxinfer serve` makes it with no cluster flag, on `dir`: a member again when
/// the state says it was one.
fn resumed(dir: &std::path::Path, opts: &str) -> std::result::Result<Node, String> {
    started(dir, opts, false)
}

fn started(dir: &std::path::Path, opts: &str, asked: bool) -> std::result::Result<Node, String> {
    let o = options(dir, opts, |o| {
        o.cluster.enabled = asked;
        o.cluster.resume = true;
        o.cluster.rebind = Some(Duration::from_millis(200));
    });
    let api = Api::new(o).map_err(|e| format!("{e:#}"))?;
    let http = http::start(api.clone()).unwrap();
    Ok(Node {
        api,
        http: Some(http),
        dir: dir.to_path_buf(),
    })
}

/// What a server that stays out shows and does: no cluster port, a reason, no part in the
/// map, and requests answered as by any server alone.
fn check_out(x: &Node, model: &str, how: &str) {
    let c = x.cluster()["cluster"].clone();
    assert_eq!(c["enabled"], false, "{c}");
    assert!(c["listen"].is_null(), "{c}");
    let why = c["in_use"].as_str().unwrap_or_else(|| panic!("{c}"));
    assert!(why.contains("--cluster-dir") && why.contains(how), "{why}");
    let (status, out) = chat(x.addr(), model, "hello");
    assert_eq!(status, 200, "{out}");
    assert!(json_of(&out)["choices"][0]["message"]["content"].is_string(), "{out}");
    // Nor is it made a member by a request: the directory's secret stays with its member.
    for (path, body) in [
        ("/v1/cluster/enable", "{}".to_string()),
        ("/v1/cluster/secret", "{}".to_string()),
        (
            "/v1/cluster/join",
            json!({"addr": "127.0.0.1:9", "secret": crate::server::cluster::Secret::generate().to_text()}).to_string(),
        ),
    ] {
        let (status, out) = request(x.addr(), "POST", path, &body);
        assert!(status >= 400, "{path}: {status} {out}");
        if path != "/v1/cluster/join" {
            assert!(out.contains("--cluster-dir"), "{path}: {out}");
        }
        assert!(!x.api.cluster.enabled(), "{path}");
    }
    let c = x.cluster()["cluster"].clone();
    assert!(c["in_use"].as_str().is_some_and(|w| w.contains(how)), "{c}");
}

/// Two servers on one state directory: the second, which nothing but the state makes a member,
/// stays out (a node of its own, in no map, answering its requests) and the directory's files
/// are what they were, to the byte; asked to be a member (`cluster`, `join`), it does not
/// start. When the first has ended, a server started on the directory is the member it was.
#[test]
fn a_second_server_on_a_state_directory_stays_out() {
    let model = tiny_chat("member-model");
    let spec = format!("model=m={},device=cpu", model.display());
    let mut a = node("member-a", "");
    let b = node("member-b", "");
    b.join(&a);
    wait_for("a and b see each other", || up(&a, &b) && up(&b, &a));
    let id = a.id();
    // (Until the member is in the state file: nothing more is written while nothing changes.)
    wait_for("b is in a's state file", || {
        std::fs::read_to_string(a.dir.join("state.json")).is_ok_and(|s| s.contains(&b.id()))
    });
    exchanges(&[&a, &b], 3);
    let before = files(&a.dir);
    assert!(
        before.contains_key("state.json") && before.contains_key("member.lock"),
        "{:?}",
        before.keys()
    );

    let t0 = Instant::now();
    let c = resumed(&a.dir, &spec).unwrap();
    assert!(
        t0.elapsed() >= Duration::from_millis(200),
        "the lock is waited for: {:?}",
        t0.elapsed()
    );
    assert_ne!(c.id(), id, "not the member's key");
    check_out(&c, "m", "member.lock");
    exchanges(&[&a, &b], 3);
    assert_eq!(a.cluster()["cluster"]["members"].as_array().unwrap().len(), 2);
    assert_eq!(b.cluster()["cluster"]["members"].as_array().unwrap().len(), 2);
    assert!(up(&a, &b) && up(&b, &a));
    assert!(files(&a.dir) == before, "the state directory is as it was");

    // Asked to take part, a server does not start as anything else.
    for opts in ["", "join=127.0.0.1:9;cluster_secret=oxc1-00"] {
        let e = started(&a.dir, opts, opts.is_empty()).err().expect("no second member");
        assert!(e.contains("member.lock") && e.contains("--cluster-dir"), "{e}");
    }
    assert!(files(&a.dir) == before, "the state directory is as it was");

    // The member ends: the server that stayed out can be made the member, the same node.
    a.stop();
    wait_for("b sees a down", || !up(&b, &a));
    let (status, out) = request(c.addr(), "POST", "/v1/cluster/enable", "{}");
    assert_eq!(status, 200, "{out}");
    assert_eq!(c.id(), id);
    assert!(c.cluster()["cluster"]["in_use"].is_null());
    wait_for("b sees the node up again", || {
        b.sees(&id).is_some_and(|m| m["state"] == "up") && c.sees(&b.id()).is_some_and(|m| m["state"] == "up")
    });
    drop(c);
    // And a server started on the directory by its state alone is that member.
    wait_for("b sees it down", || !b.sees(&id).is_some_and(|m| m["state"] == "up"));
    let d = resumed(&a.dir, "").unwrap();
    assert_eq!(d.id(), id);
    assert!(d.api.cluster.enabled());
    wait_for("b sees the node up once more", || b.sees(&id).is_some_and(|m| m["state"] == "up"));
}

/// The member of a directory that holds no lock (an oxinfer from before there was one): the
/// server started beside it finds the cluster port of the state taken, and answered with the
/// directory's own key. It stays out, or does not start when asked to be a member, and the
/// state file is as it was.
#[test]
fn a_member_without_the_lock_is_found_at_its_port() {
    let model = tiny_chat("member-old-model");
    let spec = format!("model=m={},device=cpu", model.display());
    let a = node("member-old-a", "");
    let b = node("member-old-b", "");
    b.join(&a);
    wait_for("a and b see each other", || up(&a, &b) && up(&b, &a));
    wait_for("b is in a's state file", || {
        std::fs::read_to_string(a.dir.join("state.json")).is_ok_and(|s| s.contains(&b.id()))
    });
    exchanges(&[&a, &b], 3);
    // (As the older release: a member, and nothing locked.)
    *super::super::lock(&a.api.cluster.member) = None;
    let state = std::fs::read(a.dir.join("state.json")).unwrap();
    let c = resumed(&a.dir, &spec).unwrap();
    assert_ne!(c.id(), a.id());
    check_out(&c, "m", "answers as this directory's node");
    let e = started(&a.dir, "", true).err().expect("no second member");
    assert!(e.contains("answers as this directory's node"), "{e}");
    exchanges(&[&a, &b], 3);
    assert_eq!(b.cluster()["cluster"]["members"].as_array().unwrap().len(), 2);
    assert!(up(&a, &b) && up(&b, &a));
    assert_eq!(std::fs::read(a.dir.join("state.json")).unwrap(), state);
    assert!(!a.dir.join("speed.json").exists());
    // (The port of a state whose member is gone is taken as before: by the server that
    // starts on it. `join_gossip_down_and_back` and the others show it.)
}
