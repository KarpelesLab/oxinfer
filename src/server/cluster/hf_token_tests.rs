//! The Hugging Face token in a cluster (`super::super::super::hf_token`): set on one member it
//! is every member's, a member that joins later takes it, clearing it clears it everywhere, and
//! a member that was down when it was cleared does not bring it back. The tokens are made up,
//! and no hub is asked (`"validate": false`).

use super::*;

const FAKE: &str = "hf_testNotARealTokenCCCCCCCCCCCCCC0003";
const OTHER: &str = "hf_testNotARealTokenDDDDDDDDDDDDDD0004";
const PATH: &str = "/v1/settings/hf-token";

fn set(n: &Node, token: &str) -> Value {
    let body = json!({"token": token, "validate": false}).to_string();
    let (status, v) = request_as(n.addr(), "PUT", PATH, &body, None);
    assert_eq!(status, 200, "{v}");
    assert!(!v.to_string().contains(token), "{v}");
    v
}

fn clear(n: &Node) {
    let (status, v) = request_as(n.addr(), "DELETE", PATH, "", None);
    assert_eq!(status, 200, "{v}");
}

fn status(n: &Node) -> Value {
    let (status, v) = request_as(n.addr(), "GET", PATH, "", None);
    assert_eq!(status, 200, "{v}");
    v
}

fn has(n: &Node) -> Option<String> {
    n.api.hf_token.stored()
}

/// A member's store file (None: not written yet).
fn file(dir: &std::path::Path) -> Option<Value> {
    serde_json::from_str(&std::fs::read_to_string(dir.join("keys/hf-token.json")).ok()?).ok()
}

fn everyone_sees_everyone(nodes: &[&Node]) {
    wait_for("everyone sees everyone", || {
        nodes.iter().all(|a| nodes.iter().all(|b| std::ptr::eq(*a, *b) || up(a, b)))
    });
}

/// Set on one member, the token is the other's within the exchange that follows, written to
/// its store, and a member that joins later takes it; no member shows it; cleared on another
/// member than the one that set it, it is cleared on all.
#[test]
fn the_token_of_a_cluster() {
    let tmp = super::super::super::keys::tests::TempDir::new("cluster-hf-token");
    let (a, b) = (keyed_in(&tmp.0, "a", |_| {}), keyed_in(&tmp.0, "b", |_| {}));
    b.join(&a);
    everyone_sees_everyone(&[&a, &b]);
    assert_eq!((has(&a), has(&b)), (None, None));

    let v = set(&a, FAKE);
    assert_eq!(
        (&v["stored"]["source"], &v["stored"]["hint"]),
        (&json!("local"), &json!("0003")),
        "{v}"
    );
    wait_for("b takes the token set on a", || has(&b).as_deref() == Some(FAKE));
    wait_for("b wrote it", || file(&b.dir).is_some_and(|f| f["token"] == FAKE));
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = |p: std::path::PathBuf| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode(b.dir.join("keys/hf-token.json")), 0o600);
        assert_eq!(mode(b.dir.join("keys")), 0o700);
    }
    let s = status(&b);
    assert_eq!(
        (&s["stored"]["set"], &s["stored"]["source"], &s["stored"]["hint"]),
        (&json!(true), &json!("cluster"), &json!("0003")),
        "{s}"
    );
    assert_eq!(s["stored"]["updated"], v["stored"]["updated"]);
    assert!(!s.to_string().contains(FAKE));

    // A member that joins later, through the one that did not set it.
    let d = keyed_in(&tmp.0, "d", |_| {});
    d.join(&b);
    wait_for("d takes the token", || has(&d).as_deref() == Some(FAKE));
    everyone_sees_everyone(&[&a, &b, &d]);
    // Nothing a member shows of the cluster or of itself has it.
    for n in [&a, &b, &d] {
        for path in ["/v1/cluster", "/v1/cluster/models", "/v1/debug/threads", "/v1/keys", "/health"] {
            let (status, body) = request(n.addr(), "GET", path, "");
            assert_eq!(status, 200, "{path}: {body}");
            assert!(!body.contains(FAKE) && !body.contains(&FAKE[8..]), "{path} answers the token");
        }
        // Once the members agree, their exchanges carry which write, and no token.
        wait_for("the members say which write only", || {
            [&a, &b, &d]
                .iter()
                .filter(|m| !std::ptr::eq(**m, n))
                .all(|m| !n.api.cluster.gossip_to(&m.id()).to_string().contains(FAKE))
        });
    }

    // Replaced on d, then cleared on b: every member follows.
    set(&d, OTHER);
    wait_for("a and b take the token set on d", || {
        has(&a).as_deref() == Some(OTHER) && has(&b).as_deref() == Some(OTHER)
    });
    clear(&b);
    wait_for("every member has none", || [&a, &b, &d].iter().all(|n| has(n).is_none()));
    wait_for("every member wrote the clearing", || {
        [&a, &b, &d].iter().all(|n| file(&n.dir).is_some_and(|f| f["token"].is_null()))
    });
    for n in [&a, &b, &d] {
        let s = status(n);
        assert_eq!(s["stored"]["set"], json!(false), "{s}");
        let text = std::fs::read_to_string(n.dir.join("keys/hf-token.json")).unwrap();
        assert!(!text.contains(FAKE) && !text.contains(OTHER));
    }
}

/// A member that was down when the token was cleared starts again on a store that still has
/// it: it takes the clearing, and the others do not take the token back. A token set on it
/// afterwards is the others'.
#[test]
fn a_cleared_token_does_not_come_back() {
    let tmp = super::super::super::keys::tests::TempDir::new("cluster-hf-token-away");
    let (a, b) = (keyed_in(&tmp.0, "a", |_| {}), keyed_in(&tmp.0, "b", |_| {}));
    let mut s = keyed_in(&tmp.0, "s", |_| {});
    b.join(&a);
    s.join(&a);
    everyone_sees_everyone(&[&a, &b, &s]);
    set(&a, FAKE);
    wait_for("b and s take the token", || {
        has(&b).as_deref() == Some(FAKE) && has(&s).as_deref() == Some(FAKE)
    });
    wait_for("s wrote it", || file(&s.dir).is_some_and(|f| f["token"] == FAKE));
    let (s_id, s_dir) = (s.id(), s.dir.clone());
    s.stop();
    drop(s);
    wait_for("s is seen down", || {
        [&a, &b].iter().all(|n| n.sees(&s_id).is_some_and(|m| m["state"] == "down"))
    });

    // While it is away, on the member that did not set it.
    clear(&b);
    wait_for("a has none", || has(&a).is_none() && has(&b).is_none());
    assert!(file(&s_dir).is_some_and(|f| f["token"] == FAKE), "s's store still has it");

    // What s starts with is its store's token: read as a server opens it, before s starts (once
    // started, a member may tell it of the clearing before this test looks).
    let opened = super::super::super::hf_token::HfToken::open(Some(s_dir.join("keys")), false);
    assert_eq!(opened.stored().as_deref(), Some(FAKE), "it starts with what its store has");
    drop(opened);
    let s = keyed_in(&tmp.0, "s", |_| {});
    assert_eq!(s.id(), s_id);
    wait_for("s takes the clearing", || has(&s).is_none());
    wait_for("s wrote the clearing", || file(&s_dir).is_some_and(|f| f["token"].is_null()));
    // (The clearing s has is b's, the one write that is newer than its token: not one of its own.)
    assert_eq!(
        (&status(&s)["stored"]["updated"], &status(&s)["stored"]["source"]),
        (&status(&b)["stored"]["updated"], &json!("cluster"))
    );
    everyone_sees_everyone(&[&a, &b, &s]);
    // (Several exchanges later, nobody has it again.)
    let polls = |n: &Node| n.api.cluster.gossip_in.load(Ordering::Relaxed);
    let (pa, pb) = (polls(&a), polls(&b));
    wait_for("a and b heard s again", || polls(&a) >= pa + 3 && polls(&b) >= pb + 3);
    assert_eq!((has(&a), has(&b), has(&s)), (None, None, None));

    // Set on the member that was away.
    set(&s, OTHER);
    wait_for("a and b take the token set on s", || {
        has(&a).as_deref() == Some(OTHER) && has(&b).as_deref() == Some(OTHER)
    });
}

/// The CivitAI API key goes round a cluster as the Hugging Face token does, beside it: set on
/// one member it is the other's, in its own store file; cleared on the other, it is cleared on
/// both; the Hugging Face token is not touched by either.
#[test]
fn the_civitai_key_of_a_cluster() {
    const KEY: &str = "testNotARealCivitaiKeyGGGGGGGG0007";
    const KEY_PATH: &str = "/v1/settings/civitai-key";
    let key_of = |n: &Node| n.api.civitai_key.stored();
    let tmp = super::super::super::keys::tests::TempDir::new("cluster-civitai-key");
    let (a, b) = (keyed_in(&tmp.0, "a", |_| {}), keyed_in(&tmp.0, "b", |_| {}));
    b.join(&a);
    everyone_sees_everyone(&[&a, &b]);
    set(&a, FAKE);
    let body = json!({"token": KEY, "validate": false}).to_string();
    let (status, v) = request_as(a.addr(), "PUT", KEY_PATH, &body, None);
    assert_eq!(status, 200, "{v}");
    assert!(!v.to_string().contains(KEY), "{v}");
    wait_for("b takes the key set on a", || key_of(&b).as_deref() == Some(KEY));
    wait_for("b wrote it", || {
        std::fs::read_to_string(b.dir.join("keys/civitai-key.json")).is_ok_and(|t| t.contains(KEY))
    });
    wait_for("b has the token too", || has(&b).as_deref() == Some(FAKE));
    assert!(!std::fs::read_to_string(b.dir.join("keys/hf-token.json")).unwrap().contains(KEY));
    let (status, s) = request_as(b.addr(), "GET", KEY_PATH, "", None);
    assert_eq!(status, 200, "{s}");
    assert_eq!(
        (&s["stored"]["set"], &s["stored"]["source"], &s["stored"]["hint"]),
        (&json!(true), &json!("cluster"), &json!("0007")),
        "{s}"
    );
    assert!(!s.to_string().contains(KEY));
    wait_for("the members say which write only", || {
        !a.api.cluster.gossip_to(&b.id()).to_string().contains(KEY) && !b.api.cluster.gossip_to(&a.id()).to_string().contains(KEY)
    });
    let (status, v) = request_as(b.addr(), "DELETE", KEY_PATH, "", None);
    assert_eq!(status, 200, "{v}");
    wait_for("both have no key", || key_of(&a).is_none() && key_of(&b).is_none());
    assert_eq!((has(&a).as_deref(), has(&b).as_deref()), (Some(FAKE), Some(FAKE)));
}
