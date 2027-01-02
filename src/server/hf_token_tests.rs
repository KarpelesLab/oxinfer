//! The Hugging Face token: its store (the round trip, the file's mode, a write that is newer or
//! older), who may read, set and clear it, what the hub's answer about it does, and that no
//! answer of the server has it. The hubs are local servers; the tokens are made up.

use super::*;
use crate::server::keys::tests::TempDir;
use crate::server::{KeyRole, ServerOptions};
use std::sync::Arc;

const FAKE: &str = "hf_testNotARealTokenAAAAAAAAAAAAAA0001";
const OTHER: &str = "hf_testNotARealTokenBBBBBBBBBBBBBB0002";

fn api(opts: &str) -> Arc<Api> {
    let mut o = ServerOptions::from_pairs(opts).unwrap();
    o.set("log", "0").unwrap();
    o.set("update_check", "0").unwrap();
    Api::new(o).unwrap()
}

fn request(method: &str, path: &str, body: &str, key: Option<&str>) -> ApiRequest {
    let mut r = ApiRequest::new(method, path, Some("application/json"), body.as_bytes().to_vec());
    r.authorization = key.map(|k| format!("Bearer {k}"));
    r
}

fn answer(out: Output) -> (u16, Value) {
    let r = out.collect();
    let v = serde_json::from_slice(&r.body).unwrap_or_else(|_| Value::String(String::from_utf8_lossy(&r.body).into_owned()));
    (r.status, v)
}

fn call(a: &Arc<Api>, method: &str, path: &str, body: &str, key: Option<&str>) -> (u16, Value) {
    answer(a.handle(&request(method, path, body, key)))
}

fn code(v: &Value) -> &str {
    v.pointer("/error/code").and_then(Value::as_str).unwrap_or("")
}

const PATH: &str = "/v1/settings/hf-token";

/// The body of a `PUT` that asks no hub.
fn unchecked(token: &str) -> String {
    json!({"token": token, "validate": false}).to_string()
}

#[cfg(unix)]
fn mode(p: &Path) -> u32 {
    use std::os::unix::fs::PermissionsExt;
    std::fs::metadata(p).unwrap().permissions().mode() & 0o777
}

#[test]
fn the_hint_is_the_end_of_a_long_token() {
    assert_eq!(hint(FAKE), "0001");
    assert_eq!(hint("hf_short"), "");
    assert_eq!(hint(""), "");
    assert_eq!(clean("  hf_abc\n").as_deref(), Some("hf_abc"));
    for bad in ["", "   ", "hf_a b", "hf_\u{e9}", "hf_a\nb", &"x".repeat(MAX_TOKEN + 1)] {
        assert_eq!(clean(bad), None);
    }
}

/// Set, read again by another opening of the store, cleared, read again: the file is private,
/// written whole, and a cleared token is a record too.
#[test]
fn the_store_keeps_the_token_and_its_clearing() {
    let tmp = TempDir::new("hf-token-store");
    let dir = tmp.0.join("keys");
    let t = HfToken::open(Some(dir.clone()), false);
    assert_eq!(t.stored(), None);
    // (Nothing is made before there is something to keep.)
    assert!(!dir.exists());
    assert_eq!(t.status()["stored"]["set"], json!(false));

    t.write(Some(FAKE.into()), Some("somebody".into()), "a test").unwrap();
    let file = store_file(&HF, &dir);
    #[cfg(unix)]
    assert_eq!((mode(&dir), mode(&file)), (0o700, 0o600));
    let names: Vec<String> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(names, ["hf-token.json"], "no temporary file is left");
    let s = t.status();
    assert_eq!(
        (
            &s["stored"]["set"],
            &s["stored"]["hint"],
            &s["stored"]["source"],
            &s["stored"]["account"]
        ),
        (&json!(true), &json!("0001"), &json!("local"), &json!("somebody")),
        "{s}"
    );
    assert!(s["stored"]["updated"].as_u64().unwrap() > 1_700_000_000, "{s}");
    assert!(!s.to_string().contains(FAKE));

    let again = HfToken::open(Some(dir.clone()), false);
    assert_eq!(again.stored().as_deref(), Some(FAKE));
    assert_eq!(again.status()["stored"], s["stored"]);

    // Cleared: a newer record without a token, which the next opening reads as such.
    let before = lock(&again.st).stamp();
    again.write(None, None, "a test").unwrap();
    assert!(lock(&again.st).stamp() > before);
    #[cfg(unix)]
    assert_eq!(mode(&file), 0o600);
    assert!(!std::fs::read_to_string(&file).unwrap().contains(FAKE));
    let third = HfToken::open(Some(dir.clone()), false);
    assert_eq!(third.stored(), None);
    let s = third.status();
    assert_eq!((&s["stored"]["set"], &s["stored"]["account"]), (&json!(false), &Value::Null), "{s}");
    assert!(s["stored"]["updated"].as_u64().is_some(), "{s}");

    // The first opening hears of what the others wrote, as a server does every five seconds.
    assert_eq!(t.stored().as_deref(), Some(FAKE));
    assert!(t.reload());
    assert_eq!(t.stored(), None);
    assert!(!t.reload());

    // A file with too open a mode is made private by the next write.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o644)).unwrap();
        t.write(Some(OTHER.into()), None, "a test").unwrap();
        assert_eq!(mode(&file), 0o600);
    }

    // A file that is not a store: said without its text, and replaced by the next write.
    std::fs::write(&file, format!("not json {FAKE}")).unwrap();
    let e = format!("{:#}", read_store(&HF, &file).unwrap_err());
    assert!(e.contains("not a store") && !e.contains(FAKE), "{e}");
    let broken = HfToken::open(Some(dir.clone()), false);
    assert_eq!(broken.stored(), None);
    broken.write(Some(FAKE.into()), None, "a test").unwrap();
    assert_eq!(HfToken::open(Some(dir), false).stored().as_deref(), Some(FAKE));
}

/// One exchange between two members: what each says, then what each takes.
fn exchange(a: (&HfToken, &str), b: (&HfToken, &str)) {
    b.0.merge(a.1, &a.0.gossip_for(b.1));
    a.0.merge(b.1, &b.0.gossip_for(a.1));
}

/// The newest write wins on both sides, whichever way it travels; a clearing is a write; the
/// token is sent to a member that said it has an older record, and to no other.
#[test]
fn the_newest_write_is_every_members() {
    let (x, y) = (HfToken::open(None, false), HfToken::open(None, false));
    x.write(Some(FAKE.into()), Some("somebody".into()), "a test").unwrap();
    // To a member that said nothing yet (or never will: an older release): which write, only.
    let first = x.gossip_for("y");
    assert!(first.get("record").is_none() && !first.to_string().contains(FAKE), "{first}");
    assert!(first["stamp"][0].as_u64().unwrap() > 0);
    // y says it has none: x's answer carries the record, and y does not send it back.
    exchange((&y, "y"), (&x, "x"));
    assert_eq!(y.stored().as_deref(), Some(FAKE));
    let s = y.status();
    assert_eq!(
        (&s["stored"]["source"], &s["stored"]["account"]),
        (&json!("cluster"), &json!("somebody")),
        "{s}"
    );
    assert!(x.gossip_for("y").get("record").is_none());
    assert!(y.gossip_for("x").get("record").is_none());

    // Cleared on y: x loses it too.
    y.write(None, None, "a test").unwrap();
    exchange((&y, "y"), (&x, "x"));
    assert_eq!((x.stored(), y.stored()), (None, None));

    // A member that was away with the token it knew does not bring it back: its record is
    // older than the clearing.
    let away = HfToken::open(None, false);
    let old = Record {
        token: Some(FAKE.into()),
        updated_ms: 1_000,
        word: "aaaa".into(),
        account: None,
        local: true,
    };
    lock(&away.st).rec = Some(old.clone());
    exchange((&away, "s"), (&x, "x"));
    exchange((&away, "s"), (&x, "x"));
    assert_eq!((away.stored(), x.stored()), (None, None));
    // (Sent directly, an older record is not taken either.)
    assert!(!x.merge("s", &json!({"stamp": [1_000, "aaaa"], "record": old.stored()})));
    assert_eq!(x.stored(), None);

    // Two writes at once: both members end with the same one, and a write of the same
    // millisecond is ordered by its word.
    x.write(Some(FAKE.into()), None, "a test").unwrap();
    y.write(Some(OTHER.into()), None, "a test").unwrap();
    for _ in 0..3 {
        exchange((&x, "x"), (&y, "y"));
    }
    assert!(x.stored().is_some());
    assert_eq!(x.stored(), y.stored());
    let (mut p, mut q) = (old.clone(), old);
    (p.word, q.word) = ("aaaa".into(), "bbbb".into());
    assert!(q.stamp() > p.stamp());

    // A write here is newer than a record heard from a clock that runs ahead.
    let ahead = now_ms() + 3_600_000;
    assert!(x.merge(
        "y",
        &json!({"stamp": [ahead, "cccc"], "record": {"token": OTHER, "updated_ms": ahead, "word": "cccc"}})
    ));
    x.write(None, None, "a test").unwrap();
    assert!(lock(&x.st).stamp().0 > ahead);

    // What is not a record is passed over.
    for bad in [
        json!({"record": {"token": 5, "updated_ms": ahead * 2, "word": "d"}}),
        json!({"record": {"token": "a b", "updated_ms": ahead * 2, "word": "d"}}),
        json!({"record": {"token": OTHER, "word": "d"}}),
        json!({"record": "x"}),
        json!("x"),
    ] {
        assert!(!x.merge("y", &bad), "{bad}");
    }
    assert_eq!(x.stored(), None);
}

fn request_from(peer: &str, method: &str, body: &str, key: Option<&str>) -> ApiRequest {
    let mut r = request(method, PATH, body, key);
    r.peer = Some(peer.to_string());
    r.host = Some("127.0.0.1:8080".to_string());
    r
}

/// An admin reads, sets and clears; a user key, a request without a key from the network and
/// a cluster link do none of the three.
#[test]
fn the_token_is_an_admins() {
    let tmp = TempDir::new("hf-token-roles");
    let a = api(&format!(
        "listen=0.0.0.0:1; web=1; api_key=sk-own; keys_dir={}",
        tmp.0.join("keys").display()
    ));
    let user = a.add_key(Some("alice"), KeyRole::User).unwrap();
    let admin = a.add_key(Some("ops"), KeyRole::Admin).unwrap();
    let all = [
        ("GET", String::new()),
        ("PUT", unchecked(FAKE)),
        ("POST", unchecked(FAKE)),
        ("DELETE", String::new()),
    ];

    for (method, body) in &all {
        // A user key.
        let (status, v) = call(&a, method, PATH, body, Some(&user));
        assert_eq!((status, code(&v)), (403, crate::server::keys::FORBIDDEN), "{method}: {v}");
        // No key, a wrong key: from the network.
        for key in [None, Some("sk-wrong"), Some("oxk-not-a-key-of-this-server")] {
            let (status, v) = answer(a.handle(&request_from("203.0.113.9:4000", method, body, key)));
            assert_eq!((status, code(&v)), (401, "invalid_api_key"), "{method} {key:?}: {v}");
        }
        // A member of the cluster: its record comes with the gossip, not through here.
        let mut r = request(method, PATH, body, None);
        r.cluster = Some("member".into());
        let (status, v) = answer(a.handle(&r));
        assert_eq!(status, 403, "{method}: {v}");
        assert!(v["error"]["message"].as_str().unwrap().contains("cluster link"), "{v}");
        // A page of another site, in a browser of this machine: not the machine's own request
        // (it has no key), and refused with a key too.
        if *method != "GET" {
            let mut r = request_from("127.0.0.1:4000", method, body, None);
            r.origin = Some("https://evil.example".into());
            assert_eq!(answer(a.handle(&r)).0, 401, "{method}");
            r.authorization = Some(format!("Bearer {admin}"));
            assert_eq!(answer(a.handle(&r)).0, 403, "{method}");
        }
    }
    assert_eq!(a.hf_token.stored(), None, "nothing above set a token");

    // An admin key, the server's own key, and the machine itself.
    for (n, key) in [Some(admin.as_str()), Some("sk-own")].into_iter().enumerate() {
        let token = [FAKE, OTHER][n];
        let (status, v) = call(&a, "PUT", PATH, &unchecked(token), key);
        assert_eq!(status, 200, "{v}");
        assert_eq!(
            (&v["set"], &v["source"], v["hint"].as_str(), &v["validated"]),
            (&json!(true), &json!("local"), Some(&token[token.len() - 4..]), &json!(false)),
            "{v}"
        );
        assert!(v["note"].as_str().unwrap().contains("without a check"), "{v}");
        assert!(!v.to_string().contains(token), "{v}");
        assert_eq!(a.hf_token.stored().as_deref(), Some(token));
        let (status, got) = call(&a, "GET", PATH, "", key);
        assert_eq!((status, &got["set"], &got["hint"]), (200, &json!(true), &v["hint"]), "{got}");
        assert!(!got.to_string().contains(token), "{got}");
    }
    let (status, v) = answer(a.handle(&request_from("127.0.0.1:4000", "DELETE", "", None)));
    assert_eq!((status, &v["stored"]["set"]), (200, &json!(false)), "{v}");
    assert_eq!(a.hf_token.stored(), None);
    // (Not with --no-local-admin.)
    let b = api("listen=0.0.0.0:1; api_key=sk-own; local_admin=0");
    let (status, v) = answer(b.handle(&request_from("127.0.0.1:4000", "PUT", &unchecked(FAKE), None)));
    assert_eq!((status, code(&v)), (401, "invalid_api_key"), "{v}");

    // A listener of the network without any key: readable by anyone, so the setting is not
    // (and nothing is changed there).
    let open = api("listen=0.0.0.0:1; web=1");
    for (method, body) in &all {
        let (status, v) = answer(open.handle(&request_from("203.0.113.9:4000", method, body, None)));
        assert_eq!((status, code(&v)), (403, "read_only"), "{method}: {v}");
    }
    assert_eq!(open.hf_token.stored(), None);
    // A loopback listener is its machine's: an admin without a key.
    let lo = api("");
    assert_eq!(call(&lo, "PUT", PATH, &unchecked(FAKE), None).0, 200);
    assert_eq!(call(&lo, "GET", PATH, "", None).1["stored"]["set"], json!(true));
    assert_eq!(call(&lo, "PATCH", PATH, "{}", None).0, 405);
}

/// What is not a token is refused, and no refusal repeats what was sent.
#[test]
fn a_refusal_does_not_repeat_the_token() {
    let a = api("");
    let spaced = format!("{FAKE} {OTHER}");
    let bodies = [
        json!({"token": ""}).to_string(),
        json!({"token": spaced}).to_string(),
        json!({"token": format!("{FAKE}\u{e9}")}).to_string(),
        json!({"token": FAKE.repeat(40)}).to_string(),
        json!({"token": [FAKE]}).to_string(),
        json!({"key": FAKE}).to_string(),
        json!({"token": FAKE, "validate": FAKE}).to_string(),
        json!([FAKE]).to_string(),
        format!("{{\"token\": \"{FAKE}\""),
        format!("token={FAKE}"),
    ];
    for body in &bodies {
        let (status, v) = call(&a, "PUT", PATH, body, None);
        assert_eq!(status, 400, "{body}: {v}");
        assert!(!v.to_string().contains(FAKE), "{v}");
    }
    assert_eq!(a.hf_token.stored(), None);
    // (Not a JSON content type: the management API's rule.)
    let mut r = request("PUT", PATH, &unchecked(FAKE), None);
    r.content_type = Some("text/plain".into());
    assert_eq!(answer(a.handle(&r)).0, 415);
}

/// The hub is asked whose the token is: its account is told and kept; a token it refuses is
/// not stored; a hub that does not answer does not keep the token from being stored.
#[cfg(feature = "hf")]
#[test]
fn the_hub_is_asked_whose_the_token_is() {
    use crate::hf::token_testing::{authorization, hub};
    let a = api("");
    let body = json!({"token": FAKE}).to_string();

    let (url, heads) = hub("200 OK", r#"{"type":"user","name":"somebody"}"#);
    let (status, v) = crate::hf::with_endpoint(&url, || call(&a, "PUT", PATH, &body, None));
    assert_eq!(status, 200, "{v}");
    assert_eq!(
        (&v["validated"], &v["stored"]["account"], &v["note"], &v["stored"]["set"]),
        (&json!(true), &json!("somebody"), &Value::Null, &json!(true)),
        "{v}"
    );
    let head = heads.lock().unwrap().pop().unwrap();
    assert!(head.starts_with("GET /api/whoami-v2 "), "{head}");
    assert_eq!(authorization(&head), Some(format!("Bearer {FAKE}")));
    assert_eq!(call(&a, "GET", PATH, "", None).1["stored"]["account"], json!("somebody"));

    // Refused by the hub: not stored, the one before stays.
    let (url, _) = hub("401 Unauthorized", r#"{"error":"Invalid user token."}"#);
    let other = json!({"token": OTHER}).to_string();
    let (status, v) = crate::hf::with_endpoint(&url, || call(&a, "PUT", PATH, &other, None));
    assert_eq!((status, code(&v)), (400, "hf_token_refused"), "{v}");
    assert!(!v.to_string().contains(OTHER), "{v}");
    assert_eq!(a.hf_token.stored().as_deref(), Some(FAKE));

    // Nothing answers: stored, and said.
    let gone = {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        format!("http://{}", l.local_addr().unwrap())
    };
    let (status, v) = crate::hf::with_endpoint(&gone, || call(&a, "PUT", PATH, &other, None));
    assert_eq!(status, 200, "{v}");
    assert_eq!((&v["validated"], &v["stored"]["account"]), (&json!(false), &Value::Null), "{v}");
    assert!(v["note"].as_str().unwrap().contains("could not be asked"), "{v}");
    assert!(!v.to_string().contains(OTHER), "{v}");
    assert_eq!(a.hf_token.stored().as_deref(), Some(OTHER));
}

/// No `GET` of the server answers the token: the setting's own, the status and activity pages,
/// the cluster's view, the threads, the keys.
#[test]
fn no_answer_has_the_token() {
    let tmp = TempDir::new("hf-token-answers");
    let a = api(&format!(
        "web=1; cluster=1; cluster_dir={}; keys_dir={}",
        tmp.0.join("cluster").display(),
        tmp.0.join("keys").display()
    ));
    let (status, v) = call(&a, "PUT", PATH, &unchecked(FAKE), None);
    assert_eq!(status, 200, "{v}");
    let must = [
        PATH,
        "/v1/cluster",
        "/v1/cluster/models",
        "/v1/cluster/hello",
        "/v1/debug/threads",
        "/v1/keys",
        "/v1/models",
        "/health",
        "/api/web/info",
        "/api/web/status",
        "/api/web/activity",
        "/api/web/requests",
        "/api/web/downloads",
    ];
    let may = [
        "/api/web/cache",
        "/api/web/disk",
        "/api/web/presets",
        "/api/web/prompt-cache",
        "/v1/cluster/downloads",
        "/v1/episodes",
    ];
    for (path, required) in must.iter().map(|p| (p, true)).chain(may.iter().map(|p| (p, false))) {
        let r = a.handle(&request("GET", path, "", None)).collect();
        let text = String::from_utf8_lossy(&r.body);
        if required {
            assert_eq!(r.status, 200, "{path}: {text}");
        }
        assert!(!text.contains(FAKE), "{path} answers the token");
        assert!(!text.contains(&FAKE[8..]), "{path} answers part of the token");
    }
    // What the members are told of this node's state has none either; what it says to a
    // member that never spoke of the setting has which write, and no more.
    let node = crate::server::peer::node_json(&a).to_string();
    assert!(!node.contains(FAKE), "{node}");
    let said = a.cluster.gossip_to("someone");
    assert!(said["hf_token"]["stamp"][0].as_u64().unwrap() > 0, "{said}");
    assert!(!said.to_string().contains(FAKE), "{said}");
    assert!(!a.cluster.gossip_body().to_string().contains(FAKE));
    a.stop_cluster();
}

/// The server's token is what its downloads are made with: the hub client of the process
/// sends it, and the hub's refusal says where a token is set.
#[cfg(feature = "hf")]
#[test]
fn downloads_are_made_with_the_stored_token() {
    use crate::hf::token_testing::{authorization, hub};
    let _one = crate::hf::TOKEN_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let tmp = TempDir::new("hf-token-downloads");
    let a = api("");
    a.hf_token.installs();
    let (url, heads) = hub("403 Forbidden", r#"{"error":"gated"}"#);
    let ask = || {
        let e = crate::hf::with_endpoint(&url, || crate::hf::resolve("org/gated-model", Some(&tmp.0)).unwrap_err());
        (format!("{e:#}"), authorization(&heads.lock().unwrap().pop().unwrap()))
    };
    let env = crate::hf::env_token().is_some();

    let (e, auth) = ask();
    assert!(e.contains("access denied (HTTP 403)") && e.contains("/v1/settings/hf-token"), "{e}");
    assert!(e.contains("Server > API keys") && e.contains("accept its license"), "{e}");
    if !env {
        assert!(auth.is_none() && e.contains("no token was sent"), "{e}");
    }

    assert_eq!(call(&a, "PUT", PATH, &unchecked(FAKE), None).0, 200);
    let (e, auth) = ask();
    assert!(
        e.contains(if env { "environment was sent" } else { "a token was sent" }) && !e.contains(FAKE),
        "{e}"
    );
    let status = call(&a, "GET", PATH, "", None).1;
    if env {
        // (The run has a token in its environment, which goes first; it is not printed.)
        assert_eq!((&status["source"], &status["env"]), (&json!("env"), &json!(true)));
        assert!(
            auth.is_some_and(|h| h != format!("Bearer {FAKE}")),
            "the environment's token goes first"
        );
    } else {
        assert_eq!((&status["source"], &status["env"]), (&json!("local"), &json!(false)), "{status}");
        assert_eq!(auth, Some(format!("Bearer {FAKE}")));
    }

    assert_eq!(call(&a, "DELETE", PATH, "", None).0, 200);
    let (_, auth) = ask();
    if !env {
        assert!(auth.is_none());
    }
    crate::hf::set_stored_token(None);
}

const CIVITAI_PATH: &str = "/v1/settings/civitai-key";
const CIVITAI_FAKE: &str = "testNotARealCivitaiKeyEEEEEEEE0005";

/// The CivitAI API key is a setting of its own, by the rules of the Hugging Face token: its
/// endpoint, its store file, CivitAI asked whose it is, a refusal that stores nothing; neither
/// setting shows in the other.
#[cfg(feature = "hf")]
#[test]
fn the_civitai_key_is_a_setting_of_its_own() {
    use crate::hf::token_testing::{authorization, hub};
    let tmp = TempDir::new("civitai-key");
    let a = api(&format!("keys_dir={}", tmp.0.display()));
    let body = json!({"token": CIVITAI_FAKE}).to_string();

    let (url, heads) = hub("200 OK", r#"{"id":12,"username":"somebody"}"#);
    let (status, v) = crate::hf::with_civitai_host(&url, None, || call(&a, "PUT", CIVITAI_PATH, &body, None));
    assert_eq!(status, 200, "{v}");
    assert_eq!(
        (&v["validated"], &v["stored"]["account"], &v["stored"]["set"], &v["stored"]["hint"]),
        (&json!(true), &json!("somebody"), &json!(true), &json!("0005")),
        "{v}"
    );
    assert!(!v.to_string().contains(CIVITAI_FAKE), "{v}");
    let head = heads.lock().unwrap().pop().unwrap();
    assert!(head.starts_with("GET /api/v1/me "), "{head}");
    assert_eq!(authorization(&head), Some(format!("Bearer {CIVITAI_FAKE}")));
    assert_eq!(a.civitai_key.stored().as_deref(), Some(CIVITAI_FAKE));
    assert_eq!(a.hf_token.stored(), None);
    assert_eq!(call(&a, "GET", PATH, "", None).1["stored"]["set"], json!(false));
    let file = tmp.0.join("civitai-key.json");
    assert!(std::fs::read_to_string(&file).unwrap().contains(CIVITAI_FAKE));
    #[cfg(unix)]
    assert_eq!(mode(&file), 0o600);
    assert!(!tmp.0.join("hf-token.json").exists());
    // A server that starts on the store has it.
    let again = HfToken::open_for(&CIVITAI, Some(tmp.0.clone()), false);
    assert_eq!(again.stored().as_deref(), Some(CIVITAI_FAKE));

    // Refused by CivitAI: not stored, and said as CivitAI's.
    let (url, _) = hub("401 Unauthorized", r#"{"error":"Unauthorized"}"#);
    let other = json!({"token": "testNotARealCivitaiKeyFFFFFFFF0006"}).to_string();
    let (status, v) = crate::hf::with_civitai_host(&url, None, || call(&a, "PUT", CIVITAI_PATH, &other, None));
    assert_eq!((status, code(&v)), (400, "civitai_key_refused"), "{v}");
    let said = v.to_string();
    assert!(
        said.contains("CivitAI refuses this key") && said.contains("civitai.com/user/account"),
        "{v}"
    );
    assert_eq!(a.civitai_key.stored().as_deref(), Some(CIVITAI_FAKE));

    assert_eq!(call(&a, "DELETE", CIVITAI_PATH, "", None).0, 200);
    assert_eq!(a.civitai_key.stored(), None);
    assert_eq!(call(&a, "GET", CIVITAI_PATH, "", None).1["stored"]["set"], json!(false));
}

/// A file of CivitAI is asked for with the key the server stores, and a refusal says where the
/// key is set.
#[cfg(feature = "hf")]
#[test]
fn civitai_files_are_asked_for_with_the_stored_key() {
    use crate::hf::token_testing::{authorization, hub};
    let tmp = TempDir::new("civitai-key-downloads");
    let a = api("");
    a.civitai_key.installs();
    let (url, heads) = hub("401 Unauthorized", r#"{"error":"Unauthorized"}"#);
    let ask = || {
        let e = crate::hf::with_civitai_server(&url, || crate::hf::resolve_file("civitai:@9", Some(&tmp.0)).unwrap_err());
        (format!("{e:#}"), authorization(&heads.lock().unwrap().pop().unwrap()))
    };
    let env = crate::hf::civitai_env_key().is_some();
    let (e, auth) = ask();
    assert!(e.contains("/v1/settings/civitai-key") && e.contains("Server > API keys"), "{e}");
    if !env {
        assert!(auth.is_none() && e.contains("no API key was sent"), "{e}");
    }
    assert_eq!(call(&a, "PUT", CIVITAI_PATH, &unchecked(CIVITAI_FAKE), None).0, 200);
    let (e, auth) = ask();
    assert!(e.contains("an API key was sent") && !e.contains(CIVITAI_FAKE), "{e}");
    if !env {
        assert_eq!(auth, Some(format!("Bearer {CIVITAI_FAKE}")));
    }
    assert_eq!(call(&a, "DELETE", CIVITAI_PATH, "", None).0, 200);
    if !env {
        assert!(ask().1.is_none());
    }
    crate::hf::set_stored_civitai_key(None);
}
