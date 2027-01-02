//! The API keys through the server's endpoints: what an admin key and a user key may do on
//! every class of endpoint, a user key loading a model that is on disk and never fetching one,
//! requests without a key, with a wrong or a revoked one, the server's own `--api-key`, a
//! server without keys, the first key, and a user key's request forwarded to another server.
//! Tiny random checkpoints on the CPU; the hubs are local servers that count what asks them.

use super::keys::tests::TempDir;
use super::keys::{FORBIDDEN, NOT_AVAILABLE, PREFIX};
use super::{Api, ApiRequest, KeyRole, Output, ServerOptions};
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener};
#[cfg(feature = "hf")]
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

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

/// The status, and the body as JSON (a streamed or non-JSON body: its text).
fn call(a: &Arc<Api>, method: &str, path: &str, body: &str, key: Option<&str>) -> (u16, Value) {
    answer(a.handle(&request(method, path, body, key)))
}

fn answer(out: Output) -> (u16, Value) {
    let r = out.collect();
    let v = serde_json::from_slice(&r.body).unwrap_or_else(|_| Value::String(String::from_utf8_lossy(&r.body).into_owned()));
    (r.status, v)
}

fn code(v: &Value) -> &str {
    v.pointer("/error/code").and_then(Value::as_str).unwrap_or("")
}

fn chat(model: &str) -> String {
    json!({"model": model, "messages": [{"role": "user", "content": "hello"}], "max_tokens": 4, "temperature": 0}).to_string()
}

fn tiny(dir: &std::path::Path) {
    crate::inkling::tiny::write_tiny(dir, 5).unwrap();
}

fn loaded(a: &Api, id: &str) -> bool {
    a.models().iter().any(|m| m.0 == id && m.2)
}

/// Makes a key over HTTP, as `oxinfer keys add` does.
fn make(a: &Arc<Api>, name: &str, role: &str, with: Option<&str>) -> String {
    let (status, v) = call(a, "POST", "/v1/keys", &json!({"name": name, "role": role}).to_string(), with);
    assert_eq!(status, 200, "{v}");
    assert_eq!((v["name"].as_str(), v["role"].as_str()), (Some(name), Some(role)), "{v}");
    v["key"].as_str().unwrap().to_string()
}

/// What a user key is refused, by endpoint: every way to manage the server, its models, its
/// cluster and its keys. (Method, path, whether an admin's request there is harmless to try.)
const MANAGEMENT: &[(&str, &str, bool)] = &[
    // The keys.
    ("GET", "/v1/keys", true),
    ("POST", "/v1/keys", false),
    ("POST", "/v1/keys/revoke", true),
    ("DELETE", "/v1/keys/0123456789ab", true),
    // The cluster: its state, its secret, its membership, the members' own endpoints.
    ("GET", "/v1/cluster", true),
    ("POST", "/v1/cluster/cancel", true),
    ("POST", "/v1/cluster/secret", false),
    ("POST", "/v1/cluster/join", true),
    ("POST", "/v1/cluster/leave", false),
    ("POST", "/v1/cluster/enable", false),
    ("POST", "/v1/cluster/forget", true),
    ("GET", "/v1/cluster/ping", true),
    ("POST", "/v1/cluster/gossip", true),
    ("POST", "/v1/cluster/bye", true),
    ("POST", "/v1/cluster/probe", true),
    // The cluster's models and downloads.
    ("POST", "/v1/cluster/models/place", true),
    ("POST", "/v1/cluster/models/route", true),
    ("POST", "/v1/cluster/models/load", true),
    ("POST", "/v1/cluster/models/unload", true),
    ("GET", "/v1/cluster/downloads", true),
    ("POST", "/v1/cluster/downloads", true),
    ("POST", "/v1/cluster/downloads/cancel", true),
    ("POST", "/v1/cluster/node/load", true),
    ("POST", "/v1/cluster/node/unload", true),
    ("POST", "/v1/cluster/node/download", true),
    ("POST", "/v1/cluster/node/download/cancel", true),
    // The profiles' logs.
    ("GET", "/v1/episodes", true),
    ("POST", "/v1/outcomes", true),
    ("POST", "/v1/episodes/ep_1/outcome", true),
    // The web GUI's management API.
    ("GET", "/api/web/catalog", false),
    ("GET", "/api/web/presets", true),
    ("GET", "/api/web/cache", true),
    ("POST", "/api/web/cache/delete", true),
    ("DELETE", "/api/web/cache/org--nothing", true),
    ("GET", "/api/web/disk", true),
    ("POST", "/api/web/plan", true),
    #[cfg(feature = "hf")]
    ("POST", "/api/web/ggufs", true),
    ("POST", "/api/web/cache/verify", true),
    ("GET", "/api/web/downloads", true),
    ("POST", "/api/web/downloads", true),
    ("GET", "/api/web/downloads/dl-1", true),
    ("GET", "/api/web/downloads/dl-1/events", true),
    ("POST", "/api/web/downloads/dl-1/cancel", true),
    ("DELETE", "/api/web/downloads/dl-1", true),
    ("GET", "/api/web/update", true),
    ("POST", "/api/web/update", false),
    ("GET", "/api/web/opencode", true),
    ("POST", "/api/web/opencode/add", false),
    ("POST", "/api/web/opencode/remove", false),
    ("POST", "/api/web/opencode/plugin", false),
    ("GET", "/api/web/activity", true),
    ("GET", "/api/web/requests", true),
    ("POST", "/api/web/requests/req-1/cancel", true),
    ("DELETE", "/api/web/requests/req-1", true),
    ("GET", "/api/web/prompt-cache", true),
    ("POST", "/api/web/prompt-cache/clear", false),
    ("POST", "/api/web/caches/free", true),
    ("POST", "/api/web/models/load", true),
    ("POST", "/api/web/models/unload", true),
    // Nothing is a user key's unless it is listed as such.
    ("GET", "/v1/nothing", true),
    ("POST", "/v1/models", true),
    ("DELETE", "/v1/models/m", true),
];

/// The inference endpoints: a user key's.
const INFERENCE: &[(&str, &str)] = &[
    ("POST", "/v1/chat/completions"),
    ("POST", "/v1/responses"),
    ("POST", "/v1/responses/input_tokens"),
    ("POST", "/v1/messages"),
    ("POST", "/v1/messages/count_tokens"),
    ("POST", "/v1/completions"),
    ("POST", "/v1/embeddings"),
    ("POST", "/v1/rerank"),
    ("POST", "/v1/perturbations"),
    ("POST", "/v1/systemone"),
    ("POST", "/v1/decide"),
    ("POST", "/v1/images/generations"),
    ("POST", "/v1/images/edits"),
    ("POST", "/v1/audio/transcriptions"),
    ("POST", "/v1/audio/translations"),
    ("POST", "/v1/audio/speech"),
    ("POST", "/v1/audio/isolations"),
    ("POST", "/v1/images/depth"),
    ("POST", "/v1/images/world"),
    ("POST", "/v1/images/segment"),
    ("POST", "/v1/ocr"),
    ("POST", "/v1/cua/act"),
    ("POST", "/v1/videos/depth"),
    ("POST", "/v1/videos"),
    ("POST", "/v1/videos/generations"),
    ("GET", "/v1/audio/voices?model=m"),
    ("GET", "/v1/videos"),
    ("GET", "/v1/videos/video_nothing"),
    ("GET", "/v1/models"),
    ("GET", "/v1/models/m"),
];

#[test]
fn an_admin_key_and_a_user_key_on_every_endpoint() {
    let tmp = TempDir::new("roles");
    let model = tmp.0.join("model");
    tiny(&model);
    let keys_dir = tmp.0.join("keys");
    let a = api(&format!(
        "listen=0.0.0.0:1; api_key=boot; web=1; learn_dir=none; model=m={0},device=cpu; model=m2={0},device=cpu; keys_dir={1}; cache_dir={2}",
        model.display(),
        keys_dir.display(),
        tmp.0.join("cache").display()
    ));
    // The server's own key makes the keys; a stored admin key makes more.
    let admin = make(&a, "ops", "admin", Some("boot"));
    let user = make(&a, "alice", "user", Some(&admin));
    assert!(admin.starts_with(PREFIX) && user.starts_with(PREFIX));
    // The store: private, and without either key.
    let file = keys_dir.join("keys.json");
    let text = std::fs::read_to_string(&file).unwrap();
    assert!(!text.contains(&admin) && !text.contains(&user), "{text}");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(std::fs::metadata(&file).unwrap().permissions().mode() & 0o777, 0o600);
        assert_eq!(std::fs::metadata(&keys_dir).unwrap().permissions().mode() & 0o777, 0o700);
    }

    // ---- a user key: no management endpoint, whatever its method or body
    for (method, path, _) in MANAGEMENT {
        for body in ["", "{}", r#"{"model": "m", "id": "m", "key": "alice", "name": "x"}"#] {
            let (status, v) = call(&a, method, path, body, Some(&user));
            assert_eq!((status, code(&v)), (403, FORBIDDEN), "{method} {path} {body}: {v}");
        }
    }
    // (A profile's endpoints sit under the model's name: no such model for this key.)
    for (method, path) in [("GET", "/v1/models/m/profiles"), ("DELETE", "/v1/models/m/profiles/p/adapter")] {
        let (status, v) = call(&a, method, path, "", Some(&user));
        assert!(status == 404 || status == 403, "{method} {path}: {status} {v}");
    }
    // Nothing above changed anything: the keys are the two that were made, none revoked.
    let (_, list) = call(&a, "GET", "/v1/keys", "", Some(&admin));
    let rows = list["data"].as_array().unwrap();
    assert_eq!(rows.len(), 2, "{list}");
    assert!(rows.iter().all(|r| r["revoked"].is_null()), "{list}");
    assert!(!list.to_string().contains(&user) && !list.to_string().contains(&admin), "{list}");
    assert!(!loaded(&a, "m"));

    // ---- a user key: every inference endpoint (the model here is a chat model, so the others
    // answer that it is not theirs, or that their body is missing: never that the key may not)
    for (method, path) in INFERENCE {
        let (status, v) = call(&a, method, path, &chat("m"), Some(&user));
        assert!(
            ![401, 403].contains(&status) && code(&v) != FORBIDDEN,
            "{method} {path}: {status} {v}"
        );
    }
    // And it loaded the model, which was on disk: the chat endpoints answered.
    assert!(loaded(&a, "m"));
    for path in ["/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/responses"] {
        let body = match path {
            "/v1/responses" => json!({"model":"m","input":"hello","max_output_tokens":4}).to_string(),
            "/v1/completions" => json!({"model": "m", "prompt": "hello", "max_tokens": 4}).to_string(),
            _ => chat("m"),
        };
        let (status, v) = call(&a, "POST", path, &body, Some(&user));
        assert_eq!(status, 200, "{path}: {v}");
    }
    let stream = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4, "stream": true}).to_string();
    let (status, v) = call(&a, "POST", "/v1/chat/completions", &stream, Some(&user));
    assert!(status == 200 && v.as_str().is_some_and(|s| s.contains("data: [DONE]")), "{v}");
    // A model only chat requests name (nothing else is at it): loaded by the user key,
    // unloaded by an admin, loaded again by the user key's next request. (The upkeep that
    // follows a reply may hold the model for a moment: the unload then answers 409, and is
    // asked again.)
    assert!(!loaded(&a, "m2"));
    assert_eq!(call(&a, "POST", "/v1/chat/completions", &chat("m2"), Some(&user)).0, 200);
    assert!(loaded(&a, "m2"));
    let t0 = std::time::Instant::now();
    loop {
        let (status, v) = call(&a, "POST", "/api/web/models/unload", r#"{"id": "m2"}"#, Some(&admin));
        if status == 409 && t0.elapsed() < std::time::Duration::from_secs(60) {
            std::thread::sleep(std::time::Duration::from_millis(20));
            continue;
        }
        assert_eq!((status, v["unloaded"].as_bool()), (200, Some(true)), "{v}");
        break;
    }
    assert!(!loaded(&a, "m2"));
    assert_eq!(call(&a, "POST", "/v1/chat/completions", &chat("m2"), Some(&user)).0, 200);
    assert!(loaded(&a, "m2"));
    // A profile of the model is not a user key's (it is logged and trained from).
    let b = api(&format!(
        "api_key=boot; model=m={},device=cpu; learn_dir={}",
        model.display(),
        tmp.0.join("learn").display()
    ));
    let user_b = b.add_key(Some("u"), KeyRole::User).unwrap();
    let (status, v) = call(&b, "POST", "/v1/chat/completions", &chat("m@work"), Some(&user_b));
    assert_eq!((status, code(&v)), (403, FORBIDDEN), "{v}");
    assert_eq!(call(&b, "POST", "/v1/chat/completions", &chat("m@work"), Some("boot")).0, 200);
    // What it reads: the models it can use, and what the web page needs to show them.
    let (status, v) = call(&a, "GET", "/v1/models", "", Some(&user));
    assert_eq!(
        (status, v["data"][0]["id"].as_str(), v["data"][1]["id"].as_str()),
        (200, Some("m"), Some("m2")),
        "{v}"
    );
    assert_eq!(call(&a, "GET", "/metrics", "", Some(&user)).0, 403);
    let (status, v) = call(&a, "GET", "/api/web/status", "", Some(&user));
    assert_eq!(
        (status, v["role"].as_str(), v["admin"].as_bool()),
        (200, Some("user"), Some(false)),
        "{v}"
    );
    for hidden in ["listen", "memory", "cache", "platform", "gpus"] {
        assert!(v.get(hidden).is_none(), "{hidden}: {v}");
    }
    assert!(v["models"][0].get("source").is_none() && v["models"][0]["id"] == "m", "{v}");
    let (status, v) = call(&a, "GET", "/api/web/models", "", Some(&user));
    assert!(status == 200 && v["data"][0].get("options").is_none(), "{v}");
    let (status, v) = call(&a, "GET", "/v1/cluster/models", "", Some(&user));
    assert_eq!(status, 200, "{v}");
    assert!(v["downloads"].as_array().unwrap().is_empty(), "{v}");
    for m in v["models"].as_array().unwrap() {
        assert!(
            m.get("source").is_none() && m.get("options").is_none() && m["members"].as_array().unwrap().is_empty(),
            "{m}"
        );
    }
    for view in ["inventory", "picker", "members", "full", "unknown"] {
        let (status, mut list) = call(&a, "GET", &format!("/v1/cluster/models?view={view}"), "", Some(&user));
        assert_eq!(status, 200, "{list}");
        if view == "members" {
            assert_eq!(list["models"], json!([]));
            list["models"] = v["models"].clone();
        }
        assert_eq!(list, v, "unexpected user view {view}");
    }
    // The page is told the role of the key it holds, without needing one to ask.
    let role = |key: Option<&str>| {
        let (status, v) = call(&a, "GET", "/api/web/info", "", key);
        assert_eq!(status, 200);
        (
            v["role"].as_str().map(str::to_string),
            v["admin"].as_bool().unwrap(),
            v["auth_required"].as_bool().unwrap(),
        )
    };
    assert_eq!(role(Some(&user)), (Some("user".into()), true, true));
    assert_eq!(role(Some(&admin)), (Some("admin".into()), true, true));
    assert_eq!(role(Some("boot")), (Some("admin".into()), true, true));
    assert_eq!(role(None), (None, true, true));

    // ---- an admin key, and the server's own: nowhere told that it lacks the right
    for key in [admin.as_str(), "boot"] {
        for (method, path, safe) in MANAGEMENT {
            if !safe {
                continue;
            }
            let (status, v) = call(&a, method, path, "{}", Some(key));
            assert!(
                status != 401 && ![FORBIDDEN, "read_only"].contains(&code(&v)),
                "{key} {method} {path}: {status} {v}"
            );
        }
        for (method, path) in INFERENCE {
            let (status, v) = call(&a, method, path, &chat("m"), Some(key));
            assert!(![401, 403].contains(&status), "{key} {method} {path}: {status} {v}");
        }
        let (status, v) = call(&a, "GET", "/api/web/status", "", Some(key));
        assert_eq!(
            (status, v["role"].as_str(), v["admin"].as_bool()),
            (200, Some("admin"), Some(true)),
            "{v}"
        );
    }

    // ---- no key, a wrong key, a revoked key
    let unknown = format!("{PREFIX}{}", "A".repeat(43));
    for key in [None, Some("nope"), Some(unknown.as_str()), Some(""), Some(&user[..user.len() - 1])] {
        for (method, path) in [
            ("GET", "/v1/models"),
            ("POST", "/v1/chat/completions"),
            ("GET", "/v1/keys"),
            ("GET", "/api/web/status"),
            ("POST", "/api/web/models/unload"),
        ] {
            let (status, v) = call(&a, method, path, &chat("m"), key);
            assert_eq!((status, code(&v)), (401, "invalid_api_key"), "{key:?} {method} {path}: {v}");
        }
    }
    // (What needs no key still needs none.)
    assert_eq!(call(&a, "GET", "/health", "", None).0, 200);
    assert_eq!(call(&a, "GET", "/v1/cluster/hello", "", None).0, 200);
    let (status, v) = call(&a, "POST", "/v1/keys/revoke", r#"{"key": "alice"}"#, Some(&admin));
    assert!(status == 200 && v["revoked"].as_u64().is_some(), "{v}");
    let (status, v) = call(&a, "POST", "/v1/chat/completions", &chat("m"), Some(&user));
    assert_eq!((status, code(&v)), (401, "invalid_api_key"), "{v}");
    // An admin key revoked through DELETE, by its id; the server's own key is not in the store
    // and goes on working.
    let (_, list) = call(&a, "GET", "/v1/keys", "", Some("boot"));
    let id = list["data"].as_array().unwrap().iter().find(|r| r["name"] == "ops").unwrap()["id"]
        .as_str()
        .unwrap()
        .to_string();
    assert!(list["data"].as_array().unwrap().iter().all(|r| r["name"] != "boot"), "{list}");
    assert_eq!(call(&a, "DELETE", &format!("/v1/keys/{id}"), "", Some(&admin)).0, 200);
    assert_eq!(call(&a, "GET", "/v1/keys", "", Some(&admin)).0, 401);
    assert_eq!(call(&a, "GET", "/v1/keys", "", Some("boot")).0, 200);
    assert_eq!(call(&a, "POST", "/v1/chat/completions", &chat("m"), Some("boot")).0, 200);
    // The store read by another server: the same keys, revoked.
    drop(a);
    let again = api(&format!("api_key=boot; keys_dir={}", keys_dir.display()));
    assert_eq!(call(&again, "GET", "/v1/models", "", Some(&user)).0, 401);
    assert_eq!(call(&again, "GET", "/v1/models", "", Some(&admin)).0, 401);
    assert_eq!(again.keys()["data"].as_array().unwrap().len(), 2);
}

/// A server without stored keys does what it did before there were any.
#[test]
fn without_keys_nothing_changes() {
    // A loopback listener: open, and its operator's.
    let a = api("model=m=/nonexistent/model");
    for key in [None, Some("sk-anything"), Some("oxk-not-a-key-of-this-server")] {
        assert_eq!(call(&a, "GET", "/v1/models", "", key).0, 200, "{key:?}");
        let (status, v) = call(&a, "GET", "/v1/keys", "", key);
        assert_eq!((status, v["data"].as_array().map(Vec::len)), (200, Some(0)), "{v}");
        // (An unknown model, as before: the request is let in.)
        let (status, v) = call(&a, "POST", "/v1/chat/completions", &chat("other"), key);
        assert_eq!((status, code(&v)), (404, "model_not_found"), "{v}");
        let (status, v) = call(&a, "POST", "/api/web/models/unload", "{}", key);
        assert_ne!(status, 401, "{v}");
    }
    // A non-loopback listener without a key: inference and reads for anyone, no change.
    let b = api("listen=0.0.0.0:1; web=1; model=m=/nonexistent/model");
    assert!(b.web_read_only());
    for key in [None, Some("sk-anything"), Some("oxk-not-a-key-of-this-server")] {
        assert_eq!(call(&b, "GET", "/v1/models", "", key).0, 200);
        let (status, v) = call(&b, "POST", "/v1/chat/completions", &chat("other"), key);
        assert_eq!((status, code(&v)), (404, "model_not_found"), "{v}");
        let (status, v) = call(&b, "GET", "/api/web/status", "", key);
        assert_eq!(
            (status, v["admin"].as_bool(), v["auth_required"].as_bool()),
            (200, Some(false), Some(false)),
            "{v}"
        );
        assert_eq!(call(&b, "GET", "/v1/cluster/models", "", key).0, 200);
        for (method, path) in [
            ("POST", "/api/web/models/unload"),
            ("POST", "/api/web/downloads"),
            ("POST", "/v1/cluster/models/load"),
            ("POST", "/v1/cluster/secret"),
            ("POST", "/v1/keys"),
            ("GET", "/v1/keys"),
        ] {
            let (status, v) = call(&b, method, path, "{}", key);
            assert_eq!((status, code(&v)), (403, "read_only"), "{method} {path}: {v}");
        }
    }
    assert!(b.keys()["data"].as_array().unwrap().is_empty());
    // The server's own key: needed everywhere, the loopback listener included, and an admin's.
    let c = api("api_key=secret; web=1; model=m=/nonexistent/model");
    for key in [None, Some("wrong"), Some("secre"), Some("secret2")] {
        let (status, v) = call(&c, "GET", "/v1/models", "", key);
        assert_eq!((status, code(&v)), (401, "invalid_api_key"), "{v}");
        assert_eq!(call(&c, "GET", "/api/web/status", "", key).0, 401);
    }
    assert_eq!(call(&c, "GET", "/v1/models", "", Some("secret")).0, 200);
    let (status, v) = call(&c, "GET", "/api/web/status", "", Some("secret"));
    assert_eq!(
        (status, v["admin"].as_bool(), v["auth_required"].as_bool()),
        (200, Some(true), Some(true)),
        "{v}"
    );
    assert_eq!(call(&c, "GET", "/v1/keys", "", Some("secret")).0, 200);
    let (status, v) = call(&c, "POST", "/v1/cluster/forget", "{}", Some("secret"));
    assert_eq!(status, 400, "{v}");
}

/// From the first stored key on, a non-loopback listener takes no request without a key, and
/// revoking the key does not open it again; a loopback listener stays open.
#[test]
fn the_first_key_closes_the_network() {
    let tmp = TempDir::new("first");
    let dir = tmp.0.join("keys");
    let net = api(&format!(
        "listen=0.0.0.0:1; web=1; model=m=/nonexistent/model; keys_dir={}",
        dir.display()
    ));
    assert_eq!(call(&net, "GET", "/v1/models", "", None).0, 200);
    assert!(net.web_read_only());
    // (Nobody can make a key over an open non-loopback listener: its operator starts it with
    // --api-key, or makes the key on a loopback listener or on another member of the cluster.)
    assert_eq!(call(&net, "POST", "/v1/keys", "{}", None).0, 403);
    assert!(!dir.exists());
    let user = net.add_key(Some("alice"), KeyRole::User).unwrap();
    let admin = net.add_key(Some("ops"), KeyRole::Admin).unwrap();
    assert!(!net.web_read_only());
    for (method, path) in [("GET", "/v1/models"), ("POST", "/v1/chat/completions"), ("GET", "/api/web/status")] {
        let (status, v) = call(&net, method, path, &chat("m"), None);
        assert_eq!((status, code(&v)), (401, "invalid_api_key"), "{method} {path}: {v}");
        assert!(v["error"]["message"].as_str().unwrap().contains("API keys"), "{v}");
        assert_eq!(call(&net, method, path, &chat("m"), Some("sk-anything")).0, 401);
    }
    assert_eq!(call(&net, "GET", "/v1/models", "", Some(&user)).0, 200);
    assert_eq!(call(&net, "GET", "/v1/keys", "", Some(&user)).0, 403);
    assert_eq!(call(&net, "GET", "/v1/keys", "", Some(&admin)).0, 200);
    let (_, v) = call(&net, "GET", "/api/web/info", "", None);
    assert_eq!(
        (v["auth_required"].as_bool(), v["admin"].as_bool(), v["role"].as_str()),
        (Some(true), Some(true), None),
        "{v}"
    );
    // Over HTTP the answer of the first key says so (here the third: not the first).
    let (_, v) = call(&net, "POST", "/v1/keys", r#"{"name": "third"}"#, Some(&admin));
    assert_eq!(
        (v["first"].as_bool(), v["role"].as_str(), v["loopback"].as_bool()),
        (Some(false), Some("user"), Some(false)),
        "{v}"
    );
    // Every key revoked: closed, not open again.
    for name in ["alice", "ops", "third"] {
        net.revoke_key(name).unwrap();
    }
    for key in [None, Some(user.as_str()), Some(admin.as_str())] {
        assert_eq!(call(&net, "GET", "/v1/models", "", key).0, 401, "{key:?}");
    }
    drop(net);

    // The same store behind a loopback listener: open to this machine as before, and a stored
    // key is what it is there too.
    let lo = api(&format!("web=1; model=m=/nonexistent/model; keys_dir={}", dir.display()));
    for key in [None, Some("sk-anything")] {
        assert_eq!(call(&lo, "GET", "/v1/models", "", key).0, 200);
        assert_eq!(call(&lo, "GET", "/v1/keys", "", key).0, 200);
    }
    assert_eq!(call(&lo, "GET", "/v1/models", "", Some(&user)).0, 401);
    let (status, v) = call(&lo, "POST", "/v1/keys", r#"{"name": "bob", "role": "user"}"#, None);
    assert_eq!(
        (status, v["first"].as_bool(), v["loopback"].as_bool()),
        (200, Some(false), Some(true)),
        "{v}"
    );
    let bob = v["key"].as_str().unwrap().to_string();
    assert_eq!(call(&lo, "GET", "/v1/models", "", Some(&bob)).0, 200);
    let (status, v) = call(&lo, "GET", "/v1/keys", "", Some(&bob));
    assert_eq!((status, code(&v)), (403, FORBIDDEN), "{v}");
    let (status, v) = call(&lo, "GET", "/api/web/info", "", Some(&bob));
    assert_eq!(
        (status, v["role"].as_str(), v["auth_required"].as_bool()),
        (200, Some("user"), Some(false)),
        "{v}"
    );
    // A browser page of another site cannot make a key through the open loopback listener.
    let mut r = request("POST", "/v1/keys", "{}", None);
    r.origin = Some("http://evil.example".into());
    r.host = Some("127.0.0.1:8080".into());
    assert_eq!(answer(lo.handle(&r)).0, 403);
    let mut r = request("POST", "/v1/keys", "{}", None);
    r.host = Some("evil.example".into());
    assert_eq!(answer(lo.handle(&r)).0, 403);
    // The first key of a store says it is the first.
    let fresh = api("keys_dir=none");
    let (_, v) = call(&fresh, "POST", "/v1/keys", "{}", None);
    assert_eq!((v["first"].as_bool(), v["loopback"].as_bool()), (Some(true), Some(true)), "{v}");
    // Bad requests.
    assert_eq!(call(&fresh, "POST", "/v1/keys", r#"{"role": "root"}"#, None).0, 400);
    assert_eq!(call(&fresh, "POST", "/v1/keys", r#"{"name": 7}"#, None).0, 400);
    assert_eq!(call(&fresh, "POST", "/v1/keys/revoke", "{}", None).0, 400);
    assert_eq!(call(&fresh, "POST", "/v1/keys/revoke", r#"{"key": "nobody"}"#, None).0, 404);
    assert_eq!(call(&fresh, "PUT", "/v1/keys", "{}", None).0, 405);
}

/// A local server that answers every request with a 404 and counts the connections it took:
/// the hub of a test, which tells whether anything asked it.
#[cfg(feature = "hf")]
fn counting_hub() -> (SocketAddr, Arc<AtomicUsize>) {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = l.local_addr().unwrap();
    let hits = Arc::new(AtomicUsize::new(0));
    let count = hits.clone();
    std::thread::spawn(move || {
        for mut s in l.incoming().flatten() {
            count.fetch_add(1, Ordering::SeqCst);
            std::thread::spawn(move || {
                let mut head = Vec::new();
                let mut b = [0u8; 1];
                while !head.ends_with(b"\r\n\r\n") {
                    match s.read(&mut b) {
                        Ok(1) => head.push(b[0]),
                        _ => return,
                    }
                }
                let _ = s.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}");
            });
        }
    });
    (addr, hits)
}

/// A user key uses what is on disk and never reaches the hub: for a model that is not listed
/// and not in the cache, one that is listed and not downloaded, one whose folder lacks its
/// weights. The same requests with an admin key do ask the hub, which is how the count is known
/// to count.
#[cfg(feature = "hf")]
#[test]
fn a_user_key_downloads_nothing() {
    let tmp = TempDir::new("nofetch");
    let cache = tmp.0.join("cache");
    // In the cache: a whole model, and a folder with its configuration but no weights.
    tiny(&cache.join("org--tiny"));
    std::fs::create_dir_all(cache.join("org--partial")).unwrap();
    std::fs::copy(cache.join("org--tiny/config.json"), cache.join("org--partial/config.json")).unwrap();
    let a = api(&format!(
        "listen=0.0.0.0:1; api_key=boot; auto_models=1; learn_dir=none; cache_dir={0}; model=absent=org/absent,device=cpu; \
         model=part=org/partial,device=cpu; model=draft=org/tiny,device=cpu,draft=org/no-such-draft; \
         model=on-the-cpu={0}/org--tiny,device=cpu",
        cache.display()
    ));
    let user = a.add_key(Some("alice"), KeyRole::User).unwrap();
    // The process's backend is chosen by its first load, and a model listed on request has
    // no `device` option: on a machine with a GPU it would take the GPU for the whole test
    // binary, whose other models ask for the CPU. So a load on the CPU comes first (a path:
    // nothing to ask a hub).
    assert_eq!(call(&a, "POST", "/v1/chat/completions", &chat("on-the-cpu"), Some("boot")).0, 200);
    let (hub, hits) = counting_hub();
    let asked = || hits.load(Ordering::SeqCst);
    crate::hf::with_test_hubs(hub, hub, || {
        // Not listed, in the cache: listed on request and loaded, without a word to the hub.
        assert!(a.models().iter().all(|m| m.0 != "org/tiny"));
        let (status, v) = call(&a, "POST", "/v1/chat/completions", &chat("org/tiny,device=cpu"), Some(&user));
        assert_eq!(status, 404, "a model spec is not a model name: {v}");
        let (status, v) = call(&a, "POST", "/v1/chat/completions", &chat("org/tiny"), Some(&user));
        assert_eq!(status, 200, "{v}");
        assert!(loaded(&a, "org/tiny"));
        assert_eq!(asked(), 0);
        // Not listed and not in the cache; listed and not downloaded; a folder without its
        // weights; a model whose draft model is not downloaded: not available, each time
        // without asking the hub, and without leaving anything behind.
        for (model, why) in [
            ("org/missing", "not downloaded"),
            ("absent", "not downloaded"),
            ("part", "downloads are not allowed"),
            ("draft", "downloads are not allowed"),
        ] {
            for stream in [false, true] {
                let mut body: Value = serde_json::from_str(&chat(model)).unwrap();
                body["stream"] = json!(stream);
                let (status, v) = call(&a, "POST", "/v1/chat/completions", &body.to_string(), Some(&user));
                match v.as_str() {
                    // A streamed response loads the model once the stream is open: a folder
                    // that lacks a file is then the stream's error, as a failed load is for
                    // any key.
                    Some(events) => {
                        assert!(
                            stream && why.starts_with("downloads") && status == 200,
                            "{model}: {status} {events}"
                        );
                        assert!(events.contains(why) && events.contains("\"error\""), "{model}: {events}");
                    }
                    None => {
                        assert_eq!((status, code(&v)), (404, NOT_AVAILABLE), "{model} stream={stream}: {v}");
                        assert!(v["error"]["message"].as_str().unwrap().contains(why), "{model}: {v}");
                    }
                }
                assert_eq!(asked(), 0, "{model} stream={stream}");
            }
            assert!(!loaded(&a, model));
        }
        assert!(a.models().iter().all(|m| m.0 != "org/missing"));
        assert!(!cache.join("org--missing").exists() && !cache.join("org--absent").exists() && !cache.join("org--no-such-draft").exists());
        let left: Vec<_> = std::fs::read_dir(cache.join("org--partial"))
            .unwrap()
            .flatten()
            .map(|e| e.file_name())
            .collect();
        assert_eq!(left.len(), 1, "{left:?}");
        // The other endpoints that name a model, and the list of what the key can use.
        for path in [
            "/v1/completions",
            "/v1/embeddings",
            "/v1/images/generations",
            "/v1/audio/speech",
            "/v1/videos",
            "/v1/messages",
        ] {
            let (status, v) = call(&a, "POST", path, &chat("org/missing"), Some(&user));
            // (Anthropic's endpoint answers in Anthropic's shape, which has no code.)
            assert!(
                status == 404 && v["error"]["message"].as_str().unwrap().contains("not available to this key"),
                "{path}: {v}"
            );
            assert!(path == "/v1/messages" || code(&v) == NOT_AVAILABLE, "{path}: {v}");
        }
        let (status, v) = call(&a, "GET", "/v1/audio/voices?model=absent", "", Some(&user));
        assert_eq!((status, code(&v)), (404, NOT_AVAILABLE), "{v}");
        let (_, v) = call(&a, "GET", "/v1/models", "", Some(&user));
        let ids: Vec<&str> = v["data"].as_array().unwrap().iter().filter_map(|m| m["id"].as_str()).collect();
        assert!(ids.contains(&"org/tiny") && !ids.contains(&"absent"), "{ids:?}");
        assert_eq!(call(&a, "GET", "/v1/models/absent", "", Some(&user)).0, 404);
        assert_eq!(asked(), 0);
        // A request another server forwarded for a user key, arriving with an admin's
        // credentials (the server's key, a cluster link): a user key's all the same.
        for (key, link) in [(Some("boot"), None), (None, Some("0123456789abcdef"))] {
            for model in ["org/missing", "absent", "part"] {
                let mut r = request("POST", "/v1/chat/completions", &chat(model), key);
                r.forwarded = Some("front-7/user".into());
                r.cluster = link.map(str::to_string);
                let (status, v) = answer(a.handle(&r));
                assert_eq!((status, code(&v)), (404, NOT_AVAILABLE), "{model}: {v}");
            }
            let mut r = request("POST", "/v1/cluster/secret", "{}", key);
            r.forwarded = Some("front-8/user".into());
            r.cluster = link.map(str::to_string);
            let (status, v) = answer(a.handle(&r));
            assert_eq!((status, code(&v)), (403, FORBIDDEN), "{v}");
        }
        assert_eq!(asked(), 0);

        // An admin key on the same requests: the hub is asked (and says it has no such
        // repository). So is it for a forwarded request that is not a user key's.
        let mut before = asked();
        for model in ["org/missing", "absent", "part"] {
            let (status, v) = call(&a, "POST", "/v1/chat/completions", &chat(model), Some("boot"));
            assert!(status >= 400 && code(&v) != NOT_AVAILABLE, "{model}: {status} {v}");
            assert!(asked() > before, "{model}: the hub was not asked ({v})");
            before = asked();
        }
        let mut r = request("POST", "/v1/chat/completions", &chat("org/missing"), None);
        r.forwarded = Some("front-9".into());
        r.cluster = Some("0123456789abcdef".into());
        assert!(answer(a.handle(&r)).0 >= 400);
        assert!(asked() > before);
        // And the user key after that: still nothing.
        let before = asked();
        let (status, v) = call(&a, "POST", "/v1/chat/completions", &chat("org/missing"), Some(&user));
        assert_eq!((status, code(&v)), (404, NOT_AVAILABLE), "{v}");
        assert_eq!(call(&a, "POST", "/v1/chat/completions", &chat("org/tiny"), Some(&user)).0, 200);
        assert_eq!(asked(), before);
    });
}

fn wait_for(what: &str, mut ok: impl FnMut() -> bool) {
    let t0 = std::time::Instant::now();
    while !ok() {
        assert!(t0.elapsed() < std::time::Duration::from_secs(60), "{what}: not after 60 s");
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
}

/// A server on a non-loopback address without a key refuses every change over HTTP, its first
/// key included. A key written to its store by a command of the machine (`oxinfer keys add
/// --local`) is taken in by the running server: at once when it is presented, and by its own
/// tick otherwise, from when the network needs a key; a revocation written the same way is
/// enforced; the file stays private.
#[test]
fn a_running_server_takes_in_what_is_written_to_its_store() {
    use super::keys::{local_add, local_list, local_revoke};
    let tmp = TempDir::new("pickup");
    // ---- presented: known at the first request
    let dir = tmp.0.join("keys-a");
    let a = api(&format!(
        "listen=0.0.0.0:1; web=1; model=m=/nonexistent/model; keys_dir={}",
        dir.display()
    ));
    assert_eq!(call(&a, "GET", "/v1/models", "", None).0, 200);
    let (status, v) = call(&a, "POST", "/v1/keys", r#"{"role": "admin"}"#, None);
    assert_eq!((status, code(&v)), (403, "read_only"), "{v}");
    assert!(a.web_read_only() && !dir.exists());
    let made = local_add(&dir, Some("ops"), KeyRole::Admin).unwrap();
    assert_eq!(made["first"], json!(true), "{made}");
    let ops = made["key"].as_str().unwrap().to_string();
    let (status, v) = call(&a, "GET", "/v1/keys", "", Some(&ops));
    assert_eq!((status, v["data"][0]["name"].as_str()), (200, Some("ops")), "{v}");
    // And with it the network needs a key, and the server can be managed.
    assert_eq!(call(&a, "GET", "/v1/models", "", None).0, 401);
    assert!(!a.web_read_only() && a.key_needed());
    // The admin key makes a key over HTTP: both are in the file.
    let alice = make(&a, "alice", "user", Some(&ops));
    assert_eq!(local_list(&dir).unwrap()["data"].as_array().unwrap().len(), 2);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = |p: &std::path::Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
        assert_eq!((mode(&dir), mode(&dir.join("keys.json"))), (0o700, 0o600));
    }
    // A revocation written to the store: enforced once the server's tick has seen the file.
    assert_eq!(call(&a, "GET", "/v1/models", "", Some(&alice)).0, 200);
    assert_eq!(local_revoke(&dir, "alice").unwrap()["already"], json!(false));
    wait_for("the server refuses the key revoked in its store", || {
        call(&a, "GET", "/v1/models", "", Some(&alice)).0 == 401
    });
    assert_eq!(call(&a, "GET", "/v1/keys", "", Some(&ops)).0, 200);

    // ---- not presented: the server's tick alone closes the network
    let dir = tmp.0.join("keys-b");
    let b = api(&format!("listen=0.0.0.0:1; model=m=/nonexistent/model; keys_dir={}", dir.display()));
    assert_eq!(call(&b, "GET", "/v1/models", "", None).0, 200);
    let bob = local_add(&dir, Some("bob"), KeyRole::User).unwrap()["key"]
        .as_str()
        .unwrap()
        .to_string();
    wait_for("the server asks for a key", || call(&b, "GET", "/v1/models", "", None).0 == 401);
    assert_eq!(call(&b, "GET", "/v1/models", "", Some(&bob)).0, 200);
    let (status, v) = call(&b, "GET", "/v1/keys", "", Some(&bob));
    assert_eq!((status, code(&v)), (403, FORBIDDEN), "{v}");
    // A store kept in memory has no file to write to, and nothing is looked for.
    let c = api("keys_dir=none");
    assert_eq!(call(&c, "GET", "/v1/models", "", Some(&bob)).0, 200);
    assert!(c.keys()["data"].as_array().unwrap().is_empty());
}

/// A server that stands in for a peer (`--peer`): it lists model `x` as loaded, takes the
/// requests forwarded to it and keeps their `X-Oxinfer-Forwarded` names.
fn recording_peer() -> (SocketAddr, Arc<Mutex<Vec<String>>>) {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = l.local_addr().unwrap();
    let names = Arc::new(Mutex::new(Vec::new()));
    let seen = names.clone();
    std::thread::spawn(move || {
        for s in l.incoming().flatten() {
            let seen = seen.clone();
            std::thread::spawn(move || {
                let mut w = s.try_clone().unwrap();
                let mut r = BufReader::new(s);
                loop {
                    let mut line = String::new();
                    if r.read_line(&mut line).unwrap_or(0) == 0 {
                        return;
                    }
                    let post = line.starts_with("POST /v1/chat/completions");
                    let (mut len, mut auth, mut name) = (0usize, false, None);
                    loop {
                        let mut h = String::new();
                        if r.read_line(&mut h).unwrap_or(0) == 0 {
                            return;
                        }
                        let h = h.trim_end();
                        if h.is_empty() {
                            break;
                        }
                        let (k, v) = h.split_once(':').unwrap();
                        match k.to_ascii_lowercase().as_str() {
                            "content-length" => len = v.trim().parse().unwrap(),
                            "authorization" => auth = v.trim() == "Bearer peer-key",
                            "x-oxinfer-forwarded" => name = Some(v.trim().to_string()),
                            _ => {}
                        }
                    }
                    let mut body = vec![0u8; len];
                    if r.read_exact(&mut body).is_err() {
                        return;
                    }
                    let (status, out) = if !auth {
                        (401, json!({"error": {"message": "no key"}}))
                    } else if post {
                        seen.lock().unwrap().extend(name);
                        (200, json!({"ran": "on the peer"}))
                    } else {
                        let node = json!({
                            "object": "cluster.node",
                            "version": env!("CARGO_PKG_VERSION"),
                            "auto_models": false,
                            "memory": {"budget": null, "models": 0, "free": null},
                            "models": [{"id": "x", "object": "model", "kind": "chat", "loaded": true, "on_disk": true, "requests": 0, "parallel": 4}],
                            "peers": [],
                        });
                        (200, node)
                    };
                    let out = out.to_string();
                    let head = format!(
                        "HTTP/1.1 {status} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
                        out.len()
                    );
                    if w.write_all(format!("{head}{out}").as_bytes()).is_err() {
                        return;
                    }
                }
            });
        }
    });
    (addr, names)
}

/// A request taken with a user key is forwarded as a user key's: its name ends in `/user`,
/// which the server that runs it reads ([`a_user_key_downloads_nothing`] shows what it then
/// refuses). An admin's is forwarded as before.
#[test]
fn a_user_keys_request_is_forwarded_as_such() {
    let (peer, names) = recording_peer();
    let a = api(&format!("peer={peer},key=peer-key; learn_dir=none"));
    a.refresh_peers();
    let user = a.add_key(Some("alice"), KeyRole::User).unwrap();
    let admin = a.add_key(Some("ops"), KeyRole::Admin).unwrap();
    // The peer's model is one the user key can use: the peer says it has it loaded.
    let (_, v) = call(&a, "GET", "/v1/models", "", Some(&user));
    assert_eq!(v["data"][0]["id"], "x", "{v}");
    for key in [Some(user.as_str()), Some(admin.as_str()), None] {
        let (status, v) = call(&a, "POST", "/v1/chat/completions", &chat("x"), key);
        assert_eq!((status, v["ran"].as_str()), (200, Some("on the peer")), "{v}");
    }
    let names = names.lock().unwrap().clone();
    assert_eq!(names.len(), 3, "{names:?}");
    assert!(names[0].ends_with("/user"), "{names:?}");
    assert!(!names[1].contains("user") && !names[2].contains("user"), "{names:?}");
    // What the peer does not have loaded or on its disk is not the user key's, and is not sent.
    let (status, v) = call(&a, "POST", "/v1/chat/completions", &chat("y"), Some(&user));
    assert_eq!((status, code(&v)), (404, NOT_AVAILABLE), "{v}");
}

/// [`request`] as the listener would hand it over: from the connection of `peer`, with the
/// `Host` a client on this machine sends.
fn request_from(peer: &str, method: &str, path: &str, body: &str, key: Option<&str>) -> ApiRequest {
    let mut r = request(method, path, body, key);
    r.peer = Some(peer.to_string());
    r.host = Some("127.0.0.1:8080".to_string());
    r
}

/// A server is managed from its own machine without a key, whatever it listens on and whatever
/// keys it has: a request whose connection comes from a loopback address is an admin's. Not a
/// request from another address, not one that a proxy, another server or a cluster link passed
/// on, not one with another `Host` or from another site's page; and none at all when the
/// server was started with `local_admin=0`, which makes a loopback connection a client's like
/// any other.
#[test]
fn this_machine_manages_a_server_open_to_the_network() {
    let tmp = TempDir::new("local");
    let dir = tmp.0.join("keys");
    let opts = format!("listen=0.0.0.0:1; web=1; model=m=/nonexistent/model; keys_dir={}", dir.display());
    let net = api(&opts);
    assert!(net.web_read_only());
    // (Each is let in or refused before its body is looked at.)
    let changes = [
        ("POST", "/v1/cluster/connect"),
        ("POST", "/v1/cluster/forget"),
        ("POST", "/v1/cluster/models/load"),
        ("POST", "/api/web/models/unload"),
        ("POST", "/v1/keys/revoke"),
        ("GET", "/v1/keys"),
    ];
    let here = ["127.0.0.1:50000", "127.8.9.10:50000", "[::1]:50000", "[::ffff:127.0.0.1]:50000"];
    let elsewhere = [
        "192.168.0.9:50000",
        "203.0.113.7:50000",
        "[2001:db8::1]:50000",
        "0.0.0.0:1",
        "not an address",
    ];
    for (method, path) in changes {
        for peer in here {
            let (status, v) = answer(net.handle(&request_from(peer, method, path, "{}", None)));
            assert!(!matches!(status, 401 | 403), "{method} {path} from {peer}: {status} {v}");
            if method == "GET" {
                assert_eq!(status, 200, "{method} {path} from {peer}: {v}");
            }
        }
        for peer in elsewhere {
            let (status, v) = answer(net.handle(&request_from(peer, method, path, "{}", None)));
            assert_eq!((status, code(&v)), (403, "read_only"), "{method} {path} from {peer}: {v}");
            assert!(v["error"]["message"].as_str().unwrap().contains("from 127.0.0.1"), "{v}");
        }
        // No address at all (the library's own callers): as before.
        let (status, v) = call(&net, method, path, "{}", None);
        assert_eq!((status, code(&v)), (403, "read_only"), "{method} {path}: {v}");
        // From this machine, but not its operator's own request.
        type Tweak = fn(&mut ApiRequest);
        let not_local: [(&str, Tweak); 7] = [
            ("a proxy's", |r| r.proxied = true),
            ("another server's", |r| r.forwarded = Some("req-1".into())),
            ("a user key's, forwarded", |r| r.forwarded = Some("req-1/user".into())),
            ("another Host", |r| r.host = Some("box.example:8080".into())),
            ("the machine's other address as Host", |r| r.host = Some("192.168.0.5:8080".into())),
            ("a rebinding name", |r| r.host = Some("127.0.0.1.evil.example".into())),
            ("another site's page", |r| r.origin = Some("http://evil.example".into())),
        ];
        for (what, tweak) in not_local {
            let mut r = request_from("127.0.0.1:50000", method, path, "{}", None);
            tweak(&mut r);
            let (status, v) = answer(net.handle(&r));
            assert_eq!(status, 403, "{method} {path}, {what}: {v}");
        }
        // Over a cluster link the keys and the membership are not served, whatever the address.
        let mut r = request_from("127.0.0.1:50000", method, path, "{}", None);
        r.cluster = Some("0123456789abcdef0123456789abcdef".into());
        let (status, v) = answer(net.handle(&r));
        if path != "/api/web/models/unload" {
            assert_eq!(status, 403, "{method} {path} over a cluster link: {v}");
        }
    }
    // What the page is told: it may manage from this machine, and needs no key.
    for (peer, admin) in [("127.0.0.1:50000", true), ("192.168.0.9:50000", false)] {
        for path in ["/api/web/info", "/api/web/status"] {
            let (status, v) = answer(net.handle(&request_from(peer, "GET", path, "", None)));
            assert_eq!(
                (status, v["admin"].as_bool(), v["auth_required"].as_bool()),
                (200, Some(admin), Some(false)),
                "{path} from {peer}: {v}"
            );
        }
    }
    // The first key is made from the machine itself, over HTTP: it closes the network, and
    // the machine keeps its access without one.
    assert!(!dir.exists());
    let (status, v) = answer(net.handle(&request_from(
        "127.0.0.1:50000",
        "POST",
        "/v1/keys",
        r#"{"name": "ops", "role": "admin"}"#,
        None,
    )));
    assert_eq!(
        (status, v["first"].as_bool(), v["loopback"].as_bool()),
        (200, Some(true), Some(false)),
        "{v}"
    );
    let admin = v["key"].as_str().unwrap().to_string();
    let user = net.add_key(Some("alice"), KeyRole::User).unwrap();
    for peer in elsewhere {
        let (status, v) = answer(net.handle(&request_from(peer, "GET", "/v1/models", "", None)));
        assert_eq!((status, code(&v)), (401, "invalid_api_key"), "{peer}: {v}");
        assert_eq!(answer(net.handle(&request_from(peer, "GET", "/v1/keys", "", Some(&admin)))).0, 200);
    }
    for peer in here {
        assert_eq!(answer(net.handle(&request_from(peer, "GET", "/v1/models", "", None))).0, 200);
        assert_eq!(answer(net.handle(&request_from(peer, "GET", "/v1/keys", "", None))).0, 200);
        // A key is what it is from here too: a user key, a key that is not one of the store.
        let (status, v) = answer(net.handle(&request_from(peer, "GET", "/v1/keys", "", Some(&user))));
        assert_eq!((status, code(&v)), (403, FORBIDDEN), "{v}");
        let unknown = format!("{PREFIX}not-a-key-of-this-server");
        assert_eq!(
            answer(net.handle(&request_from(peer, "GET", "/v1/models", "", Some(&unknown)))).0,
            401
        );
        let (_, v) = answer(net.handle(&request_from(peer, "GET", "/api/web/info", "", None)));
        assert_eq!(
            (v["admin"].as_bool(), v["auth_required"].as_bool(), v["role"].as_str()),
            (Some(true), Some(false), Some("admin")),
            "{v}"
        );
    }
    // With the keys, what a proxy or another site's page sends from this machine needs one
    // like any request from the network.
    let mut r = request_from("127.0.0.1:50000", "GET", "/v1/models", "", None);
    r.proxied = true;
    assert_eq!(answer(net.handle(&r)).0, 401);
    let mut r = request_from("127.0.0.1:50000", "GET", "/v1/keys", "", None);
    r.origin = Some("http://evil.example".into());
    assert_eq!(answer(net.handle(&r)).0, 401);
    let (_, v) = answer(net.handle(&request_from("192.168.0.9:50000", "GET", "/api/web/info", "", None)));
    assert_eq!((v["auth_required"].as_bool(), v["role"].as_str()), (Some(true), None), "{v}");
    drop(net);

    // A server with its own key, on every address and on loopback only: the machine needs no
    // key either, the network does. A key that is given is still what it is.
    for listen in ["listen=0.0.0.0:1; ", ""] {
        let keys = tmp.0.join(format!("keys-{}", listen.len()));
        let keyed = api(&format!(
            "{listen}api_key=secret; web=1; model=m=/nonexistent/model; keys_dir={}",
            keys.display()
        ));
        let user = keyed.add_key(Some("alice"), KeyRole::User).unwrap();
        for peer in here {
            for key in [None, Some("sk-anything"), Some("secret")] {
                let (status, v) = answer(keyed.handle(&request_from(peer, "POST", "/v1/cluster/connect", "{}", key)));
                assert_eq!(status, 400, "{listen:?} {peer} {key:?}: {v}");
                assert_eq!(answer(keyed.handle(&request_from(peer, "GET", "/v1/keys", "", key))).0, 200);
            }
            let (_, v) = answer(keyed.handle(&request_from(peer, "GET", "/api/web/info", "", None)));
            assert_eq!(
                (v["auth_required"].as_bool(), v["admin"].as_bool(), v["role"].as_str()),
                (Some(false), Some(true), Some("admin")),
                "{v}"
            );
            let (status, v) = answer(keyed.handle(&request_from(peer, "GET", "/v1/keys", "", Some(&user))));
            assert_eq!((status, code(&v)), (403, FORBIDDEN), "{v}");
            let unknown = format!("{PREFIX}not-a-key-of-this-server");
            assert_eq!(
                answer(keyed.handle(&request_from(peer, "GET", "/v1/models", "", Some(&unknown)))).0,
                401
            );
            // (Not what a proxy passed on from there.)
            let mut r = request_from(peer, "GET", "/v1/models", "", None);
            r.proxied = true;
            assert_eq!(answer(keyed.handle(&r)).0, 401);
        }
        for peer in elsewhere {
            for key in [None, Some("sk-anything")] {
                let (status, v) = answer(keyed.handle(&request_from(peer, "GET", "/v1/models", "", key)));
                assert_eq!((status, code(&v)), (401, "invalid_api_key"), "{listen:?} {peer}: {v}");
                assert!(!v.to_string().contains("no-local-admin"), "{v}");
            }
            assert_eq!(
                answer(keyed.handle(&request_from(peer, "GET", "/v1/keys", "", Some("secret")))).0,
                200
            );
        }
        // (Without an address, the library's own callers: as before.)
        assert_eq!(call(&keyed, "GET", "/v1/models", "", None).0, 401);
    }

    // `local_admin=0`, for a server behind a proxy on its machine: a loopback connection is a
    // client's like any other, on every kind of listener.
    // Every address, no key: reads and inference for anyone, no change from anywhere.
    let off = api("listen=0.0.0.0:1; local_admin=0; web=1; model=m=/nonexistent/model");
    for peer in here.iter().chain(&elsewhere) {
        let (status, v) = answer(off.handle(&request_from(peer, "POST", "/v1/cluster/connect", "{}", None)));
        assert_eq!((status, code(&v)), (403, "read_only"), "{peer}: {v}");
        assert_eq!(answer(off.handle(&request_from(peer, "GET", "/v1/models", "", None))).0, 200);
        let (_, v) = answer(off.handle(&request_from(peer, "GET", "/api/web/info", "", None)));
        assert_eq!(v["admin"].as_bool(), Some(false), "{v}");
    }
    let (_, v) = answer(off.handle(&request_from("127.0.0.1:50000", "POST", "/v1/keys", "{}", None)));
    assert!(v["error"]["message"].as_str().unwrap().contains("--no-local-admin"), "{v}");
    // A loopback listener: the same, where without the option it is its machine's and open;
    // and the name the proxy's clients use is accepted as `Host`.
    let off = api("local_admin=0; web=1; model=m=/nonexistent/model");
    for peer in here {
        let mut r = request_from(peer, "POST", "/v1/cluster/connect", "{}", None);
        r.host = Some("box.example".into());
        let (status, v) = answer(off.handle(&r));
        assert_eq!((status, code(&v)), (403, "read_only"), "{peer}: {v}");
        let mut r = request_from(peer, "GET", "/v1/models", "", None);
        r.host = Some("box.example".into());
        assert_eq!(answer(off.handle(&r)).0, 200);
    }
    assert_eq!(call(&off, "POST", "/v1/keys", "{}", None).0, 403);
    // With a stored key, and with the server's own: a key from everyone, the machine included,
    // and the answer says why the machine is asked for one.
    let keys = tmp.0.join("keys-off");
    for opts in ["", "listen=0.0.0.0:1; ", "api_key=secret; ", "listen=0.0.0.0:1; api_key=secret; "] {
        let off = api(&format!(
            "{opts}local_admin=0; web=1; model=m=/nonexistent/model; keys_dir={}",
            keys.display()
        ));
        let admin = off.add_key(Some(&format!("ops-{}", opts.len())), KeyRole::Admin).unwrap();
        for peer in here {
            let (status, v) = answer(off.handle(&request_from(peer, "GET", "/v1/models", "", None)));
            assert_eq!((status, code(&v)), (401, "invalid_api_key"), "{opts:?} {peer}: {v}");
            assert!(v["error"]["message"].as_str().unwrap().contains("--no-local-admin"), "{v}");
            let (status, v) = answer(off.handle(&request_from(peer, "POST", "/v1/cluster/connect", "{}", None)));
            assert_eq!(status, 401, "{opts:?} {peer}: {v}");
            let (status, v) = answer(off.handle(&request_from(peer, "POST", "/v1/cluster/connect", "{}", Some(&admin))));
            assert_eq!(status, 400, "{opts:?} {peer}: {v}");
            let (_, v) = answer(off.handle(&request_from(peer, "GET", "/api/web/info", "", None)));
            assert_eq!(v["auth_required"].as_bool(), Some(true), "{v}");
        }
        for peer in elsewhere {
            let (status, v) = answer(off.handle(&request_from(peer, "GET", "/v1/models", "", None)));
            assert_eq!(status, 401, "{opts:?} {peer}: {v}");
            assert!(!v.to_string().contains("no-local-admin"), "{v}");
        }
    }
}

#[test]
fn fermion_uses_only_an_operator_selected_local_runtime() {
    let repo = crate::neutrino::REPO;
    assert!(ServerOptions::from_pairs("fermion_port=0").is_err());
    assert!(ServerOptions::from_pairs("fermion_port=http://localhost:8000").is_err());
    for options in [
        format!("model=n={repo}"),
        "listen=127.0.0.1:8036;fermion_port=8036".to_owned(),
        format!("model=n={repo},device=cpu;fermion_port=8941"),
    ] {
        assert!(Api::new(ServerOptions::from_pairs(&options).unwrap()).is_err());
    }
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let a = api(&format!("api_key=boot;model=n={repo};fermion_port={port};preload=1"));
    let key = make(&a, "neutrino", "user", Some("boot"));
    let as_user = |path: &str, body: &Value| call(&a, "POST", path, &body.to_string(), Some(&key));
    let request = json!({
        "model":"n","messages":[{"role":"user","content":[{"type":"text","text":"hello"}]}],
        "max_completion_tokens":5,"reasoning_effort":"low","thinking_budget":3,
        "fermion_port":1,"extra_headers":{"Authorization":"do not send"}
    });
    let path = "/v1/chat/completions";
    assert_eq!(call(&a, "POST", path, &request.to_string(), Some("invalid")).0, 401);
    assert_eq!(as_user("/v1/completions", &request).0, 400);
    let mut bad = request.clone();
    bad["messages"][0]["content"] = json!([{"type":"image_url","image_url":{"url":"https://invalid/"}}]);
    assert_eq!(as_user(path, &bad).0, 400);
    let (status, list) = call(&a, "GET", "/v1/models", "", Some(&key));
    assert_eq!(status, 200);
    assert_eq!(list["data"][0]["runtime"], "fermion");
    assert_eq!(list["data"][0]["kind"], "chat");
    assert_eq!(list["data"][0]["loaded"], false);
    assert!(!a.models.downloaded(&a.models.lookup("n").unwrap().spec));

    let server = std::thread::spawn(move || {
        for streaming in [false, true] {
            let (mut socket, _) = listener.accept().unwrap();
            socket.set_read_timeout(Some(std::time::Duration::from_secs(10))).unwrap();
            let mut input = BufReader::new(&socket);
            let mut headers = String::new();
            while !headers.ends_with("\r\n\r\n") {
                assert!(input.read_line(&mut headers).unwrap() > 0);
            }
            assert!(headers.starts_with("POST /v1/chat/completions HTTP/1.1\r\n"));
            assert!(!headers.to_lowercase().contains("authorization"));
            assert!(!headers.to_lowercase().contains("x-oxinfer"));
            let n = headers
                .lines()
                .find_map(|l| l.strip_prefix("Content-Length: "))
                .unwrap()
                .parse()
                .unwrap();
            let mut buf = vec![0; n];
            input.read_exact(&mut buf).unwrap();
            let body: Value = serde_json::from_slice(&buf).unwrap();
            assert_eq!(
                body,
                json!({"model":"neutrino-2","messages":[{"role":"user","content":"hello"}],
                "stream":streaming,"max_tokens":5,"reasoning_effort":"low","thinking_budget":3,"enable_thinking":true})
            );
            if !streaming {
                let body = json!({"model":"neutrino-2","choices":[{"message":{"content":"世界"}}]}).to_string();
                write!(
                    socket,
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                    body.len()
                )
                .unwrap();
            } else {
                write!(
                    socket,
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nTransfer-Encoding: chunked\r\n\r\n"
                )
                .unwrap();
                let data = json!({"model":"neutrino-2","choices":[{"delta":{"content":"世界"}}]});
                let stream = format!(": ready\r\n\r\ndata:{data}\r\n\r\ndata: [DONE]\n\n");
                for b in stream.as_bytes() {
                    socket.write_all(&[b'1', b'\r', b'\n', *b, b'\r', b'\n']).unwrap();
                }
                let _ = socket.write_all(b"0\r\n\r\n");
            }
        }
    });
    let rpc = json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"oxinfer_chat","arguments":{
        "model":"n","prompt":"hello","max_completion_tokens":5,"reasoning_effort":"low","thinking_budget":3,
        "params":{"fermion_port":1,"extra_headers":{"Authorization":"do not send"}}
    }}});
    let (status, out) = as_user("/mcp", &rpc);
    assert_eq!(status, 200);
    let reply = &out["result"]["structuredContent"];
    assert_eq!(reply["model"], "n", "{out}");
    assert_eq!(reply["choices"][0]["message"]["content"], "世界");
    let mut streamed = request;
    streamed["stream"] = json!(true);
    let (status, out) = as_user(path, &streamed);
    assert_eq!(status, 200);
    let text = out.as_str().unwrap();
    assert!(
        text.contains("世界") && text.contains("\"model\":\"n\"") && text.ends_with("data: [DONE]\n\n"),
        "{text}"
    );
    server.join().unwrap();
    assert_eq!(as_user(path, &streamed).0, 503);
}

#[test]
fn configured_video_pipelines_have_types_before_download() {
    let cache = TempDir::new("video-catalog");
    let a = api(&format!(
        "api_key=boot;web=1;cache_dir={};model=clip=MiniMaxAI/MiniMax-H3;model=film=Lightricks/LTX-2.5",
        cache.0.display()
    ));
    let user = make(&a, "video-user", "user", Some("boot"));
    for (endpoint, rows) in [("/v1/models", "data"), ("/api/web/status", "models")] {
        let (status, list) = call(&a, "GET", endpoint, "", Some("boot"));
        assert_eq!(status, 200, "{list}");
        for (id, tag) in [("clip", "h3"), ("film", "ltx")] {
            let model = list[rows].as_array().unwrap().iter().find(|m| m["id"] == id).unwrap();
            assert_eq!(model["video_pipeline"], tag, "{model}");
            assert_eq!(model["kind"], "video");
        }
        let (status, list) = call(&a, "GET", endpoint, "", Some(&user));
        assert_eq!(status, 200, "{list}");
        assert_eq!(list[rows], json!([]));
    }
}

#[test]
fn joi_video_jobs_use_only_the_configured_local_service() {
    let repo = crate::joi::REPO;
    for pair in ["joi_port=0", "joi_port=http://localhost:8834"] {
        assert!(ServerOptions::from_pairs(pair).is_err());
    }
    for options in [
        format!("model=avatar={repo}"),
        "listen=127.0.0.1:8834;joi_port=8834".to_owned(),
        "joi_port=8834;fermion_port=8834".to_owned(),
        format!("model=avatar={repo},device=cpu;joi_port=8834"),
    ] {
        assert!(Api::new(ServerOptions::from_pairs(&options).unwrap()).is_err());
    }
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let a = api(&format!(
        "api_key=boot;web=1;model=avatar={repo};joi_port={port};preload=1;download=1"
    ));
    let key = make(&a, "avatar", "user", Some("boot"));
    let run = |path: &str, body: &Value| call(&a, "POST", path, &body.to_string(), Some(&key));
    let (status, list) = call(&a, "GET", "/v1/models", "", Some(&key));
    assert_eq!(status, 200);
    assert_eq!(list["data"][0]["id"], "avatar");
    assert_eq!(list["data"][0]["kind"], "video");
    assert_eq!(list["data"][0]["runtime"], "joi");
    assert_eq!(list["data"][0]["video_pipeline"], "joi");
    let (_, web) = call(&a, "GET", "/api/web/status", "", Some(&key));
    assert_eq!(web["models"][0]["video_pipeline"], "joi", "{web}");
    assert!(web["models"][0].get("source").is_none());
    assert!(!a.models.downloaded(&a.models.lookup("avatar").unwrap().spec));
    let path = "/v1/videos";
    let mut request_body = json!({"model":"avatar","first_frame":"data:image/png;base64,AAEC",
        "audio_input":"data:audio/wav;base64,AwQ=","joi_port":1,"sample":"ignored","cache_dir":"ignored",
        "extra_headers":{"Authorization":"do not send"}});
    assert_eq!(call(&a, "POST", path, &request_body.to_string(), Some("invalid")).0, 401);
    assert_eq!(run("/v1/chat/completions", &request_body).0, 400);
    assert_eq!(run(path, &json!({"model":"avatar","prompt":"wave"})).0, 400);
    for (k, v) in [
        ("seconds", json!(2)),
        ("format", json!("avi")),
        ("steps", json!(8)),
        ("seed", json!(123)),
    ] {
        request_body[k] = v;
        assert_eq!(run(path, &request_body).0, 400);
        request_body.as_object_mut().unwrap().remove(k);
    }

    const MP4: &[u8] = b"\0\0\0\x10ftypisom\0\0\0\0";
    let server = std::thread::spawn(move || {
        for route in ["POST /v1/prepare", "POST /v1/generate", "GET /outputs/id/clip.mp4"] {
            let (mut socket, _) = listener.accept().unwrap();
            socket.set_read_timeout(Some(std::time::Duration::from_secs(10))).unwrap();
            let mut input = BufReader::new(&socket);
            let mut headers = String::new();
            while !headers.ends_with("\r\n\r\n") {
                assert!(input.read_line(&mut headers).unwrap() > 0);
            }
            assert!(headers.starts_with(&format!("{route} HTTP/1.1\r\n")), "{headers}");
            assert!(!headers.to_lowercase().contains("authorization"));
            assert!(!headers.to_lowercase().contains("x-oxinfer"));
            let n = headers
                .lines()
                .find_map(|l| l.strip_prefix("Content-Length: "))
                .unwrap_or("0")
                .parse()
                .unwrap();
            let mut buf = vec![0; n];
            input.read_exact(&mut buf).unwrap();
            let sample = json!({"sample":"sample-00000001.pt","cache_dir":"/local/prepare/0123456789abcdef01234567"});
            let (mime, out) = if route.ends_with("/prepare") {
                let body: Value = serde_json::from_slice(&buf).unwrap();
                assert_eq!(body, json!({"image":"AAEC","audio":"AwQ=","prompt":""}));
                let mut reply = sample;
                reply["frames"] = json!(48);
                ("application/json", serde_json::to_vec(&reply).unwrap())
            } else if route.ends_with("/generate") {
                let mut expected = sample;
                expected["cycles"] = json!(1);
                assert_eq!(serde_json::from_slice::<Value>(&buf).unwrap(), expected);
                ("application/json", br#"{"path":"/outputs/id/clip.mp4"}"#.to_vec())
            } else {
                assert!(buf.is_empty());
                ("video/mp4", MP4.to_vec())
            };
            write!(
                socket,
                "HTTP/1.1 200 OK\r\nContent-Type: {mime}\r\nContent-Length: {}\r\n\r\n",
                out.len()
            )
            .unwrap();
            socket.write_all(&out).unwrap();
        }
    });
    let (status, job) = run(path, &request_body);
    assert_eq!(status, 200, "{job}");
    let url = format!("{path}/{}", job["id"].as_str().unwrap());
    let until = std::time::Instant::now() + std::time::Duration::from_secs(10);
    loop {
        let (status, state) = call(&a, "GET", &url, "", Some(&key));
        assert_eq!(status, 200);
        if state["status"] == "completed" {
            assert_eq!(state["seconds"], "2");
            assert_eq!(state["has_audio"], true);
            assert_eq!(state["variants"]["video"], MP4.len());
            break;
        }
        assert!(state["status"] != "failed" && std::time::Instant::now() < until, "{state}");
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    let r = a.handle(&request("GET", &format!("{url}/content"), "", Some(&key))).collect();
    assert_eq!(r.body, MP4);
    server.join().unwrap();
}

#[cfg(feature = "media")]
#[test]
fn longcat_avatar_runs_from_cached_components_for_user_keys() {
    let tmp = TempDir::new("longcat-server");
    let (avatar, base) = crate::longcat_avatar::tiny::write_tiny_release(&tmp.0).unwrap();
    let a = api(&format!(
        "api_key=boot;web=1;model=talk={},device=cpu,transformer=base_model_int8",
        avatar.display()
    ));
    let key = make(&a, "avatar-user", "user", Some("boot"));
    let (_, list) = call(&a, "GET", "/v1/models", "", Some(&key));
    assert_eq!(list["data"][0]["video_pipeline"], "longcat-avatar", "{list}");
    assert!(list["data"][0]["capabilities"].as_array().unwrap().contains(&json!("audio-input")));
    for k in [&*key, "boot"] {
        let (_, web) = call(&a, "GET", "/api/web/status", "", Some(k));
        assert_eq!(web["models"][0]["video_pipeline"], "longcat-avatar", "{web}");
    }
    let post = |v: &Value| call(&a, "POST", "/v1/videos", &v.to_string(), Some(&key));
    let mut body = json!({"model":"talk", "prompt":"a talking robot", "size":"64x64","frames":9,"seed":17});
    let e = post(&body);
    assert_eq!(e.0, 400, "{e:?}");
    let wav = crate::tts::wav_bytes(&[0.1; 3200], 16000);
    body["audio_input"] = json!(format!("data:audio/wav;base64,{}", crate::b64::encode(&wav)));
    for (k, v) in [
        ("steps", json!(4)),
        ("frames", json!(12)),
        ("segments", json!(2)),
        ("seconds", json!(1)),
    ] {
        let mut bad = body.clone();
        bad[k] = v;
        let response = post(&bad);
        assert_eq!(response.0, 400, "{k} {response:?}");
    }
    let token = base.join("tokenizer/tokenizer.json");
    let missing = base.join("tokenizer/saved.json");
    std::fs::rename(&token, &missing).unwrap();
    let response = post(&body);
    assert_eq!((response.0, code(&response.1)), (404, NOT_AVAILABLE), "{response:?}");
    std::fs::rename(&missing, &token).unwrap();
    let generate = || {
        let (code, job) = post(&body);
        assert_eq!(code, 200, "{job}");
        assert_eq!(job["fps"], 25.);
        let uri = format!("/v1/videos/{}", job["id"].as_str().unwrap());
        let end = std::time::Instant::now() + std::time::Duration::from_secs(120);
        loop {
            let (status, state) = call(&a, "GET", &uri, "", Some(&key));
            assert_eq!(status, 200, "{state}");
            if state["status"] == "completed" {
                assert_eq!(state["frames"], 9);
                assert_eq!(state["seconds"], "0.36");
                assert_eq!(state["size"], "64x64");
                assert_eq!(state["has_audio"], true);
                for variant in ["video", "thumbnail", "audio"] {
                    assert!(state["variants"][variant].as_u64().unwrap() > 0);
                }
                let r = a
                    .handle(&request("GET", &format!("{uri}/content?variant=thumbnail"), "", Some(&key)))
                    .collect();
                assert_eq!(r.status, 200);
                return r.body;
            }
            assert!(state["status"] != "failed" && std::time::Instant::now() < end, "{state}");
            std::thread::sleep(std::time::Duration::from_millis(25));
        }
    };
    assert_eq!(generate(), generate());
}

#[test]
fn skycua_requires_operator_registration() {
    let repo = crate::skycua::REPO;
    for pair in ["skycua_port=0", "skycua_port=http://localhost:8000", "skycua_port=65536"] {
        assert!(ServerOptions::from_pairs(pair).is_err());
    }
    for options in [
        format!("model=sky={repo}"),
        "listen=127.0.0.1:8000;skycua_port=8000".to_owned(),
        "joi_port=8000;skycua_port=8000".to_owned(),
        "fermion_port=8000;skycua_port=8000".to_owned(),
        format!("model=sky={repo},device=cpu;skycua_port=8000"),
    ] {
        assert!(Api::new(ServerOptions::from_pairs(&options).unwrap()).is_err());
    }
    let a = api("api_key=boot;skycua_port=8000;auto_models=0");
    assert_eq!(a.skycua(repo), Some(8000));
    a.add_model(super::ModelSpec::parse(&format!("another={repo}")).unwrap()).unwrap();
    assert_eq!(a.skycua("another"), None);
    let path = "/v1/cua/act";
    let args = json!({"model":"another","skycua_port":8000,"task":"Open","image":"abc"});
    assert_eq!(call(&a, "POST", path, &args.to_string(), Some("boot")).0, 400);
    let bad = json!({"model":repo,"task":"Open","image":"https://example.invalid/1.png"});
    assert_eq!(call(&a, "POST", path, &bad.to_string(), Some("boot")).0, 400);
    assert_eq!(call(&a, "POST", "/v1/chat/completions", &chat(repo), Some("boot")).0, 400);
    assert_eq!(call(&a, "GET", path, "", Some("boot")).0, 405);
    assert_eq!(call(&a, "POST", path, "{}", Some("boot")).0, 400);
}

#[test]
fn skycua_user_can_propose_with_a_signed_upload_over_a_peer() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let worker = api(&format!(
        "listen=127.0.0.1:0;api_key=peer;web=1;model=sky={};skycua_port={port};preload=1;download=1",
        crate::skycua::REPO
    ));
    let local = make(&worker, "local", "user", Some("peer"));
    let (_, web) = call(&worker, "GET", "/api/web/status", "", Some(&local));
    assert_eq!(web["models"][0]["kind"], "computer-use", "{web}");
    assert!(web["models"][0].get("source").is_none());
    let service = super::http::start(worker).unwrap();
    let gateway = api(&format!("peer={},key=peer;api_key=boot;auto_models=0", service.addr()));
    gateway.refresh_peers();
    let user = make(&gateway, "caller", "user", Some("boot"));
    let key = Some(user.as_str());
    let (_, list) = call(&gateway, "GET", "/v1/models", "", key);
    let row = &list["data"][0];
    assert_eq!(row["id"], "sky", "{list}");
    assert_eq!(row["capabilities"], json!(["image-input", "computer-use"]));
    assert_eq!(row["runtime"], "skycua");
    assert_eq!(row["loaded"], false);
    assert!(!gateway.peers.has_downloaded("sky"));
    let tool = |name: &str, args: &Value| {
        let body = json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":name,"arguments":args}});
        let (status, mut reply) = call(&gateway, "POST", "/mcp", &body.to_string(), key);
        assert_eq!(status, 200, "{reply}");
        assert!(reply["result"]["isError"] != true && reply["error"].is_null(), "{reply}");
        reply["result"]["structuredContent"].take()
    };
    let models = tool("oxinfer_models", &json!({"action":"oxinfer_cua_act","capability":"computer-use"}));
    assert_eq!(models["models"][0]["id"], "sky", "{models}");
    let png = crate::png::encode_rgb(2, 1, &[255, 0, 0, 0, 0, 255]);
    let (status, file) = call(&gateway, "POST", "/v1/files", r#"{"content_type":"image/png"}"#, key);
    assert_eq!(status, 200, "{file}");
    let put = ApiRequest::new("PUT", file["upload_url"].as_str().unwrap(), None, png.clone());
    assert_eq!(gateway.handle(&put).collect().status, 200);
    let path = "/v1/cua/act";
    let mut body = json!({"model":"sky","task":"Point at red","image":file["file_id"]});
    assert_eq!(call(&gateway, "POST", path, &body.to_string(), Some("invalid")).0, 401);
    assert_eq!(call(&gateway, "POST", path, &body.to_string(), Some("boot")).0, 404);
    let service_thread = std::thread::spawn(move || {
        for step in 0..2 {
            let (mut socket, _) = listener.accept().unwrap();
            socket.set_read_timeout(Some(std::time::Duration::from_secs(10))).unwrap();
            let mut input = BufReader::new(&socket);
            let mut headers = String::new();
            while !headers.ends_with("\r\n\r\n") {
                assert!(input.read_line(&mut headers).unwrap() > 0);
            }
            assert!(headers.starts_with("POST /v1/cua/act HTTP/1.1\r\n"));
            assert!(!headers.to_lowercase().contains("authorization"));
            assert!(!headers.to_lowercase().contains("x-oxinfer"));
            let n = headers
                .lines()
                .find_map(|l| l.strip_prefix("Content-Length: "))
                .unwrap()
                .parse()
                .unwrap();
            let mut buf = vec![0; n];
            input.read_exact(&mut buf).unwrap();
            let req: Value = serde_json::from_slice(&buf).unwrap();
            assert!(req.get("model").is_none());
            assert_eq!(req["step"], step);
            assert_eq!(
                req["observation"],
                json!({"encoding":"png","width":2,"height":1,"data":crate::b64::encode(&png)})
            );
            if step == 1 {
                assert_eq!(req["history_frames"][0], req["observation"]);
                assert_eq!(req["history"][0]["plan"]["actions"][0]["point"], json!([0.25, 0.5]));
            }
            let plan = if step == 0 {
                json!({"actions":[{"kind":"click","point":[0.25,0.5]}]})
            } else {
                json!({"actions":[],"terminal":"finished"})
            };
            let out = json!({"version":1,"status":"ok","request_id":req["request_id"],"plan":plan,"route":{"accepted":"fast"},"timing_ms":{"server_total":12.5}}).to_string();
            write!(
                socket,
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{out}",
                out.len()
            )
            .unwrap();
        }
    });
    let (status, first) = call(&gateway, "POST", path, &body.to_string(), key);
    assert_eq!(status, 200, "{first}");
    assert_eq!(first["model"], "sky");
    assert_eq!(first["timing_ms"]["server_total"], 12.5);
    assert!(first["request_id"].as_str().unwrap().starts_with("cua_"));
    body["history"] = json!([{"step":0,"accepted_route":first["route"]["accepted"],"plan":first["plan"]}]);
    body["history_frames"] = json!([file["file_id"]]);
    let second = tool("oxinfer_cua_act", &body);
    assert_eq!(second["plan"]["terminal"], "finished");
    service_thread.join().unwrap();
    service.stop().unwrap();
}

#[test]
fn web_status_reports_the_callers_background_response_access() {
    for mb in [0, 1] {
        let a = api(&format!("web=1;api_key=boot;response_store_mb={mb}"));
        let user = make(&a, "background", "user", Some("boot"));
        for key in ["boot", &user] {
            let (status, body) = call(&a, "GET", "/api/web/status", "", Some(key));
            assert_eq!(status, 200);
            assert_eq!(body["response_storage"], mb > 0);
            assert_eq!(body["job_callbacks"], a.callbacks.policy());
        }
        let (_, info) = call(&a, "GET", "/api/web/info", "", None);
        assert!(info.get("response_storage").is_none());
        assert!(info.get("job_callbacks").is_none());
    }
}
