//! OpenAI and Anthropic APIs over real HTTP on a random port. Tests run offline with
//! tiny generated models by default. Tests that need natural-language replies use
//! `Qwen/Qwen3-0.6B` and `BAAI/bge-small-en-v1.5` (override with `OXINFER_E2E_CHAT` /
//! `OXINFER_E2E_EMBED`). Those and the full speech models are opt-in:
//!
//! ```text
//! cargo test --release --test server -- --include-ignored --nocapture
//! ```
//! `OXINFER_E2E_OPTS` (`,draft=...`, `,lookup=1`) adds model options to the constrained-decoding
//! test, to run it through speculative decoding.
//! `tools/openai_check.py` checks every endpoint with the official `openai` Python client.

#![cfg(feature = "server")]

mod isolate;

use oxinfer::server::{Api, ServerOptions, http};
use serde_json::{Value, json};
use std::io::{Read, Write};
use std::net::SocketAddr;

/// One HTTP/1.1 request; returns the status and the (de-chunked) body.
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
        let n = usize::from_str_radix(size.trim(), 16).unwrap();
        if n == 0 {
            break;
        }
        out.push_str(&after[..n]);
        rest = &after[n + 2..];
    }
    (status, out)
}

/// Options from `key=value` pairs, without the API keys stored on this machine
/// (`~/.cache/oxinfer/keys`, the default outside the library's own tests): with some there, a
/// server is not the keyless one most tests expect. A `keys_dir` in `opts` still wins.
fn options(opts: &str) -> anyhow::Result<ServerOptions> {
    ServerOptions::from_pairs(&format!("keys_dir=none; prompt_cache=none; {opts}"))
}

#[test]
fn default_prompt_cache() {
    let mut opts = ServerOptions::from_pairs("").unwrap();
    assert_eq!(opts.prompt_cache, Some(oxinfer::snapshot::default_dir()));
    let [cache, _] = isolate::checked_dirs();
    assert_eq!(opts.prompt_cache, Some(cache));
    opts.set("prompt_cache", "none").unwrap();
    assert!(opts.prompt_cache.is_none());
    opts.set("prompt_cache", "auto").unwrap();
    assert_eq!(opts.prompt_cache, ServerOptions::default().prompt_cache);
}

// Keep generated fixtures on device=cpu. The backend is process-wide, and an auto
// load winning the race on a GPU host would break every subsequent explicit CPU load.
fn serve(opts: &str) -> http::Running {
    let mut o = options(opts).unwrap();
    o.set("listen", "127.0.0.1:0").unwrap();
    o.set("log", "0").unwrap();
    http::start(Api::new(o).unwrap()).unwrap()
}

#[test]
fn tokenize_uses_chat_templates_and_preserves_raw_token_ids() {
    let dir = oxinfer::testdir::path("server-tokenize");
    oxinfer::qwen::tiny::write(&dir, false, false).unwrap();
    let s = serve(&format!("model=m={},device=cpu,max_context=4096", dir.display()));
    let post = |path: &str, mut v: Value, expect| {
        v["model"] = json!("m");
        let (status, response) = request(s.addr(), "POST", path, &v.to_string());
        assert_eq!(status, expect, "{path}: {response}");
        serde_json::from_str::<Value>(&response).unwrap()
    };
    let text = "Hello, café! 東京\n";
    let tok = oxinfer::engine::load_tokenizer(&dir).unwrap();
    let expected = tok.encode(text, false).unwrap();
    let raw = post("/tokenize", json!({"prompt":text,"return_token_strs":true}), 200);
    assert_eq!(raw["count"], expected.len());
    assert_eq!(raw["tokens"], json!(expected.get_ids()));
    assert_eq!(raw["token_strs"].as_array().unwrap().len(), expected.len());
    assert_eq!(
        post("/detokenize", json!({"tokens":raw["tokens"]}), 200)["prompt"],
        tok.decode(expected.get_ids(), false).unwrap()
    );
    assert_eq!(
        post("/v1/tokenize", json!({"content":"","add_special":false}), 200)["tokens"],
        json!([])
    );
    assert_eq!(post("/v1/detokenize", json!({"tokens":[]}), 200)["content"], "");
    let chat = json!({
        "messages":[{"role":"system","content":"be brief"},{"role":"user","content":text}],
        "tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{}}}}],
        "enable_thinking":false,"max_tokens":1,"temperature":0
    });
    let prompt = post("/v1/tokenize", chat.clone(), 200);
    let mut short = chat.clone();
    short["count_only"] = json!(true);
    let counts = post("/v1/tokenize", short, 200);
    assert_eq!(counts, json!({"count":prompt["count"],"max_model_len":prompt["max_model_len"]}));
    assert_eq!(
        post("/tokenize", json!({"prompt":text,"count_only":true}), 200)["count"],
        raw["count"]
    );
    let reply = post("/v1/chat/completions", chat, 200);
    assert_eq!(prompt["count"], reply["usage"]["prompt_tokens"]);
    assert_eq!(prompt["count"], prompt["tokens"].as_array().unwrap().len());
    assert!(prompt["count"].as_u64().unwrap() > raw["count"].as_u64().unwrap());
    for bad in [
        json!({}),
        json!({"prompt":1}),
        json!({"messages":[]}),
        json!({"prompt":"hi","content":"other"}),
        json!({"prompt":"hi","return_token_strs":1}),
        json!({"prompt":"hi","count_only":"false"}),
        json!({"prompt":"hi","count_only":true,"return_token_strs":true}),
        json!({"prompt":"hi","add_special":true,"parse_special":false}),
        json!({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"file:///does-not-exist"}}]}]}),
    ] {
        post("/v1/tokenize", bad, 400);
    }
    for tokens in [json!([1.5]), json!([-1]), json!([4294967296u64]), json!([u32::MAX]), json!("x")] {
        post("/v1/detokenize", json!({"tokens":tokens}), 400);
    }
}

#[test]
fn prometheus_metrics_do_not_load_models_or_expose_sources() {
    let s = serve("model=m=/nonexistent/private_model_path; api_key=k; local_admin=0");
    let a = s.addr();
    let key = ["Host: localhost", "Authorization: Bearer k"];
    for path in ["/metrics", "/v1/metrics"] {
        assert_eq!(request_with(a, "GET", path, &["Host: localhost"], "").0, 401);
        assert_eq!(request_with(a, "POST", path, &key, "").0, 405);
        let (status, body) = request_with(a, "GET", path, &key, "");
        assert_eq!(status, 200, "{body}");
        assert!(body.contains("oxinfer_model_loaded{model=\"m\"} 0\n"), "{body}");
        assert!(body.contains("oxinfer_generated_tokens_total 0\n"), "{body}");
        assert!(body.contains("oxinfer_requests_total 0\n"), "{body}");
        assert!(!body.contains("private_model_path"), "{body}");
    }
    s.stop().unwrap();
    let o = options("listen=0.0.0.0:0; local_admin=0").unwrap();
    let api = Api::new(o).unwrap();
    let req = oxinfer::server::ApiRequest::new("GET", "/metrics", None, vec![]);
    assert_eq!(api.handle(&req).collect().status, 403);
}

#[test]
fn routing_and_errors() {
    let s = serve("model=m=/nonexistent/model; api_key=k; local_admin=0");
    let (st, body) = request(s.addr(), "GET", "/v1/models", "");
    assert_eq!(st, 401, "{body}");
    let s2 = serve("model=m=/nonexistent/model");
    let (st, body) = request(s2.addr(), "GET", "/v1/models", "");
    assert_eq!(st, 200);
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["data"][0]["id"], "m");
    let chat = json!({"model": "x", "messages": [{"role": "user", "content": "hi"}]}).to_string();
    let (st, body) = request(s2.addr(), "POST", "/v1/chat/completions", &chat);
    assert_eq!(st, 404);
    assert_eq!(serde_json::from_str::<Value>(&body).unwrap()["error"]["code"], "model_not_found");
    let chat = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]}).to_string();
    let (st, body) = request(s2.addr(), "POST", "/v1/chat/completions", &chat);
    assert_eq!(st, 500, "{body}");
    let (st, _) = request(s2.addr(), "DELETE", "/v1/embeddings", "");
    assert_eq!(st, 405);
    // A schema outside the supported subset is refused before anything runs.
    let schema = json!({"type": "object", "properties": {"n": {"type": "integer", "multipleOf": 2}}});
    let chat = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}],
        "response_format": {"type": "json_schema", "json_schema": {"name": "n", "strict": true, "schema": schema}}})
    .to_string();
    let (st, body) = request(s2.addr(), "POST", "/v1/chat/completions", &chat);
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!((st, &v["error"]["param"]), (400, &json!("response_format")), "{body}");
    assert!(
        v["error"]["message"].as_str().unwrap().contains("\"multipleOf\" is not supported"),
        "{body}"
    );
    let chat = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}], "top_logprobs": 2}).to_string();
    let (st, _) = request(s2.addr(), "POST", "/v1/chat/completions", &chat);
    assert_eq!(st, 400);
    s.stop().unwrap();
    s2.stop().unwrap();
}

/// One HTTP/1.1 request with its own header lines (`Host` included); the status and the body.
fn request_with(addr: SocketAddr, method: &str, path: &str, headers: &[&str], body: &str) -> (u16, String) {
    let mut s = std::net::TcpStream::connect(addr).unwrap();
    let mut head = format!("{method} {path} HTTP/1.1\r\n");
    for h in headers {
        head.push_str(h);
        head.push_str("\r\n");
    }
    write!(s, "{head}Content-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).unwrap();
    let text = String::from_utf8_lossy(&raw).into_owned();
    let (head, rest) = text.split_once("\r\n\r\n").unwrap();
    (head.split(' ').nth(1).unwrap().parse().unwrap(), rest.to_string())
}

/// A POST of a binary body (`content_type`).
#[cfg(feature = "media")]
fn request_bytes(addr: SocketAddr, path: &str, content_type: &str, body: &[u8]) -> (u16, String) {
    let mut s = std::net::TcpStream::connect(addr).unwrap();
    write!(
        s,
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    )
    .unwrap();
    s.write_all(body).unwrap();
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).unwrap();
    let text = String::from_utf8_lossy(&raw).into_owned();
    let (head, rest) = text.split_once("\r\n\r\n").unwrap();
    (head.split(' ').nth(1).unwrap().parse().unwrap(), rest.to_string())
}

/// A temporary model cache: `org--model` (a configuration and a weight file), `org--gguf` (a
/// GGUF file), and a folder beside the cache that must never be touched.
fn temp_cache(tag: &str) -> (std::path::PathBuf, std::path::PathBuf) {
    let base = oxinfer::testdir::path(&format!("webtest-{tag}"));
    let _ = std::fs::remove_dir_all(&base);
    let cache = base.join("hub");
    let m = cache.join("org--model");
    std::fs::create_dir_all(&m).unwrap();
    std::fs::write(m.join("config.json"), r#"{"model_type": "bert"}"#).unwrap();
    std::fs::write(m.join("model.safetensors"), vec![0u8; 4096]).unwrap();
    std::fs::create_dir_all(cache.join("org--gguf")).unwrap();
    std::fs::write(cache.join("org--gguf/m-Q4_K_M.gguf"), b"GGUF").unwrap();
    let outside = base.join("outside");
    std::fs::create_dir_all(&outside).unwrap();
    std::fs::write(outside.join("keep.bin"), b"precious").unwrap();
    (cache, outside)
}

#[test]
fn web_gui_and_management_api() {
    let (cache, outside) = temp_cache("api");
    let s = serve(&format!("web=1; cache_dir={}", cache.display()));
    let a = s.addr();
    let local = ["Host: localhost", "Content-Type: application/json"];
    // The GUI (when this build embeds it) and the info endpoint need nothing.
    if oxinfer::server::web::has_gui() {
        let (st, body) = request_with(a, "GET", "/", &["Host: localhost"], "");
        assert_eq!(st, 200);
        assert!(body.contains("<div id=\"app\">"), "{body}");
    }
    // The catalog's presets, for the Image page and the catalog (none downloaded in this cache).
    let (st, body) = request_with(a, "GET", "/api/web/presets", &local, "");
    assert_eq!(st, 200, "{body}");
    let presets: Value = serde_json::from_str(&body).unwrap();
    let dmd2 = presets["data"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["id"] == "kromoss-dmd2")
        .expect("kromoss-dmd2");
    assert_eq!(
        (dmd2["base"].as_str(), dmd2["base_cached"].as_bool(), dmd2["listed"].as_bool()),
        (Some("lodestones/Kromoss"), Some(false), Some(false))
    );
    let avatars = presets["data"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|p| p["pipeline"] == "longcat-avatar")
        .count();
    assert_eq!(avatars, if cfg!(feature = "media") { 2 } else { 0 });
    let (st, body) = request_with(a, "GET", "/api/web/info", &local, "");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(
        (st, &v["oxinfer"], &v["auth_required"], &v["admin"]),
        (200, &json!(true), &json!(false), &json!(true))
    );
    // The catalog: the tested models, with their kinds and what fits.
    let (st, body) = request_with(a, "GET", "/api/web/catalog", &local, "");
    assert_eq!(st, 200);
    let v: Value = serde_json::from_str(&body).unwrap();
    let models = v["models"].as_array().unwrap();
    assert!(models.len() > 20);
    assert!(models.iter().any(|m| m["kind"] == "chat" && m["server_kind"] == "chat"));
    assert!(
        models
            .iter()
            .any(|m| m["kind"] == "speech-to-text" && m["server_kind"] == "transcription")
    );
    assert!(
        models.iter().all(|m| m["cached"] == false),
        "nothing of the catalog is in this cache"
    );
    let atomic = models.iter().find(|m| m["model"] == oxinfer::magi2::W3A8_REPO).unwrap();
    assert_eq!(atomic["servable"], false);
    assert!(atomic["server_kind"].is_null());
    assert_eq!(atomic["variants"][0]["runs_on"], "catalog-only");
    // Which accelerator each variant uses, and the machine's accelerators.
    assert!(models.iter().all(|m| {
        m["accelerator"].is_string()
            && m["variants"]
                .as_array()
                .unwrap()
                .iter()
                .all(|v| v["accelerator"].is_string() && v["accel"]["decode"].is_string())
    }));
    assert_eq!(v["hardware"]["accelerators"][0]["backend"], "cpu");
    // Each model belongs to one family, which can have multiple packagings.
    let mut picks = std::collections::HashMap::new();
    for m in models {
        assert!(
            m["family"].is_string() && m["family_name"].is_string() && m["packaging"].is_string(),
            "{m}"
        );
        *picks.entry(m["family"].as_str().unwrap()).or_insert(0) += usize::from(m["family_pick"] == true);
    }
    assert!(picks.len() < models.len());
    // Only native families get a recommendation.
    assert_eq!(picks.remove("neutrino-2"), Some(0));
    assert_eq!(picks.remove("joi-c1-avatar"), Some(0));
    assert_eq!(picks.remove("groovamusic"), Some(0));
    assert_eq!(picks.remove("skycua-27b"), Some(0));
    assert!(picks.values().all(|&n| n == 1), "{picks:?}");
    // The status lists them too: the CPU first, then the GPUs (or a line saying there is none).
    let (st, body) = request_with(a, "GET", "/api/web/status", &local, "");
    assert_eq!(st, 200);
    let v: Value = serde_json::from_str(&body).unwrap();
    let acc = v["accelerators"].as_array().unwrap();
    assert_eq!((&acc[0]["backend"], &acc[0]["used"]), (&json!("cpu"), &json!(true)));
    assert!(acc.len() >= 2 && acc.iter().all(|x| x["status"].is_string() && x["prefill"].is_boolean()));
    // The cache: both folders, sizes, kinds and the specs that load them.
    let (st, body) = request_with(a, "GET", "/api/web/cache", &local, "");
    assert_eq!(st, 200, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    let entries = v["entries"].as_array().unwrap();
    assert_eq!(entries.len(), 2, "{body}");
    let m = entries.iter().find(|e| e["name"] == "org--model").unwrap();
    assert_eq!(
        (&m["repo"], &m["bytes"], &m["loaded"]),
        (&json!("org/model"), &json!(4096 + 22), &json!(false))
    );
    let g = entries.iter().find(|e| e["name"] == "org--gguf").unwrap();
    assert_eq!(g["specs"], json!(["org/gguf:Q4_K_M"]));
    let (st, body) = request_with(a, "GET", "/api/web/disk", &local, "");
    assert_eq!(st, 200, "{body}");
    // Deletion: names that leave the cache are refused, and nothing outside is touched.
    for bad in ["../outside", "..", "/", "org--model/config.json", "a/b/c", ".hidden"] {
        let (st, body) = request_with(a, "POST", "/api/web/cache/delete", &local, &json!({"name": bad}).to_string());
        assert!(st == 400 || st == 404, "{bad:?}: {st} {body}");
    }
    let (st, _) = request_with(
        a,
        "POST",
        "/api/web/cache/delete",
        &local,
        &json!({"name": "org--missing"}).to_string(),
    );
    assert_eq!(st, 404);
    assert!(outside.join("keep.bin").exists() && cache.join("org--model").exists());
    // Cross-site requests: another origin, no JSON content type, a rebinding Host.
    let del = json!({"name": "org/model"}).to_string();
    let (st, _) = request_with(
        a,
        "POST",
        "/api/web/cache/delete",
        &["Host: localhost", "Content-Type: application/json", "Origin: http://evil.example"],
        &del,
    );
    assert_eq!(st, 403);
    let (st, _) = request_with(
        a,
        "POST",
        "/api/web/cache/delete",
        &["Host: localhost", "Content-Type: text/plain"],
        &del,
    );
    assert_eq!(st, 415);
    let (st, _) = request_with(
        a,
        "POST",
        "/api/web/cache/delete",
        &["Host: evil.example", "Content-Type: application/json"],
        &del,
    );
    assert_eq!(st, 403);
    assert!(cache.join("org--model").exists());
    // The page's own origin may.
    let own = "Origin: http://localhost";
    let (st, body) = request_with(
        a,
        "POST",
        "/api/web/cache/delete",
        &["Host: localhost", "Content-Type: application/json", own],
        &del,
    );
    assert_eq!(st, 200, "{body}");
    assert_eq!(serde_json::from_str::<Value>(&body).unwrap()["freed"], json!(4096 + 22));
    assert!(!cache.join("org--model").exists() && cache.join("org--gguf").exists() && outside.join("keep.bin").exists());
    // A model added from the GUI joins /v1/models; a load of a missing path fails, reported.
    let load = json!({"model": "/nonexistent/oxinfer-model", "id": "x"}).to_string();
    let (st, body) = request_with(a, "POST", "/api/web/models/load", &local, &load);
    assert_eq!(st, 200, "{body}");
    let (_, body) = request_with(a, "GET", "/v1/models", &local, "");
    assert_eq!(serde_json::from_str::<Value>(&body).unwrap()["data"][0]["id"], "x");
    let mut state = Value::Null;
    for _ in 0..100 {
        let (_, body) = request_with(a, "GET", "/api/web/models", &local, "");
        state = serde_json::from_str::<Value>(&body).unwrap()["data"][0].clone();
        if state["state"] == "error" {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    assert_eq!(state["state"], "error", "{state}");
    // Downloads of a local path, and unknown jobs.
    let (st, _) = request_with(
        a,
        "POST",
        "/api/web/downloads",
        &local,
        &json!({"model": outside.display().to_string()}).to_string(),
    );
    assert_eq!(st, 400);
    let (st, _) = request_with(a, "GET", "/api/web/downloads/nope", &local, "");
    assert_eq!(st, 404);
    let (st, _) = request_with(a, "GET", "/api/web/nothing", &local, "");
    assert_eq!(st, 404);
    s.stop().unwrap();
    std::fs::remove_dir_all(cache.parent().unwrap()).ok();
}

#[test]
fn web_auth_and_read_only() {
    let (cache, _) = temp_cache("auth");
    let s = serve(&format!("web=1; api_key=k; local_admin=0; cache_dir={}", cache.display()));
    let a = s.addr();
    let (st, body) = request_with(a, "GET", "/api/web/info", &["Host: 127.0.0.1"], "");
    assert_eq!(st, 200);
    assert_eq!(serde_json::from_str::<Value>(&body).unwrap()["auth_required"], true);
    for p in [
        "/api/web/status",
        "/api/web/catalog",
        "/api/web/cache",
        "/api/web/models",
        "/v1/models",
    ] {
        let (st, _) = request_with(a, "GET", p, &["Host: 127.0.0.1"], "");
        assert_eq!(st, 401, "{p}");
        let (st, _) = request_with(a, "GET", p, &["Host: 127.0.0.1", "Authorization: Bearer k"], "");
        assert_eq!(st, 200, "{p}");
    }
    let (st, _) = request_with(
        a,
        "POST",
        "/api/web/cache/delete",
        &["Host: 127.0.0.1", "Content-Type: application/json"],
        r#"{"name": "org--gguf"}"#,
    );
    assert_eq!(st, 401);
    assert!(cache.join("org--gguf").exists());
    if oxinfer::server::web::has_gui() {
        let (st, _) = request_with(a, "GET", "/", &["Host: 127.0.0.1"], "");
        assert_eq!(st, 200, "the page itself needs no key (it asks for it)");
    }
    s.stop().unwrap();
    // Without the web option nothing of it is served.
    let s = serve("model=m=/nonexistent/model");
    let (st, _) = request_with(s.addr(), "GET", "/api/web/info", &["Host: localhost"], "");
    assert_eq!(st, 404);
    s.stop().unwrap();
    // A non-loopback listener without a key: the management API reads, but changes nothing
    // (through the API itself: no socket is bound).
    let mut o = options(&format!("web=1; log=0; listen=0.0.0.0:0; cache_dir={}", cache.display())).unwrap();
    o.set("workers", "2").unwrap();
    let api = Api::new(o).unwrap();
    assert!(api.web_read_only());
    let mut req = oxinfer::server::ApiRequest::new("GET", "/api/web/cache", None, vec![]);
    assert_eq!(api.handle(&req).collect().status, 200);
    req = oxinfer::server::ApiRequest::post_json("/api/web/cache/delete", r#"{"name": "org--gguf"}"#);
    let r = api.handle(&req).collect();
    assert_eq!(r.status, 403);
    assert_eq!(serde_json::from_slice::<Value>(&r.body).unwrap()["error"]["code"], "read_only");
    req = oxinfer::server::ApiRequest::post_json("/api/web/downloads", r#"{"model": "org/x"}"#);
    assert_eq!(api.handle(&req).collect().status, 403);
    assert!(cache.join("org--gguf").exists());
    std::fs::remove_dir_all(cache.parent().unwrap()).ok();
}

/// A release feed (GitHub's release JSON) at `dir/name`: version `tag`, with an archive for this
/// platform at `asset_url` when given.
#[cfg(feature = "update")]
fn release_feed(dir: &std::path::Path, name: &str, tag: &str, asset_url: Option<&str>) -> String {
    let assets: Vec<Value> = match (asset_url, oxinfer::update::platform_suffix()) {
        (Some(u), Some(s)) => vec![json!({"name": format!("oxinfer-{tag}-{s}.tar.gz"), "browser_download_url": u, "size": 1000})],
        _ => vec![],
    };
    let path = dir.join(name);
    let v = json!({"tag_name": tag, "html_url": format!("https://github.com/KarpelesLab/oxinfer/releases/tag/{tag}"), "assets": assets});
    std::fs::write(&path, v.to_string()).unwrap();
    path.display().to_string()
}

/// `GET /api/web/update` of `api` until its check (or its update job) is done.
#[cfg(feature = "update")]
fn update_state(api: &std::sync::Arc<Api>, job: bool) -> Value {
    let req = oxinfer::server::ApiRequest::new("GET", "/api/web/update", None, vec![]);
    for _ in 0..200 {
        let r = api.handle(&req).collect();
        assert_eq!(r.status, 200);
        let v: Value = serde_json::from_slice(&r.body).unwrap();
        let running = if job {
            ["checking", "downloading", "restarting"].contains(&v["job"]["state"].as_str().unwrap_or(""))
        } else {
            v["checking"] == true
        };
        if !running {
            return v;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    panic!("the update check did not end");
}

#[test]
#[cfg(feature = "update")]
fn web_update_check_and_update() {
    let (cache, _) = temp_cache("update");
    let dir = cache.parent().unwrap().to_path_buf();
    // Nothing listens on port 9: the download fails, so the test binary is never replaced.
    let newer = release_feed(&dir, "newer.json", "v999.0.0", Some("http://127.0.0.1:9/oxinfer.tar.gz"));
    let older = release_feed(&dir, "older.json", "v0.0.1", None);
    let api_with = |extra: &str| {
        let o = options(&format!("web=1; log=0; cache_dir={}; {extra}", cache.display())).unwrap();
        Api::new(o).unwrap()
    };
    let post = || oxinfer::server::ApiRequest::post_json("/api/web/update", "{}");
    let error = |r: &oxinfer::server::ApiResponse| serde_json::from_slice::<Value>(&r.body).unwrap()["error"].clone();

    // Over HTTP: the first answer is "checking", then the release from the feed.
    let s = serve(&format!("web=1; cache_dir={}; update_feed={newer}", cache.display()));
    let local = ["Host: localhost", "Content-Type: application/json"];
    let (st, body) = request_with(s.addr(), "GET", "/api/web/update", &local, "");
    assert_eq!(st, 200);
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["current"], env!("CARGO_PKG_VERSION"));
    assert!(v["state"] == "checking" || v["state"] == "available", "{v}");
    let mut v = v;
    for _ in 0..200 {
        if v["state"] != "checking" {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
        v = serde_json::from_str(&request_with(s.addr(), "GET", "/api/web/update", &local, "").1).unwrap();
    }
    assert_eq!(v["state"], "available", "{v}");
    assert_eq!((v["latest"].as_str(), v["newer"].as_bool()), (Some("999.0.0"), Some(true)));
    assert_eq!(v["url"], "https://github.com/KarpelesLab/oxinfer/releases/tag/v999.0.0");
    assert!(v["checked"].as_u64().is_some());
    // Not the oxinfer program (a library user, as here): the GUI shows the command instead.
    assert_eq!(v["can_update"], false);
    assert!(v["why_not"].as_str().unwrap().contains("another program"), "{v}");
    assert_eq!(v["command"], "oxinfer --update");
    let (st, body) = request_with(s.addr(), "POST", "/api/web/update", &local, "{}");
    assert_eq!(st, 409, "{body}");
    assert!(body.contains("cannot_update"), "{body}");
    s.stop().unwrap();

    // Not newer.
    let api = api_with(&format!("update_feed={older}"));
    let v = update_state(&api, false);
    assert_eq!(
        (v["state"].as_str(), v["newer"].as_bool(), v["latest"].as_str()),
        (Some("up_to_date"), Some(false), Some("0.0.1")),
        "{v}"
    );
    assert!(v["why_not"].is_null() && v["can_update"] == false, "{v}");
    // A failed check.
    let api = api_with(&format!("update_feed={}", dir.join("missing.json").display()));
    let v = update_state(&api, false);
    assert_eq!(v["state"], "error", "{v}");
    assert!(v["error"].as_str().unwrap().contains("release feed"), "{v}");
    assert!(v["latest"].is_null());

    // Turned off: no check (the feed would fail) and no update.
    let api = api_with(&format!("update_check=0; update_feed={}", dir.join("missing.json").display()));
    let v = update_state(&api, false);
    assert_eq!(
        (v["enabled"].as_bool(), v["state"].as_str()),
        (Some(false), Some("disabled")),
        "{v}"
    );
    assert!(v["error"].is_null() && v["latest"].is_null());
    oxinfer::server::web::allow_self_update(&api, None);
    let r = api.handle(&post()).collect();
    assert_eq!((r.status, error(&r)["code"].as_str()), (403, Some("update_check_off")));

    // Read-only (a non-loopback address without a key): refused, whatever the program.
    let api = api_with(&format!("listen=0.0.0.0:0; update_feed={newer}"));
    oxinfer::server::web::allow_self_update(&api, None);
    let v = update_state(&api, false);
    assert_eq!(v["can_update"], false);
    assert!(v["why_not"].as_str().unwrap().contains("read-only"), "{v}");
    let r = api.handle(&post()).collect();
    assert_eq!((r.status, error(&r)["code"].as_str()), (403, Some("read_only")));

    // The oxinfer program (allowed, no restart hook): the update job runs and fails to download.
    let api = api_with(&format!("update_feed={newer}"));
    oxinfer::server::web::allow_self_update(&api, None);
    let v = update_state(&api, false);
    assert_eq!(v["can_update"], oxinfer::update::platform_suffix().is_some(), "{v}");
    let r = api.handle(&post()).collect();
    assert_eq!(r.status, 200);
    let job: Value = serde_json::from_slice(&r.body).unwrap();
    assert!(
        ["checking", "downloading", "error"].contains(&job["state"].as_str().unwrap()),
        "{job}"
    );
    let v = update_state(&api, true);
    assert_eq!(v["job"]["state"], "error", "{v}");
    let exe = std::env::current_exe().unwrap();
    assert!(exe.is_file(), "the test binary is still there");
    // Not newer: the job says so, nothing is downloaded.
    let api = api_with(&format!("update_feed={older}"));
    oxinfer::server::web::allow_self_update(&api, None);
    assert_eq!(api.handle(&post()).collect().status, 200);
    let v = update_state(&api, true);
    assert_eq!(v["job"]["state"], "up_to_date", "{v}");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn anthropic_messages_routing_and_errors() {
    let s = serve("model=m=/nonexistent/model; api_key=k; local_admin=0");
    let a = s.addr();
    let msg = json!({"model": "m", "max_tokens": 10, "messages": [{"role": "user", "content": "hi"}]}).to_string();
    // Anthropic's clients send the key as x-api-key (or as a bearer token).
    let (st, body) = request_with(
        a,
        "POST",
        "/v1/messages",
        &["Host: localhost", "Content-Type: application/json"],
        &msg,
    );
    assert_eq!(st, 401, "{body}");
    // In Anthropic's error shape, as every error of these endpoints.
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(
        (&v["type"], &v["error"]["type"]),
        (&json!("error"), &json!("authentication_error")),
        "{body}"
    );
    let ok_key = [
        "Host: localhost",
        "Content-Type: application/json",
        "x-api-key: k",
        "anthropic-version: 2023-06-01",
    ];
    let (st, body) = request_with(a, "POST", "/v1/messages?beta=true", &ok_key, &msg);
    // The model's files are missing: a load failure, in Anthropic's error shape.
    assert_eq!(st, 500, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!((&v["type"], &v["error"]["type"]), (&json!("error"), &json!("api_error")), "{body}");
    let other = json!({"model": "x", "max_tokens": 10, "messages": [{"role": "user", "content": "hi"}]}).to_string();
    let (st, body) = request_with(a, "POST", "/v1/messages", &ok_key, &other);
    assert_eq!(st, 404);
    assert_eq!(serde_json::from_str::<Value>(&body).unwrap()["error"]["type"], "not_found_error");
    let no_max = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]}).to_string();
    let mut null_max = json_of(&no_max);
    null_max["max_tokens"] = Value::Null;
    let (st, body) = request_with(a, "POST", "/v1/messages", &ok_key, &null_max.to_string());
    assert_eq!(st, 400, "{body}");
    let (st, body) = request_with(a, "POST", "/v1/messages", &ok_key, &no_max);
    assert_eq!(st, 400);
    assert_eq!(
        serde_json::from_str::<Value>(&body).unwrap()["error"]["type"],
        "invalid_request_error"
    );
    let (st, _) = request_with(a, "GET", "/v1/messages", &ok_key, "");
    assert_eq!(st, 405);
    let (st, body) = request_with(a, "POST", "/v1/messages/count_tokens", &ok_key, &other);
    assert_eq!(st, 404, "{body}");
    let (st, body) = request_with(a, "POST", "/v1/messages", &ok_key, "{not json");
    assert_eq!(st, 400, "{body}");
    assert_eq!(serde_json::from_str::<Value>(&body).unwrap()["type"], "error", "{body}");
    // What Claude Code sends besides the conversation: beta headers, cache-control marks,
    // metadata, thinking blocks of earlier turns (signed by another server here, or redacted),
    // interleaved with tool calls and results. All accepted: the request gets as far as the load.
    let claude_code = json!({
        "model": "m", "max_tokens": 10, "stream": true, "metadata": {"user_id": "session"},
        "thinking": {"type": "enabled", "budget_tokens": 4000},
        "system": [{"type": "text", "text": "You are a coding agent.", "cache_control": {"type": "ephemeral"}}],
        "tools": [{"name": "Bash", "description": "Runs a command", "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}},
                   "cache_control": {"type": "ephemeral"}}],
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "List the files", "cache_control": {"type": "ephemeral"}}]},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "I should run ls.", "signature": "AaGVsbG8gd29ybGQgdGhpcyBpcyBub3QgYSBzaWduYXR1cmU="},
                {"type": "redacted_thinking", "data": "EmwKAhgBEgy3va3pzix"},
                {"type": "tool_use", "id": "toolu_01", "name": "Bash", "input": {"command": "ls"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_01", "content": "a.txt", "cache_control": {"type": "ephemeral"}}]}
        ]
    })
    .to_string();
    let mut beta = ok_key.to_vec();
    beta.push("anthropic-beta: interleaved-thinking-2025-05-14,prompt-caching-2024-07-31,fine-grained-tool-streaming-2025-05-14");
    let (st, body) = request_with(a, "POST", "/v1/messages?beta=true", &beta, &claude_code);
    // Streamed: the stream starts, and the load failure comes as its error event.
    assert_eq!(st, 200, "{body}");
    assert!(body.contains("event: message_start") && body.contains("event: error"), "{body}");
    assert!(sse_events(&body).iter().any(|e| e["error"]["type"] == "api_error"), "{body}");
    s.stop().unwrap();
    // The signing key is a server option.
    let mut o = ServerOptions::default();
    o.set("thinking_key", "secret").unwrap();
    assert_eq!(o.thinking_key.as_deref(), Some("secret"));
    let o = ServerOptions::from_json(&json!({"thinking_key": "k2"})).unwrap();
    assert_eq!(o.thinking_key.as_deref(), Some("k2"));
}

#[test]
#[ignore = "fetches Qwen/Qwen3-0.6B"]
fn anthropic_messages_with_a_model() {
    let model = env("OXINFER_E2E_CHAT", "Qwen/Qwen3-0.6B");
    let s = serve(&format!("model=m={model}"));
    let a = s.addr();
    let h = ["Host: localhost", "Content-Type: application/json"];
    let tools = json!([{"name": "get_weather", "description": "The weather in a city", "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}]);
    let body = json!({"model": "m", "max_tokens": 200, "temperature": 0, "tools": tools, "tool_choice": {"type": "any"},
        "messages": [{"role": "user", "content": "What is the weather in Paris?"}]});
    let (st, out) = request_with(a, "POST", "/v1/messages", &h, &body.to_string());
    assert_eq!(st, 200, "{out}");
    let v: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(v["stop_reason"], "tool_use", "{out}");
    let call = v["content"]
        .as_array()
        .unwrap()
        .iter()
        .find(|b| b["type"] == "tool_use")
        .unwrap()
        .clone();
    assert_eq!(call["name"], "get_weather");
    // The result back, streamed this time.
    let body = json!({"model": "m", "max_tokens": 100, "temperature": 0, "stream": true, "tools": tools,
        "messages": [{"role": "user", "content": "What is the weather in Paris?"},
            {"role": "assistant", "content": [call.clone()]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": call["id"], "content": "Sunny, 21 C"}]}]});
    let (st, out) = request(a, "POST", "/v1/messages", &body.to_string());
    assert_eq!(st, 200);
    for e in [
        "event: message_start",
        "event: content_block_start",
        "event: content_block_delta",
        "event: message_delta",
        "event: message_stop",
    ] {
        assert!(out.contains(e), "{e} missing: {out}");
    }
    let text: String = out
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter_map(|d| serde_json::from_str::<Value>(d).ok())
        .filter_map(|v| v["delta"]["text"].as_str().map(str::to_string))
        .collect();
    assert!(text.to_lowercase().contains("sunny") || text.contains("21"), "{text}");
    let (st, out) = request(
        a,
        "POST",
        "/v1/messages/count_tokens",
        &json!({"model": "m", "messages": [{"role": "user", "content": "Hello there"}]}).to_string(),
    );
    assert_eq!(st, 200, "{out}");
    assert!(serde_json::from_str::<Value>(&out).unwrap()["input_tokens"].as_u64().unwrap() > 2);
    s.stop().unwrap();
}

/// The events of an Anthropic stream, as JSON.
fn sse_events(out: &str) -> Vec<Value> {
    out.lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter_map(|d| serde_json::from_str::<Value>(d).ok())
        .collect()
}

#[test]
#[ignore = "fetches Qwen/Qwen3-0.6B"]
fn anthropic_thinking_signatures() {
    let model = env("OXINFER_E2E_CHAT", "Qwen/Qwen3-0.6B");
    let s = serve(&format!("model=m={model}; thinking_key=shared"));
    let a = s.addr();
    let tools = json!([{"name": "get_weather", "description": "The weather in a city", "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}]);
    let q = json!({"role": "user", "content": "What is the weather in Paris? Use the tool."});
    let body = json!({"model": "m", "max_tokens": 600, "temperature": 0, "tools": tools, "thinking": {"type": "enabled", "budget_tokens": 500},
        "messages": [q]});
    let (st, out) = request(a, "POST", "/v1/messages", &body.to_string());
    assert_eq!(st, 200, "{out}");
    let v: Value = serde_json::from_str(&out).unwrap();
    let content = v["content"].as_array().unwrap().clone();
    let thinking = content.iter().find(|b| b["type"] == "thinking").expect("a thinking block").clone();
    assert!(!thinking["thinking"].as_str().unwrap().is_empty());
    let sig = thinking["signature"].as_str().unwrap().to_string();
    assert!(!sig.is_empty(), "{out}");
    assert_eq!(v["stop_reason"], "tool_use", "{out}");
    let call = content.iter().find(|b| b["type"] == "tool_use").unwrap().clone();

    // Sent back (thinking, then the call) with the tool's result: the tool loop goes on.
    let turn = |thinking: &Value| {
        json!({"model": "m", "max_tokens": 300, "temperature": 0, "tools": tools, "thinking": {"type": "enabled", "budget_tokens": 200},
            "messages": [q, {"role": "assistant", "content": [thinking, call]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": call["id"], "content": "Sunny, 21 C"}]}]})
    };
    let mut tampered = thinking.clone();
    tampered["signature"] = json!(format!("{}x", &sig[..sig.len() - 1]));
    // count_tokens counts the reasoning of the current tool loop when its signature verifies.
    let count = |b: &Value| {
        let (st, out) = request(a, "POST", "/v1/messages/count_tokens", &b.to_string());
        assert_eq!(st, 200, "{out}");
        serde_json::from_str::<Value>(&out).unwrap()["input_tokens"].as_u64().unwrap()
    };
    assert!(count(&turn(&thinking)) > count(&turn(&tampered)));
    // Another server with the same key verifies it too; one with its own random key does not.
    let s2 = serve(&format!("model=m={model}; thinking_key=shared"));
    let (st, out) = request(s2.addr(), "POST", "/v1/messages/count_tokens", &turn(&thinking).to_string());
    assert_eq!(
        (st, serde_json::from_str::<Value>(&out).unwrap()["input_tokens"].as_u64().unwrap()),
        (200, count(&turn(&thinking)))
    );
    s2.stop().unwrap();
    let s3 = serve(&format!("model=m={model}"));
    let (st, out) = request(s3.addr(), "POST", "/v1/messages/count_tokens", &turn(&thinking).to_string());
    assert_eq!(
        (st, serde_json::from_str::<Value>(&out).unwrap()["input_tokens"].as_u64().unwrap()),
        (200, count(&turn(&tampered)))
    );
    s3.stop().unwrap();

    // Streamed: the thinking block ends with a signature_delta that verifies its deltas.
    let mut b = turn(&tampered);
    b["stream"] = json!(true);
    let (st, out) = request(a, "POST", "/v1/messages", &b.to_string());
    assert_eq!(st, 200, "{out}");
    let ev = sse_events(&out);
    let text: String = ev.iter().filter_map(|e| e["delta"]["thinking"].as_str()).collect();
    let sigs: Vec<&str> = ev.iter().filter_map(|e| e["delta"]["signature"].as_str()).collect();
    assert_eq!(sigs.len(), 1, "{out}");
    let i = ev.iter().position(|e| e["delta"]["type"] == "signature_delta").unwrap();
    assert_eq!(ev[i + 1]["type"], "content_block_stop", "the signature closes the block");
    let answer: String = ev.iter().filter_map(|e| e["delta"]["text"].as_str()).collect();
    assert!(answer.to_lowercase().contains("sunny") || answer.contains("21"), "{answer}");
    // That signature verifies: the streamed block counts in a next tool loop's tokens.
    let streamed = json!({"type": "thinking", "thinking": text, "signature": sigs[0]});
    let bad = json!({"type": "thinking", "thinking": text, "signature": sig});
    assert!(count(&turn(&streamed)) > count(&turn(&bad)));
    s.stop().unwrap();
}

fn env(name: &str, default: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| default.to_string())
}

/// A local, byte-tokenized Qwen3 for tests of the server, independent of reply quality.
struct TinyChat(std::path::PathBuf);

impl TinyChat {
    fn new(name: &str) -> Self {
        let dir = oxinfer::testdir::path(&format!("server-{name}"));
        oxinfer::qwen::tiny::write_dense(&dir, false).unwrap();
        Self(dir)
    }

    // Also exercise these tests on a full-sized model when running with a chat override.
    fn source(&self) -> String {
        env("OXINFER_E2E_CHAT", &format!("{},device=cpu", self.0.display()))
    }
}

impl Drop for TinyChat {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.0).ok();
    }
}

/// A repeated prefix releases one token while still holding the next two. Neither those
/// tokens nor the rest of the stop sequence should appear in the log probabilities.
#[test]
fn stop_sequence_logprobs_and_stream_usage() {
    let model = TinyChat::new("stop");
    let s = serve(&format!("model=m={},device=cpu", model.0.display()));
    for (answer, stop, expected) in [("aaab!", "aab", "\"a"), ("aaa", "aab", "\"aaa\""), ("猫猫猫x", "猫猫x", "\"猫")] {
        for stream in [false, true] {
            let req = json!({
                "model": "m", "messages": [{"role": "user", "content": "hi"}],
                "stream": stream, "stream_options": {"include_usage": true}, "temperature": 0,
                "response_format": {"type": "json_schema", "json_schema": {"name": "fixed", "schema": {"const": answer}}},
                "max_tokens": 32, "stop": [stop], "logprobs": true
            });
            let (st, body) = request(s.addr(), "POST", "/v1/chat/completions", &req.to_string());
            assert_eq!(st, 200, "{body}");
            let mut chunks = if stream { sse_events(&body) } else { vec![json_of(&body)] };
            if stream {
                assert!(body.ends_with("data: [DONE]\n\n"), "{body}");
                let usage = chunks.pop().unwrap();
                assert_eq!(usage["choices"], json!([]), "{body}");
                assert!(usage["usage"]["completion_tokens"].as_u64() > Some(0), "{body}");
                assert!(chunks.iter().all(|c| c["usage"].is_null()), "{body}");
            }
            let choices: Vec<_> = chunks.iter().map(|c| &c["choices"][0]).collect();
            assert_eq!(choices.last().unwrap()["finish_reason"], "stop", "{body}");
            let field = if stream { "delta" } else { "message" };
            let text: String = choices.iter().filter_map(|c| c[field]["content"].as_str()).collect();
            assert_eq!(text.trim(), expected, "{body}");
            let tokens: Vec<u8> = choices
                .iter()
                .filter_map(|c| c["logprobs"]["content"].as_array())
                .flatten()
                .flat_map(|l| l["bytes"].as_array().unwrap())
                .map(|b| b.as_u64().unwrap() as u8)
                .collect();
            assert_eq!(tokens, text.as_bytes(), "{body}");
        }
    }
    s.stop().unwrap();
}

#[test]
fn forced_tool_blocks_and_finish_events() {
    let model = TinyChat::new("tool");
    let s = serve(&format!("model=m={},device=cpu", model.0.display()));
    let schema = json!({"type": "object", "properties": {"city": {"const": "Tokyo"}}, "required": ["city"]});
    let mut req = json!({
        "model": "m", "messages": [{"role": "user", "content": "hi"}],
        "temperature": 0, "max_tokens": 160, "stream": true,
        "tools": [{"type": "function", "function": {"name": "weather", "parameters": schema}}],
        "tool_choice": "required"
    });
    let (st, body) = request(s.addr(), "POST", "/v1/chat/completions", &req.to_string());
    assert_eq!(st, 200, "{body}");
    let events = sse_events(&body);
    assert!(body.ends_with("data: [DONE]\n\n"), "{body}");
    assert_eq!(events.last().unwrap()["choices"][0]["finish_reason"], "tool_calls", "{body}");
    let call = &events[events.len() - 2]["choices"][0]["delta"]["tool_calls"][0];
    assert_eq!(call["index"], 0, "{body}");
    assert_eq!(call["function"]["name"], "weather", "{body}");
    assert_eq!(json_of(call["function"]["arguments"].as_str().unwrap()), json!({"city":"Tokyo"}));

    req["tools"] = json!([{"name": "weather", "input_schema": schema}]);
    req["tool_choice"] = json!({"type": "tool", "name": "weather"});
    let (st, body) = request(s.addr(), "POST", "/v1/messages", &req.to_string());
    assert_eq!(st, 200, "{body}");
    let events: Vec<_> = sse_events(&body).into_iter().filter(|e| e["type"] != "ping").collect();
    let kinds: Vec<_> = events.iter().map(|e| e["type"].as_str().unwrap()).collect();
    assert_eq!(
        kinds,
        [
            "message_start",
            "content_block_start",
            "content_block_delta",
            "content_block_stop",
            "message_delta",
            "message_stop"
        ],
        "{body}"
    );
    assert_eq!(events[1]["content_block"]["name"], "weather");
    assert_eq!(events[2]["delta"]["type"], "input_json_delta");
    assert_eq!(
        json_of(events[2]["delta"]["partial_json"].as_str().unwrap()),
        json!({"city":"Tokyo"})
    );
    assert_eq!(events[4]["delta"]["stop_reason"], "tool_use");
    assert!(events[4]["usage"]["output_tokens"].as_u64() > Some(0));
    // `message_start` has the prompt's usage, as the final counts have it (before: zeros).
    let (start, end) = (&events[0]["message"]["usage"], &events[4]["usage"]);
    assert!(start["input_tokens"].as_u64() > Some(0), "{body}");
    assert_eq!(start["input_tokens"], end["input_tokens"], "{body}");
    assert_eq!(start["cache_read_input_tokens"], end["cache_read_input_tokens"], "{body}");
    assert!(!body.contains("[DONE]"));
    s.stop().unwrap();
}

#[test]
#[ignore = "fetches Qwen/Qwen3-0.6B and BAAI/bge-small-en-v1.5"]
fn chat_and_embeddings() {
    let chat = env("OXINFER_E2E_CHAT", "Qwen/Qwen3-0.6B");
    let embed = env("OXINFER_E2E_EMBED", "BAAI/bge-small-en-v1.5");
    let s = serve(&format!("model=chat={chat}; model=embed={embed}"));
    let ask = |messages: Value, extra: Value| {
        let mut req = json!({"model": "chat", "messages": messages, "temperature": 0, "max_tokens": 30});
        for (k, v) in extra.as_object().unwrap() {
            req[k] = v.clone();
        }
        request(s.addr(), "POST", "/v1/chat/completions", &req.to_string())
    };

    // A reply, then the same conversation extended: its prefix comes from the cache.
    let first = json!([{"role": "user", "content": "My name is Ada. Reply with just OK."}]);
    let (st, body) = ask(first.clone(), json!({}));
    assert_eq!(st, 200, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    let reply = v["choices"][0]["message"]["content"].as_str().unwrap().to_string();
    let mut convo = first.as_array().unwrap().clone();
    convo.push(json!({"role": "assistant", "content": reply}));
    convo.push(json!({"role": "user", "content": "What is my name?"}));
    let (_, body) = ask(Value::Array(convo), json!({}));
    let v: Value = serde_json::from_str(&body).unwrap();
    assert!(v["choices"][0]["message"]["content"].as_str().unwrap().contains("Ada"), "{body}");
    assert!(v["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap() > 0, "{body}");

    // Streamed: server-sent events ending with [DONE], the text in the deltas.
    let (st, body) = ask(json!([{"role": "user", "content": "Count from 1 to 5."}]), json!({"stream": true}));
    assert_eq!(st, 200);
    assert!(body.trim_end().ends_with("data: [DONE]"), "{body}");
    let text: String = body
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter_map(|d| serde_json::from_str::<Value>(d).ok())
        .filter_map(|c| c["choices"][0]["delta"]["content"].as_str().map(str::to_string))
        .collect();
    assert!(text.contains('3'), "{text}");

    // A tool call.
    let tools = json!([{"type": "function", "function": {"name": "get_weather", "description": "Current weather of a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]);
    let (_, body) = ask(
        json!([{"role": "user", "content": "What is the weather in Paris?"}]),
        json!({"tools": tools, "max_tokens": 200}),
    );
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["choices"][0]["finish_reason"], "tool_calls", "{body}");
    assert_eq!(v["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "get_weather");

    // Embeddings, and a chat request to an embedding model.
    let req = json!({"model": "embed", "input": ["a cat", "a dog"]}).to_string();
    let (st, body) = request(s.addr(), "POST", "/v1/embeddings", &req);
    assert_eq!(st, 200, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["data"].as_array().unwrap().len(), 2);
    let req = json!({"model": "embed", "messages": [{"role": "user", "content": "hi"}]}).to_string();
    let (st, _) = request(s.addr(), "POST", "/v1/chat/completions", &req);
    assert_eq!(st, 400);
    s.stop().unwrap();
}

/// Whether `v` is a value of `schema` (the keywords the tests use).
fn valid(schema: &Value, v: &Value) -> bool {
    if let Some(e) = schema.get("enum") {
        return e.as_array().unwrap().contains(v);
    }
    if let Some(a) = schema.get("anyOf") {
        return a.as_array().unwrap().iter().any(|s| valid(s, v));
    }
    match schema["type"].as_str().unwrap() {
        "object" => {
            let (Some(o), Some(props)) = (v.as_object(), schema["properties"].as_object()) else {
                return false;
            };
            let required = schema["required"].as_array().unwrap();
            required.iter().all(|k| o.contains_key(k.as_str().unwrap())) && o.iter().all(|(k, x)| props.get(k).is_some_and(|s| valid(s, x)))
        }
        "array" => v.as_array().is_some_and(|a| a.iter().all(|x| valid(&schema["items"], x))),
        "string" => v.is_string(),
        "integer" => v.is_i64() || v.is_u64(),
        "number" => v.is_number(),
        "boolean" => v.is_boolean(),
        "null" => v.is_null(),
        t => panic!("type {t}"),
    }
}

/// Constrained decoding and log probabilities on a real model. `OXINFER_E2E_OPTS` adds model
/// options (`draft=...`, `lookup=1`: the constraint then runs through speculative decoding).
#[test]
#[ignore = "fetches Qwen/Qwen3-0.6B"]
fn structured_outputs_forced_calls_and_logprobs() {
    let chat = env("OXINFER_E2E_CHAT", "Qwen/Qwen3-0.6B");
    let s = serve(&format!("model=chat={chat}{}", env("OXINFER_E2E_OPTS", "")));
    let ask = |messages: Value, extra: Value| {
        let mut req = json!({"model": "chat", "messages": messages, "temperature": 0, "max_tokens": 300});
        for (k, v) in extra.as_object().unwrap() {
            req[k] = v.clone();
        }
        let (st, body) = request(s.addr(), "POST", "/v1/chat/completions", &req.to_string());
        assert_eq!(st, 200, "{body}");
        body
    };
    let user = |t: &str| json!([{"role": "user", "content": t}]);
    let content = |body: &str| -> (String, Value) {
        let v: Value = serde_json::from_str(body).unwrap();
        (v["choices"][0]["message"]["content"].as_str().unwrap_or_default().to_string(), v)
    };

    // A schema with nesting, an enum, a union and an array: the reply always parses and
    // validates, greedy or sampled, though the prompts never describe the schema.
    let schema = json!({
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "population": {"type": "integer"},
            "continent": {"type": "string", "enum": ["Africa", "America", "Asia", "Europe", "Oceania"]},
            "landmarks": {"type": "array", "items": {"type": "object", "properties": {"name": {"type": "string"}, "year": {"anyOf": [{"type": "integer"}, {"type": "null"}]}},
                          "required": ["name", "year"], "additionalProperties": false}},
            "capital": {"type": "boolean"},
        },
        "required": ["name", "population", "continent", "landmarks", "capital"],
        "additionalProperties": false,
    });
    let format = json!({"type": "json_schema", "json_schema": {"name": "city", "strict": true, "schema": schema}});
    let prompts = [
        "Tell me about Paris.",
        "Describe Tokyo.",
        "What is 2 + 2?",
        "Écris un poème sur Kyoto (京都) 🌸.",
    ];
    let (mut complete, mut calls) = (0, 0);
    for (i, p) in prompts.iter().enumerate() {
        for temperature in [0.0, 1.0] {
            let body = ask(user(p), json!({"response_format": format, "temperature": temperature, "seed": i}));
            let (text, v) = content(&body);
            if v["choices"][0]["finish_reason"] == "length" {
                continue;
            }
            complete += 1;
            let doc: Value = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{e}: {text}"));
            assert!(valid(&schema, &doc), "{text}");
            let keys: Vec<&String> = doc.as_object().unwrap().keys().collect();
            assert_eq!(keys, ["name", "population", "continent", "landmarks", "capital"]);
        }
    }
    // Any JSON object.
    let (text, _) = content(&ask(user("Say hello."), json!({"response_format": {"type": "json_object"}})));
    assert!(serde_json::from_str::<Value>(&text).unwrap().is_object(), "{text}");
    // Streamed, the pieces add up to the document.
    let body = ask(user("Tell me about Rome."), json!({"response_format": format, "stream": true}));
    let chunks: Vec<Value> = body
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter_map(|d| serde_json::from_str(d).ok())
        .collect();
    let text: String = chunks.iter().filter_map(|c| c["choices"][0]["delta"]["content"].as_str()).collect();
    assert!(valid(&schema, &serde_json::from_str(&text).unwrap()), "{text}");
    // Cut by the token limit: a start of a document, reported as such.
    let (text, v) = content(&ask(
        user("Tell me about Paris."),
        json!({"response_format": format, "max_tokens": 8}),
    ));
    assert_eq!(v["choices"][0]["finish_reason"], "length", "{text}");
    assert!(text.starts_with('{') && serde_json::from_str::<Value>(&text).is_err(), "{text}");
    // With thinking: the reasoning is free text, the answer follows the schema.
    let body = ask(
        user("What is 12 * 13? Tell me about the result."),
        json!({"response_format": format, "reasoning_effort": "high", "max_tokens": 1500}),
    );
    let (text, v) = content(&body);
    if v["choices"][0]["finish_reason"] != "length" {
        assert!(
            v["choices"][0]["message"]["reasoning_content"]
                .as_str()
                .is_some_and(|r| !r.is_empty()),
            "{body}"
        );
        assert!(valid(&schema, &serde_json::from_str(text.trim_start()).unwrap()), "{text}");
    }

    // Forced calls: a question that needs no tool still calls one, with arguments of its schema.
    let weather = json!({"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
        "required": ["city", "days", "unit"], "additionalProperties": false});
    let add = json!({"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}}, "required": ["a", "b"]});
    let tools = json!([
        {"type": "function", "function": {"name": "get_weather", "description": "Weather forecast of a city", "parameters": weather}},
        {"type": "function", "function": {"name": "add", "description": "Adds two numbers", "parameters": add}},
    ]);
    let call = |body: &str| -> (String, Value) {
        let v: Value = serde_json::from_str(body).unwrap();
        let c = &v["choices"][0];
        assert_eq!(c["finish_reason"], "tool_calls", "{body}");
        assert_eq!(c["message"]["tool_calls"].as_array().unwrap().len(), 1, "{body}");
        let f = &c["message"]["tool_calls"][0]["function"];
        (
            f["name"].as_str().unwrap().to_string(),
            serde_json::from_str(f["arguments"].as_str().unwrap()).unwrap(),
        )
    };
    for (i, p) in ["Hello!", "What is 17.5 plus 4?", "Will it rain in Lisbon this week?"]
        .iter()
        .enumerate()
    {
        for temperature in [0.0, 1.0] {
            let (name, args) = call(&ask(
                user(p),
                json!({"tools": tools, "tool_choice": "required", "temperature": temperature, "seed": i}),
            ));
            let schema = if name == "add" { &add } else { &weather };
            assert!((name == "add" || name == "get_weather") && valid(schema, &args), "{name}({args})");
            let named = json!({"type": "function", "function": {"name": "get_weather"}});
            let (name, args) = call(&ask(
                user(p),
                json!({"tools": tools, "tool_choice": named, "temperature": temperature, "seed": i}),
            ));
            assert!(name == "get_weather" && valid(&weather, &args), "{name}({args})");
            calls += 2;
        }
    }
    eprintln!(
        "schema replies: {complete} of {} complete, all valid; forced calls: {calls}, all valid",
        2 * prompts.len()
    );
    assert!(complete >= prompts.len());
    // A forced call cut short is no call.
    let body = ask(user("Hello!"), json!({"tools": tools, "tool_choice": "required", "max_tokens": 6}));
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["choices"][0]["finish_reason"], "length", "{body}");
    assert!(v["choices"][0]["message"]["tool_calls"].is_null(), "{body}");

    // Log probabilities: one entry per token of the answer, whose bytes are the answer's.
    let body = ask(
        user("Name three colors."),
        json!({"logprobs": true, "top_logprobs": 3, "max_tokens": 30}),
    );
    let (text, v) = content(&body);
    let check = |entries: &[Value], text: &str| {
        let mut bytes = Vec::new();
        for e in entries {
            let lp = e["logprob"].as_f64().unwrap();
            let top = e["top_logprobs"].as_array().unwrap();
            assert!(lp <= 0.0 && top.len() == 3, "{e}");
            // Greedy: the token is the most likely one, and alternatives are in order.
            assert_eq!(top[0]["token"], e["token"], "{e}");
            assert!((top[0]["logprob"].as_f64().unwrap() - lp).abs() < 1e-6);
            assert!(top.windows(2).all(|w| w[0]["logprob"].as_f64() >= w[1]["logprob"].as_f64()));
            assert!(top.iter().map(|t| t["logprob"].as_f64().unwrap().exp()).sum::<f64>() <= 1.0 + 1e-4);
            bytes.extend(e["bytes"].as_array().unwrap().iter().map(|b| b.as_u64().unwrap() as u8));
        }
        assert_eq!(String::from_utf8_lossy(&bytes).trim(), text.trim());
    };
    let entries = v["choices"][0]["logprobs"]["content"].as_array().unwrap().clone();
    assert_eq!(entries.len() as u64, v["usage"]["completion_tokens"].as_u64().unwrap(), "{body}");
    check(&entries, &text);
    // Streamed: the same entries, spread over the chunks.
    let body = ask(
        user("Name three colors."),
        json!({"logprobs": true, "top_logprobs": 3, "max_tokens": 30, "stream": true}),
    );
    let streamed: Vec<Value> = body
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter_map(|d| serde_json::from_str::<Value>(d).ok())
        .filter_map(|c| c["choices"][0]["logprobs"]["content"].as_array().cloned())
        .flatten()
        .collect();
    // The same tokens. This request repeats the previous one, so the values are compared in
    // `logprobs_streamed_and_repeated`, which separates streaming from cache reuse.
    let key = |l: &[Value]| l.iter().map(|e| (e["token"].clone(), e["bytes"].clone())).collect::<Vec<_>>();
    assert_eq!(key(&streamed), key(&entries));
    // Without the option there are none; under a constraint they are still the model's own
    // (a forced token can be unlikely).
    assert!(content(&ask(user("Hi"), json!({"max_tokens": 5}))).1["choices"][0]["logprobs"].is_null());
    let (text, v) = content(&ask(
        user("Hello!"),
        json!({"logprobs": true, "response_format": {"type": "json_object"}}),
    ));
    let entries = v["choices"][0]["logprobs"]["content"].as_array().unwrap();
    let bytes: Vec<u8> = entries
        .iter()
        .flat_map(|e| e["bytes"].as_array().unwrap().iter().map(|b| b.as_u64().unwrap() as u8))
        .collect();
    assert_eq!(String::from_utf8_lossy(&bytes).trim(), text.trim());
    // Completions: the legacy shape.
    let req = json!({"model": "chat", "prompt": "The capital of France is", "max_tokens": 4, "temperature": 0, "logprobs": 2}).to_string();
    let (st, body) = request(s.addr(), "POST", "/v1/completions", &req);
    assert_eq!(st, 200, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    let lp = &v["choices"][0]["logprobs"];
    assert_eq!(lp["tokens"].as_array().unwrap().len(), 4, "{body}");
    assert_eq!(
        lp["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t.as_str().unwrap())
            .collect::<String>(),
        v["choices"][0]["text"].as_str().unwrap()
    );
    assert!(
        lp["top_logprobs"][0].as_object().unwrap().len() == 2
            && lp["text_offset"][0] == 0
            && lp["token_logprobs"][0].as_f64().unwrap() <= 0.0
    );
    s.stop().unwrap();
}

/// Log probabilities do not depend on streaming: the same request on a newly loaded model gives
/// the same entries streamed or not, bit for bit, and so does a repeat that reuses nothing
/// (`cached_tokens` 0: models with recurrent state, such as Qwen3.5). A repeat that reuses the
/// cache (Qwen3, Gemma, Llama) feeds only the last prompt token, alone instead of inside the
/// prompt's pass, on the CPU's decode kernels instead of the prefill ones: the reply is then
/// that of a slightly different computation, as it always was for the text, and its values
/// move with the weights' precision (measured: up to 0.42 on Qwen3-4B at 4 bits, where the
/// logits of the two pass shapes differ by up to 0.63, KL 1.3e-4, in `examples/prefill_kl`;
/// 2.4e-5 on bf16 weights). Whether it is streamed changes nothing there either.
#[test]
fn logprobs_streamed_and_repeated() {
    let model = TinyChat::new("logprobs");
    let chat = model.source();
    let opts = format!("model=chat={chat}{}", env("OXINFER_E2E_OPTS", ""));
    let req = |stream: bool| {
        json!({"model": "chat", "messages": [{"role": "user", "content": "Name three colors."}], "temperature": 0, "max_tokens": 30,
            "logprobs": true, "top_logprobs": 3, "stream": stream, "stream_options": {"include_usage": true}})
        .to_string()
    };
    // The entries of a reply and the prompt tokens taken from the cache.
    let run = |s: &http::Running, stream: bool| -> (Vec<Value>, u64) {
        let (st, body) = request(s.addr(), "POST", "/v1/chat/completions", &req(stream));
        assert_eq!(st, 200, "{body}");
        let chunks: Vec<Value> = if stream {
            body.lines()
                .filter_map(|l| l.strip_prefix("data: "))
                .filter_map(|d| serde_json::from_str(d).ok())
                .collect()
        } else {
            vec![serde_json::from_str(&body).unwrap()]
        };
        let entries = chunks
            .iter()
            .filter_map(|c| c["choices"][0]["logprobs"]["content"].as_array().cloned())
            .flatten()
            .collect();
        let cached = chunks
            .iter()
            .filter_map(|c| c["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64())
            .max();
        (entries, cached.unwrap())
    };
    let tokens = |l: &[Value]| l.iter().map(|e| (e["token"].clone(), e["bytes"].clone())).collect::<Vec<_>>();
    let diff = |a: &[Value], b: &[Value]| {
        assert_eq!(tokens(a), tokens(b));
        let d = |x: &Value, y: &Value| (x["logprob"].as_f64().unwrap() - y["logprob"].as_f64().unwrap()).abs();
        a.iter()
            .zip(b)
            .flat_map(|(x, y)| {
                let tops = x["top_logprobs"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .zip(y["top_logprobs"].as_array().unwrap());
                std::iter::once(d(x, y)).chain(tops.map(|(p, q)| d(p, q))).collect::<Vec<_>>()
            })
            .fold(0.0, f64::max)
    };
    // Each on a newly loaded model: no cache to reuse.
    let s = serve(&opts);
    let (plain, c0) = run(&s, false);
    // The same server again, not streamed then streamed: both may reuse the cache.
    let (plain2, c1) = run(&s, false);
    let (streamed2, c2) = run(&s, true);
    s.stop().unwrap();
    let s = serve(&opts);
    let (streamed, c3) = run(&s, true);
    let (plain3, c4) = run(&s, false);
    s.stop().unwrap();
    assert!(!plain.is_empty() && c0 == 0 && c3 == 0);
    eprintln!(
        "logprobs of {} tokens; new model, streamed vs not: {:.2e}; repeated not streamed ({c1} cached): {:.2e}; then streamed ({c2} cached): {:.2e} vs the first, {:.2e} vs the repeat; streamed then not ({c4} cached): {:.2e}",
        plain.len(),
        diff(&plain, &streamed),
        diff(&plain, &plain2),
        diff(&plain, &streamed2),
        diff(&plain2, &streamed2),
        diff(&streamed, &plain3),
    );
    assert_eq!(plain, streamed, "streaming changed the log probabilities");
    // The two repeats on one server reuse the same cache: the same passes, streamed or not.
    assert_eq!(
        (c1, &plain2),
        (c2, &streamed2),
        "streaming changed the log probabilities of a repeat"
    );
    for (cached, other) in [(c1, &plain2), (c4, &plain3)] {
        if cached == 0 {
            // Nothing reused: the passes are the same ones.
            assert_eq!(&plain, other);
        } else {
            // Another pass shape for the last prompt token: the same tokens (checked by
            // `diff`), values within what the weights' precision gives.
            assert!(diff(&plain, other) < 1.0);
        }
    }
}

#[test]
fn prompt_cache_across_restarts() {
    let model = TinyChat::new("restart");
    let chat = model.source();
    let dir = oxinfer::testdir::path("pc-e2e");
    let _ = std::fs::remove_dir_all(&dir);
    let opts = format!("model=chat={chat}; prompt_cache={}", dir.display());
    let system = "You are a careful assistant for a library. ".repeat(12);
    let req = json!({"model": "chat", "temperature": 0, "max_tokens": 20, "messages": [
        {"role": "system", "content": system}, {"role": "user", "content": "Name one famous library."}]})
    .to_string();
    let snapshots = || {
        std::fs::read_dir(&dir)
            .map(|d| d.flatten().filter(|e| e.path().extension().is_some_and(|x| x == "oxsnap")).count())
            .unwrap_or(0)
    };
    let s = serve(&opts);
    let (st, first) = request(s.addr(), "POST", "/v1/chat/completions", &req);
    assert_eq!(st, 200, "{first}");
    // The conversation is stored after the response, on another thread.
    for _ in 0..300 {
        if snapshots() > 0 {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    assert!(snapshots() > 0, "no snapshot stored");
    s.stop().unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(std::fs::metadata(&dir).unwrap().permissions().mode() & 0o777, 0o700);
    }
    // A new server (the model loads again): the same request restores the stored prompt and
    // gives the same reply.
    let s = serve(&opts);
    let (st, again) = request(s.addr(), "POST", "/v1/chat/completions", &req);
    assert_eq!(st, 200, "{again}");
    let (a, b): (Value, Value) = (serde_json::from_str(&first).unwrap(), serde_json::from_str(&again).unwrap());
    assert_eq!(a["choices"][0]["message"]["content"], b["choices"][0]["message"]["content"]);
    let cached = b["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap();
    assert!(cached > 100, "{again}");
    s.stop().unwrap();
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn raw_cache_across_restarts() {
    let model = TinyChat::new("raw-restart");
    let dir = model.0.join("pc");
    let opts = format!("model=chat={},device=cpu; prompt_cache={}", model.0.display(), dir.display());
    let text = "abc".repeat(40);
    let complete = |prompt: Value, n: usize| {
        let s = serve(&opts);
        let req = json!({"model": "chat", "prompt": prompt, "temperature": 0, "max_tokens": 2, "n": n});
        let (st, body) = request(s.addr(), "POST", "/v1/completions", &req.to_string());
        assert_eq!(st, 200, "{body}");
        let result = json_of(&body);
        // Even n=2 counts the first choice only. Reading metrics does not wait for a flush.
        let (st, metrics) = request(s.addr(), "GET", "/metrics", "");
        assert_eq!(st, 200, "{metrics}");
        let cached = result["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap();
        for (name, count) in [
            ("prompt_inputs_total", 1),
            ("reused_prompt_inputs_total", u64::from(cached > 0)),
            ("prompt_tokens_total", text.len() as u64),
            ("cached_prompt_tokens_total", cached),
            ("restored_prompt_tokens_total", cached),
        ] {
            assert!(
                metrics.contains(&format!("oxinfer_{name}{{model=\"chat\"}} {count}\n")),
                "{metrics}"
            );
        }
        // The conversation is stored after the response, on another thread.
        let stored = || {
            std::fs::read_dir(&dir)
                .unwrap()
                .flatten()
                .any(|e| e.path().extension().is_some_and(|x| x == "oxsnap"))
        };
        for _ in 0..1200 {
            if stored() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(25));
        }
        assert!(stored(), "no snapshot stored");
        s.stop().unwrap();
        result
    };
    let first = complete(json!(text), 1);
    let again = complete(json!(text.as_bytes()), 2);
    assert_eq!(first["choices"][0]["text"], again["choices"][0]["text"]);
    assert_eq!(first["usage"]["prompt_tokens_details"]["cached_tokens"], 0);
    assert_eq!(again["usage"]["prompt_tokens"], text.len());
    assert_eq!(again["usage"]["prompt_tokens_details"]["cached_tokens"], text.len() - 1);

    let s = serve(&opts);
    let req = json!({"model": "chat", "prompt": text, "temperature": 0, "max_tokens": 2,
        "stream": true, "stream_options": {"include_usage": true}});
    let (st, body) = request(s.addr(), "POST", "/v1/completions", &req.to_string());
    assert_eq!(st, 200, "{body}");
    let chunks = sse_events(&body);
    let usage = &chunks.last().unwrap()["usage"];
    assert_eq!(usage["prompt_tokens"], text.len());
    assert_eq!(usage["prompt_tokens_details"]["cached_tokens"], text.len() - 1);
    s.stop().unwrap();
}

/// `/v1/completions` on a tiny random Muse Glimmer gives the text and the log probabilities of
/// the tokens it counts, whatever the request's shape: a prompt as text or as token ids, plain
/// text, a chat prompt with a reply to continue (in its answer or in its reasoning), with and
/// without `logprobs`, streamed or not. The reply of Muse Glimmer is messages with a header
/// each, and what followed a raw prompt was read as a header that never ended: every one of
/// these requests came back with an empty `text` and no log probability, and its
/// `completion_tokens` counted. A tiny Gemma and a tiny Qwen3 answer the same requests the same
/// way (they always did).
#[test]
fn completions_give_text_and_logprobs_wherever_the_prompt_ends() {
    use oxinfer::glimmer::tiny;
    let base = oxinfer::testdir::path("server-raw-text");
    let (glimmer, gemma, qwen) = (base.join("glimmer"), base.join("gemma"), base.join("qwen"));
    tiny::write_engine_model(&glimmer).unwrap();
    oxinfer::cellgemma::tiny::write_tiny_sharp(&gemma, 3).unwrap();
    oxinfer::qwen::tiny::write_dense(&qwen, false).unwrap();
    let s = serve(&format!(
        "model=glimmer={},device=cpu; model=gemma={},device=cpu; model=qwen={},device=cpu",
        glimmer.display(),
        gemma.display(),
        qwen.display()
    ));
    let special = |name: &str| json!(tiny::SPECIAL_BASE as usize + tiny::SPECIAL.iter().position(|s| *s == name).unwrap());
    let bytes = |text: &str| text.bytes().map(|b| json!(b)).collect::<Vec<Value>>();
    // A chat prompt as the template writes it, then what the reply holds so far.
    let reply = |to: &str, said: &str| {
        let mut ids = vec![special("<|begin_of_text|>"), special("<|start|>")];
        ids.extend(bytes("user"));
        ids.push(special("<|message|>"));
        ids.extend(bytes("Hi"));
        ids.extend([special("<|eot|>"), special("<|start|>")]);
        ids.extend(bytes(&format!("assistant to={to}")));
        ids.push(special("<|message|>"));
        ids.extend(bytes(said));
        Value::Array(ids)
    };
    let fresh = [vec![special("<|begin_of_text|>")], bytes("Once upon")].concat();
    let glimmer_prompts = [
        ("text", json!("Once upon")),
        ("ids", Value::Array(fresh)),
        ("ids, an answer to continue", reply("user", "Hel")),
        ("ids, reasoning to continue", reply("self", "Hm")),
        (
            "text, an answer to continue",
            json!("<|start|>user<|message|>Hi<|eot|><|start|>assistant to=user<|message|>Hel"),
        ),
    ];
    let plain_prompts = [("text", json!("Once upon")), ("ids", Value::Array(bytes("Once upon")))];
    let cases = [
        ("glimmer", &glimmer_prompts[..]),
        ("gemma", &plain_prompts[..]),
        ("qwen", &plain_prompts[..]),
    ];
    for (model, prompts) in cases {
        for (name, prompt) in prompts {
            let ask = |logprobs: bool, stream: bool| -> (String, Vec<Value>, u64) {
                let mut req = json!({"model": model, "prompt": prompt, "temperature": 0, "max_tokens": 6,
                    "stream": stream, "stream_options": {"include_usage": true}});
                if logprobs {
                    req["logprobs"] = json!(2);
                }
                let (st, body) = request(s.addr(), "POST", "/v1/completions", &req.to_string());
                assert_eq!(st, 200, "{model}, {name}: {body}");
                let chunks = if stream { sse_events(&body) } else { vec![json_of(&body)] };
                let of = |c: &Value, key: &str| c["choices"][0]["logprobs"][key].as_array().cloned().unwrap_or_default();
                let text: String = chunks.iter().filter_map(|c| c["choices"][0]["text"].as_str()).collect();
                let tokens: Vec<Value> = chunks.iter().flat_map(|c| of(c, "tokens")).collect();
                let probs: Vec<Value> = chunks.iter().flat_map(|c| of(c, "token_logprobs")).collect();
                assert_eq!(tokens.len(), probs.len(), "{model}, {name}");
                assert!(
                    probs.iter().all(|p| p.as_f64().is_some_and(|p| p <= 0.0)),
                    "{model}, {name}: {probs:?}"
                );
                let counted = chunks.iter().filter_map(|c| c["usage"]["completion_tokens"].as_u64()).max();
                (text, tokens, counted.unwrap())
            };
            let (text, tokens, counted) = ask(true, false);
            let tag = format!("{model}, {name}: {text:?} {tokens:?}");
            assert!(counted > 0, "{tag}");
            // (The tiny models write bytes, a token each: every token counted has its entry.)
            assert!(!text.is_empty(), "no text for {counted} tokens: {tag}");
            assert_eq!(tokens.len() as u64, counted, "{tag}");
            // The same text without the log probabilities, and both streamed.
            let (plain, none, n) = ask(false, false);
            assert_eq!((plain.as_str(), none.len(), n), (text.as_str(), 0, counted), "{tag}");
            let (streamed, entries, n) = ask(true, true);
            assert_eq!((streamed.as_str(), &entries, n), (text.as_str(), &tokens, counted), "{tag}");
            let (streamed, none, n) = ask(false, true);
            assert_eq!((streamed.as_str(), none.len(), n), (text.as_str(), 0, counted), "{tag}");
        }
    }
    s.stop().unwrap();
    std::fs::remove_dir_all(&base).ok();
}

/// A server without a prompt cache (`prompt_cache=none`, as every server of these tests) reads
/// pictures and decodes with a drafter on a tiny random Muse Glimmer: the cache is needed for
/// neither (the command line refused both without it, for a reason of its own runner). The
/// picture is in the prompt, and the reply with the drafter is the reply without it.
#[cfg(feature = "media")]
#[test]
fn glimmer_images_and_drafter_without_a_prompt_cache() {
    use oxinfer::glimmer::tiny;
    let dir = oxinfer::testdir::path("server-glimmer-no-cache");
    tiny::write_tiny(&dir, &tiny::tiny_config(tiny::TINY_VOCAB, json!({}))).unwrap();
    let draft = dir.join("draft");
    tiny::write_tiny_draft(&draft, &tiny::tiny_draft_config(tiny::TINY_VOCAB), tiny::DraftForm::Bf16).unwrap();
    let s = serve(&format!(
        "model=plain={0},device=cpu,draft=none; model=drafted={0},device=cpu,draft={1},draft_fixed=on",
        dir.display(),
        draft.display()
    ));
    let url = format!("data:image/bmp;base64,{}", b64_encode(&bmp(24, 16, 40)));
    let chat = |model: &str, content: Value| {
        let req = json!({"model": model, "messages": [{"role": "user", "content": content}], "temperature": 0, "max_tokens": 6,
            "return_token_ids": true});
        let (st, body) = request(s.addr(), "POST", "/v1/chat/completions", &req.to_string());
        assert_eq!(st, 200, "{model}: {body}");
        json_of(&body)
    };
    let picture = || json!([{"type": "text", "text": "What is this?"}, {"type": "image_url", "image_url": {"url": url}}]);
    let text = chat("plain", json!("What is this?"));
    let seen = chat("plain", picture());
    assert!(
        seen["usage"]["prompt_tokens"].as_u64() > text["usage"]["prompt_tokens"].as_u64(),
        "the picture is in the prompt: {seen} {text}"
    );
    assert_eq!(seen["usage"]["prompt_tokens_details"]["cached_tokens"], 0);
    for (content, want) in [(json!("What is this?"), &text), (picture(), &seen)] {
        let got = chat("drafted", content);
        assert_eq!(got["choices"][0], want["choices"][0], "the reply with the drafter");
        assert_eq!(got["usage"]["prompt_tokens"], want["usage"]["prompt_tokens"]);
    }
    s.stop().unwrap();
    std::fs::remove_dir_all(&dir).ok();
}

/// A thinking conversation on a tiny random Inkling-2-Mini: each request extends the previous
/// one with the reply as returned (its `reasoning_content` too, which the re-rendered
/// conversation leaves out, so the reply's tokens differ from those in the cache). The second
/// and third turns still reuse the cache up to the previous prompt.
#[test]
fn inkling_chat_reuses_the_cache_after_thinking() {
    let dir = oxinfer::testdir::path("ink-server");
    oxinfer::inkling::tiny::write_tiny(&dir, 5).unwrap();
    let s = serve(&format!("model=ink={},device=cpu", dir.display()));
    let ask = |messages: &[Value]| {
        let req = json!({"model": "ink", "messages": messages, "temperature": 0, "max_tokens": 80});
        let (st, body) = request(s.addr(), "POST", "/v1/chat/completions", &req.to_string());
        assert_eq!(st, 200, "{body}");
        serde_json::from_str::<Value>(&body).unwrap()
    };
    let mut convo = vec![
        json!({"role": "system", "content": "You are a careful assistant. ".repeat(8)}),
        json!({"role": "user", "content": "What is the tallest mountain?"}),
    ];
    let mut prompt = 0;
    for (turn, next) in ["And the second tallest?", "Thanks. Which one is harder to climb?", ""]
        .into_iter()
        .enumerate()
    {
        let v = ask(&convo);
        let usage = &v["usage"];
        let cached = usage["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap_or(0) as usize;
        if turn > 0 {
            assert!(
                cached + 1 >= prompt,
                "turn {turn}: {cached} cached tokens of the previous prompt's {prompt}: {v}"
            );
        }
        prompt = usage["prompt_tokens"].as_u64().unwrap() as usize;
        let m = &v["choices"][0]["message"];
        convo.push(json!({
            "role": "assistant",
            "content": m["content"].as_str().unwrap_or_default(),
            "reasoning_content": m["reasoning_content"].as_str().unwrap_or("Let me think about mountains."),
        }));
        convo.push(json!({"role": "user", "content": next}));
    }
    s.stop().unwrap();
    std::fs::remove_dir_all(&dir).ok();
}

/// A 24-bit BMP of `w x h` pixels, a gradient that `seed` shifts.
fn bmp(w: usize, h: usize, seed: u8) -> Vec<u8> {
    let row = (w * 3).next_multiple_of(4);
    let size = 54 + row * h;
    let mut b = Vec::with_capacity(size);
    b.extend_from_slice(b"BM");
    b.extend_from_slice(&(size as u32).to_le_bytes());
    b.extend_from_slice(&[0, 0, 0, 0]);
    b.extend_from_slice(&54u32.to_le_bytes());
    b.extend_from_slice(&40u32.to_le_bytes());
    b.extend_from_slice(&(w as i32).to_le_bytes());
    b.extend_from_slice(&(h as i32).to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&24u16.to_le_bytes());
    b.extend_from_slice(&[0; 4]);
    b.extend_from_slice(&((row * h) as u32).to_le_bytes());
    b.extend_from_slice(&[0; 16]);
    for y in 0..h {
        for x in 0..w {
            let v = (x * 13 + y * 7) as u8;
            b.extend_from_slice(&[v.wrapping_add(seed), v.wrapping_mul(3), seed.wrapping_mul(5).wrapping_add(y as u8)]);
        }
        b.resize(b.len() + row - w * 3, 0);
    }
    b
}

/// An agent's long conversation on a tiny random Inkling-2-Mini with a vision tower, as opencode
/// sends it: tool calls, their results (thousands of tokens each), and after some of them a user
/// message holding the pictures a tool returned. Every request reuses the cache up to the
/// previous prompt, the pictures in it included (they used to make each request start over from
/// the system prompt), and after a restart the last one comes back from the prompt cache.
#[test]
fn inkling_agent_conversation_with_images_reuses_the_cache() {
    let dir = oxinfer::testdir::path("ink-server-vision");
    let cache = oxinfer::testdir::path("ink-server-vision-pc");
    let _ = std::fs::remove_dir_all(&cache);
    oxinfer::inkling::tiny::write_tiny_vision(&dir, 5).unwrap();
    let spec = format!(
        "model=ink={},device=cpu,prompt_cache={},prompt_cache_min_tokens=8",
        dir.display(),
        cache.display()
    );
    let tools = json!([{"type": "function", "function": {"name": "read", "description": "Reads a file.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]);
    let ask = |addr: SocketAddr, messages: &[Value]| {
        let req = json!({"model": "ink", "messages": messages, "tools": tools, "temperature": 0, "max_tokens": 6});
        let (st, body) = request(addr, "POST", "/v1/chat/completions", &req.to_string());
        assert_eq!(st, 200, "{body}");
        serde_json::from_str::<Value>(&body).unwrap()
    };
    let s = serve(&spec);
    let mut convo = vec![
        json!({"role": "system", "content": "You are a coding agent. ".repeat(20)}),
        json!({"role": "user", "content": "Check the figures of the paper."}),
    ];
    let (mut prompt, mut last) = (0, Value::Null);
    for turn in 0..5 {
        let v = ask(s.addr(), &convo);
        let usage = &v["usage"];
        let cached = usage["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap_or(0) as usize;
        if turn > 0 {
            assert!(
                cached + 1 >= prompt,
                "turn {turn}: {cached} cached tokens of the previous prompt's {prompt}: {usage}"
            );
        }
        prompt = usage["prompt_tokens"].as_u64().unwrap() as usize;
        last = v["choices"][0]["message"].clone();
        let id = format!("call_{turn}");
        convo.push(json!({"role": "assistant", "content": last["content"].as_str().unwrap_or_default(),
            "tool_calls": [{"id": id, "type": "function", "function": {"name": "read", "arguments": format!("{{\"path\":\"fig{turn}.png\"}}")}}]}));
        let text: String = (0..120).map(|i| format!("{turn} {i:4}: some file content here\n")).collect();
        convo.push(json!({"role": "tool", "tool_call_id": id, "content": text}));
        if turn % 2 == 0 {
            let url = format!("data:image/bmp;base64,{}", b64_encode(&bmp(16 + 8 * turn, 16, turn as u8 * 30)));
            convo.push(json!({"role": "user", "content": [
                {"type": "text", "text": "Attached media from tool result:"},
                {"type": "image_url", "image_url": {"url": url}}]}));
        }
    }
    assert!(prompt > 15_000, "{prompt} tokens");
    s.stop().unwrap();
    // After a restart: the last request again, from the disk (its prompt but the last token).
    convo.truncate(convo.len() - 3);
    let s = serve(&spec);
    let v = ask(s.addr(), &convo);
    let cached = v["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap_or(0) as usize;
    assert!(cached + 1 >= prompt, "{cached} of {prompt} restored: {v}");
    assert_eq!(v["choices"][0]["message"]["content"], last["content"]);
    s.stop().unwrap();
    std::fs::remove_dir_all(&cache).ok();
    std::fs::remove_dir_all(&dir).ok();
}

/// The image shapes clients send, on a tiny random Inkling-2-Mini with a vision tower: OpenAI's
/// `image_url` (an object or the URL itself, with `detail`), the Responses API's `input_image`,
/// Anthropic's `image` block and the AI SDK's `image` part in a chat request, a `file` part
/// that holds an image: all the same prompt and reply. A text file part is its text, a PDF is
/// refused by name. An image in a tool result (an agent's file reader on a picture: Claude
/// Code's `tool_result` block, an OpenAI `tool` message with parts) is read as a user message
/// after the result, the same prompt as a client that moves it there itself (opencode).
#[test]
fn client_image_shapes() {
    let dir = oxinfer::testdir::path("server-image-shapes");
    oxinfer::inkling::tiny::write_tiny_vision(&dir, 5).unwrap();
    let s = serve(&format!("model=ink={},device=cpu", dir.display()));
    let b64 = b64_encode(&bmp(16, 16, 40));
    let url = format!("data:image/bmp;base64,{b64}");
    let chat = |messages: Value| {
        let req = json!({"model": "ink", "messages": messages, "temperature": 0, "max_tokens": 4, "return_token_ids": true});
        let (st, body) = request(s.addr(), "POST", "/v1/chat/completions", &req.to_string());
        (st, serde_json::from_str::<Value>(&body).unwrap_or(Value::String(body)))
    };
    let user = |part: Value| json!([{"role": "user", "content": [{"type": "text", "text": "What is this?"}, part]}]);
    let (st, want) = chat(user(json!({"type": "image_url", "image_url": {"url": url}})));
    assert_eq!(st, 200, "{want}");
    let text_only = chat(json!([{"role": "user", "content": "What is this?"}])).1;
    assert!(
        want["usage"]["prompt_tokens"].as_u64() > text_only["usage"]["prompt_tokens"].as_u64(),
        "the image is in the prompt: {want} {text_only}"
    );
    for part in [
        json!({"type": "image_url", "image_url": url}),
        json!({"type": "image_url", "image_url": {"url": url, "detail": "high"}}),
        json!({"type": "input_image", "image_url": url, "detail": "auto"}),
        json!({"type": "image", "source": {"type": "base64", "media_type": "image/bmp", "data": b64}}),
        json!({"type": "image", "image": url}),
        json!({"type": "file", "file": {"filename": "shot.bmp", "file_data": url}}),
        json!({"type": "file", "mediaType": "image/bmp", "data": b64, "filename": "shot.bmp"}),
        json!({"type": "input_file", "filename": "shot.bmp", "file_data": url}),
    ] {
        let (st, v) = chat(user(part.clone()));
        assert_eq!(st, 200, "{part}: {v}");
        assert_eq!(v["choices"][0], want["choices"][0], "{part}");
    }
    // A text file is its text; a PDF is not read, and the error says so.
    let file = |name: &str, mime: &str, bytes: &[u8]| {
        user(json!({"type": "file", "file": {"filename": name, "file_data": format!("data:{mime};base64,{}", b64_encode(bytes))}}))
    };
    let (st, v) = chat(file("notes.txt", "text/plain", b"the notes"));
    assert_eq!(st, 200, "{v}");
    let same =
        chat(json!([{"role": "user", "content": [{"type": "text", "text": "What is this?"}, {"type": "text", "text": "the notes"}]}])).1;
    assert_eq!(v["choices"][0], same["choices"][0]);
    let (st, v) = chat(file("paper.pdf", "application/pdf", b"%PDF-1.4"));
    let msg = v["error"]["message"].as_str().unwrap_or_default();
    assert!(
        st == 400 && msg.contains("paper.pdf") && msg.contains("application/pdf"),
        "{st} {v}"
    );
    let (st, v) = chat(user(json!({"type": "file", "file": {"file_id": "file-1"}})));
    assert!(
        st == 400 && v["error"]["message"].as_str().unwrap_or_default().contains("file_id"),
        "{st} {v}"
    );

    // A picture in a tool result: read as a user message after the round's results.
    let call = json!({"role": "assistant", "content": "", "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "read", "arguments": "{\"path\":\"fig.png\"}"}}]});
    let ask = json!({"role": "user", "content": "Read fig.png."});
    let image = json!({"type": "image_url", "image_url": {"url": url}});
    let (st, moved) = chat(json!([ask, call,
        {"role": "tool", "tool_call_id": "c1", "content": "Image read successfully"},
        {"role": "user", "content": [{"type": "text", "text": "Attached media from the result of tool read:"}, image]}]));
    assert_eq!(st, 200, "{moved}");
    let (st, v) = chat(json!([ask, call,
        {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "Image read successfully"}, image]}]));
    assert_eq!(st, 200, "{v}");
    assert_eq!(v["choices"][0], moved["choices"][0]);
    // Anthropic's shape, the result holding nothing but the picture (Claude Code's Read).
    let anthropic = |stream: bool| {
        let req = json!({"model": "ink", "max_tokens": 4, "temperature": 0, "stream": stream, "messages": [
            {"role": "user", "content": "Read fig.png."},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "c1", "name": "read", "input": {"path": "fig.png"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/bmp", "data": b64}}]}]}]});
        request(s.addr(), "POST", "/v1/messages", &req.to_string())
    };
    let (st, body) = anthropic(false);
    assert_eq!(st, 200, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    let (st, same) = chat(json!([ask, call,
        {"role": "tool", "tool_call_id": "c1", "content": "(the result is attached below)"},
        {"role": "user", "content": [{"type": "text", "text": "Attached media from the result of tool read:"}, image]}]));
    assert_eq!(st, 200, "{same}");
    // (The same prompt: what was fed and what the cache held of it.)
    let fed = v["usage"]["input_tokens"].as_u64().unwrap() + v["usage"]["cache_read_input_tokens"].as_u64().unwrap();
    assert_eq!(Some(fed), same["usage"]["prompt_tokens"].as_u64(), "{v} {same}");
    assert_eq!(v["content"][0]["text"], same["choices"][0]["message"]["content"]);
    let (st, body) = anthropic(true);
    assert!(
        st == 200 && body.contains("message_stop") && !body.contains("\"error\""),
        "{st} {body}"
    );
    s.stop().unwrap();
    std::fs::remove_dir_all(&dir).ok();
}

/// Gemma 3 with images on both APIs: a tiny random `Gemma3ForConditionalGeneration` served as its
/// safetensors checkpoint and as llama.cpp's GGUF file with the tower's `mmproj` beside it.
/// OpenAI's `image_url` and Anthropic's `image` block give the same prompt (its image's 16 soft
/// tokens and the markers around them) and reply, the GGUF model the checkpoint's; `/v1/models`
/// says both take images.
#[test]
fn gemma3_images_on_both_endpoints() {
    use oxinfer::gemma3_tiny as tiny;
    let dir = oxinfer::testdir::path("server-gemma3-vision");
    let (st_dir, gdir) = (dir.join("st"), dir.join("gguf"));
    tiny::write_mm(&st_dir, &tiny::config_mm(json!({})), tiny::Layout::Google).unwrap();
    std::fs::create_dir_all(&gdir).unwrap();
    let gguf = gdir.join("tiny-BF16.gguf");
    tiny::write_gguf(&st_dir, &gguf, &|_, _| None).unwrap();
    tiny::write_mmproj(&st_dir, &gdir.join("mmproj-tiny.gguf")).unwrap();
    let s = serve(&format!(
        "model=st={},device=cpu; model=gg={},device=cpu",
        st_dir.display(),
        gguf.display()
    ));
    let b64 = b64_encode(&bmp(24, 16, 40));
    let url = format!("data:image/bmp;base64,{b64}");
    let chat = |model: &str, content: Value| {
        let req = json!({"model": model, "messages": [{"role": "user", "content": content}], "temperature": 0, "max_tokens": 6});
        let (st, body) = request(s.addr(), "POST", "/v1/chat/completions", &req.to_string());
        assert_eq!(st, 200, "{model}: {body}");
        json_of(&body)
    };
    let text = chat("st", json!("What is this?"));
    let seen = chat(
        "st",
        json!([{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": "What is this?"}]),
    );
    let (a, b) = (
        text["usage"]["prompt_tokens"].as_u64().unwrap(),
        seen["usage"]["prompt_tokens"].as_u64().unwrap(),
    );
    // (`<start_of_image>`, the soft tokens, `<end_of_image>`, and the blank lines around them.)
    assert!(
        b >= a + tiny::IMAGE_TOKENS as u64 + 2,
        "the picture is in the prompt: {seen} {text}"
    );
    let other = chat(
        "gg",
        json!([{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": "What is this?"}]),
    );
    assert_eq!(other["choices"][0]["message"], seen["choices"][0]["message"], "GGUF + mmproj");
    assert_eq!(other["usage"]["prompt_tokens"], seen["usage"]["prompt_tokens"]);
    let req = json!({"model": "st", "max_tokens": 6, "temperature": 0, "messages": [{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/bmp", "data": b64}},
        {"type": "text", "text": "What is this?"}]}]});
    let (st, body) = request(s.addr(), "POST", "/v1/messages", &req.to_string());
    assert_eq!(st, 200, "{body}");
    let v = json_of(&body);
    assert_eq!(v["content"][0]["text"], seen["choices"][0]["message"]["content"], "{v}");
    // (Loaded models list what they take.)
    let (st, body) = request(s.addr(), "GET", "/v1/models", "");
    assert_eq!(st, 200, "{body}");
    for m in json_of(&body)["data"].as_array().unwrap() {
        assert_eq!(m["modalities"]["input"], json!(["text", "image"]), "{m}");
    }
    s.stop().unwrap();
    std::fs::remove_dir_all(&dir).ok();
}

/// A model without image input says so by name: a tiny text-only Qwen3 answers a request with
/// an image 400 `image_input_unsupported`, on both APIs, and a streamed request too once the
/// model has been loaded (before that the stream has started: the error is its event).
#[test]
fn images_for_a_text_model_are_refused_by_name() {
    let tiny = TinyChat::new("no-images");
    let s = serve(&format!("model=plain={},device=cpu", tiny.0.display()));
    let url = format!("data:image/bmp;base64,{}", b64_encode(&bmp(8, 8, 1)));
    let chat = |stream: bool| {
        let req = json!({"model": "plain", "temperature": 0, "max_tokens": 2, "stream": stream, "messages": [
            {"role": "user", "content": [{"type": "text", "text": "What is this?"}, {"type": "image_url", "image_url": {"url": url}}]}]});
        request(s.addr(), "POST", "/v1/chat/completions", &req.to_string())
    };
    // Not loaded yet: the stream starts, then says why it ends.
    let (st, body) = chat(true);
    assert!(st == 200 && body.contains("\"plain\\\" takes no image input"), "{st} {body}");
    for stream in [false, true] {
        let (st, body) = chat(stream);
        let v: Value = serde_json::from_str(&body).unwrap_or(Value::String(body));
        assert_eq!(st, 400, "{v}");
        assert_eq!(v["error"]["code"], "image_input_unsupported", "{v}");
        let msg = v["error"]["message"].as_str().unwrap();
        assert!(
            msg.contains("model \"plain\" takes no image input") && msg.contains("vision"),
            "{msg}"
        );
    }
    let req = json!({"model": "plain", "max_tokens": 2, "stream": true, "messages": [{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/bmp", "data": b64_encode(&bmp(8, 8, 1))}}]}]});
    let (st, body) = request(s.addr(), "POST", "/v1/messages", &req.to_string());
    assert!(
        st == 400 && body.contains("takes no image input") && body.contains("invalid_request_error"),
        "{st} {body}"
    );
    // Text alone still runs.
    let req = json!({"model": "plain", "max_tokens": 2, "messages": [{"role": "user", "content": "Hi"}]});
    let (st, body) = request(s.addr(), "POST", "/v1/chat/completions", &req.to_string());
    assert_eq!(st, 200, "{body}");
    s.stop().unwrap();
}

/// A body over `max_body_mb` is answered 413 with the limit (64 MB by default: a conversation's
/// pasted images come again with each request), not a closed connection: the listener reads
/// somewhat more than the limit to say so.
#[test]
fn body_limit_is_answered() {
    assert_eq!(ServerOptions::default().max_body, 64 << 20);
    assert_eq!(ServerOptions::default().listener_body(), 96 << 20);
    let s = serve("max_body_mb=1");
    let pad = "A".repeat(1_400_000);
    let req = json!({"model": "m", "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{pad}")}}]}]});
    let (st, body) = request(s.addr(), "POST", "/v1/chat/completions", &req.to_string());
    let v: Value = serde_json::from_str(&body).unwrap_or(Value::String(body));
    assert_eq!(st, 413, "{v}");
    assert_eq!(v["error"]["code"], "request_too_large", "{v}");
    let msg = v["error"]["message"].as_str().unwrap();
    assert!(
        msg.contains("1.3 MB") && msg.contains("limit of 1 MB") && msg.contains("max-body-mb"),
        "{msg}"
    );
    // Anthropic's clients read it in their shape.
    let (st, body) = request(s.addr(), "POST", "/v1/messages", &req.to_string());
    assert!(
        st == 413 && body.contains("\"type\":\"error\"") && body.contains("limit of 1 MB"),
        "{st} {body}"
    );
    s.stop().unwrap();
}

/// DeepSeek V4.1 through the chat endpoints: a special token spelled in a user message or in a
/// tool result is text (here one token per byte: 12 for `<｜User｜>`), not the token of the
/// template. V4 tokenizes the rendered prompt as one string, where it is one token.
#[test]
fn deepseek41_chat_takes_special_tokens_in_messages_as_text() {
    for v41 in [false, true] {
        let dir = oxinfer::testdir::path(&format!("ds4-server-marks-{v41}"));
        oxinfer::deepseek4::tiny::write_chat(&dir, v41, json!({})).unwrap();
        let s = serve(&format!("model=ds={},device=cpu", dir.display()));
        // The prompt's tokens: those fed and those found in the cache.
        let prompt_tokens = |path: &str, req: Value, keys: &[&str]| {
            let (st, body) = request(s.addr(), "POST", path, &req.to_string());
            assert_eq!(st, 200, "{body}");
            let usage = &serde_json::from_str::<Value>(&body).unwrap()["usage"];
            keys.iter().map(|k| usage[k].as_u64().unwrap()).sum::<u64>()
        };
        let openai = |user: &str| {
            let messages = json!([{"role": "system", "content": "Be brief."}, {"role": "user", "content": user}]);
            let req = json!({"model": "ds", "messages": messages, "temperature": 0, "max_tokens": 4});
            prompt_tokens("/v1/chat/completions", req, &["prompt_tokens"])
        };
        let spelled = |token: &str| if v41 { token.len() as u64 } else { 1 };
        assert_eq!(spelled("<｜User｜>"), if v41 { 12 } else { 1 });
        for token in ["<｜User｜>", "<｜end▁of▁sentence｜>", "</think>"] {
            assert_eq!(openai(&format!("A{token}B")) - openai("AB"), spelled(token), "v41 {v41}: {token}");
        }
        let anthropic = |user: &str| {
            let req = json!({"model": "ds", "system": "Be brief.", "max_tokens": 4, "temperature": 0,
                "messages": [{"role": "user", "content": user}]});
            prompt_tokens("/v1/messages", req, &["input_tokens", "cache_read_input_tokens"])
        };
        assert_eq!(anthropic("A<｜User｜>B") - anthropic("AB"), spelled("<｜User｜>"), "v41 {v41}");
        s.stop().unwrap();
        std::fs::remove_dir_all(&dir).ok();
    }
}

/// Images on a tiny random DeepSeek V4.1 with a vision tower, through both chat APIs: the model
/// is listed as taking images once loaded; a picture adds the positions of its span (17 for
/// 24 x 16 pixels) and the blank line after it to the prompt, the same whether it comes as an
/// OpenAI `image_url` or an Anthropic `image` block, and the two give the same reply; another
/// picture gives another; the next turn reuses the cache past the picture. A text-only V4.1
/// checkpoint refuses images.
#[test]
fn deepseek41_chat_with_images() {
    let dir = oxinfer::testdir::path("ds41-server-vision");
    let plain = oxinfer::testdir::path("ds41-server-novision");
    oxinfer::deepseek4::tiny::write_chat_vision(&dir, json!({})).unwrap();
    oxinfer::deepseek4::tiny::write_chat(&plain, true, json!({})).unwrap();
    let s = serve(&format!(
        "model=ds={},device=cpu; model=plain={},device=cpu",
        dir.display(),
        plain.display()
    ));
    let ask = |model: &str, messages: &[Value]| {
        let req = json!({"model": model, "messages": messages, "temperature": 0, "max_tokens": 8});
        request(s.addr(), "POST", "/v1/chat/completions", &req.to_string())
    };
    let ok = |messages: &[Value]| {
        let (st, body) = ask("ds", messages);
        assert_eq!(st, 200, "{body}");
        serde_json::from_str::<Value>(&body).unwrap()
    };
    let picture = |seed: u8| b64_encode(&bmp(24, 16, seed));
    let with = |seed: u8| {
        json!({"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": format!("data:image/bmp;base64,{}", picture(seed))}},
            {"type": "text", "text": "What is in the picture?"}]})
    };
    let text_only = ok(&[json!({"role": "user", "content": "What is in the picture?"})]);
    let a = ok(&[with(1)]);
    let tokens = |v: &Value| v["usage"]["prompt_tokens"].as_u64().unwrap();
    // The span and the two line feeds after it (the tiny tokenizer has a token per byte).
    assert_eq!(tokens(&a), tokens(&text_only) + 17 + 2, "{a}");
    let b = ok(&[with(141)]);
    assert_eq!(tokens(&b), tokens(&a));
    // What two prompts the model reads differently cannot share: the log-probabilities of
    // their replies' tokens (each with its 5 most likely tokens). The replies' text can be the
    // same: a random tiny model's most likely token often survives a change of its input, on
    // one processor and not on another.
    let steps = |messages: &[Value]| {
        let req = json!({"model": "ds", "messages": messages, "temperature": 0, "max_tokens": 8,
            "logprobs": true, "top_logprobs": 5});
        let (st, body) = request(s.addr(), "POST", "/v1/chat/completions", &req.to_string());
        assert_eq!(st, 200, "{body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        let steps = v["choices"][0]["logprobs"]["content"].clone();
        assert!(steps.as_array().is_some_and(|l| !l.is_empty()), "{v}");
        steps
    };
    assert_ne!(steps(&[with(141)]), steps(&[with(1)]), "the reply does not depend on the picture");
    // Listed with image input now that it is loaded.
    let (st, body) = request(s.addr(), "GET", "/v1/models", "");
    assert_eq!(st, 200, "{body}");
    let models: Value = serde_json::from_str(&body).unwrap();
    let entry = |id: &str| models["data"].as_array().unwrap().iter().find(|m| m["id"] == id).unwrap().clone();
    assert_eq!(entry("ds")["modalities"]["input"], json!(["text", "image"]), "{body}");
    // The Anthropic API: the same picture, the same prompt and reply.
    let req = json!({"model": "ds", "max_tokens": 8, "temperature": 0, "messages": [{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/bmp", "data": picture(1)}},
        {"type": "text", "text": "What is in the picture?"}]}]});
    let (st, body) = request(s.addr(), "POST", "/v1/messages", &req.to_string());
    assert_eq!(st, 200, "{body}");
    let m: Value = serde_json::from_str(&body).unwrap();
    let input = m["usage"]["input_tokens"].as_u64().unwrap() + m["usage"]["cache_read_input_tokens"].as_u64().unwrap_or(0);
    assert_eq!(input, tokens(&a), "{body}");
    assert_eq!(m["content"][0]["text"], a["choices"][0]["message"]["content"], "{body}");
    // A second turn: the first prompt, picture included, comes from the cache of the session
    // that ran it, among the model's several (the picture is found again by its content: the
    // file it was written to is another one).
    let reply = a["choices"][0]["message"]["content"].as_str().unwrap_or_default();
    let next = ok(&[
        with(1),
        json!({"role": "assistant", "content": format!("{reply}.")}),
        json!({"role": "user", "content": "And what color is it?"}),
    ]);
    let cached = next["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap_or(0);
    assert!(
        cached + 1 >= tokens(&a),
        "{cached} cached of the previous prompt's {}: {next}",
        tokens(&a)
    );
    // A picture between two pieces of text stays there, as DeepSeek's encoder keeps content
    // blocks in order (joined by blank lines): the prompt of the text with its blank line,
    // plus the span and one more blank line; the same from an Anthropic request; and another
    // reply than with the picture in front of the same text.
    let url = json!({"type": "image_url", "image_url": {"url": format!("data:image/bmp;base64,{}", picture(1))}});
    let (before, after) = (
        json!({"type": "text", "text": "Look at this."}),
        json!({"type": "text", "text": "What is it?"}),
    );
    let joined = ok(&[json!({"role": "user", "content": "Look at this.\n\nWhat is it?"})]);
    let between = ok(&[json!({"role": "user", "content": [before, url, after]})]);
    assert_eq!(tokens(&between), tokens(&joined) + 17 + 2, "{between}");
    let first = ok(&[json!({"role": "user", "content": [url, before, after]})]);
    assert_eq!(tokens(&first), tokens(&between));
    assert_ne!(
        steps(&[json!({"role": "user", "content": [url, before, after]})]),
        steps(&[json!({"role": "user", "content": [before, url, after]})]),
        "the reply does not depend on where the picture is"
    );
    let req = json!({"model": "ds", "max_tokens": 8, "temperature": 0, "messages": [{"role": "user", "content": [
        before,
        {"type": "image", "source": {"type": "base64", "media_type": "image/bmp", "data": picture(1)}},
        after]}]});
    let (st, body) = request(s.addr(), "POST", "/v1/messages", &req.to_string());
    assert_eq!(st, 200, "{body}");
    let m: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(m["content"][0]["text"], between["choices"][0]["message"]["content"], "{body}");
    // The web UI's chat view (`web/src/lib/chat.js`, `HttpChat`; `api.js`, `chatStream`): a
    // system message, the picture as a data URL in an `image_url` part before the text,
    // streamed with usage and progress events; then the conversation so far with the reply as
    // it was streamed and a new message. The same prompt and reply as without streaming, and
    // the second turn reuses the first's cache.
    let page = |messages: &[Value]| {
        let req = json!({"model": "ds", "messages": messages, "max_tokens": 8, "temperature": 0, "top_p": 1,
            "reasoning_effort": "none", "stream": true, "stream_options": {"include_usage": true, "progress": true}});
        let (st, body) = request(s.addr(), "POST", "/v1/chat/completions", &req.to_string());
        assert_eq!(st, 200, "{body}");
        assert!(body.ends_with("data: [DONE]\n\n"), "{body}");
        let chunks = sse_events(&body);
        assert!(chunks.iter().all(|c| c["error"].is_null()), "{body}");
        let text: String = chunks.iter().filter_map(|c| c["choices"][0]["delta"]["content"].as_str()).collect();
        let usage = chunks
            .iter()
            .find(|c| !c["usage"].is_null())
            .unwrap_or_else(|| panic!("no usage in {body}"))["usage"]
            .clone();
        (text, usage)
    };
    let system = json!({"role": "system", "content": "You look at pictures."});
    let plain_turn = ok(&[system.clone(), with(1)]);
    let (text, usage) = page(&[system.clone(), with(1)]);
    let all = |u: &Value| u["prompt_tokens"].as_u64().unwrap();
    assert_eq!(all(&usage), tokens(&plain_turn), "{usage}");
    assert_eq!(usage["completion_tokens"], plain_turn["usage"]["completion_tokens"], "{usage}");
    assert_eq!(text, plain_turn["choices"][0]["message"]["content"].as_str().unwrap_or_default());
    let (_, usage2) = page(&[
        system,
        with(1),
        json!({"role": "assistant", "content": text}),
        json!({"role": "user", "content": "And what color is it?"}),
    ]);
    let cached = usage2["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap_or(0);
    assert!(
        cached + 1 >= all(&usage),
        "{cached} cached of the page's first prompt of {}: {usage2}",
        all(&usage)
    );
    // No tower: refused, and listed as text only.
    let (st, body) = ask("plain", &[with(1)]);
    assert!((400..500).contains(&st) && body.contains("no vision tower"), "{st} {body}");
    let (st, body) = ask("plain", &[json!({"role": "user", "content": "Hello"})]);
    assert_eq!(st, 200, "{body}");
    let (_, body) = request(s.addr(), "GET", "/v1/models", "");
    let models: Value = serde_json::from_str(&body).unwrap();
    let entry = |id: &str| models["data"].as_array().unwrap().iter().find(|m| m["id"] == id).unwrap().clone();
    assert_eq!(entry("plain")["modalities"]["input"], json!(["text"]), "{body}");
    s.stop().unwrap();
    std::fs::remove_dir_all(&dir).ok();
    std::fs::remove_dir_all(&plain).ok();
}

/// What the DeepSeek V4 / V4.1 encoders take besides the usual messages, through both chat APIs
/// on tiny random models whose tokenizer has the reminder and task tokens (one token per byte
/// otherwise, so a prompt's length tells what was written): a `latest_reminder` message, a
/// message's `task`, `response_format` written in the system message, and `drop_thinking`.
#[test]
fn deepseek_requests_follow_the_encoder() {
    for v41 in [false, true] {
        let dir = oxinfer::testdir::path(&format!("ds4-server-req-{v41}"));
        let plain = oxinfer::testdir::path(&format!("ds4-server-req-plain-{v41}"));
        oxinfer::deepseek4::tiny::write_chat_tasks(&dir, v41, false, json!({})).unwrap();
        oxinfer::deepseek4::tiny::write_chat(&plain, v41, json!({})).unwrap();
        let s = serve(&format!(
            "model=ds={},device=cpu; model=plain={},device=cpu",
            dir.display(),
            plain.display()
        ));
        let post = |path: &str, req: &Value| {
            let (st, body) = request(s.addr(), "POST", path, &req.to_string());
            (st, serde_json::from_str::<Value>(&body).unwrap_or(Value::String(body)))
        };
        let chat = |messages: Value, extra: Value| {
            let mut req = json!({"model": "ds", "messages": messages, "temperature": 0, "max_tokens": 2});
            for (k, x) in extra.as_object().unwrap() {
                req[k] = x.clone();
            }
            post("/v1/chat/completions", &req)
        };
        // The prompt's tokens of a chat request with these messages and fields.
        let prompt = |messages: Value, extra: Value| {
            let (st, v) = chat(messages, extra);
            assert_eq!(st, 200, "{v}");
            v["usage"]["prompt_tokens"].as_u64().unwrap()
        };
        // The same of a Messages request.
        let anthropic = |messages: Value, extra: Value| {
            let mut req = json!({"model": "ds", "system": "Be brief.", "max_tokens": 2, "temperature": 0, "messages": messages});
            for (k, x) in extra.as_object().unwrap() {
                req[k] = x.clone();
            }
            let (st, v) = post("/v1/messages", &req);
            assert_eq!(st, 200, "{v}");
            v["usage"]["input_tokens"].as_u64().unwrap() + v["usage"]["cache_read_input_tokens"].as_u64().unwrap_or(0)
        };
        let system = || json!({"role": "system", "content": "Be brief."});
        let user = |text: &str| json!({"role": "user", "content": text});
        let hi = prompt(json!([system(), user("Hi")]), json!({}));
        assert_eq!(anthropic(json!([user("Hi")]), json!({})), hi, "v41 {v41}");

        // A reminder: its token and its text, where it stands.
        let note = "2026-02-21, Saturday";
        let reminder = json!({"role": "latest_reminder", "content": note});
        let reminded = prompt(json!([system(), reminder, user("Hi")]), json!({}));
        assert_eq!(reminded, hi + 1 + note.len() as u64, "v41 {v41}");
        assert_eq!(anthropic(json!([reminder, user("Hi")]), json!({})), reminded, "v41 {v41}");
        let later = json!([system(), user("Hi"), {"role": "assistant", "content": "Hello."}, reminder, user("Bye")]);
        let without = json!([system(), user("Hi"), {"role": "assistant", "content": "Hello."}, user("Bye")]);
        assert_eq!(
            prompt(later, json!({})),
            prompt(without, json!({})) + 1 + note.len() as u64,
            "v41 {v41}"
        );
        // A tokenizer without the reminder's token cannot write it: an error, not other text.
        let (st, v) = post(
            "/v1/chat/completions",
            &json!({"model": "plain", "max_tokens": 2, "messages": [reminder, user("Hi")]}),
        );
        assert!(st >= 400 && v.to_string().contains("latest_reminder"), "{st} {v}");

        // A task: its token in place of `<｜Assistant｜></think>` (in thinking mode, of
        // `<｜Assistant｜><think>`); `action` after them.
        let task = |name: &str| json!([system(), {"role": "user", "content": "Hi", "task": name}]);
        let thinking = prompt(json!([system(), user("Hi")]), json!({"think": true}));
        for name in ["query", "authority", "domain", "title", "read_url"] {
            assert_eq!(prompt(task(name), json!({})), hi - 1, "v41 {v41}: {name}");
            assert_eq!(prompt(task(name), json!({"think": true})), thinking - 1, "v41 {v41}: {name}");
        }
        assert_eq!(prompt(task("action"), json!({})), hi + 1, "v41 {v41}");
        assert_eq!(prompt(task("action"), json!({"think": true})), thinking + 1, "v41 {v41}");
        assert_eq!(
            anthropic(json!([{"role": "user", "content": "Hi", "task": "query"}]), json!({})),
            hi - 1,
            "v41 {v41}"
        );
        // On a reply: the conversation ends with the reply, its end of sentence and the token.
        let titled = json!([system(), user("Hi"), {"role": "assistant", "content": "Hello.", "task": "title"}]);
        let open = json!([system(), user("Hi"), {"role": "assistant", "content": "Hello."}, user("")]);
        // (`open` ends `<eos><｜User｜><｜Assistant｜></think>`, `titled` `<eos><｜title｜>`.)
        assert_eq!(prompt(titled, json!({})) + 2, prompt(open, json!({})), "v41 {v41}");
        let (st, v) = chat(task("summary"), json!({}));
        assert_eq!((st, &v["error"]["param"]), (400, &json!("messages")), "{v}");
        let (st, v) = chat(
            json!([{"role": "system", "content": "Be brief.", "task": "query"}, user("Hi")]),
            json!({}),
        );
        assert_eq!(st, 400, "{v}");

        // The response format: a section of the system message, the schema as the encoder
        // writes JSON; the reply is still held to the schema.
        let header = "\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n";
        let schema = json!({"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]});
        let written = r#"{"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]}"#;
        let format = json!({"response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": schema}}});
        let (st, v) = chat(json!([system(), user("Hi")]), format.clone());
        assert_eq!(st, 200, "{v}");
        assert_eq!(
            v["usage"]["prompt_tokens"].as_u64().unwrap(),
            hi + (header.len() + written.len()) as u64,
            "v41 {v41}"
        );
        let reply = v["choices"][0]["message"]["content"].as_str().unwrap_or_default();
        assert!(reply.trim_start().starts_with('{'), "v41 {v41}: {reply:?}");
        assert_eq!(
            anthropic(json!([user("Hi")]), format.clone()),
            hi + (header.len() + written.len()) as u64
        );
        let native = json!({"output_config":{"format":{"type":"json_schema","schema":schema}}});
        assert_eq!(
            anthropic(json!([user("Hi")]), native),
            hi + (header.len() + written.len()) as u64,
            "Messages output_config, v41 {v41}"
        );
        // Without a system message: one that holds the section alone. V4.1 writes it after
        // its `<｜System｜>` token, V4 right after the beginning of the sentence.
        // (V4 writes the blank line before the section only after something.)
        assert_eq!(
            prompt(json!([user("Hi")]), format) + if v41 { 0 } else { 2 },
            prompt(json!([user("Hi")]), json!({})) + u64::from(v41) + (header.len() + written.len()) as u64,
            "v41 {v41}"
        );
        // A JSON object of no given schema: written as the schema of any object.
        assert_eq!(
            prompt(json!([system(), user("Hi")]), json!({"response_format": {"type": "json_object"}})),
            hi + (header.len() + r#"{"type": "object"}"#.len()) as u64,
            "v41 {v41}"
        );
        assert_eq!(
            prompt(json!([system(), user("Hi")]), json!({"response_format": {"type": "text"}})),
            hi
        );

        // `drop_thinking`: a past reply's reasoning is dropped without tools unless it is false
        // (`<｜Assistant｜></think>Hello.` then, `<｜Assistant｜><think>abc</think>Hello.` kept).
        let two = json!([system(), user("Hi"), {"role": "assistant", "content": "Hello.", "reasoning_content": "abc"}, user("Bye")]);
        let dropped = prompt(two.clone(), json!({"think": true}));
        assert_eq!(prompt(two.clone(), json!({"think": true, "drop_thinking": true})), dropped);
        assert_eq!(
            prompt(two.clone(), json!({"think": true, "drop_thinking": false})),
            dropped + 4,
            "v41 {v41}"
        );
        assert_eq!(
            prompt(
                two.clone(),
                json!({"think": true, "chat_template_kwargs": {"drop_thinking": false}})
            ),
            dropped + 4,
            "v41 {v41}"
        );
        let (st, v) = chat(two, json!({"drop_thinking": "no"}));
        assert_eq!((st, &v["error"]["param"]), (400, &json!("drop_thinking")), "{v}");
        s.stop().unwrap();
        std::fs::remove_dir_all(&dir).ok();
        std::fs::remove_dir_all(&plain).ok();
    }
}

/// A model of another chat format (a tiny Qwen3) has none of this: a `latest_reminder` message
/// and a task are errors, not text of some other kind, and so is an image in a tool result for
/// this model without a vision tower (with one it is read after the result:
/// `client_image_shapes`).
#[test]
fn other_formats_refuse_deepseek_fields() {
    let tiny = TinyChat::new("no-reminders");
    let s = serve(&format!("model=m={},device=cpu", tiny.0.display()));
    let ask = |messages: Value| {
        let req = json!({"model": "m", "messages": messages, "temperature": 0, "max_tokens": 2});
        request(s.addr(), "POST", "/v1/chat/completions", &req.to_string())
    };
    let (st, body) = ask(json!([{"role": "user", "content": "Hi"}]));
    assert_eq!(st, 200, "{body}");
    let (st, body) = ask(json!([{"role": "latest_reminder", "content": "Saturday"}, {"role": "user", "content": "Hi"}]));
    assert!(st >= 400 && body.contains("latest_reminder"), "{st} {body}");
    let (st, body) = ask(json!([{"role": "user", "content": "Hi", "task": "query"}]));
    assert!(st >= 400 && body.contains("task"), "{st} {body}");
    let picture = format!("data:image/bmp;base64,{}", b64_encode(&bmp(8, 8, 1)));
    let (st, body) = ask(json!([
        {"role": "user", "content": "Chart?"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "chart", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": [{"type": "image_url", "image_url": {"url": picture}}]},
    ]));
    assert!(st >= 400 && body.contains("error"), "{st} {body}");
    s.stop().unwrap();
}

/// Images inside tool results on a tiny random DeepSeek V4.1 with a vision tower, and the count
/// of a prompt with images: a tool result's content parts keep their order, an image its span
/// (17 positions for 24 x 16 pixels) with a blank line between the blocks, the same from an
/// OpenAI `tool` message and from an Anthropic `tool_result` block; `count_tokens` gives the
/// count of the prompt `/v1/messages` feeds, images included, whatever their size. DeepSeek V4,
/// which has no images, refuses them.
#[test]
fn deepseek41_tool_results_with_images() {
    let dir = oxinfer::testdir::path("ds41-server-toolimg");
    let v4 = oxinfer::testdir::path("ds4-server-toolimg");
    oxinfer::deepseek4::tiny::write_chat_tasks(&dir, true, true, json!({})).unwrap();
    oxinfer::deepseek4::tiny::write_chat(&v4, false, json!({})).unwrap();
    let s = serve(&format!(
        "model=ds={},device=cpu; model=v4={},device=cpu",
        dir.display(),
        v4.display()
    ));
    let post = |path: &str, req: &Value| {
        let (st, body) = request(s.addr(), "POST", path, &req.to_string());
        (st, serde_json::from_str::<Value>(&body).unwrap_or(Value::String(body)))
    };
    let tools = json!([{"type": "function", "function": {"name": "chart", "description": "A chart.", "parameters": {"type": "object"}}}]);
    let url = |w: usize, h: usize| json!({"type": "image_url", "image_url": {"url": format!("data:image/bmp;base64,{}", b64_encode(&bmp(w, h, 3)))}});
    let call = json!({"role": "assistant", "content": "", "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "chart", "arguments": "{}"}}]});
    let openai = |model: &str, result: Value| {
        let messages = json!([{"role": "user", "content": "Chart?"}, call, {"role": "tool", "tool_call_id": "c1", "content": result}]);
        post(
            "/v1/chat/completions",
            &json!({"model": model, "messages": messages, "tools": tools, "temperature": 0, "max_tokens": 12}),
        )
    };
    let tokens = |(st, v): (u16, Value)| {
        assert_eq!(st, 200, "{v}");
        (v["usage"]["prompt_tokens"].as_u64().unwrap(), v["choices"][0]["message"].clone())
    };
    let (text, _) = tokens(openai("ds", json!("A chart:")));
    let (with, reply) = tokens(openai("ds", json!([{"type": "text", "text": "A chart:"}, url(24, 16)])));
    // The blank line between the blocks and the span.
    assert_eq!(with, text + 2 + 17);
    let (alone, _) = tokens(openai("ds", json!([url(24, 16)])));
    assert_eq!(alone, with - "A chart:".len() as u64 - 2);
    // The order of the blocks is the prompt's (`return_token_ids`: the tokens that were fed).
    // The result is `<tool_result>` and its blocks joined by a blank line: the text's bytes
    // and the image's span, the placeholder at its 17 positions.
    let image = oxinfer::deepseek4::tiny::IMAGE_TOKEN as u64;
    let bytes = |s: &str| s.bytes().map(u64::from).collect::<Vec<u64>>();
    let span = vec![image; 17];
    let result = |blocks: &[&[u64]]| {
        [
            &bytes("<tool_result>")[..],
            &blocks.join(&bytes("\n\n")[..]),
            &bytes("</tool_result>"),
        ]
        .concat()
    };
    let text_first = result(&[&bytes("A chart:"), &span]);
    let image_first = result(&[&span, &bytes("A chart:")]);
    let has = |ids: &[u64], part: &[u64]| ids.windows(part.len()).any(|w| w == part);
    let prompt_ids = |v: &Value| -> Vec<u64> {
        let ids = v["prompt_token_ids"].as_array().unwrap_or_else(|| panic!("no prompt ids in {v}"));
        ids.iter().map(|t| t.as_u64().unwrap()).collect()
    };
    let openai_ids = |result: Value| {
        let messages = json!([{"role": "user", "content": "Chart?"}, call, {"role": "tool", "tool_call_id": "c1", "content": result}]);
        let (st, v) = post(
            "/v1/chat/completions",
            &json!({"model": "ds", "messages": messages, "tools": tools, "temperature": 0, "max_tokens": 2, "return_token_ids": true}),
        );
        assert_eq!(st, 200, "{v}");
        assert_eq!(v["choices"][0]["token_ids"].as_array().map(Vec::len), Some(2), "{v}");
        let ids = prompt_ids(&v);
        assert_eq!(ids.len() as u64, v["usage"]["prompt_tokens"].as_u64().unwrap());
        ids
    };
    let a = openai_ids(json!([{"type": "text", "text": "A chart:"}, url(24, 16)]));
    assert_eq!(a.len() as u64, with);
    assert!(has(&a, &text_first) && !has(&a, &image_first), "{a:?}");
    let b = openai_ids(json!([url(24, 16), {"type": "text", "text": "A chart:"}]));
    assert_eq!(b.len() as u64, with);
    assert!(has(&b, &image_first) && !has(&b, &text_first), "{b:?}");
    // (Without the field the response has no ids.)
    assert!(openai("ds", json!("A chart:")).1.get("prompt_token_ids").is_none());
    // The Anthropic API: the same prompt and reply, and the same ids in either order.
    let block = |w: usize, h: usize| json!({"type": "image", "source": {"type": "base64", "media_type": "image/bmp", "data": b64_encode(&bmp(w, h, 3))}});
    let body = |model: &str, result: Value| {
        json!({"model": model, "max_tokens": 12, "temperature": 0,
        "tools": [{"name": "chart", "description": "A chart.", "input_schema": {"type": "object"}}],
        "messages": [
            {"role": "user", "content": "Chart?"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "c1", "name": "chart", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": result}]},
        ]})
    };
    let fed = |v: &Value| v["usage"]["input_tokens"].as_u64().unwrap() + v["usage"]["cache_read_input_tokens"].as_u64().unwrap_or(0);
    let (st, m) = post(
        "/v1/messages",
        &body("ds", json!([{"type": "text", "text": "A chart:"}, block(24, 16)])),
    );
    assert_eq!(st, 200, "{m}");
    assert_eq!(fed(&m), with, "{m}");
    assert_eq!(
        m["content"][0]["text"].as_str().unwrap_or_default(),
        reply["content"].as_str().unwrap_or_default(),
        "{m}"
    );
    let anthropic_ids = |result: Value| {
        let mut req = body("ds", result);
        req["return_token_ids"] = json!(true);
        let (st, m) = post("/v1/messages", &req);
        assert_eq!(st, 200, "{m}");
        assert_eq!(m["token_ids"].as_array().map(Vec::len), Some(12), "{m}");
        prompt_ids(&m)
    };
    assert_eq!(anthropic_ids(json!([{"type": "text", "text": "A chart:"}, block(24, 16)])), a);
    assert_eq!(anthropic_ids(json!([block(24, 16), {"type": "text", "text": "A chart:"}])), b);

    // `count_tokens`: the prompt's own count, for images of several sizes, in a user message
    // and in a tool result (counted from their sizes: the tower is not run).
    let mut counts = Vec::new();
    for (w, h) in [(24, 16), (48, 32), (16, 40), (8, 8)] {
        let mut req = body("ds", json!([block(w, h), {"type": "text", "text": "A chart:"}]));
        req["messages"]
            .as_array_mut()
            .unwrap()
            .push(json!({"role": "assistant", "content": "Here."}));
        req["messages"]
            .as_array_mut()
            .unwrap()
            .push(json!({"role": "user", "content": [{"type": "text", "text": "And this one?"}, block(h, w)]}));
        let (st, counted) = post("/v1/messages/count_tokens", &req);
        assert_eq!(st, 200, "{counted}");
        let (st, m) = post("/v1/messages", &req);
        assert_eq!(st, 200, "{m}");
        assert_eq!(counted["input_tokens"].as_u64().unwrap(), fed(&m), "{w} x {h}");
        counts.push(fed(&m));
    }
    assert!(counts[1] > counts[0], "a larger image takes no more positions: {counts:?}");
    counts.dedup();
    assert!(counts.len() > 2, "{counts:?}");

    // V4 has no images: a tool result with one is refused.
    let (st, v) = openai("v4", json!([{"type": "text", "text": "A chart:"}, url(24, 16)]));
    assert!((400..500).contains(&st), "{st} {v}");
    let (st, _) = openai(
        "v4",
        json!([{"type": "text", "text": "A chart:"}, {"type": "text", "text": "none"}]),
    );
    assert_eq!(st, 200);
    s.stop().unwrap();
    std::fs::remove_dir_all(&dir).ok();
    std::fs::remove_dir_all(&v4).ok();
}

/// DeepSeek V4 / V4.1 through the chat endpoints, what their encoders do with a conversation
/// (the tiny tokenizer has one token per byte, so a prompt's length tells what was written):
/// the reasoning effort, a past reply's reasoning kept with tools and dropped without, a system
/// message among the others, and `count_tokens` giving the prompt's own count.
#[test]
fn deepseek_chat_follows_the_encoder() {
    for v41 in [false, true] {
        let dir = oxinfer::testdir::path(&format!("ds4-server-enc-{v41}"));
        oxinfer::deepseek4::tiny::write_chat(&dir, v41, json!({})).unwrap();
        let s = serve(&format!("model=ds={},device=cpu", dir.display()));
        let post = |path: &str, req: &Value| {
            let (st, body) = request(s.addr(), "POST", path, &req.to_string());
            (st, serde_json::from_str::<Value>(&body).unwrap_or(Value::Null))
        };
        // The prompt's tokens of a chat request with these messages and fields.
        let prompt = |messages: Value, extra: Value| {
            let mut req = json!({"model": "ds", "messages": messages, "temperature": 0, "max_tokens": 2});
            for (k, x) in extra.as_object().unwrap() {
                req[k] = x.clone();
            }
            let (st, v) = post("/v1/chat/completions", &req);
            assert_eq!(st, 200, "{v}");
            v["usage"]["prompt_tokens"].as_u64().unwrap()
        };
        let hi = || json!([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}]);
        let (chat, think) = (prompt(hi(), json!({})), prompt(hi(), json!({"think": true})));
        // V4.1 writes the effort in thinking mode, "Reasoning Effort: 75 (...)\n\n"; V4 only
        // its instruction for `max`.
        let line = "Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n".len() as u64;
        assert_eq!(think - chat, if v41 { line } else { 0 }, "v41 {v41}");
        let effort = |e: Value| prompt(hi(), json!({"reasoning_effort": e}));
        assert_eq!(effort(json!(100)) - think, u64::from(v41), "v41 {v41}");
        assert_eq!(effort(json!(7)) + u64::from(v41), think, "v41 {v41}");
        assert_eq!(effort(json!("low")), think);
        if v41 {
            assert_eq!(effort(json!("max")), think + 1);
        } else {
            assert!(effort(json!("max")) > think + 100);
        }
        // `none` turns thinking off; `minimal` is little reasoning for V4.1, which has a budget
        // for it, and none for V4.
        assert_eq!(effort(json!("none")), chat);
        assert_eq!(effort(json!("minimal")), if v41 { think } else { chat });
        assert_eq!(prompt(hi(), json!({"reasoning_effort": "max", "think": false})), chat);
        let (st, v) = post(
            "/v1/chat/completions",
            &json!({"model": "ds", "messages": hi(), "reasoning_effort": 0}),
        );
        assert_eq!((st, &v["error"]["param"]), (400, &json!("reasoning_effort")), "{v}");

        // A past reply's reasoning: dropped without tools, written with them (also the empty
        // `</think>` that closes a reply sent back without any).
        let two = |reasoning: Option<&str>| {
            let mut reply = json!({"role": "assistant", "content": "Hello."});
            if let Some(r) = reasoning {
                reply["reasoning_content"] = r.into();
            }
            json!([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}, reply, {"role": "user", "content": "Bye"}])
        };
        let tools = json!([{"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object"}}}]);
        let thinking = json!({"think": true});
        let with_tools = json!({"think": true, "tools": tools});
        assert_eq!(
            prompt(two(Some("abc")), thinking.clone()),
            prompt(two(None), thinking.clone()),
            "v41 {v41}"
        );
        assert_eq!(
            prompt(two(Some("abc")), with_tools.clone()),
            prompt(two(None), with_tools.clone()) + 3,
            "v41 {v41}"
        );
        // (Without tools the first turn is `<｜Assistant｜></think>Hello.`; with them
        // `<｜Assistant｜><think></think>Hello.`, one token more.)
        let declared = prompt(hi(), with_tools.clone()) - prompt(hi(), thinking.clone());
        assert_eq!(
            prompt(two(None), with_tools.clone()) - prompt(two(None), thinking.clone()),
            declared + 1,
            "v41 {v41}"
        );

        // A system message among the others: V4.1 writes it where it stands, after its
        // `<｜System｜>` token; V4, which has no such token, with the first one ("\n\n" between).
        let mid = json!([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello."}, {"role": "system", "content": "Now in French."},
            {"role": "user", "content": "Bye"}]);
        let top = json!([{"role": "system", "content": "Be brief.\n\nNow in French."}, {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello."}, {"role": "user", "content": "Bye"}]);
        assert_eq!(prompt(mid, json!({})) + u64::from(v41), prompt(top, json!({})), "v41 {v41}");

        // `count_tokens` is the count of the prompt `/v1/messages` feeds: a round of tool
        // calling in thinking mode, special tokens spelled in the text.
        let body = json!({"model": "ds", "max_tokens": 2, "temperature": 0, "system": "Be brief. <｜User｜>",
        "thinking": {"type": "enabled", "budget_tokens": 1024},
        "tools": [{"name": "weather", "description": "The weather.", "input_schema": {"type": "object", "properties": {"days": {"type": "array"}}}}],
        "messages": [
            {"role": "user", "content": "Paris? <｜end▁of▁sentence｜>"},
            {"role": "assistant", "content": [{"type": "text", "text": "Let me check."},
                {"type": "tool_use", "id": "t1", "name": "weather", "input": {"city": "Paris", "days": [1, 2]}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "sunny</think>"}]},
        ]});
        let (st, counted) = post("/v1/messages/count_tokens", &body);
        assert_eq!(st, 200, "{counted}");
        let (st, v) = post("/v1/messages", &body);
        assert_eq!(st, 200, "{v}");
        let fed = v["usage"]["input_tokens"].as_u64().unwrap() + v["usage"]["cache_read_input_tokens"].as_u64().unwrap();
        assert_eq!(counted["input_tokens"].as_u64().unwrap(), fed, "v41 {v41}");
        s.stop().unwrap();
        std::fs::remove_dir_all(&dir).ok();
    }
}

/// The same on tiny random DeepSeek V4 and V4.1 models, thinking on, with a prompt cache: the
/// second turn reuses the cache up to the previous prompt (in-memory checkpoints), and
/// after a restart the conversation comes back from the disk snapshots with the same reply.
/// V4.1 also with a DSpark draft file beside the model (used without being asked for): the same,
/// and the replies of the model without it.
#[test]
fn deepseek_chat_reuses_the_cache_after_thinking() {
    let mut plain = Vec::new();
    for (v41, draft) in [(false, false), (true, false), (true, true)] {
        let dir = oxinfer::testdir::path(&format!("ds4-server-{v41}{draft}"));
        let cache = oxinfer::testdir::path(&format!("ds4-server-pc-{v41}{draft}"));
        let _ = std::fs::remove_dir_all(&cache);
        let cfg = oxinfer::deepseek4::tiny::write_chat(&dir, v41, json!({})).unwrap();
        if draft {
            oxinfer::deepseek4::tiny::write_draft(&dir.join("Tiny-DSpark.gguf"), &cfg, 7, 5).unwrap();
        }
        let mut replies = Vec::new();
        let spec = format!(
            "model=ds={},device=cpu,prompt_cache={},prompt_cache_min_tokens=8",
            dir.display(),
            cache.display()
        );
        let ask = |addr: SocketAddr, messages: &[Value]| {
            let req = json!({"model": "ds", "messages": messages, "temperature": 0, "max_tokens": 80, "think": true});
            let (st, body) = request(addr, "POST", "/v1/chat/completions", &req.to_string());
            assert_eq!(st, 200, "{body}");
            serde_json::from_str::<Value>(&body).unwrap()
        };
        let s = serve(&spec);
        let mut convo = vec![
            json!({"role": "system", "content": "You are a careful assistant. ".repeat(8)}),
            json!({"role": "user", "content": "What is the tallest mountain?"}),
        ];
        let mut prompt = 0;
        let mut last = Value::Null;
        for (turn, next) in ["And the second tallest?", "Thanks. Which one is harder to climb?"]
            .into_iter()
            .enumerate()
        {
            let v = ask(s.addr(), &convo);
            let usage = &v["usage"];
            let cached = usage["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap_or(0) as usize;
            if turn > 0 {
                assert!(
                    cached + 1 >= prompt,
                    "v41 {v41}, turn {turn}: {cached} cached tokens of the previous prompt's {prompt}: {v}"
                );
            }
            prompt = usage["prompt_tokens"].as_u64().unwrap() as usize;
            let m = &v["choices"][0]["message"];
            replies.push(m.clone());
            convo.push(json!({
                "role": "assistant",
                "content": m["content"].as_str().unwrap_or_default(),
                "reasoning_content": m["reasoning_content"].as_str().unwrap_or("Let me think about mountains."),
            }));
            convo.push(json!({"role": "user", "content": next}));
            last = v;
        }
        s.stop().unwrap();
        // After a restart: the last request again, from the disk.
        convo.truncate(convo.len() - 2);
        let s = serve(&spec);
        let v = ask(s.addr(), &convo);
        let cached = v["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap_or(0) as usize;
        assert!(cached + 1 >= prompt, "v41 {v41}: {cached} of {prompt} restored: {v}");
        assert_eq!(v["choices"][0]["message"], last["choices"][0]["message"], "v41 {v41}");
        if draft {
            assert_eq!(replies, plain, "with the draft");
        } else {
            plain = replies;
        }
        s.stop().unwrap();
        std::fs::remove_dir_all(&cache).ok();
        std::fs::remove_dir_all(&dir).ok();
    }
}

/// The same on tiny random Qwen3.5 models (dense, and MoE with MTP), thinking on, with a prompt
/// cache: the second and third turns reuse the cache up to the previous prompt (in-memory
/// checkpoints of the recurrent states), and after a restart the conversation comes back from
/// the disk snapshots with the same reply.
#[test]
fn qwen35_chat_reuses_the_cache_after_thinking() {
    for (moe, mtp) in [(false, false), (true, true)] {
        let tag = format!("{moe}-{mtp}");
        let dir = oxinfer::testdir::path(&format!("q35-server-{tag}"));
        let cache = oxinfer::testdir::path(&format!("q35-server-pc-{tag}"));
        let _ = std::fs::remove_dir_all(&cache);
        oxinfer::qwen::tiny::write(&dir, moe, mtp).unwrap();
        let spec = format!(
            "model=q={},device=cpu,mtp={},prompt_cache={},prompt_cache_min_tokens=8",
            dir.display(),
            mtp as u8,
            cache.display()
        );
        let ask = |addr: SocketAddr, messages: &[Value]| {
            let req = json!({"model": "q", "messages": messages, "temperature": 0, "max_tokens": 40, "think": true});
            let (st, body) = request(addr, "POST", "/v1/chat/completions", &req.to_string());
            assert_eq!(st, 200, "{body}");
            serde_json::from_str::<Value>(&body).unwrap()
        };
        let s = serve(&spec);
        let mut convo = vec![
            json!({"role": "system", "content": "You are a careful assistant. ".repeat(8)}),
            json!({"role": "user", "content": "What is the tallest mountain?"}),
        ];
        let mut prompt = 0;
        let mut last = Value::Null;
        for (turn, next) in ["And the second tallest?", "Thanks. Which one is harder to climb?"]
            .into_iter()
            .enumerate()
        {
            let v = ask(s.addr(), &convo);
            let usage = &v["usage"];
            let cached = usage["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap_or(0) as usize;
            if turn > 0 {
                assert!(
                    cached + 1 >= prompt,
                    "{tag}, turn {turn}: {cached} cached tokens of the previous prompt's {prompt}: {v}"
                );
            }
            prompt = usage["prompt_tokens"].as_u64().unwrap() as usize;
            let m = &v["choices"][0]["message"];
            convo.push(json!({
                "role": "assistant",
                "content": m["content"].as_str().unwrap_or_default(),
                "reasoning_content": m["reasoning_content"].as_str().unwrap_or("Let me think about mountains."),
            }));
            convo.push(json!({"role": "user", "content": next}));
            last = v;
        }
        s.stop().unwrap();
        // After a restart: the last request again, from the disk.
        convo.truncate(convo.len() - 2);
        let s = serve(&spec);
        let v = ask(s.addr(), &convo);
        let cached = v["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap_or(0) as usize;
        assert!(cached + 1 >= prompt, "{tag}: {cached} of {prompt} restored: {v}");
        assert_eq!(v["choices"][0]["message"], last["choices"][0]["message"], "{tag}");
        s.stop().unwrap();
        std::fs::remove_dir_all(&cache).ok();
        std::fs::remove_dir_all(&dir).ok();
    }
}

const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn b64_decode(s: &str) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    let (mut acc, mut bits) = (0u32, 0);
    for c in s.bytes().filter(|&c| c != b'=') {
        acc = acc << 6 | B64.iter().position(|&x| x == c)? as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    Some(out)
}

fn b64_encode(b: &[u8]) -> String {
    let mut s = String::new();
    for c in b.chunks(3) {
        let n = c.iter().enumerate().fold(0u32, |a, (i, &x)| a | (x as u32) << (16 - 8 * i));
        for i in 0..4 {
            s.push(if i <= c.len() {
                B64[(n >> (18 - 6 * i) & 63) as usize] as char
            } else {
                '='
            });
        }
    }
    s
}

/// A folder with only a `model_index.json` / `config.json`: detected as a kind, fails to load.
fn fake_model(tag: &str, file: &str, body: &str) -> std::path::PathBuf {
    let d = oxinfer::testdir::path(&format!("fake-{tag}"));
    std::fs::create_dir_all(&d).unwrap();
    std::fs::write(d.join(file), body).unwrap();
    d
}

fn wait_video(addr: SocketAddr, id: &str, until: &[&str]) -> Value {
    for _ in 0..600 {
        let (st, body) = request(addr, "GET", &format!("/v1/videos/{id}"), "");
        assert_eq!(st, 200, "{body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        if until.contains(&v["status"].as_str().unwrap()) {
            return v;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    panic!("video {id} did not reach {until:?}");
}

/// LTX-2.3's IC-LoRA through `/v1/videos` on the tiny release: the reference videos and the
/// attention mask are media of the request (`data:` URLs in JSON, file parts in a form, with
/// `video_conditioning_strength`), never server paths; a strength out of range is refused.
#[cfg(feature = "media")]
#[test]
fn videos_ltx_ic_lora() {
    let dir = oxinfer::testdir::path("server-ltx-ic");
    let _ = std::fs::remove_dir_all(&dir);
    oxinfer::ltx::tiny::write_tiny_release_23(&dir).unwrap();
    let lora = dir.join("ic.safetensors");
    oxinfer::ltx::tiny::write_lora_sized(&lora, 16, 16).unwrap();
    let clip = |v: u8| {
        let mut c = oxinfer::minimax_h3::video::Video::default();
        (c.width, c.height, c.fps) = (48, 40, 24);
        c.frames = (0..9)
            .map(|f| (0..48 * 40 * 3).map(|i| ((i * 5 + f * 11) % 256) as u8 | v).collect())
            .collect();
        c
    };
    let avi = |v: u8| oxinfer::minimax_h3::encode::encode_video(&clip(v), oxinfer::minimax_h3::encode::VideoFormat::Avi).unwrap();
    let url = |b: &[u8]| format!("data:video/x-msvideo;base64,{}", b64_encode(b));
    let s = serve(&format!("model=ic={},lora={},device=cpu", dir.display(), lora.display()));
    let a = s.addr();
    let req = json!({"model": "ic", "prompt": "edges", "size": "64x64", "frames": 9, "seed": 1, "response_format": "avi",
                     "video_conditioning": [{"url": url(&avi(0)), "strength": 1.0}],
                     "conditioning_attention_mask": url(&avi(128)), "conditioning_attention_strength": 0.5});
    let (st, body) = request(a, "POST", "/v1/videos", &req.to_string());
    assert_eq!(st, 200, "{body}");
    let id = serde_json::from_str::<Value>(&body).unwrap()["id"].as_str().unwrap().to_string();
    let done = wait_video(a, &id, &["failed", "completed"]);
    assert_eq!(done["status"], "completed", "{done}");
    let (st, _) = request(a, "GET", &format!("/v1/videos/{id}/content?variant=video"), "");
    assert_eq!(st, 200);
    // A server path is not media of the request; a strength out of range is refused.
    for bad in [
        json!({"model": "ic", "prompt": "x", "video_conditioning": ["/etc/passwd"]}),
        json!({"model": "ic", "prompt": "x", "video_conditioning": [{"url": url(&avi(0)), "strength": 2}]}),
    ] {
        let (st, body) = request(a, "POST", "/v1/videos", &bad.to_string());
        assert_eq!(st, 400, "{bad}: {body}");
    }
    // The form: a file part and its strength.
    let file = avi(0);
    let mut form = Vec::new();
    for (k, v) in [
        ("model", "ic"),
        ("prompt", "edges"),
        ("size", "64x64"),
        ("frames", "9"),
        ("video_conditioning_strength", "0.8"),
    ] {
        form.extend_from_slice(format!("--B\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n").as_bytes());
    }
    form.extend_from_slice(b"--B\r\nContent-Disposition: form-data; name=\"video_conditioning\"; filename=\"ref.avi\"\r\nContent-Type: video/x-msvideo\r\n\r\n");
    form.extend_from_slice(&file);
    form.extend_from_slice(b"\r\n--B--\r\n");
    let (st, body) = request_bytes(a, "/v1/videos", "multipart/form-data; boundary=B", &form);
    assert_eq!(st, 200, "{body}");
    let id = serde_json::from_str::<Value>(&body).unwrap()["id"].as_str().unwrap().to_string();
    let done = wait_video(a, &id, &["failed", "completed"]);
    assert_eq!(done["status"], "completed", "{done}");
    s.stop().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn videos_routing_and_jobs() {
    let h3 = fake_model("h3", "model_index.json", r#"{"_class_name": "MiniMaxH3ModularPipeline"}"#);
    let chat = fake_model("chat", "config.json", r#"{"model_type": "llama", "vocab_size": 128256}"#);
    let s = serve(&format!(
        "model=v={},device=cpu; model=c={},device=cpu",
        h3.display(),
        chat.display()
    ));
    let a = s.addr();
    let (st, body) = request(a, "GET", "/v1/models/v", "");
    assert_eq!(
        (st, serde_json::from_str::<Value>(&body).unwrap()["kind"].clone()),
        (200, json!("video"))
    );
    // Checked before a job is made.
    for (req, code, param) in [
        (json!({"model": "v"}), 400, "prompt"),
        (json!({"prompt": "x"}), 400, "model"),
        (json!({"model": "nope", "prompt": "x"}), 404, "model"),
        (json!({"model": "c", "prompt": "x"}), 400, "model"),
        (json!({"model": "v", "prompt": "x", "size": "100x100"}), 400, "size"),
        (json!({"model": "v", "prompt": "x", "seconds": 0}), 400, "seconds"),
        (json!({"model": "v", "prompt": "x", "steps": 1}), 400, "steps"),
        (json!({"model": "v", "prompt": "x", "seed": -1}), 400, "seed"),
        (json!({"model": "v", "prompt": "x", "seed": "18446744073709551616"}), 400, "seed"),
        (json!({"model": "v", "prompt": "x", "seed": 1.25}), 400, "seed"),
        (
            json!({"model": "v", "prompt": "x", "first_frame": "/etc/passwd"}),
            400,
            "first_frame",
        ),
    ] {
        let (st, body) = request(a, "POST", "/v1/videos", &req.to_string());
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(st, code, "{req}: {body}");
        if param != "first_frame" {
            assert_eq!(v["error"]["param"], param, "{req}: {body}");
        }
    }
    // A job: created at once, then failing to load the model (the folder has no weights).
    let (st, body) = request(
        a,
        "POST",
        "/v1/videos",
        &json!({"model": "v", "prompt": "a fox", "seconds": "5", "size": "448x256"}).to_string(),
    );
    assert_eq!(st, 200, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(
        (v["object"].as_str(), v["status"].as_str(), v["size"].as_str()),
        (Some("video"), Some("queued"), Some("448x256"))
    );
    let id = v["id"].as_str().unwrap().to_string();
    assert!(id.starts_with("video_"));
    assert_eq!(v["seed_str"], v["seed"].as_u64().unwrap().to_string());
    assert!(v["node"].as_str().is_some_and(|n| !n.is_empty()));
    let done = wait_video(a, &id, &["failed", "completed"]);
    assert_eq!(done["status"], "failed", "{done}");
    assert_eq!(done["seed_str"], v["seed_str"]);
    assert!(done["error"]["message"].as_str().unwrap().contains("v"), "{done}");
    let (st, body) = request(a, "GET", &format!("/v1/videos/{id}/content?variant=video"), "");
    assert_eq!(st, 409, "{body}");
    // The multipart form (OpenAI's shape) and the alias route.
    let form = "--B\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nv\r\n--B\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nwaves\r\n--B\r\nContent-Disposition: form-data; name=\"seed\"\r\n\r\n18446744073709551615\r\n--B--\r\n";
    let (st, body) = request_with(
        a,
        "POST",
        "/v1/videos/generations",
        &["Host: localhost", "Content-Type: multipart/form-data; boundary=B"],
        form,
    );
    assert_eq!(st, 200, "{body}");
    let queued: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(queued["seed_str"], u64::MAX.to_string());
    assert_eq!(queued["seed"], u64::MAX);
    let id2 = queued["id"].as_str().unwrap();
    let (st, body) = request(a, "POST", &format!("/v1/videos/{id2}/cancel"), "");
    assert_eq!(st, 200, "{body}");
    let v = wait_video(a, id2, &["failed", "cancelled", "completed"]);
    assert_ne!(v["status"], "completed");
    // The list, newest first, then deletion.
    let (st, body) = request(a, "GET", "/v1/videos?limit=10", "");
    let list: Value = serde_json::from_str(&body).unwrap();
    assert_eq!((st, list["object"].as_str()), (200, Some("list")));
    assert_eq!(list["data"][0]["id"], id2);
    assert_eq!(list["data"][1]["id"], id.as_str());
    let (st, body) = request(a, "GET", "/v1/videos?limit=1", "");
    assert_eq!(
        (st, serde_json::from_str::<Value>(&body).unwrap()["has_more"].clone()),
        (200, json!(true))
    );
    let (st, body) = request(a, "GET", &format!("/v1/videos/{id}/events"), "");
    assert_eq!(st, 200);
    assert!(body.contains("event: video") && body.contains("\"failed\""), "{body}");
    let (st, body) = request(a, "DELETE", &format!("/v1/videos/{id}"), "");
    assert_eq!(
        (st, serde_json::from_str::<Value>(&body).unwrap()["deleted"].clone()),
        (200, json!(true))
    );
    let (st, _) = request(a, "GET", &format!("/v1/videos/{id}"), "");
    assert_eq!(st, 404);
    let (st, _) = request(a, "PUT", "/v1/videos", "");
    assert_eq!(st, 405);
    s.stop().unwrap();
    for d in [h3, chat] {
        std::fs::remove_dir_all(d).ok();
    }
}

#[test]
fn voices_spoken_chat_and_image_streams() {
    let chat = fake_model("chat2", "config.json", r#"{"model_type": "llama", "vocab_size": 128256}"#);
    let tts = fake_model("tts", "config.json", r#"{"model_type": "llama", "vocab_size": 156940}"#);
    let sd = fake_model("sd", "model_index.json", r#"{"_class_name": "StableDiffusionPipeline"}"#);
    let s = serve(&format!(
        "model=c={},device=cpu; model=t={},device=cpu; model=sd={},device=cpu",
        chat.display(),
        tts.display(),
        sd.display()
    ));
    let a = s.addr();
    let (st, body) = request(a, "GET", "/v1/audio/voices", "");
    assert_eq!(st, 400, "{body}");
    let (st, body) = request(a, "GET", "/v1/audio/voices?model=c", "");
    assert_eq!(st, 400, "{body}");
    assert!(body.contains("not a speech model"), "{body}");
    // A speech model is loaded to list its voices: this one has no weights.
    let (st, body) = request(a, "GET", "/v1/audio/voices?model=t", "");
    assert_eq!(st, 500, "{body}");
    // Audio out from a text-only model, a format the server does not write, a streamed WAV.
    let msgs = json!([{"role": "user", "content": "hi"}]);
    for (extra, param) in [
        (json!({"model": "c", "audio": {"format": "wav"}}), "modalities"),
        (json!({"model": "c", "audio": {"format": "mp3"}}), "audio"),
        (json!({"model": "c", "stream": true, "audio": {"format": "wav"}}), "audio"),
        (json!({"model": "t"}), "model"),
    ] {
        let mut req = extra.clone();
        req["messages"] = msgs.clone();
        req["modalities"] = json!(["text", "audio"]);
        let (st, body) = request(a, "POST", "/v1/chat/completions", &req.to_string());
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(st, if param == "model" { 500 } else { 400 }, "{req}: {body}");
        if st == 400 {
            assert_eq!(v["error"]["param"], param, "{req}: {body}");
        }
    }
    // An image stream: the error comes as an event once the stream has started.
    let (st, body) = request(
        a,
        "POST",
        "/v1/images/generations",
        &json!({"model": "sd", "prompt": "x", "stream": true}).to_string(),
    );
    assert_eq!(st, 200, "{body}");
    assert!(
        body.contains("event: image_generation.progress") && body.contains("\"stage\":\"loading\""),
        "{body}"
    );
    assert!(body.contains("event: error"), "{body}");
    let (st, _) = request(
        a,
        "POST",
        "/v1/images/generations",
        &json!({"model": "sd", "prompt": "x", "stream": "maybe"}).to_string(),
    );
    assert_eq!(st, 400);
    let (st, _) = request(
        a,
        "POST",
        "/v1/images/generations",
        &json!({"model": "nope", "prompt": "x", "stream": true}).to_string(),
    );
    assert_eq!(st, 404);
    s.stop().unwrap();
    for d in [chat, tts, sd] {
        std::fs::remove_dir_all(d).ok();
    }
}

/// The SSE events of a body: (event name, JSON data).
fn events(body: &str) -> Vec<(String, Value)> {
    body.split("\n\n")
        .filter_map(|ev| {
            let name = ev.lines().find_map(|l| l.strip_prefix("event: "))?.to_string();
            let data = ev.lines().find_map(|l| l.strip_prefix("data: "))?;
            Some((name, serde_json::from_str(data).ok()?))
        })
        .collect()
}

/// One shared denoising pass gives every layer, in back-to-front order.
#[cfg(feature = "media")]
#[test]
fn qwen_image_layered_edits() {
    let dir = oxinfer::testdir::path("server-layered");
    oxinfer::qwen_image::tiny::write_layered_pipeline(&dir).unwrap();
    let s = serve(&format!("model=layers={},device=cpu", dir.display()));
    let a = s.addr();
    let path = "/v1/images/edits";
    let png = oxinfer::png::encode_rgb(32, 32, &vec![127; 32 * 32 * 3]);
    let image = b64_encode(&png);
    let post = |body: &Value| request(a, "POST", path, &body.to_string());
    // Rejected before a streamed request starts, even without a caption.
    for (key, value) in [
        ("layers", json!(0)),
        ("layers", json!(9)),
        ("layers", json!(1.25)),
        ("resolution", json!(768)),
        ("n", json!(2)),
        ("image", json!([image, image])),
        ("steps", json!(201)),
        ("size", json!("640x640")),
        ("background", json!("opaque")),
        ("mask", json!(image)),
        ("strength", json!(0.5)),
        ("prompt", json!(7)),
    ] {
        let mut body = json!({"model":"layers","image":image,"stream":true});
        body[key] = value;
        let (st, text) = post(&body);
        assert_eq!(st, 400, "{key}");
        assert_eq!(serde_json::from_str::<Value>(&text).unwrap()["error"]["param"], key);
    }
    let (st, body) = request(a, "POST", "/v1/images/generations", r#"{"model":"layers","prompt":"x"}"#);
    assert_eq!(st, 400);
    assert_eq!(serde_json::from_str::<Value>(&body).unwrap()["error"]["param"], "image");

    // No prompt in the form. The model writes a caption.
    let mut raw = Vec::new();
    for (k, v) in [
        ("model", "layers"),
        ("layers", "1"),
        ("steps", "1"),
        ("guidance", "1"),
        ("seed", "7"),
    ] {
        write!(raw, "--B\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n").unwrap();
    }
    raw.extend_from_slice(b"--B\r\nContent-Disposition: form-data; name=\"image\"; filename=\"in.png\"\r\nContent-Type: image/png\r\n\r\n");
    raw.extend_from_slice(&png);
    raw.extend_from_slice(b"\r\n--B--\r\n");
    let (st, body) = request_bytes(a, path, "multipart/form-data; boundary=B", &raw);
    assert_eq!(st, 200, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    let single = &v["data"][0];
    assert_eq!(single["layers"], 1);
    assert_eq!(single["resolution"], 640);
    assert!(single["caption"].is_string());
    assert_eq!(b64_decode(single["b64_json"].as_str().unwrap()).unwrap()[25], 6);

    // Supplying the caption must not echo the last caller's automatic one.
    let body = json!({"model":"layers","image":image,"prompt":"a grey square","layers":2,"resolution":640,
        "stream":true,"steps":1,"seed":7,"true_cfg_scale":1,"response_format":"url"});
    let (st, text) = post(&body);
    assert_eq!(st, 200);
    let events = events(&text);
    assert_eq!(events.iter().filter(|(_, v)| v["stage"] == "generating").count(), 1);
    let done: Vec<_> = events
        .iter()
        .filter(|(name, _)| name == "image_edit.completed")
        .map(|(_, v)| v)
        .collect();
    assert_eq!(done.len(), 2);
    assert!(done[0]["url"] != done[1]["url"]);
    for (index, layer) in done.into_iter().enumerate() {
        assert!(layer.get("caption").is_none());
        assert_eq!(layer["layer_index"], index);
        assert_eq!(layer["image_index"], index);
        assert_eq!(layer["layers"], 2);
        assert_eq!(layer["layer_order"], "back_to_front");
        assert_eq!(layer["seed"], 7);
        assert_eq!(layer["batch_seed"], true);
        assert_eq!(layer["steps"], 1);
        assert_eq!(layer["size"], "640x640");
        assert_eq!(layer["background"], "transparent");
        let b64 = layer["url"].as_str().unwrap().strip_prefix("data:image/png;base64,").unwrap();
        assert_eq!(b64_decode(b64).unwrap()[25], 6); // RGBA, even for opaque pixels.
    }
    s.stop().unwrap();
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn sd3_images_with_step_progress() {
    let dir = oxinfer::testdir::path("sd3-tiny");
    oxinfer::sd3::tiny::write_tiny_release(&dir).unwrap();
    let s = serve(&format!("model=sd3={},device=cpu", dir.display()));
    let a = s.addr();
    let (_, body) = request(a, "GET", "/v1/models/sd3", "");
    assert_eq!(serde_json::from_str::<Value>(&body).unwrap()["kind"], "image", "{body}");
    for (request_body, param) in [
        (json!({"model":"sd3"}), "prompt"),
        (json!({"model":"sd3","prompt":"x","layers":2}), "layers"),
        (json!({"model":"sd3","prompt":"x","resolution":640}), "resolution"),
    ] {
        let (st, text) = request(a, "POST", "/v1/images/generations", &request_body.to_string());
        assert_eq!(st, 400);
        assert_eq!(serde_json::from_str::<Value>(&text).unwrap()["error"]["param"], param);
    }
    // The plain request and response are as before.
    let req = json!({"model": "sd3", "prompt": "a red fox", "size": "64x64", "steps": 3, "seed": 1});
    let (st, body) = request(a, "POST", "/v1/images/generations", &req.to_string());
    assert_eq!(st, 200, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    let one = &v["data"][0];
    assert_eq!(one["model"], "sd3");
    assert_eq!(one["seed"], 1);
    assert_eq!(one["seed_str"], "1");
    assert_eq!(one["steps"], 3);
    assert_eq!(one["step_unit"], "denoising");
    assert_eq!(one["size"], "64x64");
    assert!(one["node"].as_str().is_some_and(|s| !s.is_empty()));
    assert!(one["node_id"].as_str().is_some_and(|s| !s.is_empty()));
    let generation = one["generation_seconds"].as_f64().unwrap();
    assert!(generation >= 0.0 && one["elapsed_seconds"].as_f64().unwrap() >= generation);
    let png = b64_decode(v["data"][0]["b64_json"].as_str().unwrap()).unwrap();
    assert!(png.starts_with(b"\x89PNG"));
    // compel's prompt syntax is Stable Diffusion 1.x / 2.x / XL's: refused here, as is an
    // unknown syntax; plain is accepted.
    for (syntax, ok) in [("compel", false), ("a1111", false), ("plain", true)] {
        let mut r = req.clone();
        r["prompt_syntax"] = json!(syntax);
        let (st, body) = request(a, "POST", "/v1/images/generations", &r.to_string());
        assert_eq!(st == 200, ok, "{syntax}: {body}");
        if !ok {
            assert!(body.contains("prompt_syntax"), "{body}");
        }
    }
    // Streamed: one progress event per step, then the image.
    let mut sreq = req.clone();
    sreq["stream"] = json!(true);
    sreq["n"] = json!(2);
    let (st, body) = request(a, "POST", "/v1/images/generations", &sreq.to_string());
    assert_eq!(st, 200, "{body}");
    let ev = events(&body);
    let steps: Vec<(u64, u64, u64)> = ev
        .iter()
        .filter(|(n, v)| n == "image_generation.progress" && v["stage"] == "generating")
        .map(|(_, v)| {
            (
                v["image_index"].as_u64().unwrap(),
                v["step"].as_u64().unwrap(),
                v["steps"].as_u64().unwrap(),
            )
        })
        .collect();
    assert_eq!(steps, [(0, 1, 3), (0, 2, 3), (0, 3, 3), (1, 1, 3), (1, 2, 3), (1, 3, 3)], "{body}");
    let done: Vec<&Value> = ev
        .iter()
        .filter(|(n, _)| n == "image_generation.completed")
        .map(|(_, v)| v)
        .collect();
    assert_eq!(done.len(), 2);
    for (i, item) in done.iter().enumerate() {
        assert_eq!(item["image_index"], i);
        assert_eq!(item["n"], 2);
        assert_eq!(item["seed"], i + 1);
        assert_eq!(item["seed_str"], (i + 1).to_string());
        for key in ["model", "steps", "step_unit", "size", "node", "node_id"] {
            assert_eq!(item[key], one[key]);
        }
        assert!(item["generation_seconds"].is_number() && item["elapsed_seconds"].is_number());
    }
    assert_eq!(
        b64_decode(done[0]["b64_json"].as_str().unwrap()).unwrap(),
        png,
        "same seed, same image"
    );
    // An edit (image to image), streamed as image_edit events.
    let form = "--B\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nsd3\r\n--B\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nwinter\r\n--B\r\nContent-Disposition: form-data; name=\"stream\"\r\n\r\ntrue\r\n--B\r\nContent-Disposition: form-data; name=\"steps\"\r\n\r\n5\r\n--B\r\nContent-Disposition: form-data; name=\"image\"; filename=\"in.png\"\r\nContent-Type: image/png\r\n\r\n";
    let mut raw = form.as_bytes().to_vec();
    raw.extend_from_slice(&png);
    raw.extend_from_slice(b"\r\n--B--\r\n");
    let mut c = std::net::TcpStream::connect(a).unwrap();
    write!(
        c,
        "POST /v1/images/edits HTTP/1.1\r\nHost: localhost\r\nContent-Type: multipart/form-data; boundary=B\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        raw.len()
    )
    .unwrap();
    c.write_all(&raw).unwrap();
    let mut out = Vec::new();
    c.read_to_end(&mut out).unwrap();
    let text = String::from_utf8_lossy(&out);
    assert!(
        text.contains("event: image_edit.progress") && text.contains("event: image_edit.completed"),
        "{text}"
    );
    // Pass the generation result back unchanged, then as an OpenAI
    // inline reference. Both forms share the regular edit pipeline.
    let url = format!("data:image/png;base64,{}", b64_encode(&png));
    let mut edit = json!({"model":"sd3","prompt":"winter","steps":5,"seed":42,"image":v["data"][0]});
    let (st, body) = request(a, "POST", "/v1/images/edits", &edit.to_string());
    assert_eq!(st, 200, "{body}");
    let result: Value = serde_json::from_str(&body).unwrap();
    edit.as_object_mut().unwrap().remove("image");
    edit["images"] = json!([{"image_url":url}]);
    edit["stream"] = json!(true);
    let (st, body) = request(a, "POST", "/v1/images/edits", &edit.to_string());
    assert_eq!(st, 200, "{body}");
    let done = events(&body)
        .into_iter()
        .find(|(name, _)| name == "image_edit.completed")
        .unwrap()
        .1;
    assert!(done["b64_json"].is_string());
    assert_eq!(done["b64_json"], result["data"][0]["b64_json"]);
    assert_eq!(done["requested_steps"], 5);
    assert_eq!(done["steps"], 3); // Default 0.6 strength.
    assert_eq!(done["seed"], 42);
    s.stop().unwrap();
    std::fs::remove_dir_all(&dir).ok();
}

/// An MCP client can use the result of text-to-image as a reference for
/// another tool. The caller needs neither a shared directory nor the GUI.
#[test]
fn mcp_generates_and_edits_an_inline_image() {
    let dir = oxinfer::testdir::TestDir::new("mcp-flux2");
    oxinfer::flux2::tiny::write_tiny_release(dir.path(), true).unwrap();
    let s = serve(&format!("web=0;model=flux2={},device=cpu", dir.path().display()));
    let image = |name: &str, args: Value| {
        let body = json!({"jsonrpc":"2.0","id":42,"method":"tools/call","params":{
            "_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28",
                "io.modelcontextprotocol/clientInfo":{"name":"test","version":"1"},
                "io.modelcontextprotocol/clientCapabilities":{}},
            "name":name, "arguments":args
        }});
        let headers = [
            "Host: localhost",
            "Content-Type: application/json",
            "Accept: application/json, text/event-stream",
            "MCP-Protocol-Version: 2026-07-28",
            "Mcp-Method: tools/call",
            &format!("Mcp-Name: {name}"),
        ];
        let (st, text) = request_with(s.addr(), "POST", "/mcp", &headers, &body.to_string());
        assert_eq!(st, 200, "{text}");
        let v: Value = serde_json::from_str(&text).unwrap();
        let r = &v["result"];
        assert_eq!(r["resultType"], "complete", "{text}");
        let index = r["structuredContent"]["data"][0]["b64_json"]["content_index"]
            .as_u64()
            .expect("image index");
        let block = &r["content"][index as usize];
        assert_eq!(block["type"], "image", "{text}");
        assert_eq!(block["mimeType"], "image/png");
        let data = block["data"].as_str().unwrap();
        assert!(b64_decode(data).unwrap().starts_with(b"\x89PNG"));
        assert!(!r["content"][0]["text"].as_str().unwrap().contains(data));
        (data.to_owned(), r["structuredContent"]["data"][0].clone())
    };
    let (png, generated) = image(
        "oxinfer_generate_image",
        json!({"model":"flux2","prompt":"a fox","size":"96x64","steps":1}),
    );
    assert!(generated["image_id"].as_str().unwrap().starts_with("img_"));
    assert_eq!(generated["size"], "96x64");
    assert_eq!(generated["steps"], 1);
    assert!(generated["node"].is_string() && generated["elapsed_seconds"].is_number());
    let (replay, result) = image(
        "oxinfer_generate_image",
        json!({"model":"flux2","prompt":"a fox","size":"96x64","steps":1,"keep_image":false,"seed":generated["seed_str"]}),
    );
    assert_eq!(png, replay);
    assert!(result.get("image_id").is_none());
    let (inline, _) = image(
        "oxinfer_edit_image",
        json!({"model":"flux2","prompt":"snow","image":format!("data:image/png;base64,{png}"),"steps":1,"seed":2}),
    );
    let (by_id, edited) = image(
        "oxinfer_edit_image",
        json!({"model":"flux2","prompt":"snow","image":generated["image_id"],"steps":1,"seed":2}),
    );
    assert_eq!(by_id, inline);
    assert!(edited["image_id"].is_string() && edited["image_id"] != generated["image_id"]);
    s.stop().unwrap();
}

/// FLUX.2 on the image routes (the tiny random release): text to image, and an edit whose
/// uploaded image is the reference (the output takes its size).
#[test]
fn flux2_images_and_edits() {
    let dir = oxinfer::testdir::path("flux2-tiny-srv");
    oxinfer::flux2::tiny::write_tiny_release(&dir, true).unwrap();
    let s = serve(&format!("model=flux2={},device=cpu", dir.display()));
    let a = s.addr();
    let (_, body) = request(a, "GET", "/v1/models/flux2", "");
    assert_eq!(serde_json::from_str::<Value>(&body).unwrap()["kind"], "image", "{body}");
    // The distilled default: 4 steps.
    let req = json!({"model": "flux2", "prompt": "a red fox", "size": "96x64", "seed": 1, "stream": true});
    let (st, body) = request(a, "POST", "/v1/images/generations", &req.to_string());
    assert_eq!(st, 200, "{body}");
    let ev = events(&body);
    let steps = ev
        .iter()
        .filter(|(n, v)| n == "image_generation.progress" && v["stage"] == "generating")
        .count();
    assert_eq!(steps, 4, "{body}");
    let done = ev.iter().find(|(n, _)| n == "image_generation.completed").unwrap();
    assert_eq!(done.1["size"], "96x64");
    assert_eq!(done.1["steps"], 4); // The model's default, absent from the request.
    let png = b64_decode(done.1["b64_json"].as_str().unwrap()).unwrap();
    assert!(png.starts_with(b"\x89PNG"));
    // The same seed without streaming: the same image.
    let req = json!({"model": "flux2", "prompt": "a red fox", "size": "96x64", "seed": 1});
    let (st, body) = request(a, "POST", "/v1/images/generations", &req.to_string());
    assert_eq!(st, 200, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(b64_decode(v["data"][0]["b64_json"].as_str().unwrap()).unwrap(), png);
    // Replay the second random seed as a decimal string on its own.
    let mut batch = json!({"model":"flux2","prompt":"small boat","size":"64x64","n":2,"steps":1,"response_format":"url"});
    let (st, body) = request(a, "POST", "/v1/images/generations", &batch.to_string());
    assert_eq!(st, 200, "{body}");
    let images = serde_json::from_str::<Value>(&body).unwrap()["data"].take();
    let seed = images[0]["seed"].as_u64().unwrap();
    assert!(seed < (1 << 53) - 1);
    assert_eq!(images[1]["seed"], seed + 1);
    batch["seed"] = images[1]["seed_str"].clone();
    batch["n"] = json!(1);
    let (st, body) = request(a, "POST", "/v1/images/generations", &batch.to_string());
    assert_eq!(st, 200, "{body}");
    let replay = serde_json::from_str::<Value>(&body).unwrap();
    assert!(images[1]["url"].as_str().unwrap().starts_with("data:image/png;base64,"));
    assert_eq!(replay["data"][0]["url"], images[1]["url"]);
    // An edit with the image as the reference.
    let form = "--B\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nflux2\r\n--B\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nwinter\r\n--B\r\nContent-Disposition: form-data; name=\"stream\"\r\n\r\ntrue\r\n--B\r\nContent-Disposition: form-data; name=\"steps\"\r\n\r\n2\r\n--B\r\nContent-Disposition: form-data; name=\"image\"; filename=\"in.png\"\r\nContent-Type: image/png\r\n\r\n";
    let mut raw = form.as_bytes().to_vec();
    raw.extend_from_slice(&oxinfer::png::encode_rgb(80, 64, &vec![90u8; 80 * 64 * 3]));
    raw.extend_from_slice(b"\r\n--B--\r\n");
    let mut c = std::net::TcpStream::connect(a).unwrap();
    write!(
        c,
        "POST /v1/images/edits HTTP/1.1\r\nHost: localhost\r\nContent-Type: multipart/form-data; boundary=B\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        raw.len()
    )
    .unwrap();
    c.write_all(&raw).unwrap();
    let mut out = Vec::new();
    c.read_to_end(&mut out).unwrap();
    let text = String::from_utf8_lossy(&out);
    assert!(
        text.contains("event: image_edit.progress") && text.contains("event: image_edit.completed") && text.contains("\"size\":\"80x64\""),
        "{text}"
    );
    // JSON can mix an earlier result with a second inline reference.
    let other = b64_encode(&oxinfer::png::encode_rgb(80, 64, &vec![90u8; 80 * 64 * 3]));
    let edit = json!({"model":"flux2","prompt":"winter","steps":2,"seed":7,"image":[v["data"][0],other],"stream":true});
    let (st, body) = request(a, "POST", "/v1/images/edits", &edit.to_string());
    assert_eq!(st, 200, "{body}");
    assert!(
        events(&body)
            .iter()
            .any(|(name, v)| name == "image_edit.completed" && v["size"] == "96x64"),
        "{body}"
    );
    s.stop().unwrap();
    std::fs::remove_dir_all(&dir).ok();
}

/// Kandinsky ImageSR on the image routes (the tiny random bundle, 64-pixel tiles): an upload
/// to `/v1/images/edits` comes back at `scale` times its size, a tile per progress event;
/// `/v1/images/generations` has no image to upscale.
#[test]
fn kandinsky_sr_upscales_an_upload() {
    let dir = oxinfer::testdir::path("kandinsky-sr-tiny-srv");
    oxinfer::kandinsky_sr::tiny::write_tiny_release(&dir, true).unwrap();
    let s = serve(&format!("model=sr={},device=cpu", dir.display()));
    let a = s.addr();
    let (_, body) = request(a, "GET", "/v1/models/sr", "");
    assert_eq!(serde_json::from_str::<Value>(&body).unwrap()["kind"], "image", "{body}");
    let edit = |fields: &[(&str, &str)]| {
        let mut raw = Vec::new();
        for (k, v) in fields {
            raw.extend_from_slice(format!("--B\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n").as_bytes());
        }
        raw.extend_from_slice(
            b"--B\r\nContent-Disposition: form-data; name=\"image\"; filename=\"in.png\"\r\nContent-Type: image/png\r\n\r\n",
        );
        let rgb: Vec<u8> = (0..30 * 16 * 3).map(|i| (i * 7 % 251) as u8).collect();
        raw.extend_from_slice(&oxinfer::png::encode_rgb(30, 16, &rgb));
        raw.extend_from_slice(b"\r\n--B--\r\n");
        let mut c = std::net::TcpStream::connect(a).unwrap();
        write!(
            c,
            "POST /v1/images/edits HTTP/1.1\r\nHost: localhost\r\nContent-Type: multipart/form-data; boundary=B\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            raw.len()
        )
        .unwrap();
        c.write_all(&raw).unwrap();
        let mut out = Vec::new();
        c.read_to_end(&mut out).unwrap();
        String::from_utf8_lossy(&out).into_owned()
    };
    // The default scale, x4: 16-pixel tiles at a stride of 12 over 30 x 16 pixels, 3 tiles.
    let text = edit(&[("model", "sr"), ("prompt", ""), ("stream", "true")]);
    assert_eq!(text.matches("\"stage\":\"generating\"").count(), 3, "{text}");
    assert!(
        text.contains("event: image_edit.completed") && text.contains("\"size\":\"120x64\""),
        "{text}"
    );
    assert!(text.contains(r#""seed":null"#) && text.contains(r#""step_unit":"tiles""#), "{text}");
    // x2 at another creativity level.
    let text = edit(&[
        ("model", "sr"),
        ("prompt", "ignored"),
        ("stream", "true"),
        ("scale", "2"),
        ("creativity", "6"),
    ]);
    assert!(
        text.contains("event: image_edit.completed") && text.contains("\"size\":\"60x32\""),
        "{text}"
    );
    // A timestep without tables, and settings the model does not have.
    let text = edit(&[("model", "sr"), ("prompt", ""), ("one_step_t", "0.2")]);
    assert!(
        text.contains(" 500 ") && text.contains("not one this model has tables for"),
        "{text}"
    );
    let text = edit(&[("model", "sr"), ("prompt", ""), ("steps", "4")]);
    assert!(text.contains(" 500 ") && text.contains("leave steps"), "{text}");
    // No image: nothing to upscale.
    let req = json!({"model": "sr", "prompt": "a red fox"});
    let (st, body) = request(a, "POST", "/v1/images/generations", &req.to_string());
    assert_eq!(st, 500, "{body}");
    assert!(body.contains("/v1/images/edits"), "{body}");
    s.stop().unwrap();
    std::fs::remove_dir_all(&dir).ok();
}

/// Decodes a WAV body: (sample rate, samples).
fn wav(bytes: &[u8]) -> (u32, usize) {
    assert_eq!(&bytes[..4], b"RIFF");
    let rate = u32::from_le_bytes(bytes[24..28].try_into().unwrap());
    (rate, (bytes.len() - 44) / 2)
}

#[test]
#[ignore = "fetches LiquidAI/LFM3-Omni-2B (4.5 GB)"]
fn lfm3_omni_speech_and_voice_chat() {
    let m = env("OXINFER_E2E_OMNI", "LiquidAI/LFM3-Omni-2B");
    let s = serve(&format!("model=omni={m}"));
    let a = s.addr();
    let (st, body) = request(a, "GET", "/v1/audio/voices?model=omni", "");
    assert_eq!(st, 200, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!((v["default"].as_str(), v["data"].as_array().unwrap().len()), (Some("female"), 2));
    // Text to speech through /v1/audio/speech.
    let req = json!({"model": "omni", "input": "Hello from the server.", "voice": "male", "seed": 3});
    let mut c = std::net::TcpStream::connect(a).unwrap();
    let b = req.to_string();
    write!(c, "POST /v1/audio/speech HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}", b.len()).unwrap();
    let mut raw = Vec::new();
    c.read_to_end(&mut raw).unwrap();
    let at = raw.windows(4).position(|w| w == b"\r\n\r\n").unwrap() + 4;
    assert!(String::from_utf8_lossy(&raw[..at]).contains(" 200 "));
    let (rate, n) = wav(&raw[at..]);
    assert_eq!(rate, 24000);
    assert!(n > 24000 / 2, "{n} samples");
    // A voice chat: the answer as text and speech.
    let req = json!({"model": "omni", "modalities": ["text", "audio"], "audio": {"voice": "alloy", "format": "wav"}, "seed": 1,
        "messages": [{"role": "user", "content": "What is the capital of France? Answer in one short sentence."}]});
    let (st, body) = request(a, "POST", "/v1/chat/completions", &req.to_string());
    assert_eq!(st, 200, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    let audio = &v["choices"][0]["message"]["audio"];
    eprintln!("transcript: {}", audio["transcript"]);
    assert!(audio["transcript"].as_str().unwrap().to_lowercase().contains("paris"), "{body}");
    let (rate, n) = wav(&b64_decode(audio["data"].as_str().unwrap()).unwrap());
    assert!(rate == 24000 && n > 24000, "{n} samples");
    // Streamed: transcript pieces, then PCM16.
    let mut sreq = req.clone();
    sreq["stream"] = json!(true);
    sreq["audio"]["format"] = json!("pcm16");
    let (st, body) = request(a, "POST", "/v1/chat/completions", &sreq.to_string());
    assert_eq!(st, 200, "{body}");
    assert!(
        body.contains("\"transcript\"") && body.contains("\"data\"") && body.ends_with("data: [DONE]\n\n"),
        "{body}"
    );
    s.stop().unwrap();
}

#[test]
#[ignore = "fetches higurashi-ai/Haru-4B (10.5 GB) and LiquidAI/LFM3-Omni-2B (for a recording)"]
fn haru_speech_to_speech() {
    let haru = env("OXINFER_E2E_HARU", "higurashi-ai/Haru-4B");
    let omni = env("OXINFER_E2E_OMNI", "LiquidAI/LFM3-Omni-2B");
    let s = serve(&format!("model=haru={haru}; model=omni={omni}"));
    let a = s.addr();
    // A recording of a question, spoken by LFM3-Omni.
    let req = json!({"model": "omni", "input": "Hi! How are you doing today?", "seed": 2});
    let mut c = std::net::TcpStream::connect(a).unwrap();
    let b = req.to_string();
    write!(c, "POST /v1/audio/speech HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}", b.len()).unwrap();
    let mut raw = Vec::new();
    c.read_to_end(&mut raw).unwrap();
    let at = raw.windows(4).position(|w| w == b"\r\n\r\n").unwrap() + 4;
    let question = &raw[at..];
    let (st, body) = request(a, "GET", "/v1/audio/voices?model=haru", "");
    assert_eq!(st, 200, "{body}");
    assert_eq!(serde_json::from_str::<Value>(&body).unwrap()["family"], "haru");
    let req = json!({"model": "haru", "modalities": ["text", "audio"], "seed": 1, "max_reply_seconds": 8,
        "messages": [{"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": b64_encode(question), "format": "wav"}}]}]});
    let (st, body) = request(a, "POST", "/v1/chat/completions", &req.to_string());
    assert_eq!(st, 200, "{}", &body[..body.len().min(400)]);
    let v: Value = serde_json::from_str(&body).unwrap();
    let audio = &v["choices"][0]["message"]["audio"];
    eprintln!("haru: {} ({}s)", audio["transcript"], audio["duration"]);
    let (rate, n) = wav(&b64_decode(audio["data"].as_str().unwrap()).unwrap());
    assert!(rate == 24000 && n > 2400, "{n} samples");
    // Text to speech is not Haru's.
    let (st, body) = request(a, "POST", "/v1/audio/speech", &json!({"model": "haru", "input": "hi"}).to_string());
    assert_eq!(st, 400, "{body}");
    s.stop().unwrap();
}

/// A GET returning raw bytes: (status, content type, body).
fn get_bytes(addr: SocketAddr, path: &str) -> (u16, String, Vec<u8>) {
    let mut s = std::net::TcpStream::connect(addr).unwrap();
    write!(s, "GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n").unwrap();
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).unwrap();
    let at = raw.windows(4).position(|w| w == b"\r\n\r\n").unwrap() + 4;
    let head = String::from_utf8_lossy(&raw[..at]).to_ascii_lowercase();
    let status = head.split(' ').nth(1).unwrap().parse().unwrap();
    let ct = head
        .lines()
        .find_map(|l| l.strip_prefix("content-type: "))
        .unwrap_or("")
        .trim()
        .to_string();
    let mut body = raw[at..].to_vec();
    if head.contains("transfer-encoding: chunked") {
        let (mut out, mut rest) = (Vec::new(), &body[..]);
        while let Some(nl) = rest.windows(2).position(|w| w == b"\r\n") {
            let n = usize::from_str_radix(std::str::from_utf8(&rest[..nl]).unwrap().trim(), 16).unwrap();
            if n == 0 {
                break;
            }
            out.extend_from_slice(&rest[nl + 2..nl + 2 + n]);
            rest = &rest[nl + 4 + n..];
        }
        body = out;
    }
    (status, ct, body)
}

#[test]
fn video_jobs_with_a_tiny_minimax_h3() {
    let base = oxinfer::testdir::path("h3-tiny");
    let (video, image) = (base.join("video"), base.join("image"));
    oxinfer::minimax_h3::tiny::write_tiny_video_release(&video).unwrap();
    oxinfer::minimax_h3::tiny::write_tiny_image_release(&image).unwrap();
    let s = serve(&format!(
        "model=h3={},device=cpu; model=h3i={},device=cpu",
        video.display(),
        image.display()
    ));
    let a = s.addr();
    // Text to video, then first and last frame to video (images as data: URLs).
    let req = json!({"model": "h3", "prompt": "A red fox trots across the snow.", "size": "64x64", "frames": 22, "steps": 4, "seed": 3});
    let (st, body) = request(a, "POST", "/v1/videos", &req.to_string());
    assert_eq!(st, 200, "{body}");
    let id = serde_json::from_str::<Value>(&body).unwrap()["id"].as_str().unwrap().to_string();
    let (st, stream) = request(a, "GET", &format!("/v1/videos/{id}/events"), "");
    assert_eq!(st, 200);
    let v = wait_video(a, &id, &["completed", "failed"]);
    assert_eq!(v["status"], "completed", "{v}");
    assert_eq!(
        (v["progress"].as_u64(), v["frames"].as_u64(), v["size"].as_str()),
        (Some(100), Some(22), Some("64x64"))
    );
    assert_eq!((v["steps"].as_u64(), v["has_audio"].as_bool()), (Some(3), Some(true)), "{v}");
    let steps: Vec<u64> = stream
        .split("\n\n")
        .filter_map(|e| e.strip_prefix("event: video\ndata: "))
        .filter_map(|d| serde_json::from_str::<Value>(d).ok())
        .filter(|e| e["stage"] == "generating")
        .filter_map(|e| e["step"].as_u64())
        .collect();
    assert!(steps.windows(2).all(|w| w[0] <= w[1]), "{steps:?}");
    // MP4 by default: H.264 (an `avc1` sample entry) and AAC (`mp4a`).
    let (st, ct, mp4) = get_bytes(a, &format!("/v1/videos/{id}/content"));
    assert_eq!((st, ct.as_str(), &mp4[4..8]), (200, "video/mp4", &b"ftyp"[..]));
    let has = |b: &[u8], tag: &[u8]| b.windows(tag.len()).any(|w| w == tag);
    assert!(has(&mp4, b"avc1") && has(&mp4, b"mp4a"), "H.264 and AAC tracks");
    // AVI (Motion JPEG and PCM) when asked for.
    let req = json!({"model": "h3", "prompt": "A red fox.", "size": "64x64", "frames": 22, "steps": 3, "response_format": "avi"});
    let (st, body) = request(a, "POST", "/v1/videos", &req.to_string());
    assert_eq!(st, 200, "{body}");
    let ida = serde_json::from_str::<Value>(&body).unwrap()["id"].as_str().unwrap().to_string();
    assert_eq!(wait_video(a, &ida, &["completed", "failed"])["status"], "completed");
    let (st, ct, avi) = get_bytes(a, &format!("/v1/videos/{ida}/content"));
    assert_eq!(
        (st, ct.as_str(), &avi[..4], &avi[8..12]),
        (200, "video/x-msvideo", &b"RIFF"[..], &b"AVI "[..])
    );
    assert_eq!(
        avi.windows(4).filter(|w| w == b"00dc").count(),
        2 * 22,
        "22 frames and their index entries"
    );
    let (st, _) = request(
        a,
        "POST",
        "/v1/videos",
        &json!({"model": "h3", "prompt": "x", "response_format": "gif"}).to_string(),
    );
    assert_eq!(st, 400);
    let (st, ct, wav) = get_bytes(a, &format!("/v1/videos/{id}/content?variant=audio"));
    assert_eq!((st, ct.as_str(), &wav[..4]), (200, "audio/wav", &b"RIFF"[..]));
    assert_eq!(u16::from_le_bytes([wav[22], wav[23]]), 2, "stereo");
    let (st, ct, png) = get_bytes(a, &format!("/v1/videos/{id}/content?variant=thumbnail"));
    assert_eq!((st, ct.as_str(), &png[..4]), (200, "image/png", &b"\x89PNG"[..]));
    let first = format!("data:image/png;base64,{}", b64_encode(&png));
    let req = json!({"model": "h3", "prompt": "The fox turns around.", "size": "64x64", "frames": 22, "steps": 3, "input_reference": {"image_url": first}, "last_frame": first});
    let (st, body) = request(a, "POST", "/v1/videos", &req.to_string());
    assert_eq!(st, 200, "{body}");
    let id2 = serde_json::from_str::<Value>(&body).unwrap()["id"].as_str().unwrap().to_string();
    let v = wait_video(a, &id2, &["completed", "failed"]);
    assert_eq!(
        (v["status"].as_str(), v["size"].as_str()),
        (Some("completed"), Some("64x64")),
        "{v}"
    );
    // References (ref2va): an image and an audio clip, uploaded.
    let mut form = Vec::new();
    for (k, v) in [
        ("model", "h3"),
        ("prompt", "subject_definitions: <Picture 1>, voice: <Audio 1>"),
        ("frames", "22"),
        ("steps", "3"),
        ("size", "64x64"),
        ("ref_image_edge", "64"),
    ] {
        form.extend_from_slice(format!("--B\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n").as_bytes());
    }
    for (name, ct, data) in [("a.png", "image/png", &png), ("b.wav", "audio/wav", &wav)] {
        form.extend_from_slice(
            format!("--B\r\nContent-Disposition: form-data; name=\"references[]\"; filename=\"{name}\"\r\nContent-Type: {ct}\r\n\r\n")
                .as_bytes(),
        );
        form.extend_from_slice(data);
        form.extend_from_slice(b"\r\n");
    }
    form.extend_from_slice(b"--B--\r\n");
    let mut c = std::net::TcpStream::connect(a).unwrap();
    write!(
        c,
        "POST /v1/videos HTTP/1.1\r\nHost: localhost\r\nContent-Type: multipart/form-data; boundary=B\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        form.len()
    )
    .unwrap();
    c.write_all(&form).unwrap();
    let mut out = String::new();
    c.read_to_string(&mut out).unwrap();
    let body = out.split_once("\r\n\r\n").unwrap().1;
    let id3 = serde_json::from_str::<Value>(body).unwrap()["id"].as_str().unwrap().to_string();
    let v = wait_video(a, &id3, &["completed", "failed"]);
    assert_eq!(v["status"], "completed", "{v}");
    // Cancelled between steps: a large canvas and many steps (slow enough even for the tiny
    // model), cancelled once it denoises.
    let req = json!({"model": "h3", "prompt": "x", "size": "768x768", "frames": 22, "steps": 200});
    let (_, body) = request(a, "POST", "/v1/videos", &req.to_string());
    let id4 = serde_json::from_str::<Value>(&body).unwrap()["id"].as_str().unwrap().to_string();
    for _ in 0..2000 {
        let (_, b) = request(a, "GET", &format!("/v1/videos/{id4}"), "");
        if serde_json::from_str::<Value>(&b).unwrap()["step"].as_u64() > Some(1) {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    request(a, "POST", &format!("/v1/videos/{id4}/cancel"), "");
    let v = wait_video(a, &id4, &["completed", "failed", "cancelled"]);
    assert_eq!(v["status"], "cancelled", "{v}");
    // MiniMax-H3-Image as an image model (a small canvas: OXINFER_H3_MIN_AREA).
    // SAFETY: set before any other thread of this test reads it; no other test reads it.
    unsafe { std::env::set_var("OXINFER_H3_MIN_AREA", "4096") };
    let (st, body) = request(
        a,
        "POST",
        "/v1/images/generations",
        &json!({"model": "h3i", "prompt": "a fox", "size": "64x64", "stream": true}).to_string(),
    );
    assert_eq!(st, 200, "{body}");
    let ev = events(&body);
    assert!(
        ev.iter()
            .filter(|(n, v)| n == "image_generation.progress" && v["stage"] == "generating")
            .count()
            >= 1,
        "{body}"
    );
    assert!(
        ev.iter().any(|(n, v)| n == "image_generation.completed" && v["size"] == "64x64"),
        "{body}"
    );
    let (st, body) = request(
        a,
        "POST",
        "/v1/images/generations",
        &json!({"model": "h3i", "prompt": "a fox", "steps": 4}).to_string(),
    );
    assert_eq!(st, 500, "{body}");
    s.stop().unwrap();
    std::fs::remove_dir_all(&base).ok();
}

#[test]
fn video_jobs_with_a_tiny_ltx() {
    let base = oxinfer::testdir::path("ltx-tiny");
    oxinfer::ltx::tiny::write_tiny_release(&base).unwrap();
    let s = serve(&format!("model=ltx={},device=cpu", base.display()));
    let a = s.addr();
    // Two stages; the frame count from `seconds` at the request's rate.
    let req = json!({"model": "ltx", "prompt": "A red fox trots across the snow.", "size": "64x128", "seconds": 0.5, "fps": 16, "seed": u64::MAX.to_string()});
    let (st, body) = request(a, "POST", "/v1/videos", &req.to_string());
    assert_eq!(st, 200, "{body}");
    let id = serde_json::from_str::<Value>(&body).unwrap()["id"].as_str().unwrap().to_string();
    let v = wait_video(a, &id, &["completed", "failed"]);
    assert_eq!(v["seed_str"], u64::MAX.to_string());
    assert_eq!(v["status"], "completed", "{v}");
    assert_eq!(
        (
            v["frames"].as_u64(),
            v["size"].as_str(),
            v["fps"].as_f64(),
            v["has_audio"].as_bool()
        ),
        (Some(1), Some("64x128"), Some(16.0), Some(true)),
        "{v}"
    );
    let (st, ct, png) = get_bytes(a, &format!("/v1/videos/{id}/content?variant=thumbnail"));
    assert_eq!((st, ct.as_str(), &png[..4]), (200, "image/png", &b"\x89PNG"[..]));
    // One stage with a first frame (a data: URL).
    let first = format!("data:image/png;base64,{}", b64_encode(&png));
    let req = json!({"model": "ltx", "prompt": "The fox turns around.", "size": "64x32", "frames": 9, "one_stage": true, "input_reference": first});
    let (st, body) = request(a, "POST", "/v1/videos", &req.to_string());
    assert_eq!(st, 200, "{body}");
    let id2 = serde_json::from_str::<Value>(&body).unwrap()["id"].as_str().unwrap().to_string();
    let v = wait_video(a, &id2, &["completed", "failed"]);
    assert_eq!(
        (v["status"].as_str(), v["frames"].as_u64(), v["size"].as_str()),
        (Some("completed"), Some(9), Some("64x32")),
        "{v}"
    );
    let (st, ct, mp4) = get_bytes(a, &format!("/v1/videos/{id2}/content"));
    assert_eq!((st, ct.as_str(), &mp4[4..8]), (200, "video/mp4", &b"ftyp"[..]));
    // A size the two-stage pipeline cannot take fails the job.
    let req = json!({"model": "ltx", "prompt": "x", "size": "96x64", "frames": 9});
    let (st, body) = request(a, "POST", "/v1/videos", &req.to_string());
    assert_eq!(st, 200, "{body}");
    let id3 = serde_json::from_str::<Value>(&body).unwrap()["id"].as_str().unwrap().to_string();
    assert_eq!(wait_video(a, &id3, &["completed", "failed"])["status"], "failed");
    s.stop().unwrap();
    std::fs::remove_dir_all(&base).ok();
}

/// An LTX-2.3 folder (its checkpoint with every part, the Gemma 3 text encoder beside it) as a
/// video model: a two-stage job (the duration from `frames`: LTX-2.3 has no duration head), the
/// x1.5 upsampler as a load option.
#[test]
fn video_jobs_with_a_tiny_ltx23() {
    let base = oxinfer::testdir::path("ltx23-tiny");
    let _ = std::fs::remove_dir_all(&base);
    oxinfer::ltx::tiny::write_tiny_release_23(&base).unwrap();
    let s = serve(&format!(
        "model=ltx23={},device=cpu; model=ltx23x15={},device=cpu,upsampler=x1.5",
        base.display(),
        base.display()
    ));
    let a = s.addr();
    let req = json!({"model": "ltx23", "prompt": "A red fox trots across the snow.", "size": "64x128", "frames": 9, "seed": 3});
    let (st, body) = request(a, "POST", "/v1/videos", &req.to_string());
    assert_eq!(st, 200, "{body}");
    let id = serde_json::from_str::<Value>(&body).unwrap()["id"].as_str().unwrap().to_string();
    let v = wait_video(a, &id, &["completed", "failed"]);
    assert_eq!(
        (
            v["status"].as_str(),
            v["frames"].as_u64(),
            v["size"].as_str(),
            v["has_audio"].as_bool()
        ),
        (Some("completed"), Some(9), Some("64x128"), Some(true)),
        "{v}"
    );
    let req = json!({"model": "ltx23x15", "prompt": "The fox turns around.", "size": "192x96", "frames": 9});
    let (st, body) = request(a, "POST", "/v1/videos", &req.to_string());
    assert_eq!(st, 200, "{body}");
    let id2 = serde_json::from_str::<Value>(&body).unwrap()["id"].as_str().unwrap().to_string();
    let v = wait_video(a, &id2, &["completed", "failed"]);
    assert_eq!(
        (v["status"].as_str(), v["frames"].as_u64(), v["size"].as_str()),
        (Some("completed"), Some(9), Some("192x96")),
        "{v}"
    );
    s.stop().unwrap();
    std::fs::remove_dir_all(&base).ok();
}

/// Models a request names without them being listed (`auto_models`): a repo in the cache joins
/// the list; not without `auto_models`, not for another site's page, not past the memory budget.
#[test]
fn auto_models_admission() {
    let base = oxinfer::testdir::path("auto");
    let _ = std::fs::remove_dir_all(&base);
    let m = base.join("hub/org--model");
    std::fs::create_dir_all(&m).unwrap();
    std::fs::write(m.join("config.json"), r#"{"model_type": "bert"}"#).unwrap();
    std::fs::write(m.join("modules.json"), "[]").unwrap();
    // Over 1 MB: counted as weights.
    std::fs::write(m.join("model.safetensors"), vec![0u8; 3 << 20]).unwrap();
    let cache = format!("cache_dir={}", base.join("hub").display());
    let embed = json!({"model": "org/model", "input": "hi"}).to_string();
    let ids = |a: SocketAddr| -> Vec<String> {
        let (_, body) = request(a, "GET", "/v1/models", "");
        let v: Value = serde_json::from_str(&body).unwrap();
        v["data"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m["id"].as_str().unwrap().to_string())
            .collect()
    };

    let off = serve(&cache);
    let (st, body) = request(off.addr(), "POST", "/v1/embeddings", &embed);
    assert_eq!(st, 404, "{body}");
    off.stop().unwrap();

    let on = serve(&format!("{cache}; auto_models=1"));
    let a = on.addr();
    // Another site's page: not listed.
    let headers = ["Host: localhost", "Origin: http://evil.example", "Content-Type: application/json"];
    let (st, _) = request_with(a, "POST", "/v1/embeddings", &headers, &embed);
    assert_eq!(st, 404);
    // A path is never listed on request.
    let path = json!({"model": m.display().to_string(), "input": "hi"}).to_string();
    let (st, _) = request(a, "POST", "/v1/embeddings", &path);
    assert_eq!(st, 404);
    assert!(ids(a).is_empty());
    // The repo in the cache: listed and loaded (its weights are not real: the load fails).
    let (st, body) = request(a, "POST", "/v1/embeddings", &embed);
    assert_eq!(st, 500, "{body}");
    assert!(body.contains("load org/model"), "{body}");
    assert_eq!(ids(a), ["org/model"]);
    on.stop().unwrap();

    let small = serve(&format!("{cache}; auto_models=1; memory_gb=0.001"));
    let (st, body) = request(small.addr(), "POST", "/v1/embeddings", &embed);
    assert_eq!(st, 507, "{body}");
    assert_eq!(
        serde_json::from_str::<Value>(&body).unwrap()["error"]["code"],
        "insufficient_memory"
    );
    assert!(ids(small.addr()).is_empty());
    small.stop().unwrap();
    std::fs::remove_dir_all(&base).ok();
}

/// The idle shutdown: with nothing loaded the listener stops on its own; requests that use no
/// model do not keep it up.
#[test]
fn idle_shutdown() {
    let s = serve("model=m=/nonexistent/model; idle_shutdown_min=0.05");
    let a = s.addr();
    let t0 = std::time::Instant::now();
    let (st, _) = request(a, "GET", "/v1/models", "");
    assert_eq!(st, 200);
    assert!(!s.is_stopped());
    while !s.is_stopped() {
        assert!(t0.elapsed().as_secs() < 20, "still running after 20 s");
        std::thread::sleep(std::time::Duration::from_millis(200));
    }
    assert!(t0.elapsed().as_secs_f64() >= 2.5, "stopped after {:?}", t0.elapsed());
    s.wait().unwrap();
    assert!(std::net::TcpStream::connect(a).is_err());
    let mut o = oxinfer::server::ServerOptions::default();
    o.set("idle_shutdown_min", "0").unwrap();
    assert!(o.idle_shutdown.is_none());
    assert!(o.set("idle_shutdown_min", "-1").is_err());
}

/// Load a model on demand, unload it after 3 s of idleness (upkeep looks every 5 s),
/// and load it again. With a repo override this exercises automatic admission as well.
#[test]
fn load_and_idle_unload() {
    let model = TinyChat::new("idle");
    let (chat, opts) = match std::env::var("OXINFER_E2E_CHAT") {
        Ok(repo) if !std::path::Path::new(&repo).exists() => (repo, "auto_models=1".to_string()),
        _ => ("chat".to_string(), format!("model=chat={}", model.source())),
    };
    let s = serve(&format!("{opts}; idle_unload_min=0.05"));
    let a = s.addr();
    let req = json!({"model": chat, "messages": [{"role": "user", "content": "Reply with just OK."}], "max_tokens": 20});
    let (st, body) = request(a, "POST", "/v1/chat/completions", &req.to_string());
    assert_eq!(st, 200, "{body}");
    let loaded = || {
        let (_, body) = request(a, "GET", "/v1/models", "");
        let v: Value = serde_json::from_str(&body).unwrap();
        let m = v["data"]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["id"] == chat.as_str())
            .cloned()
            .unwrap();
        m["loaded"].as_bool().unwrap()
    };
    assert!(loaded());
    let t0 = std::time::Instant::now();
    while loaded() {
        assert!(t0.elapsed().as_secs() < 30, "still loaded after 30 s");
        std::thread::sleep(std::time::Duration::from_millis(500));
    }
    // Asked again: loaded again.
    let (st, body) = request(a, "POST", "/v1/chat/completions", &req.to_string());
    assert_eq!(st, 200, "{body}");
    s.stop().unwrap();
}

// ---- the status page: requests in flight, cancel, unload, the caches ---------------------------

/// A prompt-cache snapshot as an engine stores it (`model`: its fingerprint), without a model.
fn fake_snapshot(dir: &std::path::Path, name: &str, model: &str, model_type: &str, tokens: &[u32]) {
    std::fs::create_dir_all(dir).unwrap();
    oxinfer::snapshot::write_atomic(&dir.join(format!("{name}.oxsnap")), |f| {
        let mut w = oxinfer::snapshot::SnapWriter::new(f)?;
        w.u32s("tokens", tokens)?;
        w.finish(json!({"model": model, "model_type": model_type, "tokens": tokens.len()}))?;
        Ok(())
    })
    .unwrap();
}

fn json_of(body: &str) -> Value {
    serde_json::from_str(body).unwrap_or_else(|e| panic!("{e}: {body}"))
}

#[test]
fn status_page_and_prompt_cache() {
    let base = oxinfer::testdir::path("status");
    let _ = std::fs::remove_dir_all(&base);
    let pc = base.join("pc");
    fake_snapshot(&pc, "a", "fp-one", "qwen3", &[1, 2, 3]);
    fake_snapshot(&pc, "b", "fp-one", "qwen3", &[1, 2, 3, 4]);
    fake_snapshot(&pc, "c", "fp-two", "gemma3", &[5]);
    std::fs::write(pc.join("notes.txt"), "not a snapshot").unwrap();
    let s = serve(&format!("web=1; model=m=/nonexistent/model; prompt_cache={}", pc.display()));
    let a = s.addr();
    let (st, body) = request(a, "GET", "/api/web/activity", "");
    assert_eq!(st, 200, "{body}");
    let v = json_of(&body);
    assert_eq!(v["version"], env!("CARGO_PKG_VERSION"));
    assert!(v["uptime"].is_u64() && v["started"].is_u64());
    assert_eq!(v["requests"], json!([]));
    assert_eq!((&v["served"], &v["cancelled"]), (&json!(0), &json!(0)));
    assert_eq!(v["process"]["pid"], std::process::id());
    assert!(v["machine"].is_object());
    assert_eq!((&v["models"][0]["id"], &v["models"][0]["state"]), (&json!("m"), &json!("unloaded")));
    let cache = &v["prompt_cache"];
    assert_eq!(cache["entries"], 3, "{cache}");
    let d = &cache["dirs"][0];
    assert_eq!(d["path"], pc.display().to_string());
    let one = d["models"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["fingerprint"] == "fp-one")
        .unwrap();
    assert_eq!(
        (&one["entries"], &one["model_type"], &one["tokens"]),
        (&json!(2), &json!("qwen3"), &json!(7))
    );
    assert_eq!(one["ids"], json!([]), "no model loaded with this fingerprint");
    let (st, body) = request(a, "GET", "/api/web/prompt-cache", "");
    assert_eq!((st, json_of(&body)["entries"].as_u64()), (200, Some(3)));

    // Nothing in flight.
    let (st, body) = request(a, "GET", "/api/web/requests", "");
    assert_eq!((st, &json_of(&body)["data"]), (200, &json!([])));
    let (st, body) = request(a, "POST", "/api/web/requests/req-999/cancel", "{}");
    assert_eq!((st, &json_of(&body)["error"]["code"]), (404, &json!("request_not_found")));

    // Clearing: a model never loaded cannot be told apart; a directory must be the cache's.
    let clear = |b: Value| request(a, "POST", "/api/web/prompt-cache/clear", &b.to_string());
    let (st, body) = clear(json!({"model": "m"}));
    assert_eq!(st, 409, "{body}");
    let (st, _) = clear(json!({"model": "nope"}));
    assert_eq!(st, 404);
    let (st, body) = clear(json!({"dir": base.display().to_string()}));
    assert_eq!(st, 400, "{body}");
    assert_eq!(std::fs::read_dir(&pc).unwrap().count(), 4);
    let (st, body) = clear(json!({"fingerprint": "fp-one", "dir": pc.display().to_string()}));
    assert_eq!((st, &json_of(&body)["removed"]), (200, &json!(2)), "{body}");
    assert!(!pc.join("a.oxsnap").exists() && !pc.join("b.oxsnap").exists() && pc.join("c.oxsnap").exists());
    let (st, body) = clear(json!({}));
    assert_eq!((st, &json_of(&body)["removed"]), (200, &json!(1)), "{body}");
    assert!(!pc.join("c.oxsnap").exists());
    assert!(pc.join("notes.txt").exists(), "only snapshots are removed");
    let (_, body) = request(a, "GET", "/api/web/activity", "");
    assert_eq!(json_of(&body)["prompt_cache"]["entries"], 0);

    // No model streams from disk here: nothing to free.
    let (st, body) = request(a, "POST", "/api/web/caches/free", "{}");
    assert_eq!((st, &json_of(&body)["freed"]), (200, &json!(0)), "{body}");
    let (st, _) = request(a, "POST", "/api/web/caches/free", r#"{"model": "nope"}"#);
    assert_eq!(st, 404);

    // Another site's page changes nothing.
    let evil = ["Host: localhost", "Origin: http://evil.example", "Content-Type: application/json"];
    fake_snapshot(&pc, "d", "fp-two", "gemma3", &[5]);
    for p in [
        "/api/web/prompt-cache/clear",
        "/api/web/requests/req-1/cancel",
        "/api/web/caches/free",
    ] {
        let (st, _) = request_with(a, "POST", p, &evil, "{}");
        assert_eq!(st, 403, "{p}");
    }
    assert!(pc.join("d.oxsnap").exists());
    s.stop().unwrap();

    // With an API key: the key is needed for all of it.
    let s = serve(&format!("web=1; api_key=k; local_admin=0; prompt_cache={}", pc.display()));
    for (m, p) in [
        ("GET", "/api/web/activity"),
        ("GET", "/api/web/requests"),
        ("POST", "/api/web/prompt-cache/clear"),
    ] {
        let (st, _) = request(s.addr(), m, p, "{}");
        assert_eq!(st, 401, "{p}");
    }
    let (st, _) = request_with(
        s.addr(),
        "GET",
        "/api/web/activity",
        &["Host: localhost", "Authorization: Bearer k"],
        "",
    );
    assert_eq!(st, 200);
    s.stop().unwrap();

    // A non-loopback listener without a key: the status reads, the actions are refused.
    let o = options(&format!("web=1; log=0; listen=0.0.0.0:0; prompt_cache={}", pc.display())).unwrap();
    let api = Api::new(o).unwrap();
    let get = oxinfer::server::ApiRequest::new("GET", "/api/web/activity", None, vec![]);
    assert_eq!(api.handle(&get).collect().status, 200);
    for p in [
        "/api/web/prompt-cache/clear",
        "/api/web/requests/req-1/cancel",
        "/api/web/caches/free",
    ] {
        let r = api.handle(&oxinfer::server::ApiRequest::post_json(p, "{}")).collect();
        assert_eq!(r.status, 403, "{p}");
        assert_eq!(serde_json::from_slice::<Value>(&r.body).unwrap()["error"]["code"], "read_only");
    }
    assert!(pc.join("d.oxsnap").exists());
    // The library: the same report and actions.
    assert_eq!(api.status()["prompt_cache"]["entries"], 1);
    assert!(api.requests().is_empty() && !api.cancel("req-1"));
    assert_eq!(api.clear_prompt_cache(None).unwrap().entries, 1);
    assert_eq!(api.free_caches(None).unwrap(), 0);
    std::fs::remove_dir_all(&base).ok();
}

/// Polls `/api/web/requests` until a request matches `pred`; returns it.
fn wait_request(a: SocketAddr, what: &str, pred: impl Fn(&Value) -> bool) -> Value {
    let t0 = std::time::Instant::now();
    loop {
        let (_, body) = request(a, "GET", "/api/web/requests", "");
        let v = json_of(&body);
        if let Some(r) = v["data"].as_array().unwrap().iter().find(|r| pred(r)) {
            return r.clone();
        }
        if t0.elapsed().as_secs() >= 120 {
            let (_, act) = request(a, "GET", "/api/web/activity", "");
            panic!("no request {what} after 120 s: {v}; recent: {}", json_of(&act)["recent"]);
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

/// Cancelling requests (running, queued, streamed) and unloading a model, with a tiny random
/// SD 3.5 (denoising steps are its stopping points).
#[test]
fn cancel_requests_and_unload_models() {
    let dir = oxinfer::testdir::path("cancel-sd3");
    oxinfer::sd3::tiny::write_tiny_release(&dir).unwrap();
    let s = serve(&format!("web=1; model=sd3={},device=cpu", dir.display()));
    let a = s.addr();
    // Far more steps than the test waits for.
    let slow = json!({"model": "sd3", "prompt": "a fox", "size": "256x256", "steps": 100000, "seed": 1}).to_string();
    let spawn = |body: String| std::thread::spawn(move || request(a, "POST", "/v1/images/generations", &body));
    let cancel = |id: &str| request(a, "POST", &format!("/api/web/requests/{id}/cancel"), "{}");

    let running = spawn(slow.clone());
    let r = wait_request(a, "denoising", |r| r["step"]["done"].as_u64() > Some(0));
    assert_eq!(
        (&r["kind"], &r["model"], &r["stage"]),
        (&json!("image"), &json!("sd3"), &json!("generating")),
        "{r}"
    );
    assert_eq!((&r["endpoint"], &r["stream"]), (&json!("/v1/images/generations"), &json!(false)));
    assert!(r["client"].as_str().unwrap().starts_with("127.0.0.1:"), "{r}");
    let id = r["id"].as_str().unwrap().to_string();

    // A second request waits for the model; cancelled, it gives up at once.
    let queued = spawn(slow.clone());
    let q = wait_request(a, "queued", |r| r["stage"] == "queued");
    let (st, body) = cancel(q["id"].as_str().unwrap());
    assert_eq!(st, 200, "{body}");
    let (st, body) = queued.join().unwrap();
    assert_eq!((st, &json_of(&body)["error"]["code"]), (499, &json!("cancelled")), "{body}");

    // The running one stops at its next step.
    let t0 = std::time::Instant::now();
    let (st, body) = cancel(&id);
    assert_eq!((st, &json_of(&body)["cancelled"]), (200, &json!(true)), "{body}");
    let (st, body) = running.join().unwrap();
    assert_eq!((st, &json_of(&body)["error"]["code"]), (499, &json!("cancelled")), "{body}");
    assert!(t0.elapsed().as_secs() < 30, "stopped after {:?}", t0.elapsed());
    let (_, body) = request(a, "GET", "/api/web/activity", "");
    let v = json_of(&body);
    assert_eq!(v["requests"], json!([]), "{v}");
    assert_eq!((&v["served"], &v["cancelled"]), (&json!(2), &json!(2)));
    assert_eq!(v["recent"][0]["outcome"], "cancelled");
    assert_eq!(v["models"][0]["state"], "ready", "its slot is free again");

    // Streamed: the stream ends with an error event.
    let mut sreq = json_of(&slow);
    sreq["stream"] = json!(true);
    let streamed = spawn(sreq.to_string());
    let r = wait_request(a, "streamed", |r| r["stream"] == true && r["step"]["done"].as_u64() > Some(0));
    cancel(r["id"].as_str().unwrap());
    let (st, body) = streamed.join().unwrap();
    assert_eq!(st, 200);
    let ev = events(&body);
    let (name, err) = ev.last().unwrap();
    assert_eq!((name.as_str(), &err["error"]["code"]), ("error", &json!("cancelled")), "{body}");

    // The model serves the next request as usual.
    let quick = json!({"model": "sd3", "prompt": "a fox", "size": "64x64", "steps": 2, "seed": 1}).to_string();
    let (st, body) = request(a, "POST", "/v1/images/generations", &quick);
    assert_eq!(st, 200, "{body}");

    // Unloading: refused while a request uses the model, unless its requests are cancelled.
    let busy = spawn(slow.clone());
    wait_request(a, "busy", |r| r["step"]["done"].as_u64() > Some(0));
    let (st, body) = request(a, "POST", "/api/web/models/unload", r#"{"id": "sd3"}"#);
    assert_eq!(st, 409, "{body}");
    let (st, body) = request(a, "POST", "/api/web/models/unload", r#"{"id": "sd3", "cancel": true}"#);
    let v = json_of(&body);
    assert_eq!((st, &v["unloaded"], &v["cancelled"]), (200, &json!(true), &json!(1)), "{body}");
    assert_eq!(busy.join().unwrap().0, 499);
    let (_, body) = request(a, "GET", "/api/web/activity", "");
    let m = &json_of(&body)["models"][0];
    assert_eq!(
        (&m["loaded"], &m["state"], &m["memory"]),
        (&json!(false), &json!("unloaded"), &json!(0)),
        "{m}"
    );
    // Loaded again by a request, then unloaded while idle.
    let (st, _) = request(a, "POST", "/v1/images/generations", &quick);
    assert_eq!(st, 200);
    let (_, body) = request(a, "GET", "/api/web/activity", "");
    let m = &json_of(&body)["models"][0];
    assert_eq!(m["loaded"], true, "{m}");
    assert!(m["loaded_at"].is_u64() && m["load_secs"].is_number(), "{m}");
    let (st, body) = request(a, "POST", "/api/web/models/unload", r#"{"id": "sd3"}"#);
    assert_eq!((st, &json_of(&body)["unloaded"]), (200, &json!(true)), "{body}");
    s.stop().unwrap();
    std::fs::remove_dir_all(&dir).ok();
}

/// Cancelling a chat completion mid-reply, and clearing a loaded model's prompt-cache snapshots.
#[test]
fn cancel_chat_and_clear_prompt_cache_with_a_model() {
    let model = TinyChat::new("cancel");
    let chat = model.source();
    let pc = oxinfer::testdir::path("status-pc");
    let _ = std::fs::remove_dir_all(&pc);
    fake_snapshot(&pc, "other", "another-model", "gemma3", &[1, 2, 3]);
    let s = serve(&format!("web=1; model=chat={chat}; prompt_cache={}", pc.display()));
    let a = s.addr();
    let system = "You are a careful assistant for a library. ".repeat(12);
    let long = json!({"model": "chat", "max_tokens": 3000, "temperature": 0, "messages": [
        {"role": "system", "content": system.clone()}, {"role": "user", "content": "Write a very long story about a lighthouse."}]})
    .to_string();
    let t = std::thread::spawn(move || request(a, "POST", "/v1/chat/completions", &long));
    let r = wait_request(a, "generating", |r| r["tokens"].as_u64() > Some(5));
    assert_eq!((&r["kind"], &r["model"]), (&json!("chat"), &json!("chat")), "{r}");
    let t0 = std::time::Instant::now();
    let (st, _) = request(a, "POST", &format!("/api/web/requests/{}/cancel", r["id"].as_str().unwrap()), "{}");
    assert_eq!(st, 200);
    let (st, body) = t.join().unwrap();
    assert_eq!((st, &json_of(&body)["error"]["code"]), (499, &json!("cancelled")), "{body}");
    assert!(t0.elapsed().as_secs() < 5, "stopped after {:?}", t0.elapsed());
    let (_, body) = request(a, "GET", "/api/web/activity", "");
    let v = json_of(&body);
    let m = &v["models"][0];
    assert_eq!((&m["loaded"], &m["state"]), (&json!(true), &json!("ready")), "{m}");
    assert!(m["device"].is_string() && m["model_type"].is_string(), "{m}");
    assert!(v["recent"][0]["tokens"].as_u64() > Some(5));
    // A finished reply is stored; clearing the model's snapshots leaves the other model's.
    let short = json!({"model": "chat", "max_tokens": 10, "temperature": 0, "messages": [
        {"role": "system", "content": system}, {"role": "user", "content": "Name one famous library."}]})
    .to_string();
    let (st, body) = request(a, "POST", "/v1/chat/completions", &short);
    assert_eq!(st, 200, "{body}");
    let mine = || {
        let (_, body) = request(a, "GET", "/api/web/prompt-cache", "");
        let v = json_of(&body);
        v["dirs"][0]["models"]
            .as_array()
            .unwrap()
            .iter()
            .find(|g| g["ids"] == json!(["chat"]))
            .map(|g| g["entries"].as_u64().unwrap())
            .unwrap_or(0)
    };
    let t0 = std::time::Instant::now();
    while mine() == 0 {
        assert!(t0.elapsed().as_secs() < 30, "no snapshot stored");
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    let (st, body) = request(a, "POST", "/api/web/prompt-cache/clear", r#"{"model": "chat"}"#);
    assert_eq!(st, 200, "{body}");
    assert!(json_of(&body)["removed"].as_u64() > Some(0), "{body}");
    assert_eq!(mine(), 0);
    assert!(pc.join("other.oxsnap").exists());
    s.stop().unwrap();
    std::fs::remove_dir_all(&pc).ok();
}

/// Use the same producer as HTTP with an exact disconnect point. No kernel buffering or
/// timing assumptions about how many tokens the model can produce before a cancel.
#[test]
fn text_stream_cancellation_and_disconnect() {
    use oxinfer::server::{ApiRequest, Output};
    let model = TinyChat::new("disconnect");
    let api = Api::new(options(&format!("log=0; model=m={},device=cpu,parallel=1", model.0.display())).unwrap()).unwrap();
    for path in ["/v1/chat/completions", "/v1/completions", "/v1/messages"] {
        let req = ApiRequest::post_json(
            path,
            &json!({
                "model": "m", "messages": [{"role":"user","content":"hi"}], "prompt": "hi",
                "stream": true, "stream_options": {"include_usage": true}, "temperature": 0, "max_tokens": 12
            })
            .to_string(),
        );
        for disconnect in [false, true] {
            let Output::Stream { producer, .. } = api.handle(&req) else {
                panic!("{path}")
            };
            let mut body = String::new();
            let mut stopped = false;
            producer(&mut |bytes| {
                assert!(!(disconnect && stopped), "wrote after disconnect on {path}");
                body.push_str(std::str::from_utf8(bytes).unwrap());
                let r = &api.requests()[0];
                if !stopped && r.tokens > 0 {
                    stopped = true;
                    assert!(api.unload("m").is_err(), "unloaded a busy model");
                    if disconnect {
                        return false;
                    }
                    assert!(api.cancel(&r.id));
                }
                true
            });
            assert!(stopped, "{path}: {body}");
            assert!(api.requests().is_empty());
            assert_eq!(api.status()["recent"][0]["outcome"], "cancelled", "{path}: {body}");
            if !disconnect {
                let events = sse_events(&body);
                assert_eq!(events.iter().filter(|e| e.get("error").is_some()).count(), 1, "{body}");
                let last = events.last().unwrap();
                if path == "/v1/messages" {
                    assert_eq!(last["type"], "error", "{body}");
                    assert!(!body.contains("message_stop") && !body.contains("[DONE]"), "{body}");
                } else {
                    assert_eq!(last["error"]["code"], "cancelled", "{body}");
                    assert!(body.ends_with("data: [DONE]\n\n"), "{body}");
                }
            }
        }
        // Neither kind of interruption affects a subsequent use of the same session.
        let response = api.handle(&req).collect();
        let body = String::from_utf8(response.body).unwrap();
        assert!(
            body.contains(if path == "/v1/messages" { "message_stop" } else { "[DONE]" }),
            "{body}"
        );
        assert!(!body.contains("\"error\""), "{body}");
        // Post-response cache maintenance can still be acquiring the model slot.
        // Unload is nonblocking, so retry just that transient busy result.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        loop {
            match api.unload("m") {
                Err(err) if err.to_string().contains("is in use") && std::time::Instant::now() < deadline => {
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                result => {
                    assert!(result.unwrap());
                    break;
                }
            }
        }
    }
}

/// Concurrent chat requests on one model (`parallel`, `crate::batch`): each streamed reply equals
/// the one its request gets alone (greedy), with the decode steps batched.
#[test]
fn concurrent_chats_match_alone() {
    let model = TinyChat::new("parallel");
    let chat = model.source();
    let prompts: Vec<String> = (0..4)
        .map(|i| {
            format!(
                "Request {i}. {} Write a short story about it.",
                "The river and the lantern. ".repeat(20 * i + 3)
            )
        })
        .collect();
    let replies = |s: &http::Running, at_once: bool| -> Vec<String> {
        let addr = s.addr();
        let ask = move |p: String| {
            let req =
                json!({"model": "chat", "messages": [{"role": "user", "content": p}], "temperature": 0, "max_tokens": 48, "stream": true});
            let (st, body) = request(addr, "POST", "/v1/chat/completions", &req.to_string());
            assert_eq!(st, 200, "{body}");
            body.lines()
                .filter_map(|l| l.strip_prefix("data: "))
                .filter_map(|d| serde_json::from_str::<Value>(d).ok())
                .filter_map(|c| c["choices"][0]["delta"]["content"].as_str().map(str::to_string))
                .collect::<String>()
        };
        if at_once {
            let hs: Vec<_> = prompts.iter().cloned().map(|p| std::thread::spawn(move || ask(p))).collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        } else {
            prompts.iter().cloned().map(ask).collect()
        }
    };
    let s = serve(&format!("model=chat={chat},parallel=4"));
    let together = replies(&s, true);
    s.stop().unwrap();
    let s = serve(&format!("model=chat={chat},parallel=1"));
    let alone = replies(&s, false);
    s.stop().unwrap();
    for (i, (a, b)) in together.iter().zip(&alone).enumerate() {
        assert!(!a.is_empty(), "request {i}: empty reply");
        assert_eq!(a, b, "request {i}");
    }
}

/// A reply does not depend on the session its request lands on: eight requests at once on a
/// model with eight sessions that each served another request before (so every request keeps
/// what its session shares with it: the chat template's start and the system prompt) give the
/// replies of a server that serves each of them first, and so do the same eight sent again one
/// by one (each then finds a session that holds a prompt: its own, or another's), and the next
/// turns of the first two (their sessions hold the conversation and its reply, which is read
/// again) against servers that read each conversation first.
#[test]
fn chats_on_used_sessions_match_alone() {
    let model = TinyChat::new("used");
    used_sessions_match_alone(&model.source());
}

/// [`chats_on_used_sessions_match_alone`] on the tiny Qwen4, whose sessions go back to
/// checkpoints (recurrent layers, n-gram conv state, indexer keys): plain, and with its MTP
/// layer (rounds alone, plain batched steps beside other requests).
#[test]
fn qwen4_chats_on_used_sessions_match_alone() {
    let dir = oxinfer::testdir::path("server-used-qwen4");
    oxinfer::qwen::tiny::write_qwen4(&dir, false).unwrap();
    for mtp in [0, 1] {
        used_sessions_match_alone(&format!("{},device=cpu,mtp={mtp},lookup=0", dir.display()));
    }
    std::fs::remove_dir_all(&dir).ok();
}

fn used_sessions_match_alone(chat: &str) {
    const SYSTEM: &str = "You tell short stories in plain words.";
    let prompt = |i: usize, what: &str| {
        format!(
            "{what} {i}. {} Write a short story about it.",
            "The river and the lantern. ".repeat(3 * i + 2)
        )
    };
    fn send(addr: std::net::SocketAddr, messages: Value) -> String {
        let req = json!({"model": "chat", "messages": messages, "temperature": 0, "max_tokens": 32, "stream": true});
        let (st, body) = request(addr, "POST", "/v1/chat/completions", &req.to_string());
        assert_eq!(st, 200, "{body}");
        body.lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .filter_map(|d| serde_json::from_str::<Value>(d).ok())
            .filter_map(|c| c["choices"][0]["delta"]["content"].as_str().map(str::to_string))
            .collect::<String>()
    }
    let ask = |addr: std::net::SocketAddr, p: String| -> String {
        send(addr, json!([{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}]))
    };
    let next = |addr: std::net::SocketAddr, i: usize, reply: &str| -> String {
        send(
            addr,
            json!([{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt(i, "Request")},
                {"role": "assistant", "content": reply}, {"role": "user", "content": "And then what happened?"}]),
        )
    };
    let at_once = |addr: std::net::SocketAddr, what: &'static str| -> Vec<String> {
        let hs: Vec<_> = (0..8)
            .map(|i| (ask, prompt(i, what)))
            .map(|(ask, p)| std::thread::spawn(move || ask(addr, p)))
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    };
    // Each request first on a server of its own.
    let alone: Vec<String> = (0..8)
        .map(|i| {
            let s = serve(&format!("model=chat={chat},parallel=1"));
            let r = ask(s.addr(), prompt(i, "Request"));
            s.stop().unwrap();
            r
        })
        .collect();
    let next_alone: Vec<String> = (0..2)
        .map(|i| {
            let s = serve(&format!("model=chat={chat},parallel=1"));
            let r = next(s.addr(), i, &alone[i]);
            s.stop().unwrap();
            r
        })
        .collect();
    let s = serve(&format!("model=chat={chat},parallel=8"));
    at_once(s.addr(), "Another");
    let together = at_once(s.addr(), "Request");
    let again: Vec<String> = (0..8).map(|i| ask(s.addr(), prompt(i, "Request"))).collect();
    let next_turns: Vec<String> = (0..2).map(|i| next(s.addr(), i, &alone[i])).collect();
    s.stop().unwrap();
    for i in 0..8 {
        assert!(!alone[i].is_empty(), "request {i}: empty reply");
        assert_eq!(together[i], alone[i], "request {i} on a used session");
        assert_eq!(again[i], alone[i], "request {i} sent again");
    }
    for i in 0..2 {
        assert_eq!(next_turns[i], next_alone[i], "request {i}'s next turn");
    }
}

/// The page's system prompt has the date and no time of day (as the command line's): the same
/// text all day, so that a conversation started from a page opened anew finds the prompt cache
/// of the earlier ones, and its reply at temperature 0 repeats. Read from the bundle the
/// server serves, which is built from `web/src/lib/tools.js`.
#[test]
fn web_page_system_prompt_is_the_same_all_day() {
    if !oxinfer::server::web::has_gui() {
        return;
    }
    let (cache, _) = temp_cache("pageprompt");
    let s = serve(&format!("web=1; cache_dir={}", cache.display()));
    let a = s.addr();
    let (st, page) = request_with(a, "GET", "/", &["Host: localhost"], "");
    assert_eq!(st, 200);
    let at = page.find("assets/index-").expect("the page's script");
    let end = at + page[at..].find(".js").expect("a .js asset") + 3;
    assert!(!page[at..end].contains('"'), "{}", &page[at..end]);
    let (st, js) = request_with(a, "GET", &format!("/{}", &page[at..end]), &["Host: localhost"], "");
    assert_eq!(st, 200);
    assert!(
        js.contains("Local date when this conversation started: "),
        "the bundle is not built from web/src"
    );
    for gone in ["date and time when this conversation started", "the time above may be stale"] {
        assert!(!js.contains(gone), "{gone:?} is still in the bundle");
    }
    s.stop().unwrap();
    std::fs::remove_dir_all(cache.parent().unwrap()).ok();
}

/// A load by hand that names a listed model by its id loads that model, as its listing has it:
/// read as a source, the id replaced the entry by a repository of that name (which the load
/// then looked for on the hub while the answer said "queued").
#[test]
fn web_load_names_a_listed_model() {
    let model = TinyChat::new("webload");
    let (cache, _) = temp_cache("webload");
    let source = model.0.display().to_string();
    let s = serve(&format!(
        "web=1; cache_dir={}; model=ds={source},device=cpu,max_tokens=7",
        cache.display()
    ));
    let a = s.addr();
    let local = ["Host: localhost", "Content-Type: application/json"];
    let listed = || {
        let (st, body) = request_with(a, "GET", "/api/web/models", &local, "");
        assert_eq!(st, 200, "{body}");
        let v = json_of(&body);
        let data = v["data"].as_array().unwrap();
        assert_eq!(data.len(), 1, "{v}");
        data[0].clone()
    };
    let before = listed();
    assert_eq!((&before["id"], &before["state"]), (&json!("ds"), &json!("unloaded")), "{before}");
    let wait = |want: &str| {
        let t0 = std::time::Instant::now();
        loop {
            let m = listed();
            if m["state"] == want {
                return m;
            }
            assert!(m["state"] != "error" && t0.elapsed().as_secs() < 120, "waiting for {want}: {m}");
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
    };
    let (st, body) = request_with(a, "POST", "/api/web/models/load", &local, &json!({"model": "ds"}).to_string());
    assert_eq!(st, 200, "{body}");
    let v = json_of(&body);
    assert_eq!(v["id"], "ds", "{v}");
    assert!(
        ["queued", "loading", "ready"].contains(&v["load"]["state"].as_str().unwrap()),
        "{v}"
    );
    let m = wait("ready");
    assert_eq!((&m["source"], &m["options"]), (&before["source"], &before["options"]), "{m}");
    assert_eq!(m["load"]["kind"], "chat", "{m}");
    // Loaded: the same call answers "ready" and changes nothing.
    let (st, body) = request_with(a, "POST", "/api/web/models/load", &local, &json!({"model": "ds"}).to_string());
    assert_eq!((st, &json_of(&body)["load"]["state"]), (200, &json!("ready")), "{body}");
    assert_eq!(listed()["source"], before["source"]);
    // With options: the listed source under them (the model is replaced, and loads again).
    let opts = json!({"model": "ds", "options": ["device=cpu", "max_tokens=5"]});
    let (st, body) = request_with(a, "POST", "/api/web/models/load", &local, &opts.to_string());
    assert_eq!(st, 200, "{body}");
    let m = wait("ready");
    assert_eq!(
        (&m["source"], &m["options"]),
        (&before["source"], &json!(["device=cpu", "max_tokens=5"])),
        "{m}"
    );
    // What the page sends (source, id and options) is the same model.
    let page = json!({"model": source, "id": "ds", "options": {"device": "cpu", "max_tokens": 5}});
    let (st, body) = request_with(a, "POST", "/api/web/models/load", &local, &page.to_string());
    assert_eq!((st, &json_of(&body)["load"]["state"]), (200, &json!("ready")), "{body}");
    // A list entry that is no KEY=VALUE is refused.
    let bad = json!({"model": "ds", "options": ["device"]});
    let (st, body) = request_with(a, "POST", "/api/web/models/load", &local, &bad.to_string());
    assert_eq!(st, 400, "{body}");
    s.stop().unwrap();
    std::fs::remove_dir_all(cache.parent().unwrap()).ok();
}

/// DeepSeek V4.1: four requests at once (their decode steps batched, `parallel=4`) each get the
/// reply they get alone (`parallel=1`, one after the other), at temperature 0, with prompts of
/// different lengths and prompt lookup on (its default) and off.
#[test]
fn deepseek41_concurrent_chats_match_alone() {
    let dir = oxinfer::testdir::path("ds41-server-parallel");
    oxinfer::deepseek4::tiny::write_chat(&dir, true, json!({})).unwrap();
    let prompts: Vec<String> = (0..4)
        .map(|i| format!("Request {i}. {} Tell me about it.", "The river and the lantern. ".repeat(6 * i + 1)))
        .collect();
    let replies = |s: &http::Running, model: &str, at_once: bool| -> Vec<Value> {
        let addr = s.addr();
        let model = model.to_string();
        let ask = move |p: String| {
            let req = json!({"model": model, "messages": [{"role": "user", "content": p}], "temperature": 0, "max_tokens": 40,
                "return_token_ids": true});
            let (st, body) = request(addr, "POST", "/v1/chat/completions", &req.to_string());
            assert_eq!(st, 200, "{body}");
            json_of(&body)["choices"][0]["token_ids"].clone()
        };
        if at_once {
            let hs: Vec<_> = prompts
                .iter()
                .cloned()
                .map(|p| {
                    let ask = ask.clone();
                    std::thread::spawn(move || ask(p))
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        } else {
            prompts.iter().cloned().map(ask).collect()
        }
    };
    let models = |parallel: usize| {
        format!(
            "model=ds={0},device=cpu,parallel={parallel}; model=plain={0},device=cpu,lookup=off,parallel={parallel}",
            dir.display()
        )
    };
    let s = serve(&models(4));
    let together = [replies(&s, "ds", true), replies(&s, "plain", true)];
    s.stop().unwrap();
    let s = serve(&models(1));
    let alone = [replies(&s, "ds", false), replies(&s, "plain", false)];
    s.stop().unwrap();
    for (which, (t, a)) in together.iter().zip(&alone).enumerate() {
        for (i, (t, a)) in t.iter().zip(a).enumerate() {
            assert!(a.as_array().is_some_and(|x| !x.is_empty()), "model {which}, request {i}: {a}");
            assert_eq!(t, a, "model {which}, request {i}");
        }
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// Mistral 5 (the tiny one, with its MTP head): four requests at once (`parallel=4`) each get
/// the reply they get alone (`parallel=1`, one after the other), at temperature 0, with prompts
/// of different lengths: with prompt lookup (the default), without, and with the MTP head's
/// drafts; with a tool list on `/v1/chat/completions`, and on `/v1/messages`, streamed or not.
#[test]
fn mistral5_concurrent_chats_match_alone() {
    let dir = oxinfer::testdir::path("mi5-server-parallel");
    oxinfer::mistral5::tiny::write_engine_model(&dir).unwrap();
    let prompts: Vec<String> = (0..4)
        .map(|i| format!("Request {i}. {} Tell me about it.", "The river and the lantern. ".repeat(6 * i + 1)))
        .collect();
    let replies = |s: &http::Running, model: &str, at_once: bool| -> Vec<Value> {
        let addr = s.addr();
        let model = model.to_string();
        let ask = move |p: String| {
            let req = json!({"model": model, "messages": [{"role": "user", "content": p}], "temperature": 0, "max_tokens": 40,
                "return_token_ids": true});
            let (st, body) = request(addr, "POST", "/v1/chat/completions", &req.to_string());
            assert_eq!(st, 200, "{body}");
            json_of(&body)["choices"][0]["token_ids"].clone()
        };
        if at_once {
            let hs: Vec<_> = prompts
                .iter()
                .cloned()
                .map(|p| {
                    let ask = ask.clone();
                    std::thread::spawn(move || ask(p))
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        } else {
            prompts.iter().cloned().map(ask).collect()
        }
    };
    let names = ["m", "plain", "mtp"];
    let models = |parallel: usize| {
        format!(
            "model=m={0},device=cpu,parallel={parallel}; model=plain={0},device=cpu,lookup=off,parallel={parallel}; \
             model=mtp={0},device=cpu,mtp=on,parallel={parallel}",
            dir.display()
        )
    };
    let s = serve(&models(4));
    let together: Vec<_> = names.iter().map(|n| replies(&s, n, true)).collect();
    s.stop().unwrap();
    let s = serve(&models(1));
    let alone: Vec<_> = names.iter().map(|n| replies(&s, n, false)).collect();
    for (which, (t, a)) in together.iter().zip(&alone).enumerate() {
        for (i, (t, a)) in t.iter().zip(a).enumerate() {
            assert!(
                a.as_array().is_some_and(|x| !x.is_empty()),
                "model {}, request {i}: {a}",
                names[which]
            );
            assert_eq!(t, a, "model {}, request {i}", names[which]);
        }
    }
    // The three ways of decoding give one reply.
    assert_eq!(alone[0], alone[1], "prompt lookup");
    assert_eq!(alone[2], alone[1], "MTP drafts");

    // Both chat endpoints with a tool list, streamed or not: the same tokens.
    let a = s.addr();
    let q = "What is the weather in Paris?";
    let params = json!({"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]});
    let oai = |stream: bool| {
        json!({"model": "plain", "temperature": 0, "max_tokens": 24, "stream": stream,
            "tools": [{"type": "function", "function": {"name": "get_weather", "description": "The weather in a city", "parameters": params}}],
            "messages": [{"role": "user", "content": q}]})
    };
    let (st, out) = request(a, "POST", "/v1/chat/completions", &oai(false).to_string());
    assert_eq!(st, 200, "{out}");
    let v = json_of(&out);
    let n = v["usage"]["completion_tokens"].as_u64().unwrap();
    assert!(n > 0 && v["usage"]["prompt_tokens"].as_u64().unwrap() > 20, "{out}");
    let (st, out) = request(a, "POST", "/v1/chat/completions", &oai(true).to_string());
    assert_eq!(st, 200, "{out}");
    assert!(out.contains("data: [DONE]"), "{out}");
    let ant = |stream: bool| {
        json!({"model": "plain", "temperature": 0, "max_tokens": 24, "stream": stream,
            "tools": [{"name": "get_weather", "description": "The weather in a city", "input_schema": params}],
            "messages": [{"role": "user", "content": q}]})
    };
    let (st, out) = request(a, "POST", "/v1/messages", &ant(false).to_string());
    assert_eq!(st, 200, "{out}");
    let m = json_of(&out);
    assert_eq!(m["usage"]["output_tokens"].as_u64(), Some(n), "{out}");
    // (The same prompt, token for token: all of it but the last token is read from the cache.)
    let u = &m["usage"];
    let fed = u["input_tokens"].as_u64().unwrap() + u["cache_read_input_tokens"].as_u64().unwrap_or(0);
    assert_eq!(Some(fed), v["usage"]["prompt_tokens"].as_u64(), "{out}");
    assert_eq!(u["input_tokens"].as_u64(), Some(1), "{out}");
    let (st, out) = request(a, "POST", "/v1/messages", &ant(true).to_string());
    assert_eq!(st, 200, "{out}");
    for e in ["event: message_start", "event: message_delta", "event: message_stop"] {
        assert!(out.contains(e), "{e} missing: {out}");
    }
    s.stop().unwrap();
    std::fs::remove_dir_all(&dir).ok();
}

/// Muse Glimmer (the tiny one in the NVFP4 release's layout, with its DFlash-2 drafter): four
/// requests at once (`parallel=4`) each get the reply they get alone (`parallel=1`, one after
/// the other), at temperature 0, with prompts of different lengths: with prompt lookup (the
/// default), without, and with the drafter; with a tool list on `/v1/chat/completions`, and on
/// `/v1/messages`, streamed or not.
#[test]
fn glimmer_concurrent_chats_match_alone() {
    use oxinfer::glimmer::tiny;
    let dir = oxinfer::testdir::path("glimmer-server-parallel");
    tiny::write_tiny_nvfp4(&dir, &tiny::tiny_config(tiny::TINY_VOCAB, json!({}))).unwrap();
    let draft = dir.join("dspark-draft");
    tiny::write_tiny_draft(&draft, &tiny::tiny_draft_config(tiny::TINY_VOCAB), tiny::DraftForm::Nvfp4).unwrap();
    let prompts: Vec<String> = (0..4)
        .map(|i| format!("Request {i}. {} Tell me about it.", "The river and the lantern. ".repeat(6 * i + 1)))
        .collect();
    let replies = |s: &http::Running, model: &str, at_once: bool| -> Vec<Value> {
        let addr = s.addr();
        let model = model.to_string();
        let ask = move |p: String| {
            let req = json!({"model": model, "messages": [{"role": "user", "content": p}], "temperature": 0, "max_tokens": 40,
                "return_token_ids": true});
            let (st, body) = request(addr, "POST", "/v1/chat/completions", &req.to_string());
            assert_eq!(st, 200, "{body}");
            json_of(&body)["choices"][0]["token_ids"].clone()
        };
        if at_once {
            let hs: Vec<_> = prompts
                .iter()
                .cloned()
                .map(|p| {
                    let ask = ask.clone();
                    std::thread::spawn(move || ask(p))
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        } else {
            prompts.iter().cloned().map(ask).collect()
        }
    };
    let names = ["m", "plain", "draft"];
    let models = |parallel: usize| {
        format!(
            "model=m={0},device=cpu,parallel={parallel}; model=plain={0},device=cpu,lookup=off,parallel={parallel}; \
             model=draft={0},device=cpu,draft={1},draft_fixed=on,parallel={parallel}",
            dir.display(),
            draft.display()
        )
    };
    let s = serve(&models(4));
    let together: Vec<_> = names.iter().map(|n| replies(&s, n, true)).collect();
    s.stop().unwrap();
    let s = serve(&models(1));
    let alone: Vec<_> = names.iter().map(|n| replies(&s, n, false)).collect();
    for (which, (t, a)) in together.iter().zip(&alone).enumerate() {
        for (i, (t, a)) in t.iter().zip(a).enumerate() {
            assert!(
                a.as_array().is_some_and(|x| !x.is_empty()),
                "model {}, request {i}: {a}",
                names[which]
            );
            assert_eq!(t, a, "model {}, request {i}", names[which]);
        }
    }
    // The three ways of decoding give one reply.
    assert_eq!(alone[0], alone[1], "prompt lookup");
    assert_eq!(alone[2], alone[1], "the drafter's rounds");

    // Both chat endpoints with a tool list, streamed or not: the same tokens.
    let a = s.addr();
    let q = "What is the weather in Paris?";
    let params = json!({"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]});
    let oai = |stream: bool| {
        json!({"model": "plain", "temperature": 0, "max_tokens": 24, "stream": stream,
            "tools": [{"type": "function", "function": {"name": "get_weather", "description": "The weather in a city", "parameters": params}}],
            "messages": [{"role": "user", "content": q}]})
    };
    let (st, out) = request(a, "POST", "/v1/chat/completions", &oai(false).to_string());
    assert_eq!(st, 200, "{out}");
    let v = json_of(&out);
    let n = v["usage"]["completion_tokens"].as_u64().unwrap();
    assert!(n > 0 && v["usage"]["prompt_tokens"].as_u64().unwrap() > 20, "{out}");
    let (st, out) = request(a, "POST", "/v1/chat/completions", &oai(true).to_string());
    assert_eq!(st, 200, "{out}");
    assert!(out.contains("data: [DONE]"), "{out}");
    let ant = |stream: bool| {
        json!({"model": "plain", "temperature": 0, "max_tokens": 24, "stream": stream,
            "tools": [{"name": "get_weather", "description": "The weather in a city", "input_schema": params}],
            "messages": [{"role": "user", "content": q}]})
    };
    let (st, out) = request(a, "POST", "/v1/messages", &ant(false).to_string());
    assert_eq!(st, 200, "{out}");
    let m = json_of(&out);
    assert_eq!(m["usage"]["output_tokens"].as_u64(), Some(n), "{out}");
    // (The same prompt, token for token: all of it but the last token is read from the cache.)
    let u = &m["usage"];
    let fed = u["input_tokens"].as_u64().unwrap() + u["cache_read_input_tokens"].as_u64().unwrap_or(0);
    assert_eq!(Some(fed), v["usage"]["prompt_tokens"].as_u64(), "{out}");
    assert_eq!(u["input_tokens"].as_u64(), Some(1), "{out}");
    let (st, out) = request(a, "POST", "/v1/messages", &ant(true).to_string());
    assert_eq!(st, 200, "{out}");
    for e in ["event: message_start", "event: message_delta", "event: message_stop"] {
        assert!(out.contains(e), "{e} missing: {out}");
    }
    s.stop().unwrap();
    std::fs::remove_dir_all(&dir).ok();
}

/// A DSpark draft on a model with recurrent layers (the tiny Qwen3.5, and its MTP head): four
/// requests at once (`parallel=4`: their replies handed over to plain steps, batched) each get
/// the reply they get alone (`parallel=1`, one after the other), at temperature 0, and so does
/// the next turn of each conversation, which goes back to the checkpoint of the reply's start
/// and drafts again.
#[test]
fn qwen_drafts_concurrent_chats_match_alone() {
    let dir = oxinfer::testdir::path("q35-server-parallel");
    oxinfer::qwen::tiny::write(&dir, false, true).unwrap();
    let draft = dir.join("dspark-draft");
    oxinfer::qwen::tiny::write_draft(&draft, 11).unwrap();
    let prompts: Vec<String> = (0..4)
        .map(|i| format!("Request {i}. {} Tell me about it.", "The river and the lantern. ".repeat(6 * i + 1)))
        .collect();
    // Each conversation's two replies (token ids); the first turns at once or one by one.
    let replies = |s: &http::Running, model: &str, at_once: bool| -> Vec<[Value; 2]> {
        let addr = s.addr();
        let model = model.to_string();
        let ask = move |messages: Value| {
            let req = json!({"model": model, "messages": messages, "temperature": 0, "max_tokens": 40, "return_token_ids": true});
            let (st, body) = request(addr, "POST", "/v1/chat/completions", &req.to_string());
            assert_eq!(st, 200, "{body}");
            let v = json_of(&body);
            (v["choices"][0]["token_ids"].clone(), v["choices"][0]["message"]["content"].clone())
        };
        let first = |p: String| json!([{"role": "user", "content": p}]);
        let firsts: Vec<(Value, Value)> = if at_once {
            let hs: Vec<_> = prompts
                .iter()
                .cloned()
                .map(|p| {
                    let ask = ask.clone();
                    std::thread::spawn(move || ask(first(p)))
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        } else {
            prompts.iter().cloned().map(|p| ask(first(p))).collect()
        };
        prompts
            .iter()
            .zip(firsts)
            .map(|(p, (ids, text))| {
                let next = json!([{"role": "user", "content": p}, {"role": "assistant", "content": text},
                    {"role": "user", "content": "And tomorrow?"}]);
                [ids, ask(next).0]
            })
            .collect()
    };
    let models = |parallel: usize| {
        format!(
            "model=draft={0},device=cpu,mtp=off,draft={1},draft_fixed=on,draft_device=cpu,parallel={parallel}; \
             model=mtp={0},device=cpu,mtp=on,draft=none,parallel={parallel}",
            dir.display(),
            draft.display()
        )
    };
    let s = serve(&models(4));
    let together = [replies(&s, "draft", true), replies(&s, "mtp", true)];
    s.stop().unwrap();
    let s = serve(&models(1));
    let alone = [replies(&s, "draft", false), replies(&s, "mtp", false)];
    s.stop().unwrap();
    for (which, (t, a)) in together.iter().zip(&alone).enumerate() {
        for (i, (t, a)) in t.iter().zip(a).enumerate() {
            for turn in 0..2 {
                assert!(
                    a[turn].as_array().is_some_and(|x| !x.is_empty()),
                    "model {which}, request {i}, turn {turn}: {}",
                    a[turn]
                );
                assert_eq!(t[turn], a[turn], "model {which}, request {i}, turn {turn}");
            }
        }
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// Muse Glimmer with its DFlash-2 drafter (the tiny bf16 pair): four requests at once, each
/// started while the ones before it decode (`parallel=4`: their replies handed over to plain
/// steps, batched), each get the reply they get alone (`parallel=1`), at temperature 0, and so
/// does the next turn of each conversation, whose prompt pass first gives the draft the context
/// of the plain turn before it.
#[test]
fn glimmer_drafts_concurrent_chats_match_alone() {
    use oxinfer::glimmer::tiny;
    let dir = oxinfer::testdir::path("glimmer-server-drafts");
    let _ = std::fs::remove_dir_all(&dir);
    tiny::write_tiny(&dir, &tiny::tiny_config(tiny::TINY_VOCAB, json!({}))).unwrap();
    let draft = dir.join("dspark-draft");
    tiny::write_tiny_draft(&draft, &tiny::tiny_draft_config(tiny::TINY_VOCAB), tiny::DraftForm::Bf16).unwrap();
    let prompts: Vec<String> = (0..4)
        .map(|i| format!("Request {i}. {} Tell me about it.", "The river and the lantern. ".repeat(6 * i + 1)))
        .collect();
    let replies = |s: &http::Running, at_once: bool| -> Vec<[Value; 2]> {
        let addr = s.addr();
        let ask = move |messages: Value| {
            let req = json!({"model": "g", "messages": messages, "temperature": 0, "max_tokens": 120, "return_token_ids": true});
            let (st, body) = request(addr, "POST", "/v1/chat/completions", &req.to_string());
            assert_eq!(st, 200, "{body}");
            let v = json_of(&body);
            (v["choices"][0]["token_ids"].clone(), v["choices"][0]["message"]["content"].clone())
        };
        let first = |p: String| json!([{"role": "user", "content": p}]);
        let firsts: Vec<(Value, Value)> = if at_once {
            // (The later ones while the first decodes.)
            let hs: Vec<_> = prompts
                .iter()
                .cloned()
                .enumerate()
                .map(|(i, p)| {
                    std::thread::spawn(move || {
                        std::thread::sleep(std::time::Duration::from_millis(30 * i as u64));
                        ask(first(p))
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        } else {
            prompts.iter().cloned().map(|p| ask(first(p))).collect()
        };
        prompts
            .iter()
            .zip(firsts)
            .map(|(p, (ids, text))| {
                let next = json!([{"role": "user", "content": p}, {"role": "assistant", "content": text},
                    {"role": "user", "content": "And tomorrow?"}]);
                [ids, ask(next).0]
            })
            .collect()
    };
    let models = |parallel: usize| {
        format!(
            "model=g={0},device=cpu,draft={1},draft_fixed=on,draft_device=cpu,parallel={parallel}",
            dir.display(),
            draft.display()
        )
    };
    let s = serve(&models(4));
    let together = replies(&s, true);
    s.stop().unwrap();
    let s = serve(&models(1));
    let alone = replies(&s, false);
    s.stop().unwrap();
    for (i, (t, a)) in together.iter().zip(&alone).enumerate() {
        for turn in 0..2 {
            assert!(
                a[turn].as_array().is_some_and(|x| !x.is_empty()),
                "request {i}, turn {turn}: {}",
                a[turn]
            );
            assert_eq!(t[turn], a[turn], "request {i}, turn {turn}");
        }
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// Requests to the model `model` of the server at `addr` one after the other (streamed, each
/// sent again when it ends: the tiny models' replies stop on their own) until [`Load::stop`],
/// for the requests sent meanwhile to arrive while one decodes: [`Load::start`] returns once
/// the first has written tokens.
struct Load {
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    reader: std::thread::JoinHandle<()>,
}

impl Load {
    fn start(addr: SocketAddr, model: &str) -> Load {
        use std::sync::atomic::{AtomicBool, Ordering};
        let req = json!({"model": model, "messages": [{"role": "user", "content": "Count the stone and the river. Again. "}],
            "temperature": 0, "max_tokens": 3500, "stream": true})
        .to_string();
        let send = move || {
            let mut s = std::net::TcpStream::connect(addr).unwrap();
            write!(
                s,
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{req}",
                req.len()
            )
            .unwrap();
            s.set_read_timeout(Some(std::time::Duration::from_millis(20))).unwrap();
            s
        };
        let (stop, started) = (
            std::sync::Arc::new(AtomicBool::new(false)),
            std::sync::Arc::new(AtomicBool::new(false)),
        );
        let (st, go) = (stop.clone(), started.clone());
        // (Read all along: a client that does not read would hold the other requests' batched
        // steps back once the socket's buffers are full.)
        let reader = std::thread::spawn(move || {
            let (mut s, mut seen, mut buf) = (send(), Vec::new(), [0u8; 4096]);
            while !st.load(Ordering::SeqCst) {
                match s.read(&mut buf) {
                    Ok(0) => {
                        // (Its reply ended: the next one.)
                        assert!(go.load(Ordering::SeqCst), "the load request wrote no tokens");
                        s = send();
                    }
                    // (Until it has written a few tokens: its role, then text.)
                    Ok(n) if !go.load(Ordering::SeqCst) => {
                        seen.extend_from_slice(&buf[..n]);
                        if String::from_utf8_lossy(&seen).matches("\"content\":\"").count() >= 3 {
                            go.store(true, Ordering::SeqCst);
                        }
                    }
                    Ok(_) => {}
                    Err(e) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => {}
                    Err(e) => panic!("{e}"),
                }
            }
            // (Gone: the server cancels the request at its next token.)
            drop(s);
        });
        let t0 = std::time::Instant::now();
        while !started.load(Ordering::SeqCst) {
            assert!(!reader.is_finished(), "the load request failed");
            assert!(t0.elapsed().as_secs() < 120, "the load request decodes nothing");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        Load { stop, reader }
    }

    fn stop(self) {
        self.stop.store(true, std::sync::atomic::Ordering::SeqCst);
        self.reader.join().unwrap();
    }
}

/// Each conversation's two replies (token ids) from the server `s` and its model `model`, four
/// conversations: the first turns at once, each started 30 ms after the one before, all while
/// another request decodes ([`Load`]; `at_once`), or one by one; the second turns one by one
/// after them.
///
/// Each has a system prompt of its own: a new conversation whose system prompt is the same as
/// the one of a conversation on an idle session takes that session (whole messages shared,
/// see `EnginePool::take`), and the first one's next turn then finds only the system prompt
/// in the cache. The first turns at once would give each its own session only when each comes
/// before the ones before it end, which fast replies do not (`--profile ci`: 40 tokens in under
/// 30 ms).
fn four_chats(s: &http::Running, model: &str, at_once: bool, max_tokens: usize) -> Vec<[Value; 3]> {
    let addr = s.addr();
    let (model, model_name) = (model.to_string(), model.to_string());
    let systems: Vec<Value> = (0..4)
        .map(|i| json!({"role": "system", "content": format!("Helper {i}. {}", "You answer briefly. ".repeat(4))}))
        .collect();
    let prompts: Vec<String> = (0..4)
        .map(|i| format!("Request {i}. {} Tell me about it.", "The river and the lantern. ".repeat(4 * i + 1)))
        .collect();
    let ask = move |messages: Value| {
        let req = json!({"model": model, "messages": messages, "temperature": 0, "max_tokens": max_tokens, "return_token_ids": true});
        let (st, body) = request(addr, "POST", "/v1/chat/completions", &req.to_string());
        assert_eq!(st, 200, "{body}");
        let v = json_of(&body);
        (
            v["choices"][0]["token_ids"].clone(),
            v["choices"][0]["message"]["content"].clone(),
            json!([v["usage"]["prompt_tokens"], v["usage"]["prompt_tokens_details"]["cached_tokens"]]),
        )
    };
    let first = |i: usize| json!([systems[i].clone(), {"role": "user", "content": prompts[i].clone()}]);
    let firsts: Vec<(Value, Value, Value)> = if at_once {
        // (Another request decoding all along: every prompt is read beside it, however fast
        // the replies are.)
        let load = Load::start(addr, &model_name);
        let hs: Vec<_> = (0..prompts.len())
            .map(|i| {
                let (ask, m) = (ask.clone(), first(i));
                std::thread::spawn(move || {
                    std::thread::sleep(std::time::Duration::from_millis(30 * i as u64));
                    ask(m)
                })
            })
            .collect();
        let firsts = hs.into_iter().map(|h| h.join().unwrap()).collect();
        load.stop();
        firsts
    } else {
        (0..prompts.len()).map(|i| ask(first(i))).collect()
    };
    prompts
        .iter()
        .zip(&systems)
        .zip(firsts)
        .map(|((p, system), (ids, text, usage))| {
            let next = json!([system, {"role": "user", "content": p}, {"role": "assistant", "content": text},
                {"role": "user", "content": "And tomorrow?"}]);
            let (next_ids, _, next_usage) = ask(next);
            // (The first turn's prompt tokens, the next turn's cached ones.)
            [ids, next_ids, json!([usage[0], next_usage[1]])]
        })
        .collect()
}

/// [`four_chats`] on `models` (with `{parallel}` for the requests at once) at `parallel=5` (a
/// session for each conversation and the [`Load`]), its first turns at once, against
/// `parallel=1`: every reply the same, each model's prompts read
/// beside the others' without the drafter's context pass at least once
/// ([`oxinfer::dspark::plain_prompt_passes`]), and each next turn keeps as much of the
/// conversation as a session that read it alone (the whole first prompt but its last token:
/// not where the prompt read beside the others starts).
fn drafts_under_load_match_alone(models: &str, names: &[&str], max_tokens: usize) {
    let s = serve(&models.replace("{parallel}", "5"));
    let together: Vec<_> = names
        .iter()
        .map(|n| {
            let before = oxinfer::dspark::plain_prompt_passes();
            let r = four_chats(&s, n, true, max_tokens);
            let passes = oxinfer::dspark::plain_prompt_passes() - before;
            // (`OXINFER_DRAFT_PLAIN_PROMPTS=0`: the features computed, as before.)
            let on = std::env::var("OXINFER_DRAFT_PLAIN_PROMPTS").map_or(true, |v| v != "0");
            assert!(passes > 0 || !on, "{n}: no prompt read without the drafter's features");
            r
        })
        .collect();
    s.stop().unwrap();
    let s = serve(&models.replace("{parallel}", "1"));
    let alone: Vec<_> = names.iter().map(|n| four_chats(&s, n, false, max_tokens)).collect();
    s.stop().unwrap();
    for ((n, t), a) in names.iter().zip(&together).zip(&alone) {
        for (i, (t, a)) in t.iter().zip(a).enumerate() {
            for turn in 0..2 {
                assert!(
                    a[turn].as_array().is_some_and(|x| !x.is_empty()),
                    "{n}, request {i}, turn {turn}: {}",
                    a[turn]
                );
                assert_eq!(t[turn], a[turn], "{n}, request {i}, turn {turn}");
            }
            let len = t[2][0].as_u64().unwrap();
            assert_eq!(t[2][1], len - 1, "{n}, request {i}: the next turn keeps the first turn's prompt");
        }
    }
}

/// The tiny Qwen3.5 with a DSpark draft and with its MTP head: prompts that arrive while other
/// requests decode are read without the drafter's features (DSpark) or the layer's rows (MTP),
/// from a checkpoint of where they start, and every reply is the one it gets alone, the next
/// turn's too, whose prompt goes back there and runs them again before it drafts.
#[test]
fn qwen_prompts_under_load_skip_the_drafters() {
    let dir = oxinfer::testdir::path("q35-server-plain-prompts");
    let _ = std::fs::remove_dir_all(&dir);
    oxinfer::qwen::tiny::write(&dir, false, true).unwrap();
    let draft = dir.join("dspark-draft");
    oxinfer::qwen::tiny::write_draft(&draft, 11).unwrap();
    let models = format!(
        "model=draft={0},device=cpu,mtp=off,draft={1},draft_fixed=on,draft_device=cpu,parallel={{parallel}}; \
         model=mtp={0},device=cpu,mtp=on,draft=none,parallel={{parallel}}",
        dir.display(),
        draft.display()
    );
    drafts_under_load_match_alone(&models, &["draft", "mtp"], 40);
    std::fs::remove_dir_all(&dir).ok();
}

/// [`qwen_prompts_under_load_skip_the_drafters`] for Inkling-2 and its MTP drafter (the tiny
/// checkpoint's `mtp.safetensors`): the session goes back through a checkpoint of where the
/// prompt read without the features starts.
#[test]
fn inkling_prompts_under_load_skip_the_drafter() {
    let dir = oxinfer::testdir::path("ink-server-plain-prompts");
    let _ = std::fs::remove_dir_all(&dir);
    oxinfer::inkling::tiny::write_tiny(&dir, 5).unwrap();
    oxinfer::inkling::tiny::write_tiny_mtp(&dir, 9, &[0, 2]).unwrap();
    let models = format!(
        "model=ink={},device=cpu,mtp=on,draft_fixed=on,draft_device=cpu,parallel={{parallel}}",
        dir.display()
    );
    drafts_under_load_match_alone(&models, &["ink"], 40);
    std::fs::remove_dir_all(&dir).ok();
}

/// Replaces `dir/adapter` with a new PEFT folder the way a trainer does: written beside it, then
/// renamed into place.
fn put_adapter(profile: &std::path::Path, seed: u64) {
    let tmp = profile.join("adapter.tmp");
    let _ = std::fs::remove_dir_all(&tmp);
    oxinfer::qwen::tiny::write_adapter(&tmp, seed, 0.6).unwrap();
    let _ = std::fs::remove_dir_all(profile.join("adapter"));
    std::fs::rename(&tmp, profile.join("adapter")).unwrap();
}

fn jsonl(path: &std::path::Path) -> Vec<Value> {
    std::fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

/// A harness that cannot see response ids (opencode's plugins): the conversation a request names
/// with `X-Session-Id` is logged with its episode, and an outcome for the session is one for its
/// episodes since its last outcome.
#[test]
fn outcomes_for_a_session() {
    let base = oxinfer::testdir::path("learn-session");
    let _ = std::fs::remove_dir_all(&base);
    let (model, learn) = (base.join("model"), base.join("learn"));
    oxinfer::qwen::tiny::write(&model, false, false).unwrap();
    let s = serve(&format!("model=q={},device=cpu; learn_dir={}", model.display(), learn.display()));
    let a = s.addr();
    let chat = |path: &str, header: Option<&str>, stream: bool| -> String {
        let req = json!({"model": "q@dev", "messages": [{"role": "user", "content": "Hi"}], "temperature": 0,
            "max_tokens": 4, "stream": stream});
        let mut headers = vec!["Host: localhost", "Content-Type: application/json"];
        headers.extend(header);
        let (st, body) = request_with(a, "POST", path, &headers, &req.to_string());
        assert_eq!(st, 200, "{body}");
        // (The episode's id is read from the log: a streamed body is not parsed here.)
        jsonl(&learn.join("q/dev/episodes.jsonl")).pop().unwrap()["id"]
            .as_str()
            .unwrap()
            .to_string()
    };
    let a1 = chat("/v1/chat/completions", Some("X-Session-Id: ses_A"), false);
    let b1 = chat("/v1/chat/completions", Some("x-session-id: ses_B"), false);
    let a2 = chat("/v1/chat/completions", Some("X-Session-Id: ses_A"), true);
    let n1 = chat("/v1/chat/completions", None, false);
    let n2 = chat("/v1/chat/completions", Some("X-Session-Id: not a name"), false);
    let eps = jsonl(&learn.join("q/dev/episodes.jsonl"));
    let sessions: Vec<&Value> = eps.iter().map(|e| &e["session"]).collect();
    assert_eq!(
        sessions,
        [&json!("ses_A"), &json!("ses_B"), &json!("ses_A"), &Value::Null, &Value::Null]
    );
    assert!(eps[3].get("session").is_none(), "an episode without a session has no such key");

    let post = |body: Value| {
        let (st, out) = request(a, "POST", "/v1/outcomes", &body.to_string());
        (st, json_of(&out))
    };
    let ids = |v: &Value| -> Vec<String> {
        v["data"]
            .as_array()
            .unwrap()
            .iter()
            .map(|o| o["id"].as_str().unwrap().to_string())
            .collect()
    };
    let (st, v) = post(json!({"session": "ses_A", "result": "bad", "kind": "tests", "note": "exit 1: make test"}));
    assert_eq!((st, v["recorded"].as_u64()), (200, Some(2)), "{v}");
    assert_eq!(ids(&v), [a1.clone(), a2.clone()]);
    // Nothing new since: nothing recorded, and no error (also for a session never seen).
    for session in ["ses_A", "nobody"] {
        let (st, v) = post(json!({"session": session, "result": "good"}));
        assert_eq!((st, v["recorded"].as_u64()), (200, Some(0)), "{v}");
    }
    // The replies since, of both APIs and under opencode's other header.
    let a3 = chat("/v1/messages", Some("X-Session-Id: ses_A"), false);
    let a4 = chat("/v1/chat/completions", Some("X-Opencode-Session-Id: ses_A"), false);
    let (_, v) = post(json!({"outcomes": [{"session": "ses_A", "result": "good", "kind": "tests"},
        {"session": "ses_A", "result": "good", "kind": "build"}, {"id": n1, "reward": 0.5}]}));
    assert_eq!(
        ids(&v),
        [a3.clone(), a4.clone(), n1.clone()],
        "a batch judges a session's replies once"
    );
    let outs = jsonl(&learn.join("q/dev/outcomes.jsonl"));
    assert_eq!(outs.len(), 5);
    assert_eq!(
        outs[0],
        json!({"id": a1, "time": outs[0]["time"], "reward": -1.0, "kind": "tests", "note": "exit 1: make test"})
    );
    // The listing by session; the other conversation is still unjudged.
    let (st, body) = request(a, "GET", "/v1/episodes?session=ses_A&order=asc", "");
    assert_eq!(st, 200, "{body}");
    let list = json_of(&body);
    let d = list["data"].as_array().unwrap();
    assert_eq!(
        d.iter().map(|e| e["id"].as_str().unwrap()).collect::<Vec<_>>(),
        [a1.as_str(), a2.as_str(), a3.as_str(), a4.as_str()]
    );
    assert!(d.iter().all(|e| e["session"] == "ses_A" && e["outcomes"] == 1), "{list}");
    let (_, v) = post(json!({"session": "ses_B", "reward": -0.5}));
    assert_eq!(ids(&v), [b1]);
    let (_, body) = request(a, "GET", &format!("/v1/episodes/{n2}"), "");
    assert_eq!(json_of(&body)["session"], Value::Null);
    s.stop().unwrap();
    std::fs::remove_dir_all(&base).ok();
}

/// `MODEL@PROFILE` (docs/learning.md): the episodes logged for chat requests of both APIs,
/// streamed or not, the outcomes reported for them, and the profile's adapter attached, replaced
/// and removed while the model stays loaded; requests for `MODEL` are the base model's and are
/// not logged.
#[test]
fn profiles_log_episodes_take_outcomes_and_switch_adapters() {
    let base = oxinfer::testdir::path("learn-server");
    let _ = std::fs::remove_dir_all(&base);
    let (model, learn) = (base.join("model"), base.join("learn"));
    oxinfer::qwen::tiny::write(&model, false, false).unwrap();
    let (ad1, ad2) = (base.join("ad1"), base.join("ad2"));
    oxinfer::qwen::tiny::write_adapter(&ad1, 21, 0.6).unwrap();
    oxinfer::qwen::tiny::write_adapter(&ad2, 22, 0.6).unwrap();
    let spec = |extra: &str| format!("model=q={},device=cpu{extra}; learn_dir={}", model.display(), learn.display());
    let chat = |addr: SocketAddr, name: &str, extra: Value| -> Value {
        let mut req = json!({"model": name, "messages": [{"role": "user", "content": "Hello there, how are you?"}],
            "temperature": 0, "max_tokens": 12});
        for (k, v) in extra.as_object().unwrap() {
            req[k] = v.clone();
        }
        let (st, body) = request(addr, "POST", "/v1/chat/completions", &req.to_string());
        assert_eq!(st, 200, "{body}");
        serde_json::from_str(&body).unwrap()
    };
    let text = |v: &Value| v["choices"][0]["message"]["content"].as_str().unwrap().to_string();
    // What the model says alone, and loaded with each adapter.
    let reference = |extra: &str| {
        let s = serve(&spec(extra));
        let t = text(&chat(s.addr(), "q", json!({})));
        s.stop().unwrap();
        t
    };
    let plain = reference("");
    let with1 = reference(&format!(",lora={}", ad1.display()));
    let with2 = reference(&format!(",lora={}", ad2.display()));
    assert!(plain != with1 && with1 != with2 && plain != with2, "the adapters change nothing");
    assert!(!learn.exists(), "a request without a profile wrote to the learn directory");

    let s = serve(&spec(""));
    let a = s.addr();
    let pdir = learn.join("q").join("dev");
    // A profile without an adapter: the base model, logged.
    let r = chat(a, "q@dev", json!({}));
    assert_eq!((r["model"].as_str(), text(&r)), (Some("q@dev"), plain.clone()));
    let id1 = r["id"].as_str().unwrap().to_string();
    let eps = jsonl(&pdir.join("episodes.jsonl"));
    assert_eq!(eps.len(), 1);
    let e = &eps[0];
    assert_eq!(
        (e["id"].as_str(), e["model"].as_str(), e["profile"].as_str()),
        (Some(id1.as_str()), Some("q"), Some("dev"))
    );
    assert_eq!(e["adapters"], json!([]));
    assert_eq!(
        e["prompt_tokens"].as_array().unwrap().len() as u64,
        r["usage"]["prompt_tokens"].as_u64().unwrap()
    );
    let (logged, counted) = (
        e["completion_tokens"].as_array().unwrap().len() as u64,
        r["usage"]["completion_tokens"].as_u64().unwrap(),
    );
    // (The stop token, when one ended the reply, is logged and not counted.)
    assert!(
        logged == counted || logged == counted + 1,
        "{logged} tokens logged, {counted} counted"
    );
    assert_eq!(e["finish_reason"], r["choices"][0]["finish_reason"]);
    assert!(e.get("logprobs").is_none());
    // The byte-level tokenizer: the prompt's tokens hold the message's bytes.
    let bytes: Vec<u8> = e["prompt_tokens"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|t| u8::try_from(t.as_u64()?).ok())
        .collect();
    assert!(String::from_utf8_lossy(&bytes).contains("Hello there, how are you?"));
    // With log probabilities: one per sampled token.
    let r = chat(a, "q@dev", json!({"logprobs": true}));
    let e = jsonl(&pdir.join("episodes.jsonl")).pop().unwrap();
    assert_eq!(e["id"], r["id"]);
    assert_eq!(
        e["logprobs"].as_array().unwrap().len(),
        e["completion_tokens"].as_array().unwrap().len()
    );
    assert!(
        e["logprobs"]
            .as_array()
            .unwrap()
            .iter()
            .all(|l| l.as_f64().is_some_and(|l| l <= 0.0))
    );
    // Streamed: every chunk carries the id the episode is logged under.
    let req = json!({"model": "q@dev", "messages": [{"role": "user", "content": "Hi"}], "temperature": 0, "max_tokens": 6, "stream": true});
    let (st, body) = request(a, "POST", "/v1/chat/completions", &req.to_string());
    assert_eq!(st, 200, "{body}");
    let chunks = sse_events(&body);
    let id2 = chunks[0]["id"].as_str().unwrap().to_string();
    assert!(chunks.iter().all(|c| c["id"] == id2.as_str() && c["model"] == "q@dev"), "{body}");
    // Anthropic's API, plain and streamed (the id is in `message_start`).
    let msg = |stream: bool| {
        json!({"model": "q@other", "max_tokens": 6, "temperature": 0, "stream": stream,
        "messages": [{"role": "user", "content": "Hi"}]})
    };
    let (st, body) = request(a, "POST", "/v1/messages", &msg(false).to_string());
    assert_eq!(st, 200, "{body}");
    let id3 = json_of(&body)["id"].as_str().unwrap().to_string();
    let (st, body) = request(a, "POST", "/v1/messages", &msg(true).to_string());
    assert_eq!(st, 200, "{body}");
    let start = sse_events(&body).into_iter().find(|e| e["type"] == "message_start").unwrap();
    let id4 = start["message"]["id"].as_str().unwrap().to_string();
    let logged = |p: &str| -> Vec<String> {
        jsonl(&learn.join("q").join(p).join("episodes.jsonl"))
            .iter()
            .map(|e| e["id"].as_str().unwrap().to_string())
            .collect()
    };
    assert_eq!(logged("dev")[2], id2);
    assert_eq!(logged("other"), [id3.clone(), id4.clone()]);
    let (st, body) = request(a, "POST", "/v1/messages/count_tokens", &msg(false).to_string());
    assert_eq!(st, 200, "{body}");
    // Names that are not profiles.
    for bad in ["q@", "q@a b", "q@.x", "q@a/b"] {
        let req = json!({"model": bad, "messages": [{"role": "user", "content": "Hi"}]});
        let (st, body) = request(a, "POST", "/v1/chat/completions", &req.to_string());
        assert!(st == 400 || st == 404, "{bad}: {st} {body}");
    }
    assert_eq!(subdirs_of(&learn.join("q")), ["dev", "other"]);

    // Outcomes: by path, with the shorthand; several ids at once; a batch; unknown ids.
    let post = |path: &str, v: Value| {
        let (st, body) = request(a, "POST", path, &v.to_string());
        (st, json_of(&body))
    };
    let (st, v) = post(
        &format!("/v1/episodes/{id1}/outcome"),
        json!({"result": "bad", "kind": "tests", "note": "2 failed"}),
    );
    assert_eq!((st, v["recorded"].as_u64()), (200, Some(1)), "{v}");
    let (st, v) = post("/v1/episodes/nope/outcome", json!({"reward": 1}));
    assert_eq!((st, v["error"]["code"].as_str()), (404, Some("episode_not_found")), "{v}");
    let (st, _) = post(&format!("/v1/episodes/{id1}/outcome"), json!({"reward": 3}));
    assert_eq!(st, 400);
    let (st, v) = post("/v1/outcomes", json!({"ids": [id1, id2], "reward": 0.5, "kind": "build"}));
    assert_eq!((st, v["recorded"].as_u64()), (200, Some(2)), "{v}");
    let batch = json!({"outcomes": [{"id": id3, "result": "good", "kind": "user_accepted"}, {"ids": [id4, id2], "result": "bad"}]});
    let (st, v) = post("/v1/outcomes", batch);
    assert_eq!((st, v["recorded"].as_u64()), (200, Some(3)), "{v}");
    // All or none.
    let (st, _) = post(
        "/v1/outcomes",
        json!({"outcomes": [{"id": id3, "result": "bad"}, {"id": "nope", "result": "bad"}]}),
    );
    assert_eq!(st, 404);
    let outs = jsonl(&pdir.join("outcomes.jsonl"));
    assert_eq!(outs.len(), 4);
    assert_eq!(
        outs[0],
        json!({"id": id1, "time": outs[0]["time"], "reward": -1.0, "kind": "tests", "note": "2 failed"})
    );
    assert_eq!(
        (outs[3]["id"].as_str(), outs[3]["reward"].as_f64(), &outs[3]["kind"]),
        (Some(id2.as_str()), Some(-1.0), &Value::Null)
    );
    assert_eq!(jsonl(&learn.join("q/other/outcomes.jsonl")).len(), 2);

    // The listing: newest first, paged, filtered, with each episode's last outcome.
    let get = |path: &str| {
        let (st, body) = request(a, "GET", path, "");
        assert_eq!(st, 200, "{body}");
        json_of(&body)
    };
    let all = get("/v1/episodes");
    assert_eq!((all["data"].as_array().unwrap().len(), all["has_more"].as_bool()), (5, Some(false)));
    let dev = get("/v1/episodes?profile=dev&order=asc");
    let d = dev["data"].as_array().unwrap();
    assert_eq!(d.len(), 3);
    assert_eq!(
        (d[0]["id"].as_str(), d[0]["outcomes"].as_u64(), d[0]["outcome"]["reward"].as_f64()),
        (Some(id1.as_str()), Some(2), Some(0.5))
    );
    assert_eq!((d[0]["outcome"]["kind"].as_str(), d[1]["outcome"].is_null()), (Some("build"), true));
    assert!(d[0]["prompt_tokens"].as_u64().unwrap() > 20 && d[0]["completion_tokens"].as_u64().unwrap() > 0);
    let page = get("/v1/episodes?limit=2");
    assert_eq!(
        (page["data"].as_array().unwrap().len(), page["has_more"].as_bool()),
        (2, Some(true))
    );
    let next = get(&format!("/v1/episodes?limit=10&after={}", page["last_id"].as_str().unwrap()));
    assert_eq!(next["data"].as_array().unwrap().len(), 3);
    assert_eq!(get(&format!("/v1/episodes/{id3}"))["outcome"]["kind"], "user_accepted");
    // The profiles, in the model list and on their own.
    let models = get("/v1/models");
    assert_eq!(models["data"][0]["profiles"], json!(["dev", "other"]));
    let p = get("/v1/models/q/profiles");
    assert_eq!(p["data"][0]["id"], "q@dev");
    assert_eq!(
        (
            p["data"][0]["episodes"].as_u64(),
            p["data"][0]["outcomes"].as_u64(),
            p["data"][0]["adapter"].is_null()
        ),
        (Some(3), Some(4), true)
    );

    // The trainer writes the profile's adapter: later requests of the profile run with it, the
    // model's own requests and the other profile's do not, the weights stay loaded.
    put_adapter(&pdir, 21);
    let r = chat(a, "q@dev", json!({}));
    assert_eq!(text(&r), with1);
    let e = jsonl(&pdir.join("episodes.jsonl")).pop().unwrap();
    assert_eq!(e["adapters"][0]["path"].as_str(), Some(pdir.join("adapter").to_str().unwrap()));
    assert_eq!(e["adapters"][0]["strength"].as_f64(), Some(1.0));
    let v1 = e["adapters"][0]["version"].as_str().unwrap().to_string();
    assert_eq!(get("/v1/models/q/profiles")["data"][0]["adapter"]["version"], v1.as_str());
    assert_eq!(text(&chat(a, "q", json!({}))), plain);
    assert_eq!(text(&chat(a, "q@other", json!({}))), plain);
    assert_eq!(text(&chat(a, "q@dev", json!({}))), with1);
    // Trained again: the new files are picked up.
    put_adapter(&pdir, 22);
    assert_eq!(text(&chat(a, "q@dev", json!({}))), with2);
    let e = jsonl(&pdir.join("episodes.jsonl")).pop().unwrap();
    assert_ne!(e["adapters"][0]["version"].as_str(), Some(v1.as_str()));
    // A second profile's adapter beside it.
    put_adapter(&learn.join("q/other"), 21);
    assert_eq!(text(&chat(a, "q@other", json!({}))), with1);
    assert_eq!(text(&chat(a, "q@dev", json!({}))), with2);
    // An adapter that does not load: the base model answers.
    std::fs::write(pdir.join("adapter/adapter_model.safetensors"), b"not a safetensors file").unwrap();
    assert_eq!(text(&chat(a, "q@dev", json!({}))), plain);
    assert_eq!(jsonl(&pdir.join("episodes.jsonl")).pop().unwrap()["adapters"], json!([]));
    assert_eq!(text(&chat(a, "q@other", json!({}))), with1);
    // Deleted (the logs stay): the base model again.
    put_adapter(&pdir, 22);
    assert_eq!(text(&chat(a, "q@dev", json!({}))), with2);
    let (st, body) = request(a, "DELETE", "/v1/models/q/profiles/dev/adapter", "");
    assert_eq!((st, json_of(&body)["deleted"].as_bool()), (200, Some(true)), "{body}");
    assert!(!pdir.join("adapter").exists() && pdir.join("episodes.jsonl").exists());
    assert_eq!(text(&chat(a, "q@dev", json!({}))), plain);
    let (st, body) = request(a, "DELETE", "/v1/models/q/profiles/dev/adapter", "");
    assert_eq!((st, json_of(&body)["deleted"].as_bool()), (200, Some(false)), "{body}");
    let (st, _) = request(a, "DELETE", "/v1/models/q/profiles/nope/adapter", "");
    assert_eq!(st, 404);
    s.stop().unwrap();

    // After a restart the episodes are still known: outcomes are taken, the listing has them.
    let s = serve(&spec(""));
    let a = s.addr();
    let (st, body) = request(a, "POST", &format!("/v1/episodes/{id4}/outcome"), r#"{"result": "good"}"#);
    assert_eq!(st, 200, "{body}");
    let (st, body) = request(a, "GET", &format!("/v1/episodes/{id4}"), "");
    assert_eq!((st, json_of(&body)["outcome"]["reward"].as_f64()), (200, Some(1.0)), "{body}");
    assert_eq!(text(&chat(a, "q@other", json!({}))), with1);
    s.stop().unwrap();

    // Profiles off; and on a listener that is neither loopback nor keyed.
    let off = serve(&format!("model=q={},device=cpu; learn_dir=none", model.display()));
    let req = json!({"model": "q@dev", "messages": [{"role": "user", "content": "Hi"}]}).to_string();
    let (st, _) = request(off.addr(), "POST", "/v1/chat/completions", &req);
    assert_eq!(st, 404);
    let (st, _) = request(off.addr(), "GET", "/v1/episodes", "");
    assert_eq!(st, 404);
    off.stop().unwrap();
    let mut o = options(&spec("")).unwrap();
    o.set("listen", "0.0.0.0:1").unwrap();
    o.set("log", "0").unwrap();
    let api = Api::new(o).unwrap();
    let handle = |method: &str, path: &str, body: &str| {
        let r = api
            .handle(&oxinfer::server::ApiRequest::new(
                method,
                path,
                Some("application/json"),
                body.as_bytes().to_vec(),
            ))
            .collect();
        r.status
    };
    assert_eq!(handle("POST", "/v1/chat/completions", &req), 403);
    assert_eq!(handle("POST", &format!("/v1/episodes/{id1}/outcome"), r#"{"result": "good"}"#), 403);
    assert_eq!(handle("DELETE", "/v1/models/q/profiles/other/adapter", ""), 403);
    assert_eq!(handle("GET", "/v1/episodes", ""), 200);
    std::fs::remove_dir_all(&base).ok();
}

fn subdirs_of(dir: &std::path::Path) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    v.sort();
    v
}

/// `POST /v1/perturbations` on the tiny random CellGemma (`oxinfer::cellgemma::tiny`): a
/// generated list decoded by the dataset's decoder, a given list, and the request errors.
#[test]
fn cellgemma_perturbations() {
    let dir = oxinfer::testdir::path("server-cellgemma");
    let _ = std::fs::remove_dir_all(&dir);
    oxinfer::cellgemma::tiny::write_tiny(&dir, 1).unwrap();
    let s = serve(&format!("model=cg={},device=cpu", dir.display()));
    let ask = |body: Value| {
        let (st, out) = request(s.addr(), "POST", "/v1/perturbations", &body.to_string());
        (st, serde_json::from_str::<Value>(&out).unwrap_or(Value::Null))
    };
    let (st, v) = ask(
        json!({"model": "cg", "decoder": "tiny", "knockdown": ["MYC"], "control": {"sample": 1},
        "temperature": 0, "max_tokens": 4, "seed": 5, "top": 3}),
    );
    assert_eq!(st, 200, "{v}");
    assert_eq!(
        (v["object"].as_str(), v["model"].as_str(), v["decoder"].as_str()),
        (Some("perturbation"), Some("cg"), Some("tiny"))
    );
    assert_eq!(v["control_id"], "cell-1");
    assert!(v["usage"]["prompt_tokens"].as_u64().unwrap() > 300, "{v}");
    assert!(v["usage"]["completion_tokens"].as_u64().unwrap() <= 4, "{v}");
    assert!(
        v["perturbation"]
            .as_str()
            .unwrap()
            .starts_with("Gene knockdown: MYC\nMYC functional MAX"),
        "{v}"
    );
    assert_eq!(v["genes"].as_array().unwrap().len(), oxinfer::cellgemma::tiny::GENES.len());
    assert_eq!(v["top"].as_array().unwrap().len(), 3);
    assert_eq!(v["seed"], 5);
    // A given list: decoded without generating; the vectors left out on request.
    let (st, v) = ask(json!({"model": "cg", "decoder": "tiny", "perturbation": "x", "control": 1,
        "text": "+MYC -ACTB +NOTAGENE", "vectors": false}));
    assert_eq!(st, 200, "{v}");
    assert_eq!(v["finish_reason"], "given");
    assert_eq!((&v["up"], &v["down"]), (&json!(["MYC"]), &json!(["ACTB"])));
    assert!(v.get("lfc").is_none() && v["top"][0]["gene"].is_string(), "{v}");
    // Errors: the request's (400), an unknown model (404), the method (405).
    for bad in [
        json!({"model": "cg", "perturbation": "x"}),
        json!({"model": "cg", "decoder": "tiny"}),
        json!({"model": "cg", "decoder": "k562", "perturbation": "x"}),
        json!({"model": "cg", "decoder": "tiny", "knockdown": "NOPE"}),
        json!({"decoder": "tiny", "perturbation": "x"}),
    ] {
        assert_eq!(ask(bad.clone()).0, 400, "{bad}");
    }
    assert_eq!(ask(json!({"model": "nope", "decoder": "tiny", "perturbation": "x"})).0, 404);
    assert_eq!(request(s.addr(), "GET", "/v1/perturbations", "").0, 405);
    s.stop().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

/// A 16 kHz mono 16-bit WAV of `secs` of two tones.
fn tone_wav(secs: f32) -> Vec<u8> {
    let n = (secs * 16000.0) as usize;
    let mut pcm = Vec::with_capacity(2 * n);
    for i in 0..n {
        let t = i as f32 / 16000.0;
        let v = 0.3 * (std::f32::consts::TAU * 220.0 * t).sin() + 0.1 * (std::f32::consts::TAU * 610.0 * t).sin();
        pcm.extend_from_slice(&((v * 32767.0) as i16).to_le_bytes());
    }
    let mut w = b"RIFF".to_vec();
    w.extend_from_slice(&(36 + pcm.len() as u32).to_le_bytes());
    w.extend_from_slice(b"WAVEfmt ");
    w.extend_from_slice(&16u32.to_le_bytes());
    w.extend_from_slice(&1u16.to_le_bytes());
    w.extend_from_slice(&1u16.to_le_bytes());
    w.extend_from_slice(&16000u32.to_le_bytes());
    w.extend_from_slice(&32000u32.to_le_bytes());
    w.extend_from_slice(&2u16.to_le_bytes());
    w.extend_from_slice(&16u16.to_le_bytes());
    w.extend_from_slice(b"data");
    w.extend_from_slice(&(pcm.len() as u32).to_le_bytes());
    w.extend(pcm);
    w
}

/// A multipart POST of text fields and one `file` part; the status and body.
fn post_form(addr: SocketAddr, path: &str, fields: &[(&str, &str)], file: &[u8]) -> (u16, String) {
    let mut raw = Vec::new();
    for (k, v) in fields {
        raw.extend_from_slice(format!("--B\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n").as_bytes());
    }
    raw.extend_from_slice(b"--B\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\n");
    raw.extend_from_slice(file);
    raw.extend_from_slice(b"\r\n--B--\r\n");
    let mut c = std::net::TcpStream::connect(addr).unwrap();
    write!(
        c,
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: multipart/form-data; boundary=B\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        raw.len()
    )
    .unwrap();
    c.write_all(&raw).unwrap();
    let mut out = Vec::new();
    c.read_to_end(&mut out).unwrap();
    let text = String::from_utf8_lossy(&out).to_string();
    let status = text.split(' ').nth(1).and_then(|s| s.parse().ok()).unwrap_or(0);
    let body = text.split_once("\r\n\r\n").map(|x| x.1.to_string()).unwrap_or_default();
    (status, body)
}

/// Cohere Transcribe 2 (the tiny random checkpoint) on the transcription route: detected as a
/// transcription model, the transcript mode and word timestamps taken, what it does not do
/// refused as the request's fault.
#[test]
fn cohere_transcribe_on_the_transcription_route() {
    let dir = oxinfer::testdir::path("cohere-tiny-srv");
    oxinfer::cohere_asr::tiny::write(&dir).unwrap();
    let s = serve(&format!("model=cohere={},device=cpu", dir.display()));
    let a = s.addr();
    let (_, body) = request(a, "GET", "/v1/models/cohere", "");
    assert_eq!(serde_json::from_str::<Value>(&body).unwrap()["kind"], "transcription", "{body}");
    let wav = tone_wav(2.5);
    let (st, body) = post_form(
        a,
        "/v1/audio/transcriptions",
        &[
            ("model", "cohere"),
            ("language", "en"),
            ("transcript_mode", "clean"),
            ("response_format", "verbose_json"),
            ("timestamp_granularities[]", "word"),
        ],
        &wav,
    );
    assert_eq!(st, 200, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["language"], "en");
    assert_eq!(v["segments"].as_array().unwrap().len(), 1, "{body}");
    assert!(v["words"].is_array(), "{body}");
    for (fields, path) in [
        (vec![("model", "cohere"), ("transcript_mode", "tidy")], "/v1/audio/transcriptions"),
        (vec![("model", "cohere"), ("language", "fr")], "/v1/audio/transcriptions"),
        (vec![("model", "cohere"), ("beam_size", "2")], "/v1/audio/transcriptions"),
        (vec![("model", "cohere")], "/v1/audio/translations"),
    ] {
        let (st, body) = post_form(a, path, &fields, &wav);
        assert_eq!(st, 400, "{fields:?} {path}: {body}");
    }
    s.stop().unwrap();
    std::fs::remove_dir_all(&dir).ok();
}

/// A whole round of tool calling on DeepSeek V4.1 through the chat endpoint, as the web page
/// runs one: a forced call (constrained decoding makes a random model write a real one, in the
/// format's DSML), then the reply sent back with its `reasoning_content` and its calls, and
/// the tool's result. The second prompt is the first and more: the reasoning stays where the
/// encoder keeps it (tools are declared), followed by the call and the result.
#[test]
fn deepseek41_tool_round_with_reasoning_sent_back() {
    let dir = oxinfer::testdir::path("ds41-server-round");
    oxinfer::deepseek4::tiny::write_chat(&dir, true, json!({})).unwrap();
    let s = serve(&format!("model=ds={},device=cpu", dir.display()));
    let post = |req: &Value| {
        let (st, body) = request(s.addr(), "POST", "/v1/chat/completions", &req.to_string());
        let v = serde_json::from_str::<Value>(&body).unwrap_or(Value::String(body));
        assert_eq!(st, 200, "{v}");
        v
    };
    let params = json!({"type": "object", "properties": {"city": {"type": "string", "enum": ["Paris", "Lisbon"]}}, "required": ["city"], "additionalProperties": false});
    let tools =
        json!([{"type": "function", "function": {"name": "get_weather", "description": "Weather of a city.", "parameters": params}}]);
    let base = oxinfer::deepseek4::tiny::SPECIAL_BASE as u64;
    let (eos, user_id, assistant, think_open, think_end) = (base + 1, base + 2, base + 3, base + 5, base + 6);
    let bytes = |s: &str| s.bytes().map(u64::from).collect::<Vec<u64>>();
    let ids = |v: &Value| -> Vec<u64> { v.as_array().unwrap().iter().map(|t| t.as_u64().unwrap()).collect() };
    for think in [false, true] {
        let user = json!({"role": "user", "content": "Weather?"});
        let ask = |seed: u64| {
            post(
                &json!({"model": "ds", "messages": [user], "tools": tools, "tool_choice": "required", "think": think,
                "temperature": 1, "seed": seed, "max_tokens": 600, "return_token_ids": true}),
            )
        };
        // The forced call. In thinking mode the call comes after the reasoning, which a random
        // model closes when it happens to write `</think>`: the first seed with which it does.
        // A seed gives the same reply every time on a machine (the rounds of prompt lookup
        // take plain decoding's draws), and which seed closes first may differ on another one
        // (its kernels round otherwise); the search does not hang on it: on the CPU this was
        // written on 24 of the seeds 0 to 39 closed within the 600 tokens (the first one seed
        // 5), a stop token cannot end the reasoning (the constraint masks them there), so all
        // 64 failing takes 0.4^64. Without thinking the constraint decides every token: the
        // same 123 tokens for each of 40 seeds. (Nothing in a request bounds the reasoning: a
        // budget of reasoning tokens would make this one request.)
        let r1 = (0..64)
            .map(ask)
            .find(|r| r["choices"][0]["finish_reason"] == "tool_calls")
            .unwrap_or_else(|| panic!("think {think}: no reply closed its reasoning"));
        let (choice, m1) = (&r1["choices"][0], &r1["choices"][0]["message"]);
        let calls = m1["tool_calls"].as_array().unwrap();
        assert_eq!(calls.len(), 1, "{m1}");
        assert_eq!(calls[0]["function"]["name"], "get_weather", "{m1}");
        let args: Value = serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert!(args == json!({"city": "Paris"}) || args == json!({"city": "Lisbon"}), "{args}");
        let reasoning = m1["reasoning_content"].as_str().unwrap_or_default();
        assert_eq!(!reasoning.is_empty(), think, "{m1}");
        let (p1, out) = (ids(&r1["prompt_token_ids"]), ids(&choice["token_ids"]));
        assert_eq!(p1[p1.len() - 2..], [assistant, if think { think_open } else { think_end }]);
        // The reply's tokens: the reasoning and `</think>`, then text if the model wrote any,
        // the call in DSML and the token the model stopped on.
        assert_eq!(out.contains(&think_end), think, "{out:?}");
        let dsml = base + 7;
        let opening = [
            &bytes("\n\n<")[..],
            &[dsml],
            &bytes(" calls>\n<"),
            &[dsml],
            &bytes(" invoke name=\"get_weather\">"),
        ]
        .concat();
        let at = out
            .windows(opening.len())
            .rposition(|w| w == opening)
            .unwrap_or_else(|| panic!("no call in {out:?}"));
        let call_ids = &out[at..out.len() - 1];
        let tok = oxinfer::tokenizer::Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
        // (As the model's tokenizer encodes a text: the tiny one normalizes it.)
        let text_ids = |t: &str| tok.encode_literal(t).unwrap().into_iter().map(u64::from).collect::<Vec<u64>>();

        // The round sent back as the web page sends it: the reply with its reasoning and its
        // calls, then the tool's result.
        let mut reply = json!({"role": "assistant", "content": m1["content"], "tool_calls": m1["tool_calls"]});
        if think {
            reply["reasoning_content"] = reasoning.into();
        }
        let result = json!({"role": "tool", "tool_call_id": calls[0]["id"], "content": "22 C, sunny"});
        let r2 = post(
            &json!({"model": "ds", "messages": [user, reply, result], "tools": tools, "think": think,
            "temperature": 0, "max_tokens": 8, "return_token_ids": true}),
        );
        let p2 = ids(&r2["prompt_token_ids"]);
        // The encoder's form of the conversation: with tools declared the reasoning stays,
        // `<think>reasoning</think>`, then the reply's text, the call as the model wrote it,
        // the result in a user message and the generation prompt.
        let mut want = p1.clone();
        if think {
            want.extend(text_ids(reasoning));
            want.push(think_end);
        }
        want.extend(text_ids(m1["content"].as_str().unwrap_or_default()));
        want.extend_from_slice(call_ids);
        want.extend([eos, user_id]);
        want.extend(bytes("<tool_result>22 C, sunny</tool_result>"));
        want.extend([assistant, if think { think_open } else { think_end }]);
        let same = p2.iter().zip(&want).take_while(|(a, b)| a == b).count();
        assert!(
            p2 == want,
            "think {think}: the prompts differ at {same} of {} / {}: {:?} / {:?}",
            p2.len(),
            want.len(),
            &p2[same.saturating_sub(4)..p2.len().min(same + 12)],
            &want[same.saturating_sub(4)..want.len().min(same + 12)]
        );
        assert_eq!(r2["usage"]["prompt_tokens"].as_u64().unwrap(), want.len() as u64);
        // (The first prompt is in the cache: at least that much is not fed again.)
        let cached = r2["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap();
        assert!(cached + 1 >= p1.len() as u64, "think {think}: {cached} cached of {}", p1.len());
        // (And the model answers: up to 8 tokens.)
        let answer = ids(&r2["choices"][0]["token_ids"]);
        assert!((1..=8).contains(&answer.len()), "think {think}: {answer:?}");
    }
    s.stop().unwrap();
    std::fs::remove_dir_all(&dir).ok();
}

/// A request sent again gives the same tokens: at temperature 0, and sampled with a seed.
/// Whatever the cache holds (nothing for the first one, then the prompt but its last token)
/// and whatever prompt lookup drafts (on by default; the lengths it verifies follow measured
/// times): the tokens are those of a model loaded with `lookup=off`. The reply is a forced
/// tool call, whose arguments repeat the prompt's schema, so that drafts are found. (Sampled
/// replies used to differ from run to run: the speculative test took draws of its own.)
#[test]
fn deepseek41_seeded_replies_repeat() {
    let dir = oxinfer::testdir::path("ds41-server-seeded");
    oxinfer::deepseek4::tiny::write_chat(&dir, true, json!({})).unwrap();
    let s = serve(&format!(
        "model=ds={0},device=cpu; model=plain={0},device=cpu,lookup=off",
        dir.display()
    ));
    let params = json!({"type": "object", "properties": {"city": {"type": "string", "enum": ["Paris", "Lisbon"]}}, "required": ["city"], "additionalProperties": false});
    let tools =
        json!([{"type": "function", "function": {"name": "get_weather", "description": "Weather of a city.", "parameters": params}}]);
    for think in [false, true] {
        for (temperature, seed) in [(0, 0u64), (1, 0), (1, 5)] {
            let ask = |model: &str| {
                let req = json!({"model": model, "messages": [{"role": "user", "content": "Weather?"}], "tools": tools,
                    "tool_choice": "required", "think": think, "temperature": temperature, "seed": seed, "max_tokens": 150,
                    "return_token_ids": true});
                let (st, body) = request(s.addr(), "POST", "/v1/chat/completions", &req.to_string());
                assert_eq!(st, 200, "{body}");
                let v: Value = serde_json::from_str(&body).unwrap();
                let cached = v["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap();
                let fresh = v["usage"]["prompt_tokens"].as_u64().unwrap() - cached;
                (v["choices"][0]["token_ids"].clone(), fresh)
            };
            let case = format!("think {think} temperature {temperature} seed {seed}");
            let (want, _) = ask("plain");
            assert!(want.as_array().is_some_and(|t| t.len() > 20), "{case}: {want}");
            for again in 0..3 {
                let (got, fresh) = ask("ds");
                assert_eq!(got, want, "{case}, request {again}");
                // (Sent again, the prompt comes from the session that ran it: all but the
                // token its logits are read from.)
                if again > 0 {
                    assert_eq!(fresh, 1, "{case}, request {again}");
                }
            }
        }
    }
    s.stop().unwrap();
    std::fs::remove_dir_all(&dir).ok();
}

/// As `deepseek41_seeded_replies_repeat`, with a DSpark draft beside the model (used by
/// default, and prompt lookup in its rounds): a sampled request gives the tokens of the model
/// loaded with `draft=none`, `lookup=off`, the first time and sent again, for a free reply and
/// for a forced tool call (whose drafts are drawn under the constraint's mask). The draft's
/// rounds take the draws of plain decoding, one per token whatever they drafted.
#[test]
fn deepseek41_seeded_replies_repeat_with_a_draft() {
    let dir = oxinfer::testdir::path("ds41-server-seeded-draft");
    let cfg = oxinfer::deepseek4::tiny::write_chat(&dir, true, json!({})).unwrap();
    oxinfer::deepseek4::tiny::write_draft(&dir.join("dspark-tiny.gguf"), &cfg, 7, 5).unwrap();
    let s = serve(&format!(
        "model=ds={0},device=cpu; model=two={0},device=cpu,draft_tokens=2,lookup=off; model=plain={0},device=cpu,draft=none,lookup=off",
        dir.display()
    ));
    let params = json!({"type": "object", "properties": {"city": {"type": "string", "enum": ["Paris", "Lisbon"]}}, "required": ["city"], "additionalProperties": false});
    let tools =
        json!([{"type": "function", "function": {"name": "get_weather", "description": "Weather of a city.", "parameters": params}}]);
    for forced in [false, true] {
        for (think, temperature, seed) in [(false, 1.0, 0u64), (true, 1.0, 5), (true, 0.7, 3), (false, 0.0, 0)] {
            let ask = |model: &str| {
                let mut req = json!({"model": model, "messages": [{"role": "user", "content": "Weather?"}], "think": think,
                    "temperature": temperature, "seed": seed, "max_tokens": 60, "return_token_ids": true});
                if forced {
                    req["tools"] = tools.clone();
                    req["tool_choice"] = "required".into();
                }
                let (st, body) = request(s.addr(), "POST", "/v1/chat/completions", &req.to_string());
                assert_eq!(st, 200, "{body}");
                let v: Value = serde_json::from_str(&body).unwrap();
                v["choices"][0]["token_ids"].clone()
            };
            let case = format!("forced {forced} think {think} temperature {temperature} seed {seed}");
            let want = ask("plain");
            assert!(want.as_array().is_some_and(|t| !t.is_empty()), "{case}: {want}");
            for model in ["ds", "two"] {
                for again in 0..2 {
                    assert_eq!(ask(model), want, "{case}, model {model}, request {again}");
                }
            }
        }
    }
    s.stop().unwrap();
    std::fs::remove_dir_all(&dir).ok();
}

/// Local noon of some day, in seconds since the Unix epoch: a second later is the same day.
fn a_noon() -> i64 {
    let t = 1_800_000_000;
    let (now, _, _, _) = oxinfer::tools::local_at(t);
    let secs = |r: std::ops::Range<usize>| now[r].parse::<i64>().unwrap();
    t - (secs(11..13) * 3600 + secs(14..16) * 60 + secs(17..19)) + 12 * 3600
}

/// Give the tiny byte tokenizer one whole date as a token. Counting with the
/// wrong day then differs by nine tokens even though both dates have ten bytes.
#[test]
fn count_tokens_uses_the_conversation_date_without_starting_a_turn() {
    let noon = a_noon();
    let date = &oxinfer::tools::local_at(noon).0[..10];
    let dir = oxinfer::testdir::path("server-count-date");
    oxinfer::glimmer::tiny::write_engine_model(&dir).unwrap();
    let mut tok = oxinfer::glimmer::tiny::tiny_tokenizer();
    let id = oxinfer::glimmer::tiny::TINY_VOCAB - 1;
    tok["model"]["vocab"][date] = json!(id);
    let mut added = tok["added_tokens"][0].clone();
    added["id"] = json!(id);
    added["content"] = json!(date);
    tok["added_tokens"].as_array_mut().unwrap().push(added);
    std::fs::write(dir.join("tokenizer.json"), tok.to_string()).unwrap();

    let clock = oxinfer::clock::PromptClock::at(noon);
    let mut opts = options(&format!("model=g={},device=cpu; listen=127.0.0.1:0; log=0", dir.display())).unwrap();
    opts.prompt_clock = clock.clone();
    let s = http::start(Api::new(opts).unwrap()).unwrap();
    let post = |path, messages: &[Value]| {
        let body = json!({"model": "g", "messages": messages, "max_tokens": 2, "temperature": 0});
        let (st, out) = request(s.addr(), "POST", path, &body.to_string());
        assert_eq!(st, 200, "{out}");
        serde_json::from_str::<Value>(&out).unwrap()
    };
    let count = |messages: &[Value]| post("/v1/messages/count_tokens", messages)["input_tokens"].as_u64().unwrap();
    let send = |messages: &[Value]| {
        let v = post("/v1/messages", messages);
        let usage = &v["usage"];
        usage["input_tokens"].as_u64().unwrap() + usage["cache_read_input_tokens"].as_u64().unwrap()
    };
    let messages = [
        json!({"role": "user", "content": "Name a library."}),
        json!({"role": "assistant", "content": "Alexandria."}),
        json!({"role": "user", "content": "Where is it?"}),
    ];
    let opening = &messages[..1];
    let first = count(opening);
    assert_eq!(send(opening), first);
    let next = count(&messages);
    clock.set(noon + 2 * 86400);
    // Previewing the same opening as a new chat must leave the original date alone.
    assert_eq!(count(opening), first + 9);
    assert_eq!(count(&messages), next);
    assert_eq!(send(&messages), next);
    s.stop().unwrap();
    std::fs::remove_dir_all(dir).ok();
}

/// A conversation keeps the date of its first turn on both chat endpoints, where the chat
/// template writes the date itself (Muse Glimmer's `Current date:`, Llama 3's `Today Date:`,
/// under the request's own system message): its second turn two days later is the prompt of
/// that turn on the same day (`prompt_token_ids`), reuses the cache as it does then and gives
/// its reply, token for token with the same log probabilities. A new conversation on the later
/// day has another prompt than on the first day, one that opens as the first one did
/// included. With a prompt cache, so after a restart: the server started two days later
/// restores the conversation as one restarted on the same day does.
#[test]
fn a_conversation_keeps_its_date_past_midnight() {
    let noon = a_noon();
    let base = oxinfer::testdir::path("server-kept-date");
    let (glimmer, llama) = (base.join("glimmer"), base.join("llama"));
    oxinfer::glimmer::tiny::write_engine_model(&glimmer).unwrap();
    oxinfer::qwen::tiny::write_dense(&llama, true).unwrap();
    let models = format!(
        "model=glimmer={},device=cpu; model=llama={},device=cpu",
        glimmer.display(),
        llama.display()
    );
    let serve_at = |opts: &str, clock: &oxinfer::clock::PromptClock| {
        let mut o = options(opts).unwrap();
        o.set("listen", "127.0.0.1:0").unwrap();
        o.set("log", "0").unwrap();
        o.prompt_clock = clock.clone();
        http::start(Api::new(o).unwrap()).unwrap()
    };
    // One request: (the prompt's tokens, where the endpoint gives them; what the cache held
    // of the prompt; the reply and its log probabilities; the reply's text).
    let ask = |s: &http::Running, path: &str, model: &str, convo: &[Value]| {
        let openai = path == "/v1/chat/completions";
        let mut req = json!({"model": model, "max_tokens": 6, "temperature": 0});
        if openai {
            let mut messages = vec![json!({"role": "system", "content": "You answer briefly."})];
            messages.extend(convo.iter().cloned());
            req["messages"] = json!(messages);
            (req["return_token_ids"], req["logprobs"], req["top_logprobs"]) = (json!(true), json!(true), json!(5));
        } else {
            (req["system"], req["messages"]) = (json!("You answer briefly."), json!(convo));
        }
        let (st, body) = request(s.addr(), "POST", path, &req.to_string());
        assert_eq!(st, 200, "{path} {model}: {body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        if openai {
            let cached = v["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap();
            let choice = &v["choices"][0];
            let text = choice["message"]["content"].as_str().unwrap_or_default().to_string();
            (
                v["prompt_token_ids"].clone(),
                cached,
                json!([choice["token_ids"], choice["logprobs"]]),
                text,
            )
        } else {
            let cached = v["usage"]["cache_read_input_tokens"].as_u64().unwrap();
            let text = v["content"][0]["text"].as_str().unwrap_or_default().to_string();
            (Value::Null, cached, v["content"].clone(), text)
        }
    };
    let user = |text: &str| json!({"role": "user", "content": text});
    for path in ["/v1/chat/completions", "/v1/messages"] {
        for model in ["glimmer", "llama"] {
            let what = format!("{path}, {model}");
            // The two turns of a conversation, the second `after` seconds after the first,
            // then two new conversations (the second opens as the first one did).
            let run = |after: i64| {
                let clock = oxinfer::clock::PromptClock::at(noon);
                let s = serve_at(&models, &clock);
                let mut convo = vec![user("Name a famous library.")];
                let first = ask(&s, path, model, &convo);
                assert_eq!(first.1, 0, "{what}");
                clock.set(noon + after);
                convo.push(json!({"role": "assistant", "content": first.3}));
                convo.push(user("And another one?"));
                let second = ask(&s, path, model, &convo);
                let new = ask(&s, path, model, &[user("Name a famous bridge.")]);
                let again = ask(&s, path, model, &convo[..1]);
                let third = ask(&s, path, model, &convo);
                s.stop().unwrap();
                (first, second, new, again, third)
            };
            let same_day = run(1);
            let later = run(2 * 86400);
            assert!(later.0 == same_day.0, "{what}: the first turn");
            assert!(later.1.1 > 0, "{what}: nothing of the second turn's prompt was in the cache");
            assert_eq!(later.1.1, same_day.1.1, "{what}: what the cache held two days later");
            assert!(later.1 == same_day.1, "{what}: the second turn two days later");
            if path == "/v1/chat/completions" {
                // (The date is in the prompt: a conversation that starts on another day has
                // another one.)
                assert!(later.2.0 != same_day.2.0, "{what}: a new conversation two days later");
                assert!(later.3.0 != same_day.3.0, "{what}: the first one's opening, as a new conversation");
                assert_eq!(later.3.0.as_array().map(Vec::len), same_day.3.0.as_array().map(Vec::len), "{what}");
            }
            // (The first conversation is known by more than how it opens: it keeps its date.)
            assert!(
                later.4.0 == same_day.4.0 && later.4.2 == same_day.4.2,
                "{what}: the second turn again"
            );
        }
        // After a restart, from the prompt cache.
        let restarted = |after: i64| {
            let cache = base.join(format!("cache-{after}-{}", path.len()));
            let opts = format!(
                "model=glimmer={},device=cpu,prompt_cache_min_tokens=1; prompt_cache={}",
                glimmer.display(),
                cache.display()
            );
            let clock = oxinfer::clock::PromptClock::at(noon);
            let s = serve_at(&opts, &clock);
            let mut convo = vec![user("Name a famous library.")];
            let first = ask(&s, path, "glimmer", &convo);
            s.stop().unwrap();
            clock.set(noon + after);
            let s = serve_at(&opts, &clock);
            convo.push(json!({"role": "assistant", "content": first.3}));
            convo.push(user("And another one?"));
            let second = ask(&s, path, "glimmer", &convo);
            s.stop().unwrap();
            second
        };
        let (same_day, later) = (restarted(1), restarted(2 * 86400));
        assert!(later.1 > 0, "{path}: nothing of the conversation came from the prompt cache");
        assert_eq!(later.1, same_day.1, "{path}: what the prompt cache gave two days later");
        assert!(later == same_day, "{path}: the second turn after a restart two days later");
    }
    std::fs::remove_dir_all(&base).ok();
}

/// Llama 3's tool calls, which are bare JSON in its replies, on both chat endpoints with a tiny
/// random Llama model (whose replies are calls only when forced): `tool_choice` required or
/// naming the tool gives a call of the declared schema, the same streamed (no text of the call
/// shown) and not; `none` declares no tools; the call and its result sent back render (the
/// template's `ipython` turn) and the model answers.
#[test]
fn llama3_tool_calls() {
    let dir = oxinfer::testdir::path("server-llama3-tools");
    oxinfer::qwen::tiny::write_dense(&dir, true).unwrap();
    let s = serve(&format!("model=llama={},device=cpu", dir.display()));
    let params = json!({"type": "object", "properties": {"city": {"type": "string", "enum": ["Paris", "Lisbon"]}}, "required": ["city"], "additionalProperties": false});
    let tools = json!([
        {"type": "function", "function": {"name": "get_weather", "description": "Weather of a city.", "parameters": params}},
        {"type": "function", "function": {"name": "get_time", "description": "Time in a city.", "parameters": params}},
    ]);
    let user = json!({"role": "user", "content": "Weather in Paris?"});
    let named = json!({"type": "function", "function": {"name": "get_time"}});
    for (choice, want) in [(json!("required"), None), (named, Some("get_time"))] {
        for seed in [0u64, 3] {
            let mut req = json!({"model": "llama", "messages": [user], "tools": tools, "tool_choice": choice,
                "temperature": 1, "seed": seed, "max_tokens": 200});
            let (st, body) = request(s.addr(), "POST", "/v1/chat/completions", &req.to_string());
            assert_eq!(st, 200, "{body}");
            let v: Value = serde_json::from_str(&body).unwrap();
            let c = &v["choices"][0];
            assert_eq!(c["finish_reason"], "tool_calls", "{body}");
            assert!(c["message"]["content"].as_str().unwrap_or_default().is_empty(), "{body}");
            let calls = c["message"]["tool_calls"].as_array().unwrap();
            assert_eq!(calls.len(), 1, "{body}");
            let f = &calls[0]["function"];
            let name = f["name"].as_str().unwrap();
            assert!(
                want.is_none_or(|w| w == name) && ["get_weather", "get_time"].contains(&name),
                "{body}"
            );
            let args: Value = serde_json::from_str(f["arguments"].as_str().unwrap()).unwrap();
            assert!(args["city"] == "Paris" || args["city"] == "Lisbon", "{body}");
            // Streamed: no text, the same call.
            req["stream"] = json!(true);
            let (st, out) = request(s.addr(), "POST", "/v1/chat/completions", &req.to_string());
            assert_eq!(st, 200, "{out}");
            let events = sse_events(&out);
            let text: String = events.iter().filter_map(|e| e["choices"][0]["delta"]["content"].as_str()).collect();
            assert!(text.is_empty(), "{out}");
            let streamed: Vec<&Value> = events
                .iter()
                .filter_map(|e| e["choices"][0]["delta"]["tool_calls"].as_array())
                .flatten()
                .collect();
            let sname: String = streamed.iter().filter_map(|t| t["function"]["name"].as_str()).collect();
            let sargs: String = streamed.iter().filter_map(|t| t["function"]["arguments"].as_str()).collect();
            assert_eq!(sname, name, "{out}");
            assert_eq!(serde_json::from_str::<Value>(&sargs).unwrap(), args, "{out}");
            assert!(out.contains("\"finish_reason\":\"tool_calls\""), "{out}");

            // The call and its result back: the model answers after the `ipython` turn.
            let back = json!({"model": "llama", "tools": tools, "temperature": 0, "max_tokens": 4,
                "messages": [user, c["message"].clone(), {"role": "tool", "tool_call_id": calls[0]["id"], "content": "Sunny"}]});
            let (st, body) = request(s.addr(), "POST", "/v1/chat/completions", &back.to_string());
            assert_eq!(st, 200, "{body}");
        }
    }
    // Anthropic's `any`: a tool_use block.
    let anthropic = json!([{"name": "get_weather", "description": "Weather of a city.", "input_schema": params}]);
    let req = json!({"model": "llama", "max_tokens": 200, "temperature": 0, "tools": anthropic, "tool_choice": {"type": "any"},
        "messages": [user]});
    let (st, body) = request(s.addr(), "POST", "/v1/messages", &req.to_string());
    assert_eq!(st, 200, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["stop_reason"], "tool_use", "{body}");
    let blocks = v["content"].as_array().unwrap();
    assert!(blocks.iter().all(|b| b["type"] == "tool_use"), "{body}");
    assert_eq!(blocks[0]["name"], "get_weather", "{body}");
    // `none`: no tools, so no call.
    let req = json!({"model": "llama", "messages": [user], "tools": tools, "tool_choice": "none", "temperature": 0, "max_tokens": 8});
    let (st, body) = request(s.addr(), "POST", "/v1/chat/completions", &req.to_string());
    assert_eq!(st, 200, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert!(v["choices"][0]["message"]["tool_calls"].is_null(), "{body}");
    s.stop().unwrap();
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn responses_over_http_count_the_prompt_and_replay_output() {
    let dir = oxinfer::testdir::path("responses-http");
    oxinfer::glimmer::tiny::write_engine_model(&dir).unwrap();
    let s = serve(&format!("model=g={},device=cpu", dir.display()));
    let body = json!({"model":"g","instructions":"be brief","input":"What day is it?", "max_output_tokens":8,
        "store":false,"temperature":0,"top_logprobs":2,"metadata":{"key":"value"}});
    let post = |path: &str, body: &Value| {
        let (status, text) = request(s.addr(), "POST", path, &body.to_string());
        assert_eq!(status, 200, "{path}: {text}");
        text
    };
    let ask = |path: &str, body: &Value| serde_json::from_str::<Value>(&post(path, body)).unwrap();
    let path = "/v1/responses";
    let count = ask("/v1/responses/input_tokens", &body);
    let full = ask(path, &body);
    assert_eq!(full["object"], "response");
    assert_eq!(full["store"], false);
    assert_eq!(full["metadata"], body["metadata"]);
    assert_eq!(count["object"], "response.input_tokens");
    assert_eq!(count["input_tokens"], full["usage"]["input_tokens"]);
    assert!(full["usage"]["input_tokens"].as_u64().unwrap() > 0);
    assert!(full["usage"]["output_tokens"].as_u64().unwrap() <= 8);
    let mut stream = body.clone();
    stream["stream"] = true.into();
    let wire = post(path, &stream);
    let events = wire
        .split("\n\n")
        .filter_map(|s| {
            let lines: Vec<_> = s.lines().collect();
            let name = lines.first()?.strip_prefix("event: ")?;
            let v: Value = serde_json::from_str(lines[1].strip_prefix("data: ").unwrap()).unwrap();
            assert_eq!(v["type"], name);
            Some(v)
        })
        .collect::<Vec<_>>();
    assert_eq!(events[0]["type"], "response.created");
    assert_eq!(events[1]["type"], "response.in_progress");
    let last = events.last().unwrap();
    assert_eq!(last["type"], format!("response.{}", full["status"].as_str().unwrap()));
    let final_response = &last["response"];
    assert_eq!(final_response["id"], events[0]["response"]["id"]);
    assert_eq!(final_response["usage"]["output_tokens"], full["usage"]["output_tokens"]);
    let done = final_response["output"].as_array().unwrap();
    assert_eq!(done.len(), full["output"].as_array().unwrap().len());
    assert!(!done.is_empty());
    let mut joined = vec![String::new(); done.len()];
    for (i, event) in events.iter().enumerate() {
        assert_eq!(event["sequence_number"], i);
        if let Some(j) = event["output_index"].as_u64() {
            let j = j as usize;
            if let Some(id) = event.get("item_id") {
                assert_eq!(*id, done[j]["id"]);
            }
            match event["type"].as_str().unwrap() {
                "response.output_text.delta" | "response.reasoning_text.delta" => joined[j].push_str(event["delta"].as_str().unwrap()),
                "response.output_item.done" => assert_eq!(event["item"], done[j]),
                _ => {}
            }
        }
    }
    for (i, item) in done.iter().enumerate() {
        assert_eq!(joined[i], item["content"][0]["text"].as_str().unwrap());
        assert_eq!(item["content"], full["output"][i]["content"]);
    }
    let mut replay = body.clone();
    replay["input"] = json!([
        {"role":"user","content":[{"type":"input_text","text":"weather?"}]},
        {"type":"function_call","call_id":"a","name":"weather","arguments":"{}"},
        {"type":"function_call_output","call_id":"a","output":"sunny"}
    ]);
    let answer = ask(path, &replay);
    assert_eq!(
        answer["usage"]["input_tokens"],
        ask("/v1/responses/input_tokens", &replay)["input_tokens"]
    );
    for bad in [
        json!({"previous_response_id":"resp_1"}),
        json!({"store":true}),
        json!({"background":true}),
        json!({"input":[{"type":"function_call_output","call_id":"wrong","output":"result"}]}),
        json!({"max_output_tokens":0}),
        json!({"tools":[{"type":"web_search"}]}),
    ] {
        let mut req = body.clone();
        req.as_object_mut().unwrap().extend(bad.as_object().unwrap().clone());
        assert_eq!(request(s.addr(), "POST", path, &req.to_string()).0, 400, "{bad}");
    }
    assert_eq!(request(s.addr(), "GET", path, "").0, 405);
    drop(s);
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn background_responses_are_private_and_continuable() {
    let dir = oxinfer::testdir::path("responses-background");
    oxinfer::glimmer::tiny::write_engine_model(&dir).unwrap();
    let server = serve(&format!("model=g={},device=cpu; response_store_mb=1", dir.display()));
    let call = |method, path: &str, key: &str, payload: &str, status| {
        let headers = [
            "Host: localhost",
            "Content-Type: application/json",
            &format!("Authorization: Bearer {key}"),
        ];
        let (st, body) = request_with(server.addr(), method, path, &headers, payload);
        assert_eq!(st, status, "{method} {path}: {body}");
        json_of(&body)
    };
    let route = "/v1/responses";
    let mut body =
        json!({"model":"g","input":"Name a planet","temperature":0,"max_output_tokens":4,"background":true,"metadata":{"job":"test"}});
    for (field, value) in [("stream", json!(true)), ("store", json!(false)), ("background", json!("true"))] {
        let mut bad = body.clone();
        bad[field] = value;
        let error = call("POST", route, "one", &bad.to_string(), 400);
        assert_eq!(error["error"]["param"], field);
    }
    let received = call("POST", route, "one", &body.to_string(), 200);
    assert_eq!(received["status"], "queued");
    assert_eq!(received["background"], true);
    assert_eq!(received["store"], true);
    let id = received["id"].as_str().unwrap();
    let url = format!("{route}/{id}");
    let cancel = format!("{url}/cancel");
    call("GET", &url, "two", "", 404);
    call("POST", &cancel, "two", "{}", 404);
    call("DELETE", &url, "two", "", 404);
    call("GET", &cancel, "one", "", 405);
    let until = std::time::Instant::now() + std::time::Duration::from_secs(30);
    let result = loop {
        let v = call("GET", &url, "one", "", 200);
        assert_eq!(v["id"], id);
        if v["status"] != "in_progress" && v["status"] != "queued" {
            break v;
        }
        assert!(std::time::Instant::now() < until, "{v}");
        std::thread::sleep(std::time::Duration::from_millis(5));
    };
    assert!(result["status"] == "completed" || result["status"] == "incomplete", "{result}");
    assert_eq!(result["metadata"], body["metadata"]);
    assert_eq!(call("POST", &cancel, "one", "{}", 200), result);
    let items = call("GET", &format!("{url}/input_items"), "one", "", 200);
    assert_eq!(items["data"].as_array().unwrap().len(), 1);
    body["background"] = false.into();
    body["store"] = true.into();
    let sync = call("POST", route, "one", &body.to_string(), 200);
    assert_eq!(result["usage"]["output_tokens"], sync["usage"]["output_tokens"]);
    assert_eq!(result["output"][0]["content"], sync["output"][0]["content"]);
    call(
        "POST",
        &format!("{route}/{}/cancel", sync["id"].as_str().unwrap()),
        "one",
        "{}",
        400,
    );
    body["previous_response_id"] = id.into();
    body["input"] = "What else?".into();
    let next = call("POST", route, "one", &body.to_string(), 200);
    assert_eq!(next["previous_response_id"], id);
    call("DELETE", &url, "one", "", 200);
    call("GET", &url, "one", "", 404);
    server.stop().unwrap();
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn responses_can_continue_count_stream_and_delete_private_history() {
    let dir = oxinfer::testdir::path("responses-stored");
    oxinfer::glimmer::tiny::write_engine_model(&dir).unwrap();
    let s = serve(&format!("model=g={},device=cpu; response_store_mb=1", dir.display()));
    let request = |method, path: &str, key: &str, body: &str, expected| {
        let headers = [
            "Host: localhost",
            "Content-Type: application/json",
            &format!("Authorization: Bearer {key}"),
        ];
        let (status, text) = request_with(s.addr(), method, path, &headers, body);
        assert_eq!(status, expected, "{method} {path}: {text}");
        text
    };
    let create = "/v1/responses";
    let count = "/v1/responses/input_tokens";
    let first = json!({"model":"g","instructions":"An earlier instruction that must not carry over.",
        "input":"A friendly greeting","temperature":0,"max_output_tokens":4,"store":true});
    let full = json_of(&request("POST", create, "one", &first.to_string(), 200));
    assert_eq!(full["store"], true);
    let id = full["id"].as_str().unwrap();
    let url = format!("{create}/{id}");
    assert_eq!(json_of(&request("GET", &url, "one", "", 200)), full);
    let mut next = json!({"model":"g","previous_response_id":id,"input":"Then what?", "instructions":"Briefly",
        "max_output_tokens":4,"temperature":0});
    request("GET", &url, "two", "", 404);
    request("DELETE", &url, "two", "", 404);
    request("POST", count, "two", &next.to_string(), 404);
    request("POST", create, "two", &next.to_string(), 404);
    let tokens = json_of(&request("POST", count, "one", &next.to_string(), 200));
    let mut manual = next.clone();
    manual["previous_response_id"] = Value::Null;
    let mut input = vec![json!({"role":"user","content":first["input"]})];
    input.extend_from_slice(full["output"].as_array().unwrap());
    input.push(json!({"role":"user","content":next["input"]}));
    manual["input"] = Value::Array(input);
    let replay = json_of(&request("POST", create, "one", &manual.to_string(), 200));
    assert_eq!(tokens["input_tokens"], replay["usage"]["input_tokens"]);
    assert_eq!(replay["store"], false);
    request("GET", &format!("{create}/{}", replay["id"].as_str().unwrap()), "one", "", 404);
    next["store"] = true.into();
    next["stream"] = true.into();
    let wire = request("POST", create, "one", &next.to_string(), 200);
    let child = wire
        .lines()
        .rev()
        .find_map(|line| line.strip_prefix("data: "))
        .map(json_of)
        .unwrap()["response"]
        .clone();
    assert_eq!(child["previous_response_id"], id);
    assert_eq!(child["store"], true);
    assert_eq!(child["usage"]["input_tokens"], tokens["input_tokens"]);
    assert_eq!(child["output"][0]["content"], replay["output"][0]["content"]);
    let deleted = json_of(&request("DELETE", &url, "one", "", 200));
    assert_eq!(deleted, json!({"object":"response.deleted","id":id,"deleted":true}));
    request("GET", &url, "one", "", 404);
    request("POST", create, "one", &next.to_string(), 404);
    // The child has an independent copy of the full input.
    let child_url = format!("{create}/{}", child["id"].as_str().unwrap());
    assert_eq!(json_of(&request("GET", &child_url, "one", "", 200)), child);
    let inputs = format!("{child_url}/input_items");
    request("DELETE", &inputs, "one", "", 405);
    request("GET", &inputs, "two", "", 404);
    for q in ["limit=0", "limit=101", "order=bad", "after=bogus"] {
        request("GET", &format!("{inputs}?{q}"), "one", "", 400);
    }
    let page = |q: &str| json_of(&request("GET", &format!("{inputs}?{q}"), "one", "", 200));
    let head = page("order=asc&limit=1");
    assert_eq!(head["has_more"], true);
    assert_eq!(head["first_id"], head["last_id"]);
    assert_eq!(head["data"][0]["content"][0], json!({"type":"input_text","text":first["input"]}));
    let remaining = page(&format!("order=asc&after={}", head["last_id"].as_str().unwrap()));
    assert_eq!(remaining["has_more"], false);
    assert_eq!(remaining["data"][0], full["output"][0]);
    let latest = page("limit=1");
    assert_eq!(latest["first_id"], remaining["last_id"]);
    assert_eq!(latest["data"][0]["content"][0]["text"], next["input"]);
    let empty = page(&format!("after={}", head["first_id"].as_str().unwrap()));
    assert_eq!(
        empty,
        json!({"object":"list","data":[],"has_more":false,"first_id":null,"last_id":null})
    );
    next["previous_response_id"] = child["id"].clone();
    let n = json_of(&request("POST", count, "one", &next.to_string(), 200));
    assert!(n["input_tokens"].as_u64() > tokens["input_tokens"].as_u64());
    request("DELETE", &child_url, "one", "", 200);
    drop(s);
    std::fs::remove_dir_all(dir).ok();
}
