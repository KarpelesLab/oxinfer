//! Temporary files through a different member's public HTTP listener.
use super::super::{files as relay, lock, peer};
use super::*;
use crate::server::ApiRequest;

#[track_caller]
fn call(n: &Node, method: &str, url: &str, key: Option<&str>, data: &[u8], expected: u16) -> Vec<u8> {
    let conn = peer::connect_plain(&n.addr().to_string()).unwrap();
    let (status, body) = peer::call_with_key(conn, method, url, key, data, "localhost").unwrap();
    // A failure must not print a signed URL or file contents.
    assert_eq!(status, expected, "{method}");
    body
}

fn reserve(n: &Node, who: &str, len: usize) -> Value {
    let spec = json!({"filename":"photo.png","content_type":"image/png","bytes":len});
    let body = call(n, "POST", "/v1/files", Some(who), spec.to_string().as_bytes(), 200);
    let v: Value = serde_json::from_slice(&body).unwrap();
    let id = v["id"].as_str().unwrap();
    assert!(id.starts_with(&format!("file-{}_", n.id())));
    assert_eq!(id, v["file_id"]);
    assert!(v["upload_url"].as_str().unwrap().starts_with(&format!("/v1/files/{id}/content?")));
    v
}

fn transfer(origin: &Node, gateway: &Node, alice: &str, bob: &str) {
    // Cross both a TLS record and the HTTP reader's 64 KiB buffer.
    let data: Vec<_> = (0..70_007).map(|i| i as u8).collect();
    let v = reserve(origin, alice, data.len());
    let id = v["id"].as_str().unwrap();
    let put = v["upload_url"].as_str().unwrap();
    let path = format!("/v1/files/{id}");
    let content = format!("{path}/content");
    call(gateway, "GET", &content, Some(alice), &[], 409);
    call(gateway, "PUT", &content, Some(alice), &data, 403);
    call(gateway, "PUT", &format!("{put}0"), None, &data, 403);
    call(gateway, "PUT", put, None, b"short", 400);
    call(gateway, "PUT", put, None, &data, 200);
    call(gateway, "PUT", put, None, &data, 409);
    call(gateway, "GET", put, None, &[], 403);
    call(gateway, "GET", &path, Some(bob), &[], 404);
    call(gateway, "GET", &content, Some(bob), &[], 404);
    call(gateway, "DELETE", &path, Some(bob), &[], 404);
    let meta = call(gateway, "GET", &format!("/files/{id}"), Some(alice), &[], 200);
    let meta: Value = serde_json::from_slice(&meta).unwrap();
    assert_eq!(meta["bytes"], data.len());
    let get = meta["download_url"].as_str().unwrap();
    assert!(get.starts_with(&format!("{content}?")));
    call(gateway, "GET", &format!("{get}0"), Some(alice), &[], 403);
    assert!(call(gateway, "GET", get, None, &[], 200) == data);
    let req = ApiRequest::new("GET", &content, None, vec![]).with_authorization(&format!("Bearer {alice}"));
    let download = gateway.api.handle(&req).collect();
    assert_eq!(download.content_type, "image/png");
    assert!(download.body == data);
    call(gateway, "DELETE", &path, Some(alice), &[], 200);
    call(origin, "GET", get, None, &[], 404);
}

#[test]
fn signed_files_over_both_directions_of_a_reverse_link() {
    let tmp = state_dir("files");
    let a = keyed_in(&tmp, "a", |_| {});
    let b = keyed_in(&tmp, "b", |o| o.cluster.deaf = true);
    b.join(&a);
    let alice = make_key(&a, "alice", "user", None);
    let bob = make_key(&a, "bob", "user", None);
    wait_for("b takes both keys and a has a reverse path to b", || {
        role_on(&b, &alice) == Some("user")
            && role_on(&b, &bob) == Some("user")
            && reverse_row(&a, &b.id()).is_some_and(|l| l["preferred"] == true)
    });
    transfer(&b, &a, &alice, &bob);
    transfer(&a, &b, &alice, &bob);
}

#[test]
fn files_between_members_that_cannot_reach_each_other() {
    let tmp = state_dir("files-via");
    let hub = keyed_in(&tmp, "hub", |_| {});
    let gateway = keyed_in(&tmp, "gateway", |o| o.cluster.deaf = true);
    let origin = keyed_in(&tmp, "origin", |o| o.cluster.deaf = true);
    let alice = make_key(&hub, "alice", "user", None);
    let bob = make_key(&hub, "bob", "user", None);
    origin.join(&hub);
    gateway.join(&hub);
    let id = origin.id();
    let via = hub.id();
    wait_for("the gateway learns the hub's reverse path to the origin and both keys", || {
        let p = lock(&gateway.api.cluster.st).members.get(&via).map(|m| m.peer.clone());
        p.is_some_and(|p| {
            p.is_up()
                && p.snapshot().is_some_and(|v| {
                    v["links"]
                        .as_array()
                        .is_some_and(|l| l.iter().any(|x| x["id"] == id && x["reverse"] == true))
                })
        }) && role_on(&gateway, &alice) == Some("user")
            && role_on(&gateway, &bob) == Some("user")
            && role_on(&origin, &alice) == Some("user")
    });
    assert!(gateway.api.cluster.dial(&id, "http", &Value::Null).is_err());
    transfer(&origin, &gateway, &alice, &bob);

    // Reaching a member with credentials for its public admin API never
    // grants access to the internal endpoint, even with the owner header.
    let v = reserve(&origin, &alice, 1);
    let target = format!("{}{}", relay::INTERNAL, v["id"].as_str().unwrap());
    let owner = super::super::ident::hex(&crate::server::keys::hash_of(&alice));
    let headers = format!("{}: {owner}\r\n{}: 1\r\n", relay::OWNER, peer::HOPS);
    assert!(matches!(request_with(hub.addr(), "GET", &target, "", &headers).0, 403 | 404));

    // A genuine member still needs a valid request and a hop left to
    // reach the owner. A signed request cannot ask for metadata.
    let member = |method: &str, path: &str, headers: &[(&str, &str)]| {
        let link = gateway.api.cluster.dial(&via, "http", &Value::Null).unwrap();
        peer::call_member(link, method, path, headers, &[], 4096).unwrap().status
    };
    let signed = [(peer::HOPS, "1"), (relay::OWNER, "signed")];
    assert_eq!(member("GET", &target, &signed), 403);
    assert_eq!(member("GET", &target, &[(peer::HOPS, "1")]), 400);
    assert_eq!(member("GET", &target, &[(peer::HOPS, "1"), (relay::OWNER, "bad")]), 400);
    for hops in [0, peer::MAX_HOPS, peer::MAX_HOPS + 1] {
        let hops = hops.to_string();
        assert_eq!(member("GET", &target, &[(peer::HOPS, &hops), (relay::OWNER, &owner)]), 400);
    }
    assert_eq!(member("GET", &format!("{target}/../ping"), &signed), 400);
    assert_eq!(member("POST", &target, &signed), 405);
}

/// A user can attach an image created on another server to a Janus chat.
/// Both the ID and inline forms reach the same prompt and vision encoder.
#[cfg(feature = "media")]
#[test]
fn janus_chat_resolves_a_signed_upload_on_another_member() {
    let tmp = state_dir("files-janus");
    let model = tmp.join("model");
    crate::janus::tiny::write_pro_und(&model).unwrap();
    let gateway = keyed_in(&tmp, "chat", |o| {
        o.set("model", &format!("j={},device=cpu", model.display())).unwrap()
    });
    let origin = keyed_in(&tmp, "files", |o| o.cluster.deaf = true);
    origin.join(&gateway);
    let alice = make_key(&gateway, "alice", "user", None);
    let bob = make_key(&gateway, "bob", "user", None);
    wait_for("the file server accepts Alice and the gateway has a reverse path", || {
        role_on(&origin, &alice) == Some("user") && reverse_row(&gateway, &origin.id()).is_some_and(|l| l["preferred"] == true)
    });
    let png = crate::png::encode_rgb(4, 3, &[17; 36]);
    let v = reserve(&origin, &alice, png.len());
    call(&gateway, "PUT", v["upload_url"].as_str().unwrap(), None, &png, 200);
    let mut body = json!({
        "model":"j", "temperature":0, "max_tokens":5, "return_token_ids":true,
        "messages":[{"role":"user","content":[
            {"type":"image_url","file_id":v["id"]},
            {"type":"text","text":"what?"}
        ]}]
    });
    let ask = |key: &str, body: &Value, expected| -> Value {
        let out = call(
            &gateway,
            "POST",
            "/v1/chat/completions",
            Some(key),
            body.to_string().as_bytes(),
            expected,
        );
        serde_json::from_slice(&out).unwrap()
    };
    ask(&bob, &body, 404);
    let stored = ask(&alice, &body, 200);
    body["messages"][0]["content"][0] =
        json!({"type":"image_url","image_url":{"url":format!("data:image/png;base64,{}",crate::b64::encode(&png))}});
    let inline = ask(&alice, &body, 200);
    assert!(stored["prompt_token_ids"].is_array());
    assert_eq!(stored["prompt_token_ids"], inline["prompt_token_ids"]);
    assert_eq!(stored["choices"], inline["choices"]);
}

/// The same model ID has different adapter files on two machines. Generate
/// on the one that offers the requested pair, then use the signed result from
/// the other endpoint in an MCP edit that switches both adapter and worker.
#[cfg(feature = "media")]
#[test]
fn image_loras_across_members_and_signed_file_edits() {
    let tmp = state_dir("files-loras");
    let model = tmp.join("tiny");
    let adapter = tmp.join("private-adapter.safetensors");
    let common = tmp.join("private-common.safetensors");
    crate::sd::tiny::write_pipeline(&model).unwrap();
    crate::sd::tiny::write_lora(&adapter).unwrap();
    crate::sd::tiny::write_lora(&common).unwrap();
    let member = |name: &str| {
        keyed_in(&tmp, name, |o| {
            o.set("threads", "2").unwrap();
            o.set(
                "model",
                &format!(
                    "paint={},device=cpu,lora.{name}={},lora.common={}",
                    model.display(),
                    adapter.display(),
                    common.display()
                ),
            )
            .unwrap();
        })
    };
    let ink = member("ink");
    let glow = member("glow");
    glow.join(&ink);
    let user = make_key(&ink, "artist", "user", None);
    wait_for("both members advertise their copies and accept the user key", || {
        ink.api.peers.has_downloaded("paint") && glow.api.peers.has_downloaded("paint") && role_on(&glow, &user) == Some("user")
    });
    for n in [&ink, &glow] {
        for path in ["/v1/models", "/v1/cluster/models", "/v1/cluster/models?view=inventory"] {
            let (status, list) = request_as(n.addr(), "GET", path, "", Some(&user));
            assert_eq!(status, 200);
            let rows = list.get("data").unwrap_or(&list["models"]);
            let paint = rows.as_array().unwrap().iter().find(|m| m["id"] == "paint").unwrap();
            assert_eq!(paint["lora_ids"], json!(["common", "glow", "ink"]));
            assert!(paint.get("options").is_none() && !paint.to_string().contains("private-"));
        }
    }
    let details = model_of(&catalogue(&ink), "paint").unwrap();
    assert_eq!(details["lora_ids"], json!(["common", "glow", "ink"]));
    assert_eq!(details["members"][0]["lora_ids"], json!(["common", "ink"]));
    let generate = |ids: Value| {
        let body = json!({"model":"paint","prompt":"lake","steps":2,"size":"64x64","seed":11,"loras":ids,"file_mode":"reference"});
        request_as(ink.addr(), "POST", "/v1/images/generations", &body.to_string(), Some(&user))
    };
    let (status, denied) = generate(json!([{"id":"ink"},{"id":"glow"}]));
    assert_eq!((status, denied["error"]["param"].as_str()), (400, Some("loras")));
    assert!(!loaded(&ink, "paint") && !loaded(&glow, "paint"));
    let pair = json!([{"id":"common","scale":0.25},{"id":"glow","scale":0.5}]);
    let (status, generated) = generate(pair.clone());
    assert_eq!(status, 200, "{}", generated["error"]);
    let image = &generated["data"][0];
    assert_eq!(image["node_id"], glow.id());
    assert_eq!(image["loras"], pair);
    // Both JSON and streamed results belong to the gateway, including
    // when the generation ran remotely. Either listener can serve the PNG.
    assert!(image["file_id"].as_str().unwrap().starts_with(&format!("file-{}_", ink.id())));
    let png = call(&glow, "GET", image["download_url"].as_str().unwrap(), None, &[], 200);
    // The owner is the gateway even when only the worker has the
    // requested adapter. It should be the only node to notify the client.
    let gateway_events = ink.api.callbacks.capture();
    let worker_events = glow.api.callbacks.capture();
    let spec = json!({"model":"paint","prompt":"lake","steps":2,"size":"64x64","seed":11,"loras":pair,
        "async":true,"callback_url":"https://hooks.example/ready"});
    let (status, queued) = request_as(ink.addr(), "POST", "/v1/images/generations", &spec.to_string(), Some(&user));
    assert_eq!(status, 202, "{queued}");
    let event = gateway_events.next();
    assert_eq!(event["event"], "job.completed", "{event}");
    assert_eq!(event["id"], queued["id"]);
    let path = event["status_url"].as_str().unwrap();
    let (status, job) = request_as(ink.addr(), "GET", path, "", Some(&user));
    assert_eq!(status, 200);
    assert_eq!(job["status"], "completed");
    let output = &job["result"]["data"][0];
    assert_eq!(output["node_id"], glow.id());
    assert_eq!(output["loras"], pair);
    assert!(output["file_id"].as_str().unwrap().starts_with(&format!("file-{}_", ink.id())));
    let bytes = call(&glow, "GET", output["download_url"].as_str().unwrap(), None, &[], 200);
    assert!(bytes == png);
    assert!(gateway_events.empty() && worker_events.empty());
    for (loras, expected) in [(pair.clone(), glow.id()), (json!([{"id":"ink"}]), ink.id())] {
        let body = json!({"model":"paint","prompt":"lake","steps":2,"size":"64x64","seed":11,"loras":loras,
            "stream":true,"file_mode":"reference"});
        let out = call(
            &ink,
            "POST",
            "/v1/images/generations",
            Some(&user),
            body.to_string().as_bytes(),
            200,
        );
        let event = std::str::from_utf8(&out)
            .unwrap()
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .map(|data| serde_json::from_str::<Value>(data).unwrap())
            .find(|v| v["type"] == "image_generation.completed")
            .unwrap();
        assert_eq!(event["node_id"], expected);
        assert!(event["file_id"].as_str().unwrap().starts_with(&format!("file-{}_", ink.id())));
        assert!(event.get("b64_json").is_none() && event.get("url").is_none());
        let bytes = call(&glow, "GET", event["download_url"].as_str().unwrap(), None, &[], 200);
        assert!(bytes.starts_with(b"\x89PNG"));
        if loras == pair {
            assert!(bytes == png);
        }
    }
    let request = json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"oxinfer_edit_image","arguments":{
        "model":"paint","image":image["file_id"],"prompt":"hills","size":"64x64","steps":2,"strength":1.0,"seed":22,
        "file_mode":"reference","loras":[{"id":"ink","scale":-0.5}]
    }}});
    let (status, response) = request_as(glow.addr(), "POST", "/mcp", &request.to_string(), Some(&user));
    let result = &response["result"]["structuredContent"];
    assert_eq!(status, 200, "{}", result["error"]);
    assert_ne!(response["result"]["isError"], true, "{}", result["error"]);
    assert_eq!(result["data"][0]["node_id"], ink.id());
    assert_eq!(result["data"][0]["loras"], json!([{"id":"ink","scale":-0.5}]));
}

/// The node doing the work is reachable only through its reverse links.
/// The user's key owns the job on both listeners and the signed exports.
#[cfg(feature = "media")]
#[test]
fn remote_video_jobs_cancel_and_download_each_variant() {
    let tmp = state_dir("files-video");
    let model = tmp.join("model");
    crate::minimax_h3::tiny::write_tiny_video_release(&model).unwrap();
    let gateway = keyed_in(&tmp, "gateway", |_| {});
    let worker = keyed_in(&tmp, "worker", |o| {
        o.cluster.deaf = true;
        o.set("model", &format!("h3={},device=cpu", model.display())).unwrap();
    });
    worker.join(&gateway);
    let alice = make_key(&gateway, "alice", "user", None);
    let bob = make_key(&gateway, "bob", "user", None);
    wait_for("the video model is known at the gateway and both keys work on the worker", || {
        gateway.api.peers.has_downloaded("h3") && role_on(&worker, &alice) == Some("user") && role_on(&worker, &bob) == Some("user")
    });
    let gateway_events = gateway.api.callbacks.capture();
    let worker_events = worker.api.callbacks.capture();
    let spec = json!({"callback_url":"https://hooks.example/ready", "model":"h3","prompt":"a red fox","size":"64x64","frames":22,"steps":4,"seed":"9007199254740993"}).to_string();
    let submit = |url: &str| {
        let bytes = call(&gateway, "POST", url, Some(&alice), spec.as_bytes(), 200);
        let v: Value = serde_json::from_slice(&bytes).unwrap();
        let id = v["id"].as_str().unwrap();
        assert!(id.starts_with(&format!("video_{}_", worker.id())));
        assert_eq!(v["seed_str"], "9007199254740993");
        assert_eq!(v["node_id"], worker.id());
        assert_eq!(v["requested_steps"], 4);
        format!("/v1/videos/{id}")
    };
    let events = |path: &str| {
        let body = call(&gateway, "GET", &format!("{path}/events"), Some(&alice), &[], 200);
        let last = std::str::from_utf8(&body)
            .unwrap()
            .lines()
            .rev()
            .find_map(|l| l.strip_prefix("data: "))
            .unwrap();
        serde_json::from_str::<Value>(last).unwrap()
    };
    // Hold the model until the cancellation has reached the actual job.
    let lease = worker.api.models.acquire("h3", crate::server::registry::Kind::Video).unwrap();
    let first = submit("/v1/videos/generations");
    let cancel = format!("{first}/cancel");
    call(&gateway, "GET", &format!("{first}/content"), Some(&alice), &[], 409);
    call(&gateway, "POST", &cancel, Some(&bob), &[], 404);
    call(&gateway, "POST", &cancel, Some(&alice), &[], 200);
    drop(lease);
    assert_eq!(events(&first)["status"], "cancelled");
    let cancelled = worker_events.next();
    assert_eq!(cancelled["event"], "video.cancelled");
    assert_eq!(cancelled["status_url"], first);
    assert!(cancelled.get("content_url").is_none());

    let path = submit("/v1/videos");
    let done = events(&path);
    assert_eq!(done["status"], "completed");
    assert_eq!(done["seed"], 9007199254740993u64);
    assert_eq!(done["seed_str"], "9007199254740993");
    assert_eq!(done["node_id"], worker.id());
    let complete = worker_events.next();
    assert_eq!(complete["event"], "video.completed");
    assert_eq!(complete["id"], done["id"]);
    assert_eq!(complete["content_url"], format!("{path}/content"));
    assert!(complete.get("prompt").is_none());
    assert!(!done.to_string().contains("hooks.example"));
    assert!(gateway_events.empty() && worker_events.empty());
    for n in [&gateway, &worker] {
        let list: Value = serde_json::from_slice(&call(n, "GET", "/v1/videos?limit=1", Some(&alice), &[], 200)).unwrap();
        assert_eq!(list["first_id"], path.trim_start_matches("/v1/videos/"));
        assert_eq!(list["has_more"], true);
        assert_eq!(list["data"][0]["status"], "completed");
        assert_eq!(list["data"][0]["callback_status"], "delivered");
        call(n, "GET", &path, Some(&bob), &[], 404);
        call(n, "DELETE", &path, Some(&bob), &[], 404);
        call(n, "GET", &format!("{path}/events"), Some(&bob), &[], 404);
        let list: Value = serde_json::from_slice(&call(n, "GET", "/v1/videos", Some(&bob), &[], 200)).unwrap();
        assert_eq!(list["data"], json!([]));
    }
    for (variant, mime) in [("video", "video/mp4"), ("audio", "audio/wav"), ("thumbnail", "image/png")] {
        let content = format!("{path}/content?variant={variant}");
        let bytes = call(&gateway, "GET", &content, Some(&alice), &[], 200);
        assert!(!bytes.is_empty());
        assert!(call(&worker, "GET", &content, Some(&alice), &[], 200) == bytes);
        let export = format!("{content}&file_mode=reference");
        call(&gateway, "GET", &export, Some(&bob), &[], 404);
        let file: Value = serde_json::from_slice(&call(&gateway, "GET", &export, Some(&alice), &[], 200)).unwrap();
        assert_eq!(file["content_type"], mime);
        assert!(call(&worker, "GET", file["download_url"].as_str().unwrap(), None, &[], 200) == bytes);
        let id = file["file_id"].as_str().unwrap();
        call(&worker, "GET", &format!("/v1/files/{id}"), Some(&bob), &[], 404);
        assert!(call(&worker, "GET", &format!("/v1/files/{id}/content"), Some(&alice), &[], 200) == bytes);
    }
    call(&gateway, "GET", &format!("{path}/content?variant=bogus"), Some(&alice), &[], 400);
    call(&gateway, "DELETE", &path, Some(&alice), &[], 200);
    call(&worker, "GET", &path, Some(&alice), &[], 404);
    let list: Value = serde_json::from_slice(&call(&gateway, "GET", "/v1/videos", Some(&alice), &[], 200)).unwrap();
    assert_eq!(list["data"].as_array().unwrap().len(), 1);
    assert_eq!(list["data"][0]["status"], "cancelled");
}
