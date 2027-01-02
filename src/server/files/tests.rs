use super::*;
use crate::server::{KeyRole, ServerOptions};
use crate::testdir::TestDir;

fn server(dir: &TestDir) -> Arc<Api> {
    let opts = ServerOptions::from_pairs(&format!(
        "listen=0.0.0.0:1;web=0;learn_dir=none;update_check=0;log=0;cache_dir={0}/cache;keys_dir={0}/keys;api_key=boot",
        dir.path().display()
    ))
    .unwrap();
    Api::new(opts).unwrap()
}

fn call(api: &Arc<Api>, method: &str, url: &str, key: &str, data: &[u8], status: u16) -> ApiResponse {
    let mut req = ApiRequest::new(method, url, None, data.to_vec());
    if !key.is_empty() {
        req = req.with_authorization(&format!("Bearer {key}"));
    }
    let r = api.handle(&req).collect();
    assert_eq!(r.status, status, "{method} {}", String::from_utf8_lossy(&r.body));
    r
}

fn json(r: ApiResponse) -> Value {
    serde_json::from_slice(&r.body).unwrap()
}

#[test]
fn signed_transfer_and_key_bound_lifetime() {
    let dir = TestDir::new("temporary-files");
    let api = server(&dir);
    let user = api.add_key(None, KeyRole::User).unwrap();
    let spec = br#"{"filename":"cat.png","content_type":"image/png","bytes":4}"#;
    call(&api, "POST", "/v1/files", "", spec, 401);
    let create = json(call(&api, "POST", "/v1/files", &user, spec, 200));
    let id = create["file_id"].as_str().unwrap();
    let put = create["upload_url"].as_str().unwrap();
    let path = format!("/v1/files/{id}");
    let content = format!("{path}/content");
    assert!(put.starts_with(&format!("{content}?")));
    assert!(create.get("download_url").is_none());
    assert_eq!(create["status"], "pending");
    call(&api, "GET", &content, &user, &[], 409);
    call(&api, "GET", &path, "boot", &[], 404);
    call(&api, "GET", put, "", &[], 403);
    call(&api, "PUT", &content, &user, b"abcd", 403);
    call(&api, "PUT", put, "", b"abc", 400);
    let bytes = b"\x00\xff\x80\n";
    let got = json(call(&api, "PUT", put, "", bytes, 200));
    assert_eq!(got["status"], "ready");
    assert_eq!(got["id"], id);
    assert_eq!(got["bytes"], 4);
    assert!(got.get("upload_url").is_none());
    call(&api, "PUT", put, "", b"oops", 409);
    let url = got["download_url"].as_str().unwrap();
    let download = call(&api, "GET", url, "", &[], 200);
    assert_eq!(download.body, bytes);
    assert_eq!(download.content_type, "image/png");
    assert_eq!(call(&api, "GET", &content, &user, &[], 200).body, bytes);
    call(&api, "GET", &content, "boot", &[], 404);
    call(&api, "PUT", url, "", bytes, 403);
    call(&api, "GET", &url.replace("expires=", "expires=1"), "", &[], 403);
    call(&api, "GET", &url.replace("sig=", "sig=0"), "", &[], 403);
    let second = json(call(&api, "POST", "/files", &user, spec, 200));
    call(&api, "GET", &url.replace(id, second["id"].as_str().unwrap()), "", &[], 403);
    call(&api, "DELETE", &path, "boot", &[], 404);
    let refreshed = json(call(&api, "GET", &path, &user, &[], 200));
    assert_eq!(refreshed["file_id"], id);
    assert!(refreshed["download_url"].is_string());
    call(&api, "DELETE", &path, &user, &[], 200);
    call(&api, "GET", url, "", &[], 404);
    let next = second["file_id"].as_str().unwrap();
    api.files.entries().items.get_mut(next).unwrap().deadline = Instant::now();
    api.files.sweep();
    call(&api, "PUT", second["upload_url"].as_str().unwrap(), "", bytes, 404);
    assert!(api.files.entries().items.is_empty());
}

#[test]
fn validate_metadata_and_bound_pending_files() {
    let dir = TestDir::new("file-limits");
    let api = server(&dir);
    for v in [
        json!({"bytes":0}),
        json!({"filename":"../bad"}),
        json!({"content_type":"image/png\r\nother:x"}),
        json!({"filename":"x\"y"}),
    ] {
        call(&api, "POST", "/v1/files", "boot", v.to_string().as_bytes(), 400);
    }
    call(&api, "POST", "/v1/files", "boot", br#"{"bytes":999999999}"#, 413);
    for _ in 0..MAX_PENDING {
        call(&api, "POST", "/v1/files", "boot", b"{}", 200);
    }
    call(&api, "POST", "/v1/files", "boot", b"{}", 507);
    let other = api.add_key(None, KeyRole::User).unwrap();
    call(&api, "POST", "/v1/files", &other, b"{}", 200);
    assert_eq!(api.files.entries().items.len(), MAX_PENDING + 1);
}

#[test]
fn multipart_file_and_racing_writers() {
    let dir = TestDir::new("file-multipart");
    let api = server(&dir);
    let req=ApiRequest::new("POST","/v1/files",Some("multipart/form-data; boundary=x"),
        b"--x\r\nContent-Disposition: form-data; name=\"file\"; filename=\"note.txt\"\r\nContent-Type: text/plain\r\n\r\nhello\r\n--x--\r\n".to_vec())
        .with_authorization("Bearer boot");
    let uploaded = json(api.handle(&req).collect());
    assert_eq!(uploaded["filename"], "note.txt");
    assert_eq!(
        call(&api, "GET", uploaded["download_url"].as_str().unwrap(), "", &[], 200).body,
        b"hello"
    );
    let v = json(call(&api, "POST", "/v1/files", "boot", b"{}", 200));
    let url = v["upload_url"].as_str().unwrap();
    let mut statuses = std::thread::scope(|scope| {
        let send = |i| api.handle(&ApiRequest::new("PUT", url, None, vec![i; 4])).collect().status;
        let a = scope.spawn(move || send(1));
        [send(2), a.join().unwrap()]
    });
    statuses.sort();
    assert_eq!(statuses, [200, 409]);
}

fn upload(api: &Arc<Api>, mime: &str, data: &[u8]) -> String {
    let pending = json(call(
        api,
        "POST",
        "/v1/files",
        "boot",
        json!({"content_type":mime}).to_string().as_bytes(),
        200,
    ));
    call(api, "PUT", pending["upload_url"].as_str().unwrap(), "", data, 200);
    pending["file_id"].as_str().unwrap().to_string()
}

#[test]
fn image_inputs_borrow_authorized_bytes_and_only_expand_for_workers() {
    let dir = TestDir::new("file-inputs");
    let bytes = vec![31; 256];
    let url = format!("data:image/png;base64,{}", crate::b64::encode(&bytes));
    let inline = json!({"images":[url,{"url":url},"inline"], "mask":url, "control_image":[url], "prompt":"x"});
    let mut opts = ServerOptions::from_pairs(&format!("keys_dir={}/keys;api_key=boot;update_check=0;log=0", dir.path().display())).unwrap();
    // Four references fit exactly at the old expanded request limit.
    opts.max_body = inline.to_string().len();
    let api = Api::new(opts).unwrap();
    let id = upload(&api, "image/png", &bytes);
    let path = "/v1/images/edits";
    let mut body = json!({"images":[id,{"url":{"file_id":id}},"inline"], "mask":{"file_id":id},
        "control_image":[id], "prompt":"x", "file_mode":"reference"});
    let request = |body: &Value| ApiRequest::post_json(path, &body.to_string()).with_authorization("Bearer boot");
    let input::Prepared {
        request: prepared,
        save,
        inputs: images,
        ..
    } = input::prepare(&api, &request(&body), path).unwrap();
    assert!(save.is_some());
    let local = prepared.unwrap();
    assert_eq!(json_body(&local).unwrap()["mask"], id);
    assert!(local.body.len() < api.opts.max_body);
    let stored = api.files.entries().items[&id].data.as_ref().unwrap().clone();
    assert!(std::ptr::eq(images.bytes(&id).unwrap(), stored.as_slice()));
    let peer = images.for_peer(&local, api.opts.max_body).unwrap().unwrap();
    assert_eq!(json_body(&peer).unwrap(), inline);
    assert_eq!(peer.body.len(), api.opts.max_body);
    body["prompt"] = json!("xx");
    assert_eq!(input::prepare(&api, &request(&body), path).err().unwrap().status, 413);
    let user = api.add_key(None, KeyRole::User).unwrap();
    call(&api, "POST", path, &user, body.to_string().as_bytes(), 404);
    call(&api, "DELETE", &format!("/v1/files/{id}"), "boot", b"", 200);
    // A validated, in-flight request keeps the same bytes even if the
    // owner removes the upload. Later requests no longer resolve the ID.
    assert_eq!(
        json_body(&images.for_peer(&local, api.opts.max_body).unwrap().unwrap()).unwrap(),
        inline
    );
    assert_eq!(input::prepare(&api, &request(&body), path).err().unwrap().status, 404);
}

#[test]
fn tools_borrow_uploads_and_expand_only_media_for_a_peer() {
    let dir = TestDir::new("borrow-media");
    let api = server(&dir);
    for (path, mime, field) in [
        ("/v1/audio/isolations", "audio/wav", "file"),
        ("/v1/audio/separations", "audio/wav", "file"),
        ("/v1/audio/segments", "audio/wav", "file"),
        ("/v1/images/depth", "image/png", "image"),
        ("/v1/images/segment", "image/png", "image"),
        ("/v1/ocr", "image/png", "file"),
        ("/v1/videos/depth", "video/mp4", "video"),
    ] {
        let id = upload(&api, mime, b"xyz");
        let key = if field == "file" { "file_id" } else { field };
        let body = json!({(key):id,"prompt":id,"model":"local"});
        let req = ApiRequest::post_json(path, &body.to_string()).with_authorization("Bearer boot");
        let input::Prepared { request, inputs, .. } = input::prepare(&api, &req, path).unwrap();
        let req = request.unwrap();
        let part = inputs.part(&id, field).unwrap();
        assert_eq!(part.content_type.as_deref(), Some(mime));
        let stored = api.files.entries().items[&id].data.clone().unwrap();
        assert!(std::ptr::eq(part.data.as_ref(), stored.as_slice()));
        let peer = inputs.for_peer(&req, api.opts.max_body).unwrap().unwrap();
        assert_eq!(
            json_body(&peer).unwrap(),
            json!({(field):format!("data:{mime};base64,eHl6"),"prompt":id,"model":"local"})
        );
        assert_eq!(inputs.for_peer(&req, peer.body.len() - 1).err().unwrap().status, 413);
    }
}

#[test]
fn multipart_job_uses_fields_only_and_preserves_request_context() {
    let dir = TestDir::new("file-job-rewrite");
    let api = server(&dir);
    let path = "/v1/audio/transcriptions";
    let ty = "multipart/form-data; boundary=b";
    let payload = "file_id file- async callback_url file_mode \\u";
    let form = |controls: &str| {
        let data =
            format!("--b\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n\r\n{payload}\r\n{controls}--b--\r\n");
        ApiRequest::new("POST", path, Some(ty), data.into_bytes()).with_authorization("Bearer boot")
    };
    let untouched = input::prepare(&api, &form(""), path).unwrap();
    assert!(untouched.request.is_none() && untouched.job.is_none() && untouched.save.is_none());

    let mut req = form("--b\r\nContent-Disposition: form-data; name=\"async\"\r\n\r\ntrue\r\n");
    req.query = "lang=fr".into();
    req.session = Some("archive".into());
    req.peer = Some("127.0.0.1:6000".into());
    req.mcp_method = Some("tools/call".into());
    req.proxied = true;
    let prepared = input::prepare(&api, &req, path).unwrap();
    assert!(prepared.job.is_some());
    let sub = prepared.request.unwrap();
    assert_eq!(sub.session, req.session);
    assert_eq!(sub.peer, req.peer);
    assert_eq!(sub.mcp_method, req.mcp_method);
    assert_eq!(sub.query, req.query);
    assert_eq!(sub.authorization, req.authorization);
    assert!(sub.proxied);
    assert_eq!(sub.body.capacity(), sub.body.len());
    let parts = media::multipart(sub.content_type.as_deref(), &sub.body).unwrap();
    assert_eq!(parts.len(), 1);
    assert_eq!(parts[0].data.as_ref(), payload.as_bytes());
}

#[test]
fn typed_inputs_only_and_multipart_reassembly() {
    let dir = TestDir::new("file-requests");
    let api = server(&dir);
    let id = upload(&api, "image/png", b"xyz");
    let data = "data:image/png;base64,eHl6";
    let prepare = |path: &str, body: Value| {
        let req = ApiRequest::post_json(path, &body.to_string()).with_authorization("Bearer boot");
        input::prepare(&api, &req, path).unwrap().request.unwrap()
    };
    let parse = |path: &str, body: Value| json_body(&prepare(path, body)).unwrap();
    let part = json!({"type":"image_url","image_url":{"url":id}});
    let chat = parse(
        "/v1/chat/completions",
        json!({"messages":[
        {"role":"assistant","content":[part]},
        {"role":"user","content":[part,{"type":"text","text":id},{"type":"file","file":{"file_id":id}}]}],
        "audio":{"reference":{"file_id":id}},"metadata":{"file_id":id},"file_mode":"reference"}),
    );
    assert_eq!(chat["messages"][0]["content"][0], part);
    assert_eq!(chat["messages"][1]["content"][0]["image_url"]["url"], data);
    assert_eq!(chat["messages"][1]["content"][1]["text"], id);
    assert_eq!(chat["messages"][1]["content"][2]["file"]["file_data"], data);
    assert_eq!(chat["audio"]["reference"], data);
    assert_eq!(chat["metadata"]["file_id"], id);
    assert!(chat.get("file_mode").is_none());
    let response = parse(
        "/v1/responses",
        json!({"input":[{"role":"user","content":[{"type":"input_image","file_id":id}]}]}),
    );
    assert_eq!(response["input"][0]["content"][0]["image_url"], data);
    let decision = parse("/v1/decide", json!({"state":[{"image":id},part],"attachments":{"images":[id]}}));
    assert_eq!(decision["state"][0]["image"], data);
    assert_eq!(decision["state"][1]["image_url"]["url"], data);
    assert_eq!(decision["attachments"]["images"][0], data);
    let video = parse(
        "/v1/videos",
        json!({"video_conditioning":[{"file_id":id,"strength":0.2}],"input_reference":id}),
    );
    assert_eq!(video["input_reference"], data);
    assert_eq!(video["video_conditioning"][0], json!({"url":data,"strength":0.2}));
    let bytes = b"fLaC\r\n--x\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nbad\r\n--x--\r\n";
    let clip = upload(&api, "audio/flac", bytes);
    let embeddings = parse(
        "/v1/embeddings",
        json!({"input":{"type":"input_audio","input_audio":{"file_id":clip}}}),
    );
    assert_eq!(
        embeddings["input"]["input_audio"],
        json!({"data":crate::b64::encode(bytes),"format":"flac"})
    );
    let audio = prepare("/v1/audio/transcriptions", json!({"file_id":clip,"model":"a"}));
    let parts = media::multipart(audio.content_type.as_deref(), &audio.body).unwrap();
    assert_eq!(parts.len(), 2);
    assert_eq!(parts.iter().find(|p| p.name == "file").unwrap().data.as_ref(), bytes);
    let path = "/v1/audio/translations";
    let req = ApiRequest::new(
        "POST",
        path,
        Some("multipart/form-data; boundary=x"),
        format!("--x\r\nContent-Disposition: form-data; name=\"file_id\"\r\n\r\n{clip}\r\n--x--\r\n").into_bytes(),
    )
    .with_authorization("Bearer boot");
    let prepared = input::prepare(&api, &req, path).unwrap().request.unwrap();
    let parts = media::multipart(prepared.content_type.as_deref(), &prepared.body).unwrap();
    assert_eq!(parts.len(), 1);
    assert_eq!(parts[0].data.as_ref(), bytes);
    for v in [
        json!({"file_mode":"wrong"}),
        json!({"image":{"file_id":id,"url":data}}),
        json!({"file_id":"file-1"}),
    ] {
        call(&api, "POST", "/v1/ocr", "boot", v.to_string().as_bytes(), 400);
    }
    let user = api.add_key(None, KeyRole::User).unwrap();
    call(&api, "POST", "/v1/ocr", &user, json!({"file_id":id}).to_string().as_bytes(), 404);
}

#[test]
fn save_media_and_release_failed_batch() {
    let dir = TestDir::new("file-results");
    let api = server(&dir);
    let req =
        ApiRequest::new("GET", "/v1/videos/job/content?file_mode=reference&variant=audio", None, vec![]).with_authorization("Bearer boot");
    let who = owner(&api, &req).unwrap();
    let audio = json(
        infer(&api, &req, &req.path, false, |sub| {
            assert_eq!(sub.req.query, "variant=audio");
            Ok(Output::Full(ApiResponse::new(200, "audio/wav", b"hello".to_vec())))
        })
        .unwrap()
        .collect(),
    );
    assert_eq!(
        call(&api, "GET", audio["download_url"].as_str().unwrap(), "", b"", 200).body,
        b"hello"
    );
    let result = |path: &str, v: Value| Batch::new(&api, who).respond(path, b"{}", Output::Full(ApiResponse::json(200, &v)));
    let cases = [
        ("/v1/images/depth", json!({"png":"eA==","png16":"eA==","depth":"eA=="}), "/png16"),
        (
            "/v1/images/edits",
            json!({"data":[{"url":"data:image/png;base64,eA==","seed":2}]}),
            "/data/0",
        ),
        ("/v1/audio/speech", json!({"data":[{"audio":"eA==","format":"pcm"}]}), "/data/0"),
        ("/v1/audio/isolations", json!({"voice":"eA==","background":"eA=="}), "/voice"),
        (
            "/v1/chat/completions",
            json!({"choices":[{"message":{"audio":{"id":"reply","data":"eA=="}}}]}),
            "/choices/0/message/audio",
        ),
    ];
    for (path, body, pointer) in cases {
        let v = json(result(path, body).unwrap().collect());
        let item = v.pointer(pointer).unwrap();
        if path.contains("chat") {
            assert_eq!(item["id"], "reply");
        }
        if path.contains("edits") {
            assert_eq!(item["seed"], 2);
        }
        assert!(item["file_id"].is_string());
        assert!(!v.to_string().contains("eA=="));
        assert_eq!(call(&api, "GET", item["download_url"].as_str().unwrap(), "", b"", 200).body, b"x");
    }
    let before = api.files.entries().items.len();
    let err = result("/v1/images/generations", json!({"data":[{"b64_json":"eA=="},{"b64_json":"%"}]})).unwrap_err();
    assert_eq!(err.status, 502);
    assert_eq!(api.files.entries().items.len(), before);
    for _ in before..MAX_FILES - 1 {
        let mut e = Entry::new(who, "x", "image/png", None).unwrap();
        e.data = Some(Arc::new(vec![0]));
        create(&api, e).unwrap();
    }
    let err = result("/v1/images/generations", json!({"data":[{"b64_json":"eA=="},{"b64_json":"eA=="}]})).unwrap_err();
    assert_eq!(err.status, 507);
    assert_eq!(api.files.entries().items.len(), MAX_FILES - 1);
}

#[test]
fn background_documents_keep_subtitles_and_bound_large_results() {
    let dir = TestDir::new("file-document-worker");
    let api = server(&dir);
    let path = "/v1/audio/transcriptions";
    let req = ApiRequest::post_json(path, "{}").with_authorization("Bearer boot");
    let who = owner(&api, &req).unwrap();
    let chunks = |ty: &str, data: Vec<u8>| Output::Stream {
        content_type: ty.into(),
        producer: Box::new(move |sink| {
            for b in data.chunks(2033) {
                if !sink(b) {
                    break;
                }
            }
        }),
    };
    let run = |out, format| {
        Batch::new(&api, who)
            .respond_checked(path, &[], out, Some(format), |r, _| {
                assert!(r.body.len() <= jobs::MAX_RESULT);
                Ok(())
            })
            .map(|o| json(o.collect()))
    };
    let small = run(chunks("text/plain; charset=utf-8", b"WEBVTT\n".to_vec()), "vtt").unwrap();
    assert_eq!(small, json!({"text":"WEBVTT\n","response_format":"vtt"}));
    let batch = json!([{"text":"one"},{"text":"two"}]);
    assert_eq!(
        run(chunks("application/json", batch.to_string().into_bytes()), "json").unwrap(),
        batch
    );
    let empty = run(chunks("text/markdown", vec![]), "markdown").unwrap();
    assert_eq!(empty["text"], "");
    assert!(run(chunks("text/plain", vec![0xff]), "text").is_err());
    let long = vec![b'x'; jobs::MAX_RESULT + 1];
    let large = run(chunks("text/plain", long.clone()), "srt").unwrap();
    assert_eq!(large["filename"], "output.srt");
    assert_eq!(large["response_format"], "srt");
    assert_eq!(call(&api, "GET", large["download_url"].as_str().unwrap(), "", b"", 200).body, long);
    // The JSON envelope can put a highly escaped text response over the line.
    let escaped = run(chunks("text/plain", vec![b'\n'; jobs::MAX_RESULT / 2]), "text").unwrap();
    assert_eq!(escaped["filename"], "output.txt");
    let count = api.files.entries().items.len();
    let cancelled = Batch::new(&api, who).respond_checked(path, &[], chunks("text/plain", long), Some("srt"), |_, ids| {
        assert_eq!(ids.len(), 1);
        Err(crate::server::activity::cancelled_error())
    });
    assert!(cancelled.is_err());
    assert_eq!(api.files.entries().items.len(), count);
}

#[test]
fn image_reference_mode_survives_worker_transfer_framing() {
    let dir = TestDir::new("file-image-worker");
    let api = server(&dir);
    let run = |path: &str, out: Output| {
        let req = ApiRequest::post_json(path, r#"{"model":"paint","file_mode":"reference"}"#).with_authorization("Bearer boot");
        infer(&api, &req, path, false, |inference| {
            assert!(json_body(inference.req).unwrap().get("file_mode").is_none());
            Ok(out)
        })
        .map(Output::collect)
    };
    let chunks = |bytes: &'static [u8]| Output::Stream {
        content_type: "application/json; charset=utf-8".into(),
        producer: Box::new(move |sink| {
            for chunk in bytes.chunks(3) {
                if !sink(chunk) {
                    break;
                }
            }
        }),
    };
    let check = |item: &Value| {
        assert_eq!(item["seed"], 17);
        assert_eq!(item["node"], "worker");
        assert!(item.get("url").is_none() && item.get("b64_json").is_none());
        assert_eq!(call(&api, "GET", item["download_url"].as_str().unwrap(), "", b"", 200).body, b"xyz");
    };
    let path = "/v1/images/generations";
    let body = br#"{"data":[{"node":"worker","seed":17,"url":"data:image/png;base64,eHl6"}]}"#;
    check(&json(run(path, chunks(body)).unwrap())["data"][0]);
    assert_eq!(run(path, chunks(&body[..24])).unwrap_err().status, 502);
    let depth = json(run("/v1/images/depth", chunks(br#"{"png16":"eHl6"}"#)).unwrap());
    assert!(depth["png16"]["file_id"].is_string());
    let mask = json(run("/v1/images/segment", chunks(br#"{"instances":[{"mask":"eHl6"}]}"#)).unwrap());
    assert!(mask["instances"][0]["mask"]["file_id"].is_string());

    let event = concat!(
        "event: image_edit.completed\r\n",
        "data: {\"type\":\"image_edit.completed\",\"node\":\"worker\",\"seed\":17,\"b64_json\":\"eHl6\"}\r\n\r\n"
    );
    let buffered = Output::Full(ApiResponse::new(200, "text/event-stream", event.as_bytes().to_vec()));
    let res = run("/v1/images/edits", buffered).unwrap();
    let text = std::str::from_utf8(&res.body).unwrap();
    let data = text.lines().find_map(|l| l.strip_prefix("data: ")).unwrap();
    check(&serde_json::from_str(data).unwrap());

    let speech = concat!(
        "data: {\"type\":\"speech.audio.delta\",\"audio\":\"eHl6\"}\n\n",
        "data: {\"type\":\"speech.audio.done\"}\n\n"
    );
    let buffered = Output::Full(ApiResponse::new(200, "text/event-stream", speech.as_bytes().to_vec()));
    let speech = run("/v1/audio/speech", buffered).unwrap();
    let text = std::str::from_utf8(&speech.body).unwrap();
    assert!(text.contains("file_id") && !text.contains("delta"));
}

#[test]
fn fragmented_events_publish_complete_results() {
    let dir = TestDir::new("file-stream");
    let api = server(&dir);
    let req = ApiRequest::post_json("/v1/images/generations", "{}").with_authorization("Bearer boot");
    let who = owner(&api, &req).unwrap();
    let stream = |path: &str, data: &'static str| {
        let out = Output::Stream {
            content_type: "text/event-stream".into(),
            producer: Box::new(move |sink| {
                for b in data.as_bytes().chunks(3) {
                    if !sink(b) {
                        return;
                    }
                }
            }),
        };
        let res = Batch::new(&api, who).respond(path, b"{}", out).unwrap().collect();
        String::from_utf8(res.body).unwrap()
    };
    let images = stream(
        "/v1/images/generations",
        "event: image_generation.progress\r\ndata: {\"type\":\"image_generation.progress\",\"step\":2}\r\n\r\nevent: image_generation.completed\ndata: {\"type\":\"image_generation.completed\",\"seed\":7,\"b64_json\":\"eHl6\"}\n\n",
    );
    assert!(images.contains("image_generation.progress"));
    assert!(images.contains("\"seed\":7"));
    assert!(!images.contains("b64_json"));
    let audio = stream(
        "/v1/audio/speech",
        "data: {\"type\":\"speech.audio.delta\",\"audio\":\"eA==\"}\n\ndata: {\"type\":\"speech.audio.delta\",\"audio\":\"eXo=\"}\n\ndata: {\"type\":\"speech.audio.done\"}\n\n",
    );
    assert!(!audio.contains("delta"));
    let chat = stream(
        "/v1/chat/completions",
        "data: {\"choices\":[{\"delta\":{\"audio\":{\"data\":\"eHl6\"}}}]}\n\ndata: {\"choices\":[{\"delta\":{\"audio\":{\"id\":\"a\"}},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n",
    );
    assert!(chat.ends_with("[DONE]\n\n"));
    for (s, pointer) in [(images, ""), (audio, ""), (chat, "/choices/0/delta/audio")] {
        let v: Value = serde_json::from_str(
            s.lines()
                .find(|l| l.contains("download_url"))
                .unwrap()
                .strip_prefix("data: ")
                .unwrap(),
        )
        .unwrap();
        let item = v.pointer(pointer).unwrap();
        assert_eq!(call(&api, "GET", item["download_url"].as_str().unwrap(), "", b"", 200).body, b"xyz");
    }
}

#[cfg(feature = "media")]
#[test]
fn image_files_commit_one_stream_event_or_a_whole_json_batch() {
    let dir = TestDir::new("file-images");
    let model = dir.join("tiny");
    crate::sd::tiny::write_pipeline(&model).unwrap();
    let opts = ServerOptions::from_pairs(&format!(
        "keys_dir={}/keys;api_key=boot;threads=2;update_check=0;log=0;model=paint={},device=cpu",
        dir.path().display(),
        model.display()
    ))
    .unwrap();
    let api = Api::new(opts).unwrap();
    let user = api.add_key(None, KeyRole::User).unwrap();
    let path = "/v1/images/generations";
    let request = |mode: &str, stream: bool| {
        let body = json!({"model":"paint","prompt":"lake","seed":37,"size":"64x64","steps":2,"n":2,
            "file_mode":mode,"stream":stream,"response_format":"url"});
        ApiRequest::post_json(path, &body.to_string()).with_authorization(&format!("Bearer {user}"))
    };
    let inline = json(api.handle(&request("inline", false)).collect());
    let check = |item: &Value, i: usize| {
        assert!(item.get("url").is_none() && item.get("b64_json").is_none());
        for key in [
            "seed",
            "seed_str",
            "model",
            "n",
            "image_index",
            "steps",
            "sampler",
            "size",
            "node_id",
        ] {
            assert_eq!(item[key], inline["data"][i][key], "{key}");
        }
        let png = call(&api, "GET", item["download_url"].as_str().unwrap(), "", b"", 200);
        assert_eq!(png.content_type, "image/png");
        assert_eq!(item["bytes"], png.body.len());
        assert_eq!(
            format!("data:image/png;base64,{}", crate::b64::encode(&png.body)),
            inline["data"][i]["url"]
        );
        let content = format!("/v1/files/{}/content", item["file_id"].as_str().unwrap());
        call(&api, "GET", &content, "boot", b"", 404);
        assert_eq!(call(&api, "GET", &content, &user, b"", 200).body, png.body);
    };
    let saved = json(api.handle(&request("reference", false)).collect());
    for i in 0..2 {
        check(&saved["data"][i], i);
    }
    // A disconnected client never receives the second file. The first
    // remains usable, and the rejected event gives its slot back.
    let Output::Stream { producer, .. } = api.handle(&request("reference", true)) else {
        panic!("expected SSE")
    };
    let mut events = Vec::new();
    producer(&mut |frame| {
        let frame = std::str::from_utf8(frame).unwrap();
        if frame.starts_with("event: image_generation.completed") {
            let data = frame.lines().find_map(|l| l.strip_prefix("data: ")).unwrap();
            events.push(serde_json::from_str::<Value>(data).unwrap());
        }
        events.len() < 2
    });
    assert_eq!(events.len(), 2);
    assert_eq!(api.files.entries().items.len(), 3);
    assert_eq!(events[0]["background"], "opaque");
    check(&events[0], 0);
    call(&api, "GET", events[1]["download_url"].as_str().unwrap(), "", b"", 404);

    // Even a cancellation between encoding and completion must roll back.
    let req = request("reference", false);
    let cancelled = infer(&api, &req, path, false, |inference| {
        inference.files.as_mut().unwrap().png(vec![1])?;
        Err(crate::server::activity::cancelled_error())
    });
    assert!(cancelled.is_err());
    assert_eq!(api.files.entries().items.len(), 3);
    let who = owner(&api, &req).unwrap();
    for _ in 3..MAX_FILES - 1 {
        let mut e = Entry::new(who, "x", "image/png", None).unwrap();
        e.data = Some(Arc::new(vec![1]));
        create(&api, e).unwrap();
    }
    let out = api.handle(&req).collect();
    assert_eq!(out.status, 507);
    assert_eq!(json(out)["error"]["code"], "file_store_full");
    assert_eq!(api.files.entries().items.len(), MAX_FILES - 1);
}

#[cfg(feature = "media")]
#[test]
fn uploaded_sam_image_returns_downloadable_masks() {
    let dir = TestDir::new("file-sam");
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/sam3_tiny");
    let mut opts = ServerOptions::from_pairs(&format!(
        "keys_dir={}/keys;api_key=boot;threads=2;update_check=0;log=0",
        dir.path().display()
    ))
    .unwrap();
    opts.set("model", &format!("sam={}", path.display())).unwrap();
    let api = Api::new(opts).unwrap();
    let id = upload(&api, "image/png", &std::fs::read(path.join("input.png")).unwrap());
    let mut input = json!({"model":"sam","file_id":id,"prompt":"Red cat","threshold":0.25});
    let masks = |v: &Value| json(call(&api, "POST", "/v1/images/segment", "boot", v.to_string().as_bytes(), 200));
    let inline = masks(&input);
    input["file_mode"] = json!("reference");
    let files = masks(&input);
    assert_eq!(files["instances"].as_array().unwrap().len(), 2);
    let capture = api.callbacks.capture();
    input["callback_url"] = "https://hooks.example/segment".into();
    for format in ["json", "boxes"] {
        input["response_format"] = format.into();
        let queued = json(call(&api, "POST", "/v1/images/segment", "boot", input.to_string().as_bytes(), 202));
        let event = capture.next();
        let done = json(call(&api, "GET", queued["status_url"].as_str().unwrap(), "boot", b"", 200));
        assert_eq!(event["event"], "job.completed", "{done}");
        assert_eq!(done["endpoint"], "/v1/images/segment");
        assert_eq!(done["result"]["instances"].as_array().unwrap().len(), 2);
        let item = &done["result"]["instances"][0];
        if format == "boxes" {
            assert!(item.get("mask").is_none());
        } else {
            let signed = item["mask"]["download_url"].as_str().unwrap();
            let bytes = call(&api, "GET", signed, "", b"", 200).body;
            assert_eq!(crate::b64::encode(&bytes), inline["instances"][0]["mask"]);
        }
    }
    for i in 0..2 {
        let mask = &files["instances"][i]["mask"];
        let bytes = call(&api, "GET", mask["download_url"].as_str().unwrap(), "", b"", 200).body;
        assert_eq!(crate::b64::encode(&bytes), inline["instances"][i]["mask"]);
    }
}

#[cfg(feature = "media")]
#[test]
fn export_and_reuse_radial_depth_and_layered_meshes() {
    let dir = TestDir::new("file-world");
    let api = server(&dir);
    let (w, h) = (32, 16);
    let rgb = crate::depth_pro::tests::image(w, h);
    let image = upload(&api, "image/png", &crate::png::encode_rgb(w, h, &rgb));
    let d = 2.0_f32.to_le_bytes().repeat(w * h);
    let depth = upload(&api, "application/octet-stream", &d);
    let mut pixels = vec![0; w * h * 3];
    pixels[..w * h].fill(255);
    let sky = upload(&api, "image/png", &crate::png::encode_rgb(w, h, &pixels));
    let base = json!({"image":image,"depth_map":depth,"sky_mask":sky});
    let path = "/v1/images/world";
    let request = |format: &str| {
        let mut v = base.clone();
        v["file_mode"] = json!("reference");
        v["response_format"] = json!(format);
        let desc = json(call(&api, "POST", path, "boot", v.to_string().as_bytes(), 200));
        let bytes = call(&api, "GET", desc["download_url"].as_str().unwrap(), "", b"", 200).body;
        (desc, bytes)
    };
    let (data, glb) = request("glb");
    assert_eq!(data["filename"], "output.glb");
    assert!(glb.starts_with(b"glTF"));
    assert!(glb.windows(3).any(|b| b == b"sky"));
    assert_eq!(call(&api, "POST", path, "boot", base.to_string().as_bytes(), 200).body, glb);
    let (viewer, html) = request("viewer");
    assert_eq!(viewer["filename"], "output.html");
    assert!(String::from_utf8(html).unwrap().contains(&crate::b64::encode(&glb)));
    assert!(request("ply").1.starts_with(b"ply"));
    assert_eq!(request("f32").1, d);
    for field in [
        json!({"depth_map":"YQ=="}),
        json!({"mesh_stride":0}),
        json!({"backdrop":1}),
        json!({"max_depth_jump":-1}),
        json!({"image":depth}),
        json!({"response_format":23}),
    ] {
        let mut v = base.clone();
        v.as_object_mut().unwrap().extend(field.as_object().unwrap().clone());
        call(&api, "POST", path, "boot", v.to_string().as_bytes(), 400);
    }
}

#[cfg(feature = "media")]
#[test]
fn depth_model_projects_twelve_views_for_panorama() {
    let (dir, fdir) = crate::depth_pro::tests::tiny("world");
    let mut opts = ServerOptions::from_pairs("keys_dir=none;api_key=boot;update_check=0;threads=2;log=0").unwrap();
    opts.set("model", &format!("range={},focal={},device=cpu", dir.display(), fdir.display()))
        .unwrap();
    let api = Api::new(opts).unwrap();
    let (w, h) = (40, 20);
    let image = upload(
        &api,
        "image/png",
        &crate::png::encode_rgb(w, h, &crate::depth_pro::tests::image(w, h)),
    );
    let body = json!({"model":"range","image":image,"response_format":"f32","file_mode":"reference"});
    let path = "/v1/images/world";
    let desc = json(call(&api, "POST", path, "boot", body.to_string().as_bytes(), 200));
    assert_eq!(desc["filename"], "output.f32");
    let map = call(&api, "GET", desc["download_url"].as_str().unwrap(), "", b"", 200).body;
    assert_eq!(map.len(), w * h * 4);
    assert!(
        map.as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .all(|f| f.is_finite() && f > 0.)
    );
    let reuse = json!({"image":image,"depth_map":desc["file_id"],"max_depth_jump":0});
    assert!(
        call(&api, "POST", path, "boot", reuse.to_string().as_bytes(), 200)
            .body
            .starts_with(b"glTF")
    );
    drop(api);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
#[cfg(feature = "media")]
fn background_image_jobs_keep_owner_cancel_and_commit_batches() {
    let dir = TestDir::new("image-async");
    let model = dir.join("tiny");
    crate::sd::tiny::write_pipeline(&model).unwrap();
    let opts = ServerOptions::from_pairs(&format!(
        "keys_dir={}/keys;api_key=boot;threads=2;update_check=0;log=0;model=paint={},device=cpu",
        dir.path().display(),
        model.display()
    ))
    .unwrap();
    let api = Api::new(opts).unwrap();
    let user = api.add_key(None, KeyRole::User).unwrap();
    let notifications = api.callbacks.capture();
    let submit = |body: &Value, status| {
        json(call(
            &api,
            "POST",
            "/v1/images/generations",
            &user,
            body.to_string().as_bytes(),
            status,
        ))
    };
    let read = |url: &str| json(call(&api, "GET", url, &user, &[], 200));
    let mut body = json!({"model":"paint","prompt":"lake","seed":37,"size":"64x64","steps":2,"n":2});
    let inline = submit(&body, 200);
    body["callback_url"] = "https://events.example/hook".into();
    body["callback_secret"] = "0123456789abcdef".into();
    for (k, v) in [
        ("async", json!(false)),
        ("stream", json!(true)),
        ("file_mode", json!("inline")),
        ("callback_url", json!("http://example.com")),
    ] {
        let mut bad = body.clone();
        bad[k] = v;
        submit(&bad, 400);
    }
    let lease = api.models.acquire("paint", crate::server::registry::Kind::Image).unwrap();
    let queued = submit(&body, 202);
    assert_eq!(queued["status"], "queued");
    assert_eq!(queued["callback_status"], "pending");
    assert_eq!(read("/v1/jobs?callback_status=pending")["last_id"], queued["id"]);
    assert!(queued.get("completed_at").is_none());
    let first_id = queued["id"].clone();
    let path = queued["status_url"].as_str().unwrap();
    let cancel = format!("{path}/cancel");
    call(&api, "DELETE", path, &user, &[], 409);
    call(&api, "GET", path, "boot", &[], 404);
    call(&api, "POST", &cancel, "boot", &[], 404);
    call(&api, "DELETE", path, "boot", &[], 404);
    call(&api, "POST", &cancel, &user, &[], 200);
    drop(lease);
    let event = notifications.next();
    assert_eq!(event["event"], "job.cancelled");
    assert_eq!(event["id"], queued["id"]);
    assert_eq!(read(path)["status"], "cancelled");
    assert!(api.files.entries().items.is_empty());
    let queued = submit(&body, 202);
    let path = queued["status_url"].as_str().unwrap();
    let event = notifications.next();
    assert_eq!(event["event"], "job.completed", "{}", read(path));
    assert_eq!(event["status_url"], path);
    assert!(event.get("result").is_none() && event.get("content_url").is_none());
    let finished = read(path);
    assert_eq!(finished["status"], "completed");
    assert_eq!(finished["callback_status"], "delivered");
    for v in [&event, &finished, &queued] {
        let s = v.to_string();
        for text in ["0123456789abcdef", "events.example", "lake", "b64_json"] {
            assert!(!s.contains(text));
        }
    }
    let latest = read("/v1/jobs?limit=1");
    assert_eq!(latest["has_more"], true);
    assert_eq!(latest["data"][0]["id"], queued["id"]);
    assert_eq!(latest["last_id"], queued["id"]);
    assert!(finished["elapsed_ms"].is_u64() && finished["completed_at"].is_u64());
    assert_eq!(latest["data"][0]["elapsed_ms"], finished["elapsed_ms"]);
    let cursor = format!(
        "/v1/jobs?after={}&model=paint&callback_status=delivered",
        latest["last_id"].as_str().unwrap()
    );
    let older = read(&cursor);
    assert_eq!(older["has_more"], false);
    assert_eq!(older["last_id"], first_id);
    assert_eq!(older["data"][0]["status"], "cancelled");
    call(&api, "GET", &cursor, "boot", &[], 404);
    assert_eq!(read("/v1/jobs?model=Paint")["data"], json!([]));
    assert_eq!(read("/v1/jobs?callback_status=failed")["data"], json!([]));
    assert!(latest["data"][0].get("result").is_none());
    assert_eq!(read("/v1/jobs?status=cancelled")["data"].as_array().unwrap().len(), 1);
    assert_eq!(read("/v1/jobs?endpoint=%2Fv1%2Fimages%2Fedits")["data"], json!([]));
    for arg in ["limit=0", "limit=100", "status=bogus", "endpoint=bad", "callback_status=completed"] {
        call(&api, "GET", &format!("/v1/jobs?{arg}"), &user, &[], 400);
    }
    let items = &finished["result"]["data"];
    assert_eq!(items.as_array().unwrap().len(), 2);
    for i in 0..2 {
        let png = call(&api, "GET", items[i]["download_url"].as_str().unwrap(), "", &[], 200);
        assert_eq!(crate::b64::encode(&png.body), inline["data"][i]["b64_json"]);
    }
    let file = format!("/v1/files/{}", items[0]["file_id"].as_str().unwrap());
    call(&api, "DELETE", &file, &user, &[], 200);
    assert_eq!(read(path)["result"]["data"][0]["status"], "unavailable");
    assert!(read(path)["result"]["data"][0].get("download_url").is_none());
    call(&api, "DELETE", path, &user, &[], 200);
    call(&api, "GET", path, &user, &[], 404);
    call(&api, "GET", items[1]["download_url"].as_str().unwrap(), "", &[], 200);
    body["steps"] = (-1).into();
    let failed = submit(&body, 202);
    assert_eq!(notifications.next()["event"], "job.failed");
    let result = read(failed["status_url"].as_str().unwrap());
    assert!(result["error"]["message"].is_string());
    assert!(notifications.empty());
}
