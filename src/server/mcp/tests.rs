//! Exercise the public request path. A handshake and an earlier tools/list must
//! never give a later call any authority.
use super::*;
use crate::server::ServerOptions;
use crate::testdir::TestDir;

fn server(dir: &TestDir, options: &str) -> Arc<Api> {
    let opts = ServerOptions::from_pairs(&format!(
        "listen=0.0.0.0:1;web=0;learn_dir=none;update_check=0;log=0;cache_dir={0}/cache;keys_dir={0}/keys;{options}",
        dir.path().display()
    ))
    .unwrap();
    Api::new(opts).unwrap()
}

fn request(method: &str, params: Value, key: &str) -> ApiRequest {
    let mut req = ApiRequest::new(
        "POST",
        "/mcp",
        Some("application/json; charset=UTF-8"),
        json!({"jsonrpc":"2.0","id":"abc","method":method,"params":params})
            .to_string()
            .into_bytes(),
    );
    if !key.is_empty() {
        req.authorization = Some(format!("Bearer {key}"));
    }
    req
}

fn send(api: &Arc<Api>, r: &ApiRequest, status: u16) -> Value {
    let response = api.handle(r).collect();
    let v: Value = serde_json::from_slice(&response.body).unwrap_or_default();
    assert_eq!(response.status, status, "{v}");
    v
}

fn rpc(api: &Arc<Api>, method: &str, params: Value, key: &str) -> Value {
    let v = send(api, &request(method, params, key), 200);
    assert_eq!(v["id"], "abc");
    v
}

#[test]
fn streamable_http_without_gui() {
    let dir = TestDir::new("mcp-http");
    let api = server(&dir, "api_key=boot");
    let mut req = request("initialize", json!({"protocolVersion":"2025-06-18","capabilities":{}}), "boot");
    let r = send(&api, &req, 200);
    assert_eq!(r["result"]["protocolVersion"], "2025-06-18");
    assert!(r["result"]["capabilities"]["tools"].is_object());
    req.path = "/v1/mcp".into();
    req.body = br#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#.to_vec();
    let note = api.handle(&req).collect();
    assert!(note.status == 202 && note.body.is_empty());
    req.body = br#"{"jsonrpc":"2.0","method":"tools/call","params":{"name":"oxinfer_model_unload"}}"#.to_vec();
    assert_eq!(send(&api, &req, 400)["error"]["code"], -32600);
    req.body = b"{".to_vec();
    assert_eq!(send(&api, &req, 400)["error"]["code"], -32700);
    req.method = "GET".into();
    send(&api, &req, 405);
    req = request("ping", json!({}), "boot");
    req.host = Some("localhost:2712".into());
    req.origin = Some("https://unrelated.test".into());
    send(&api, &req, 403);
    req.origin = Some("http://localhost:2712".into());
    send(&api, &req, 200);
    req.content_type = Some("text/plain".into());
    send(&api, &req, 415);
    let guide = rpc(&api, "resources/read", json!({"uri":GUIDE}), "boot");
    assert!(
        guide["result"]["contents"][0]["text"]
            .as_str()
            .unwrap()
            .contains("oxinfer_download_plan")
    );
    let bad = rpc(
        &api,
        "tools/call",
        json!({"name":"oxinfer_models","arguments":{"limit":1000}}),
        "boot",
    );
    assert_eq!(bad["result"]["isError"], true);
    assert_eq!(rpc(&api, "other", json!({}), "boot")["error"]["code"], -32601);
}

#[test]
fn discover_and_modern_metadata() {
    let dir = TestDir::new("mcp-modern");
    let api = server(&dir, "web=1");
    let meta = json!({(VERSION):MODERN,"io.modelcontextprotocol/clientCapabilities":{},"io.modelcontextprotocol/clientInfo":{"name":"test","version":"1"}});
    let mut r = request("server/discover", json!({"_meta":meta}), "");
    r.mcp_method = Some("server/discover".into());
    r.mcp_version = Some(MODERN.into());
    let discover = send(&api, &r, 200);
    assert_eq!(discover["result"]["supportedVersions"][0], MODERN);
    assert_eq!(discover["result"]["_meta"]["io.modelcontextprotocol/serverInfo"]["name"], "oxinfer");
    for method in [
        "server/discover",
        "tools/list",
        "resources/list",
        "resources/templates/list",
        "resources/read",
    ] {
        let mut params = json!({"_meta":meta});
        if method == "resources/read" {
            params["uri"] = json!(GUIDE);
        }
        let mut r = request(method, params, "");
        r.mcp_method = Some(method.into());
        r.mcp_version = Some(MODERN.into());
        r.mcp_name = (method == "resources/read").then(|| GUIDE.into());
        let v = send(&api, &r, 200);
        assert_eq!(v["result"]["cacheScope"], "private", "{method}");
        assert_eq!(v["result"]["ttlMs"], 0, "{method}");
    }
    r.mcp_version = Some("bad".into());
    assert_eq!(send(&api, &r, 400)["error"]["code"], -32022);
    let mut r = request("tools/call", json!({"_meta":meta,"name":"oxinfer_system"}), "");
    r.mcp_method = Some("tools/call".into());
    r.mcp_version = Some(MODERN.into());
    r.mcp_name = Some("different".into());
    assert_eq!(send(&api, &r, 400)["error"]["code"], -32020);
    r.mcp_name = Some(format!("=?base64?{}?=", crate::b64::encode(b"oxinfer_system")));
    let v = send(&api, &r, 200);
    assert_eq!(v["result"]["resultType"], "complete");
    assert_eq!(v["result"]["structuredContent"]["role"], "anonymous");
    assert_eq!(v["result"]["structuredContent"]["temporary_files"]["enabled"], false);
    assert!(v["result"]["structuredContent"].get("machine").is_none());
}

#[test]
fn cached_components_explain_their_parent_and_stay_out_of_inference() {
    let dir = TestDir::new("mcp-cache-components");
    for repo in [
        crate::tts::DEFAULT_SNAC,
        crate::depth_pro::FOCAL_REPO,
        crate::longcat_avatar::BASE_REPO,
        "org/chat",
    ] {
        let folder = dir.join("cache").join(repo.replace('/', "--"));
        std::fs::create_dir_all(&folder).unwrap();
        std::fs::write(folder.join("config.json"), b"{}").unwrap();
        std::fs::write(folder.join("model.safetensors"), b"data").unwrap();
    }
    let api = server(&dir, "api_key=boot");
    let call = |name: &str, args: Value| {
        let res = rpc(&api, "tools/call", json!({"name":name, "arguments":args}), "boot");
        assert!(res.get("error").is_none(), "{res}");
        res["result"]["structuredContent"].clone()
    };
    let page = call("oxinfer_cache_list", json!({"component":true,"limit":2}));
    assert_eq!(page["total"], 3, "{page}");
    assert_eq!(page["next_offset"], 2);
    assert!(!page.to_string().contains("mcp-cache-components"));
    for row in page["models"].as_array().unwrap() {
        assert_eq!(row["usable"], false);
        assert!(row["kind"].is_null());
        assert!(row["component"]["parent"].is_string());
        assert_eq!(row["checkpoints"], json!([]));
    }
    let video = call("oxinfer_cache_list", json!({"query":"VIDEO"}));
    assert_eq!(video["total"], 1, "{video}");
    assert_eq!(video["models"][0]["component"]["parent"], crate::longcat_avatar::AVATAR_REPO);
    assert_eq!(call("oxinfer_cache_list", json!({"query":"orpheus"}))["total"], 1);
    assert_eq!(
        call("oxinfer_cache_list", json!({"model":crate::depth_pro::FOCAL_REPO}))["models"][0]["bytes"],
        6
    );
    let other = call("oxinfer_cache_list", json!({"component":false}));
    assert_eq!(other["total"], 1);
    assert_eq!(other["models"][0]["checkpoints"][0]["model"], "org/chat");
    let models = call("oxinfer_models", json!({"cached":true}));
    assert_eq!(models["total"], 1, "{models}");
    assert_eq!(models["models"][0]["id"], "org/chat");
    let load = call(
        "oxinfer_model_load",
        json!({"model":crate::tts::DEFAULT_SNAC, "id":"voice", "member":"self"}),
    );
    assert_eq!(load["http_status"], 400, "{load}");
    assert!(load["error"]["message"].as_str().unwrap().contains("orpheus"));
}

#[test]
fn local_cache_counters_without_gui() {
    let dir = TestDir::new("mcp-cache");
    let root = dir.path();
    let pc = root.join("private-cache");
    let path = root.join("private-weights");
    std::fs::create_dir_all(&pc).unwrap();
    crate::qwen::tiny::write_qwen3_moe(&path).unwrap();
    let api = server(
        &dir,
        &format!(
            "api_key=boot;prompt_cache={};model=z={},device=cpu,stream=on,resident_mb=0,expert_cache_mb=1,lookup=0,mtp=0,prompt_cache=none;model=a={},device=cpu",
            pc.display(),
            path.display(),
            path.display()
        ),
    );
    let read = |args: Value| {
        let res = rpc(&api, "tools/call", json!({"name":"oxinfer_cache_status","arguments":args}), "boot");
        assert_ne!(res["result"]["isError"], true, "{res}");
        res["result"]["structuredContent"].clone()
    };
    let first = read(json!({"limit":1}));
    assert_eq!(first["scope"], "local");
    assert_eq!(first["total"], 2);
    assert_eq!(first["next_offset"], 1);
    assert_eq!(first["models"][0]["id"], "a");
    assert!(first["models"][0]["matching_snapshots"].is_null());
    assert_eq!(read(json!({"loaded":true}))["total"], 0);
    let mut req = ApiRequest::post_json(
        "/v1/completions",
        r#"{"model":"z","prompt":"secret prompt","temperature":0,"max_tokens":3}"#,
    );
    req.authorization = Some("Bearer boot".into());
    let response = api.handle(&req).collect();
    assert_eq!(response.status, 200, "{}", String::from_utf8_lossy(&response.body));
    let live = read(json!({"loaded":true,"include_disk":false}));
    assert!(live.get("disk").is_none());
    assert_eq!(live["total"], 1);
    let row = &live["models"][0];
    assert_eq!(row["id"], "z");
    assert_eq!(row["device"], "cpu");
    assert!(row["loaded_at"].is_u64());
    assert!(row["checkpoint_bytes"].as_u64().unwrap() > 0);
    assert_eq!(row["prompt_usage"]["inputs"], 1);
    assert_eq!(row["prompt_usage"]["cached_tokens"], 0);
    assert!(row["stream"]["parts"].as_u64().unwrap() > 0);
    assert!(row["batching"]["prompt_batches"].is_u64());
    assert!(row.get("matching_snapshots").is_none());

    let fp = api
        .models
        .status()
        .into_iter()
        .find(|m| m.spec.id == "z")
        .unwrap()
        .fingerprint
        .unwrap();
    let write = |file: &str, model: &str| {
        let f = std::fs::File::create(pc.join(file)).unwrap();
        let mut w = crate::snapshot::SnapWriter::new(f).unwrap();
        w.u32s("tokens", &[1, 2]).unwrap();
        w.finish(json!({"model":model,"tokens":2})).unwrap();
    };
    write("one.oxsnap", &fp);
    write("two.oxsnap", &fp);
    write("other.oxsnap", "private-fingerprint");
    #[cfg(unix)]
    std::os::unix::fs::symlink(pc.join("one.oxsnap"), pc.join("ignore.oxsnap")).unwrap();
    let report = read(json!({"offset":1}));
    let snapshots = &report["models"][0]["matching_snapshots"];
    assert_eq!(report["disk"]["entries"], 3);
    assert_eq!(snapshots["entries"], 2);
    assert_eq!(snapshots["tokens"], 4);
    for secret in ["private-", "secret prompt", fp.as_str()] {
        assert!(!report.to_string().contains(secret));
    }
    let mut get = ApiRequest::new("GET", "/v1/caches", None, Vec::new());
    get.authorization = req.authorization.clone();
    let http = send(&api, &get, 200);
    assert_eq!(http["models"][1], report["models"][0]);
    assert_eq!(http["disk"], report["disk"]);
    let free = rpc(
        &api,
        "tools/call",
        json!({"name":"oxinfer_free_expert_cache","arguments":{"model":"z"}}),
        "boot",
    );
    assert!(free["result"]["structuredContent"]["bytes"].is_u64(), "{free}");
    assert!(api.unload("z").unwrap());
    std::fs::remove_file(pc.join("one.oxsnap")).unwrap();
    let last = read(json!({"model":"z"}));
    assert_eq!(last["total"], 1);
    assert_eq!(last["disk"]["entries"], 2);
    assert_eq!(last["models"][0]["matching_snapshots"]["entries"], 1);
    assert!(last["models"][0]["stream"].is_null());
    assert!(last["models"][0]["prompt_usage"].is_null());
    assert!(last["models"][0]["checkpoint_bytes"].is_null());
    let clear = |args: &str, expected| {
        let mut r = ApiRequest::post_json("/v1/caches/prompts/clear", args);
        r.authorization = req.authorization.clone();
        send(&api, &r, expected)
    };
    for bad in [
        "{}",
        r#"{"all":false}"#,
        r#"{"model":""}"#,
        r#"{"model":"z","all":true}"#,
        r#"{"all":true,"all":true}"#,
        r#"{"models":"z"}"#,
    ] {
        clear(bad, 400);
    }
    clear(r#"{"model":"unknown"}"#, 404);
    assert_eq!(read(json!({}))["disk"]["entries"], 2);
    let cleared = rpc(
        &api,
        "tools/call",
        json!({"name":"oxinfer_clear_prompt_cache","arguments":{"model":"z"}}),
        "boot",
    );
    assert_eq!(cleared["result"]["structuredContent"]["entries"], 1, "{cleared}");
    assert!(pc.join("other.oxsnap").is_file());
    assert!(!pc.join("two.oxsnap").exists());
    assert_eq!(clear(r#"{"all":true}"#, 200)["entries"], 1);
}

#[test]
fn count_responses_continuation_with_the_callers_history() {
    let dir = TestDir::new("mcp-previous");
    let path = dir.path().join("model");
    crate::glimmer::tiny::write_engine_model(&path).unwrap();
    let api = server(
        &dir,
        &format!("api_key=one;response_store_mb=2;model=g={},device=cpu", path.display()),
    );
    let mut key_req = ApiRequest::post_json("/v1/keys", r#"{"name":"other","role":"user"}"#);
    key_req.authorization = Some("Bearer one".into());
    let other = send(&api, &key_req, 200);
    let call = |key: &str, name: &str, args: Value| rpc(&api, "tools/call", json!({"name":name,"arguments":args}), key)["result"].clone();
    let first = call(
        "one",
        "oxinfer_responses",
        json!({"model":"g","input":"Hello","store":true,"max_output_tokens":4,"temperature":0}),
    );
    let id = &first["structuredContent"]["id"];
    assert!(id.is_string(), "{first}");
    let mut next = json!({"model":"g","input":"Then what?","previous_response_id":id,"pan_and_scan":true,"max_soft_tokens":512});
    assert_eq!(
        call(other["key"].as_str().unwrap(), "oxinfer_count_tokens", next.clone())["isError"],
        true
    );
    let count = call("one", "oxinfer_count_tokens", next.clone());
    assert!(count["structuredContent"]["input_tokens"].is_number(), "{count}");
    next["max_output_tokens"] = 4.into();
    let reply = call("one", "oxinfer_responses", next);
    assert_eq!(
        count["structuredContent"]["input_tokens"], reply["structuredContent"]["usage"]["input_tokens"],
        "{reply}"
    );
}

#[test]
fn permissions_and_inference_follow_the_api() {
    let dir = TestDir::new("mcp-api");
    let path = dir.path().join("model");
    crate::inkling::tiny::write_tiny(&path, 5).unwrap();
    let api = server(
        &dir,
        &format!("api_key=boot;model=m={},device=cpu,max_context=1024", path.display()),
    );
    let mut key_req = ApiRequest::new(
        "POST",
        "/v1/keys",
        Some("application/json"),
        br#"{"name":"alice","role":"user"}"#.to_vec(),
    );
    key_req.authorization = Some("Bearer boot".into());
    let key = send(&api, &key_req, 200);
    let user = key["key"].as_str().unwrap();
    for key in ["", "invalid"] {
        send(&api, &request("tools/list", json!({}), key), 401);
    }
    for (method, path) in [
        ("GET", "/v1/caches"),
        ("POST", "/v1/caches/prompts/clear"),
        ("POST", "/v1/caches/experts/free"),
    ] {
        let mut r = ApiRequest::post_json(path, r#"{"all":true}"#).with_authorization(&format!("Bearer {user}"));
        r.method = method.into();
        send(&api, &r, 403);
    }
    let tools = |key: &str| {
        let v = rpc(&api, "tools/list", json!({}), key);
        let mut names = std::collections::HashSet::new();
        for t in v["result"]["tools"].as_array().unwrap() {
            let schema = &t["inputSchema"];
            assert_eq!(schema["type"], "object");
            for field in schema["required"].as_array().unwrap() {
                assert!(schema["properties"].get(field.as_str().unwrap()).is_some(), "{t}");
            }
            assert!(names.insert(t["name"].as_str().unwrap().to_owned()));
        }
        names
    };
    let admin = tools("boot");
    let restricted = tools(user);
    for name in [
        "oxinfer_chat",
        "oxinfer_generate_image",
        "oxinfer_transcribe",
        "oxinfer_models",
        "oxinfer_catalog",
    ] {
        assert!(restricted.contains(name));
    }
    for name in [
        "oxinfer_model_load",
        "oxinfer_download_start",
        "oxinfer_clear_prompt_cache",
        "oxinfer_free_expert_cache",
        "oxinfer_cache_status",
        "oxinfer_cache_list",
        #[cfg(feature = "hf")]
        "oxinfer_cache_verify",
        #[cfg(feature = "hf")]
        "oxinfer_gguf_variants",
    ] {
        assert!(admin.contains(name) && !restricted.contains(name));
        assert_eq!(rpc(&api, "tools/call", json!({"name":name}), user)["error"]["code"], -32602);
    }
    let call = |name: &str, args: Value| rpc(&api, "tools/call", json!({"name":name,"arguments":args}), user)["result"].clone();
    let cat = call(
        "oxinfer_catalog",
        json!({"family":"Qwen4-35B-A3B","query":"obliteratus","moe":true,
        "capabilities":["text","tools"],"servable":true,"max_download_gb":48}),
    );
    let data = &cat["structuredContent"];
    assert_eq!(data["total"], 1, "{cat}");
    let row = &data["models"][0];
    assert_eq!(row["model"], "OBLITERATUS/Qwen4-35B-A3B-OBLITERATED:Q4_K_M");
    for key in ["cached", "variants", "cache_bytes", "disk_short_gb", "fits", "repository_bytes"] {
        assert!(row.get(key).is_none(), "{key}");
    }
    let public = call("oxinfer_system", json!({}));
    assert_eq!(public["structuredContent"]["catalog"], true);
    assert_eq!(public["structuredContent"]["catalog_hardware"], false);
    for args in [
        json!({"fits":true}),
        json!({"min_decode_tok_s":1}),
        json!({"max_memory_gb":16}),
        json!({"family_pick":false}),
        json!({"action":"oxinfer_model_load"}),
        json!({"cached":false}),
        json!({"runs_on":"cpu"}),
        json!({"capabilities":["typo"]}),
    ] {
        assert_eq!(call("oxinfer_catalog", args)["isError"], true);
    }
    let mut cat_req = ApiRequest::new("GET", "/v1/catalog", None, vec![]);
    cat_req.query = "family=Qwen4-35B-A3B&query=obliteratus&capabilities=text%2Ctools&servable=true&moe=true&max_download_gb=48".into();
    send(&api, &cat_req, 401);
    cat_req.authorization = Some(format!("Bearer {user}"));
    assert_eq!(send(&api, &cat_req, 200), *data);
    for q in [
        "cached=true",
        "min_decode_tok_s=0",
        "max_memory_gb=16",
        "family_pick=true",
        "action=unknown",
        "fits=true",
        "limit=-1",
        "moe=yes",
        "model=a&model=b",
        "capabilities=text,unknown",
        "unknown=true",
    ] {
        cat_req.query = q.into();
        send(&api, &cat_req, 400);
    }
    cat_req.authorization = Some("Bearer boot".into());
    cat_req.query = "query=obliteratus&cached=false&limit=1".into();
    assert!(send(&api, &cat_req, 200)["models"][0]["variants"].is_array());
    assert_eq!(call("oxinfer_models", json!({"member":" "}))["isError"], true);
    let models = call("oxinfer_models", json!({"model":"m","action":"oxinfer_chat"}));
    assert_eq!(models["structuredContent"]["models"][0]["id"], "m", "{models}");
    assert!(!models.to_string().contains(&path.display().to_string()));
    let find = |n| {
        call(
            "oxinfer_models",
            json!({"model":"m","capability":"text","min_context":n,"sort":"availability"}),
        )
    };
    assert_eq!(find(1)["structuredContent"]["total"], 0);
    assert_eq!(call("oxinfer_models", json!({"capabilities":["tools","other"]}))["isError"], true);
    let chat = call("oxinfer_chat", json!({"model":"m","prompt":"Hi","max_tokens":2,"temperature":0}));
    assert!(chat["structuredContent"]["choices"][0]["message"].is_object(), "{chat}");
    let counters = rpc(
        &api,
        "tools/call",
        json!({"name":"oxinfer_cache_status","arguments":{"include_disk":false}}),
        "boot",
    );
    let usage = &counters["result"]["structuredContent"]["models"][0]["prompt_usage"];
    assert_eq!(usage["inputs"], 1);
    assert_eq!(usage["tokens"], chat["structuredContent"]["usage"]["prompt_tokens"]);
    let served = find(1024);
    let m = &served["structuredContent"]["models"][0];
    assert_eq!(m["context_length"], 1024, "{served}");
    let caps = m["capabilities"].as_array().unwrap();
    assert!(caps.contains(&json!("text")));
    assert_eq!(api.models_local_json()[0]["capabilities"], m["capabilities"]);
    let round_trip = call("oxinfer_models", json!({"model":"m","capabilities":caps}));
    assert_eq!(round_trip["structuredContent"]["total"], 1, "{round_trip}");
    assert!(m.get("local").is_none());
    assert!(!served.to_string().contains(&path.display().to_string()));
    assert_eq!(find(1025)["structuredContent"]["total"], 0);
    let denied = call("oxinfer_chat", json!({"model":"org/uncached","prompt":"Hi"}));
    assert_eq!(denied["isError"], true, "{denied}");
    key_req.path = "/v1/keys/revoke".into();
    key_req.body = br#"{"key":"alice"}"#.to_vec();
    send(&api, &key_req, 200);
    send(&api, &request("tools/list", json!({}), user), 401);
}

#[test]
fn cached_sdxl_and_edit_only_pipelines_advertise_their_operations() {
    let dir = TestDir::new("mcp-cached-images");
    let cache = dir.join("cache");
    // The Diffusers layout of frankjoshua/albedobaseXL_v13, without a registry entry.
    let sdxl = "frankjoshua/albedobaseXL_v13";
    crate::sd::tiny::write_xl_pipeline(&cache.join(sdxl.replace('/', "--"))).unwrap();
    for (id, class, channels) in [
        ("mask", "StableDiffusionPipeline", 9),
        ("instruction", "StableDiffusionInstructPix2PixPipeline", 8),
        ("unknown", "UnknownPipeline", 4),
    ] {
        let model = cache.join(format!("other--{id}"));
        std::fs::create_dir_all(model.join("unet")).unwrap();
        std::fs::write(model.join("model_index.json"), json!({"_class_name":class}).to_string()).unwrap();
        std::fs::write(model.join("unet/config.json"), json!({"in_channels":channels}).to_string()).unwrap();
    }
    let api = server(&dir, "api_key=boot;auto_models=1");
    let user = api.add_key(None, crate::server::KeyRole::User).unwrap();
    for key in ["boot", user.as_str()] {
        let query = |args: Value| {
            let result = rpc(&api, "tools/call", json!({"name":"oxinfer_models","arguments":args}), key);
            result["result"]["structuredContent"].clone()
        };
        let page =
            query(json!({"cached":true,"action":"oxinfer_generate_image","capabilities":["text-to-image","image-to-image","inpainting"]}));
        assert_eq!(page["total"], 1, "{page}");
        assert_eq!(page["models"][0]["id"], sdxl);
        assert_eq!(query(json!({"capability":"size-conditioning"}))["models"][0]["id"], sdxl);
        assert_eq!(page["models"][0]["listed"], false);
        assert_eq!(
            page["models"][0]["actions"],
            json!(["oxinfer_generate_image", "oxinfer_edit_image"])
        );
        assert_eq!(query(json!({"action":"oxinfer_generate_image"}))["total"], 1);
        assert_eq!(query(json!({"action":"oxinfer_edit_image"}))["total"], 3);
        assert_eq!(query(json!({"capability":"inpainting"}))["total"], 2);
        assert_eq!(query(json!({"capability":"image-edit"}))["models"][0]["id"], "other/instruction");
        assert_eq!(query(json!({"model":"other/unknown"}))["models"][0]["actions"], json!([]));
    }
    assert!(api.models().is_empty());
}

#[test]
fn local_image_actions_follow_the_pipeline_even_before_loading() {
    let dir = TestDir::new("mcp-local-images");
    let mut options = String::from("api_key=boot");
    for (id, class, extra) in [
        ("alias", "QwenImage21Pipeline", ""),
        ("control", "QwenImagePipeline", ",controlnet=example"),
        ("layers", "QwenImageLayeredPipeline", ""),
        ("paint", "StableDiffusionPipeline", ""),
        ("plain", "FluxPipeline", ",vae_encoder=0"),
    ] {
        let path = dir.join(id);
        std::fs::create_dir_all(&path).unwrap();
        std::fs::write(path.join("model_index.json"), json!({"_class_name":class}).to_string()).unwrap();
        options.push_str(&format!(";model={id}={}{extra}", path.display()));
    }
    let api = server(&dir, &options);
    let ids = |action: &str| {
        let args = json!({"name":"oxinfer_models","arguments":{"action":action,"loaded":false}});
        let result = rpc(&api, "tools/call", args, "boot");
        let models = result["result"]["structuredContent"]["models"].as_array().unwrap();
        models.iter().map(|m| m["id"].as_str().unwrap().to_owned()).collect::<Vec<_>>()
    };
    assert_eq!(ids("oxinfer_generate_image"), ["alias", "control", "paint", "plain"]);
    assert_eq!(ids("oxinfer_edit_image"), ["alias", "control", "layers", "paint"]);
    let args = json!({"name":"oxinfer_models","arguments":{"capability":"control"}});
    let controls = rpc(&api, "tools/call", args, "boot");
    assert_eq!(controls["result"]["structuredContent"]["total"], 1);
    assert_eq!(controls["result"]["structuredContent"]["models"][0]["control_type"], "controlnet");
    let args = json!({"name":"oxinfer_models","arguments":{"capabilities":["text-to-image","image-edit"],"loaded":false}});
    let page = rpc(&api, "tools/call", args, "boot");
    let filtered = &page["result"]["structuredContent"];
    assert_eq!(filtered["total"], 1, "{page}");
    assert_eq!(filtered["models"][0]["id"], "alias");
    let list = api.models_local_json();
    assert!(list.iter().all(|m| m["loaded"] == false));
    assert_eq!(
        list.iter().find(|m| m["id"] == "alias").unwrap()["capabilities"],
        json!(["text-to-image", "image-edit"])
    );
    assert_eq!(
        list.iter().find(|m| m["id"] == "layers").unwrap()["capabilities"],
        json!(["layer-decomposition"])
    );
}

#[test]
fn stored_pngs_follow_the_callers_key_even_with_mixed_inline_files() {
    let dir = TestDir::new("mcp-image-ids");
    let api = server(&dir, "api_key=boot");
    let mut key_req = ApiRequest::post_json("/v1/keys", r#"{"name":"reader","role":"user"}"#);
    key_req.authorization = Some("Bearer boot".into());
    let issued = send(&api, &key_req, 200);
    let user = request("tools/list", json!({}), issued["key"].as_str().unwrap());
    let admin = request("tools/list", json!({}), "boot");
    let caller = context(&api, &user, Access::User);
    let other = context(&api, &admin, Access::Admin);
    let mut pngs = json!({"data":[{"b64_json":"YQ=="},{"url":"data:image/png;base64,Yg=="}]});
    images::remember(&caller, &mut pngs);
    let first = &pngs["data"][0]["image_id"];
    let second = &pngs["data"][1]["image_id"];
    assert!(first.is_string() && second.is_string() && first != second);
    let mut args = json!({"image":[first,"Yw=="],"mask":second});
    assert!(images::resolve(&other, "edit_image", &mut args).is_err());
    images::resolve(&caller, "edit_image", &mut args).unwrap();
    assert_eq!(args, json!({"image":["YQ==","Yw=="],"mask":"Yg=="}));
    let mut ocr = json!({"file":first});
    images::resolve(&caller, "ocr", &mut ocr).unwrap();
    assert_eq!(ocr["file"], "YQ==");
    let mut cua = json!({"image":first,"task":second,"history_frames":[second,first]});
    images::resolve(&caller, "cua_act", &mut cua).unwrap();
    assert_eq!(cua, json!({"image":"YQ==","task":second,"history_frames":["Yg==","YQ=="]}));
    let mut chat = json!({"messages":[{"role":"user","content":[
        {"type":"text","text":first},
        {"type":"image_url","image_url":{"url":first,"detail":"high"}},
        {"type":"image_url","image_url":"data:image/png;base64,Yw=="}
    ]}]});
    assert!(images::resolve(&other, "chat", &mut chat).is_err());
    images::resolve(&caller, "chat", &mut chat).unwrap();
    let parts = &chat["messages"][0]["content"];
    assert_eq!(parts[0]["text"], *first);
    assert_eq!(parts[1]["image_url"], json!({"url":"data:image/png;base64,YQ==","detail":"high"}));
    assert_eq!(parts[2]["image_url"], "data:image/png;base64,Yw==");
    for name in ["responses", "count_tokens"] {
        let mut body = json!({"input":[{"role":"user","content":[{"type":"input_image","image_url":second}]}]});
        images::resolve(&caller, name, &mut body).unwrap();
        assert_eq!(body["input"][0]["content"][0]["image_url"], "data:image/png;base64,Yg==");
    }
    for name in ["messages", "count_tokens"] {
        let mut body = json!({"messages":[{"role":"user","content":[{"type":"image","source":{"type":"url","url":first}}]}]});
        images::resolve(&caller, name, &mut body).unwrap();
        assert_eq!(body["messages"][0]["content"][0]["source"]["url"], "data:image/png;base64,YQ==");
    }
    let mut video = json!({"first_frame":first,"last_frame":{"image_url":second},"references":[second,{"url":first}],"prompt":second});
    images::resolve(&caller, "generate_video", &mut video).unwrap();
    assert_eq!(video["first_frame"], "data:image/png;base64,YQ==");
    assert_eq!(video["last_frame"]["image_url"], "data:image/png;base64,Yg==");
    assert_eq!(
        video["references"],
        json!(["data:image/png;base64,Yg==",{"url":"data:image/png;base64,YQ=="}])
    );
    assert_eq!(video["prompt"], *second);
}

#[test]
fn served_and_cached_operations_follow_the_checkpoint() {
    let dir = TestDir::new("mcp-task-capabilities");
    let mut options = String::from("api_key=boot;web=1;auto_models=1");
    // Two copies, one under a public alias and one discoverable only on disk.
    for (alias, config, extras) in [
        (
            "vector",
            json!({"model_type":"gigaam","model_name":"tiny_ssl","checkpoint":"x.ckpt"}),
            vec![],
        ),
        (
            "mood",
            json!({"model_type":"gigaam","model_name":"emo","checkpoint":"x.ckpt"}),
            vec![],
        ),
        ("words", json!({"model_type":"gigaam","cfg":{"encoder":{},"head":{}}}), vec![]),
        ("multi", json!({"model_type":"whisper","vocab_size":51865}), vec![]),
        (
            "english",
            json!({"model_type":"whisper","vocab_size":51865}),
            vec![("generation_config.json", r#"{"is_multilingual":false}"#)],
        ),
        ("asr", json!({"model_type":crate::cohere_asr::MODEL_TYPE}), vec![]),
        ("speech-lm", json!({"model_type":crate::nemotron::SPEECHLM}), vec![]),
        (
            "judge",
            json!({"model_type":"qwen4"}),
            vec![(crate::clef::HEAD_CONFIG_FILE, "{}"), (crate::clef::HEAD_FILE, "")],
        ),
        ("clef-2", json!({"model_type":"qwen4"}), vec![("decision_config.json", "{}")]),
        ("speak", json!({"model_type":"haru"}), vec![]),
        ("talk", json!({"model_type":"lfm3_omni"}), vec![]),
        ("clean", json!({}), vec![]),
        ("narrate", json!({"model_type":"arktts"}), vec![]),
        ("vector-text", json!({"model_type":"bert"}), vec![("modules.json", "[]")]),
        (
            "score",
            json!({"model_type":"qwen3"}),
            vec![("modules.json", r#"[{"type":"LogitScore"}]"#)],
        ),
        ("read", json!({}), vec![("det.onnx", ""), ("router.onnx", "")]),
        ("find", json!({"model_type":"sam3"}), vec![]),
        (
            "range",
            json!({"backbone_preset":"dinov3","reassembled_blocks":[],"dims_reassemble":[],"dim_decoder":1}),
            vec![],
        ),
        ("film", json!({}), vec![("diffusion_models/ltx-test.safetensors", "")]),
        (
            "draw",
            json!({}),
            vec![("model_index.json", r#"{"_class_name":"QwenImage21Pipeline"}"#)],
        ),
    ] {
        for base in [dir.join(alias), dir.join(format!("cache/org--{alias}"))] {
            std::fs::create_dir_all(&base).unwrap();
            std::fs::write(base.join("config.json"), config.to_string()).unwrap();
            if alias == "clean" {
                let header = br#"{"__metadata__":{"format":"inworld-voice-isolation"}}"#;
                let mut data = (header.len() as u64).to_le_bytes().to_vec();
                data.extend_from_slice(header);
                std::fs::write(base.join(crate::voice_isolator::OFFLINE_FILE), data).unwrap();
            }
            for (file, content) in &extras {
                let path = base.join(file);
                std::fs::create_dir_all(path.parent().unwrap()).unwrap();
                std::fs::write(path, content).unwrap();
            }
        }
        options.push_str(&format!(";model={alias}={}", dir.join(alias).display()));
    }
    let api = server(&dir, &options);
    let user = api.add_key(None, crate::server::KeyRole::User).unwrap();
    let cases = [
        ("judge", json!(["decisions"]), json!(["oxinfer_systemone"])),
        ("vector", json!(["audio-input", "embeddings"]), json!(["oxinfer_embeddings"])),
        (
            "mood",
            json!(["audio-input", "embeddings", "emotion-recognition"]),
            json!(["oxinfer_transcribe", "oxinfer_embeddings"]),
        ),
        (
            "words",
            json!(["audio-input", "embeddings", "speech-to-text"]),
            json!(["oxinfer_transcribe", "oxinfer_embeddings"]),
        ),
        (
            "multi",
            json!(["audio-input", "speech-to-text", "translation", "language-detection"]),
            json!(["oxinfer_transcribe", "oxinfer_translate", "oxinfer_detect_language"]),
        ),
        ("english", json!(["audio-input", "speech-to-text"]), json!(["oxinfer_transcribe"])),
        ("asr", json!(["audio-input", "speech-to-text"]), json!(["oxinfer_transcribe"])),
        (
            "speech-lm",
            json!(["audio-input", "speech-to-text", "translation", "audio-question-answering"]),
            json!(["oxinfer_transcribe", "oxinfer_translate", "oxinfer_answer_audio"]),
        ),
        (
            "speak",
            json!(["audio-input", "speech-to-speech", "voice-cloning"]),
            json!(["oxinfer_chat"]),
        ),
        ("clean", json!(["audio-input", "voice-isolation"]), json!(["oxinfer_isolate_audio"])),
        (
            "narrate",
            json!(["text-to-speech", "audio-input", "voice-cloning"]),
            json!(["oxinfer_speech"]),
        ),
        (
            "vector-text",
            json!(["embeddings", "rerank"]),
            json!(["oxinfer_embeddings", "oxinfer_rerank"]),
        ),
        ("score", json!(["rerank"]), json!(["oxinfer_rerank"])),
        ("read", json!(["image-input", "ocr"]), json!(["oxinfer_ocr"])),
        ("find", json!(["image-input", "segmentation"]), json!(["oxinfer_segment"])),
        (
            "range",
            if cfg!(feature = "media") {
                json!(["image-input", "video-input", "depth-estimation"])
            } else {
                json!(["image-input", "depth-estimation"])
            },
            if cfg!(feature = "media") {
                json!(["oxinfer_depth", "oxinfer_world"])
            } else {
                json!(["oxinfer_depth"])
            },
        ),
        (
            "film",
            if cfg!(feature = "media") {
                json!(["text-to-video", "image-to-video", "image-input", "audio-input", "video-input"])
            } else {
                json!(["text-to-video"])
            },
            json!(["oxinfer_generate_video"]),
        ),
        (
            "draw",
            json!(["text-to-image", "image-edit"]),
            json!(["oxinfer_generate_image", "oxinfer_edit_image"]),
        ),
    ];
    for key in ["boot", user.as_str()] {
        let query = |args: Value| {
            let out = rpc(&api, "tools/call", json!({"name":"oxinfer_models","arguments":args}), key);
            out["result"]["structuredContent"].clone()
        };
        let get = |path: &str| {
            let (path, query) = path.split_once('?').unwrap_or((path, ""));
            let mut req = ApiRequest::new("GET", path, None, vec![]);
            req.query = query.into();
            req.authorization = Some(format!("Bearer {key}"));
            send(&api, &req, 200)
        };
        let mcp = query(json!({"limit":50}));
        let models = get("/v1/models");
        let web = get("/api/web/models");
        let status = get("/api/web/status");
        let full = get("/v1/cluster/models");
        let brief = get("/v1/cluster/models?view=inventory");
        let cache = (key == "boot").then(|| get("/api/web/cache"));
        for (alias, caps, actions) in &cases {
            let disk = format!("org/{alias}");
            for rows in [
                &models["data"],
                &web["data"],
                &status["models"],
                &full["models"],
                &brief["models"],
                &mcp["models"],
            ] {
                let list = rows.as_array().unwrap();
                let row = list
                    .iter()
                    .find(|r| r["id"] == *alias)
                    .unwrap_or_else(|| panic!("{alias} missing from {rows}"));
                assert_eq!(&row["capabilities"], caps, "{row}");
                assert_eq!(row["systemone"] == true, *alias == "judge");
                if key != "boot" {
                    assert!(row.get("source").is_none() && row.get("options").is_none(), "{row}");
                }
            }
            for id in [*alias, &disk] {
                let row = mcp["models"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|m| m["id"] == id)
                    .unwrap_or_else(|| panic!("{id} missing from {mcp}"));
                assert_eq!(&row["capabilities"], caps, "{id}: {row}");
                assert_eq!(&row["actions"], actions, "{id}: {row}");
            }
            if let Some(cache) = &cache {
                let row = cache["entries"].as_array().unwrap().iter().find(|m| m["repo"] == disk).unwrap();
                assert_eq!(&row["capabilities"], caps, "{row}");
                assert_eq!(row["systemone"] == true, *alias == "judge");
            }
        }
        assert_eq!(query(json!({"action":"oxinfer_systemone","capability":"decisions"}))["total"], 2);
        assert_eq!(query(json!({"action":"oxinfer_embeddings","capability":"audio-input"}))["total"], 6);
        assert_eq!(
            query(json!({"action":"oxinfer_translate","capability":"speech-to-text"}))["total"],
            4
        );
        assert_eq!(
            query(json!({"action":"oxinfer_transcribe","capability":"emotion-recognition"}))["total"],
            2
        );
        assert_eq!(query(json!({"action":"oxinfer_chat","model":"clef-2"}))["total"], 1);
        assert_eq!(
            query(json!({"action":"oxinfer_speech","capability":"speech-to-speech"}))["total"],
            2
        );
    }
    assert!(api.models().iter().all(|m| !m.2));
}

#[test]
fn catalog_previews_follow_the_source_and_yield_to_detected_capabilities() {
    let dir = TestDir::new("catalog-previews");
    let api = server(
        &dir,
        "api_key=boot;model=draw=stabilityai/sd-turbo;model=layers=Qwen/Qwen-Image-Layered;model=plain=Qwen/Qwen3.5-0.8B,mmproj=off;model=see=Qwen/Qwen3.5-0.8B;model=other=org/unknown;model=forced=stabilityai/sd-turbo,kind=chat",
    );
    let rows = api.models_local_json();
    let row = |id: &str| rows.iter().find(|m| m["id"] == id).unwrap();
    assert_eq!(row("draw")["kind"], "image");
    assert_eq!(row("draw")["capabilities_source"], "catalog");
    assert_eq!(row("draw")["sd"]["family"], "sd2");
    assert_eq!(row("draw")["sd"]["hires_fix"], false);
    assert!(row("draw")["sd"].get("clip_skip_max").is_none());
    assert_eq!(row("draw")["capabilities"], json!(["text-to-image", "image-to-image"]));
    assert_eq!(row("layers")["capabilities"], json!(["layer-decomposition"]));
    assert_eq!(row("plain")["kind"], "chat");
    assert_eq!(row("plain")["capabilities_source"], "catalog");
    assert_eq!(row("plain")["capabilities"], json!(["text", "thinking", "tools"]));
    assert_eq!(row("forced")["kind"], "chat");
    assert!(row("forced")["capabilities"].is_null());
    assert!(row("other")["kind"].is_null());
    let mut observed = json!({});
    api.describe_model(
        &mut observed,
        "see",
        Some(crate::server::Kind::Chat),
        Some(crate::engine::Capabilities::default()),
    );
    assert_eq!(observed["capabilities"], json!(["text"]));
    assert!(observed["capabilities_source"].is_null());
    let listed = rpc(
        &api,
        "tools/call",
        json!({"name":"oxinfer_models","arguments":{"capability":"layer-decomposition"}}),
        "boot",
    );
    let data = &listed["result"]["structuredContent"];
    assert_eq!(data["total"], 1);
    assert_eq!(data["models"][0]["id"], "layers");
    assert_eq!(data["models"][0]["capabilities_source"], "catalog");
    assert!(!data.to_string().contains("Qwen-Image"));
    assert!(rows.iter().all(|r| r["loaded"] == false));
}

#[test]
fn uncached_alias_operations_need_no_load_or_download() {
    let dir = TestDir::new("mcp-advertised-tasks");
    let api = server(
        &dir,
        "api_key=boot;model=ssl=gigaam:v3_ssl;model=emo=gigaam:emo;model=words=gigaam:v4_rnnt;model=judge=Cloudflare/clef-2;model=chat=autotrust/JEV-9B;model=fast=openai/whisper-large-v3-turbo;model=multi=openai/whisper-base;model=voice=fishaudio/drama-3",
    );
    let listed = rpc(&api, "tools/call", json!({"name":"oxinfer_models","arguments":{}}), "boot");
    let models = listed["result"]["structuredContent"]["models"].as_array().unwrap();
    let row = |id: &str| models.iter().find(|r| r["id"] == id).unwrap();
    assert_eq!(row("ssl")["actions"], json!(["oxinfer_embeddings"]));
    assert_eq!(row("emo")["actions"], json!(["oxinfer_transcribe", "oxinfer_embeddings"]));
    assert_eq!(row("words")["actions"], row("emo")["actions"]);
    assert_eq!(row("judge")["actions"], json!(["oxinfer_systemone"]));
    assert_eq!(row("chat")["actions"][0], "oxinfer_chat");
    assert_eq!(
        row("multi")["actions"],
        json!(["oxinfer_transcribe", "oxinfer_translate", "oxinfer_detect_language"])
    );
    assert_eq!(row("fast")["actions"], json!(["oxinfer_transcribe", "oxinfer_detect_language"]));
    assert_eq!(
        row("voice")["capabilities"],
        json!(["text-to-speech", "audio-input", "voice-cloning"])
    );
    assert!(models.iter().all(|m| m["cached"] == false && m["loaded"] == false));
}

#[test]
fn cdn_ids_are_cache_only_and_require_their_actual_files() {
    let dir = TestDir::new("mcp-gigaam-cdn");
    let folder = |name: &str| dir.join(format!("cache/gigaam--{name}"));
    for name in ["v3_ssl", "v4_rnnt", "emo", "vad"] {
        let d = folder(name);
        std::fs::create_dir_all(&d).unwrap();
        let ckpt = format!("{name}.ckpt");
        std::fs::write(d.join(&ckpt), b"fixture").unwrap();
        std::fs::write(
            d.join("config.json"),
            json!({"model_type":"gigaam", "model_name":name,"checkpoint":ckpt}).to_string(),
        )
        .unwrap();
    }
    let dual = folder("v4_rnnt");
    std::fs::write(dual.join("v4_rnnt_raw_tokenizer.model"), b"raw").unwrap();
    assert!(!crate::model_cache::entry_at(&dual).unwrap().usable);
    std::fs::write(dual.join("v4_rnnt_e2e_tokenizer.model"), b"e2e").unwrap();
    let entry = crate::model_cache::entry_at(&dual).unwrap();
    assert_eq!(entry.specs(), ["gigaam:v4_rnnt"]);
    assert_eq!(crate::model_cache::folder_name("gigaam:v4_rnnt").unwrap(), entry.name);
    let vad = crate::model_cache::entry_at(&folder("vad")).unwrap();
    assert!(!vad.usable && vad.component.is_none());
    assert!(crate::server::registry::auto_name("gigaam:vad"));
    for bad in ["gigaam:../v3_ssl", "gigaam:other", "gigaam:", "gigaam:v3_ssl/extra"] {
        assert!(!crate::server::registry::auto_name(bad));
    }

    let api = server(&dir, "api_key=boot;web=1;auto_models=1;model=mood=gigaam:emo");
    let user = api.add_key(None, crate::server::KeyRole::User).unwrap();
    let models = |key: &str, args: Value| {
        rpc(&api, "tools/call", json!({"name":"oxinfer_models","arguments":args}), key)["result"]["structuredContent"].clone()
    };
    for key in ["boot", user.as_str()] {
        let rows = models(key, json!({"cached":true,"capability":"embeddings"}));
        let ids = rows["models"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m["id"].as_str().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(ids, ["gigaam:v3_ssl", "gigaam:v4_rnnt", "mood"], "{rows}");
        assert!(rows["models"].as_array().unwrap().iter().all(|m| m["usable"] == true));
        assert_eq!(models(key, json!({"model":"gigaam/v3_ssl"}))["total"], 0);
    }
    let mut req = ApiRequest::new("GET", "/api/web/cache", None, vec![]);
    req.authorization = Some("Bearer boot".into());
    let cache = send(&api, &req, 200);
    let entry = cache["entries"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["repo"] == "gigaam:v3_ssl")
        .unwrap();
    assert_eq!(entry["specs"], json!(["gigaam:v3_ssl"]));
    assert_eq!(entry["capabilities"], json!(["audio-input", "embeddings"]));

    // Missing files invalidate an earlier cluster advertisement immediately.
    std::fs::remove_file(dual.join("v4_rnnt_e2e_tokenizer.model")).unwrap();
    for key in ["boot", user.as_str()] {
        assert_eq!(models(key, json!({"model":"gigaam:v4_rnnt","cached":true}))["total"], 0);
    }
    for name in ["gigaam:v4_rnnt", "gigaam:emo-not-a-model", "gigaam:v2_ssl"] {
        api.models.admit(name).unwrap();
        assert!(api.models.lookup(name).is_none());
    }
    api.models.admit("gigaam:v3_ssl").unwrap();
    assert_eq!(api.models.locally_available("gigaam:v3_ssl"), Some(true));
}

#[test]
fn file_discovery_tracks_the_callers_access_even_with_cached_schemas() {
    let dir = TestDir::new("mcp-file-access");
    let api = server(&dir, "web=1");
    let methods = [
        ("initialize", json!({})),
        ("server/discover", json!({})),
        ("resources/read", json!({"uri": GUIDE})),
        ("tools/list", json!({})),
    ];
    for (method, args) in methods {
        let result = rpc(&api, method, args, "");
        assert!(result["result"].is_object(), "{result}");
        let text = result["result"].to_string();
        for token in [
            "oxinfer_create_file",
            "oxinfer_get_file",
            "oxinfer_delete_file",
            "file_mode",
            "keep_image",
            "image_id",
            "file_id",
        ] {
            assert!(!text.contains(token), "{method} offered {token}");
        }
    }
    // A forwarded request has the same role as a user key, but no
    // credentials of its own for the file store.
    let user = api.add_key(None, crate::server::KeyRole::User).unwrap();
    let mut req = request("tools/list", json!({}), &user);
    for forwarded in [false, true, false] {
        req.forwarded = forwarded.then(|| "gateway".into());
        let text = context(&api, &req, Access::User).tools();
        let has = |name| text.iter().any(|t| t["name"] == name);
        assert!(has("oxinfer_chat"));
        assert_eq!(has("oxinfer_create_file"), !forwarded);
    }
}

#[test]
fn temporary_files_use_the_callers_api_credentials_and_signed_http_content() {
    let dir = TestDir::new("mcp-signed-files");
    let api = server(&dir, "api_key=boot");
    let user = api.add_key(None, crate::server::KeyRole::User).unwrap();
    let call = |name: &str, args: Value, key: &str| rpc(&api, "tools/call", json!({"name":name,"arguments":args}), key)["result"].clone();
    let info = call("oxinfer_system", json!({}), &user);
    assert_eq!(info["structuredContent"]["job_callbacks"], api.callbacks.policy());
    assert_eq!(info["structuredContent"]["media_jobs"]["max_active_per_owner"], 4);
    let files = &info["structuredContent"]["temporary_files"];
    assert_eq!(files["enabled"], true);
    assert_eq!(files["upload_method"], "PUT");
    assert_eq!(files["max_upload_bytes"], api.opts.max_body);
    let reserve = call(
        "oxinfer_create_file",
        json!({"filename":"clip.wav","content_type":"audio/wav","bytes":4}),
        &user,
    );
    let pending = &reserve["structuredContent"];
    assert_eq!(pending["status"], "pending");
    let url = pending["upload_url"].as_str().unwrap();
    assert!(url.starts_with("/v1/files/"));
    let id = pending["file_id"].as_str().unwrap();
    let args = json!({"file_id":id});
    let check = call("oxinfer_get_file", args.clone(), &user);
    assert_eq!(check["structuredContent"]["status"], "pending");
    for tool in ["oxinfer_get_file", "oxinfer_delete_file"] {
        let denied = call(tool, args.clone(), "boot");
        assert_eq!(denied["isError"], true);
        assert_eq!(denied["structuredContent"]["http_status"], 404);
        for bad in [format!("{id}/content"), format!("{id}?x"), "file-invalid".to_owned()] {
            assert_eq!(call(tool, json!({"file_id":bad}), &user)["isError"], true);
        }
    }
    let put = ApiRequest::new("PUT", url, Some("audio/wav"), vec![1, 2, 3, 4]);
    assert_eq!(api.handle(&put).collect().status, 200);
    let lookup = call("oxinfer_get_file", args.clone(), &user);
    let ready = &lookup["structuredContent"];
    assert_eq!(ready["status"], "ready");
    assert_eq!(ready["file_id"], id);
    assert_eq!(ready["bytes"], 4);
    assert_eq!(lookup["content"].as_array().unwrap().len(), 1);
    let get = ApiRequest::new("GET", ready["download_url"].as_str().unwrap(), None, Vec::new());
    assert_eq!(api.handle(&get).collect().body, vec![1, 2, 3, 4]);
    assert_eq!(
        call("oxinfer_delete_file", args.clone(), &user)["structuredContent"]["deleted"],
        true
    );
    assert_eq!(api.handle(&get).collect().status, 404);
    assert_eq!(call("oxinfer_get_file", args, &user)["isError"], true);
}

#[test]
fn all_inference_routes_are_published_and_media_tools_offer_references() {
    let dir = TestDir::new("mcp-reference-tools");
    let api = server(&dir, "api_key=boot");
    let user = api.add_key(None, crate::server::KeyRole::User).unwrap();
    let listing = rpc(&api, "tools/list", json!({}), &user);
    let list = listing["result"]["tools"].as_array().unwrap();
    let find = |name: &str| list.iter().find(|t| t["name"] == format!("oxinfer_{name}")).unwrap();
    for (name, _) in actions::INFERENCE_ROUTES {
        assert!(find(name)["inputSchema"]["properties"]["model"].is_object(), "{name}");
    }
    for name in [
        "generate_image",
        "edit_image",
        "chat",
        "speech",
        "isolate_audio",
        "separate_audio",
        "depth",
        "segment",
        "video_jobs",
    ] {
        let mode = &find(name)["inputSchema"]["properties"]["file_mode"];
        assert_eq!(mode["enum"], json!(["inline", "reference"]), "{name}");
        assert_eq!(mode["default"], "inline", "{name}");
    }
    assert_eq!(find("delete_file")["annotations"]["destructiveHint"], true);
    assert_eq!(find("create_file")["annotations"]["readOnlyHint"], false);
    assert_eq!(find("get_file")["annotations"]["readOnlyHint"], true);
    let guide = rpc(&api, "resources/read", json!({"uri":GUIDE}), &user);
    assert!(
        guide["result"]["contents"][0]["text"]
            .as_str()
            .unwrap()
            .contains("oxinfer_create_file")
    );
}

#[cfg(feature = "media")]
#[test]
fn sdxl_size_hints_survive_mcp_json_and_multipart_edits() {
    let dir = TestDir::new("mcp-sdxl-size");
    let path = dir.join("model");
    crate::sd::tiny::write_xl_pipeline(&path).unwrap();
    let api = server(&dir, &format!("api_key=boot;threads=2;model=paint={},device=cpu", path.display()));
    let call = |tool: &str, args: &Value| {
        let value = rpc(&api, "tools/call", json!({"name":tool,"arguments":args}), "boot");
        let result = &value["result"];
        assert_ne!(result["isError"], true, "{}", result["structuredContent"]["error"]);
        result["structuredContent"]["data"][0].clone()
    };
    let mut args = json!({"model":"paint","prompt":"river","file_mode":"reference","seed":17,"guidance":4,"steps":2,
        "original_size":[720,960],"crops_coords_top_left":[0,35],"negative_original_size":[512,512],"negative_crops_coords_top_left":[9,0]});
    let first = call("oxinfer_generate_image", &args);
    args["image"] = first["file_id"].clone();
    args["strength"] = json!(1.);
    let second = call("oxinfer_edit_image", &args);
    for item in [first, second] {
        for key in [
            "original_size",
            "crops_coords_top_left",
            "negative_original_size",
            "negative_crops_coords_top_left",
        ] {
            assert_eq!(item[key], args[key]);
        }
        assert_eq!(item["target_size"], json!([64, 64]));
        assert_eq!(item["negative_target_size"], item["target_size"]);
    }
}

#[cfg(feature = "media")]
#[test]
fn edit_a_generated_file_and_read_the_result_without_inline_media() {
    let dir = TestDir::new("mcp-reference-edit");
    let path = dir.join("tiny");
    crate::sd::tiny::write_pipeline(&path).unwrap();
    crate::sd::tiny::write_deep_clip(&path).unwrap();
    let adapter = dir.join("private-weights.safetensors");
    crate::sd::tiny::write_lora(&adapter).unwrap();
    let api = server(
        &dir,
        &format!(
            "api_key=boot;threads=2;model=paint={},device=cpu,lora.ink={}",
            path.display(),
            adapter.display()
        ),
    );
    let user = api.add_key(None, crate::server::KeyRole::User).unwrap();
    let call = |name: &str, args: Value, key: &str| rpc(&api, "tools/call", json!({"name":name,"arguments":args}), key)["result"].clone();
    let list = call(
        "oxinfer_models",
        json!({"compact":true,"lora_id":"ink","capabilities":["clip-skip","hires-fix"],"action":"oxinfer_edit_image"}),
        &user,
    );
    let model = &list["structuredContent"]["models"][0];
    assert_eq!(model["id"], "paint", "{list}");
    assert_eq!(model["lora_ids"], json!(["ink"]));
    assert_eq!(model["sd"]["family"], "sd1");
    assert_eq!(model["sd"]["hires_fix"], true);
    assert_eq!(model["sd"]["clip_skip_max"], 3);
    assert_eq!(model["sd"]["size_multiple"], 16);
    assert!(model["sd"]["samplers"].as_array().unwrap().contains(&json!("dpmpp_2m_sde_karras")));
    assert!(!list.to_string().contains("private-weights"));
    let invalid = call(
        "oxinfer_generate_image",
        json!({"model":"paint","prompt":"cat","size":"64x64","steps":2,"loras":[{"id":"other"}]}),
        &user,
    );
    assert_eq!(invalid["isError"], true);
    assert_eq!(invalid["structuredContent"]["http_status"], 400);
    assert!(!invalid.to_string().contains("private-weights"));
    let generated = call(
        "oxinfer_generate_image",
        json!({"model":"paint","prompt":"cat","size":"64x64","steps":2,
        "seed":42,"sampler":"euler_trailing","prompt_syntax":"compel","file_mode":"reference","loras":[{"id":"ink","scale":0.75}]}),
        &user,
    );
    let check = |result: &Value| {
        assert_ne!(result["isError"], true, "{}", result["structuredContent"]["error"]);
        assert_eq!(result["content"].as_array().unwrap().len(), 1);
        let item = &result["structuredContent"]["data"][0];
        assert_eq!(item["status"], "ready");
        assert!(item.get("image_id").is_none() && item.get("b64_json").is_none() && item.get("url").is_none());
        assert!(!result.to_string().contains("iVBOR"));
        let fetch = ApiRequest::new("GET", item["download_url"].as_str().unwrap(), None, Vec::new());
        let output = api.handle(&fetch).collect();
        assert_eq!(output.status, 200);
        assert_eq!(output.content_type, "image/png");
        assert!(output.body.starts_with(b"\x89PNG"));
        assert_eq!(item["bytes"], output.body.len());
        (item["file_id"].clone(), output.body)
    };
    let (first, _) = check(&generated);
    let hires = call(
        "oxinfer_generate_image",
        json!({"model":"paint","prompt":"cat","size":"64x64",
        "steps":2, "seed":42, "sampler":"DPM++2MSDEKarras","clip_skip":2,"hires_scale":1.5,
        "hires_strength":0.5,"hires_steps":4,"file_mode":"reference","loras":[{"id":"ink","scale":0.75}]}),
        &user,
    );
    let (_, png) = check(&hires);
    let item = &hires["structuredContent"]["data"][0];
    assert_eq!(item["sampler"], "dpmpp_2m_sde_karras");
    assert_eq!(item["size"], "96x96");
    assert_eq!(item["base_width"], 64);
    assert_eq!(item["hires_denoise_steps"], 2);
    assert_eq!(item["steps"], 4);
    assert_eq!(item["clip_skip"], 2);
    assert_eq!(item["loras"], json!([{"id":"ink","scale":0.75}]));
    assert_eq!(&png[16..24], &[0, 0, 0, 96, 0, 0, 0, 96]);
    let generated_item = &generated["structuredContent"]["data"][0];
    assert_eq!(generated_item["sampler"], "euler_trailing");
    assert_eq!(generated_item["prompt_syntax"], "compel");
    assert_eq!(
        generated["structuredContent"]["data"][0]["loras"],
        json!([{"id":"ink","scale":0.75}])
    );
    let mut args = json!({"model":"paint","prompt":"dog","size":"64x64","steps":2,"seed":47,"strength":1.0,
        "image":first,"sampler":"euler_a","file_mode":"reference","loras":[{"id":"ink","scale":-0.5}]});
    let denied = call("oxinfer_edit_image", args.clone(), "boot");
    assert_eq!(denied["structuredContent"]["http_status"], 404);
    let edited = call("oxinfer_edit_image", args.clone(), &user);
    let (second, png) = check(&edited);
    assert_eq!(edited["structuredContent"]["data"][0]["sampler"], "euler_a");
    assert_eq!(edited["structuredContent"]["data"][0]["strength"], 1.0);
    assert_eq!(edited["structuredContent"]["data"][0]["loras"], args["loras"]);
    assert_ne!(first, second);
    args.as_object_mut().unwrap().remove("file_mode");
    let notifications = api.callbacks.capture();
    let mut queued = args.clone();
    queued["async"] = true.into();
    queued["callback_url"] = "https://events.example/images".into();
    let submitted = call("oxinfer_edit_image", queued, &user);
    let job = &submitted["structuredContent"];
    assert_eq!(job["status"], "queued", "{submitted}");
    assert_eq!(
        call("oxinfer_media_jobs", json!({}), "boot")["structuredContent"]["data"],
        json!([])
    );
    let status = json!({"id":job["id"]});
    let done = notifications.next();
    assert_eq!(done["event"], "job.completed", "{done}");
    assert_eq!(done["id"], job["id"]);
    for tool in ["oxinfer_image_job", "oxinfer_cancel_image_job", "oxinfer_delete_image_job"] {
        assert_eq!(call(tool, status.clone(), "boot")["structuredContent"]["http_status"], 404);
    }
    let list = call(
        "oxinfer_media_jobs",
        json!({"endpoint":"/v1/images/edits","status":"completed","callback_status":"delivered","limit":2}),
        &user,
    );
    let brief = &list["structuredContent"]["data"][0];
    assert_eq!(brief["id"], job["id"], "{list}");
    assert_eq!(list["structuredContent"]["last_id"], job["id"]);
    assert_eq!(
        call("oxinfer_media_jobs", json!({"after":job["id"]}), &user)["structuredContent"]["data"],
        json!([])
    );
    assert!(brief.get("result").is_none() && !list.to_string().contains("download_url"));
    let poll = call("oxinfer_image_job", status.clone(), &user);
    let result = &poll["structuredContent"]["result"];
    assert_eq!(result["data"][0]["loras"], args["loras"], "{poll}");
    let (_, async_png) = check(&json!({"content":[{}],"structuredContent":result}));
    assert_eq!(png, async_png);
    assert_eq!(
        call("oxinfer_delete_image_job", status, &user)["structuredContent"]["deleted"],
        true
    );
    assert!(notifications.empty());
    let inline = call("oxinfer_edit_image", args, &user);
    assert_eq!(inline["content"][1]["type"], "image");
    assert_eq!(inline["content"][1]["data"], crate::b64::encode(&png));
    assert_eq!(
        inline["structuredContent"]["data"][0]["loras"],
        edited["structuredContent"]["data"][0]["loras"]
    );
    assert!(inline["structuredContent"]["data"][0]["image_id"].is_string());
}

#[test]
#[cfg(feature = "media")]
fn magi_preview_is_a_video_job_and_rejects_incompatible_inputs_before_loading() {
    let dir = TestDir::new("mcp-magi-preview");
    let api = server(&dir, "api_key=boot;model=preview=sand-ai/MAGI-2-preview");
    let list = rpc(
        &api,
        "tools/call",
        json!({"name":"oxinfer_models","arguments":{"video_pipeline":"magi2-preview"}}),
        "boot",
    );
    let row = &list["result"]["structuredContent"]["models"][0];
    assert_eq!(row["id"], "preview", "{list}");
    assert_eq!(row["video_pipeline"], "magi2-preview");
    assert_eq!(row["actions"], json!(["oxinfer_generate_video"]));
    let mut request = ApiRequest::post_json("/v1/videos", r#"{"model":"preview","prompt":"a tree","frames":5}"#);
    request.authorization = Some("Bearer boot".into());
    let err = send(&api, &request, 400);
    assert!(err["error"]["message"].as_str().unwrap().contains("MAGI-2-preview"));
    assert!(!dir.path().join("cache/sand-ai--MAGI-2-preview").exists());
}

#[cfg(feature = "media")]
#[test]
fn world_export_with_uploaded_depth_needs_no_checkpoint() {
    let dir = TestDir::new("mcp-world");
    let api = server(&dir, "api_key=boot");
    let (w, h) = (16, 8);
    let image = crate::b64::encode(&crate::png::encode_rgb(w, h, &crate::depth_pro::tests::image(w, h)));
    let depth = crate::b64::encode(&1.0_f32.to_le_bytes().repeat(w * h));
    let params = json!({"name":"oxinfer_world","arguments":{"image":image,"depth_map":depth,"file_mode":"reference"}});
    let reply = rpc(&api, "tools/call", params, "boot");
    let desc = &reply["result"]["structuredContent"];
    assert_eq!(desc["filename"], "output.glb", "{reply}");
    let data = api
        .handle(&ApiRequest::new("GET", desc["download_url"].as_str().unwrap(), None, vec![]))
        .collect();
    assert!(data.body.starts_with(b"glTF"));
    let capture = api.callbacks.capture();
    let params =
        json!({"name":"oxinfer_world","arguments":{"image":image,"depth_map":depth,"callback_url":"https://hooks.example/panorama"}});
    let reply = rpc(&api, "tools/call", params, "boot");
    let job = &reply["result"]["structuredContent"];
    assert_eq!(job["status"], "queued", "{reply}");
    assert!(job["model"].is_null());
    assert_eq!(job["endpoint"], "/v1/images/world");
    let event = capture.next();
    assert_eq!(event["event"], "job.completed", "{event}");
    let poll = rpc(
        &api,
        "tools/call",
        json!({"name":"oxinfer_media_job","arguments":{"id":event["id"]}}),
        "boot",
    );
    let file = &poll["result"]["structuredContent"]["result"];
    assert_eq!(file["filename"], "output.glb", "{poll}");
    let glb = api
        .handle(&ApiRequest::new("GET", file["download_url"].as_str().unwrap(), None, vec![]))
        .collect();
    assert!(glb.body == data.body);
}

#[test]
fn omnigen2_chat_uses_a_separate_cached_mllm_alias() {
    let dir = TestDir::new("mcp-omnigen2");
    let repo = dir.join("cache/OmniGen2--OmniGen2");
    let mllm = repo.join("mllm");
    crate::qwen::tiny::write_dense_vl(&mllm).unwrap();
    std::fs::create_dir(repo.join("processor")).unwrap();
    std::fs::rename(mllm.join("tokenizer.json"), repo.join("processor/tokenizer.json")).unwrap();
    std::fs::write(repo.join("model_index.json"), r#"{"_class_name":"OmniGen2Pipeline"}"#).unwrap();
    let api = server(
        &dir,
        &format!(
            "api_key=boot;threads=2;model=omni=OmniGen2/OmniGen2;model=omni-chat={},mmap=1,device=cpu",
            mllm.display()
        ),
    );
    let user = api.add_key(None, crate::server::KeyRole::User).unwrap();
    let call = |name: &str, args: Value| {
        let reply = rpc(&api, "tools/call", json!({"name":name,"arguments":args}), &user);
        assert_ne!(reply["result"]["isError"], true, "{reply}");
        reply["result"]["structuredContent"].clone()
    };
    let catalog = call("oxinfer_catalog", json!({"model":"OmniGen2/OmniGen2"}));
    let entry = &catalog["models"][0];
    assert_eq!(entry["actions"], json!(["oxinfer_generate_image", "oxinfer_edit_image"]));
    assert!(entry["note"].as_str().unwrap().contains("mllm/"));
    let image = call("oxinfer_models", json!({"model":"omni"}));
    assert_eq!(image["models"][0]["actions"], entry["actions"]);
    let chat = call("oxinfer_models", json!({"action":"oxinfer_chat","cached":true}));
    assert_eq!(chat["total"], 1, "{chat}");
    assert_eq!(chat["models"][0]["id"], "omni-chat");

    let mut parts = vec![json!({"type":"text","text":"What is here?"})];
    if cfg!(feature = "media") {
        let png = crate::png::encode_rgb(56, 56, &[123; 56 * 56 * 3]);
        let url = format!("data:image/png;base64,{}", crate::b64::encode(&png));
        parts.push(json!({"type":"image_url","image_url":{"url":url}}));
    }
    let reply = call(
        "oxinfer_chat",
        json!({
            "model":"omni-chat","messages":[{"role":"user","content":parts}],"max_tokens":1,"temperature":0
        }),
    );
    assert!(reply["choices"][0]["message"].is_object(), "{reply}");
}

#[cfg(feature = "media")]
#[test]
fn loaded_qwen25_alias_offers_images_without_video() {
    let dir = TestDir::new("mcp-loaded-vl");
    let checkpoint = dir.join("vision");
    crate::qwen::tiny::write_dense_vl(&checkpoint).unwrap();
    let api = server(
        &dir,
        &format!("api_key=boot;threads=2;model=look={},device=cpu", checkpoint.display()),
    );
    api.models.preload().unwrap();
    let user = api.add_key(None, crate::server::KeyRole::User).unwrap();
    for key in ["boot", user.as_str()] {
        let models = |cap: &str| {
            let args = json!({"name":"oxinfer_models","arguments":{"loaded":true,"kind":"chat","capability":cap}});
            rpc(&api, "tools/call", args, key)["result"]["structuredContent"].clone()
        };
        let images = models("image-input");
        let row = &images["models"][0];
        assert_eq!(row["id"], "look", "{images}");
        assert_eq!(row["modalities"]["input"], json!(["text", "image"]));
        assert_eq!(models("video-input")["total"], 0);
        assert_eq!(models("audio-input")["total"], 0);
    }
}

#[cfg(not(feature = "media"))]
#[test]
fn panorama_requires_media_decoding() {
    let dir = TestDir::new("mcp-no-images");
    let api = server(&dir, "api_key=boot");
    let methods = rpc(&api, "tools/list", json!({}), "boot");
    assert!(
        methods["result"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .all(|t| t["name"] != "oxinfer_world")
    );
    let req = ApiRequest::post_json("/v1/images/world", "{}").with_authorization("Bearer boot");
    assert_eq!(api.handle(&req).collect().status, 501);
}

#[test]
fn zonos_small_shares_one_local_speech_model_across_mcp_and_http() {
    let dir = TestDir::new("mcp-small");
    let model = dir.join("bundle");
    crate::zonos::small::write_test_bundle(&model).unwrap();
    let whisper = dir.join("whisper");
    std::fs::create_dir(&whisper).unwrap();
    crate::whisper::tiny::write(&whisper, 2).unwrap();
    let api = server(
        &dir,
        &format!(
            "api_key=boot;model=voice={},device=cpu;model=asr={},device=cpu",
            model.display(),
            whisper.display()
        ),
    );
    let key = api.add_key(None, crate::server::KeyRole::User).unwrap();
    let call = |name: &str, args: Value| {
        let r = rpc(&api, "tools/call", json!({"name":name,"arguments":args}), &key);
        assert!(r["result"].is_object() && r["result"]["isError"] != true, "{r}");
        r["result"].clone()
    };
    let tools = rpc(&api, "tools/list", json!({}), &key);
    let properties = |name: &str| {
        &tools["result"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .find(|tool| tool["name"] == name)
            .unwrap()["inputSchema"]["properties"]
    };
    for field in [
        "generate",
        "instructions",
        "voice_reference",
        "voice_reference_text",
        "max_frames",
        "reference_cfg",
        "tag_cfg",
        "instruction_cfg",
    ] {
        assert!(properties("oxinfer_speech")[field].is_object(), "{field}");
    }
    for name in [
        "oxinfer_generate_image",
        "oxinfer_edit_image",
        "oxinfer_world",
        "oxinfer_segment",
        "oxinfer_depth",
        "oxinfer_speech",
        "oxinfer_isolate_audio",
        "oxinfer_separate_audio",
        "oxinfer_detect_speech",
        "oxinfer_detect_language",
        "oxinfer_answer_audio",
        "oxinfer_transcribe",
        "oxinfer_translate",
        "oxinfer_ocr",
    ] {
        assert_eq!(properties(name)["async"]["type"], "boolean", "{name}");
        assert_eq!(properties(name)["callback_url"]["type"], "string");
    }
    assert!(properties("oxinfer_translate")["target_language"].is_object());
    assert!(properties("oxinfer_chat")["caption"].is_object());
    let inspect = || {
        let res = call("oxinfer_models", json!({"capabilities":["text-to-audio","translation","text"]}));
        let models = res["structuredContent"]["models"].as_array().unwrap();
        assert_eq!(models.len(), 1);
        let z = &models[0];
        assert_eq!(z["id"], "voice");
        assert_eq!(z["voice_reference_text"], false);
        assert_eq!(
            z["actions"],
            json!(["oxinfer_speech", "oxinfer_transcribe", "oxinfer_translate", "oxinfer_chat"])
        );
        z["loaded"].as_bool().unwrap()
    };
    let http = |path: &str, body: Value| {
        api.handle(&ApiRequest::post_json(path, &body.to_string()).with_authorization(&format!("Bearer {key}")))
            .collect()
    };
    assert!(!inspect());
    let voices = call("oxinfer_voices", json!({"model":"voice"}));
    assert_eq!(voices["structuredContent"]["family"], "zonos3_small");
    let invalid = http(
        "/v1/chat/completions",
        json!({"model":"voice","modalities":["audio"],"messages":[{"role":"user","content":"hi"}]}),
    );
    assert_eq!(invalid.status, 400);
    assert!(!inspect());
    crate::gpu::on_cpu(|| {
        let speech = call(
            "oxinfer_speech",
            json!({"model":"voice","input":"hello","instructions":"warm","max_frames":2,"seed":37}),
        );
        let block = &speech["content"][0];
        assert_eq!(block["type"], "audio");
        let audio = crate::tts::read_wav(&crate::b64::decode(block["data"].as_str().unwrap()).unwrap()).unwrap();
        assert_eq!(audio.sample_rate, 44100);
        assert!(!audio.samples.is_empty());
        let capture = api.callbacks.capture();
        let speech = call(
            "oxinfer_speech",
            json!({"model":"voice","input":"hello","instructions":"warm","max_frames":2,"seed":37,"async":true,"callback_url":"https://hooks.example/speech"}),
        );
        let job = &speech["structuredContent"];
        assert_eq!(job["status"], "queued", "{speech}");
        let event = capture.next();
        assert_eq!(event["id"], job["id"]);
        let poll = call("oxinfer_media_job", json!({"id":job["id"]}));
        let file = &poll["structuredContent"]["result"];
        assert_eq!(file["content_type"], "audio/wav", "{poll}");
        let wav = api
            .handle(&ApiRequest::new("GET", file["download_url"].as_str().unwrap(), None, vec![]))
            .collect();
        assert_eq!(crate::b64::encode(&wav.body), block["data"]);
        for (tool, format) in [("oxinfer_transcribe", "text"), ("oxinfer_translate", "verbose_json")] {
            // Reuse the WAV from the first job without sending it to the harness.
            let submitted = call(
                tool,
                json!({
                    "model":"asr","file":file["file_id"],"language":"fr","response_format":format,
                    "callback_url":"https://hooks.example/transcript"
                }),
            );
            let id = &submitted["structuredContent"]["id"];
            assert!(id.is_string());
            let event = capture.next();
            assert_eq!(event["id"], *id);
            assert!(event.get("result").is_none());
            let poll = call("oxinfer_media_job", json!({"id":id}));
            let result = &poll["structuredContent"]["result"];
            assert!(result["text"].is_string(), "{poll}");
            if format == "text" {
                assert_eq!(result["response_format"], "text");
            } else {
                assert_eq!(result["task"], "translate");
                assert!(result["segments"].is_array());
            }
        }
        let chat = call("oxinfer_chat", json!({"model":"voice","prompt":"hi","max_tokens":2}));
        assert_eq!(chat["structuredContent"]["usage"]["prompt_tokens"], 7);
        let body = json!({"model":"voice","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"hi"},{"role":"user","content":"next"}],"max_tokens":2,"stream":true,"stream_options":{"include_usage":true}});
        let stream = http("/v1/chat/completions", body);
        assert_eq!(stream.status, 200);
        let events = String::from_utf8(stream.body).unwrap();
        assert!(events.contains("[DONE]") && events.contains("prompt_tokens"), "{events}");
        let sound = http(
            "/v1/audio/speech",
            json!({"model":"voice","input":"footsteps","generate":true,"max_tokens":2,"stream_format":"sse"}),
        );
        let events = String::from_utf8(sound.body).unwrap();
        let mut frames = 0;
        let mut done = false;
        for data in events.lines().filter_map(|line| line.strip_prefix("data: ")) {
            let event: Value = serde_json::from_str(data).unwrap();
            assert!(!done);
            assert_eq!(event["sample_rate"], audio.sample_rate);
            match event["type"].as_str() {
                Some("speech.audio.delta") => {
                    let pcm = crate::b64::decode(event["audio"].as_str().unwrap()).unwrap();
                    assert_eq!(pcm.len() % 2, 0);
                    frames += pcm.len() / 2;
                }
                Some("speech.audio.done") => done = true,
                _ => panic!("unexpected speech event: {event}"),
            }
        }
        assert!(frames > 0 && done, "{events}");
        let body = json!({"model":"voice","input":["first","second"],"max_frames":2});
        let batch = call("oxinfer_speech", body);
        let data = batch["structuredContent"]["data"].as_array().unwrap();
        assert_eq!(data.len(), 2);
        assert!(data.iter().all(|row| row["sample_rate"] == 44100));
        assert!(inspect());
    });
}

#[test]
fn profile_logging_uses_the_operators_permissions_and_session() {
    let dir = TestDir::new("mcp-profiles");
    let path = dir.path().join("model");
    crate::inkling::tiny::write_tiny(&path, 5).unwrap();
    let log = dir.path().join("learn");
    let api = server(
        &dir,
        &format!(
            "api_key=root;learn_dir={};model=org/m={},device=cpu,max_context=1024",
            log.display(),
            path.display()
        ),
    );
    let key_req = ApiRequest::post_json("/v1/keys", r#"{"name":"reader","role":"user"}"#).with_authorization("Bearer root");
    let key = send(&api, &key_req, 200);
    let user = key["key"].as_str().unwrap();
    let call = |name: &str, args: Value, key: &str| rpc(&api, "tools/call", json!({"name":name,"arguments":args}), key);
    let run = |name: &str, args: Value| {
        let v = call(name, args, "root");
        assert!(v["error"].is_null() && v["result"]["isError"] != true, "{v}");
        v["result"]["structuredContent"].clone()
    };
    assert_eq!(run("oxinfer_system", json!({}))["profiles_enabled"], true);
    assert_eq!(
        call("oxinfer_system", json!({}), user)["result"]["structuredContent"]["profiles_enabled"],
        false
    );
    let model = json!({"model":"org/m"});
    assert_eq!(run("oxinfer_profiles", model.clone())["data"], json!([]));
    for name in [
        "oxinfer_profiles",
        "oxinfer_episodes",
        "oxinfer_record_outcome",
        "oxinfer_delete_profile_adapter",
    ] {
        assert_eq!(call(name, model.clone(), user)["error"]["code"], -32602);
    }
    let chat = json!({"model":"org/m","profile":"example","profile_session":"trial+1&2","prompt":"hi","max_tokens":3});
    assert_eq!(call("oxinfer_chat", chat.clone(), user)["result"]["isError"], true);
    let mut bad = chat.clone();
    bad["profile_session"] = "line break".into();
    assert_eq!(call("oxinfer_chat", bad, "root")["result"]["isError"], true);
    let first = run("oxinfer_chat", chat.clone());
    let next = run("oxinfer_chat", chat);
    let listing = run("oxinfer_profiles", model);
    assert_eq!(listing["data"][0]["episodes"], 2, "{listing}");
    assert!(listing["data"][0].get("path").is_none());
    let mut query = json!({"model":"org/m","profile":"example","session":"trial+1&2","limit":1,"order":"asc"});
    let page = run("oxinfer_episodes", query.clone());
    assert_eq!(page["has_more"], true, "{page}");
    assert_eq!(page["last_id"], first["id"]);
    query["after"] = page["last_id"].clone();
    assert_eq!(run("oxinfer_episodes", query)["last_id"], next["id"]);
    assert_eq!(
        run("oxinfer_record_outcome", json!({"id":first["id"],"result":"good"}))["recorded"],
        1
    );
    assert_eq!(
        run("oxinfer_record_outcome", json!({"session":"trial+1&2","reward":-0.25}))["recorded"],
        1
    );
    let item = run("oxinfer_episodes", json!({"id":next["id"]}));
    assert_eq!(item["outcome"]["reward"], -0.25);
    assert!(item["prompt_tokens"].is_number());
    assert_eq!(
        call(
            "oxinfer_record_outcome",
            json!({"id":first["id"],"result":"good","outcomes":[]}),
            "root"
        )["result"]["isError"],
        true
    );
    assert_eq!(
        call("oxinfer_delete_profile_adapter", json!({"model":"org/m","profile":".."}), "root")["result"]["isError"],
        true
    );
    let adapter = api.learn.profile_dir("org/m", "example").unwrap().join("adapter");
    std::fs::create_dir_all(&adapter).unwrap();
    let remove = json!({"model":"org/m","profile":"example"});
    assert_eq!(run("oxinfer_delete_profile_adapter", remove)["deleted"], true);
    assert!(!adapter.exists());
    assert_eq!(run("oxinfer_episodes", json!({}))["data"].as_array().unwrap().len(), 2);
    let disabled = server(&dir, "api_key=root");
    assert_eq!(
        rpc(&disabled, "tools/call", json!({"name":"oxinfer_episodes"}), "root")["error"]["code"],
        -32602
    );
}

#[cfg(has_test_data)]
#[test]
fn demucs_stems_across_inline_files_and_callback_jobs() {
    let dir = TestDir::new("mcp-demucs");
    let path = dir.join("tiny.th");
    std::fs::write(&path, include_bytes!("../../../tests/data/htdemucs_tiny.th")).unwrap();
    let api = server(&dir, &format!("api_key=boot;threads=2;model=mix={},device=cpu", path.display()));
    let user = api.add_key(None, crate::server::KeyRole::User).unwrap();
    let call = |name: &str, args: Value, key: &str| rpc(&api, "tools/call", json!({"name":name,"arguments":args}), key)["result"].clone();
    let models = || call("oxinfer_models", json!({"capabilities":["source-separation"]}), &user);
    let listing = models();
    let row = &listing["structuredContent"]["models"][0];
    assert_eq!(row["id"], "mix", "{listing}");
    assert_eq!(row["kind"], "separation");
    assert_eq!(row["actions"], json!(["oxinfer_separate_audio"]));
    assert_eq!(row["loaded"], false);
    let mut samples = vec![0f32; 4096];
    samples[20] = 0.75;
    let wave = crate::tts::wav_bytes(&samples, 44100);
    let b64 = crate::b64::encode(&wave);
    let post = |mut body: Value, status| {
        body["model"] = json!("mix");
        body["file"] = json!(b64);
        send(
            &api,
            &ApiRequest::post_json("/v1/audio/separations", &body.to_string()).with_authorization(&format!("Bearer {user}")),
            status,
        )
    };
    for bad in [
        json!({"stems":[]}),
        json!({"stems":["bass","bass"]}),
        json!({"stems":"vocals","two_stems":"bass"}),
        json!({"overlap":0.99}),
        json!({"overlap":"NaN"}),
        json!({"segment":0.00001}),
        json!({"shifts":11}),
        json!({"clip_mode":"oops"}),
        json!({"pcm16":"what"}),
    ] {
        post(bad, 400);
    }
    assert_eq!(models()["structuredContent"]["models"][0]["loaded"], false);
    let direct = post(json!({"stems":["vocals"],"pcm16":true}), 200);
    assert_eq!(direct["channels"], 2);
    let voice = &direct["data"][0];
    assert_eq!(voice["stem"], "vocals");
    let expected = crate::b64::decode(voice["b64_json"].as_str().unwrap()).unwrap();
    let (pcm, rate) = crate::tts::read_wav_channels(&expected).unwrap();
    assert_eq!((pcm.len(), pcm[0].len(), rate), (2, 4096, 44100));
    let after = models();
    let row = &after["structuredContent"]["models"][0];
    assert_eq!(row["sources"], json!(["drums", "bass", "other", "vocals"]), "{row}");
    assert_eq!(row["sample_rate"], 44100);
    post(json!({"two_stems":"guitar"}), 400);
    post(json!({"segment":10}), 400);
    let tool = "oxinfer_separate_audio";
    let result = call(tool, json!({"model":"mix","file":b64,"two_stems":"vocals","pcm16":true}), &user);
    assert_eq!(result["content"][1]["type"], "audio");
    assert_eq!(result["content"][1]["data"], voice["b64_json"]);
    assert_eq!(result["structuredContent"]["data"][1]["stem"], "no_vocals");
    assert_eq!(result["structuredContent"]["data"][1]["b64_json"]["content_index"], 2);
    assert!(!result["content"][0]["text"].as_str().unwrap().contains("UklGR"));
    let refs = call(
        tool,
        json!({"model":"mix","file":b64,"file_mode":"reference","stems":["bass","vocals"],"pcm16":true}),
        &user,
    );
    let wav = &refs["structuredContent"]["data"][1];
    assert!(wav["file_id"].is_string(), "{wav}");
    assert!(wav.get("b64_json").is_none());
    let bytes = api
        .handle(&ApiRequest::new("GET", wav["download_url"].as_str().unwrap(), None, Vec::new()))
        .collect();
    assert_eq!(bytes.content_type, "audio/wav");
    assert_eq!(bytes.body, expected);
    let mut args = json!({"model":"mix","file":wav["file_id"],"stems":["drums"]});
    assert_eq!(call(tool, args.clone(), "boot")["structuredContent"]["http_status"], 404);
    let events = api.callbacks.capture();
    args["async"] = true.into();
    args["callback_url"] = "https://events.example/stems".into();
    let submitted = call(tool, args, &user);
    let job = &submitted["structuredContent"];
    assert_eq!(job["status"], "queued", "{submitted}");
    let event = events.next();
    assert_eq!(event["event"], "job.completed", "{event}");
    assert_eq!(event["id"], job["id"]);
    let poll = call("oxinfer_media_job", json!({"id":job["id"]}), &user);
    let output = &poll["structuredContent"]["result"]["data"][0];
    assert_eq!(output["stem"], "drums", "{poll}");
    assert!(output["download_url"].is_string());
    assert!(events.empty());
}

#[cfg(has_test_data)]
#[test]
fn speech_regions_with_signed_clips_and_transcription() {
    let dir = TestDir::new("mcp-vad");
    let vad = dir.join("detector");
    std::fs::create_dir_all(&vad).unwrap();
    std::fs::write(vad.join("vad.ckpt"), include_bytes!("../../../tests/data/gigaam_tiny_vad.ckpt")).unwrap();
    let asr = dir.join("whisper");
    std::fs::create_dir_all(&asr).unwrap();
    crate::whisper::tiny::write(&asr, 2).unwrap();
    let api = server(
        &dir,
        &format!(
            "api_key=boot;threads=2;model=detector={},device=cpu;model=asr={},device=cpu",
            vad.display(),
            asr.display()
        ),
    );
    let user = api.add_key(None, crate::server::KeyRole::User).unwrap();
    let call = |name: &str, args: Value, key: &str| rpc(&api, "tools/call", json!({"name":name,"arguments":args}), key)["result"].clone();
    let models = || call("oxinfer_models", json!({"capabilities":["voice-activity-detection"]}), &user);
    let rows = models();
    let row = &rows["structuredContent"]["models"][0];
    assert_eq!(row["id"], "detector", "{rows}");
    assert_eq!(row["kind"], "vad");
    assert_eq!(row["actions"], json!(["oxinfer_detect_speech"]));
    let b64 = crate::b64::encode(include_bytes!("../../../tests/data/gigaam_tiny.wav"));
    let post = |mut body: Value, status| {
        body["model"] = json!("detector");
        body["file"] = json!(b64);
        send(
            &api,
            &ApiRequest::post_json("/v1/audio/segments", &body.to_string()).with_authorization(&format!("Bearer {user}")),
            status,
        )
    };
    for bad in [
        json!({"mode":"bogus"}),
        json!({"clips":"yes"}),
        json!({"threshold":"NaN"}),
        json!({"neg_threshold":0.7}),
        json!({"pad":11}),
        json!({"mode":"chunks","max_duration":2,"pad":1}),
        json!({"clip_offset":1,"offset":2}),
        json!({"clip_limit":33}),
        json!({"min_silence_duration":-1}),
    ] {
        post(bad, 400);
    }
    assert_eq!(models()["structuredContent"]["models"][0]["loaded"], false);
    let direct = post(json!({"threshold":0,"probabilities":true,"clips":true}), 200);
    assert_eq!(direct["step_seconds"], 0.04);
    assert!(!direct["probabilities"].as_array().unwrap().is_empty());
    assert_eq!(direct["total"], 1);
    assert_eq!(direct["segments"][0]["start"], 0.0);
    assert_eq!(direct["segments"][0]["end"], direct["duration"]);
    assert!(direct["next_offset"].is_null() && direct["next_clip_offset"].is_null());
    let wav = &direct["segments"][0]["b64_json"];
    let (pcm, rate) = crate::tts::read_wav_channels(&crate::b64::decode(wav.as_str().unwrap()).unwrap()).unwrap();
    assert_eq!((pcm.len(), rate), (1, 16000));
    let tool = "oxinfer_detect_speech";
    let mut args = json!({"model":"detector","threshold":0,"file":b64,"clips":true});
    let inline = call(tool, args.clone(), &user);
    assert_eq!(inline["content"][1]["data"], *wav);
    let events = api.callbacks.capture();
    args["async"] = true.into();
    args["mode"] = "chunks".into();
    args["callback_url"] = "https://events.example/vad".into();
    let submitted = call(tool, args, &user);
    let id = &submitted["structuredContent"]["id"];
    assert!(id.is_string(), "{submitted}");
    let event = events.next();
    assert_eq!(event["event"], "job.completed", "{event}");
    assert_eq!(event["id"], *id);
    let job = call("oxinfer_media_job", json!({"id":id}), &user);
    let clip = &job["structuredContent"]["result"]["segments"][0];
    assert!(clip["file_id"].is_string(), "{job}");
    assert!(clip["download_url"].is_string() && clip.get("b64_json").is_none());
    let tr = json!({"model":"asr","file":clip["file_id"],"language":"en"});
    assert_eq!(
        call("oxinfer_transcribe", tr.clone(), "boot")["structuredContent"]["http_status"],
        404
    );
    let text = call("oxinfer_transcribe", tr, &user);
    assert!(text["structuredContent"]["text"].is_string(), "{text}");
}

#[test]
fn isolator_options_and_stored_tracks_match_inline() {
    let dir = TestDir::new("mcp-isolate");
    let path = dir.join("voice.safetensors");
    crate::voice_isolator::tiny::write(&path, true);
    let api = server(&dir, &format!("api_key=boot;threads=2;model=vi={},device=cpu", path.display()));
    let call = |name: &str, args: Value| rpc(&api, "tools/call", json!({"name":name,"arguments":args}), "boot")["result"].clone();
    let input = crate::voice_isolator::tests::signal(1200);
    let wav = crate::tts::wav_bytes_f32(&input, 1600);
    let args = json!({"model":"vi","file":crate::b64::encode(&wav),"response_format":"json","output_sample_rate":1600});
    for (k, v) in [
        ("cache_frames", json!(usize::MAX)),
        ("chunk_seconds", json!("NaN")),
        ("offline_passes", json!(0)),
        ("output_sample_rate", json!(u32::MAX)),
        ("window_frames", json!(99999)),
        ("block_frames", json!(0)),
    ] {
        let mut bad = args.clone();
        bad[k] = v;
        let req = ApiRequest::post_json("/v1/audio/isolations", &bad.to_string()).with_authorization("Bearer boot");
        send(&api, &req, 400);
    }
    let tool = "oxinfer_isolate_audio";
    let inline = call(tool, args.clone());
    assert_eq!(inline["content"][1]["type"], "audio", "{inline}");
    let mut args = args;
    args["file_mode"] = "reference".into();
    let res = call(tool, args.clone());
    let by_id = &res["structuredContent"];
    for (i, name) in ["voice", "background"].iter().enumerate() {
        let url = by_id[name]["download_url"].as_str().unwrap();
        let file = api.handle(&ApiRequest::new("GET", url, None, vec![])).collect();
        assert_eq!(file.content_type, "audio/wav");
        assert_eq!(crate::b64::encode(&file.body), inline["content"][i + 1]["data"]);
        args["output"] = json!(name);
        args["response_format"] = "wav".into();
        let single = call(tool, args.clone());
        let url = single["structuredContent"]["download_url"].as_str().unwrap();
        let raw = api.handle(&ApiRequest::new("GET", url, None, Vec::new())).collect();
        assert_eq!(file.body, raw.body);
    }
    let listing = call("oxinfer_models", json!({"model":"vi"}));
    let info = &listing["structuredContent"]["models"][0]["isolation"];
    assert_eq!(info["mode"], "streaming", "{listing}");
    assert_eq!(info["sample_rate"], 1600);
    assert!(info["lookahead_choices"].is_array() && info["default_lookahead"].is_number());
    assert!(info.get("path").is_none());
}

#[test]
fn whisper_control_and_language_routes() {
    let dir = TestDir::new("mcp-whisper-controls");
    let root = dir.join("tiny");
    std::fs::create_dir(&root).unwrap();
    crate::whisper::tiny::write(&root, 2).unwrap();
    let api = server(&dir, &format!("api_key=boot;model=w={},device=cpu;threads=2", root.display()));
    let user = api.add_key(None, crate::server::KeyRole::User).unwrap();
    let call = |name: &str, args: Value| rpc(&api, "tools/call", json!({"name":name,"arguments":args}), &user)["result"].clone();
    let b = crate::b64::encode(&crate::tts::wav_bytes(&vec![0.0; 16000], 16000));
    let post = |op: &str, mut args: Value, status| {
        args["model"] = json!("w");
        if args.get("file").is_none() {
            args["file"] = json!(b);
        }
        send(
            &api,
            &ApiRequest::post_json(&format!("/v1/audio/{op}"), &args.to_string()).with_authorization(&format!("Bearer {user}")),
            status,
        )
    };
    let rows = call("oxinfer_models", json!({"capability":"language-detection"}));
    assert_eq!(
        rows["structuredContent"]["models"][0]["transcription"]["language_detection"], true,
        "{rows}"
    );
    post("languages", json!({"top_k":101}), 400);
    post("answers", json!({}), 400);
    post("answers", json!({"prompt":"Which bird?"}), 400);
    let result = post("languages", json!({"file":[b,format!("data:audio/wav;base64,{b}")]}), 200);
    let choices = result[0]["languages"].as_array().unwrap();
    assert_eq!(choices.len(), 2);
    assert_eq!(result[1]["languages"], result[0]["languages"]);
    let p = |i: usize| choices[i]["probability"].as_f64().unwrap();
    assert!(p(0) >= p(1) && (p(0) + p(1) - 1.).abs() < 1e-6);
    let rank = call("oxinfer_detect_language", json!({"model":"w","file":b,"top_k":1}));
    assert_eq!(rank["structuredContent"]["languages"], json!([choices[0]]));
    let events = api.callbacks.capture();
    let submitted = call(
        "oxinfer_detect_language",
        json!({"model":"w","file":b,"async":true,"callback_url":"https://events.example/lang"}),
    );
    let id = &submitted["structuredContent"]["id"];
    assert!(id.is_string(), "{submitted}");
    assert_eq!(events.next()["event"], "job.completed");
    assert_eq!(
        call("oxinfer_media_job", json!({"id":id}))["structuredContent"]["result"]["language"],
        result[0]["language"]
    );
    for bad in [
        json!({"temperatures":[]}),
        json!({"temperatures":[0,0.5],"temperature":0}),
        json!({"no_speech_threshold":0.6}),
        json!({"batch_size":33}),
        json!({"compression_ratio_threshold":"NaN"}),
        json!({"suppress_tokens":[-1]}),
        json!({"max_new_tokens":449}),
        json!({"suppress_blank":"bogus"}),
        json!({"seed":-1}),
    ] {
        post("transcriptions", bad, 400);
    }
    let args = json!({"model":"w","file":b,"temperatures":[0.0,0.5],"suppress_tokens":[],"suppress_blank":false,
        "compression_ratio_threshold":2.4,"logprob_threshold":-1.0,"no_speech_threshold":0.99,"seed":123456789,
        "batch_size":1,"max_new_tokens":4,"condition_on_prev_tokens":true,"response_format":"verbose_json"});
    let direct = post("transcriptions", args.clone(), 200);
    let mcp = call("oxinfer_transcribe", args);
    assert_eq!(mcp["structuredContent"]["text"], direct["text"], "{mcp}");
    assert_eq!(mcp["structuredContent"]["segments"], direct["segments"]);
}
