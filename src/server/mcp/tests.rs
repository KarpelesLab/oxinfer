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
    assert!(api.unload("z").unwrap());
    std::fs::remove_file(pc.join("one.oxsnap")).unwrap();
    let last = read(json!({"model":"z"}));
    assert_eq!(last["total"], 1);
    assert_eq!(last["disk"]["entries"], 2);
    assert_eq!(last["models"][0]["matching_snapshots"]["entries"], 1);
    assert!(last["models"][0]["stream"].is_null());
    assert!(last["models"][0]["prompt_usage"].is_null());
    assert!(last["models"][0]["checkpoint_bytes"].is_null());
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
    assert_eq!(ids("oxinfer_generate_image"), ["alias", "paint", "plain"]);
    assert_eq!(ids("oxinfer_edit_image"), ["alias", "layers", "paint"]);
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
}
