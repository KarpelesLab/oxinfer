//! Admin tools for models and their files. The cluster endpoints include this
//! server even when clustering is off. The local file planner also works on
//! servers that do not serve the web UI.

use super::super::{status::CacheReport, web};
use super::{Context, failure, success, tool};
use serde_json::{Value, json};

fn operator(ctx: &Context<'_>) -> bool {
    ctx.admin && !ctx.user && ctx.req.cluster.is_none()
}

pub(super) fn tools(ctx: &Context<'_>) -> Vec<Value> {
    if !operator(ctx) {
        return Vec::new();
    }
    let text = |description: &str| json!({"type":"string", "minLength":1, "description":description});
    let source = text("Locally listed model ID, preset, hub source (org/name, org/name:QUANT or org/name/FILE), or path on the server.");
    let member = text("Member ID or name. Use \"self\" for this server.");
    let total = json!({"type":"integer","minimum":0,"description":"Optional size hint in bytes for ranking downloads. Use total from oxinfer_download_plan when all file sizes are known."});
    let id = text("ID clients will use. Omit when referring to a listed model by ID.");
    let job = text("Job ID returned as job.id by oxinfer_download_start or oxinfer_cache_verify.");
    let options = json!({
        "oneOf":[{"type":"object", "additionalProperties":{"type":["string","number","boolean"]}},
                 {"type":"array","items":{"type":"string","pattern":"^[^=]+=.*$"}}],
        "description":"Per-model options. For repeated keys or ordered LoRA stacks use a list of KEY=VALUE strings, e.g. [\"device=cpu\",\"lora=/a.safetensors\",\"lora=/b.safetensors\"]. Chat supports lookup, mtp, draft, prompt_cache, prompt_cache_gb, stream, resident_mb and expert_cache_mb where supported by the checkpoint. An object also works, e.g. {\"device\":\"cpu\",\"quant\":\"q8\"}. For Stable Diffusion use lora.ID to register a per-request adapter file or lora for a fixed merge. Optional lora_warm=ink:0.8+flat|ink premerges two registered stacks at load. Use lora_cache=2 or more for two stacks and allow enough lora_cache_mb. clip_cache=1..16 retains prompt tokens and embeddings across callers per encoder (default empty only, 0 off). Omit to keep a listed model's options."
    });
    vec![
        tool(
            "oxinfer_cache_list",
            r#"List local cache folders, including incomplete downloads and supporting components. The bytes field counts the entire folder. Components are consumed by their parent pipeline and cannot be served separately. Check oxinfer_models for usable inference IDs. Use oxinfer_cache_status for prompt caches."#,
            json!({
                "model":text("Exact repository ID or cache folder name."),
                "component":{"type":"boolean","description":"True for known supporting components only. False excludes them."},
                "query":text("Case-insensitive substring of the repository, folder, component role or parent model."),
                "offset":{"type":"integer","minimum":0,"default":0},
                "limit":{"type":"integer","minimum":1,"maximum":50,"default":10}
            }),
            &[],
            true,
        ),
        tool(
            "oxinfer_cache_status",
            r#"Read local session memory, checkpoint size, prompt reuse, batching and streamed expert cache hits, misses and stalls. Compare prompt_usage.cached_tokens with tokens during one load. Memory is the server budget estimate. Disk totals cover all local prompt directories. Matching snapshots can overlap between aliases. For live counters only try {"loaded":true,"include_disk":false}. No loads or cache changes."#,
            json!({
                "model":text("Exact local model ID."),
                "loaded":{"type":"boolean","description":"Filter by local residency."},
                "include_disk":{"type":"boolean","default":true,"description":"Scan prompt snapshots on disk. Disable for frequent polling."},
                "offset":{"type":"integer","minimum":0,"default":0},
                "limit":{"type":"integer","minimum":1,"maximum":50,"default":10}
            }),
            &[],
            true,
        ),
        tool(
            "oxinfer_clear_prompt_cache",
            r#"Remove saved prompt snapshots on this server. Ask for confirmation first. Specify exactly one model or all=true. A model must have loaded here since startup. Aliases sharing its fingerprint share snapshots. Busy sessions can save new snapshots later."#,
            json!({"model":text("Exact local model ID."),"all":{"type":"boolean","description":"Explicitly clear all local prompt snapshots."}}),
            &[],
            false,
        ),
        tool(
            "oxinfer_free_expert_cache",
            "Release cached experts in host memory on this server. Specify exactly one model or all=true. Weights stay on disk and the next inference can refill the cache.",
            json!({"model":text("Exact local model ID."),"all":{"type":"boolean","description":"Explicitly release all local expert caches."}}),
            &[],
            false,
        ),
        tool(
            "oxinfer_download_plan",
            r#"Preview a local download without fetching weights or starting a job. May read hub metadata. Returns files with size, have and cache state, total, cached_bytes, missing and free in bytes, plus fits. Unknown sizes make totals lower bounds. A changed file has a different recorded checksum even when missing is zero. Only matches confirms the record agrees with the listing. Presets plan the base model. Try {"model":"Qwen/Qwen3-0.6B"}. Use oxinfer_model_place for cluster disks and caches."#,
            json!({"model":source}),
            &["model"],
            true,
        ),
        #[cfg(feature = "hf")]
        tool(
            "oxinfer_gguf_variants",
            r#"Compare selectable GGUF weights in one hub repository. Reads one listing, or only the local cache offline. Returns models ordered by weight bytes, combining split parts. Curated means listed by oxinfer. Other filenames do not establish compatibility. Cached refers to weight files on this server. Check changed_files. Use oxinfer_download_plan on the selected model for extra projectors and drafts."#,
            json!({
                "model": text("Hub repository org/name, org/name:QUANT, or a listed alias for either."),
                "query": text("Optional substring of the quant or filename, ignoring case."),
                "cached":{"type":"boolean","description":"Filter by presence of every weight part on this server."},
                "curated":{"type":"boolean","description":"Filter by membership in the curated catalog."},
                "max_bytes":{"type":"integer","minimum":0,"description":"Maximum total weight bytes, excluding unknown sizes."},
                "offset":{"type":"integer","minimum":0,"default":0},
                "limit":{"type":"integer","minimum":1,"maximum":50,"default":10}
            }),
            &["model"],
            true,
        ),
        #[cfg(feature = "hf")]
        tool(
            "oxinfer_cache_verify",
            r#"Check this server's cached files for a hub model against available checksums. Reads hub metadata and may hash large local files. Saves verification records, never downloads or replaces weights. Pass job.id with member "self" to oxinfer_download_status. On completion check verification.wrong, missing and no_hash even if status is done. Use oxinfer_download_cancel to stop."#,
            json!({"model":text("Listed hub model ID, preset or org/name with optional :QUANT or /FILE.")}),
            &["model"],
            false,
        ),
        tool(
            "oxinfer_model_route",
            "Preview the order of servers for a fresh request for a listed model, without loading it or reserving a session. The first candidate is preferred now. Shows available sessions, queue and load states, and estimates for horizon_tokens when possible. Conversation affinity, adapters and profiles can change the order. For unlisted models use oxinfer_model_place.",
            json!({"model":text("Exact served model ID from oxinfer_models.")}),
            &["model"],
            true,
        ),
        tool(
            "oxinfer_model_place",
            r#"Rank model placement without loading or downloading. Returns load candidates and reasons, placement estimates, download.have (cached copies) and download.places (including partial bytes and disk_free). Example {"model":"Qwen/Qwen3-0.6B","purpose":"load"}."#,
            json!({"model":source,"id":id,"options":options,"total":total,
                "purpose":{"type":"string","enum":["load","request"],"description":"Rank for loading or for serving a request now. Defaults to load."}}),
            &["model"],
            true,
        ),
        tool(
            "oxinfer_download_status",
            r#"List active and recent downloads and cache checks across members. Filter by job ID and member to track progress, e.g. {"id":"dl-1","member":"self"}. Returns data with status, done and total bytes, speed, ETA and errors. Completed jobs age out after ten minutes."#,
            json!({"id":job,"member":text("Exact member ID, name or \"self\". Omit for all members.")}),
            &[],
            true,
        ),
        tool(
            "oxinfer_download_start",
            r#"Start or resume a model download to disk. Reuses a running job. Omit member for automatic placement, which refuses a duplicate already cached in the cluster. Example {"model":"Qwen/Qwen3-0.6B","member":"self"}. Pass job.id and member.id to oxinfer_download_status or oxinfer_download_cancel."#,
            json!({"model":source,"member":member,"total":total}),
            &["model"],
            false,
        ),
        tool(
            "oxinfer_download_cancel",
            r#"Request cancellation of one download, leaving partial files for resume. Use its member.id and job.id. Omitting member targets this server. Example {"id":"dl-1","member":"self"}."#,
            json!({"id":job,"member":member}),
            &["id"],
            false,
        ),
        tool(
            "oxinfer_model_load",
            r#"Register or update a model and start loading it in the background. This may download files and evict idle models. Omit member for automatic placement. Examples {"model":"Qwen/Qwen3-0.6B","id":"small","member":"self"} or {"model":"small"} for a listed model."#,
            json!({"model":source,"id":id,"options":options,"member":member}),
            &["model"],
            false,
        ),
        tool(
            "oxinfer_model_unload",
            r#"Unload a listed model or stop a pending load. Omitting member targets every member currently loading or running it. Example {"id":"small","member":"self"}. Check members for individual errors. Files and listing remain available for future requests."#,
            json!({"id":text("Listed model ID."),"member":member,
                "cancel":{"type":"boolean","description":"Also cancel in-flight requests for this model before unloading. Defaults to false."}}),
            &["id"],
            false,
        ),
    ]
}

// A missing member can broaden an unload to the whole cluster. In particular,
// an explicitly supplied empty member must never be treated as an omission.
fn validate(args: &Value) -> Result<(), String> {
    for key in ["model", "id", "member"] {
        if let Some(v) = args.get(key)
            && v.as_str().is_none_or(|s| s.trim().is_empty())
        {
            return Err(format!("{key} must be a nonempty string"));
        }
    }
    if let Some(v) = args.get("total")
        && v.as_u64().is_none()
    {
        return Err("total must be a nonnegative integer in bytes".into());
    }
    if let Some(v) = args.get("options") {
        if let Some(list) = v.as_array() {
            if !list.iter().all(|kv| {
                kv.as_str()
                    .and_then(|s| s.split_once('='))
                    .is_some_and(|(k, _)| !k.trim().is_empty())
            }) {
                return Err("ordered model options must be KEY=VALUE strings".into());
            }
            return Ok(());
        }
        let options = v.as_object().ok_or("options must be an object or a list of KEY=VALUE strings")?;
        for (key, value) in options {
            if key.trim().is_empty() || !matches!(value, Value::String(_) | Value::Bool(_) | Value::Number(_)) {
                return Err("model options need nonempty names and string, number or boolean values".into());
            }
        }
    }
    Ok(())
}

// The web planner counts known bytes, so zero missing bytes alone cannot
// establish that all files are present or that the download will fit.
fn summarize_plan(mut plan: Value) -> Value {
    let files = plan["files"].as_array().map_or(&[][..], Vec::as_slice);
    let cached: u64 = files.iter().filter_map(|f| f["have"].as_u64()).sum();
    let unknown = files.iter().filter(|f| f["size"].is_null()).count();
    plan["cached_bytes"] = json!(cached);
    plan["unknown_sizes"] = json!(unknown);
    if plan["fits"] == true && (unknown != 0 || (plan["free"].is_null() && plan["missing"] != 0)) {
        plan["fits"] = Value::Null;
    }
    plan
}

fn plan(ctx: &Context<'_>, args: &Value) -> Value {
    // The web route is absent on plain 'serve'. Use the same planner with
    // the management POST checks before any metadata lookup.
    let result = ctx
        .api
        .manage(ctx.req, true)
        .and_then(|()| web::plan(ctx.api, &web::listed_body(ctx.api, args)));
    match result {
        Err(e) => ctx.result(e.response()),
        Ok(out) => match serde_json::from_slice(&out.collect().body) {
            Ok(v) => success(summarize_plan(v)),
            Err(_) => failure("Invalid download plan from the server"),
        },
    }
}

#[cfg(feature = "hf")]
fn ggufs(ctx: &Context<'_>, args: &Value) -> Value {
    let result = ctx.api.manage(ctx.req, true).and_then(|()| web::gguf_variants(ctx.api, args));
    let (repo, rows) = match result {
        Ok(v) => v,
        Err(e) => return ctx.result(e.response()),
    };
    let query = args["query"].as_str().unwrap_or_default().trim().to_ascii_lowercase();
    let rows = rows.into_iter().filter(|row| {
        args["cached"].as_bool().is_none_or(|v| row.cached == v)
            && args["curated"].as_bool().is_none_or(|v| row.curated == v)
            && args["max_bytes"].as_u64().is_none_or(|n| row.bytes.is_some_and(|size| size <= n))
            && (query.is_empty() || row.file.to_ascii_lowercase().contains(&query))
    });
    match super::discovery::paginate(args, rows, |row| json!(row)) {
        Ok(mut page) => {
            page["repo"] = json!(repo);
            success(page)
        }
        Err(message) => failure(message),
    }
}

fn matches_job(job: &Value, args: &Value) -> bool {
    args.get("id").is_none_or(|id| job["id"] == *id)
        && args.get("member").and_then(Value::as_str).is_none_or(|name| {
            let node = &job["member"];
            match name.trim() {
                "self" | "local" | "here" => node["self"] == true,
                name => node["id"] == name || node["name"].as_str().is_some_and(|n| n.eq_ignore_ascii_case(name)),
            }
        })
}

fn status(ctx: &Context<'_>, args: &Value) -> Value {
    let response = ctx.request("GET", "/v1/cluster/downloads", &Value::Null);
    if response.status != 200 {
        return ctx.result(response);
    }
    let Ok(mut v) = serde_json::from_slice::<Value>(&response.body) else {
        return failure("Invalid download status from the server");
    };
    let Some(jobs) = v["data"].as_array_mut() else {
        return failure("Missing download list from the server");
    };
    jobs.retain(|job| matches_job(job, args));
    success(v)
}

fn cache_list(ctx: &Context<'_>, args: &Value) -> Value {
    let Ok(entries) = crate::model_cache::list(ctx.api.models.cache_dir()) else {
        return failure("Unable to read this server's model cache");
    };
    let query = args["query"].as_str().unwrap_or_default().trim().to_lowercase();
    let contains = |s: &str| s.to_lowercase().contains(&query);
    let rows = entries.iter().filter(|e| {
        args["model"].as_str().is_none_or(|m| e.repo.as_deref() == Some(m) || e.name == m)
            && args["component"].as_bool().is_none_or(|v| v == e.component.is_some())
            && (query.is_empty()
                || contains(&e.name)
                || e.repo.as_deref().is_some_and(contains)
                || e.component.is_some_and(|c| contains(c.role) || contains(c.parent)))
    });
    // Keep the server's filesystem paths private, including local file specs.
    match super::discovery::paginate(args, rows, |e| {
        let checkpoints = e.checkpoints();
        let usable = !checkpoints.is_empty();
        let listed: Vec<_> = checkpoints
            .into_iter()
            .filter(|(name, _)| !std::path::Path::new(name).starts_with(&e.path))
            .map(|(model, bytes)| json!({"model": model, "bytes": bytes}))
            .collect();
        json!({
            "name":e.name, "repo":e.repo, "bytes":e.bytes, "files":e.files, "last_used":e.last_used,
            "kind":web::cache_kind(e).filter(|_| usable), "component":e.component, "usable":usable, "checkpoints":listed
        })
    }) {
        Ok(mut page) => {
            page["scope"] = json!("local");
            success(page)
        }
        Err(message) => failure(message),
    }
}

fn cache_status(ctx: &Context<'_>, args: &Value) -> Value {
    let mut models = ctx.api.models.status();
    models.sort_by(|a, b| a.spec.id.cmp(&b.spec.id));
    let report = if args["include_disk"] == false {
        CacheReport::default()
    } else {
        CacheReport::with_disk(ctx.api, &models)
    };
    let rows = models
        .iter()
        .filter(|m| args["loaded"].as_bool().is_none_or(|v| v == m.loaded) && args["model"].as_str().is_none_or(|id| id == m.spec.id));
    match super::discovery::paginate(args, rows, |m| report.model(m)) {
        Ok(mut page) => {
            page["scope"] = json!("local");
            page["session_cache"] = json!({"bytes": ctx.api.models.session_cache_bytes(), "budget": ctx.api.models.session_cache});
            if let Some(disk) = report.disk {
                page["disk"] = disk;
            }
            success(page)
        }
        Err(message) => failure(message),
    }
}

pub(super) fn call(ctx: &Context<'_>, name: &str, args: &Value) -> Option<Value> {
    if !operator(ctx) {
        return None;
    }
    let path = match name {
        "oxinfer_cache_status" | "oxinfer_cache_list" | "oxinfer_download_plan" | "oxinfer_download_status" => None,
        #[cfg(feature = "hf")]
        "oxinfer_cache_verify" | "oxinfer_gguf_variants" => None,
        "oxinfer_clear_prompt_cache" => Some("/v1/caches/prompts/clear"),
        "oxinfer_free_expert_cache" => Some("/v1/caches/experts/free"),
        "oxinfer_download_start" => Some("/v1/cluster/downloads"),
        "oxinfer_download_cancel" => Some("/v1/cluster/downloads/cancel"),
        "oxinfer_model_route" => Some("/v1/cluster/models/route"),
        "oxinfer_model_place" => Some("/v1/cluster/models/place"),
        "oxinfer_model_load" => Some("/v1/cluster/models/load"),
        "oxinfer_model_unload" => Some("/v1/cluster/models/unload"),
        _ => return None,
    };
    if let Err(message) = validate(args) {
        return Some(failure(message));
    }
    Some(match path {
        None if name == "oxinfer_cache_list" => cache_list(ctx, args),
        None if name == "oxinfer_cache_status" => cache_status(ctx, args),
        None if name == "oxinfer_download_plan" => plan(ctx, args),
        #[cfg(feature = "hf")]
        None if name == "oxinfer_gguf_variants" => ggufs(ctx, args),
        #[cfg(feature = "hf")]
        None if name == "oxinfer_cache_verify" => {
            match ctx
                .api
                .manage(ctx.req, true)
                .and_then(|()| web::verify_here(ctx.api, &web::listed_body(ctx.api, args)))
            {
                Ok(job) => success(json!({"job": job, "member": {"id":"self","self":true}})),
                Err(e) => ctx.result(e.response()),
            }
        }
        None => status(ctx, args),
        Some(path) if name == "oxinfer_download_start" => {
            // Resolve a listed alias as for placement/load. Only the source
            // is relevant to downloading, never the listing's load options.
            let mut body = args.clone();
            body["model"] = web::listed_body(ctx.api, args)["model"].take();
            ctx.result(ctx.request("POST", path, &body))
        }
        Some(path) => ctx.result(ctx.request("POST", path, args)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::{Api, ApiRequest, ModelSpec, ServerOptions, keys::tests::TempDir};

    #[test]
    fn cached_bytes_and_partial_sizes() {
        let p = summarize_plan(json!({
            "files":[{"size":100,"have":40},{"size":null,"have":5}],
            "total":105, "missing":60, "free":80, "fits":true
        }));
        assert_eq!(p["cached_bytes"], 45);
        assert_eq!(p["unknown_sizes"], 1);
        assert!(p["fits"].is_null());
        let mut full = p;
        full["fits"] = json!(false);
        assert_eq!(summarize_plan(full)["fits"], false);
    }

    #[test]
    fn downloads_are_scoped_to_the_member_and_job() {
        let job = json!({"member":{"self":false,"id":"abcd1234","name":"node2"},"id":"dl-1"});
        assert!(matches_job(&job, &json!({})));
        assert!(matches_job(&job, &json!({"id":"dl-1","member":"abcd1234"})));
        assert!(matches_job(&job, &json!({"member":"NODE2"})));
        assert!(!matches_job(&job, &json!({"id":"dl-1","member":"self"})));
        assert!(!matches_job(&job, &json!({"id":"dl-2","member":"node2"})));
    }

    #[test]
    fn malformed_targets_never_become_automatic_or_cluster_wide() {
        for member in [json!(""), json!(" \t"), Value::Null, json!(true), json!(42)] {
            assert!(validate(&json!({"id":"listed","member":member})).is_err());
        }
        assert!(validate(&json!({"model":"listed","total":-1})).is_err());
        assert!(validate(&json!({"model":"listed","options":{"device":["cpu"]}})).is_err());
        for bad in [json!(["device"]), json!([" =cpu"]), json!([{"device":"cpu"}])] {
            assert!(validate(&json!({"model":"listed","options":bad})).is_err());
        }
        assert!(validate(&json!({"model":"listed","options":["device=cpu","lora=a","lora=b","system=a=b,c"]})).is_ok());
        assert!(validate(&json!({"model":"listed","options":{"device":"cpu","think":false,"parallel":2}})).is_ok());
    }

    fn local(dir: &TempDir, preload: bool) -> std::sync::Arc<Api> {
        let mut opts = ServerOptions::from_pairs("web=0;log=0;update_check=0;learn_dir=none").unwrap();
        let path = dir.0.join("files");
        crate::inkling::tiny::write_tiny(&path, 5).unwrap();
        let mut spec = ModelSpec::new(path.to_str().unwrap()).unwrap();
        spec.id = "listed".into();
        spec.options.push(("device".into(), "cpu".into()));
        opts.models.push(spec);
        opts.preload = preload;
        opts.cache_dir = Some(dir.0.join("cache"));
        Api::new(opts).unwrap()
    }

    #[test]
    fn listed_local_model_can_be_planned_without_the_web_ui() {
        let dir = TempDir::new("mcp-plan");
        let path = dir.0.join("files");
        let api = local(&dir, false);
        let req = ApiRequest::post_json("/mcp", "{}");
        let ctx = Context {
            api: &api,
            req: &req,
            admin: true,
            user: false,
        };
        let args = json!({"model":"listed"});
        let v = call(&ctx, "oxinfer_download_plan", &args).unwrap();
        let plan = &v["structuredContent"];
        assert_eq!(plan["model"], path.to_str().unwrap(), "{v}");
        assert_eq!(plan["local"], true);
        assert_eq!(plan["missing"], 0);
        assert_eq!(plan["cached_bytes"], 0);
        assert!(plan.get("free").is_some());
        let v = call(&ctx, "oxinfer_model_route", &args).unwrap();
        assert_eq!(v["structuredContent"]["candidates"][0]["local"], true, "{v}");
        assert_eq!(v["structuredContent"]["candidates"][0]["available"], 0, "{v}");
        assert!(api.models().iter().all(|m| !m.2));
        let v = call(&ctx, "oxinfer_model_place", &args).unwrap();
        assert_eq!(v["structuredContent"]["load"][0]["self"], true, "{v}");
        assert!(api.models().iter().all(|m| !m.2));
        let v = call(&ctx, "oxinfer_download_status", &json!({})).unwrap();
        assert_eq!(v["structuredContent"]["data"], json!([]), "{v}");
        let v = call(&ctx, "oxinfer_download_start", &json!({"model":"listed","member":"self"})).unwrap();
        assert_eq!(v["isError"], true, "{v}");
        #[cfg(feature = "hf")]
        assert_eq!(call(&ctx, "oxinfer_cache_verify", &args).unwrap()["isError"], true);
        let v = call(&ctx, "oxinfer_download_cancel", &json!({"id":"dl-missing","member":"self"})).unwrap();
        assert_eq!(v["isError"], true, "{v}");
        assert!(call(&ctx, "oxinfer_model_delete", &args).is_none());

        let user = Context {
            user: true,
            admin: false,
            ..ctx
        };
        assert!(tools(&user).is_empty());
        assert!(call(&user, "oxinfer_download_plan", &args).is_none());
        assert!(call(&user, "oxinfer_cache_verify", &args).is_none());
        assert!(call(&user, "oxinfer_gguf_variants", &args).is_none());
        assert!(call(&user, "oxinfer_model_unload", &json!({"id":"listed"})).is_none());
    }

    #[cfg(feature = "hf")]
    #[test]
    fn compare_cached_gguf_variants_without_a_hub_or_web_ui() {
        let dir = TempDir::new("mcp-ggufs");
        let api = local(&dir, false);
        let req = ApiRequest::post_json("/mcp", "{}");
        let ctx = Context {
            api: &api,
            req: &req,
            admin: true,
            user: false,
        };
        let repo = "Kujirachan/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-V2-GGUF";
        let cache = dir.0.join("cache").join(repo.replace('/', "--"));
        std::fs::create_dir_all(&cache).unwrap();
        for (q, size) in [("NVFP4", 16), ("UD-IQ2_M", 12), ("UD-IQ2_XXS", 10), ("Q8_0", 30)] {
            std::fs::write(cache.join(format!("chips-{q}.gguf")), vec![0; size]).unwrap();
        }
        let run = |mut args: Value| {
            args["model"] = json!(format!("{repo}:NVFP4"));
            crate::hf::cache_only(|| call(&ctx, "oxinfer_gguf_variants", &args).unwrap()["structuredContent"].clone())
        };
        let page = run(json!({"limit":1,"query":"iq2","cached":true}));
        assert_eq!(page["total"], 2, "{page}");
        assert_eq!(page["next_offset"], 1);
        assert_eq!(page["models"][0]["quant"], "UD-IQ2_XXS");
        assert_eq!(page["models"][0]["missing"], 0);
        assert_eq!(run(json!({"max_bytes":12,"offset":1}))["models"][0]["quant"], "UD-IQ2_M");
        assert_eq!(run(json!({"curated":true}))["total"], 3);
        assert_eq!(run(json!({"cached":false}))["total"], 0);
    }

    #[test]
    fn loading_a_resident_alias_preserves_its_options_and_unloading_keeps_it_listed() {
        let dir = TempDir::new("mcp-load");
        let api = local(&dir, true);
        let req = ApiRequest::post_json("/mcp", "{}");
        let ctx = Context {
            api: &api,
            req: &req,
            admin: true,
            user: false,
        };
        let v = call(&ctx, "oxinfer_model_load", &json!({"model":"listed","member":"self"})).unwrap();
        let r = &v["structuredContent"];
        assert_eq!(r["member"]["self"], true, "{v}");
        assert_eq!(r["load"]["state"], "ready", "{v}");

        let v = call(&ctx, "oxinfer_model_unload", &json!({"id":"listed","member":"  "})).unwrap();
        assert_eq!(v["isError"], true);
        assert!(api.models()[0].2);

        let v = call(&ctx, "oxinfer_model_unload", &json!({"id":"listed","member":"self"})).unwrap();
        assert_eq!(v["structuredContent"]["unloaded"], true, "{v}");
        let listed = api.models();
        assert_eq!(listed[0].0, "listed");
        assert!(!listed[0].2);
    }
}
