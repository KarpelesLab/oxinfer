//! Read-only discovery. Keep the IDs a caller may use separate from the curated catalog.
//! Build tool descriptions without inspecting hardware, reading the cache or polling peers.

use super::super::{registry, web};
use super::{Context, failure, success, tool};
use crate::advisor;
use serde_json::{Value, json};
use std::collections::BTreeMap;

pub(super) fn tools(ctx: &Context<'_>) -> Vec<Value> {
    let names: Vec<_> = super::actions::INFERENCE_ROUTES
        .iter()
        .map(|(name, _)| format!("oxinfer_{name}"))
        .collect();
    let page = json!({
        "capability":{"enum":advisor::Cap::ALL.map(advisor::Cap::as_str).as_slice()},
        "capabilities":{"type":"array","minItems":1,"items":{"type":"string","enum":advisor::Cap::ALL.map(advisor::Cap::as_str).as_slice()},"description":"Require every listed capability on one model."},
        "action":{"type":"string","enum":names,"description":"An inference tool name. Only known routes match. Use tools/list for arguments."},
        "model":{"type":"string","description":"Exact model ID."},
        "query":{"type":"string","description":"Case-insensitive substring of the ID, kind, capability or catalog description."},
        "kind":{"type":"string","description":"Model kind, e.g. chat, image, embedding, video."},
        "offset":{"type":"integer","minimum":0,"default":0},
        "limit":{"type":"integer","minimum":1,"maximum":50,"default":10}
    });
    let flag = json!({"type":"boolean"});
    let cached = json!({"type":"boolean","description":"Files detected on this node, including the requested GGUF quant. Completeness is checked at load time."});
    let mut models = page.clone();
    models["loaded"] = flag.clone();
    models["has_loras"] =
        json!({"type":"boolean","description":"Whether the model advertises any per-request Stable Diffusion adapters in lora_ids."});
    models["lora_id"] = json!({"type":"string","minLength":1,"description":"Require this exact ID in the model's lora_ids."});
    models["compact"] = json!({"type":"boolean","default":false,
        "description":"Omit cluster and local details. Resolve each model's action_set in the page's action_sets. Locations use unique member names or IDs."});
    models["min_context"] =
        json!({"type":"integer","minimum":1,"description":"Minimum advertised conversation length in tokens. Excludes unknown limits."});
    models["video_pipeline"] = json!({"enum":["h3","ltx","joi","magi2-preview",crate::longcat_avatar::PIPELINE],"description":"Video pipeline behind a served ID, including aliases."});
    models["sort"] = json!({"enum":["id","availability"],"default":"id","description":"Availability prefers usable models, then loaded, then downloaded. Ties use ID order."});
    if ctx.admin || ctx.user {
        models["cached"] = cached.clone();
        models["member"] = json!({"type":"string","minLength":1,"description":"Cluster member ID or unique name. Require a cached, loading or loaded copy there. With loaded=true require residency there. Does not force routing."});
        models["downloaded"] = json!({"type":"boolean","description":"Present here or reported available on a peer or cluster member."});
        models["usable"] = json!({"type":"boolean","description":"Listed or routable on demand. A listed model may need a download."});
    }
    let mut out = vec![
        tool(
            "oxinfer_models",
            "Find inference IDs by action and advertised capabilities. capabilities_source=catalog marks a preview, refined when loaded. Check usable for routing.",
            models,
            &[],
            true,
        ),
        tool(
            "oxinfer_system",
            "Show caller permissions and server capabilities. Administrators also see RAM, GPUs, cache disk space and cluster resources in bytes.",
            json!({}),
            &[],
            true,
        ),
    ];
    let mut catalog = page;
    catalog["family"] =
        json!({"type":"string","description":"Exact family ID or name, ignoring case. Compare alternate formats of one model."});
    catalog["moe"] = flag.clone();
    catalog["servable"] =
        json!({"type":"boolean","description":"The server implements this model type. Does not imply local availability."});
    catalog["max_download_gb"] = json!({"type":"number","minimum":0});
    if ctx.admin {
        catalog["cached"] = cached;
        catalog["max_memory_gb"] = json!({"type":"number","minimum":0,"description":"At most this estimated memory for one variant satisfying all execution filters."});
        catalog["min_decode_tok_s"] =
            json!({"type":"number","minimum":0,"description":"Minimum estimated text decode speed. Excludes variants without estimates."});
        catalog["family_pick"] =
            json!({"type":"boolean","description":"Whether this checkpoint is the advisor's recommendation in its family on this server."});
        catalog["runs_on"] = json!({"enum":["gpu","cpu","memory","streamed","over-budget","catalog-only"]});
        catalog["fits"] = json!({"type":"boolean","description":"At least one variant fits in memory on this machine, per the advisor."});
    }
    out.push(tool(
        "oxinfer_catalog",
        "Search curated model descriptions, including checkpoints unavailable here. Combine filters to narrow results. Only administrators see cache, disk and execution estimates. Use oxinfer_models for inference IDs.",
        catalog, &[], true,
    ));
    out
}

pub(super) fn call(ctx: &Context<'_>, name: &str, args: &Value) -> Option<Value> {
    let result = match name {
        "oxinfer_models" => models(ctx, args),
        "oxinfer_system" => system(ctx),
        "oxinfer_catalog" => catalog(ctx, args),
        _ => return None,
    };
    Some(match result {
        Ok(data) => success(data),
        Err(message) => failure(message),
    })
}

type Result = std::result::Result<Value, &'static str>;

fn get(ctx: &Context<'_>, path: &str) -> Result {
    let response = ctx.request("GET", path, &Value::Null);
    if response.status != 200 {
        return Err("Unable to read the model list with these credentials.");
    }
    serde_json::from_slice(&response.body).map_err(|_| "Invalid model list.")
}

fn array<'a>(v: &'a Value, key: &str) -> &'a [Value] {
    v[key].as_array().map_or(&[], Vec::as_slice)
}

fn matches(args: &Value, key: &str, actual: &Value) -> bool {
    args.get(key).is_none_or(|v| v == actual)
}

fn matches_search(args: &Value, query: &str, row: &Value) -> bool {
    let id = row.get("id").unwrap_or(&row["model"]);
    if !matches(args, "model", id)
        || args.get("action").is_some_and(|action| !array(row, "actions").contains(action))
        || args
            .get("member")
            .is_some_and(|member| !on_member(row, member, args["loaded"].as_bool()))
        || !(matches(args, "kind", &row["kind"]) || row.get("server_kind").is_some_and(|k| matches(args, "kind", k)))
    {
        return false;
    }
    if !query.is_empty()
        && !["id", "model", "family_name", "kind", "server_kind", "packaging", "note"]
            .iter()
            .any(|k| row[*k].as_str().is_some_and(|s| s.to_lowercase().contains(query)))
        && !array(row, "capabilities")
            .iter()
            .any(|v| v.as_str().is_some_and(|s| s.to_lowercase().contains(query)))
    {
        return false;
    }
    true
}

// Apply filters before paging. Both the offset and the page end may exceed the length.
fn page<'a>(args: &Value, rows: impl Iterator<Item = &'a Value>) -> Result {
    let query = args["query"].as_str().unwrap_or("").trim().to_lowercase();
    paginate(args, rows.filter(|row| matches_search(args, &query, row)), Value::clone)
}

// Only read live counters or copy metadata for the requested page.
pub(super) fn paginate<T>(args: &Value, rows: impl Iterator<Item = T>, render: impl Fn(T) -> Value) -> Result {
    let offset = args
        .get("offset")
        .map_or(Some(0), Value::as_u64)
        .ok_or("offset must be a nonnegative integer")?;
    let limit = args
        .get("limit")
        .map_or(Some(10), Value::as_u64)
        .filter(|v| (1..=50).contains(v))
        .ok_or("limit must be between 1 and 50")?;
    let mut models = Vec::new();
    let mut total = 0u64;
    for row in rows {
        if total >= offset && (models.len() as u64) < limit {
            models.push(render(row));
        }
        total += 1;
    }
    let end = offset.saturating_add(limit);
    Ok(json!({"models":models,"total":total,"offset":offset,"next_offset":(end < total).then_some(end)}))
}

// Only the two authenticated lists determine which IDs a key may see. In particular, never
// infer rights from an ID in the catalog, or pass through profiles, load options or job data.
fn visible(id: &str, admin: bool) -> bool {
    if id.contains("://") || id.contains(['=', '?', '#']) || id.chars().any(char::is_control) {
        return false;
    }
    if admin {
        return true;
    }
    if id.contains('/') {
        return registry::auto_name(id);
    }
    // A served alias can coincide with a directory in the server's working
    // directory. Looking it up on disk would hide valid API names.
    !id.is_empty() && !id.starts_with(['.', '~']) && !id.contains(['\\', '@'])
}

fn cluster(ctx: &Context<'_>, models: bool) -> Result {
    if ctx.admin || ctx.user {
        get(
            ctx,
            if models {
                "/v1/cluster/models?view=inventory"
            } else {
                "/v1/cluster/models?view=members"
            },
        )
    } else {
        Ok(Value::Null)
    }
}

fn members(list: &Value, admin: bool) -> Value {
    let rows: Vec<_> = array(list, "members")
        .iter()
        .map(|m| {
            let mut row = json!({"id":m["id"],"name":m["name"],"self":m["self"],"state":m["state"]});
            if admin {
                for key in [
                    "version",
                    "backend",
                    "device",
                    "budget",
                    "free",
                    "disk_free",
                    "disk_total",
                    "auto_models",
                ] {
                    row[key] = m[key].clone();
                }
            }
            row
        })
        .collect();
    json!({"enabled":list["enabled"],"self":list["self"],"members":rows})
}

fn inventory(served: &Value, cluster: &Value, admin: bool) -> BTreeMap<String, Value> {
    let mut rows = BTreeMap::new();
    for m in array(served, "data") {
        let Some(id) = m["id"].as_str().filter(|id| visible(id, admin)) else {
            continue;
        };
        let mut row = json!({"id":id,"kind":m["kind"],"listed":true,"usable":true,"loaded":m["loaded"]==true});
        for field in [
            "world_mode",
            "control_type",
            "lora_ids",
            "systemone",
            "audio_out",
            "isolation",
            "sd",
            "sources",
            "sample_rate",
            "segment",
            "voice_reference_text",
            "transcription",
            "video_pipeline",
            "capabilities",
            "capabilities_source",
            "modalities",
            "runtime",
            "context_length",
            "max_options",
        ] {
            if !m[field].is_null() {
                row[field] = m[field].clone();
            }
        }
        rows.insert(id.to_owned(), row);
    }
    for m in array(cluster, "models") {
        let Some(id) = m["id"].as_str().filter(|id| visible(id, admin)) else {
            continue;
        };
        let row = rows
            .entry(id.to_owned())
            .or_insert_with(|| json!({"id":id,"listed":m["listed"],"usable":m["usable"]}));
        for field in ["kind", "world_mode", "video_pipeline", "state", "audio_out", "systemone"] {
            if !m[field].is_null() {
                row[field] = m[field].clone();
            }
        }
        if row["max_options"].is_null()
            && let Some(limit) = m["max_options"].as_u64()
        {
            row["max_options"] = json!(limit);
        }
        // Preserve explicit restrictions of a served alias over disk defaults.
        let refined = row["capabilities_source"] == "catalog" && m["capabilities_source"] != "catalog" && !array(m, "loaded").is_empty();
        if (!row["capabilities"].is_array() || refined) && m["capabilities"].is_array() {
            for field in [
                "capabilities",
                "capabilities_source",
                "isolation",
                "sd",
                "sources",
                "sample_rate",
                "segment",
                "voice_reference_text",
                "transcription",
                "control_type",
                "context_length",
                "runtime",
            ] {
                if !m[field].is_null() {
                    row[field] = m[field].clone();
                } else if refined && let Some(object) = row.as_object_mut() {
                    object.remove(field);
                }
            }
        }
        if !row["lora_ids"].is_array() && m["lora_ids"].is_array() {
            row["lora_ids"] = m["lora_ids"].clone();
        }
        row["loaded"] = json!(row["loaded"] == true || !array(m, "loaded").is_empty());
        for (field, key) in [("loaded", "loaded_on"), ("loading", "loading_on"), ("disk", "cached_on")] {
            row[key] = json!(array(m, field).iter().filter_map(|n| n["id"].as_str()).collect::<Vec<_>>());
        }
        row["cached"] = json!(array(m, "disk").iter().any(|n| n["self"] == true));
        if admin && row["cached"] == true && m["checkpoint_bytes"].is_u64() {
            row["checkpoint_bytes"] = m["checkpoint_bytes"].clone();
        }
        row["downloaded"] = json!(!array(m, "disk").is_empty());
    }
    rows
}

// Report routes separately from optional model capabilities. For example,
// text chat works without a vision projector, but image editing needs a
// pipeline that actually supports it. Never infer either from an alias.
fn actions(kind: Option<&str>, caps: &[advisor::Cap], world: Option<&str>, fermion: bool) -> Value {
    use advisor::Cap::*;
    let can = |c| caps.contains(&c);
    match kind {
        Some("chat") if fermion => json!(["oxinfer_chat"]),
        Some("chat") if can(Choice) && can(Decisions) => json!(["oxinfer_decide"]),
        Some("chat") if can(Decisions) && !can(Text) => json!(["oxinfer_systemone"]),
        Some("chat") => {
            let mut names = vec![
                "oxinfer_chat",
                "oxinfer_messages",
                "oxinfer_responses",
                "oxinfer_complete",
                "oxinfer_tokenize",
                "oxinfer_detokenize",
                "oxinfer_count_tokens",
            ];
            if can(Decisions) {
                names.push("oxinfer_decide");
            }
            if can(TextToSpeech) {
                names.push("oxinfer_speech");
            }
            json!(names)
        }
        // Every embedding backend also scores documents via vector similarity.
        Some("embedding") => json!(["oxinfer_embeddings", "oxinfer_rerank"]),
        Some("rerank") => json!(["oxinfer_rerank"]),
        Some("image") => {
            let mut names = Vec::new();
            if can(Text) {
                names.push("oxinfer_chat");
            }
            if world == Some("text") || (world.is_none() && (can(TextToImage) || can(Control))) {
                names.push("oxinfer_generate_image");
            }
            if matches!(world, Some("image" | "scene" | "sky"))
                || (world.is_none()
                    && [ImageToImage, ImageEdit, Inpainting, Upscaling, LayerDecomposition]
                        .into_iter()
                        .any(can))
            {
                names.push("oxinfer_edit_image");
            }
            json!(names)
        }
        Some("transcription") if can(Embeddings) => {
            if can(SpeechToText) || can(EmotionRecognition) {
                json!(["oxinfer_transcribe", "oxinfer_embeddings"])
            } else {
                json!(["oxinfer_embeddings"])
            }
        }
        Some("transcription") => {
            let mut names = vec!["oxinfer_transcribe"];
            for (cap, action) in [
                (Translation, "oxinfer_translate"),
                (LanguageDetection, "oxinfer_detect_language"),
                (AudioQuestionAnswering, "oxinfer_answer_audio"),
            ] {
                if can(cap) {
                    names.push(action);
                }
            }
            json!(names)
        }
        Some("speech") if can(SpeechToText) => {
            let mut names = vec!["oxinfer_speech", "oxinfer_transcribe"];
            if can(Translation) {
                names.push("oxinfer_translate");
            }
            if can(Text) {
                names.push("oxinfer_chat");
            }
            json!(names)
        }
        Some("speech") if can(SpeechToSpeech) => json!(["oxinfer_chat"]),
        Some("speech") => json!(["oxinfer_speech"]),
        Some("isolation") => json!(["oxinfer_isolate_audio"]),
        Some("vad") => json!(["oxinfer_detect_speech"]),
        Some("separation") => json!(["oxinfer_separate_audio"]),
        Some("depth") if cfg!(feature = "media") => json!(["oxinfer_depth", "oxinfer_world"]),
        Some("depth") => json!(["oxinfer_depth"]),
        Some("segmentation") => json!(["oxinfer_segment"]),
        Some("ocr") => json!(["oxinfer_ocr"]),
        Some("computer-use") if can(ComputerUse) => json!(["oxinfer_cua_act"]),
        Some("video") => json!(["oxinfer_generate_video"]),
        _ => json!([]),
    }
}

fn on_member(row: &Value, member: &Value, loaded: Option<bool>) -> bool {
    let resident = array(row, "loaded_on").contains(member);
    loaded.is_none_or(|want| resident == want)
        && (resident || ["loading_on", "cached_on"].iter().any(|field| array(row, field).contains(member)))
}

// All execution constraints must hold on one and the same variant.
// A model with only a fast GPU variant and a small CPU variant must
// not be returned as a small fast GPU model.
fn variant_matches(args: &Value, row: &Value) -> bool {
    if ["runs_on", "max_memory_gb", "min_decode_tok_s"]
        .iter()
        .all(|k| args.get(k).is_none())
    {
        return true;
    }
    array(row, "variants").iter().any(|v| {
        matches(args, "runs_on", &v["runs_on"])
            && args["max_memory_gb"]
                .as_f64()
                .is_none_or(|max| v["memory_gb"].as_f64().is_some_and(|g| g <= max))
            && args["min_decode_tok_s"]
                .as_f64()
                .is_none_or(|min| v["decode_tok_s"].as_f64().is_some_and(|t| t >= min))
    })
}

fn validate_capabilities(args: &Value) -> std::result::Result<(), &'static str> {
    if array(args, "capabilities")
        .iter()
        .any(|v| v.as_str().and_then(advisor::Cap::parse).is_none())
    {
        return Err("Unknown capability in capabilities.");
    }
    Ok(())
}

// Use only what the caller can already see in the model list. The
// curated checkpoint may support more than the installed components.
fn advertised(args: &Value, row: &Value) -> bool {
    let caps = array(row, "capabilities");
    args.get("capability").is_none_or(|v| caps.contains(v))
        && array(args, "capabilities").iter().all(|v| caps.contains(v))
        && args["has_loras"]
            .as_bool()
            .is_none_or(|want| want != array(row, "lora_ids").is_empty())
        && args.get("lora_id").is_none_or(|id| array(row, "lora_ids").contains(id))
        && matches(args, "video_pipeline", &row["video_pipeline"])
        && args["min_context"]
            .as_u64()
            .is_none_or(|n| row["context_length"].as_u64().is_some_and(|limit| limit >= n))
}

fn served_page(args: &Value, rows: &BTreeMap<String, Value>) -> Result {
    let mut candidates: Vec<_> = rows
        .values()
        .filter(|row| {
            ["downloaded", "cached", "usable"].iter().all(|k| matches(args, k, &row[*k]))
                && (args.get("member").is_some() || matches(args, "loaded", &row["loaded"]))
                && advertised(args, row)
        })
        .collect();
    if args["sort"] == "availability" {
        candidates.sort_by_key(|row| {
            let resident = args
                .get("member")
                .map_or_else(|| row["loaded"] == true, |m| array(row, "loaded_on").contains(m));
            (row["usable"] != true, !resident, row["downloaded"] != true)
        });
    }
    page(args, candidates.into_iter())
}

// Compact labels must round-trip through the member filter. An ID wins
// over a name, and duplicate or blank names keep their original IDs.
fn member_names(cluster: &Value) -> BTreeMap<&str, &str> {
    let nodes = array(cluster, "members");
    let mut counts = BTreeMap::new();
    for node in nodes {
        for key in ["name", "id"] {
            if let Some(s) = node[key].as_str() {
                *counts.entry(s).or_insert(0usize) += 1;
            }
        }
    }
    nodes
        .iter()
        .filter_map(|node| {
            let id = node["id"].as_str()?;
            let name = node["name"].as_str()?;
            (!name.trim().is_empty() && counts[name] == 1).then_some((id, name))
        })
        .collect()
}

fn inventory_page(args: &Value, rows: &BTreeMap<String, Value>, cluster: &Value, admin: bool) -> Result {
    let compact = args["compact"] == true;
    let labels = member_names(cluster);
    let mut filters = args.clone();
    if let Some(member) = args["member"].as_str()
        && let Some((id, _)) = labels.iter().find(|(_, label)| **label == member)
    {
        filters["member"] = json!(id);
    }
    let mut data = served_page(&filters, rows)?;
    if !compact {
        if !cluster.is_null() {
            data["cluster"] = members(cluster, admin);
        }
        return Ok(data);
    }

    // Group by the exact action list. Even two chat models may route to
    // different tools. Only include sets actually used on this page.
    let mut sets = Vec::<Value>::new();
    for model in data["models"].as_array_mut().unwrap() {
        let fields = model.as_object_mut().unwrap();
        let actions = fields.remove("actions").unwrap_or_else(|| json!([]));
        let index = sets.iter().position(|set| set == &actions).unwrap_or_else(|| {
            sets.push(actions);
            sets.len() - 1
        });
        fields.insert("action_set".into(), json!(index));
        for key in ["local", "state", "modalities", "checkpoint_bytes"] {
            fields.remove(key);
        }
        for key in ["loaded_on", "loading_on", "cached_on"] {
            if let Some(nodes) = fields.get_mut(key).and_then(Value::as_array_mut) {
                if nodes.is_empty() {
                    fields.remove(key);
                    continue;
                }
                for node in nodes {
                    if let Some(label) = node.as_str().and_then(|id| labels.get(id)) {
                        *node = json!(label);
                    }
                }
            }
        }
    }
    data["action_sets"] = Value::Array(sets);
    Ok(data)
}

fn models(ctx: &Context<'_>, args: &Value) -> Result {
    validate_capabilities(args)?;
    let served = get(ctx, "/v1/models")?;
    let mut cluster = cluster(ctx, true)?;
    let local: BTreeMap<_, _> = if cluster.is_null() {
        BTreeMap::new()
    } else {
        ctx.api.models.status().into_iter().map(|s| (s.spec.id.clone(), s)).collect()
    };
    // A cluster advertisement can outlive a local file. Recheck the required
    // pipeline components or GGUF shards before reporting a local copy.
    let mut files = crate::model_cache::QuantFiles::default();
    if let Some(models) = cluster.get_mut("models").and_then(Value::as_array_mut) {
        models.retain_mut(|m| {
            let Some(id) = m["id"].as_str() else { return false };
            let source = local.get(id).map_or(id, |s| s.spec.source.as_str());
            let pipeline = crate::model_cache::bundle(source);
            if (pipeline.is_none() && !source.contains(':') && !crate::demucs::is_model_name(source))
                || !array(m, "disk").iter().any(|n| n["self"] == true)
                || !registry::auto_name(source)
            {
                return true;
            }
            let cache = ctx.api.models.cache_dir();
            if let Some(pipeline) = pipeline {
                if crate::model_cache::folder_of(source, cache).is_some_and(|dir| pipeline.ready(&dir)) {
                    return true;
                }
            } else if crate::demucs::is_model_name(source) {
                if crate::model_cache::folder_of(source, cache)
                    .and_then(|dir| crate::demucs::cached_bytes(&dir, source))
                    .is_some()
                {
                    return true;
                }
            } else if let Some(name) = crate::gigaam::config::cdn_name(source) {
                if crate::model_cache::folder_of(source, cache).is_some_and(|dir| crate::gigaam::config::cdn_ready(&dir, name)) {
                    return true;
                }
            } else if let Some((repo, quant)) = source.split_once(':')
                && !repo.contains("..")
                && let Some((_, bytes)) = files.find(repo, quant, cache)
            {
                if ctx.admin {
                    m["checkpoint_bytes"] = json!(bytes);
                }
                return true;
            }
            m["disk"].as_array_mut().unwrap().retain(|n| n["self"] != true);
            if m["state"] == "disk_here" {
                let elsewhere = !array(m, "disk").is_empty();
                if !elsewhere && m["listed"] != true {
                    return false;
                }
                m["state"] = json!(if elsewhere { "disk" } else { "listed" });
            }
            true
        });
    }
    let mut rows = inventory(&served, &cluster, ctx.admin);
    for (id, row) in &mut rows {
        // Match exact curated sources only. Never expose a local source
        // path, a private repo name or an administrator's load options.
        let source = local
            .get(id)
            .map(|s| s.spec.source.as_str())
            .or_else(|| (row["listed"] == false).then_some(id.as_str()));
        let model = source.filter(|s| !s.starts_with('/') && s.contains('/')).and_then(advisor::lookup);
        if row["kind"].is_null()
            && let Some(kind) = model.and_then(web::catalog_kind)
        {
            row["kind"] = json!(kind);
        }
        let kind = row["kind"].as_str();
        let advertised;
        let caps = if row["capabilities"].is_array() {
            advertised = array(row, "capabilities")
                .iter()
                .filter_map(Value::as_str)
                .filter_map(advisor::Cap::parse)
                .collect::<Vec<_>>();
            &advertised[..]
        } else {
            model.map_or(&[][..], |m| m.caps)
        };
        let caps = if row["systemone"] == true {
            &[advisor::Cap::Decisions][..]
        } else {
            caps
        };
        row["actions"] = actions(kind, caps, row["world_mode"].as_str(), row["runtime"] == "fermion");
    }
    if !cluster.is_null() {
        // A configured peer may serve models without being a cluster member.
        for (id, row) in &mut rows {
            if ctx.admin
                && let Some(s) = local.get(id)
            {
                // Only report observed capabilities. A model's architecture alone says
                // nothing about whether, for example, its vision projector was loaded.
                row["local"] = json!({
                    "loaded":s.loaded,"busy":s.busy,"memory":s.bytes,"vram":s.vram,
                    "device":s.details.as_ref().and_then(|d|d.device.as_deref()).map(crate::gpu::device_now),
                    "capabilities":s.caps.filter(|_| s.kind == Some(registry::Kind::Chat) && row["systemone"] != true).map(|c|json!({
                        "image-input":c.vision,
                        "video-input":array(row,"capabilities").iter().any(|v|v=="video-input"),
                        "audio-input":array(row,"capabilities").iter().any(|v|v=="audio-input"),
                        "thinking":c.thinking,"tools":c.tools,"context":c.context
                    }))
                });
            }
            if row["cached"].is_null() {
                row["cached"] = json!(false);
            }
            row["downloaded"] = json!(row["downloaded"] == true || ctx.api.peers.has_downloaded(id));
        }
    }
    inventory_page(args, &rows, &cluster, ctx.admin)
}

// The web UI is optional. Its catalog uses the same cache and advisor regardless of whether
// the listener serves the UI. A temporary state neither starts the UI nor runs its updater.
fn with_platform(ctx: &Context<'_>, f: impl FnOnce(&web::WebState) -> Value) -> Value {
    match &ctx.api.web {
        Some(w) => f(w),
        None => f(&web::WebState::new(&ctx.api.opts)),
    }
}

fn system(ctx: &Context<'_>) -> Result {
    let role = if ctx.admin {
        "admin"
    } else if ctx.user {
        "user"
    } else {
        "anonymous"
    };
    let mut data = json!({
        "version": env!("CARGO_PKG_VERSION"),
        "role":role,
        "admin":ctx.admin,
        "catalog":true,
        "catalog_hardware":ctx.admin,
        "downloaded_only":ctx.user,
        "temporary_files":crate::server::files::limits(ctx.api,ctx.req),
        "media_jobs":crate::server::files::jobs::limits(ctx.api,ctx.req),
        "job_callbacks":ctx.api.callbacks.policy(),
        "profiles_enabled":ctx.profiles_enabled(),
        "response_storage":crate::server::openai::responses::store::available(ctx.api,ctx.req),
        "inference":"Use IDs from oxinfer_models. Filter by action and check the actions array for suggested tools. An empty array means no known route."
    });
    if ctx.admin || ctx.user {
        data["cluster"] = members(&cluster(ctx, false)?, ctx.admin);
    }
    if ctx.admin {
        data["auto_models"] = json!(ctx.api.may_admit(ctx.req));
        data["build"] = json!({"hub":cfg!(feature="hf"),"gpu":cfg!(feature="gpu"),"media":cfg!(feature="media")});
        data["machine"] = with_platform(ctx, |w| {
            let platform = w.platform();
            let disk = crate::model_cache::disk_space(ctx.api.models.cache_dir());
            let accelerators = advisor::accelerators(platform, crate::platform::DevicePref::Auto);
            json!({
                "platform":platform.summary(),
                "cores":platform.cpu.cores,
                "memory":platform.cpu.memory_bytes,
                "memory_available":crate::platform::available_memory(),
                "memory_budget":ctx.api.models.budget(),
                "disk_free":disk.map(|d|d.0),
                "disk_total":disk.map(|d|d.1),
                "accelerators":accelerators.iter().map(|a|{
                    let mut v = a.to_json();
                    // Backend error strings may contain filesystem paths.
                    v.as_object_mut().unwrap().remove("status");
                    v
                }).collect::<Vec<_>>(),
            })
        });
    }
    Ok(data)
}

// Public descriptions must not leak host state, even through filter
// counts. Build them once from static metadata, never the live catalog.
fn public_catalog() -> &'static [Value] {
    static ROWS: std::sync::OnceLock<Vec<Value>> = std::sync::OnceLock::new();
    ROWS.get_or_init(|| {
        let names = advisor::family_names(advisor::CATALOG.iter());
        advisor::CATALOG
            .iter()
            .map(|m| {
                let kind = web::catalog_kind(m);
                let family = advisor::family_id(m);
                let mut row = json!({
                    "model":m.repo,"family":family,"family_name":names[&family],"kind":m.kind.as_str(),
                    "actions":actions(kind,m.caps,None,false),
                    "server_kind":kind,"servable":kind.is_some(),"derivative":advisor::derivative(m),
                    "packaging":advisor::packaging(m),"params_b":m.params_b,"moe":m.moe,
                    "capabilities":m.caps.iter().map(|c|c.as_str()).collect::<Vec<_>>(),
                    "note":m.note,"download_gb":m.download_gb
                });
                if let Some(sd) = registry::SdKind::catalog(m) {
                    row["sd"] = sd.describe();
                }
                row
            })
            .collect()
    })
}

fn fits(variant: &Value) -> bool {
    matches!(variant["runs_on"].as_str(), Some("gpu" | "cpu" | "memory"))
}

// Use the web catalog's cache status and recompute disk shortage accordingly.
// cache_bytes likewise covers the entire repository, not just the selected GGUF.
fn normalize(model: &mut Value, free: Option<f64>) {
    let cached = model["cached"] == true;
    let short = free
        .zip(model["download_gb"].as_f64())
        .and_then(|(free, size)| (!cached && size > free).then_some(size - free));
    if let Some(row) = model.as_object_mut() {
        row.remove("on_disk");
        if let Some(bytes) = row.remove("cache_bytes") {
            row.insert("repository_bytes".into(), bytes);
        }
    }
    model["disk_short_gb"] = json!(short);
    model["fits"] = json!(array(model, "variants").iter().any(fits));
}

pub(super) fn catalog(ctx: &Context<'_>, args: &Value) -> Result {
    validate_capabilities(args)?;
    let caps = array(args, "capabilities");
    let mut info = json!({"scope":"Curated catalog. A listing does not imply the model is downloaded, configured or running."});
    let selected = |row: &Value| {
        matches(args, "moe", &row["moe"])
            && matches(args, "servable", &row["servable"])
            && args["family"].as_str().is_none_or(|want| {
                ["family", "family_name"]
                    .iter()
                    .any(|key| row[*key].as_str().is_some_and(|f| f.eq_ignore_ascii_case(want)))
            })
            && caps.iter().all(|cap| array(row, "capabilities").contains(cap))
            && args.get("capability").is_none_or(|cap| array(row, "capabilities").contains(cap))
            && args["max_download_gb"]
                .as_f64()
                .is_none_or(|max| row["download_gb"].as_f64().is_some_and(|n| n <= max))
    };
    let live;
    let rows = if ctx.admin {
        // Apply static constraints first. Survey each matching family in
        // full, otherwise filtering by a derivative could make it the pick.
        let query = args["query"].as_str().unwrap_or("").trim().to_lowercase();
        let families: std::collections::HashSet<_> = public_catalog()
            .iter()
            .filter(|row| selected(row) && matches_search(args, &query, row))
            .filter_map(|row| row["family"].as_str())
            .collect();
        let entries: Vec<_> = public_catalog()
            .iter()
            .zip(advisor::CATALOG)
            .filter(|(row, _)| row["family"].as_str().is_some_and(|f| families.contains(f)))
            .collect();
        let mut catalog = with_platform(ctx, |w| {
            web::catalog_for(ctx.api, w, entries.iter().map(|(_, entry)| *entry), false)
        });
        let free = catalog["hardware"]["disk_free_gb"].as_f64();
        info["disk_free_gb"] = json!(free);
        info["memory_budget_gb"] = catalog["hardware"]["memory_budget_gb"].take();
        info["calibrated"] = catalog["calibrated"].take();
        let mut rows = catalog["models"].as_array_mut().map(std::mem::take).unwrap_or_default();
        for (model, (description, entry)) in rows.iter_mut().zip(entries) {
            debug_assert_eq!(model["model"], entry.repo);
            model["actions"] = description["actions"].clone();
            normalize(model, free);
        }
        live = rows;
        &live[..]
    } else {
        public_catalog()
    };
    let mut data = page(
        args,
        rows.iter().filter(|row| {
            selected(row)
                && matches(args, "cached", &row["cached"])
                && matches(args, "family_pick", &row["family_pick"])
                && variant_matches(args, row)
                && matches(args, "fits", &row["fits"])
        }),
    )?;
    data["catalog"] = info;
    Ok(data)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::{Api, ApiRequest, ServerOptions};

    #[test]
    fn model_and_member_projection_drops_management_fields_and_paths() {
        assert!(visible("src", false));
        assert!(visible("chat:q4", false));
        let served = json!({"data":[
            {"id":"public-id","kind":"chat","profiles":["secret"],"options":["system=secret"],"capabilities":["text"]},
            {"id":"/home/secret/model"},
            {"id":r"C:\secret\model"},
            {"id":"user@secret"},
            {"id":"../secret"},
        ]});
        let cluster = json!({
            "members":[{"id":"one","name":"front","self":true,"state":"up","disk_free":456,"device":"secret"}],
            "models":[
                {"id":"public-id","state":"loaded","loaded":[{"id":"other"}],"disk":[{"id":"other"}],
                "source":"secret","options":["system=secret"],"size":123,"members":[{"load":"secret"}]},
                {"id":"/var/secret","listed":false},
                {"id":"org/name:Q4_K_M","listed":false,"usable":true,"checkpoint_bytes":4567,"disk":[{"id":"one","self":true}]}],
            "downloads":[{"url":"secret"}]
        });
        let rows = inventory(&served, &cluster, false);
        assert_eq!(rows.len(), 2);
        let listed = &rows["public-id"];
        assert_eq!(listed["loaded"], true);
        assert_eq!(listed["downloaded"], true);
        assert_eq!(listed["cached"], false);
        assert_eq!(listed["capabilities"], json!(["text"]));
        assert!(listed.get("size").is_none());
        let cache = &rows["org/name:Q4_K_M"];
        assert_eq!(cache["listed"], false);
        assert_eq!(cache["cached"], true);
        assert!(cache.get("checkpoint_bytes").is_none());
        let public = members(&cluster, false);
        assert!(public["members"][0].get("disk_free").is_none());
        assert!(!json!([public, rows]).to_string().contains("secret"));
        assert_eq!(members(&cluster, true)["members"][0]["disk_free"], 456);
        let admin = inventory(&served, &cluster, true);
        assert!(!admin["public-id"].to_string().contains("secret"));
        assert_eq!(admin["org/name:Q4_K_M"]["checkpoint_bytes"], 4567);
    }

    #[test]
    fn suggested_actions_are_real_tools_and_respect_specialized_routes() {
        let rows = public_catalog();
        let find = |repo: &str| rows.iter().find(|r| r["model"] == repo).unwrap()["actions"].clone();
        assert_eq!(find("Qwen/Qwen-Image-Layered"), json!(["oxinfer_edit_image"]));
        assert_eq!(find("facebook/sam3"), json!(["oxinfer_segment"]));
        assert_eq!(find("Lightricks/LTX-2.5"), json!(["oxinfer_generate_video"]));
        assert_eq!(find("MiniMaxAI/MiniMax-H3"), json!(["oxinfer_generate_video"]));
        #[cfg(feature = "media")]
        assert_eq!(find(crate::longcat_avatar::AVATAR_REPO), json!(["oxinfer_generate_video"]));
        for repo in [crate::qwen_image::omni::REPO, crate::qwen_image::heretic::REPO] {
            assert_eq!(find(repo), json!(["oxinfer_generate_image", "oxinfer_edit_image"]));
        }
        assert_eq!(find("BAAI/bge-m3"), json!(["oxinfer_embeddings", "oxinfer_rerank"]));
        assert_eq!(find("Qwen/Qwen3-Reranker-0.6B"), json!(["oxinfer_rerank"]));
        assert_eq!(find(crate::decide::jeff::REPO), json!(["oxinfer_decide"]));
        assert_eq!(find("Cloudflare/clef-2"), json!(["oxinfer_systemone"]));
        assert!(!find("autotrust/JEV-9B").as_array().unwrap().contains(&json!("oxinfer_systemone")));
        assert!(find("autotrust/JEV-9B").as_array().unwrap().contains(&json!("oxinfer_decide")));
        assert!(
            find("autotrust/GEV-26B-Decide")
                .as_array()
                .unwrap()
                .contains(&json!("oxinfer_decide"))
        );
        assert_eq!(find("deepseek-ai/Janus-Pro-1B"), json!(["oxinfer_chat", "oxinfer_generate_image"]));
        assert_eq!(find("higurashi-ai/Haru-4B"), json!(["oxinfer_chat"]));
        for repo in ["Zyphra/ZONOS3-Small:Q4_0", "Zyphra/ZONOS3-Small:Q8_0"] {
            assert_eq!(
                find(repo),
                json!(["oxinfer_speech", "oxinfer_transcribe", "oxinfer_translate", "oxinfer_chat"])
            );
        }
        assert_eq!(find("Zyphra/ZONOS3-Mini"), json!(["oxinfer_speech"]));
        assert_eq!(find("ai-sage/GigaAM-v4"), json!(["oxinfer_transcribe", "oxinfer_embeddings"]));
        assert!(find("LiquidAI/LFM3-Omni-2B").as_array().unwrap().contains(&json!("oxinfer_speech")));
        assert_eq!(
            find("openai/whisper-large-v3-turbo"),
            json!(["oxinfer_transcribe", "oxinfer_detect_language"])
        );
        assert_eq!(find(crate::neutrino::REPO), json!([]));
        assert_eq!(find(crate::joi::REPO), json!([]));
        assert_eq!(find(crate::skycua::REPO), json!([]));
        assert_eq!(find(crate::groova::REPO), json!([]));
        assert_eq!(find(crate::magi2::FULL_REPO), json!([]));
        assert_eq!(find(crate::magi2::W3A8_REPO), json!([]));
        assert_eq!(
            find(crate::magi2::PREVIEW_REPO),
            if cfg!(feature = "media") {
                json!(["oxinfer_generate_video"])
            } else {
                json!([])
            }
        );
        assert_eq!(actions(Some("chat"), &[], None, true), json!(["oxinfer_chat"]));
        for mode in ["image", "sky", "scene"] {
            assert_eq!(actions(Some("image"), &[], Some(mode), false), json!(["oxinfer_edit_image"]));
        }
        assert_eq!(actions(Some("image"), &[], Some("text"), false), json!(["oxinfer_generate_image"]));
        assert_eq!(actions(Some("image"), &[], None, false), json!([]));
        for row in rows {
            for name in array(row, "actions") {
                assert!(
                    super::super::actions::INFERENCE_ROUTES
                        .iter()
                        .any(|(n, _)| name == &format!("oxinfer_{n}")),
                    "{name}"
                );
            }
            if row["servable"] == false {
                assert_eq!(row["actions"], json!([]));
            } else {
                assert!(!array(row, "actions").is_empty(), "missing inference tool for {}", row["model"]);
            }
        }
    }

    #[test]
    fn execution_filters_require_one_variant_with_known_estimates() {
        let row = json!({"variants":[
            {"runs_on":"gpu","memory_gb":24,"decode_tok_s":140},
            {"runs_on":"cpu","memory_gb":8,"decode_tok_s":20},
            {"runs_on":"gpu","memory_gb":6,"decode_tok_s":null}
        ]});
        assert!(variant_matches(
            &json!({"runs_on":"gpu","max_memory_gb":24,"min_decode_tok_s":140}),
            &row
        ));
        assert!(!variant_matches(&json!({"max_memory_gb":8,"min_decode_tok_s":21}), &row));
        assert!(!variant_matches(
            &json!({"runs_on":"gpu","max_memory_gb":8,"min_decode_tok_s":0}),
            &row
        ));
        assert!(!variant_matches(
            &json!({"max_memory_gb":10}),
            &json!({"variants":[{"memory_gb":null}]})
        ));
        assert!(variant_matches(&json!({}), &json!({})));
    }

    #[test]
    fn compact_inventory_preserves_routes_and_unambiguous_names() {
        let cluster = json!({"members":[
            {"id":"id1","name":"spark-4361","disk_free":999},
            {"id":"id2","name":"shared"}, {"id":"id3","name":"shared"}, {"id":"id4","name":"id2"}
        ]});
        let rows = ["a", "b", "c"]
            .into_iter()
            .map(|id| {
                let tools = actions(Some("chat"), &[], None, id == "c");
                (
                    id.to_owned(),
                    json!({"id":id,"actions":tools,"kind":"chat","local":{"memory":456},
                "cached_on":["id1","id2","id3","id4","gone"],"loaded_on":["id1"],"loading_on":[]}),
                )
            })
            .collect();
        let full = inventory_page(&json!({}), &rows, &cluster, true).unwrap();
        let small = inventory_page(&json!({"compact":true,"member":"spark-4361","loaded":true}), &rows, &cluster, true).unwrap();
        assert_eq!(small["total"], 3);
        assert_eq!(small["models"][0]["cached_on"], json!(["spark-4361", "id2", "id3", "id4", "gone"]));
        assert_eq!(full["models"][0]["loaded_on"], json!(["id1"]));
        assert!(small.get("cluster").is_none());
        assert_eq!(array(&small, "action_sets").len(), 2);
        for (row, original) in array(&small, "models").iter().zip(array(&full, "models")) {
            assert!(row.get("local").is_none() && row.get("loading_on").is_none() && row.get("actions").is_none());
            assert_eq!(
                small["action_sets"][row["action_set"].as_u64().unwrap() as usize],
                original["actions"]
            );
        }
        let next = inventory_page(
            &json!({"compact":true,"action":"oxinfer_complete","offset":1,"limit":1}),
            &rows,
            &cluster,
            false,
        )
        .unwrap();
        assert_eq!(next["total"], 2);
        assert_eq!(next["models"][0]["id"], "b");
        assert_eq!(array(&next, "action_sets").len(), 1);
        assert!(small.to_string().len() < full.to_string().len());
    }

    #[test]
    fn loaded_capabilities_replace_only_previews_and_remove_stale_controls() {
        let served = json!({"data":[
            {"id":"preview","kind":"image","capabilities":["text-to-image","control"],"control_type":"flux","capabilities_source":"catalog"},
            {"id":"fixed","kind":"image","capabilities":[]}
        ]});
        let cluster = json!({"models":[
            {"id":"preview","kind":"image","capabilities":["text-to-image"],"loaded":[{"id":"lab"}]},
            {"id":"fixed","kind":"image","capabilities":["text-to-image"],"loaded":[{"id":"lab"}]}
        ]});
        let rows = inventory(&served, &cluster, false);
        assert_eq!(rows["preview"]["capabilities"], json!(["text-to-image"]));
        assert!(rows["preview"].get("control_type").is_none());
        assert!(rows["preview"].get("capabilities_source").is_none());
        assert_eq!(rows["fixed"]["capabilities"], json!([]));
    }

    #[test]
    fn image_adapter_discovery_uses_advertised_ids_only() {
        let served = json!({"data":[
            {"id":"a","kind":"image","options":{"lora":"/private/fixed.safetensors"}},
            {"id":"b","kind":"image","lora_ids":["ink","wash"],"options":{"lora.ink":"/private/art.safetensors"}}
        ]});
        let cluster = json!({"models":[
            {"id":"b","kind":"image","lora_ids":["other"]},
            {"id":"c","kind":"image","lora_ids":["wash"]}
        ]});
        let rows = inventory(&served, &cluster, false);
        let find = |args: Value| inventory_page(&args, &rows, &cluster, false).unwrap();
        let full = find(json!({"has_loras":true,"limit":1}));
        assert_eq!(full["total"], 2);
        assert_eq!(full["models"][0]["lora_ids"], json!(["ink", "wash"]));
        let compact = find(json!({"compact":true,"lora_id":"wash","offset":1}));
        assert_eq!(compact["models"][0]["id"], "c");
        assert_eq!(compact["models"][0]["lora_ids"], json!(["wash"]));
        assert_eq!(find(json!({"has_loras":false}))["total"], 1);
        assert_eq!(find(json!({"lora_id":"other"}))["total"], 0);
        assert_eq!(find(json!({"lora_id":"INK"}))["total"], 0);
        assert!(!find(json!({})).to_string().contains("/private/"));
    }

    #[test]
    fn serving_filters_use_observed_fields_and_rank_before_paging() {
        let rows = [
            json!({"id":"a","loaded":true,"usable":false}),
            json!({"id":"b","loaded":true,"loaded_on":["other"],"cached_on":["east"],"usable":true,"downloaded":true}),
            json!({"id":"c","usable":true,"downloaded":true}),
            json!({"id":"d","loaded":true,"loaded_on":["east"],"usable":true,"capabilities":["text","tools","image-input"],"context_length":8192}),
            json!({"id":"e","usable":true,"video_pipeline":"joi"}),
        ];
        let rows = rows.into_iter().map(|v| (v["id"].as_str().unwrap().to_owned(), v)).collect();
        let ids = |args: Value| {
            let result = served_page(&args, &rows).unwrap();
            array(&result, "models")
                .iter()
                .map(|m| m["id"].as_str().unwrap().to_owned())
                .collect::<Vec<_>>()
        };
        assert_eq!(ids(json!({"limit":1})), ["a"]);
        assert_eq!(ids(json!({"sort":"availability"})), ["b", "d", "c", "e", "a"]);
        assert_eq!(ids(json!({"sort":"availability","member":"east","limit":1})), ["d"]);
        assert_eq!(
            ids(json!({"capabilities":["text","image-input","tools"],"min_context":8192})),
            ["d"]
        );
        assert!(ids(json!({"capabilities":["tools","thinking"]})).is_empty());
        assert_eq!(ids(json!({"video_pipeline":"joi"})), ["e"]);
    }

    #[test]
    fn member_and_action_filters_apply_together_before_paging() {
        let rows = [
            json!({"id":"A","actions":["oxinfer_chat"],"loaded_on":["east"]}),
            json!({"id":"B","actions":["oxinfer_segment"],"cached_on":["east"],"loaded_on":["west"]}),
            json!({"id":"C","actions":["oxinfer_segment"],"loaded_on":["east"]}),
            json!({"id":"D","actions":["oxinfer_segment"],"loading_on":["east"]}),
            json!({"id":"E","actions":["oxinfer_segment"]}),
        ];
        let mut args = json!({"action":"oxinfer_segment","member":"east","limit":1});
        let first = page(&args, rows.iter()).unwrap();
        assert_eq!(first["total"], 3);
        assert_eq!(first["models"][0]["id"], "B");
        args["loaded"] = json!(true);
        let result = page(&args, rows.iter()).unwrap();
        assert_eq!(result["total"], 1);
        assert_eq!(result["models"][0]["id"], "C");
        args["loaded"] = json!(false);
        assert_eq!(page(&args, rows.iter()).unwrap()["total"], 2);
    }

    #[test]
    fn paging_follows_filters_and_handles_extreme_offsets() {
        let rows = [
            json!({"id":"A","kind":"chat"}),
            json!({"id":"B","kind":"image","note":"Example"}),
            json!({"id":"C","kind":"image","capabilities":["example"]}),
        ];
        let query = json!({"query":"EXAMPLE","kind":"image","limit":1});
        let first = page(&query, rows.iter()).unwrap();
        assert_eq!(first["total"], 2);
        assert_eq!(first["models"][0]["id"], "B");
        assert_eq!(first["next_offset"], 1);
        let mut args = query;
        args["offset"] = first["next_offset"].clone();
        let last = page(&args, rows.iter()).unwrap();
        assert_eq!(last["models"][0]["id"], "C");
        assert!(last["next_offset"].is_null());
        args["offset"] = json!(u64::MAX);
        assert_eq!(page(&args, rows.iter()).unwrap()["models"], json!([]));
        assert!(page(&json!({"limit":0}), std::iter::empty()).is_err());
    }

    #[test]
    fn heretic_cache_loses_its_image_actions_if_the_projector_is_removed() {
        use crate::qwen_image::heretic;
        let root = crate::testdir::TestDir::new("mcp-heretic");
        let dir = root.join(heretic::REPO.replace('/', "--"));
        for name in [heretic::ENCODER, heretic::PROJECTOR].iter().chain(heretic::BASE_FILES) {
            let file = dir.join(name);
            std::fs::create_dir_all(file.parent().unwrap()).unwrap();
            std::fs::write(file, r#"{"_class_name":"QwenImage21Pipeline"}"#).unwrap();
        }
        let api = Api::new(ServerOptions {
            web: false,
            cache_dir: Some(root.to_path_buf()),
            log: false,
            ..ServerOptions::default()
        })
        .unwrap();
        let req = ApiRequest::post_json("/mcp", "{}");
        let ctx = Context {
            api: &api,
            req: &req,
            admin: true,
            user: false,
        };
        let args = json!({"model":heretic::REPO,"cached":true,"action":"oxinfer_edit_image"});
        assert_eq!(models(&ctx, &args).unwrap()["total"], 1);
        assert_eq!(catalog(&ctx, &args).unwrap()["total"], 1);
        std::fs::remove_file(dir.join(heretic::PROJECTOR)).unwrap();
        assert_eq!(models(&ctx, &args).unwrap()["total"], 0);
        assert_eq!(catalog(&ctx, &args).unwrap()["total"], 0);
    }

    #[test]
    fn catalog_with_ui_off_checks_the_named_gguf_and_separates_the_roles() {
        let dir = crate::testdir::TestDir::new("mcp-catalog-gguf");
        let models = dir.join("bartowski--Llama-3.2-1B-Instruct-GGUF");
        std::fs::create_dir_all(&models).unwrap();
        std::fs::write(models.join("name-Q4_K_M.gguf"), b"gguf").unwrap();
        std::fs::write(models.join("name-Q8_0-00001-of-00002.gguf"), b"gguf").unwrap();
        let api = Api::new(ServerOptions {
            web: false,
            cache_dir: Some(dir.path().to_owned()),
            log: false,
            ..ServerOptions::default()
        })
        .unwrap();
        let req = ApiRequest::new("POST", "/mcp", Some("application/json"), vec![]);
        let mut ctx = Context {
            api: &api,
            req: &req,
            admin: true,
            user: false,
        };
        let args = json!({"query":"bartowski/Llama-3.2-1B-Instruct-GGUF:"});
        let result = catalog(&ctx, &args).unwrap();
        let find = |id: &str| {
            array(&result, "models")
                .iter()
                .find(|row| row["model"].as_str().unwrap().ends_with(id))
                .unwrap()
        };
        assert_eq!(find(":Q4_K_M")["cached"], true);
        assert_eq!(find(":Q4_K_M")["checkpoint_bytes"], 4);
        assert!(find(":Q8_0")["checkpoint_bytes"].is_null());
        assert_eq!(find(":Q8_0")["cached"], false);
        assert!(find(":Q8_0").get("on_disk").is_none());
        assert!(find(":Q4_K_M")["variants"][0]["runs_on"].is_string());
        assert!(!result.to_string().contains("mcp-catalog-gguf"));
        // A search must not promote the sole matching derivative to family pick.
        let derived = "OBLITERATUS/Qwen4-35B-A3B-OBLITERATED:Q4_K_M";
        let result = catalog(&ctx, &json!({"model":derived})).unwrap();
        assert_eq!(result["total"], 1);
        assert_eq!(result["models"][0]["family_pick"], false);
        assert_eq!(catalog(&ctx, &json!({"model":derived,"family_pick":true})).unwrap()["total"], 0);
        // No cross-request cache of file status or size.
        std::fs::write(models.join("name-Q8_0-00002-of-00002.gguf"), b"part").unwrap();
        let complete = catalog(&ctx, &json!({"model":"bartowski/Llama-3.2-1B-Instruct-GGUF:Q8_0","cached":true})).unwrap();
        assert_eq!(complete["total"], 1);
        assert_eq!(complete["models"][0]["repository_bytes"], 12);
        assert_eq!(complete["models"][0]["checkpoint_bytes"], 8);
        ctx.admin = false;
        let result = catalog(&ctx, &args).unwrap();
        assert!(result["models"][0].get("cached").is_none());
        assert!(result["models"][0].get("checkpoint_bytes").is_none());
        assert!(result["catalog"].get("disk_free_gb").is_none());
        ctx.user = true;
        assert_eq!(catalog(&ctx, &args).unwrap(), result);
        assert!(tools(&ctx).iter().any(|t| t["name"] == "oxinfer_catalog"));
    }
}
