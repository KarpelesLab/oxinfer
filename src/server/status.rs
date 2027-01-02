//! The status page's report ([`status_json`], `GET /api/web/activity`) and its actions on the
//! caches: the prompt caches' snapshots ([`clear_prompt_cache`]) and the streamed models' expert
//! caches ([`free_caches`]).

use super::registry::EntryStatus;
use super::{Api, ApiError, ApiResult, activity};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// An externally tagged enum rejects ambiguous, misspelled and duplicate scopes.
/// A missing model must never be interpreted as permission to clear every cache.
#[derive(serde::Deserialize)]
#[serde(rename_all = "lowercase")]
enum CacheScope {
    Model(String),
    All(bool),
}

pub(super) fn cache_route(api: &Api, req: &super::ApiRequest, path: &str) -> ApiResult<super::Output> {
    let write = path != "/v1/caches";
    let method = if write { "POST" } else { "GET" };
    if !req.method.eq_ignore_ascii_case(method) {
        return Err(ApiError::new(405, format!("use {method} for {path}")));
    }
    api.manage(req, write)?;
    let body = if write {
        let scope = serde_json::from_slice::<CacheScope>(&req.body).ok();
        let model = match &scope {
            Some(CacheScope::Model(id)) if !id.trim().is_empty() => Some(id.as_str()),
            Some(CacheScope::All(true)) => None,
            _ => {
                return Err(ApiError::bad(
                    r#"specify exactly {"model":"local-id"} or {"all":true} for all local models"#,
                ));
            }
        };
        match path {
            "/v1/caches/prompts/clear" => {
                let removed = clear_prompt_cache(api, model, None, None)?;
                json!({"scope":"local", "entries":removed.entries, "bytes":removed.bytes})
            }
            "/v1/caches/experts/free" => json!({"scope":"local", "bytes":free_caches(api,model)?}),
            _ => return Err(ApiError::new(404, "unknown cache action")),
        }
    } else {
        let mut models = api.models.status();
        models.sort_by(|a, b| a.spec.id.cmp(&b.spec.id));
        let report = CacheReport::with_disk(api, &models);
        let rows = models.iter().map(|m| report.model(m)).collect::<Vec<_>>();
        json!({"scope":"local","models":rows,"disk":report.disk,
            "session_cache":{"bytes":api.models.session_cache_bytes(),"budget":api.models.session_cache}})
    };
    Ok(super::Output::Full(super::ApiResponse::json(200, &body)))
}

/// What [`Api::clear_prompt_cache`] removed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct PromptCacheCleared {
    /// Snapshots removed, and their bytes.
    pub entries: usize,
    pub bytes: u64,
}

/// One snapshot file as the status page knows it.
#[derive(Clone, Debug)]
struct Snap {
    bytes: u64,
    modified: SystemTime,
    /// The `model` of its metadata (a fingerprint); empty when it cannot be read.
    fingerprint: String,
    model_type: Option<String>,
    tokens: u64,
}

/// The snapshots' metadata by file, read again when a file's size or time changes.
#[derive(Default)]
pub(crate) struct SnapIndex(HashMap<PathBuf, Snap>);

/// The prompt-cache directories: the server's and those of the models' own `prompt_cache`
/// options (and of the loaded engines).
fn cache_dirs(api: &Api, models: &[EntryStatus]) -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = api.opts.prompt_cache.iter().cloned().collect();
    let mut unique: HashSet<_> = dirs.iter().cloned().collect();
    for m in models {
        let own = m.spec.option("prompt_cache").and_then(crate::snapshot::cache_option);
        let loaded = m.details.as_ref().and_then(|d| d.prompt_cache.clone());
        for d in own.into_iter().chain(loaded) {
            if unique.insert(d.clone()) {
                dirs.push(d);
            }
        }
    }
    dirs
}

/// The snapshots in `dir` (`*.oxsnap` regular files directly in it), through the index.
fn scan(index: &mut SnapIndex, dir: &Path) -> Vec<PathBuf> {
    let Ok(rd) = std::fs::read_dir(dir) else { return Vec::new() };
    let mut out = Vec::new();
    for e in rd.flatten() {
        let p = e.path();
        if p.extension().and_then(|x| x.to_str()) != Some(crate::snapshot::EXT) {
            continue;
        }
        let Ok(md) = e.metadata() else { continue };
        if !md.file_type().is_file() {
            continue;
        }
        let modified = md.modified().unwrap_or(SystemTime::UNIX_EPOCH);
        if !index.0.get(&p).is_some_and(|s| s.bytes == md.len() && s.modified == modified) {
            let reader = crate::snapshot::SnapReader::open(&p).ok();
            let m = reader.as_ref().map(|r| r.meta());
            index.0.insert(
                p.clone(),
                Snap {
                    bytes: md.len(),
                    modified,
                    fingerprint: m.and_then(|m| m["model"].as_str()).unwrap_or_default().to_string(),
                    model_type: m.and_then(|m| m["model_type"].as_str()).map(str::to_string),
                    tokens: m.and_then(|m| m["tokens"].as_u64()).unwrap_or(0),
                },
            );
        }
        out.push(p);
    }
    out
}

struct CacheDirectory {
    path: PathBuf,
    entries: usize,
    bytes: u64,
    groups: Vec<(usize, Snap)>,
}

// The status page polls this even for very large caches. Index groups by fingerprint
// while preserving directory order for ties. Release the index before rendering JSON.
fn cache_inventory(api: &Api, models: &[EntryStatus]) -> Vec<CacheDirectory> {
    let dirs = cache_dirs(api, models);
    let mut index = api.snap_index.lock().unwrap_or_else(|p| p.into_inner());
    let mut seen = HashSet::with_capacity(index.0.len());
    let mut out = Vec::with_capacity(dirs.len());
    for path in dirs {
        let files = scan(&mut index, &path);
        let mut dir = CacheDirectory {
            path,
            entries: files.len(),
            bytes: 0,
            groups: Vec::new(),
        };
        let mut positions = HashMap::<&str, usize>::new();
        for file in files {
            let s = &index.0[&file];
            dir.bytes += s.bytes;
            if let Some(&i) = positions.get(s.fingerprint.as_str()) {
                let (n, g) = &mut dir.groups[i];
                *n += 1;
                g.bytes += s.bytes;
                g.tokens = g.tokens.saturating_add(s.tokens);
                g.modified = g.modified.max(s.modified);
            } else {
                positions.insert(&s.fingerprint, dir.groups.len());
                dir.groups.push((1, s.clone()));
            }
            seen.insert(file);
        }
        out.push(dir);
    }
    index.0.retain(|p, _| seen.contains(p));
    out
}

fn prompt_cache_cap(api: &Api) -> u64 {
    (api.opts.prompt_cache_gb.unwrap_or(crate::snapshot::DEFAULT_CAP_GB) * 1e9) as u64
}

/// The prompt caches: per directory its snapshots and bytes, grouped by model (fingerprint),
/// with the ids of the models that store under it.
pub(crate) fn prompt_cache_json(api: &Api, models: &[EntryStatus]) -> Value {
    let mut ids = HashMap::<&str, Vec<&str>>::new();
    for model in models {
        if let Some(fp) = model.fingerprint.as_deref() {
            ids.entry(fp).or_default().push(&model.spec.id);
        }
    }
    let mut dirs = cache_inventory(api, models);
    let unix = |t: SystemTime| t.duration_since(SystemTime::UNIX_EPOCH).map(|d| d.as_secs()).ok();
    let list: Vec<Value> = dirs
        .iter_mut()
        .map(|dir| {
            dir.groups.sort_by_key(|g| std::cmp::Reverse(g.1.bytes));
            json!({
                "path": dir.path.display().to_string(),
                "exists": dir.path.is_dir(),
                "entries": dir.entries,
                "bytes": dir.bytes,
                "models": dir.groups.iter().map(|(n, g)| json!({
                    "fingerprint": g.fingerprint,
                    "model_type": g.model_type,
                    "ids": ids.get(g.fingerprint.as_str()).map_or(&[][..], Vec::as_slice),
                    "entries": n,
                    "bytes": g.bytes,
                    "tokens": g.tokens,
                    "last_used": unix(g.modified),
                })).collect::<Vec<_>>(),
            })
        })
        .collect();
    json!({
        "dirs": list,
        "entries": dirs.iter().map(|d| d.entries).sum::<usize>(),
        "bytes": dirs.iter().map(|d| d.bytes).sum::<u64>(),
        "cap": prompt_cache_cap(api),
    })
}

/// Removes prompt-cache snapshots: of the model with id `model` or with fingerprint
/// `fingerprint` (else all of them), in directory `dir` (one of the prompt-cache directories;
/// else all of them). The loaded idle chat models whose cache is concerned forget them too.
pub(crate) fn clear_prompt_cache(
    api: &Api,
    model: Option<&str>,
    fingerprint: Option<&str>,
    dir: Option<&str>,
) -> ApiResult<PromptCacheCleared> {
    let models = api.models.status();
    let mut dirs = cache_dirs(api, &models);
    if let Some(d) = dir {
        dirs.retain(|x| x.to_str() == Some(d));
        if dirs.is_empty() {
            return Err(ApiError::bad(format!("{d:?} is not a prompt-cache directory of this server")).param("dir"));
        }
    }
    let fp: Option<String> = match (model, fingerprint) {
        (Some(id), _) => {
            let m = models.iter().find(|m| m.spec.id == id).ok_or_else(|| {
                ApiError::new(404, format!("the model {id:?} does not exist"))
                    .param("model")
                    .code("model_not_found")
            })?;
            Some(m.fingerprint.clone().ok_or_else(|| {
                ApiError::new(
                    409,
                    format!("{id} has not been loaded since the server started, so its snapshots cannot be told apart: clear them by fingerprint, or all of them"),
                )
                .param("model")
            })?)
        }
        (None, Some(f)) => Some(f.to_string()),
        (None, None) => None,
    };
    // A flush holds its session until the file is renamed. Without this guard the
    // scan could miss the new file and each_idle_engine could skip that same session.
    // Hold it through both steps so a scheduled flush cannot start between them.
    let _clear = api.cache_maintenance.write().unwrap_or_else(|p| p.into_inner());
    let mut out = PromptCacheCleared::default();
    {
        let mut index = api.snap_index.lock().unwrap_or_else(|p| p.into_inner());
        for d in &dirs {
            for p in scan(&mut index, d) {
                let s = &index.0[&p];
                if fp.as_deref().is_none_or(|f| s.fingerprint == f) && std::fs::remove_file(&p).is_ok() {
                    out.entries += 1;
                    out.bytes += s.bytes;
                    index.0.remove(&p);
                }
            }
        }
    }
    // The engines' own index of the directory (and the conversation each has waiting).
    let r = api.models.each_idle_engine(|e| {
        let concerned = fp.as_deref().is_none_or(|f| e.prompt_cache_fingerprint() == f)
            && e.prompt_cache_info().is_some_and(|(d, _, _)| dirs.contains(&d));
        if concerned { e.clear_prompt_cache() } else { (0, 0) }
    });
    for (_, (n, b)) in r {
        out.entries += n;
        out.bytes += b;
    }
    if api.opts.log {
        eprintln!(
            "[prompt cache: removed {} snapshots ({:.2} GB){}]",
            out.entries,
            out.bytes as f64 / 1e9,
            model.map(|m| format!(" of {m}")).unwrap_or_default()
        );
    }
    Ok(out)
}

/// Releases streamed and LookAtMyQuant host expert caches for one model or all models.
pub(crate) fn free_caches(api: &Api, id: Option<&str>) -> ApiResult<u64> {
    let models = api.models.status();
    if let Some(id) = id
        && !models.iter().any(|m| m.spec.id == id)
    {
        return Err(ApiError::new(404, format!("the model {id:?} does not exist"))
            .param("model")
            .code("model_not_found"));
    }
    let mut freed = 0;
    for m in models.iter().filter(|m| id.is_none_or(|i| m.spec.id == i)) {
        if let Some(s) = m.details.as_ref().and_then(|d| d.streamer.as_ref()).and_then(|w| w.upgrade()) {
            freed += s.release_part_cache();
        }
        if let Some(store) = m.details.as_ref().and_then(|d| d.cold.as_ref()).and_then(|w| w.upgrade()) {
            freed += store.trim();
        }
    }
    if api.opts.log && freed > 0 {
        eprintln!("[freed {:.2} GB of cached experts]", freed as f64 / 1e9);
    }
    Ok(freed)
}

/// A streamed model's figures: the page-cache budget, the resident and streamed weights, the
/// part (expert) cache, and what was read so far.
fn stream_json(s: &crate::stream::Streamer) -> Value {
    let plan = s.plan();
    let st = s.stats();
    let (used, cap) = s.part_cache_usage();
    json!({
        "budget": s.options().cache_budget,
        "resident_bytes": plan.resident_bytes,
        "streamed_bytes": plan.streamed_bytes,
        "part_bytes": plan.part_bytes,
        "part_cache": {"used": used, "cap": cap},
        "bytes_read": st.bytes_read,
        "bytes_cached": st.bytes_cached,
        "bytes_evicted": st.bytes_evicted,
        "stalls": st.stalls,
        "stall_secs": st.stall.as_secs_f64(),
        "reader_secs": st.io_busy.as_secs_f64(),
        "throttle_secs": st.throttled.as_secs_f64(),
        "eviction_secs": st.evict_time.as_secs_f64(),
        "parts_prefetched": st.parts_prefetched,
        "parts_prefetch_used": st.parts_prefetch_used,
        "parts": st.parts,
        "parts_cached": st.parts_cached,
    })
}

/// Prompt sharing and batching across the sessions of one chat model.
fn batching_json(group: &crate::batch::Group, sessions: usize) -> Value {
    let s = group.stats();
    let share = group.share();
    let (published, restored) = share.counts();
    let opts = group.options();
    json!({
        "sessions": sessions,
        "max_batch": opts.max_batch,
        "prompt_row_limit": opts.prompt_rows,
        "decode_share": opts.decode_share,
        "decode_chunk": opts.decode_chunk,
        "decode_batches": s.batches,
        "decode_rows": s.rows,
        "decode_widest": s.widest,
        "prompt_batches": s.prompt_passes,
        "prompt_rows": s.prompt_runs,
        "prompt_widest": s.prompt_widest,
        "shared_bytes": share.bytes(),
        "share_limit": opts.prompt_share,
        "published": published,
        "restored": restored,
    })
}

/// Traffic includes device cache lookups. Report host usage and device capacity separately.
fn cold_experts_json(store: &crate::lamq::ColdStore) -> Value {
    let s = store.stats();
    let traffic = |t: crate::lamq::ColdTraffic| {
        json!({
            "hits": t.hits,
            "misses": t.misses,
            "bytes_read": t.bytes_read,
        })
    };
    json!({
        "prompt": traffic(s.prompt),
        "decode": traffic(s.decode),
        "preload": traffic(s.preload),
        "prefetch": traffic(s.prefetch),
        "hits": s.hits,
        "misses": s.misses,
        "hit_ratio": s.hit_ratio(),
        "bytes_read": s.bytes_read,
        "host_cached_bytes": s.cached_bytes,
        "host_spare_bytes": store.spare_bytes(),
        "host_budget": s.budget,
        "device_bytes": s.device.bytes,
        "device_slots": s.device.slots,
        "device_preloaded": s.device.preloaded,
    })
}

// Read the live counters through weak handles, without checking out a session.
fn add_cache_stats(m: &EntryStatus, row: &mut Value) {
    let d = m.details.as_ref();
    let group = d.and_then(|d| d.group.as_ref()).and_then(|w| w.upgrade());
    let stream = d.and_then(|d| d.streamer.as_ref()).and_then(|w| w.upgrade());
    let cold = d.and_then(|d| d.cold.as_ref()).and_then(|w| w.upgrade());
    row["checkpoint_bytes"] = json!(d.and_then(|d| d.checkpoint_bytes));
    row["prompt_usage"] = json!(d.and_then(|d| d.prompt_usage));
    row["batching"] = group
        .as_deref()
        .map_or(Value::Null, |g| batching_json(g, d.map_or(0, |d| d.sessions)));
    row["stream"] = stream.as_deref().map_or(Value::Null, stream_json);
    row["cold_experts"] = cold.as_deref().map_or(Value::Null, cold_experts_json);
}

/// Compact local cache counters. Keep paths, fingerprints and activity records
/// out of the report. Disk totals cover all configured caches even on filtered pages.
#[derive(Default)]
pub(super) struct CacheReport {
    pub disk: Option<Value>,
    totals: HashMap<String, (usize, u64, u64)>,
}

impl CacheReport {
    pub fn with_disk(api: &Api, models: &[EntryStatus]) -> Self {
        let dirs = cache_inventory(api, models);
        let disk = Some(json!({
            "directories": dirs.len(),
            "entries": dirs.iter().map(|d| d.entries).sum::<usize>(),
            "bytes": dirs.iter().map(|d| d.bytes).sum::<u64>(),
            "default_cap_per_dir": prompt_cache_cap(api),
        }));
        let mut totals = HashMap::<String, (usize, u64, u64)>::new();
        for dir in dirs {
            for (n, g) in dir.groups {
                let (entries, bytes, tokens) = totals.entry(g.fingerprint).or_default();
                *entries += n;
                *bytes += g.bytes;
                *tokens = tokens.saturating_add(g.tokens);
            }
        }
        Self { disk, totals }
    }

    pub fn model(&self, m: &EntryStatus) -> Value {
        let d = m.details.as_ref();
        let mut row = json!({
            "device":d.and_then(|d| d.device.as_deref()).map(crate::gpu::device_now),
            "loaded_at":d.map(|d| d.loaded_at),
            "id":m.spec.id, "kind":m.kind.map(super::Kind::as_str),
            "loaded":m.loaded, "busy":m.busy, "memory":m.bytes, "vram":m.vram,
        });
        add_cache_stats(m, &mut row);
        if self.disk.is_some() {
            row["matching_snapshots"] = m.fingerprint.as_ref().map_or(Value::Null, |fp| {
                let (entries, bytes, tokens) = self.totals.get(fp).copied().unwrap_or_default();
                json!({"entries":entries,"bytes":bytes,"tokens":tokens})
            });
        }
        row
    }
}

/// The whole report (see [`Api::status`]).
pub(crate) fn status_json(api: &Api) -> Value {
    let a = &api.activity;
    let models = api.models.status();
    let requests = a.requests();
    let (served, cancelled) = a.counters();
    let model_list: Vec<Value> = models
        .iter()
        .map(|m| {
            let d = m.details.as_ref();
            let running = requests.iter().filter(|r| r.model.as_deref() == Some(m.spec.id.as_str()));
            let mut row = json!({
                "id": m.spec.id,
                "source": m.spec.source,
                "kind": m.kind.map(super::Kind::as_str),
                "loaded": m.loaded,
                "busy": m.busy,
                "state": match (m.loaded, m.busy) {
                    (true, true) => "busy",
                    (true, false) => "ready",
                    (false, true) => "loading",
                    (false, false) => "unloaded",
                },
                "memory": m.bytes,
                "vram": m.vram,
                "device": d.and_then(|d| d.device.as_deref()).map(crate::gpu::device_now),
                // (A load whose check of the device compared nothing: why.)
                "device_check": d.filter(|_| m.loaded).and_then(|d| d.device_check.clone()),
                // (While a decode plan of this model found no room on the device: its steps
                // run on the host, or its requests wait for the room.)
                "decode": d.filter(|d| m.loaded && d.device.as_deref() != Some("cpu")).and_then(|d| d.decode_note()),
                "model_type": d.and_then(|d| d.model_type.clone()),
                "quant": d.and_then(|d| d.quant.clone()),
                "format": d.and_then(|d| d.format),
                "loaded_at": d.map(|d| d.loaded_at),
                "load_secs": d.map(|d| (d.load_secs * 10.0).round() / 10.0),
                "idle_secs": (!m.busy && m.loaded).then_some(m.idle_secs.round()),
                "requests": running.count(),
                "fingerprint": m.fingerprint,
            });
            add_cache_stats(m, &mut row);
            row
        })
        .collect();
    let web = api.web.as_ref();
    json!({
        "version": env!("CARGO_PKG_VERSION"),
        "started": a.started_unix,
        "uptime": a.started.elapsed().as_secs(),
        "listen": api.opts.listen,
        "listeners": api.tls().map(|t| t.listeners_json()),
        "tls": api.tls().map(|t| t.status()),
        "loopback": api.loopback,
        "admin": web.map(|_| api.admin()),
        "auth_required": api.key_needed(),
        "requests": requests.iter().map(activity::RequestInfo::to_json).collect::<Vec<_>>(),
        "videos": api.videos.running(),
        "recent": a.recent(),
        "served": served,
        "cancelled": cancelled,
        "models": model_list,
        "memory_budget": api.models.budget(),
        "models_memory": models.iter().map(|m| m.bytes).sum::<u64>(),
        "session_cache": {"bytes": api.models.session_cache_bytes(), "budget": api.models.session_cache},
        "idle_unload": api.opts.idle_unload.map(|d| d.as_secs()),
        "process": activity::process_json(a),
        "machine": activity::machine_json(),
        "gpu": activity::gpu_json(),
        "degraded": crate::gpu::degraded(),
        "warnings": crate::gpu::warnings(),
        "host_fallbacks": activity::host_fallbacks_json(),
        "prompt_cache": prompt_cache_json(api, &models),
        "peers": api.peers.status_json(),
    })
}

#[cfg(test)]
#[test]
fn streaming_activity_tracks_a_loaded_model_without_retaining_it() {
    use crate::server::{Api, ApiRequest, ServerOptions};
    let dir = crate::testdir::path("activity-streams");
    crate::qwen::tiny::write_qwen3_moe(&dir).unwrap();
    let spec = format!(
        "model=tiny={},device=cpu,stream=on,resident_mb=0,expert_cache_mb=1,lookup=0,mtp=0,prompt_cache=none,parallel=3,max_batch=2,prompt_rows=128",
        dir.display()
    );
    let api = Api::new(ServerOptions::from_pairs(&spec).unwrap()).unwrap();
    let status = || api.status()["models"][0].clone();
    assert!(status()["batching"].is_null());
    let body = serde_json::json!({"model":"tiny","prompt":"Hello world","temperature":0,"max_tokens":3});
    let r = api.handle(&ApiRequest::post_json("/v1/completions", &body.to_string())).collect();
    assert_eq!(r.status, 200, "{}", String::from_utf8_lossy(&r.body));
    let m = status();
    let b = &m["batching"];
    assert_eq!(b["sessions"], 3);
    assert_eq!(b["max_batch"], 2);
    assert_eq!(b["prompt_row_limit"], 128);
    assert!(b["decode_rows"].is_u64() && b["prompt_batches"].is_u64());
    assert_eq!(b["shared_bytes"], 0);
    assert_eq!(b["restored"], 0);
    let s = &m["stream"];
    assert!(s["parts"].as_u64().unwrap() > 0);
    assert!(s["stall_secs"].is_number() && s["reader_secs"].is_number());
    assert_eq!(s["parts_prefetched"], 0);
    assert!(api.unload("tiny").unwrap());
    assert!(status()["stream"].is_null() && status()["batching"].is_null());
    drop(api);
    std::fs::remove_dir_all(dir).ok();
}
