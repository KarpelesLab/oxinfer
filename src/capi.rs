//! A small C API over [`crate::engine`] (feature `capi`), for Swift and other non-Rust hosts.
//! The header is `include/oxinfer.h`; build a static library with `cargo build-capi --target T`
//! (see `.cargo/config.toml`). Rust programs should use [`crate::engine`] directly.
//!
//! Conventions: strings are NUL-terminated UTF-8; functions returning `int` use `< 0` for errors
//! and pointer-returning ones NULL, with the message in `oxi_last_error()` (per thread). Strings
//! returned as `char *` are owned by the caller and freed with `oxi_string_free`. No Rust panic
//! crosses the boundary: a panic becomes an error return.
//!
//! Threads: an engine may be used from any thread, one call at a time, except `oxi_engine_cancel`,
//! which may be called from any thread at any time (it stops a running `oxi_engine_send` /
//! `oxi_engine_complete` after the current token). Whisper transcribers (`oxi_transcriber_*`,
//! over [`crate::whisper`]) and Orpheus speakers (`oxi_speaker_*`, `oxi_speak*`, over
//! [`crate::tts`]) follow the same rules, with `oxi_transcriber_cancel` / `oxi_speaker_cancel`.
#![allow(clippy::missing_safety_doc)] // the contract is documented once above and in the header

use crate::engine::{Attachments, CancelHandle, Delta, Engine, EngineOptions, Flow, Reply, SamplingParams, StopReason, SystemPrompt};
use anyhow::{Context, Result, anyhow, bail};
use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Mutex};

/// Receives streamed text (`len` bytes, not NUL-terminated); return non-zero to stop.
pub type OxiTokenFn = Option<unsafe extern "C" fn(user: *mut c_void, text: *const c_char, len: usize, thinking: c_int) -> c_int>;
/// Receives download progress (`total` 0 when unknown); return non-zero to cancel.
pub type OxiProgressFn =
    Option<unsafe extern "C" fn(user: *mut c_void, file: *const c_char, done: u64, total: u64, index: c_int, count: c_int) -> c_int>;

/// An engine handle.
pub struct OxiEngine {
    cancel: CancelHandle,
    engine: Mutex<Engine>,
}

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

fn set_error(msg: String) {
    let c = CString::new(msg.replace('\0', " ")).unwrap_or_default();
    LAST_ERROR.with(|l| *l.borrow_mut() = c);
}

/// Runs `f`, turning errors and panics into `err` with the message stored for `oxi_last_error`.
fn guard<T>(err: T, f: impl FnOnce() -> Result<T>) -> T {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(v)) => v,
        Ok(Err(e)) => {
            set_error(format!("{e:#}"));
            err
        }
        Err(p) => {
            let msg = p
                .downcast_ref::<&str>()
                .map(|s| s.to_string())
                .or_else(|| p.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "unknown panic".into());
            set_error(format!("internal error (panic): {msg}"));
            err
        }
    }
}

unsafe fn str_arg<'a>(p: *const c_char, what: &str) -> Result<&'a str> {
    if p.is_null() {
        bail!("{what} is NULL");
    }
    unsafe { CStr::from_ptr(p) }
        .to_str()
        .with_context(|| format!("{what} is not UTF-8"))
}

unsafe fn opt_str_arg<'a>(p: *const c_char, what: &str) -> Result<Option<&'a str>> {
    if p.is_null() {
        Ok(None)
    } else {
        unsafe { str_arg(p, what) }.map(Some)
    }
}

fn out_string(s: String) -> *mut c_char {
    CString::new(s.replace('\0', " ")).unwrap_or_default().into_raw()
}

unsafe fn engine<'a>(e: *const OxiEngine) -> Result<&'a OxiEngine> {
    unsafe { e.as_ref() }.context("engine is NULL")
}

/// The library version (static string).
#[unsafe(no_mangle)]
pub extern "C" fn oxi_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr() as *const c_char
}

/// The last error on this thread (valid until the next failing call on it; never NULL).
#[unsafe(no_mangle)]
pub extern "C" fn oxi_last_error() -> *const c_char {
    LAST_ERROR.with(|l| l.borrow().as_ptr())
}

/// Frees a string returned by this library.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_string_free(s: *mut c_char) {
    if !s.is_null() {
        drop(unsafe { CString::from_raw(s) });
    }
}

/// Parses `key=value` lines (or `;`-separated pairs) into engine options.
fn parse_options(text: Option<&str>) -> Result<EngineOptions> {
    let mut o = EngineOptions::default();
    for item in text.unwrap_or("").split(['\n', ';']) {
        let item = item.trim();
        if item.is_empty() || item.starts_with('#') {
            continue;
        }
        let (k, v) = item.split_once('=').with_context(|| format!("option {item:?} is not key=value"))?;
        o.set(k.trim(), v.trim())?;
    }
    Ok(o)
}

/// Runs `f` with download progress going to `progress`.
fn with_progress<T>(progress: OxiProgressFn, user: *mut c_void, f: impl FnOnce() -> Result<T>) -> Result<T> {
    #[cfg(feature = "hf")]
    if let Some(cb) = progress {
        let mut hook = |p: &crate::hf::Progress| -> bool {
            let file = CString::new(p.file).unwrap_or_default();
            let r = unsafe {
                cb(
                    user,
                    file.as_ptr(),
                    p.done,
                    p.total.unwrap_or(0),
                    p.index as c_int,
                    p.count as c_int,
                )
            };
            r == 0
        };
        return crate::hf::with_progress(&mut hook, f);
    }
    let _ = (progress, user);
    f()
}

/// Loads a model (directory, `.gguf` file or repo id; see `oxinfer.h` for the option keys).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_engine_load(
    model: *const c_char,
    options: *const c_char,
    progress: OxiProgressFn,
    user: *mut c_void,
) -> *mut OxiEngine {
    guard(std::ptr::null_mut(), || {
        let model = unsafe { str_arg(model, "model") }?;
        let opts = parse_options(unsafe { opt_str_arg(options, "options") }?)?;
        let e = with_progress(progress, user, || Engine::load(model, &opts))?;
        Ok(Box::into_raw(Box::new(OxiEngine {
            cancel: e.cancel_handle(),
            engine: Mutex::new(e),
        })))
    })
}

/// Downloads (or finds in the cache) a model and returns its local path.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_download(
    spec: *const c_char,
    cache_dir: *const c_char,
    progress: OxiProgressFn,
    user: *mut c_void,
) -> *mut c_char {
    guard(std::ptr::null_mut(), || {
        let spec = unsafe { str_arg(spec, "spec") }?;
        let cache = unsafe { opt_str_arg(cache_dir, "cache_dir") }?.map(std::path::PathBuf::from);
        let p = with_progress(progress, user, || crate::engine::resolve_model(spec, cache.as_deref()))?;
        Ok(out_string(p.to_string_lossy().into_owned()))
    })
}

/// What a download of `spec` takes, as JSON (`{"repo", "dir", "total", "missing", "files"}`),
/// without downloading it.
#[cfg(feature = "hf")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_download_plan(spec: *const c_char, cache_dir: *const c_char) -> *mut c_char {
    guard(std::ptr::null_mut(), || {
        let spec = unsafe { str_arg(spec, "spec") }?;
        let cache = unsafe { opt_str_arg(cache_dir, "cache_dir") }?.map(std::path::PathBuf::from);
        Ok(out_string(crate::hf::plan(spec, cache.as_deref())?.to_json().to_string()))
    })
}

/// The model cache as JSON: `{"path", "free", "total", "bytes", "entries": [{"name", "repo",
/// "path", "bytes", "files", "modified", "last_used", "ggufs", "usable", "specs"}]}`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_cache_list(cache_dir: *const c_char) -> *mut c_char {
    guard(std::ptr::null_mut(), || {
        let cache = unsafe { opt_str_arg(cache_dir, "cache_dir") }?.map(std::path::PathBuf::from);
        Ok(out_string(crate::model_cache::to_json(cache.as_deref())?.to_string()))
    })
}

/// Deletes the cache entry `name` (a folder name `org--name` or a repo id `org/name`; nothing
/// outside the cache directory); returns the bytes freed, or -1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_cache_remove(cache_dir: *const c_char, name: *const c_char) -> i64 {
    guard(-1, || {
        let cache = unsafe { opt_str_arg(cache_dir, "cache_dir") }?.map(std::path::PathBuf::from);
        let name = unsafe { str_arg(name, "name") }?;
        Ok(crate::model_cache::remove(name, cache.as_deref())? as i64)
    })
}

/// Frees an engine (NULL is ignored). No other call on it may be running.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_engine_free(e: *mut OxiEngine) {
    if !e.is_null() {
        guard((), || {
            drop(unsafe { Box::from_raw(e) });
            Ok(())
        })
    }
}

fn lock(e: &OxiEngine) -> std::sync::MutexGuard<'_, Engine> {
    e.engine.lock().unwrap_or_else(|p| p.into_inner())
}

/// Sets a conversation or sampling setting (see `oxinfer.h`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_engine_set(e: *mut OxiEngine, key: *const c_char, value: *const c_char) -> c_int {
    guard(-1, || {
        let e = unsafe { engine(e) }?;
        let key = unsafe { str_arg(key, "key") }?;
        let value = unsafe { opt_str_arg(value, "value") }?;
        let mut g = lock(e);
        let v = value.unwrap_or("");
        let num = |what: &str| -> Result<f64> { v.parse().map_err(|_| anyhow!("{key}: expected {what}, got {v:?}")) };
        let mut s: SamplingParams = g.sampling();
        match key {
            "system" => {
                g.config_mut().system = match value {
                    None => SystemPrompt::Default,
                    Some("") => SystemPrompt::None,
                    Some(t) => SystemPrompt::Text(t.to_string()),
                }
            }
            "think" => g.config_mut().think = num("0 or 1")? != 0.0,
            "reasoning_effort" => {
                g.config_mut().reasoning_effort = match value {
                    None | Some("") => None,
                    Some(e) => Some(e.parse().map_err(|e: String| anyhow!(e))?),
                };
                if crate::chat::ReasoningEffort::is_none(v) {
                    g.config_mut().think = false;
                }
            }
            "max_tokens" => g.config_mut().max_tokens = num("a count")? as usize,
            "response_format" => {
                g.config_mut().response_format = match value {
                    None | Some("") | Some("text") => crate::engine::ResponseFormat::Text,
                    Some("json_object") => crate::engine::ResponseFormat::JsonObject,
                    Some(j) => crate::engine::ResponseFormat::from_json(&serde_json::from_str(j).context("response_format is not JSON")?)?,
                }
            }
            "temperature" => s.temperature = num("a number")? as f32,
            "top_k" => s.top_k = num("a count")? as usize,
            "top_p" => s.top_p = num("a number")? as f32,
            "seed" => s.seed = v.parse().map_err(|_| anyhow!("seed: expected an integer, got {v:?}"))?,
            "repetition_penalty" => s.repetition_penalty = num("a number")? as f32,
            "min_p" => s.min_p = num("a number")? as f32,
            "no_repeat_ngram" | "no_repeat_ngram_size" => g.config_mut().no_repeat_ngram = num("a count")? as usize,
            _ => bail!(
                "unknown setting {key:?} (system, think, reasoning_effort, max_tokens, response_format, temperature, top_k, top_p, min_p, seed, repetition_penalty, no_repeat_ngram)"
            ),
        }
        if s != g.sampling() {
            g.set_sampling(s);
        }
        Ok(0)
    })
}

fn finish_code(r: &Reply) -> c_int {
    match r.finish {
        StopReason::Stop => 0,
        StopReason::Length => 1,
        StopReason::Cancelled => 2,
    }
}

fn run(
    e: *mut OxiEngine,
    text: *const c_char,
    cb: OxiTokenFn,
    user: *mut c_void,
    f: impl FnOnce(&mut Engine, &str, &mut dyn FnMut(&Delta) -> Flow) -> Result<Reply>,
) -> c_int {
    guard(-1, || {
        let e = unsafe { engine(e) }?;
        let text = unsafe { str_arg(text, "text") }?;
        let mut g = lock(e);
        let mut on_delta = |d: &Delta| -> Flow {
            match cb {
                Some(cb) if !d.text.is_empty() => {
                    let r = unsafe { cb(user, d.text.as_ptr() as *const c_char, d.text.len(), d.thinking as c_int) };
                    if r != 0 { Flow::Stop } else { Flow::Continue }
                }
                _ => Flow::Continue,
            }
        };
        let reply = f(&mut g, text, &mut on_delta)?;
        Ok(finish_code(&reply))
    })
}

/// Sends a user message and streams the reply. Returns 0 (stop token), 1 (length limit),
/// 2 (cancelled) or -1 (error).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_engine_send(e: *mut OxiEngine, text: *const c_char, cb: OxiTokenFn, user: *mut c_void) -> c_int {
    run(e, text, cb, user, |g, t, d| g.send(t, d))
}

/// Sends a user message with attachments (`media_json`, see `oxinfer.h`) and streams the reply;
/// returns as `oxi_engine_send`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_engine_send_media(
    e: *mut OxiEngine,
    text: *const c_char,
    media_json: *const c_char,
    cb: OxiTokenFn,
    user: *mut c_void,
) -> c_int {
    let media = match unsafe { opt_str_arg(media_json, "media_json") }.and_then(|j| match j {
        None => Ok(Attachments::default()),
        Some(j) => Attachments::from_json(&serde_json::from_str(j).context("media_json is not JSON")?),
    }) {
        Ok(m) => m,
        Err(err) => return guard(-1, || Err(err)),
    };
    run(e, text, cb, user, |g, t, d| g.send_with_media(t, &media, d))
}

/// Feeds raw text (no chat template) and streams the continuation; returns as `oxi_engine_send`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_engine_complete(e: *mut OxiEngine, text: *const c_char, cb: OxiTokenFn, user: *mut c_void) -> c_int {
    run(e, text, cb, user, |g, t, d| g.complete(t, d))
}

/// Runs a whole conversation (`messages_json`, a JSON array of messages, see `oxinfer.h`) and
/// streams the next reply; returns as `oxi_engine_send`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_engine_chat(e: *mut OxiEngine, messages_json: *const c_char, cb: OxiTokenFn, user: *mut c_void) -> c_int {
    run(e, messages_json, cb, user, |g, t, d| {
        let v: serde_json::Value = serde_json::from_str(t).context("messages_json is not JSON")?;
        let msgs = v
            .as_array()
            .context("messages_json: expected an array")?
            .iter()
            .map(crate::engine::Message::from_json)
            .collect::<Result<Vec<_>>>()?;
        g.chat(&msgs, d)
    })
}

/// Starts a new conversation.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_engine_reset(e: *mut OxiEngine) -> c_int {
    guard(-1, || {
        lock(unsafe { engine(e) }?).reset();
        Ok(0)
    })
}

/// Stops the running generation (any thread).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_engine_cancel(e: *const OxiEngine) {
    if let Some(e) = unsafe { e.as_ref() } {
        e.cancel.cancel();
    }
}

/// opencode's configuration at `dir` (NULL: the detected one).
fn opencode_config(dir: Option<&str>) -> Result<crate::opencode::Config> {
    match dir {
        Some(d) => Ok(crate::opencode::Config::at(d)),
        None => crate::opencode::detect().context("opencode is not set up for this user (no ~/.config/opencode)"),
    }
}

/// opencode's configuration as JSON: `{"dir", "path", "models"}` (the ids of the `oxinfer`
/// provider), or NULL when opencode is not set up for this user.
#[unsafe(no_mangle)]
pub extern "C" fn oxi_opencode_detect() -> *mut c_char {
    guard(std::ptr::null_mut(), || {
        let c = opencode_config(None)?;
        let v = serde_json::json!({"dir": c.dir(), "path": c.path(), "models": c.models()?});
        Ok(out_string(v.to_string()))
    })
}

/// Adds the loaded model to opencode's configuration as model `id` of the `oxinfer` provider.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_opencode_add(
    e: *mut OxiEngine,
    id: *const c_char,
    base_url: *const c_char,
    api_key: *const c_char,
    dir: *const c_char,
) -> *mut c_char {
    guard(std::ptr::null_mut(), || {
        let caps = lock(unsafe { engine(e) }?).capabilities();
        let id = unsafe { str_arg(id, "id") }?;
        let provider = crate::opencode::Provider {
            base_url: unsafe { str_arg(base_url, "base_url") }?.to_string(),
            api_key: unsafe { opt_str_arg(api_key, "api_key") }?.map(str::to_string),
        };
        let cfg = opencode_config(unsafe { opt_str_arg(dir, "dir") }?)?;
        let c = cfg.add(&provider, &crate::opencode::Model::new(id, &caps))?;
        Ok(out_string(serde_json::to_string(&c)?))
    })
}

/// Removes model `id` from opencode's configuration (and the provider when it has none left).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_opencode_remove(id: *const c_char, dir: *const c_char) -> *mut c_char {
    guard(std::ptr::null_mut(), || {
        let id = unsafe { str_arg(id, "id") }?;
        let cfg = opencode_config(unsafe { opt_str_arg(dir, "dir") }?)?;
        Ok(out_string(serde_json::to_string(&cfg.remove(id)?)?))
    })
}

/// Model information as JSON.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_engine_info_json(e: *mut OxiEngine) -> *mut c_char {
    guard(std::ptr::null_mut(), || {
        let g = lock(unsafe { engine(e) }?);
        let i = g.info();
        let dm = g.device_memory();
        let st = g.streamer().map(|s| {
            let (p, o) = (s.plan(), s.options());
            serde_json::json!({
                "cache_budget": o.cache_budget,
                "resident_bytes": p.resident_bytes,
                "streamed_bytes_per_pass": p.streamed_bytes,
                "expert_bytes": p.part_bytes,
                "expert_cache_bytes": p.part_cache_bytes,
                "expert_cache_warm_bytes": p.warm_part_bytes,
                "cold_start": o.cold_start,
                "flash_bytes_per_sec": o.flash_bytes_per_sec,
                "gpu_decode": crate::gpu::stream_decode_enabled(),
            })
        });
        let v = serde_json::json!({
            "path": i.path.to_string_lossy(),
            "model_type": i.model_type,
            "family": format!("{:?}", i.family),
            "layers": i.layers,
            "hidden_size": i.hidden_size,
            "vocab_size": i.vocab_size,
            "quant": i.quant.as_str(),
            "format": i.format,
            "checkpoint_bytes": i.checkpoint_bytes,
            "streamed_bytes": i.streamed_bytes,
            "device": i.device,
            "threads": i.threads,
            "mmap": i.mmap,
            "speculative": format!("{:?}", i.speculative),
            "load_secs": i.load_secs,
            "coreml": i.coreml.as_ref().map(|c| serde_json::json!({
                "units": c.units.as_str(),
                "prefill": c.prefill.as_str(),
                "architecture": c.architecture,
                "context_length": c.context_length,
                "batch_size": c.batch_size,
                "chunks": c.chunks,
                "recurrent": c.recurrent,
            })),
            "decision": g.decision_assets().map(|d| d.info_json()),
            "capabilities": g.capabilities(),
            "stream": st,
            "device_memory": serde_json::json!({
                "total": dm.total,
                "app_available": dm.app_available,
                "gpu_working_set": dm.gpu_working_set,
                "stream_budget": dm.budget(),
            }),
        });
        Ok(out_string(v.to_string()))
    })
}

/// Statistics of the last turn as JSON.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_engine_stats_json(e: *mut OxiEngine) -> *mut c_char {
    guard(std::ptr::null_mut(), || {
        let g = lock(unsafe { engine(e) }?);
        let s = g.stats();
        let v = serde_json::json!({
            "prompt_tokens": s.prompt_tokens,
            "prefill_secs": s.prefill_secs,
            "prefill_tok_s": s.prefill_tok_s(),
            "generated_tokens": s.generated_tokens,
            "decode_secs": s.decode_secs,
            "decode_tok_s": s.decode_tok_s(),
            "forwards": s.forwards,
            "drafted": s.drafted,
            "accepted": s.accepted,
            "acceptance": s.acceptance(),
            "context_tokens": s.context_tokens,
            "cached_tokens": s.cached_tokens,
            "restored_tokens": s.restored_tokens,
            "restore_secs": s.restore_secs,
        });
        Ok(out_string(v.to_string()))
    })
}

/// Saves the session (caches and tokens) to a file; returns its size in bytes, or -1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_engine_save_session(e: *mut OxiEngine, path: *const c_char) -> i64 {
    guard(-1, || {
        let path = unsafe { str_arg(path, "path") }?;
        let n = lock(unsafe { engine(e) }?).save_session(std::path::Path::new(path))?;
        Ok(n as i64)
    })
}

/// Restores a session saved by `oxi_engine_save_session` (same model and options); returns the
/// tokens restored, or -1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_engine_load_session(e: *mut OxiEngine, path: *const c_char) -> i64 {
    guard(-1, || {
        let path = unsafe { str_arg(path, "path") }?;
        let n = lock(unsafe { engine(e) }?).load_session(std::path::Path::new(path))?;
        Ok(n as i64)
    })
}

/// Immutable session snapshot. Can outlive the engine it came from.
pub struct OxiSnapshot(Arc<[u8]>);

/// Saves the current conversation to a new snapshot owned by the caller.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_engine_snapshot(e: *mut OxiEngine) -> *mut OxiSnapshot {
    guard(std::ptr::null_mut(), || {
        let bytes = lock(unsafe { engine(e) }?).save_session_bytes()?;
        Ok(Box::into_raw(Box::new(OxiSnapshot(bytes))))
    })
}

/// Restores a snapshot without consuming it. Returns the token count or -1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_engine_restore(e: *mut OxiEngine, snapshot: *const OxiSnapshot) -> i64 {
    guard(-1, || {
        let s = unsafe { snapshot.as_ref() }.context("snapshot is NULL")?;
        let n = lock(unsafe { engine(e) }?).load_session_bytes(s.0.clone())?;
        Ok(n as i64)
    })
}

/// Borrows the snapshot's bytes until [`oxi_snapshot_free`]. Writes the byte count to `len`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_snapshot_data(snapshot: *const OxiSnapshot, len: *mut usize) -> *const u8 {
    guard(std::ptr::null(), || {
        let n = unsafe { len.as_mut() }.context("length pointer is NULL")?;
        *n = 0;
        let s = unsafe { snapshot.as_ref() }.context("snapshot is NULL")?;
        *n = s.0.len();
        Ok(s.0.as_ptr())
    })
}

/// Copies the given bytes into an independent snapshot. The format, model
/// and checksum are checked when the caller restores it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_snapshot_from_bytes(data: *const u8, len: usize) -> *mut OxiSnapshot {
    guard(std::ptr::null_mut(), || {
        if data.is_null() || len == 0 || len > isize::MAX as usize {
            bail!("expected a nonempty session snapshot");
        }
        // SAFETY: the caller supplies a readable buffer of len bytes.
        let bytes = unsafe { std::slice::from_raw_parts(data, len) };
        Ok(Box::into_raw(Box::new(OxiSnapshot(Arc::from(bytes)))))
    })
}

/// Releases a snapshot and invalidates its borrowed data. NULL is ignored.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_snapshot_free(snapshot: *mut OxiSnapshot) {
    if !snapshot.is_null() {
        drop(unsafe { Box::from_raw(snapshot) });
    }
}

#[cfg(test)]
#[test]
fn c_snapshot_outlives_engine_and_round_trips_bytes() {
    use std::ptr::{null, null_mut};
    let dir = crate::testdir::path("c-snapshot");
    crate::qwen::tiny::write_dense(&dir, false).unwrap();
    let path = CString::new(dir.to_str().unwrap()).unwrap();
    // SAFETY: use only handles returned by the API, and keep each
    // snapshot alive through the last read of its bytes.
    unsafe {
        let load = || oxi_engine_load(path.as_ptr(), c"device=cpu;lookup=0;prompt_cache=none".as_ptr(), None, null_mut());
        let e = load();
        assert!(!e.is_null());
        assert_eq!(oxi_engine_set(e, c"max_tokens".as_ptr(), c"3".as_ptr()), 0);
        assert!(oxi_engine_complete(e, c"Over the water".as_ptr(), None, null_mut()) >= 0);
        let s = oxi_engine_snapshot(e);
        assert!(!s.is_null());
        oxi_engine_free(e);
        let mut n = 0;
        let b = oxi_snapshot_data(s, &mut n);
        assert!(!b.is_null() && n > 0);
        let copy = oxi_snapshot_from_bytes(b, n);
        let truncated = oxi_snapshot_from_bytes(b, n - 1);
        oxi_snapshot_free(s);
        let e = load();
        let restored = oxi_engine_restore(e, copy);
        assert!(restored > 0);
        assert_eq!(oxi_engine_reset(e), 0);
        assert_eq!(oxi_engine_restore(e, copy), restored);
        assert_eq!(oxi_engine_restore(e, truncated), -1);
        assert_eq!(oxi_engine_restore(e, null()), -1);
        assert!(oxi_snapshot_data(null(), &mut n).is_null());
        assert_eq!(n, 0);
        assert!(oxi_snapshot_data(copy, null_mut()).is_null());
        assert!(oxi_snapshot_from_bytes(null(), 1).is_null());
        assert!(oxi_engine_snapshot(null_mut()).is_null());
        oxi_snapshot_free(truncated);
        oxi_snapshot_free(copy);
        oxi_snapshot_free(null_mut());
        oxi_engine_free(e);
    }
    std::fs::remove_dir_all(dir).ok();
}

/// Writes the conversation waiting for the prompt cache (option `prompt_cache`); returns 1 if a
/// snapshot was written, 0 if none was needed, -1 on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_engine_flush_prompt_cache(e: *mut OxiEngine) -> c_int {
    guard(-1, || Ok(c_int::from(lock(unsafe { engine(e) }?).flush_prompt_cache()?)))
}

/// Removes this model's snapshots from the prompt cache (option `prompt_cache`; other models'
/// stay) and drops the conversation waiting to be stored. Returns the snapshots removed, or -1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_engine_clear_prompt_cache(e: *mut OxiEngine) -> i64 {
    guard(-1, || Ok(lock(unsafe { engine(e) }?).clear_prompt_cache().0 as i64))
}

/// Detected CPU features and GPUs (the CLI's `--devices` report).
#[unsafe(no_mangle)]
pub extern "C" fn oxi_devices() -> *mut c_char {
    guard(std::ptr::null_mut(), || Ok(out_string(crate::platform::detect().report())))
}

/// The degraded-mode warnings recorded so far (`gpu::warnings`: matrix-unit kernels that failed
/// to compile, a GPU backend that failed to start, ...), as a JSON array of strings; `[]` when the
/// process runs as its hardware allows.
#[unsafe(no_mangle)]
pub extern "C" fn oxi_warnings() -> *mut c_char {
    guard(std::ptr::null_mut(), || {
        Ok(out_string(serde_json::Value::from(crate::gpu::warnings()).to_string()))
    })
}

/// A typed decision (Jev or Jeff, see `oxinfer.h`): a `/v1/decide` JSON request in, the JSON
/// response out.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_decide(e: *mut OxiEngine, request_json: *const c_char) -> *mut c_char {
    guard(std::ptr::null_mut(), || {
        let e = unsafe { engine(e) }?;
        let req = unsafe { str_arg(request_json, "request_json") }?;
        let req: serde_json::Value = serde_json::from_str(req).context("request_json is not JSON")?;
        let out = lock(e).decide_json(&req)?;
        Ok(out_string(out.to_string()))
    })
}

/// The decision assets as JSON (`/v1/decide/info`), or NULL with an error when none are loaded.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_decide_info_json(e: *mut OxiEngine) -> *mut c_char {
    guard(std::ptr::null_mut(), || {
        let g = lock(unsafe { engine(e) }?);
        let d = g.decision_assets().context("no decision assets loaded")?;
        Ok(out_string(d.info_json().to_string()))
    })
}

/// A CellGemma prediction (see `oxinfer.h`): a `/v1/perturbations` JSON request in, the JSON
/// response out.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_perturb(e: *mut OxiEngine, request_json: *const c_char) -> *mut c_char {
    guard(std::ptr::null_mut(), || {
        let e = unsafe { engine(e) }?;
        let req = unsafe { str_arg(request_json, "request_json") }?;
        let req: serde_json::Value = serde_json::from_str(req).context("request_json is not JSON")?;
        let out = lock(e).perturb_json(&req)?;
        Ok(out_string(out.to_string()))
    })
}

/// The CellGemma assets of the loaded checkpoint as JSON (decoders, sample controls), or NULL
/// with an error when it is not CellGemma.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_perturb_info_json(e: *mut OxiEngine) -> *mut c_char {
    guard(std::ptr::null_mut(), || {
        let path = lock(unsafe { engine(e) }?).info().path.clone();
        Ok(out_string(crate::cellgemma::info_json(&path)?.to_string()))
    })
}

// ---- LoRA adapters --------------------------------------------------------------------------

/// The LoRA adapters attached at load (`lora=` options) as a JSON array of `{"index", "path",
/// "format", "rank", "alpha", "strength", "modules", "merged", "bytes", "skipped"}`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_engine_loras_json(e: *mut OxiEngine) -> *mut c_char {
    guard(std::ptr::null_mut(), || {
        let g = lock(unsafe { engine(e) }?);
        let v: Vec<serde_json::Value> = g
            .loras()
            .iter()
            .enumerate()
            .map(|(i, l)| {
                serde_json::json!({
                    "index": i,
                    "path": l.path.to_string_lossy(),
                    "format": l.format,
                    "rank": l.rank,
                    "alpha": l.alpha,
                    "strength": l.strength_now(),
                    "modules": l.modules,
                    "merged": l.merged,
                    "bytes": l.bytes,
                    "skipped": l.skipped,
                })
            })
            .collect();
        Ok(out_string(serde_json::Value::Array(v).to_string()))
    })
}

/// Sets the strength of LoRA adapter `index` (0 switches it off); the conversation starts again.
/// Returns 0 or -1 (no such adapter, or one merged into the weights).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_engine_set_lora_strength(e: *mut OxiEngine, index: usize, strength: f32) -> c_int {
    guard(-1, || {
        lock(unsafe { engine(e) }?).set_lora_strength(index, strength)?;
        Ok(0)
    })
}

// ---- runtime interventions ------------------------------------------------------------------

/// Sets the runtime interventions (a `crate::intervene::Spec` as JSON; NULL or "" removes them).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_engine_set_interventions(e: *mut OxiEngine, spec_json: *const c_char) -> c_int {
    guard(-1, || {
        let e = unsafe { engine(e) }?;
        let spec = match unsafe { opt_str_arg(spec_json, "spec_json") }?.map(str::trim) {
            None | Some("") | Some("null") => None,
            Some(j) => Some(crate::intervene::Spec::from_json(j)?),
        };
        lock(e).set_interventions(spec)?;
        Ok(0)
    })
}

/// Token hook ([`crate::engine::Engine::set_token_hook`]): `reply` holds the reply's `n`
/// tokens so far (the new one last; `n` is 0 once at the start of a reply); write up to `cap`
/// tokens to force next into `out` and return how many (0: none).
pub type OxiTokenHookFn = Option<unsafe extern "C" fn(user: *mut c_void, reply: *const u32, n: usize, out: *mut u32, cap: usize) -> usize>;

/// The most tokens one hook call may force.
const HOOK_CAP: usize = 4096;

struct CHook {
    cb: unsafe extern "C" fn(*mut c_void, *const u32, usize, *mut u32, usize) -> usize,
    user: *mut c_void,
}
// SAFETY: the caller of `oxi_engine_set_token_hook` promises the callback may run on the
// thread that generates (as for the other callbacks).
unsafe impl Send for CHook {}

impl CHook {
    fn call(&self, reply: &[u32]) -> Vec<u32> {
        let mut out = vec![0u32; HOOK_CAP];
        let n = unsafe { (self.cb)(self.user, reply.as_ptr(), reply.len(), out.as_mut_ptr(), HOOK_CAP) };
        out.truncate(n.min(HOOK_CAP));
        out
    }
}

impl crate::token_hook::TokenHook for CHook {
    fn on_token(&mut self, reply: &[u32]) -> Vec<u32> {
        self.call(reply)
    }
    fn on_start(&mut self) -> Vec<u32> {
        self.call(&[])
    }
}

/// Sets the token hook of the following replies (NULL removes it).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_engine_set_token_hook(e: *mut OxiEngine, hook: OxiTokenHookFn, user: *mut c_void) -> c_int {
    guard(-1, || {
        let e = unsafe { engine(e) }?;
        lock(e).set_token_hook(hook.map(|cb| Box::new(CHook { cb, user }) as Box<dyn crate::token_hook::TokenHook>));
        Ok(0)
    })
}

/// The interventions in effect as JSON (`null` when none).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_engine_interventions_json(e: *mut OxiEngine) -> *mut c_char {
    guard(std::ptr::null_mut(), || {
        let g = lock(unsafe { engine(e) }?);
        Ok(out_string(serde_json::to_string(&g.interventions())?))
    })
}

/// Measures the per-layer median residual norm on `text` for `resid_median` neuron edits.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_engine_calibrate(e: *mut OxiEngine, text: *const c_char) -> *mut c_char {
    guard(std::ptr::null_mut(), || {
        let e = unsafe { engine(e) }?;
        let text = unsafe { str_arg(text, "text") }?;
        let c = lock(e).calibrate(text)?;
        Ok(out_string(serde_json::json!({ "resid_median": c.resid_median }).to_string()))
    })
}

/// The SAE features recorded during the last reply (`sae_inspect`) as JSON.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_engine_sae_features_json(e: *mut OxiEngine) -> *mut c_char {
    guard(std::ptr::null_mut(), || {
        let g = lock(unsafe { engine(e) }?);
        Ok(out_string(serde_json::to_string(&g.sae_features())?))
    })
}

/// Makes a difference-of-means direction file (see `oxinfer.h`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_engine_make_direction(e: *mut OxiEngine, request_json: *const c_char) -> *mut c_char {
    guard(std::ptr::null_mut(), || {
        let e = unsafe { engine(e) }?;
        let req: serde_json::Value =
            serde_json::from_str(unsafe { str_arg(request_json, "request_json") }?).context("request_json is not JSON")?;
        let prompts = |k: &str| -> Result<Vec<String>> {
            match req.get(k) {
                Some(serde_json::Value::String(f)) => crate::intervene::read_prompts(f.as_ref()),
                Some(serde_json::Value::Array(a)) => Ok(a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect()),
                _ => bail!("{k}: a list of prompts or a prompt file"),
            }
        };
        let (pos, neg) = (prompts("positive")?, prompts("negative")?);
        let pool: crate::intervene::Pool = match req.get("pool") {
            Some(p) => serde_json::from_value(p.clone()).context("pool: last or mean")?,
            None => crate::intervene::Pool::Last,
        };
        let chat = req.get("chat").and_then(|v| v.as_bool()).unwrap_or(true);
        let out = req
            .get("output")
            .and_then(|v| v.as_str())
            .context("output: the safetensors file to write")?;
        let d = lock(e).make_direction(&pos, &neg, pool, chat)?;
        crate::intervene::save_vectors(out.as_ref(), &d, &[("kind", "difference of means (positive - negative)".into())])?;
        let norms: serde_json::Map<String, serde_json::Value> = d
            .iter()
            .map(|(l, v)| (l.to_string(), serde_json::json!(v.iter().map(|x| x * x).sum::<f32>().sqrt())))
            .collect();
        Ok(out_string(
            serde_json::json!({ "output": out, "layers": d.len(), "norms": norms }).to_string(),
        ))
    })
}

// ---- speech to text (Whisper) ---------------------------------------------------------------

/// Receives one finished segment as JSON (`len` bytes, not NUL-terminated); return non-zero to
/// stop the transcription.
pub type OxiSegmentFn = Option<unsafe extern "C" fn(user: *mut c_void, segment_json: *const c_char, len: usize) -> c_int>;

/// A Whisper model handle.
pub struct OxiTranscriber {
    cancel: CancelHandle,
    asr: Mutex<crate::whisper::Transcriber>,
}

unsafe fn transcriber<'a>(t: *const OxiTranscriber) -> Result<&'a OxiTranscriber> {
    unsafe { t.as_ref() }.context("transcriber is NULL")
}

/// Loads a Whisper model (directory or repo id; `key=value` options as for engines).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_transcriber_load(
    model: *const c_char,
    options: *const c_char,
    progress: OxiProgressFn,
    user: *mut c_void,
) -> *mut OxiTranscriber {
    guard(std::ptr::null_mut(), || {
        let model = unsafe { str_arg(model, "model") }?;
        let mut o = crate::whisper::TranscriberOptions::default();
        for item in unsafe { opt_str_arg(options, "options") }?.unwrap_or("").split(['\n', ';']) {
            let item = item.trim();
            if item.is_empty() || item.starts_with('#') {
                continue;
            }
            let (k, v) = item.split_once('=').with_context(|| format!("option {item:?} is not key=value"))?;
            o.set(k.trim(), v.trim())?;
        }
        let t = with_progress(progress, user, || crate::whisper::Transcriber::load(model, &o))?;
        Ok(Box::into_raw(Box::new(OxiTranscriber {
            cancel: t.cancel_handle(),
            asr: Mutex::new(t),
        })))
    })
}

/// Frees a transcriber (NULL is ignored). No other call on it may be running.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_transcriber_free(t: *mut OxiTranscriber) {
    if !t.is_null() {
        guard((), || {
            drop(unsafe { Box::from_raw(t) });
            Ok(())
        })
    }
}

/// Stops the running transcription (any thread); it returns the segments done so far.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_transcriber_cancel(t: *const OxiTranscriber) {
    if let Some(t) = unsafe { t.as_ref() } {
        t.cancel.cancel();
    }
}

/// Model information as JSON.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_transcriber_info_json(t: *mut OxiTranscriber) -> *mut c_char {
    guard(std::ptr::null_mut(), || {
        let t = unsafe { transcriber(t) }?;
        let g = t.asr.lock().unwrap_or_else(|p| p.into_inner());
        Ok(out_string(serde_json::to_string(g.info())?))
    })
}

fn transcribe_common(
    t: *mut OxiTranscriber,
    options_json: *const c_char,
    cb: OxiSegmentFn,
    user: *mut c_void,
    pcm: impl FnOnce() -> Result<Vec<f32>>,
) -> *mut c_char {
    guard(std::ptr::null_mut(), || {
        let t = unsafe { transcriber(t) }?;
        let opts: crate::whisper::TranscribeOptions = match unsafe { opt_str_arg(options_json, "options_json") }?.map(str::trim) {
            Some(s) if !s.is_empty() => serde_json::from_str(s).context("options_json")?,
            _ => Default::default(),
        };
        let samples = pcm()?;
        let g = t.asr.lock().unwrap_or_else(|p| p.into_inner());
        let mut on_segment = |s: &crate::whisper::Segment| -> Flow {
            match cb {
                Some(cb) => {
                    let j = serde_json::to_string(s).unwrap_or_default();
                    let r = unsafe { cb(user, j.as_ptr() as *const c_char, j.len()) };
                    if r != 0 { Flow::Stop } else { Flow::Continue }
                }
                None => Flow::Continue,
            }
        };
        let out = g.transcribe_with(&samples, &opts, &mut on_segment)?;
        Ok(out_string(serde_json::to_string(&out)?))
    })
}

/// Transcribes `n` mono samples in [-1, 1] at `sample_rate` Hz (resampled to 16 kHz). Returns
/// the transcript as JSON.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_transcribe_pcm(
    t: *mut OxiTranscriber,
    samples: *const f32,
    n: usize,
    sample_rate: c_int,
    options_json: *const c_char,
    cb: OxiSegmentFn,
    user: *mut c_void,
) -> *mut c_char {
    transcribe_common(t, options_json, cb, user, || {
        if samples.is_null() && n > 0 {
            bail!("samples is NULL");
        }
        let x = if n == 0 {
            &[][..]
        } else {
            unsafe { std::slice::from_raw_parts(samples, n) }
        };
        let rate = usize::try_from(sample_rate)
            .ok()
            .filter(|&r| r > 0)
            .context("sample_rate must be positive")?;
        Ok(crate::audio::resample(x, rate, crate::whisper::mel::SAMPLE_RATE))
    })
}

/// Transcribes an audio file (decoded with the `media` feature). Returns the transcript as JSON.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_transcribe_file(
    t: *mut OxiTranscriber,
    path: *const c_char,
    options_json: *const c_char,
    cb: OxiSegmentFn,
    user: *mut c_void,
) -> *mut c_char {
    transcribe_common(t, options_json, cb, user, || {
        let path = unsafe { str_arg(path, "path") }?;
        #[cfg(feature = "media")]
        {
            crate::whisper::Transcriber::load_audio(std::path::Path::new(path))
        }
        #[cfg(not(feature = "media"))]
        {
            let _ = path;
            bail!("decoding audio files needs the `media` feature; use oxi_transcribe_pcm")
        }
    })
}

// ---- Janus-Pro (text to image, image understanding) ----------------------------------------

/// Receives one generated image: `index` in the batch, tightly packed RGB8 (`len` =
/// `width * height * 3` bytes, valid during the call only).
pub type OxiImageFn =
    Option<unsafe extern "C" fn(user: *mut c_void, index: c_int, width: c_int, height: c_int, rgb: *const u8, len: usize)>;
/// Receives image-generation progress (`step` of `steps` image tokens); return non-zero to cancel.
pub type OxiStepFn = Option<unsafe extern "C" fn(user: *mut c_void, step: c_int, steps: c_int) -> c_int>;

/// A Janus-Pro or JanusFlow model handle.
pub struct OxiJanus {
    cancel: crate::janus::CancelHandle,
    model: Mutex<crate::janus::Janus>,
    /// The conversation of `oxi_janus_chat`.
    chat: Mutex<crate::janus::Conversation>,
}

unsafe fn janus<'a>(j: *const OxiJanus) -> Result<&'a OxiJanus> {
    unsafe { j.as_ref() }.context("janus is NULL")
}

fn lock_janus(j: &OxiJanus) -> std::sync::MutexGuard<'_, crate::janus::Janus> {
    j.model.lock().unwrap_or_else(|p| p.into_inner())
}

/// Loads a Janus-Pro or JanusFlow model (directory or repo id; `key=value` options: quant, mmap,
/// device, cache_dir, generation, understanding, vae).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_janus_load(
    model: *const c_char,
    options: *const c_char,
    progress: OxiProgressFn,
    user: *mut c_void,
) -> *mut OxiJanus {
    guard(std::ptr::null_mut(), || {
        let model = unsafe { str_arg(model, "model") }?;
        let mut o = crate::janus::JanusOptions::default();
        for item in unsafe { opt_str_arg(options, "options") }?.unwrap_or("").split(['\n', ';']) {
            let item = item.trim();
            if item.is_empty() || item.starts_with('#') {
                continue;
            }
            let (k, v) = item.split_once('=').with_context(|| format!("option {item:?} is not key=value"))?;
            o.set(k.trim(), v.trim())?;
        }
        let j = with_progress(progress, user, || crate::janus::Janus::load(model, &o))?;
        Ok(Box::into_raw(Box::new(OxiJanus {
            cancel: j.cancel_handle(),
            model: Mutex::new(j),
            chat: Mutex::new(Default::default()),
        })))
    })
}

/// Frees a Janus model (NULL is ignored). No other call on it may be running.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_janus_free(j: *mut OxiJanus) {
    if !j.is_null() {
        guard((), || {
            drop(unsafe { Box::from_raw(j) });
            Ok(())
        })
    }
}

/// Stops the running generation or answer (any thread).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_janus_cancel(j: *const OxiJanus) {
    if let Some(j) = unsafe { j.as_ref() } {
        j.cancel.cancel();
    }
}

/// Text to image (Janus-Pro and JanusFlow): generates `parallel_size` 384x384 images for `prompt` (`options_json`: see
/// `oxinfer.h`), each passed to `on_image`. Returns the number of images, or -1 (error or
/// cancelled).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_janus_generate(
    j: *mut OxiJanus,
    prompt: *const c_char,
    options_json: *const c_char,
    on_image: OxiImageFn,
    on_step: OxiStepFn,
    user: *mut c_void,
) -> c_int {
    guard(-1, || {
        let j = unsafe { janus(j) }?;
        let prompt = unsafe { str_arg(prompt, "prompt") }?;
        let opts: crate::janus::ImageOptions = match unsafe { opt_str_arg(options_json, "options_json") }?.map(str::trim) {
            Some(s) if !s.is_empty() => serde_json::from_str(s).context("options_json")?,
            _ => Default::default(),
        };
        let g = lock_janus(j);
        let mut progress = |p: crate::janus::Progress| -> Flow {
            match on_step {
                Some(cb) if unsafe { cb(user, p.step as c_int, p.steps as c_int) } != 0 => Flow::Stop,
                _ => Flow::Continue,
            }
        };
        let (imgs, _) = g.generate_images(prompt, &opts, &mut progress)?;
        if let Some(cb) = on_image {
            for (i, img) in imgs.iter().enumerate() {
                unsafe {
                    cb(
                        user,
                        i as c_int,
                        img.width as c_int,
                        img.height as c_int,
                        img.rgb.as_ptr(),
                        img.rgb.len(),
                    )
                };
            }
        }
        Ok(imgs.len() as c_int)
    })
}

fn janus_answer(
    j: *mut OxiJanus,
    question: *const c_char,
    options_json: *const c_char,
    cb: OxiTokenFn,
    user: *mut c_void,
    images: impl FnOnce() -> Result<Vec<crate::video::RgbImage>>,
) -> *mut c_char {
    janus_turn(j, question, options_json, cb, user, false, images)
}

/// One question: of the handle's conversation (`chat`), or on its own.
fn janus_turn(
    j: *mut OxiJanus,
    question: *const c_char,
    options_json: *const c_char,
    cb: OxiTokenFn,
    user: *mut c_void,
    chat: bool,
    images: impl FnOnce() -> Result<Vec<crate::video::RgbImage>>,
) -> *mut c_char {
    guard(std::ptr::null_mut(), || {
        let j = unsafe { janus(j) }?;
        let question = unsafe { str_arg(question, "question") }?;
        let opts: crate::janus::ChatOptions = match unsafe { opt_str_arg(options_json, "options_json") }?.map(str::trim) {
            Some(s) if !s.is_empty() => serde_json::from_str(s).context("options_json")?,
            _ => Default::default(),
        };
        let images = images()?;
        let g = lock_janus(j);
        let mut on_text = |t: &str| -> Flow {
            match cb {
                Some(cb) if !t.is_empty() && unsafe { cb(user, t.as_ptr() as *const c_char, t.len(), 0) } != 0 => Flow::Stop,
                _ => Flow::Continue,
            }
        };
        if !chat {
            return Ok(out_string(g.understand(question, &images, &opts, &mut on_text)?));
        }
        let mut conv = j.chat.lock().unwrap_or_else(|p| p.into_inner());
        let r = g.ask(&mut conv, question, &images, &opts, &mut on_text);
        if r.is_err() {
            // A failed turn leaves the state out of step: start over.
            *conv = Default::default();
        }
        Ok(out_string(r?))
    })
}

fn janus_image_paths(images_json: *const c_char) -> Result<Vec<crate::video::RgbImage>> {
    let paths: Vec<String> = match unsafe { opt_str_arg(images_json, "images_json") }?.map(str::trim) {
        Some(s) if !s.is_empty() => serde_json::from_str(s).context("images_json: expected an array of paths")?,
        _ => Vec::new(),
    };
    if paths.is_empty() {
        return Ok(Vec::new());
    }
    #[cfg(feature = "media")]
    {
        let m = crate::media::Media::new();
        paths.iter().map(|p| m.load_image(std::path::Path::new(p))).collect()
    }
    #[cfg(not(feature = "media"))]
    bail!("decoding image files needs the `media` feature; use oxi_janus_understand_rgb")
}

/// The next turn of the handle's conversation: as [`oxi_janus_understand`], but the model knows
/// the earlier questions, their images and its answers. `images_json` holds the images this
/// question adds (NULL for none). An error ends the conversation.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_janus_chat(
    j: *mut OxiJanus,
    question: *const c_char,
    images_json: *const c_char,
    options_json: *const c_char,
    cb: OxiTokenFn,
    user: *mut c_void,
) -> *mut c_char {
    janus_turn(j, question, options_json, cb, user, true, || janus_image_paths(images_json))
}

/// Forgets the conversation of [`oxi_janus_chat`]: the next call starts a new one.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_janus_chat_reset(j: *mut OxiJanus) {
    guard((), || {
        let j = unsafe { janus(j) }?;
        *j.chat.lock().unwrap_or_else(|p| p.into_inner()) = Default::default();
        Ok(())
    })
}

/// Answers `question` about the images in `images_json` (a JSON array of file paths, decoded
/// with the `media` feature; NULL for none), streaming the text to `cb`. Returns the answer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_janus_understand(
    j: *mut OxiJanus,
    question: *const c_char,
    images_json: *const c_char,
    options_json: *const c_char,
    cb: OxiTokenFn,
    user: *mut c_void,
) -> *mut c_char {
    janus_answer(j, question, options_json, cb, user, || janus_image_paths(images_json))
}

/// [`oxi_janus_understand`] with one image given as tightly packed RGB8 pixels.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn oxi_janus_understand_rgb(
    j: *mut OxiJanus,
    question: *const c_char,
    rgb: *const u8,
    width: c_int,
    height: c_int,
    options_json: *const c_char,
    cb: OxiTokenFn,
    user: *mut c_void,
) -> *mut c_char {
    janus_answer(j, question, options_json, cb, user, || {
        let (w, h) = (usize::try_from(width)?, usize::try_from(height)?);
        if rgb.is_null() || w == 0 || h == 0 {
            bail!("rgb is NULL or the size is empty");
        }
        let data = unsafe { std::slice::from_raw_parts(rgb, w * h * 3) }.to_vec();
        Ok(vec![crate::video::RgbImage { width: w, height: h, data }])
    })
}

// ---- Nemotron-Labs-Image (autoregressive text to image) ---------------------------------------

/// A Nemotron-Labs-Image model handle.
pub struct OxiNemotronImage {
    cancel: crate::nemotron_image::CancelHandle,
    model: Mutex<crate::nemotron_image::NemotronImage>,
}

/// Loads a Nemotron-Labs-Image checkpoint (directory, GGUF file or repo id; `key=value` options:
/// quant, mmap, device, cache_dir, tokenizer, vit_precision, encoder).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_nemotron_image_load(
    model: *const c_char,
    options: *const c_char,
    progress: OxiProgressFn,
    user: *mut c_void,
) -> *mut OxiNemotronImage {
    guard(std::ptr::null_mut(), || {
        let model = unsafe { str_arg(model, "model") }?;
        let mut o = crate::nemotron_image::LoadOptions::default();
        for item in unsafe { opt_str_arg(options, "options") }?.unwrap_or("").split(['\n', ';']) {
            let item = item.trim();
            if item.is_empty() || item.starts_with('#') {
                continue;
            }
            let (k, v) = item.split_once('=').with_context(|| format!("option {item:?} is not key=value"))?;
            o.set(k.trim(), v.trim())?;
        }
        let m = with_progress(progress, user, || crate::nemotron_image::NemotronImage::load(model, &o))?;
        Ok(Box::into_raw(Box::new(OxiNemotronImage {
            cancel: m.cancel_handle(),
            model: Mutex::new(m),
        })))
    })
}

/// Frees a Nemotron-Labs-Image model (NULL is ignored). No other call on it may be running.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_nemotron_image_free(m: *mut OxiNemotronImage) {
    if !m.is_null() {
        guard((), || {
            drop(unsafe { Box::from_raw(m) });
            Ok(())
        })
    }
}

/// Stops the running generation (any thread).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_nemotron_image_cancel(m: *const OxiNemotronImage) {
    if let Some(m) = unsafe { m.as_ref() } {
        m.cancel.cancel();
    }
}

/// Text to image: `num_images` images for `prompt` (`images_json`: source image paths, NULL for
/// none; `options_json`: see `oxinfer.h`), each passed to `on_image`. Returns the number of
/// images, or -1 (error or cancelled).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_nemotron_image_generate(
    m: *mut OxiNemotronImage,
    prompt: *const c_char,
    images_json: *const c_char,
    options_json: *const c_char,
    on_image: OxiImageFn,
    on_step: OxiStepFn,
    user: *mut c_void,
) -> c_int {
    guard(-1, || {
        let m = unsafe { m.as_ref() }.context("model is NULL")?;
        let prompt = unsafe { str_arg(prompt, "prompt") }?;
        let opts: crate::nemotron_image::GenerateOptions = match unsafe { opt_str_arg(options_json, "options_json") }?.map(str::trim) {
            Some(s) if !s.is_empty() => serde_json::from_str(s).context("options_json")?,
            _ => Default::default(),
        };
        let sources = janus_image_paths(images_json)?;
        let g = m.model.lock().unwrap_or_else(|p| p.into_inner());
        let mut progress = |p: crate::nemotron_image::Progress| -> Flow {
            match on_step {
                Some(cb) if unsafe { cb(user, (p.image * p.steps + p.step) as c_int, (p.images * p.steps) as c_int) } != 0 => Flow::Stop,
                _ => Flow::Continue,
            }
        };
        let (imgs, _) = g.generate(prompt, &sources, &opts, &mut progress)?;
        if let Some(cb) = on_image {
            for (i, im) in imgs.iter().enumerate() {
                let img = &im.image;
                unsafe {
                    cb(
                        user,
                        i as c_int,
                        img.width as c_int,
                        img.height as c_int,
                        img.rgb.as_ptr(),
                        img.rgb.len(),
                    )
                };
            }
        }
        Ok(imgs.len() as c_int)
    })
}

// ---- Qwen-Image (image editing, text to image) ------------------------------------------------

/// A Qwen-Image pipeline handle.
pub struct OxiQwenImage {
    cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
    pipe: Mutex<crate::qwen_image::Pipeline>,
}

/// Loads a Qwen-Image diffusers folder or repo id (`key=value` options, see the header).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_qwen_image_load(
    model: *const c_char,
    options: *const c_char,
    progress: OxiProgressFn,
    user: *mut c_void,
) -> *mut OxiQwenImage {
    guard(std::ptr::null_mut(), || {
        let model = unsafe { str_arg(model, "model") }?;
        let mut o = crate::qwen_image::Options::default();
        for item in unsafe { opt_str_arg(options, "options") }?.unwrap_or("").split(['\n', ';']) {
            let item = item.trim();
            if item.is_empty() || item.starts_with('#') {
                continue;
            }
            let (k, v) = item.split_once('=').with_context(|| format!("option {item:?} is not key=value"))?;
            o.set(k.trim(), v.trim())?;
        }
        let p = with_progress(progress, user, || crate::qwen_image::Pipeline::load(model, o))?;
        Ok(Box::into_raw(Box::new(OxiQwenImage {
            cancel: p.cancel_handle(),
            pipe: Mutex::new(p),
        })))
    })
}

/// Frees a Qwen-Image pipeline (NULL is ignored). No other call on it may be running.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_qwen_image_free(q: *mut OxiQwenImage) {
    if !q.is_null() {
        guard((), || {
            drop(unsafe { Box::from_raw(q) });
            Ok(())
        })
    }
}

/// Stops the running edit or generation between denoising steps (any thread).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_qwen_image_cancel(q: *const OxiQwenImage) {
    if let Some(q) = unsafe { q.as_ref() } {
        q.cancel.store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

fn qwen_image_run(
    q: *mut OxiQwenImage,
    request_json: *const c_char,
    on_image: OxiImageFn,
    on_step: OxiStepFn,
    user: *mut c_void,
    extra: impl FnOnce() -> Result<Vec<crate::video::RgbImage>>,
) -> c_int {
    guard(-1, || {
        let q = unsafe { q.as_ref() }.context("pipeline is NULL")?;
        let req: crate::qwen_image::Request =
            serde_json::from_str(unsafe { str_arg(request_json, "request_json") }?).context("request_json")?;
        let mut images: Vec<crate::video::RgbImage> = Vec::new();
        if !req.images.is_empty() {
            #[cfg(feature = "media")]
            {
                let m = crate::media::Media::new();
                for p in &req.images {
                    images.push(m.load_image(std::path::Path::new(p))?);
                }
            }
            #[cfg(not(feature = "media"))]
            bail!("decoding image files needs the `media` feature; use oxi_qwen_image_edit_rgb");
        }
        images.extend(extra()?);
        // The mask and the ControlNet images are files of the request.
        let mut side: Vec<crate::video::RgbImage> = Vec::new();
        if req.mask.is_some() || !req.control_images.is_empty() {
            #[cfg(feature = "media")]
            {
                let m = crate::media::Media::new();
                for p in req.control_images.iter().chain(&req.mask) {
                    side.push(m.load_image(std::path::Path::new(p))?);
                }
            }
            #[cfg(not(feature = "media"))]
            bail!("decoding the mask and control image files needs the `media` feature");
        }
        let mut pipe = q.pipe.lock().unwrap_or_else(|p| p.into_inner());
        if pipe.kind == crate::qwen_image::Kind::Layered {
            bail!(
                "Qwen-Image-Layered returns RGBA layers, which this call cannot pass on: use the library (Pipeline::decompose) or the command line"
            );
        }
        let mut params = pipe.params(&req);
        if req.mask.is_some() {
            params.mask = side.pop();
        }
        params.control = crate::qwen_image::Pipeline::controls(&req, side)?;
        let cancel = q.cancel.clone();
        let mut progress = |i: usize, n: usize| {
            if let Some(cb) = on_step
                && unsafe { cb(user, i as c_int, n as c_int) } != 0
            {
                cancel.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        };
        let (img, _) = if images.is_empty() {
            pipe.generate(&params, &mut progress)?
        } else {
            pipe.edit(&images, &params, &mut progress)?
        };
        if let Some(cb) = on_image {
            unsafe { cb(user, 0, img.width as c_int, img.height as c_int, img.rgb.as_ptr(), img.rgb.len()) };
        }
        Ok(1)
    })
}

/// Edits the images of `request_json` (or generates from the prompt alone without images); the
/// result goes to `on_image`. Returns 1, or -1 (error or cancelled).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_qwen_image_edit(
    q: *mut OxiQwenImage,
    request_json: *const c_char,
    on_image: OxiImageFn,
    on_step: OxiStepFn,
    user: *mut c_void,
) -> c_int {
    qwen_image_run(q, request_json, on_image, on_step, user, || Ok(Vec::new()))
}

/// [`oxi_qwen_image_edit`] with `n` more input images given as tightly packed RGB8 pixels
/// (after those of `request_json`).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn oxi_qwen_image_edit_rgb(
    q: *mut OxiQwenImage,
    request_json: *const c_char,
    rgb: *const *const u8,
    widths: *const c_int,
    heights: *const c_int,
    n: c_int,
    on_image: OxiImageFn,
    on_step: OxiStepFn,
    user: *mut c_void,
) -> c_int {
    qwen_image_run(q, request_json, on_image, on_step, user, || {
        let n = usize::try_from(n)?;
        if n > 0 && (rgb.is_null() || widths.is_null() || heights.is_null()) {
            bail!("rgb, widths or heights is NULL");
        }
        (0..n)
            .map(|i| {
                let (p, w, h) = unsafe { (*rgb.add(i), *widths.add(i), *heights.add(i)) };
                let (w, h) = (usize::try_from(w)?, usize::try_from(h)?);
                if p.is_null() || w == 0 || h == 0 {
                    bail!("image {i}: NULL pixels or an empty size");
                }
                let data = unsafe { std::slice::from_raw_parts(p, w * h * 3) }.to_vec();
                Ok(crate::video::RgbImage { width: w, height: h, data })
            })
            .collect()
    })
}

// ---- OmniGen2 (image editing, in-context generation, text to image) -------------------------

/// An OmniGen2 pipeline handle.
pub struct OxiOmniGen2 {
    cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
    pipe: Mutex<crate::omnigen2::Pipeline>,
}

/// Loads an OmniGen2 diffusers folder or repo id (`key=value` options, see the header).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_omnigen2_load(
    model: *const c_char,
    options: *const c_char,
    progress: OxiProgressFn,
    user: *mut c_void,
) -> *mut OxiOmniGen2 {
    guard(std::ptr::null_mut(), || {
        let model = unsafe { str_arg(model, "model") }?;
        let mut o = crate::omnigen2::Options::default();
        for item in unsafe { opt_str_arg(options, "options") }?.unwrap_or("").split(['\n', ';']) {
            let item = item.trim();
            if item.is_empty() || item.starts_with('#') {
                continue;
            }
            let (k, v) = item.split_once('=').with_context(|| format!("option {item:?} is not key=value"))?;
            o.set(k.trim(), v.trim())?;
        }
        let p = with_progress(progress, user, || crate::omnigen2::Pipeline::load(model, o))?;
        Ok(Box::into_raw(Box::new(OxiOmniGen2 {
            cancel: p.cancel_handle(),
            pipe: Mutex::new(p),
        })))
    })
}

/// Frees an OmniGen2 pipeline (NULL is ignored). No other call on it may be running.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_omnigen2_free(q: *mut OxiOmniGen2) {
    if !q.is_null() {
        guard((), || {
            drop(unsafe { Box::from_raw(q) });
            Ok(())
        })
    }
}

/// Stops the running edit or generation between denoising steps (any thread).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_omnigen2_cancel(q: *const OxiOmniGen2) {
    if let Some(q) = unsafe { q.as_ref() } {
        q.cancel.store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Edits the images of `request_json` (or generates from the prompt alone without images), with
/// `n` more input images given as tightly packed RGB8 pixels (after those of the request; `rgb`
/// may be NULL when `n` is 0); the result goes to `on_image`. Returns 1, or -1.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn oxi_omnigen2_edit(
    q: *mut OxiOmniGen2,
    request_json: *const c_char,
    rgb: *const *const u8,
    widths: *const c_int,
    heights: *const c_int,
    n: c_int,
    on_image: OxiImageFn,
    on_step: OxiStepFn,
    user: *mut c_void,
) -> c_int {
    guard(-1, || {
        let q = unsafe { q.as_ref() }.context("pipeline is NULL")?;
        let req: crate::omnigen2::Request =
            serde_json::from_str(unsafe { str_arg(request_json, "request_json") }?).context("request_json")?;
        let mut images: Vec<crate::video::RgbImage> = Vec::new();
        if !req.images.is_empty() {
            #[cfg(feature = "media")]
            {
                let m = crate::media::Media::new();
                for p in &req.images {
                    images.push(m.load_image(std::path::Path::new(p))?);
                }
            }
            #[cfg(not(feature = "media"))]
            bail!("decoding image files needs the `media` feature; pass the images as RGB8 pixels");
        }
        let n = usize::try_from(n)?;
        if n > 0 && (rgb.is_null() || widths.is_null() || heights.is_null()) {
            bail!("rgb, widths or heights is NULL");
        }
        for i in 0..n {
            let (p, w, h) = unsafe { (*rgb.add(i), *widths.add(i), *heights.add(i)) };
            let (w, h) = (usize::try_from(w)?, usize::try_from(h)?);
            if p.is_null() || w == 0 || h == 0 {
                bail!("image {i}: NULL pixels or an empty size");
            }
            let data = unsafe { std::slice::from_raw_parts(p, w * h * 3) }.to_vec();
            images.push(crate::video::RgbImage { width: w, height: h, data });
        }
        let mut pipe = q.pipe.lock().unwrap_or_else(|p| p.into_inner());
        let params = req.params();
        let cancel = q.cancel.clone();
        let mut progress = |i: usize, n: usize| {
            if let Some(cb) = on_step
                && unsafe { cb(user, i as c_int, n as c_int) } != 0
            {
                cancel.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        };
        let (img, _) = if images.is_empty() {
            pipe.generate(&params, &mut progress)?
        } else {
            pipe.edit(&images, &params, &mut progress)?
        };
        if let Some(cb) = on_image {
            unsafe { cb(user, 0, img.width as c_int, img.height as c_int, img.rgb.as_ptr(), img.rgb.len()) };
        }
        Ok(1)
    })
}

// ---- MOSS-Image (text to image; Kromoss and its presets) -------------------------------------

/// A MOSS-Image pipeline handle.
pub struct OxiMossImage {
    cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
    pipe: Mutex<crate::moss_image::Pipeline>,
}

/// Loads a MOSS-Image diffusers folder, repo id or preset id (`key=value` options, see the header).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_moss_image_load(
    model: *const c_char,
    options: *const c_char,
    progress: OxiProgressFn,
    user: *mut c_void,
) -> *mut OxiMossImage {
    guard(std::ptr::null_mut(), || {
        let model = unsafe { str_arg(model, "model") }?;
        let mut o = crate::moss_image::Options::default();
        for item in unsafe { opt_str_arg(options, "options") }?.unwrap_or("").split(['\n', ';']) {
            let item = item.trim();
            if item.is_empty() || item.starts_with('#') {
                continue;
            }
            let (k, v) = item.split_once('=').with_context(|| format!("option {item:?} is not key=value"))?;
            o.set(k.trim(), v.trim())?;
        }
        let p = with_progress(progress, user, || crate::moss_image::Pipeline::load(model, o))?;
        Ok(Box::into_raw(Box::new(OxiMossImage {
            cancel: p.cancel_handle(),
            pipe: Mutex::new(p),
        })))
    })
}

/// Frees a MOSS-Image pipeline (NULL is ignored). No other call on it may be running.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_moss_image_free(q: *mut OxiMossImage) {
    if !q.is_null() {
        guard((), || {
            drop(unsafe { Box::from_raw(q) });
            Ok(())
        })
    }
}

/// Stops the running generation between denoising steps (any thread).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_moss_image_cancel(q: *const OxiMossImage) {
    if let Some(q) = unsafe { q.as_ref() } {
        q.cancel.store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Generates the image of `request_json` (defaults: the pipeline's preset, else the release's);
/// the result goes to `on_image`. Returns 1, or -1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_moss_image_generate(
    q: *mut OxiMossImage,
    request_json: *const c_char,
    on_image: OxiImageFn,
    on_step: OxiStepFn,
    user: *mut c_void,
) -> c_int {
    guard(-1, || {
        let q = unsafe { q.as_ref() }.context("pipeline is NULL")?;
        let req: crate::moss_image::Request =
            serde_json::from_str(unsafe { str_arg(request_json, "request_json") }?).context("request_json")?;
        let mut pipe = q.pipe.lock().unwrap_or_else(|p| p.into_inner());
        let params = pipe.request_params(&req);
        let cancel = q.cancel.clone();
        let mut progress = |i: usize, n: usize| {
            if let Some(cb) = on_step
                && unsafe { cb(user, i as c_int, n as c_int) } != 0
            {
                cancel.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        };
        let (img, _) = pipe.generate(&params, &mut progress)?;
        if let Some(cb) = on_image {
            unsafe { cb(user, 0, img.width as c_int, img.height as c_int, img.rgb.as_ptr(), img.rgb.len()) };
        }
        Ok(1)
    })
}

/// The curated presets as a JSON array (`crate::advisor::PRESETS`); free with `oxi_string_free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_presets_json() -> *mut c_char {
    guard(std::ptr::null_mut(), || Ok(out_string(crate::advisor::presets_json().to_string())))
}

// ---- Step1X-Edit (image editing) -------------------------------------------------------------

/// A Step1X-Edit pipeline handle.
pub struct OxiStep1x {
    cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
    pipe: Mutex<crate::step1x::Pipeline>,
}

/// Loads a Step1X-Edit diffusers folder or repo id (`key=value` options, see the header).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_step1x_load(
    model: *const c_char,
    options: *const c_char,
    progress: OxiProgressFn,
    user: *mut c_void,
) -> *mut OxiStep1x {
    guard(std::ptr::null_mut(), || {
        let model = unsafe { str_arg(model, "model") }?;
        let mut o = crate::step1x::Options::default();
        for item in unsafe { opt_str_arg(options, "options") }?.unwrap_or("").split(['\n', ';']) {
            let item = item.trim();
            if item.is_empty() || item.starts_with('#') {
                continue;
            }
            let (k, v) = item.split_once('=').with_context(|| format!("option {item:?} is not key=value"))?;
            o.set(k.trim(), v.trim())?;
        }
        let p = with_progress(progress, user, || crate::step1x::Pipeline::load(model, o))?;
        Ok(Box::into_raw(Box::new(OxiStep1x {
            cancel: p.cancel_handle(),
            pipe: Mutex::new(p),
        })))
    })
}

/// Frees a Step1X-Edit pipeline (NULL is ignored). No other call on it may be running.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_step1x_free(s: *mut OxiStep1x) {
    if !s.is_null() {
        guard((), || {
            drop(unsafe { Box::from_raw(s) });
            Ok(())
        })
    }
}

/// Stops the running edit between denoising steps (any thread).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_step1x_cancel(s: *const OxiStep1x) {
    if let Some(s) = unsafe { s.as_ref() } {
        s.cancel.store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Edits the image of `request_json` (or of `rgb` when not NULL: tightly packed RGB8 pixels),
/// or generates from the prompt alone without an image; the result goes to `on_image`. Returns
/// 1, or -1 (error or cancelled).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn oxi_step1x_edit(
    s: *mut OxiStep1x,
    request_json: *const c_char,
    rgb: *const u8,
    width: c_int,
    height: c_int,
    on_image: OxiImageFn,
    on_step: OxiStepFn,
    user: *mut c_void,
) -> c_int {
    guard(-1, || {
        let s = unsafe { s.as_ref() }.context("pipeline is NULL")?;
        let req: crate::step1x::Request =
            serde_json::from_str(unsafe { str_arg(request_json, "request_json") }?).context("request_json")?;
        let image = if !rgb.is_null() {
            let (w, h) = (usize::try_from(width)?, usize::try_from(height)?);
            if w == 0 || h == 0 {
                bail!("empty image size");
            }
            Some(crate::video::RgbImage {
                width: w,
                height: h,
                data: unsafe { std::slice::from_raw_parts(rgb, w * h * 3) }.to_vec(),
            })
        } else if let Some(p) = req.images.first() {
            #[cfg(feature = "media")]
            {
                Some(crate::media::Media::new().load_image(std::path::Path::new(p))?)
            }
            #[cfg(not(feature = "media"))]
            bail!("{p}: decoding image files needs the `media` feature; pass RGB pixels instead")
        } else {
            None
        };
        let params = req.params();
        let mut pipe = s.pipe.lock().unwrap_or_else(|p| p.into_inner());
        let cancel = s.cancel.clone();
        let mut progress = |i: usize, n: usize| {
            if let Some(cb) = on_step
                && unsafe { cb(user, i as c_int, n as c_int) } != 0
            {
                cancel.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        };
        let (img, _) = match &image {
            Some(im) => pipe.edit(im, &params, &mut progress)?,
            None => pipe.generate(&params, &mut progress)?,
        };
        if let Some(cb) = on_image {
            unsafe { cb(user, 0, img.width as c_int, img.height as c_int, img.rgb.as_ptr(), img.rgb.len()) };
        }
        Ok(1)
    })
}

// ---- Text to speech (Orpheus) ---------------------------------------------------------------

/// Receives streamed audio: `n` mono samples in [-1, 1] at `sample_rate`, the first being sample
/// `start` of the utterance; return non-zero to stop.
pub type OxiAudioFn =
    Option<unsafe extern "C" fn(user: *mut c_void, samples: *const f32, n: usize, start: u64, sample_rate: c_int) -> c_int>;

/// An Orpheus speaker handle.
pub struct OxiSpeaker {
    cancel: CancelHandle,
    speaker: Mutex<crate::tts::Speaker>,
    stats: Mutex<Option<crate::tts::SpeakStats>>,
}

unsafe fn speaker<'a>(s: *const OxiSpeaker) -> Result<&'a OxiSpeaker> {
    unsafe { s.as_ref() }.context("speaker is NULL")
}

/// Loads an Orpheus model and the SNAC decoder (`key=value` options, see the header).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_speaker_load(
    model: *const c_char,
    options: *const c_char,
    progress: OxiProgressFn,
    user: *mut c_void,
) -> *mut OxiSpeaker {
    guard(std::ptr::null_mut(), || {
        let model = unsafe { str_arg(model, "model") }?;
        let mut o = crate::tts::SpeakerOptions::default();
        for item in unsafe { opt_str_arg(options, "options") }?.unwrap_or("").split(['\n', ';']) {
            let item = item.trim();
            if item.is_empty() || item.starts_with('#') {
                continue;
            }
            let (k, v) = item.split_once('=').with_context(|| format!("option {item:?} is not key=value"))?;
            o.set(k.trim(), v.trim())?;
        }
        let s = with_progress(progress, user, || crate::tts::Speaker::load(model, &o))?;
        Ok(Box::into_raw(Box::new(OxiSpeaker {
            cancel: s.cancel_handle(),
            speaker: Mutex::new(s),
            stats: Mutex::new(None),
        })))
    })
}

/// Frees a speaker (NULL is ignored). No other call on it may be running.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_speaker_free(s: *mut OxiSpeaker) {
    if !s.is_null() {
        guard((), || {
            drop(unsafe { Box::from_raw(s) });
            Ok(())
        })
    }
}

/// Stops the running utterance (any thread); it returns the audio generated so far.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_speaker_cancel(s: *const OxiSpeaker) {
    if let Some(s) = unsafe { s.as_ref() } {
        s.cancel.cancel();
    }
}

/// Model information as JSON.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_speaker_info_json(s: *mut OxiSpeaker) -> *mut c_char {
    guard(std::ptr::null_mut(), || {
        let s = unsafe { speaker(s) }?;
        let g = s.speaker.lock().unwrap_or_else(|p| p.into_inner());
        let i = g.info();
        let j = serde_json::json!({
            "path": i.path,
            "snac_path": i.snac_path,
            "layers": i.layers,
            "hidden_size": i.hidden_size,
            "quant": i.quant.as_str(),
            "device": i.device,
            "threads": i.threads,
            "sample_rate": i.sample_rate,
            "load_secs": i.load_secs,
            "voices": i.voices,
            "languages": i.languages,
            "pretrained": i.pretrained,
            "snac_encoder": i.snac_encoder,
        });
        Ok(out_string(j.to_string()))
    })
}

/// Encodes a voice-cloning reference: `n` mono samples in [-1, 1] at `sample_rate` saying
/// `text`. Returns the reference as JSON (`{"text", "frames"}`), to put in the speak options'
/// `"references"` array (several references: a steadier voice).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_speaker_encode_reference(
    s: *mut OxiSpeaker,
    samples: *const f32,
    n: usize,
    sample_rate: c_int,
    text: *const c_char,
) -> *mut c_char {
    guard(std::ptr::null_mut(), || {
        let s = unsafe { speaker(s) }?;
        let text = unsafe { str_arg(text, "text") }?;
        if samples.is_null() && n > 0 {
            bail!("samples is NULL");
        }
        if sample_rate <= 0 {
            bail!("sample_rate must be positive");
        }
        let pcm: &[f32] = if n == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(samples, n) }
        };
        let g = s.speaker.lock().unwrap_or_else(|p| p.into_inner());
        let r = g.encode_reference(pcm, sample_rate as u32, text)?;
        Ok(out_string(serde_json::to_string(&r)?))
    })
}

/// `oxi_speaker_encode_reference` of an audio file (WAV, or any format oxideav decodes when
/// built with `media`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_speaker_encode_reference_file(s: *mut OxiSpeaker, path: *const c_char, text: *const c_char) -> *mut c_char {
    guard(std::ptr::null_mut(), || {
        let s = unsafe { speaker(s) }?;
        let path = unsafe { str_arg(path, "path") }?;
        let text = unsafe { str_arg(text, "text") }?;
        let g = s.speaker.lock().unwrap_or_else(|p| p.into_inner());
        let r = g.encode_reference_file(std::path::Path::new(path), text)?;
        Ok(out_string(serde_json::to_string(&r)?))
    })
}

/// Statistics of the last utterance as JSON (`null` before the first).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_speaker_stats_json(s: *mut OxiSpeaker) -> *mut c_char {
    guard(std::ptr::null_mut(), || {
        let s = unsafe { speaker(s) }?;
        let st = s.stats.lock().unwrap_or_else(|p| p.into_inner());
        let mut j = serde_json::to_value(&*st)?;
        if let (Some(st), Some(o)) = (&*st, j.as_object_mut()) {
            o.insert("tok_s".into(), st.tok_s().into());
            o.insert("rtf".into(), st.rtf().into());
        }
        Ok(out_string(j.to_string()))
    })
}

fn speak_common(
    s: *mut OxiSpeaker,
    text: *const c_char,
    options_json: *const c_char,
    cb: OxiAudioFn,
    user: *mut c_void,
) -> Result<crate::tts::Speech> {
    let s = unsafe { speaker(s) }?;
    let text = unsafe { str_arg(text, "text") }?;
    let opts = crate::tts::SpeakOptions::from_json(unsafe { opt_str_arg(options_json, "options_json") }?.unwrap_or(""))?;
    let g = s.speaker.lock().unwrap_or_else(|p| p.into_inner());
    let speech = match cb {
        Some(cb) => g.speak_stream(text, &opts, &mut |c| {
            let r = unsafe { cb(user, c.samples.as_ptr(), c.samples.len(), c.start as u64, c.sample_rate as c_int) };
            if r != 0 { Flow::Stop } else { Flow::Continue }
        })?,
        None => g.speak_detailed(text, &opts)?,
    };
    *s.stats.lock().unwrap_or_else(|p| p.into_inner()) = Some(speech.stats.clone());
    Ok(speech)
}

fn speech_code(f: StopReason) -> c_int {
    match f {
        StopReason::Stop => 0,
        StopReason::Length => 1,
        StopReason::Cancelled => 2,
    }
}

/// Speaks `text`; the samples go to `samples_out` (free with `oxi_audio_free`) when it is not
/// NULL. Returns 0 (end of speech), 1 (max_tokens), 2 (cancelled) or -1.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn oxi_speak(
    s: *mut OxiSpeaker,
    text: *const c_char,
    options_json: *const c_char,
    cb: OxiAudioFn,
    user: *mut c_void,
    samples_out: *mut *mut f32,
    n_out: *mut usize,
    sample_rate_out: *mut c_int,
) -> c_int {
    guard(-1, || {
        let speech = speak_common(s, text, options_json, cb, user)?;
        let a = speech.audio;
        unsafe {
            if let Some(p) = sample_rate_out.as_mut() {
                *p = a.sample_rate as c_int;
            }
            if let Some(p) = n_out.as_mut() {
                *p = a.samples.len();
            }
            if let Some(p) = samples_out.as_mut() {
                *p = Box::into_raw(a.samples.into_boxed_slice()) as *mut f32;
            }
        }
        Ok(speech_code(speech.finish))
    })
}

/// Frees samples returned by `oxi_speak` (`n` as returned; NULL is ignored).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_audio_free(samples: *mut f32, n: usize) {
    if !samples.is_null() {
        drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(samples, n)) });
    }
}

/// Speaks `text` into a 16-bit PCM WAV file. Returns as `oxi_speak`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_speak_wav(
    s: *mut OxiSpeaker,
    text: *const c_char,
    options_json: *const c_char,
    path: *const c_char,
    cb: OxiAudioFn,
    user: *mut c_void,
) -> c_int {
    guard(-1, || {
        let path = unsafe { str_arg(path, "path") }?;
        let speech = speak_common(s, text, options_json, cb, user)?;
        speech.audio.write_wav(path)?;
        Ok(speech_code(speech.finish))
    })
}

// ---- Stable Diffusion (text to image, image editing) ---------------------------------------

/// A Stable Diffusion pipeline handle (`crate::sd::Pipeline`).
pub struct OxiSd {
    cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
    pipe: Mutex<crate::sd::named::SdModel>,
}

/// Generation options of `oxi_sd_generate` / `oxi_sd_edit_rgb` (JSON, every key optional).
#[derive(serde::Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
struct SdOptions {
    clip_skip: Option<usize>,
    hires_fix: Option<bool>,
    hires_scale: Option<f64>,
    hires_steps: Option<usize>,
    hires_strength: Option<f32>,
    loras: Vec<crate::sd::named::Selection>,
    n: Option<usize>,
    negative: String,
    steps: Option<usize>,
    guidance: Option<f32>,
    seed: Option<u64>,
    width: Option<usize>,
    height: Option<usize>,
    sampler: Option<String>,
    init_image: Option<String>,
    mask: Option<String>,
    strength: Option<f32>,
    image_guidance: Option<f32>,
    /// `plain` (default), `compel` or `compel-truncate`.
    prompt_syntax: Option<String>,
    original_size: Option<(usize, usize)>,
    crops_coords_top_left: Option<(usize, usize)>,
    target_size: Option<(usize, usize)>,
    negative_original_size: Option<(usize, usize)>,
    negative_crops_coords_top_left: Option<(usize, usize)>,
    negative_target_size: Option<(usize, usize)>,
}

/// Loads a diffusers Stable Diffusion folder or repo id (`key=value` options: device,
/// cache_dir, `lora=FILE[:SCALE]` (repeatable), `lora.ID=FILE`, `lora_warm=ID[:SCALE]+ID`, lora_cache, lora_cache_mb, clip_cache, gpu_pass=0|1).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_sd_load(
    model: *const c_char,
    options: *const c_char,
    progress: OxiProgressFn,
    user: *mut c_void,
) -> *mut OxiSd {
    guard(std::ptr::null_mut(), || {
        let model = unsafe { str_arg(model, "model") }?;
        let options = kv_options(unsafe { opt_str_arg(options, "options") }?)?;
        let mut cache_dir = None;
        let mut opts = Vec::new();
        for (k, v) in &options {
            if k == "cache_dir" {
                cache_dir = Some(std::path::Path::new(v));
            } else {
                opts.push((k.as_str(), v.as_str()));
            }
        }
        let pipe = with_progress(progress, user, || {
            crate::sd::named::SdModel::load(model, &opts, cache_dir, |path| Ok(path.to_owned()), |_| Ok(()))
        })?;
        Ok(Box::into_raw(Box::new(OxiSd {
            cancel: pipe.base().cancel_flag(),
            pipe: Mutex::new(pipe),
        })))
    })
}

/// Frees a pipeline (NULL is ignored). No other call on it may be running.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_sd_free(s: *mut OxiSd) {
    if !s.is_null() {
        guard((), || {
            drop(unsafe { Box::from_raw(s) });
            Ok(())
        })
    }
}

/// Stops the running generation (any thread); it then fails with "cancelled".
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_sd_cancel(s: *const OxiSd) {
    if let Some(s) = unsafe { s.as_ref() } {
        s.cancel.store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

fn sd_run(
    s: *mut OxiSd,
    prompt: *const c_char,
    options_json: *const c_char,
    on_image: OxiImageFn,
    on_step: OxiStepFn,
    user: *mut c_void,
    input: impl FnOnce(&SdOptions) -> Result<Option<crate::sd::EditInput>>,
) -> c_int {
    guard(-1, || {
        let s = unsafe { s.as_ref() }.context("pipeline is NULL")?;
        let prompt = unsafe { str_arg(prompt, "prompt") }?;
        let o: SdOptions = match unsafe { opt_str_arg(options_json, "options_json") }?.map(str::trim) {
            Some(j) if !j.is_empty() => serde_json::from_str(j).context("options_json")?,
            _ => SdOptions::default(),
        };
        crate::sd::named::validate(&o.loras)?;
        let count = o.n.unwrap_or(1);
        if !(1..=10).contains(&count) {
            bail!("n must be an integer between 1 and 10");
        }
        let edit = input(&o)?.map(|mut e| {
            e.strength = o.strength;
            e.image_guidance = o.image_guidance;
            e
        });
        let mut model = s.pipe.lock().unwrap_or_else(|p| p.into_inner());
        let pipe = model.base();
        let kind = match &edit {
            Some(e) => Some(pipe.edit_kind(e.mask.is_some())?),
            None => None,
        };
        let side = pipe.default_size();
        let strength = o.strength.unwrap_or(match kind {
            Some(crate::sd::EditKind::Img2Img) => crate::sd::DEFAULT_STRENGTH,
            _ => 1.0,
        });
        let sampler = match o.sampler.as_deref() {
            None => pipe.default_sampler(),
            Some(name) => match crate::sd::sched::Sampler::parse(name) {
                Some(s) => s,
                None => bail!("unknown sampler {name:?} ({})", crate::sd::sched::Sampler::NAMES),
            },
        };
        let (steps, guidance) = pipe.sampling_defaults(sampler, kind, strength);
        let p = crate::sd::Params {
            clip_skip: o.clip_skip.unwrap_or(1),
            hires_fix: crate::sd::HiresFix::resolve(o.hires_fix, o.hires_scale, o.hires_steps, o.hires_strength)?,
            prompt: prompt.to_string(),
            negative: o.negative.clone(),
            steps: o.steps.unwrap_or(steps),
            guidance: o.guidance.unwrap_or(guidance),
            seed: o.seed.unwrap_or(42),
            // 0 x 0: an edit picks the size from the image.
            width: o.width.unwrap_or(if edit.is_some() { 0 } else { side }),
            height: o.height.unwrap_or(if edit.is_some() { 0 } else { side }),
            original_size: o.original_size,
            crops_coords_top_left: o.crops_coords_top_left,
            target_size: o.target_size,
            negative_original_size: o.negative_original_size,
            negative_crops_coords_top_left: o.negative_crops_coords_top_left,
            negative_target_size: o.negative_target_size,
            sampler,
            prompt_syntax: match o.prompt_syntax.as_deref() {
                None => crate::sd::compel::PromptSyntax::Plain,
                Some(name) => crate::sd::compel::PromptSyntax::parse(name)
                    .with_context(|| format!("unknown prompt_syntax {name:?} ({})", crate::sd::compel::PromptSyntax::NAMES))?,
            },
        };
        let images = model.with_selection(&o.loras, |pipe| {
            pipe.generate_batch(&p, edit.as_ref(), count, &mut |_, step, total| {
                on_step.is_none_or(|cb| unsafe { cb(user, step as c_int, total as c_int) } == 0)
            })
        })??;
        if let Some(cb) = on_image {
            for (i, (img, _)) in images.into_iter().enumerate() {
                unsafe {
                    cb(
                        user,
                        i as c_int,
                        img.width as c_int,
                        img.height as c_int,
                        img.rgb.as_ptr(),
                        img.rgb.len(),
                    )
                };
            }
        }
        Ok(count as c_int)
    })
}

/// Text to image, or an edit of the files named by `init_image` / `mask` in `options_json`
/// (see `oxinfer.h`). Images go to `on_image`. Returns the count, or -1 (error or cancelled).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_sd_generate(
    s: *mut OxiSd,
    prompt: *const c_char,
    options_json: *const c_char,
    on_image: OxiImageFn,
    on_step: OxiStepFn,
    user: *mut c_void,
) -> c_int {
    sd_run(s, prompt, options_json, on_image, on_step, user, |o| {
        let Some(path) = &o.init_image else {
            if o.mask.is_some() {
                bail!("mask needs init_image");
            }
            return Ok(None);
        };
        #[cfg(feature = "media")]
        {
            let m = crate::media::Media::new();
            let mut e = crate::sd::EditInput::new(m.load_image(std::path::Path::new(path))?);
            if let Some(mk) = &o.mask {
                e = e.with_mask(m.load_image(std::path::Path::new(mk))?);
            }
            Ok(Some(e))
        }
        #[cfg(not(feature = "media"))]
        bail!("decoding {path} needs the `media` feature; use oxi_sd_edit_rgb")
    })
}

/// An edit of tightly packed RGB8 pixels (`mask_rgb`, same size, may be NULL: white =
/// repaint). Returns as `oxi_sd_generate`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn oxi_sd_edit_rgb(
    s: *mut OxiSd,
    prompt: *const c_char,
    rgb: *const u8,
    width: c_int,
    height: c_int,
    mask_rgb: *const u8,
    options_json: *const c_char,
    on_image: OxiImageFn,
    on_step: OxiStepFn,
    user: *mut c_void,
) -> c_int {
    sd_run(s, prompt, options_json, on_image, on_step, user, |_| {
        let (w, h) = (usize::try_from(width)?, usize::try_from(height)?);
        if rgb.is_null() || w == 0 || h == 0 {
            bail!("rgb is NULL or the size is empty");
        }
        let img = |p: *const u8| crate::video::RgbImage {
            width: w,
            height: h,
            data: unsafe { std::slice::from_raw_parts(p, w * h * 3) }.to_vec(),
        };
        let mut e = crate::sd::EditInput::new(img(rgb));
        if !mask_rgb.is_null() {
            e = e.with_mask(img(mask_rgb));
        }
        Ok(Some(e))
    })
}

// ---- FLUX.1 / FLUX.1 Kontext (text to image, instruction-based editing) ----------------------

/// A FLUX pipeline handle.
pub struct OxiFlux {
    cancel: crate::flux::CancelHandle,
    pipe: Mutex<crate::flux::Pipeline>,
}

unsafe fn flux<'a>(f: *const OxiFlux) -> Result<&'a OxiFlux> {
    unsafe { f.as_ref() }.context("flux is NULL")
}

/// Loads a FLUX pipeline (diffusers folder / repo id, or a FLUX GGUF transformer with `base=`;
/// `key=value` options: quant, text_quant, transformer, base, device, cache_dir, vae_encoder,
/// lora, vae, redux, device_passes, text_device_passes, inputs).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_flux_load(
    model: *const c_char,
    options: *const c_char,
    progress: OxiProgressFn,
    user: *mut c_void,
) -> *mut OxiFlux {
    guard(std::ptr::null_mut(), || {
        let model = unsafe { str_arg(model, "model") }?;
        let mut o = crate::flux::LoadOptions::default();
        for item in unsafe { opt_str_arg(options, "options") }?.unwrap_or("").split(['\n', ';']) {
            let item = item.trim();
            if item.is_empty() || item.starts_with('#') {
                continue;
            }
            let (k, v) = item.split_once('=').with_context(|| format!("option {item:?} is not key=value"))?;
            o.set(k.trim(), v.trim())?;
        }
        let p = with_progress(progress, user, || crate::flux::Pipeline::load(model, &o))?;
        Ok(Box::into_raw(Box::new(OxiFlux {
            cancel: p.cancel_handle(),
            pipe: Mutex::new(p),
        })))
    })
}

/// Frees a FLUX pipeline (NULL is ignored). No other call on it may be running.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_flux_free(f: *mut OxiFlux) {
    if !f.is_null() {
        guard((), || {
            drop(unsafe { Box::from_raw(f) });
            Ok(())
        })
    }
}

/// Stops the running generation (any thread).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_flux_cancel(f: *const OxiFlux) {
    if let Some(f) = unsafe { f.as_ref() } {
        f.cancel.cancel();
    }
}

fn flux_run(
    f: *mut OxiFlux,
    prompt: *const c_char,
    options_json: *const c_char,
    on_image: OxiImageFn,
    on_step: OxiStepFn,
    user: *mut c_void,
    image: impl FnOnce() -> Result<Option<crate::video::RgbImage>>,
) -> c_int {
    guard(-1, || {
        let f = unsafe { flux(f) }?;
        let prompt = unsafe { str_arg(prompt, "prompt") }?;
        let opts: crate::flux::Options = match unsafe { opt_str_arg(options_json, "options_json") }?.map(str::trim) {
            Some(s) if !s.is_empty() => serde_json::from_str(s).context("options_json")?,
            _ => Default::default(),
        };
        let image = image()?;
        let p = f.pipe.lock().unwrap_or_else(|e| e.into_inner());
        let mut progress = |i: usize, n: usize| match on_step {
            Some(cb) => (unsafe { cb(user, i as c_int, n as c_int) }) == 0,
            None => true,
        };
        let (img, _) = match &image {
            Some(im) => p.edit(im, prompt, &opts, &mut progress)?,
            None => p.generate(prompt, &opts, &mut progress)?,
        };
        if let Some(cb) = on_image {
            unsafe { cb(user, 0, img.width as c_int, img.height as c_int, img.rgb.as_ptr(), img.rgb.len()) };
        }
        Ok(1)
    })
}

/// Text to image (`options_json`: see `oxinfer.h`); the image goes to `on_image`. Returns 1, or
/// -1 (error or cancelled).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_flux_generate(
    f: *mut OxiFlux,
    prompt: *const c_char,
    options_json: *const c_char,
    on_image: OxiImageFn,
    on_step: OxiStepFn,
    user: *mut c_void,
) -> c_int {
    flux_run(f, prompt, options_json, on_image, on_step, user, || Ok(None))
}

/// Edits an image given as tightly packed RGB8 following the instruction `prompt` (Kontext).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn oxi_flux_edit_rgb(
    f: *mut OxiFlux,
    prompt: *const c_char,
    rgb: *const u8,
    width: c_int,
    height: c_int,
    options_json: *const c_char,
    on_image: OxiImageFn,
    on_step: OxiStepFn,
    user: *mut c_void,
) -> c_int {
    flux_run(f, prompt, options_json, on_image, on_step, user, || {
        let (w, h) = (usize::try_from(width)?, usize::try_from(height)?);
        if rgb.is_null() || w == 0 || h == 0 {
            bail!("rgb is NULL or the size is empty");
        }
        let data = unsafe { std::slice::from_raw_parts(rgb, w * h * 3) }.to_vec();
        Ok(Some(crate::video::RgbImage { width: w, height: h, data }))
    })
}

/// [`oxi_flux_edit_rgb`] with an image file (PNG / JPEG / WebP / ...; needs the `media` feature).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_flux_edit_file(
    f: *mut OxiFlux,
    prompt: *const c_char,
    path: *const c_char,
    options_json: *const c_char,
    on_image: OxiImageFn,
    on_step: OxiStepFn,
    user: *mut c_void,
) -> c_int {
    flux_run(f, prompt, options_json, on_image, on_step, user, || {
        let path = unsafe { str_arg(path, "path") }?;
        #[cfg(feature = "media")]
        {
            Ok(Some(crate::media::Media::new().load_image(std::path::Path::new(path))?))
        }
        #[cfg(not(feature = "media"))]
        bail!("{path}: decoding image files needs the `media` feature; use oxi_flux_edit_rgb")
    })
}

// ---- BAGEL (instruction-based editing, text to image, image understanding) ------------------

/// A BAGEL model handle.
pub struct OxiBagel {
    cancel: crate::bagel::CancelHandle,
    model: Mutex<crate::bagel::Bagel>,
    thinking: Mutex<Option<String>>,
}

unsafe fn bagel<'a>(b: *const OxiBagel) -> Result<&'a OxiBagel> {
    unsafe { b.as_ref() }.context("bagel is NULL")
}

/// Loads a BAGEL checkpoint (folder or repo id; `key=value` options: quant, mmap, device,
/// cache_dir, generation, understanding, text).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_bagel_load(
    model: *const c_char,
    options: *const c_char,
    progress: OxiProgressFn,
    user: *mut c_void,
) -> *mut OxiBagel {
    guard(std::ptr::null_mut(), || {
        let model = unsafe { str_arg(model, "model") }?;
        let mut o = crate::bagel::LoadOptions::default();
        for item in unsafe { opt_str_arg(options, "options") }?.unwrap_or("").split(['\n', ';']) {
            let item = item.trim();
            if item.is_empty() || item.starts_with('#') {
                continue;
            }
            let (k, v) = item.split_once('=').with_context(|| format!("option {item:?} is not key=value"))?;
            o.set(k.trim(), v.trim())?;
        }
        let b = with_progress(progress, user, || crate::bagel::Bagel::load(model, &o))?;
        Ok(Box::into_raw(Box::new(OxiBagel {
            cancel: b.cancel_handle(),
            model: Mutex::new(b),
            thinking: Mutex::new(None),
        })))
    })
}

/// Frees a BAGEL model (NULL is ignored). No other call on it may be running.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_bagel_free(b: *mut OxiBagel) {
    if !b.is_null() {
        guard((), || {
            drop(unsafe { Box::from_raw(b) });
            Ok(())
        })
    }
}

/// Stops the running generation or answer (any thread).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_bagel_cancel(b: *const OxiBagel) {
    if let Some(b) = unsafe { b.as_ref() } {
        b.cancel.cancel();
    }
}

/// The plan written by the last image generation with `"think": true` (NULL when none).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_bagel_last_thinking(b: *const OxiBagel) -> *mut c_char {
    guard(std::ptr::null_mut(), || {
        let b = unsafe { bagel(b) }?;
        Ok(match b.thinking.lock().unwrap_or_else(|e| e.into_inner()).as_deref() {
            Some(t) => out_string(t.to_string()),
            None => std::ptr::null_mut(),
        })
    })
}

fn bagel_image(
    b: *mut OxiBagel,
    prompt: *const c_char,
    options_json: *const c_char,
    on_image: OxiImageFn,
    on_step: OxiStepFn,
    user: *mut c_void,
    image: impl FnOnce() -> Result<Option<crate::video::RgbImage>>,
) -> c_int {
    guard(-1, || {
        let b = unsafe { bagel(b) }?;
        let prompt = unsafe { str_arg(prompt, "prompt") }?;
        let opts: crate::bagel::ImageOptions = match unsafe { opt_str_arg(options_json, "options_json") }?.map(str::trim) {
            Some(s) if !s.is_empty() => serde_json::from_str(s).context("options_json")?,
            _ => Default::default(),
        };
        let image = image()?;
        let m = b.model.lock().unwrap_or_else(|e| e.into_inner());
        let mut progress = |i: usize, n: usize| match on_step {
            Some(cb) => (unsafe { cb(user, i as c_int, n as c_int) }) == 0,
            None => true,
        };
        let (img, st) = match &image {
            Some(im) => m.edit(im, prompt, &opts, &mut progress)?,
            None => m.generate(prompt, &opts, &mut progress)?,
        };
        *b.thinking.lock().unwrap_or_else(|e| e.into_inner()) = st.thinking;
        if let Some(cb) = on_image {
            unsafe { cb(user, 0, img.width as c_int, img.height as c_int, img.rgb.as_ptr(), img.rgb.len()) };
        }
        Ok(1)
    })
}

/// Tightly packed RGB8 pixels as an image.
///
/// # Safety
/// `rgb` must point at `width * height * 3` readable bytes (or be NULL).
unsafe fn rgb_arg(rgb: *const u8, width: c_int, height: c_int) -> Result<crate::video::RgbImage> {
    let (w, h) = (usize::try_from(width)?, usize::try_from(height)?);
    if rgb.is_null() || w == 0 || h == 0 {
        bail!("rgb is NULL or the size is empty");
    }
    let data = unsafe { std::slice::from_raw_parts(rgb, w * h * 3) }.to_vec();
    Ok(crate::video::RgbImage { width: w, height: h, data })
}

fn image_file(path: &str) -> Result<crate::video::RgbImage> {
    #[cfg(feature = "media")]
    {
        crate::media::Media::new().load_image(std::path::Path::new(path))
    }
    #[cfg(not(feature = "media"))]
    bail!("{path}: decoding image files needs the `media` feature; pass RGB8 pixels instead")
}

/// Text to image (`options_json`: see `oxinfer.h`); the image goes to `on_image`. Returns 1, or
/// -1 (error or cancelled).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_bagel_generate(
    b: *mut OxiBagel,
    prompt: *const c_char,
    options_json: *const c_char,
    on_image: OxiImageFn,
    on_step: OxiStepFn,
    user: *mut c_void,
) -> c_int {
    bagel_image(b, prompt, options_json, on_image, on_step, user, || Ok(None))
}

/// Edits a tightly packed RGB8 image following the instruction `prompt`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn oxi_bagel_edit_rgb(
    b: *mut OxiBagel,
    prompt: *const c_char,
    rgb: *const u8,
    width: c_int,
    height: c_int,
    options_json: *const c_char,
    on_image: OxiImageFn,
    on_step: OxiStepFn,
    user: *mut c_void,
) -> c_int {
    bagel_image(b, prompt, options_json, on_image, on_step, user, || {
        unsafe { rgb_arg(rgb, width, height) }.map(Some)
    })
}

/// [`oxi_bagel_edit_rgb`] with an image file (needs the `media` feature).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_bagel_edit_file(
    b: *mut OxiBagel,
    prompt: *const c_char,
    path: *const c_char,
    options_json: *const c_char,
    on_image: OxiImageFn,
    on_step: OxiStepFn,
    user: *mut c_void,
) -> c_int {
    bagel_image(b, prompt, options_json, on_image, on_step, user, || {
        image_file(unsafe { str_arg(path, "path") }?).map(Some)
    })
}

fn bagel_answer(
    b: *mut OxiBagel,
    question: *const c_char,
    options_json: *const c_char,
    cb: OxiTokenFn,
    user: *mut c_void,
    image: impl FnOnce() -> Result<Option<crate::video::RgbImage>>,
) -> *mut c_char {
    guard(std::ptr::null_mut(), || {
        let b = unsafe { bagel(b) }?;
        let question = unsafe { str_arg(question, "question") }?;
        let opts: crate::bagel::TextOptions = match unsafe { opt_str_arg(options_json, "options_json") }?.map(str::trim) {
            Some(s) if !s.is_empty() => serde_json::from_str(s).context("options_json")?,
            _ => Default::default(),
        };
        let image = image()?;
        let m = b.model.lock().unwrap_or_else(|e| e.into_inner());
        let mut on_text = |t: &str| -> Flow {
            match cb {
                Some(cb) if !t.is_empty() && unsafe { cb(user, t.as_ptr() as *const c_char, t.len(), 0) } != 0 => Flow::Stop,
                _ => Flow::Continue,
            }
        };
        Ok(out_string(m.understand(image.as_ref(), question, &opts, &mut on_text)?))
    })
}

/// Answers `question` about a tightly packed RGB8 image (NULL `rgb`: no image), streaming the
/// text to `cb`. Returns the answer (free with `oxi_string_free`), or NULL on error.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn oxi_bagel_understand_rgb(
    b: *mut OxiBagel,
    question: *const c_char,
    rgb: *const u8,
    width: c_int,
    height: c_int,
    options_json: *const c_char,
    cb: OxiTokenFn,
    user: *mut c_void,
) -> *mut c_char {
    bagel_answer(b, question, options_json, cb, user, || {
        if rgb.is_null() {
            Ok(None)
        } else {
            unsafe { rgb_arg(rgb, width, height) }.map(Some)
        }
    })
}

/// [`oxi_bagel_understand_rgb`] with an image file (NULL `path`: no image).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_bagel_understand_file(
    b: *mut OxiBagel,
    question: *const c_char,
    path: *const c_char,
    options_json: *const c_char,
    cb: OxiTokenFn,
    user: *mut c_void,
) -> *mut c_char {
    bagel_answer(b, question, options_json, cb, user, || {
        match unsafe { opt_str_arg(path, "path") }? {
            Some(p) if !p.is_empty() => image_file(p).map(Some),
            _ => Ok(None),
        }
    })
}

// ---- spoken replies (LFM3-Omni, Haru) and video (MiniMax-H3) -------------------------------

/// A JSON options object (NULL or empty: `{}`).
unsafe fn json_options(p: *const c_char, what: &str) -> Result<serde_json::Value> {
    match unsafe { opt_str_arg(p, what) }? {
        None => Ok(serde_json::json!({})),
        Some(s) if s.trim().is_empty() => Ok(serde_json::json!({})),
        Some(s) => {
            let v: serde_json::Value = serde_json::from_str(s).with_context(|| format!("{what} is not JSON"))?;
            if !v.is_object() {
                bail!("{what}: expected a JSON object");
            }
            Ok(v)
        }
    }
}

/// `key=value` options separated by `;` or newlines.
fn kv_options(s: Option<&str>) -> Result<Vec<(String, String)>> {
    let mut out = Vec::new();
    for item in s.unwrap_or("").split(['\n', ';']) {
        let item = item.trim();
        if item.is_empty() || item.starts_with('#') {
            continue;
        }
        let (k, v) = item.split_once('=').with_context(|| format!("option {item:?} is not key=value"))?;
        out.push((k.trim().to_string(), v.trim().to_string()));
    }
    Ok(out)
}

/// A spoken reply of LFM3-Omni (`Engine::speak_omni`): `text` with `media_json` (attachments, the
/// format of oxi_engine_send_media). `options_json`: `mode` (`interleaved`, a voice chat: the
/// default; `audio`, text to speech: `text` is what to say), `system`, `voice` (`female` / `male`,
/// text to speech), `temperature`, `top_k`, `repetition_penalty`, `seed`, `max_tokens`. The text
/// goes to `cb` as it grows, the audio to `on_audio` once decoded (24 kHz mono). Returns 0, or -1.
#[cfg(not(target_arch = "wasm32"))]
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn oxi_engine_speak_omni(
    e: *mut OxiEngine,
    text: *const c_char,
    media_json: *const c_char,
    options_json: *const c_char,
    cb: OxiTokenFn,
    on_audio: OxiAudioFn,
    user: *mut c_void,
) -> c_int {
    guard(-1, || {
        let e = unsafe { engine(e) }?;
        let text = unsafe { str_arg(text, "text") }?;
        let media = match unsafe { opt_str_arg(media_json, "media_json") }? {
            None => Attachments::default(),
            Some(j) => Attachments::from_json(&serde_json::from_str(j).context("media_json is not JSON")?)?,
        };
        let o = unsafe { json_options(options_json, "options_json") }?;
        let mode = match o["mode"].as_str() {
            None | Some("interleaved") => crate::lfm3_omni::Mode::Interleaved,
            Some("audio") => crate::lfm3_omni::Mode::Audio,
            Some(m) => bail!("mode {m:?}: interleaved or audio"),
        };
        let mut g = lock(e);
        let mut sp = crate::lfm3_omni::SpeechOptions::load(&g.info().path);
        if let Some(v) = o["temperature"].as_f64() {
            sp.temperature = v as f32;
        }
        if let Some(v) = o["top_k"].as_u64() {
            sp.top_k = v as usize;
        }
        if let Some(v) = o["repetition_penalty"].as_f64() {
            sp.repetition_penalty = v as f32;
        }
        if let Some(v) = o["seed"].as_u64() {
            sp.seed = v;
        }
        if let Some(v) = o["max_tokens"].as_u64() {
            sp.max_new = (v as usize).max(1);
        }
        let mut so = crate::lfm3_omni::voice::SpokenOptions::new(mode);
        so.system = o["system"].as_str().map(str::to_string);
        so.voice = o["voice"].as_str().map(str::to_string);
        so.speech = Some(sp);
        let r = g.speak_omni(text, &media, &so, &mut |piece| {
            if let Some(f) = cb {
                unsafe { f(user, piece.as_ptr() as *const c_char, piece.len(), 0) };
            }
        })?;
        if let Some(f) = on_audio {
            unsafe { f(user, r.samples.as_ptr(), r.samples.len(), 0, r.sample_rate as c_int) };
        }
        Ok(0)
    })
}

/// A Haru handle (speech to speech).
#[cfg(not(target_arch = "wasm32"))]
pub struct OxiHaru {
    haru: Mutex<crate::haru::Haru>,
}

/// Loads Haru (a folder or `higurashi-ai/Haru-4B`); `options`: `quant` (bf16, q8, q4), `mmap`,
/// `threads`, `cache_dir`.
#[cfg(not(target_arch = "wasm32"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_haru_load(
    model: *const c_char,
    options: *const c_char,
    progress: OxiProgressFn,
    user: *mut c_void,
) -> *mut OxiHaru {
    guard(std::ptr::null_mut(), || {
        let model = unsafe { str_arg(model, "model") }?;
        let mut o = crate::haru::HaruOptions::default();
        for (k, v) in kv_options(unsafe { opt_str_arg(options, "options") }?)? {
            match k.as_str() {
                "quant" => o.quant = crate::model::Quant::parse(&v).with_context(|| format!("quant: {v:?} (bf16, q8, q4)"))?,
                "mmap" => o.mmap = matches!(v.as_str(), "1" | "true" | "yes" | "on"),
                "threads" => o.threads = Some(v.parse().with_context(|| format!("threads: {v:?}"))?),
                "cache_dir" => o.cache_dir = Some(v.into()),
                k => bail!("unknown Haru option {k:?} (quant, mmap, threads, cache_dir)"),
            }
        }
        let h = with_progress(progress, user, || crate::haru::Haru::load(model, &o))?;
        Ok(Box::into_raw(Box::new(OxiHaru { haru: Mutex::new(h) })))
    })
}

/// One turn with Haru (`Haru::respond`): `n` mono samples of the user at `sample_rate` in, the
/// answer out: its text to `cb` and its audio (24 kHz) to `on_audio`, frame by frame as made
/// (either returning non-zero stops). `options_json`: `system` (the character card), `reference`
/// (a voice clip file), `temperature`, `top_k`, `top_p`, `guidance`, `seed`, `max_reply_seconds`,
/// `end_silence_seconds`, `include_overlap`. Returns 0, or -1.
#[cfg(not(target_arch = "wasm32"))]
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn oxi_haru_respond(
    h: *mut OxiHaru,
    samples: *const f32,
    n: usize,
    sample_rate: c_int,
    options_json: *const c_char,
    cb: OxiTokenFn,
    on_audio: OxiAudioFn,
    user: *mut c_void,
) -> c_int {
    guard(-1, || {
        let h = unsafe { h.as_ref() }.context("haru is NULL")?;
        if samples.is_null() || n == 0 {
            bail!("no samples");
        }
        if sample_rate <= 0 {
            bail!("sample_rate must be positive");
        }
        let o = unsafe { json_options(options_json, "options_json") }?;
        let haru = h.haru.lock().unwrap_or_else(|p| p.into_inner());
        let rate = haru.info().sample_rate;
        let pcm = unsafe { std::slice::from_raw_parts(samples, n) };
        let user_audio = crate::audio::resample(pcm, sample_rate as usize, rate as usize);
        let mut t = crate::haru::turn::TurnOptions {
            system: o["system"].as_str().unwrap_or("").to_string(),
            ..Default::default()
        };
        if let Some(r) = o["reference"].as_str() {
            t.reference = Some(haru.load_reference(std::path::Path::new(r))?);
        }
        let f = |k: &str| o[k].as_f64().map(|v| v as f32);
        if let Some(v) = f("temperature") {
            t.config.temperature = v;
        }
        if let Some(v) = o["top_k"].as_u64() {
            t.config.top_k = v as usize;
        }
        if let Some(v) = f("top_p") {
            t.config.top_p = v;
        }
        if let Some(v) = f("guidance") {
            t.config.guidance_scale = v;
        }
        if let Some(v) = o["seed"].as_u64() {
            t.config.seed = v;
        }
        if let Some(v) = f("max_reply_seconds") {
            t.max_reply_seconds = v;
        }
        if let Some(v) = f("end_silence_seconds") {
            t.end_silence_seconds = v;
        }
        t.include_overlap = o["include_overlap"].as_bool().unwrap_or(false);
        let mut at = 0u64;
        haru.respond(&user_audio, &t, &mut |text, audio| {
            let mut go = true;
            if !text.is_empty()
                && let Some(f) = cb
            {
                go &= unsafe { f(user, text.as_ptr() as *const c_char, text.len(), 0) } == 0;
            }
            if let Some(f) = on_audio {
                go &= unsafe { f(user, audio.as_ptr(), audio.len(), at, rate as c_int) } == 0;
            }
            at += audio.len() as u64;
            go
        })?;
        Ok(0)
    })
}

/// Frees a Haru handle (NULL is ignored).
#[cfg(not(target_arch = "wasm32"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_haru_free(h: *mut OxiHaru) {
    if !h.is_null() {
        guard((), || {
            drop(unsafe { Box::from_raw(h) });
            Ok(())
        })
    }
}

/// The pipelines behind a video handle.
#[cfg(not(target_arch = "wasm32"))]
enum VideoPipe {
    /// MiniMax-H3 and the step count of its turbo LoRA.
    H3(Box<crate::minimax_h3::video::VideoPipeline>, Option<usize>),
    Ltx(Box<crate::ltx::Pipeline>),
}

/// A video pipeline handle (MiniMax-H3 or LTX: LTX-2.5, LTX-2.3).
#[cfg(not(target_arch = "wasm32"))]
pub struct OxiVideo {
    pipe: Mutex<VideoPipe>,
    cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

/// Loads a video model: MiniMax-H3 (a release folder, a single-file transformer or a repo id;
/// `options` as the server's: `text_encoder`, `transformer`, `vae`, `audio_vae`, `quant`, `lora`,
/// `shift`, `audio_shift`, `corrector` and `corrector_strength` / `_budget` / `_floor` / `_start` /
/// `_end`, `device`, `attention`: [`crate::minimax_h3::video::load_with_options`]) or LTX-2.5 (`Lightricks/LTX-2.5`, its
/// parts fetched from the public mirror, a release folder or a transformer file; options
/// `transformer` (`int8`, `bf16`, `nvfp4`, `dev`, `dev-bf16` or a file), `text_encoder`, `vae`
/// (`conv`, `diff`: the diffusion decoder, or a file), `audio_vae`, `upsampler`,
/// `temporal_upsampler`, `duration_head`, `text_bf16`, `temporal`, `distilled_lora`, `lora`,
/// `device`, `exact_attention`) or LTX-2.3 (`Lightricks/LTX-2.3`, `-fp8`, `-nvfp4`, a release
/// folder or a checkpoint file; the same options, [`crate::ltx::api::load_with_options`]),
/// plus `cache_dir`.
#[cfg(not(target_arch = "wasm32"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_video_load(
    model: *const c_char,
    options: *const c_char,
    progress: OxiProgressFn,
    user: *mut c_void,
) -> *mut OxiVideo {
    guard(std::ptr::null_mut(), || {
        let model = unsafe { str_arg(model, "model") }?;
        let mut opts = kv_options(unsafe { opt_str_arg(options, "options") }?)?;
        let cache = opts
            .iter()
            .position(|(k, _)| k == "cache_dir")
            .map(|i| std::path::PathBuf::from(opts.remove(i).1));
        let o: Vec<(&str, &str)> = opts.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
        let p = with_progress(progress, user, || {
            if crate::ltx::api::is_ltx_source(model) {
                crate::ltx::api::load_with_options(model, &o, cache.as_deref()).map(|p| VideoPipe::Ltx(Box::new(p)))
            } else {
                crate::minimax_h3::video::load_with_options(model, &o, cache.as_deref()).map(|(p, s)| VideoPipe::H3(Box::new(p), s))
            }
        })?;
        Ok(Box::into_raw(Box::new(OxiVideo {
            pipe: Mutex::new(p),
            cancel: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
        })))
    })
}

/// Generates a video. `params_json`: `prompt` (required), `frames` or `seconds`, `size`
/// (`"WxH"`), `steps`, `seed`, `first_frame` / `last_frame` (image files), `references` (files,
/// ref2va), `ref_image_edge`, the MiniMax-H3 motion / structure guidance of
/// [`crate::minimax_h3::video::MotionGuidance`] (`still_prompt`, `motion_scale`, `stg_scale`,
/// `stg_layers`, `guidance_until`); LTX-2.5 also `fps`, `one_stage`, `temporal_upscale`, `audio`,
/// `eta`, `sigmas`, `stage2_sigmas`, `noise`, `strength`, `image_crf`, `images` (`{"path",
/// "frame", "strength"}` objects or `FILE@FRAME[:STRENGTH]`) and the guidance of the dev
/// transformer (`crate::ltx::api::params_from_json`: `guidance`, `negative_prompt`, `cfg`,
/// `stg`, `rescale`, `modality`, their `audio_` forms, `stg_blocks`, `skip_step`,
/// `refine_audio`; `steps` its steps), `audio_input` (a file: audio to video; `audio_start`,
/// `audio_max_duration`), `video_input` with `retake_start` / `retake_end` (a retake;
/// `regenerate_video`, `regenerate_audio`), `audio_only` (text to audio: only `out_wav` is
/// written), `hq` (the res2s HQ pipeline), `sampler` (`euler`, `res2s`),
/// `distilled_lora_strengths` (`[A, B]`); LTX-2.3's IC-LoRA (the in-context LoRA among the
/// `lora` options) `video_conditioning` (reference video files: `FILE[:STRENGTH]` strings or
/// `{"path", "strength"}` objects), `stage2_ic_lora`, `conditioning_attention_strength`,
/// `conditioning_attention_mask` (a mask video file), `audio_input` (the first stage's frozen
/// audio), `refine_audio` (false: kept in the second stage), `tile` (`tile_height`,
/// `tile_width`), `dubit` (DubIt: a video file with its soundtrack; `dubit_strength`). `progress` gets each denoising step
/// (non-zero cancels). Writes the
/// video (the `media` feature) to `out_video` in the format of its extension (`.mp4`: H.264 and
/// AAC, also for other names; `.webm`: VP9 and Opus; `.avi`: Motion JPEG and PCM) and the
/// soundtrack WAV to `out_wav` when they are not NULL. Returns 0, 2 when cancelled, or -1.
#[cfg(not(target_arch = "wasm32"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_video_generate(
    v: *mut OxiVideo,
    params_json: *const c_char,
    progress: OxiStepFn,
    user: *mut c_void,
    out_video: *const c_char,
    out_wav: *const c_char,
) -> c_int {
    guard(-1, || {
        use std::sync::atomic::Ordering;
        let v = unsafe { v.as_ref() }.context("video is NULL")?;
        let o = unsafe { json_options(params_json, "params_json") }?;
        let out_video = unsafe { opt_str_arg(out_video, "out_video") }?;
        let out_wav = unsafe { opt_str_arg(out_wav, "out_wav") }?;
        let prompt = o["prompt"].as_str().context("params_json: no prompt")?;
        let g = v.pipe.lock().unwrap_or_else(|p| p.into_inner());
        if let VideoPipe::Ltx(pipe) = &*g {
            let mut p = crate::ltx::api::params_from_json(&o)?;
            #[cfg(feature = "media")]
            let load = |f: &std::path::Path| crate::minimax_h3::encode::load_image(f);
            #[cfg(not(feature = "media"))]
            let load =
                |_: &std::path::Path| -> Result<crate::sd::Image> { bail!("built without the `media` feature: images cannot be decoded") };
            crate::ltx::api::add_images(&mut p, crate::ltx::api::images_from_json(&o)?, &load)?;
            crate::ltx::api::add_media(&mut p, &o)?;
            v.cancel.store(false, Ordering::Relaxed);
            p.cancel = Some(v.cancel.clone());
            let cancel = v.cancel.clone();
            let mut step = |_: &str, i: usize, n: usize| {
                if let Some(f) = progress
                    && unsafe { f(user, i as c_int, n as c_int) } != 0
                {
                    cancel.store(true, Ordering::Relaxed);
                }
            };
            let video = match pipe.generate(&p, &mut step) {
                Err(_) if v.cancel.load(Ordering::Relaxed) => return Ok(2),
                r => r?,
            };
            return write_video_files(&video, out_video, out_wav).map(|_| 0);
        }
        let VideoPipe::H3(pipe, turbo_steps) = &*g else { unreachable!() };
        let mut p = crate::minimax_h3::video::VideoParams::new(prompt);
        if let Some(s) = o["size"].as_str() {
            let (w, h) = s
                .split_once(['x', 'X'])
                .and_then(|(w, h)| Some((w.trim().parse().ok()?, h.trim().parse().ok()?)))
                .with_context(|| format!("size {s:?}: expected WIDTHxHEIGHT"))?;
            p.size = Some((w, h));
        }
        if let Some(f) = o["frames"].as_u64() {
            p.frames = f as usize;
        } else if let Some(s) = o["seconds"].as_f64().or_else(|| o["seconds"].as_str().and_then(|s| s.parse().ok())) {
            p.frames = (s * crate::minimax_h3::video::FPS as f64).round().max(1.0) as usize;
        }
        if let Some(s) = o["steps"].as_u64().map(|s| s as usize).or(*turbo_steps) {
            p.steps = s;
        }
        p.seed = o["seed"].as_u64().unwrap_or(0);
        (p.guidance, p.still_prompt) = crate::minimax_h3::video::guidance_fields(&|k| crate::minimax_h3::video::json_field(o.get(k)))?;
        #[cfg(feature = "media")]
        {
            let img = |k: &str| {
                o[k].as_str()
                    .map(|f| crate::minimax_h3::encode::load_image(std::path::Path::new(f)))
                    .transpose()
            };
            p.first = img("first_frame")?;
            p.last = img("last_frame")?;
        }
        v.cancel.store(false, Ordering::Relaxed);
        p.cancel = Some(v.cancel.clone());
        let cancel = v.cancel.clone();
        let mut step = |i: usize, n: usize| {
            if let Some(f) = progress
                && unsafe { f(user, i as c_int, n as c_int) } != 0
            {
                cancel.store(true, Ordering::Relaxed);
            }
        };
        let refs: Vec<&str> = o["references"]
            .as_array()
            .map(|a| a.iter().filter_map(|r| r.as_str()).collect())
            .unwrap_or_default();
        let r = if refs.is_empty() {
            pipe.generate(&p, None, &mut step)
        } else {
            #[cfg(feature = "media")]
            {
                use crate::minimax_h3::ref2va::{RefOptions, normalize};
                let inputs = refs
                    .iter()
                    .map(|f| crate::minimax_h3::encode::load_reference(std::path::Path::new(f)))
                    .collect::<Result<Vec<_>>>()?;
                let mut ro = RefOptions {
                    short_edge: p.short_edge,
                    max_pixels: p.max_pixels,
                    ..Default::default()
                };
                if let Some(e) = o["ref_image_edge"].as_u64() {
                    ro.image_short_edge = e as usize;
                }
                let (_, _, frames, _) = pipe.geometry(&p)?;
                let rate = pipe.audio_vae.as_ref().map_or(32000, |a| a.cfg.sampling_rate);
                pipe.generate_ref(&p, &normalize(inputs, frames, rate, &ro)?, None, &mut step)
            }
            #[cfg(not(feature = "media"))]
            bail!("built without the `media` feature: references cannot be decoded")
        };
        let video = match r {
            Err(_) if v.cancel.load(Ordering::Relaxed) => return Ok(2),
            r => r?,
        };
        write_video_files(&video, out_video, out_wav)?;
        Ok(0)
    })
}

/// Writes a generated video to `out_video` (its format from the extension) and its soundtrack to
/// `out_wav`, each when given.
#[cfg(not(target_arch = "wasm32"))]
fn write_video_files(video: &crate::minimax_h3::video::Video, out_video: Option<&str>, out_wav: Option<&str>) -> Result<()> {
    {
        if let Some(path) = out_video.filter(|_| !video.frames.is_empty()) {
            #[cfg(feature = "media")]
            {
                // The format from the extension: .mp4 (the default for others), .webm, .avi.
                let ext = std::path::Path::new(path).extension().and_then(|e| e.to_str()).unwrap_or("mp4");
                let f = crate::minimax_h3::video::VideoFormat::parse(ext).unwrap_or(crate::minimax_h3::video::VideoFormat::Mp4);
                std::fs::write(path, crate::minimax_h3::encode::encode_video(video, f)?).with_context(|| format!("write {path}"))?;
            }
            #[cfg(not(feature = "media"))]
            bail!("built without the `media` feature: no video file can be written ({path})");
        }
        if let (Some(path), Some(a)) = (out_wav, &video.audio) {
            std::fs::write(path, a.to_wav()).with_context(|| format!("write {path}"))?;
        }
        Ok(())
    }
}

/// Stops a running oxi_video_generate between two steps (any thread).
#[cfg(not(target_arch = "wasm32"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_video_cancel(v: *const OxiVideo) {
    if let Some(v) = unsafe { v.as_ref() } {
        v.cancel.store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Frees a video handle (NULL is ignored).
#[cfg(not(target_arch = "wasm32"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_video_free(v: *mut OxiVideo) {
    if !v.is_null() {
        guard((), || {
            drop(unsafe { Box::from_raw(v) });
            Ok(())
        })
    }
}

// ---- Voice isolation (Inworld Voice Isolator) ------------------------------------------------

/// A loaded voice isolator.
pub struct OxiIsolator {
    cancel: Arc<std::sync::atomic::AtomicBool>,
    iso: crate::voice_isolator::VoiceIsolator,
}

/// A streaming session of the realtime voice isolator.
pub struct OxiIsolatorStream(crate::voice_isolator::IsolatorStream);

unsafe fn isolator<'a>(i: *const OxiIsolator) -> Result<&'a OxiIsolator> {
    unsafe { i.as_ref() }.context("isolator is NULL")
}

fn isolate_options(options_json: *const c_char) -> Result<crate::voice_isolator::IsolateOptions> {
    Ok(match unsafe { opt_str_arg(options_json, "options_json") }?.map(str::trim) {
        Some(s) if !s.is_empty() => serde_json::from_str(s).context("options_json")?,
        _ => Default::default(),
    })
}

/// Hands `v` to the caller as samples to free with `oxi_audio_free`.
unsafe fn samples_out(v: Vec<f32>, out: *mut *mut f32, n_out: *mut usize) {
    unsafe {
        if let Some(p) = n_out.as_mut() {
            *p = v.len();
        }
        if let Some(p) = out.as_mut() {
            *p = Box::into_raw(v.into_boxed_slice()) as *mut f32;
        }
    }
}

/// Loads a voice isolator: `inworld/voice-isolator`, a folder or a `.safetensors` file;
/// `key=value` options (`mode=offline|streaming`, `precision=f32|bf16`, `device`, `threads`,
/// `cache_dir`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_isolator_load(
    model: *const c_char,
    options: *const c_char,
    progress: OxiProgressFn,
    user: *mut c_void,
) -> *mut OxiIsolator {
    guard(std::ptr::null_mut(), || {
        let model = unsafe { str_arg(model, "model") }?;
        let mut o = crate::voice_isolator::IsolatorOptions::default();
        for item in unsafe { opt_str_arg(options, "options") }?.unwrap_or("").split(['\n', ';']) {
            let item = item.trim();
            if item.is_empty() || item.starts_with('#') {
                continue;
            }
            let (k, v) = item.split_once('=').with_context(|| format!("option {item:?} is not key=value"))?;
            o.set(k.trim(), v.trim())?;
        }
        let iso = with_progress(progress, user, || crate::voice_isolator::VoiceIsolator::load(model, &o))?;
        Ok(Box::into_raw(Box::new(OxiIsolator {
            cancel: iso.cancel_handle(),
            iso,
        })))
    })
}

/// Frees an isolator (NULL is ignored). No call on it, nor any of its streams, may be running.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_isolator_free(i: *mut OxiIsolator) {
    if !i.is_null() {
        guard((), || {
            drop(unsafe { Box::from_raw(i) });
            Ok(())
        })
    }
}

/// Stops a running `oxi_isolate_pcm` / `oxi_isolate_file` (from another thread).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_isolator_cancel(i: *const OxiIsolator) {
    if let Some(i) = unsafe { i.as_ref() } {
        i.cancel.store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Model information as JSON (free with `oxi_string_free`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_isolator_info_json(i: *const OxiIsolator) -> *mut c_char {
    guard(std::ptr::null_mut(), || {
        Ok(out_string(serde_json::to_string(unsafe { isolator(i) }?.iso.info())?))
    })
}

/// Isolates the voice of `n` mono samples at `sample_rate` Hz; the voice (48 kHz, free with
/// `oxi_audio_free`) goes to `out`. `options_json` as `IsolateOptions` (NULL: defaults).
/// Returns 0 or -1.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn oxi_isolate_pcm(
    i: *const OxiIsolator,
    samples: *const f32,
    n: usize,
    sample_rate: c_int,
    options_json: *const c_char,
    out: *mut *mut f32,
    n_out: *mut usize,
    out_rate: *mut c_int,
) -> c_int {
    guard(-1, || {
        let i = unsafe { isolator(i) }?;
        if samples.is_null() && n > 0 {
            bail!("samples is NULL");
        }
        let x = if n == 0 {
            &[][..]
        } else {
            unsafe { std::slice::from_raw_parts(samples, n) }
        };
        let rate = u32::try_from(sample_rate)
            .ok()
            .filter(|&r| r > 0)
            .context("sample_rate must be positive")?;
        let v = i.iso.isolate(x, rate, &isolate_options(options_json)?)?;
        unsafe {
            if let Some(p) = out_rate.as_mut() {
                *p = i.iso.sample_rate() as c_int;
            }
            samples_out(v, out, n_out);
        }
        Ok(0)
    })
}

/// Isolates the voice of an audio file into a 48 kHz float32 WAV at `out_path`, and the removed
/// background into `bg_path` when it is not NULL. Returns 0 or -1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_isolate_file(
    i: *const OxiIsolator,
    path: *const c_char,
    options_json: *const c_char,
    out_path: *const c_char,
    bg_path: *const c_char,
) -> c_int {
    guard(-1, || {
        let i = unsafe { isolator(i) }?;
        let path = unsafe { str_arg(path, "path") }?;
        let out_path = unsafe { str_arg(out_path, "out_path") }?;
        let bg = unsafe { opt_str_arg(bg_path, "bg_path") }?;
        let (pcm, rate) = crate::voice_isolator::load_audio(std::path::Path::new(path))?;
        let sr = i.iso.sample_rate();
        let v = i.iso.isolate(&pcm, rate, &isolate_options(options_json)?)?;
        std::fs::write(out_path, crate::tts::wav_bytes_f32(&v, sr)).with_context(|| format!("write {out_path}"))?;
        if let Some(bg) = bg {
            let x = crate::audio::resample_kaiser_best(&pcm, rate as usize, sr as usize);
            let r: Vec<f32> = x.iter().zip(&v).map(|(a, b)| a - b).collect();
            std::fs::write(bg, crate::tts::wav_bytes_f32(&r, sr)).with_context(|| format!("write {bg}"))?;
        }
        Ok(0)
    })
}

/// Starts a streaming session (realtime checkpoint: `mode=streaming`). `options_json` as
/// `IsolateOptions` (look-ahead, block, cache and window frames). Free with
/// `oxi_isolator_stream_free` before the isolator.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_isolator_stream_new(i: *const OxiIsolator, options_json: *const c_char) -> *mut OxiIsolatorStream {
    guard(std::ptr::null_mut(), || {
        let i = unsafe { isolator(i) }?;
        Ok(Box::into_raw(Box::new(OxiIsolatorStream(
            i.iso.stream(&isolate_options(options_json)?)?,
        ))))
    })
}

/// Pushes `n` new 48 kHz mono samples; the samples that became final go to `out` (free with
/// `oxi_audio_free`; possibly none). Returns 0 or -1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_isolator_stream_push(
    s: *mut OxiIsolatorStream,
    samples: *const f32,
    n: usize,
    out: *mut *mut f32,
    n_out: *mut usize,
) -> c_int {
    guard(-1, || {
        let s = unsafe { s.as_mut() }.context("stream is NULL")?;
        if samples.is_null() && n > 0 {
            bail!("samples is NULL");
        }
        let x = if n == 0 {
            &[][..]
        } else {
            unsafe { std::slice::from_raw_parts(samples, n) }
        };
        let v = s.0.push(x);
        unsafe { samples_out(v, out, n_out) };
        Ok(0)
    })
}

/// Ends the stream: every remaining output sample goes to `out` (free with `oxi_audio_free`).
/// Returns 0 or -1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_isolator_stream_flush(s: *mut OxiIsolatorStream, out: *mut *mut f32, n_out: *mut usize) -> c_int {
    guard(-1, || {
        let s = unsafe { s.as_mut() }.context("stream is NULL")?;
        let v = s.0.flush();
        unsafe { samples_out(v, out, n_out) };
        Ok(0)
    })
}

/// The stream's algorithmic latency in samples (the analysis window plus the look-ahead).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_isolator_stream_latency(s: *const OxiIsolatorStream) -> i64 {
    unsafe { s.as_ref() }.map_or(-1, |s| s.0.latency_samples() as i64)
}

/// Frees a stream (NULL is ignored).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_isolator_stream_free(s: *mut OxiIsolatorStream) {
    if !s.is_null() {
        drop(unsafe { Box::from_raw(s) });
    }
}

// ---- Music source separation (Demucs) -------------------------------------------------------

/// A loaded Demucs model (one `HTDemucs` or a bag of them).
pub struct OxiSeparator {
    cancel: Arc<std::sync::atomic::AtomicBool>,
    dm: crate::demucs::Demucs,
}

unsafe fn separator<'a>(s: *const OxiSeparator) -> Result<&'a OxiSeparator> {
    unsafe { s.as_ref() }.context("separator is NULL")
}

fn separate_options(options_json: *const c_char) -> Result<crate::demucs::SeparateOptions> {
    Ok(match unsafe { opt_str_arg(options_json, "options_json") }?.map(str::trim) {
        Some(s) if !s.is_empty() => serde_json::from_str(s).context("options_json")?,
        _ => Default::default(),
    })
}

/// Loads a Demucs model: `htdemucs`, `htdemucs_ft`, `htdemucs_6s` (downloaded into the cache), a
/// `.th` checkpoint or a `.yaml` bag; `key=value` options (`device`, `threads`, `cache_dir`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_separator_load(
    model: *const c_char,
    options: *const c_char,
    progress: OxiProgressFn,
    user: *mut c_void,
) -> *mut OxiSeparator {
    guard(std::ptr::null_mut(), || {
        let model = unsafe { str_arg(model, "model") }?;
        let mut o = crate::demucs::DemucsOptions::default();
        for item in unsafe { opt_str_arg(options, "options") }?.unwrap_or("").split(['\n', ';']) {
            let item = item.trim();
            if item.is_empty() || item.starts_with('#') {
                continue;
            }
            let (k, v) = item.split_once('=').with_context(|| format!("option {item:?} is not key=value"))?;
            o.set(k.trim(), v.trim())?;
        }
        let dm = with_progress(progress, user, || crate::demucs::Demucs::load(model, &o))?;
        Ok(Box::into_raw(Box::new(OxiSeparator {
            cancel: dm.cancel_handle(),
            dm,
        })))
    })
}

/// Frees a separator (NULL is ignored). No call on it may be running.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_separator_free(s: *mut OxiSeparator) {
    if !s.is_null() {
        guard((), || {
            drop(unsafe { Box::from_raw(s) });
            Ok(())
        })
    }
}

/// Stops a running `oxi_separate_pcm` / `oxi_separate_file` (from another thread).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_separator_cancel(s: *const OxiSeparator) {
    if let Some(s) = unsafe { s.as_ref() } {
        s.cancel.store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Model information as JSON (free with `oxi_string_free`); `sources` are the stems, in order.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_separator_info_json(s: *const OxiSeparator) -> *mut c_char {
    guard(std::ptr::null_mut(), || {
        Ok(out_string(serde_json::to_string(unsafe { separator(s) }?.dm.info())?))
    })
}

/// Separates `frames` frames of `channels` interleaved channels at `sample_rate` Hz. The stems
/// go to `out` (free with `oxi_audio_free` and `*n_out`): for each stem in the model's order,
/// `*out_frames` frames of `*out_channels` interleaved channels at `*out_rate` Hz, one stem after
/// the other. `options_json` as `SeparateOptions` (NULL: defaults). Returns 0 or -1.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn oxi_separate_pcm(
    s: *const OxiSeparator,
    samples: *const f32,
    frames: usize,
    channels: c_int,
    sample_rate: c_int,
    options_json: *const c_char,
    out: *mut *mut f32,
    n_out: *mut usize,
    out_frames: *mut usize,
    out_channels: *mut c_int,
    out_rate: *mut c_int,
) -> c_int {
    guard(-1, || {
        let s = unsafe { separator(s) }?;
        let ch = usize::try_from(channels)
            .ok()
            .filter(|&c| c > 0)
            .context("channels must be positive")?;
        let rate = u32::try_from(sample_rate)
            .ok()
            .filter(|&r| r > 0)
            .context("sample_rate must be positive")?;
        if samples.is_null() && frames > 0 {
            bail!("samples is NULL");
        }
        let n = frames.checked_mul(ch).context("frames x channels overflows")?;
        let x = if n == 0 {
            &[][..]
        } else {
            unsafe { std::slice::from_raw_parts(samples, n) }
        };
        let input: Vec<Vec<f32>> = (0..ch).map(|c| x.iter().skip(c).step_by(ch).copied().collect()).collect();
        let stems = s.dm.separate(&input, rate, &separate_options(options_json)?)?;
        let v: Vec<f32> = stems
            .stems
            .iter()
            .flat_map(|stem| crate::demucs::interleave(stem, crate::demucs::ClipMode::None))
            .collect();
        unsafe {
            if let Some(p) = out_frames.as_mut() {
                *p = stems.mix.first().map_or(0, |c| c.len());
            }
            if let Some(p) = out_channels.as_mut() {
                *p = stems.mix.len() as c_int;
            }
            if let Some(p) = out_rate.as_mut() {
                *p = stems.sample_rate as c_int;
            }
            samples_out(v, out, n_out);
        }
        Ok(0)
    })
}

/// Separates an audio file into `out_dir/STEM.wav` (float32, the model's rate and channels), one
/// per stem. Returns 0 or -1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_separate_file(
    s: *const OxiSeparator,
    path: *const c_char,
    options_json: *const c_char,
    out_dir: *const c_char,
) -> c_int {
    guard(-1, || {
        let s = unsafe { separator(s) }?;
        let path = unsafe { str_arg(path, "path") }?;
        let out_dir = std::path::Path::new(unsafe { str_arg(out_dir, "out_dir") }?);
        let (channels, rate) = crate::demucs::load_audio(std::path::Path::new(path))?;
        let stems = s.dm.separate(&channels, rate, &separate_options(options_json)?)?;
        std::fs::create_dir_all(out_dir).with_context(|| format!("create {}", out_dir.display()))?;
        for (name, stem) in stems.sources.iter().zip(&stems.stems) {
            let p = out_dir.join(format!("{name}.wav"));
            let wav = crate::demucs::wav_bytes(stem, stems.sample_rate, false, crate::demucs::ClipMode::None);
            std::fs::write(&p, wav).with_context(|| format!("write {}", p.display()))?;
        }
        Ok(0)
    })
}

// ---- Depth estimation (Depth Pro 2) ---------------------------------------------------------

/// A loaded Depth Pro 2 model.
pub struct OxiDepth(crate::depth_pro::DepthPro);

unsafe fn depth_model<'a>(d: *const OxiDepth) -> Result<&'a OxiDepth> {
    unsafe { d.as_ref() }.context("depth model is NULL")
}

/// Loads Depth Pro 2 (`apple/DepthPro2-S` ... `-H`, or a folder); `key=value` options (`focal`:
/// the focal length estimator, default `apple/DepthPro2-focal`, `none` for none; `device`,
/// `threads`, `cache_dir`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_depth_load(
    model: *const c_char,
    options: *const c_char,
    progress: OxiProgressFn,
    user: *mut c_void,
) -> *mut OxiDepth {
    guard(std::ptr::null_mut(), || {
        let model = unsafe { str_arg(model, "model") }?;
        let mut o = crate::depth_pro::DepthOptions::default();
        for item in unsafe { opt_str_arg(options, "options") }?.unwrap_or("").split(['\n', ';']) {
            let item = item.trim();
            if item.is_empty() || item.starts_with('#') {
                continue;
            }
            let (k, v) = item.split_once('=').with_context(|| format!("option {item:?} is not key=value"))?;
            o.set(k.trim(), v.trim())?;
        }
        let m = with_progress(progress, user, || crate::depth_pro::DepthPro::load(model, &o))?;
        Ok(Box::into_raw(Box::new(OxiDepth(m))))
    })
}

/// Frees a depth model (NULL is ignored).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_depth_free(d: *mut OxiDepth) {
    if !d.is_null() {
        guard((), || {
            drop(unsafe { Box::from_raw(d) });
            Ok(())
        })
    }
}

/// Model information as JSON (free with `oxi_string_free`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_depth_info_json(d: *const OxiDepth) -> *mut c_char {
    guard(std::ptr::null_mut(), || {
        Ok(out_string(serde_json::to_string(unsafe { depth_model(d) }?.0.info())?))
    })
}

fn depth_json(d: &crate::depth_pro::DepthMap) -> String {
    let r = d.depth_range();
    serde_json::json!({
        "width": d.width,
        "height": d.height,
        "focal_px": d.focal_px,
        "focal_estimated": d.focal_estimated,
        "fov_deg": d.fov_deg,
        "depth_p05": r.map(|r| r.0).filter(|v| v.is_finite()),
        "depth_p95": r.map(|r| r.1).filter(|v| v.is_finite()),
        "far_fraction": r.map(|r| r.2),
    })
    .to_string()
}

/// Predicts depth for an RGB8 image (`width * height * 3` bytes). `f_px` > 0 is the focal length
/// in pixels, else the estimator's is used. Writes `width * height` floats to `depth_out` (meters,
/// infinite where infinitely far; needs a focal length) and `inverse_out` (focal-normalized
/// inverse depth) when not NULL (free each with `oxi_audio_free(p, width * height)`). Returns the
/// figures as JSON (`width`, `height`, `focal_px`, `focal_estimated`, `fov_deg`, `depth_p05`,
/// `depth_p95`, `far_fraction`; free with `oxi_string_free`), or NULL on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_depth_rgb(
    d: *const OxiDepth,
    rgb: *const u8,
    width: c_int,
    height: c_int,
    f_px: f32,
    depth_out: *mut *mut f32,
    inverse_out: *mut *mut f32,
) -> *mut c_char {
    guard(std::ptr::null_mut(), || {
        let d = unsafe { depth_model(d) }?;
        let (w, h) = (usize::try_from(width)?, usize::try_from(height)?);
        if rgb.is_null() {
            bail!("rgb is NULL");
        }
        let px = unsafe { std::slice::from_raw_parts(rgb, w * h * 3) };
        let m = d.0.infer_rgb(px, w, h, (f_px > 0.0).then_some(f_px))?;
        unsafe {
            if let Some(p) = depth_out.as_mut() {
                let v = m.depth().context("no focal length: give f_px or load the estimator")?;
                *p = Box::into_raw(v.into_boxed_slice()) as *mut f32;
            }
            if let Some(p) = inverse_out.as_mut() {
                *p = Box::into_raw(m.inverse_depth.clone().into_boxed_slice()) as *mut f32;
            }
        }
        Ok(out_string(depth_json(&m)))
    })
}

/// Predicts depth for an image file and writes, as the CLI does, `out_prefix` + `-depth.png`
/// (color preview), `-depth16.png` (16-bit inverse depth) and `-depth.f32` (meters, float32).
/// `options_json`: {"focal_px", "exif" (default true: the EXIF 35 mm focal length)}. Returns the
/// figures as JSON with `files` and `png16_meters_numerator`, or NULL on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_depth_file(
    d: *const OxiDepth,
    path: *const c_char,
    options_json: *const c_char,
    out_prefix: *const c_char,
) -> *mut c_char {
    guard(std::ptr::null_mut(), || {
        let d = unsafe { depth_model(d) }?;
        let path = unsafe { str_arg(path, "path") }?;
        let prefix = unsafe { str_arg(out_prefix, "out_prefix") }?;
        let o: serde_json::Value = match unsafe { opt_str_arg(options_json, "options_json") }?.map(str::trim) {
            Some(s) if !s.is_empty() => serde_json::from_str(s).context("options_json")?,
            _ => serde_json::json!({}),
        };
        let img = crate::depth_pro::decode_image(&crate::fsx::read(std::path::Path::new(path))?)?;
        let f = o["focal_px"]
            .as_f64()
            .map(|v| v as f32)
            .or_else(|| o["exif"].as_bool().unwrap_or(true).then_some(img.focal_px).flatten());
        let m = d.0.infer_rgb(&img.rgb, img.width, img.height, f)?;
        let mut files = Vec::new();
        let p = format!("{prefix}-depth.png");
        std::fs::write(&p, crate::png::encode_rgb(m.width, m.height, &m.colorize())).with_context(|| format!("write {p}"))?;
        files.push(p);
        let (g16, k) = m.gray16();
        let p = format!("{prefix}-depth16.png");
        std::fs::write(&p, crate::png::encode_gray16(m.width, m.height, &g16)).with_context(|| format!("write {p}"))?;
        files.push(p);
        if let Some(depth) = m.depth() {
            let p = format!("{prefix}-depth.f32");
            std::fs::write(&p, depth.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).with_context(|| format!("write {p}"))?;
            files.push(p);
        }
        let mut v: serde_json::Value = serde_json::from_str(&depth_json(&m))?;
        v["files"] = serde_json::json!(files);
        v["png16_meters_numerator"] = serde_json::json!(m.focal_px.map(|_| k));
        Ok(out_string(v.to_string()))
    })
}

/// `options_json` of the video functions: {"mode": "buffered" | "unbuffered", "window",
/// "overlap", "focal_px"}.
fn video_options(options_json: *const c_char) -> Result<crate::depth_pro::VideoOptions> {
    let mut vo = crate::depth_pro::VideoOptions::default();
    if let Some(s) = unsafe { opt_str_arg(options_json, "options_json") }?
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let o: serde_json::Value = serde_json::from_str(s).context("options_json")?;
        if let Some(m) = o.as_object() {
            for (k, v) in m {
                if v.is_null() || k == "frames_fps" {
                    continue;
                }
                let v = match v {
                    serde_json::Value::String(s) => s.clone(),
                    v => v.to_string(),
                };
                vo.set(k, &v)?;
            }
        }
    }
    Ok(vo)
}

/// A video session over a depth model ([`crate::depth_pro::DepthStream`]) and its finished
/// predictions not yet taken.
pub struct OxiDepthStream {
    s: crate::depth_pro::DepthStream<'static>,
    ready: std::collections::VecDeque<crate::depth_pro::DepthMap>,
}

/// Opens a session over one video (`options_json` as `oxi_depth_video_file`'s: `mode`, `window`,
/// `overlap`, `focal_px`). The model must outlive the stream. Free with `oxi_depth_stream_free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_depth_stream_new(d: *const OxiDepth, options_json: *const c_char) -> *mut OxiDepthStream {
    guard(std::ptr::null_mut(), || {
        let d = unsafe { depth_model(d) }?;
        let vo = video_options(options_json)?;
        // SAFETY: the caller keeps the model alive while the stream lives (documented).
        let net: &'static crate::depth_pro::DepthPro = unsafe { &*(&d.0 as *const crate::depth_pro::DepthPro) };
        Ok(Box::into_raw(Box::new(OxiDepthStream {
            s: net.stream(&vo)?,
            ready: Default::default(),
        })))
    })
}

/// Adds the next frame (RGB8, `width * height * 3` bytes, the first frame's size). Returns the
/// number of finished predictions waiting (`oxi_depth_stream_next` takes them), or -1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_depth_stream_push(s: *mut OxiDepthStream, rgb: *const u8, width: c_int, height: c_int) -> c_int {
    guard(-1, || {
        let s = unsafe { s.as_mut() }.context("stream is NULL")?;
        let (w, h) = (usize::try_from(width)?, usize::try_from(height)?);
        if rgb.is_null() {
            bail!("rgb is NULL");
        }
        let px = unsafe { std::slice::from_raw_parts(rgb, w * h * 3) };
        let v = s.s.step(px, w, h)?;
        s.ready.extend(v);
        Ok(s.ready.len() as c_int)
    })
}

/// Ends the video. Returns the number of finished predictions waiting, or -1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_depth_stream_flush(s: *mut OxiDepthStream) -> c_int {
    guard(-1, || {
        let s = unsafe { s.as_mut() }.context("stream is NULL")?;
        let v = s.s.flush()?;
        s.ready.extend(v);
        Ok(s.ready.len() as c_int)
    })
}

/// Takes the next finished prediction, in frame order: its figures as JSON (as
/// `oxi_depth_rgb`'s), the buffers to `depth_out` / `inverse_out` when not NULL (free each with
/// `oxi_audio_free(p, width * height)`). NULL when none is waiting (or on error).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_depth_stream_next(
    s: *mut OxiDepthStream,
    depth_out: *mut *mut f32,
    inverse_out: *mut *mut f32,
) -> *mut c_char {
    guard(std::ptr::null_mut(), || {
        let s = unsafe { s.as_mut() }.context("stream is NULL")?;
        let Some(m) = s.ready.pop_front() else {
            return Ok(std::ptr::null_mut());
        };
        unsafe {
            if let Some(p) = depth_out.as_mut() {
                let v = m.depth().context("no focal length: give focal_px or load the estimator")?;
                *p = Box::into_raw(v.into_boxed_slice()) as *mut f32;
            }
            if let Some(p) = inverse_out.as_mut() {
                *p = Box::into_raw(m.inverse_depth.clone().into_boxed_slice()) as *mut f32;
            }
        }
        Ok(out_string(depth_json(&m)))
    })
}

/// Frees a video session (NULL is ignored).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_depth_stream_free(s: *mut OxiDepthStream) {
    if !s.is_null() {
        drop(unsafe { Box::from_raw(s) });
    }
}

/// Predicts depth for every frame of a video file (or a folder of frames; needs the `media`
/// feature) and writes, as the CLI does, `out_prefix` + `-depth.mp4` (color preview),
/// `-depth16/` (16-bit PNGs) and `-depth/` (meters, float32, a file per frame). `options_json`:
/// {"mode", "window", "overlap", "focal_px", "frames_fps"}. Returns JSON (`frames`, `width`,
/// `height`, `fps`, `focal_px`, `focal_estimated`, `files`, `png16_meters_numerator`, the last
/// frame's figures as `last`), or NULL on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_depth_video_file(
    d: *const OxiDepth,
    path: *const c_char,
    options_json: *const c_char,
    out_prefix: *const c_char,
) -> *mut c_char {
    guard(std::ptr::null_mut(), || {
        let d = unsafe { depth_model(d) }?;
        let path = std::path::Path::new(unsafe { str_arg(path, "path") }?);
        let prefix = std::path::PathBuf::from(unsafe { str_arg(out_prefix, "out_prefix") }?);
        let vo = video_options(options_json)?;
        #[cfg(feature = "media")]
        {
            let fps_opt = match unsafe { opt_str_arg(options_json, "options_json") }?
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                Some(s) => serde_json::from_str::<serde_json::Value>(s)?["frames_fps"].as_f64(),
                None => None,
            };
            let clip = crate::depth_pro::load_video(path, fps_opt)?;
            let frames: Vec<&[u8]> = clip.frames.iter().map(|f| &f[..]).collect();
            let maps = d.0.infer_video(&frames, clip.width, clip.height, &vo)?;
            let dir = prefix.parent().map(|p| p.to_path_buf()).unwrap_or_default();
            let stem = prefix
                .file_name()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| "video".into());
            let (files, k) = crate::depth_pro::write_video(&maps, &dir, &stem, clip.fps, true, true)?;
            let last = maps.last().context("no frames decoded")?;
            let v = serde_json::json!({
                "frames": maps.len(),
                "width": clip.width,
                "height": clip.height,
                "fps": clip.fps,
                "focal_px": last.focal_px,
                "focal_estimated": last.focal_estimated,
                "files": files.iter().map(|p| p.display().to_string()).collect::<Vec<_>>(),
                "png16_meters_numerator": k,
                "last": serde_json::from_str::<serde_json::Value>(&depth_json(last))?,
            });
            Ok(out_string(v.to_string()))
        }
        #[cfg(not(feature = "media"))]
        {
            let _ = (d, prefix, vo);
            bail!("{}: video input needs the `media` feature", path.display())
        }
    })
}

// ---- OCR (OCRia-nano-1) ----------------------------------------------------------------------

/// Loaded OCRia-nano-1 models.
pub struct OxiOcria(crate::ocria::Ocria);

unsafe fn ocria<'a>(o: *const OxiOcria) -> Result<&'a crate::ocria::Ocria> {
    Ok(&unsafe { o.as_ref() }.context("ocr handle is NULL")?.0)
}

fn ocr_run_options(options_json: *const c_char) -> Result<crate::ocria::OcrRunOptions> {
    Ok(match unsafe { opt_str_arg(options_json, "options_json") }?.map(str::trim) {
        Some(s) if !s.is_empty() => serde_json::from_str(s).context("options_json")?,
        _ => Default::default(),
    })
}

/// Loads OCRia-nano-1: the repo id `llamaindex/OCRia-nano-1` or a folder of its files; `key=value`
/// options (`scripts=latin,cjk,rtl,world`, `layoutnet=1` for LayoutNet's tables and layout blocks,
/// `det_long_side`, `threads`, `cache_dir`, `device`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_ocria_load(
    model: *const c_char,
    options: *const c_char,
    progress: OxiProgressFn,
    user: *mut c_void,
) -> *mut OxiOcria {
    guard(std::ptr::null_mut(), || {
        let model = unsafe { str_arg(model, "model") }?;
        let mut o = crate::ocria::OcrOptions::default();
        for item in unsafe { opt_str_arg(options, "options") }?.unwrap_or("").split(['\n', ';']) {
            let item = item.trim();
            if item.is_empty() || item.starts_with('#') {
                continue;
            }
            let (k, v) = item.split_once('=').with_context(|| format!("option {item:?} is not key=value"))?;
            o.set(k.trim(), v.trim())?;
        }
        let m = with_progress(progress, user, || crate::ocria::Ocria::load(model, &o))?;
        Ok(Box::into_raw(Box::new(OxiOcria(m))))
    })
}

/// Frees the models (NULL is ignored). No call on them may be running.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_ocria_free(o: *mut OxiOcria) {
    if !o.is_null() {
        guard((), || {
            drop(unsafe { Box::from_raw(o) });
            Ok(())
        })
    }
}

/// What was loaded, as JSON (free with `oxi_string_free`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_ocria_info_json(o: *const OxiOcria) -> *mut c_char {
    guard(std::ptr::null_mut(), || {
        Ok(out_string(serde_json::to_string(unsafe { ocria(o) }?.info())?))
    })
}

/// OCR of an RGB (`channels` 3) or grey (1) image, row-major with `stride` bytes per row (0:
/// `width * channels`). Returns the page as JSON (free with `oxi_string_free`), NULL on error;
/// with LayoutNet loaded it holds `layout` (blocks, tables with their cells, `markdown`; the
/// image taken at `options_json`'s `dpi`, default 150).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn oxi_ocria_rgb(
    o: *const OxiOcria,
    pixels: *const u8,
    width: usize,
    height: usize,
    channels: c_int,
    stride: usize,
    options_json: *const c_char,
) -> *mut c_char {
    guard(std::ptr::null_mut(), || {
        let o = unsafe { ocria(o) }?;
        if pixels.is_null() {
            bail!("pixels is NULL");
        }
        let ch = match channels {
            1 => 1usize,
            3 => 3,
            c => bail!("channels must be 1 or 3, got {c}"),
        };
        let row = width.checked_mul(ch).context("image too large")?;
        let stride = if stride == 0 { row } else { stride };
        if stride < row {
            bail!("stride {stride} is under width x channels ({row})");
        }
        let len = stride
            .checked_mul(height.saturating_sub(1))
            .and_then(|v| v.checked_add(row))
            .context("image too large")?;
        let src = unsafe { std::slice::from_raw_parts(pixels, len) };
        let data: Vec<u8> = if stride == row {
            src[..row * height].to_vec()
        } else {
            (0..height)
                .flat_map(|y| src[y * stride..y * stride + row].iter().copied())
                .collect()
        };
        let page = o.ocr_rgb(&data, width, height, &ocr_run_options(options_json)?)?;
        Ok(out_string(serde_json::to_string(&page)?))
    })
}

/// OCR of an image file (PNG, JPEG, WebP, GIF, BMP). Returns the page as JSON (free with
/// `oxi_string_free`), NULL on error; with LayoutNet loaded it holds `layout` (the image's
/// resolution its own unless `dpi` is given).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_ocria_file(o: *const OxiOcria, path: *const c_char, options_json: *const c_char) -> *mut c_char {
    guard(std::ptr::null_mut(), || {
        let o = unsafe { ocria(o) }?;
        let path = unsafe { str_arg(path, "path") }?;
        let page = o.ocr_file(std::path::Path::new(path), &ocr_run_options(options_json)?)?;
        Ok(out_string(serde_json::to_string(&page)?))
    })
}

// ---- OpenAI-compatible server ---------------------------------------------------------------

/// Receives bytes of a response body (`len` bytes at `data`); return non-zero to stop a streamed
/// body (the request then stops).
#[cfg(all(feature = "server", not(target_arch = "wasm32")))]
pub type OxiBytesFn = Option<unsafe extern "C" fn(user: *mut c_void, data: *const c_char, len: usize) -> c_int>;

/// An OpenAI-compatible API over a whitelist of models (`crate::server`), with or without its
/// HTTP listener.
#[cfg(all(feature = "server", not(target_arch = "wasm32")))]
pub struct OxiServer {
    api: std::sync::Arc<crate::server::Api>,
    running: Mutex<Option<crate::server::http::Running>>,
}

#[cfg(all(feature = "server", not(target_arch = "wasm32")))]
unsafe fn server<'a>(s: *const OxiServer) -> Result<&'a OxiServer> {
    unsafe { s.as_ref() }.context("server is NULL")
}

/// Creates the API from options (`key=value` lines or `;`-separated pairs, or a JSON object; see
/// `oxinfer.h`); fetches or loads the models when the options ask for it.
#[cfg(all(feature = "server", not(target_arch = "wasm32")))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_server_new(options: *const c_char, progress: OxiProgressFn, user: *mut c_void) -> *mut OxiServer {
    guard(std::ptr::null_mut(), || {
        let text = unsafe { str_arg(options, "options") }?;
        let o = if text.trim_start().starts_with('{') {
            crate::server::ServerOptions::from_json(&serde_json::from_str(text).context("options: bad JSON")?)?
        } else {
            crate::server::ServerOptions::from_pairs(text)?
        };
        let api = with_progress(progress, user, || crate::server::Api::new(o))?;
        Ok(Box::into_raw(Box::new(OxiServer {
            api,
            running: Mutex::new(None),
        })))
    })
}

/// Starts the listeners (`listen`, `listen_more`, `tls`, `tls_cert` / `tls_key`, `workers`
/// options) in the background; returns the first one's base URL (`http://127.0.0.1:8080`;
/// the same port takes `https://`).
#[cfg(all(feature = "server", not(target_arch = "wasm32")))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_server_start(s: *mut OxiServer) -> *mut c_char {
    guard(std::ptr::null_mut(), || {
        let s = unsafe { server(s) }?;
        let mut r = s.running.lock().unwrap_or_else(|p| p.into_inner());
        if r.is_some() {
            bail!("the server is already running");
        }
        let running = crate::server::http::start(s.api.clone())?;
        let url = running.url();
        *r = Some(running);
        Ok(out_string(url))
    })
}

/// Stops the listener (requests in flight finish first). Returns 0, or -1.
#[cfg(all(feature = "server", not(target_arch = "wasm32")))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_server_stop(s: *mut OxiServer) -> c_int {
    guard(-1, || {
        let s = unsafe { server(s) }?;
        let running = s.running.lock().unwrap_or_else(|p| p.into_inner()).take();
        if let Some(r) = running {
            r.stop()?;
        }
        Ok(0)
    })
}

/// Blocks until the listener stops (`oxi_server_stop` from another thread, or the idle shutdown
/// of the `idle_shutdown_min` option). Returns 0 (at once when it is not running), or -1 when a
/// server thread panicked.
#[cfg(all(feature = "server", not(target_arch = "wasm32")))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_server_wait(s: *mut OxiServer) -> c_int {
    guard(-1, || {
        let s = unsafe { server(s) }?;
        loop {
            {
                let mut r = s.running.lock().unwrap_or_else(|p| p.into_inner());
                match r.as_ref() {
                    None => return Ok(0),
                    Some(run) if run.is_stopped() => {
                        r.take().unwrap().wait()?;
                        return Ok(0);
                    }
                    Some(_) => {}
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
    })
}

/// Handles one request without HTTP (`method` and `path` as in HTTP; `content_type` and
/// `authorization` may be NULL): the body, complete or streamed, goes to `on_body`, the content
/// type to `*content_type_out` when it is not NULL (free with `oxi_string_free`). Returns the
/// HTTP status (200, or an OpenAI error status with an error JSON body), or -1.
#[cfg(all(feature = "server", not(target_arch = "wasm32")))]
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn oxi_server_handle(
    s: *mut OxiServer,
    method: *const c_char,
    path: *const c_char,
    content_type: *const c_char,
    authorization: *const c_char,
    body: *const c_char,
    len: usize,
    on_body: OxiBytesFn,
    user: *mut c_void,
    content_type_out: *mut *mut c_char,
) -> c_int {
    guard(-1, || {
        let s = unsafe { server(s) }?;
        let method = unsafe { str_arg(method, "method") }?;
        let path = unsafe { str_arg(path, "path") }?;
        let ct = unsafe { opt_str_arg(content_type, "content_type") }?;
        if body.is_null() && len > 0 {
            bail!("body is NULL");
        }
        let bytes = if len == 0 {
            Vec::new()
        } else {
            unsafe { std::slice::from_raw_parts(body.cast::<u8>(), len) }.to_vec()
        };
        let mut req = crate::server::ApiRequest::new(method, path, ct, bytes);
        req.authorization = unsafe { opt_str_arg(authorization, "authorization") }?.map(str::to_string);
        let mut send = |b: &[u8]| match on_body {
            Some(cb) => (unsafe { cb(user, b.as_ptr() as *const c_char, b.len()) }) == 0,
            None => true,
        };
        let set_type = |t: String| {
            if let Some(p) = unsafe { content_type_out.as_mut() } {
                *p = out_string(t);
            }
        };
        match s.api.handle(&req) {
            crate::server::Output::Full(r) => {
                set_type(r.content_type);
                send(&r.body);
                Ok(r.status as c_int)
            }
            crate::server::Output::Stream { content_type, producer } => {
                set_type(content_type);
                producer(&mut send);
                Ok(200)
            }
        }
    })
}

/// Unloads every idle model (each loads again on its next request). Returns 0, or -1.
#[cfg(all(feature = "server", not(target_arch = "wasm32")))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_server_unload(s: *mut OxiServer) -> c_int {
    guard(-1, || {
        unsafe { server(s) }?.api.unload_all();
        Ok(0)
    })
}

/// Unloads model `id` now (it stays listed and loads again on its next request). Returns 1 if
/// it was loaded, 0 if not, -1 on error (not listed, or a request is using it).
#[cfg(all(feature = "server", not(target_arch = "wasm32")))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_server_unload_model(s: *mut OxiServer, id: *const c_char) -> c_int {
    guard(-1, || {
        let id = unsafe { str_arg(id, "id") }?;
        Ok(c_int::from(unsafe { server(s) }?.api.unload(id)?))
    })
}

/// What the server is doing, as JSON (`Api::status`, the web GUI's status page): uptime, the
/// requests in flight and recent ones, the models with their memory and device, the process's
/// and the machine's resources, the prompt caches. Free with `oxi_string_free`; NULL on error.
#[cfg(all(feature = "server", not(target_arch = "wasm32")))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_server_status(s: *mut OxiServer) -> *mut c_char {
    guard(std::ptr::null_mut(), || {
        Ok(out_string(unsafe { server(s) }?.api.status().to_string()))
    })
}

/// Cancels the request in flight `id` (`req-N`, from `oxi_server_status`) or video job
/// (`video_...`): it stops at its next token or step and frees its model; its client gets an
/// error (status 499). Returns 1, 0 when there is no such request, or -1.
#[cfg(all(feature = "server", not(target_arch = "wasm32")))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_server_cancel(s: *mut OxiServer, id: *const c_char) -> c_int {
    guard(-1, || {
        let id = unsafe { str_arg(id, "id") }?;
        Ok(c_int::from(unsafe { server(s) }?.api.cancel(id)))
    })
}

/// Removes prompt-cache snapshots: of model `model` (an id loaded since the server started), or
/// all of them when `model` is NULL. Returns the snapshots removed, or -1.
#[cfg(all(feature = "server", not(target_arch = "wasm32")))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_server_clear_prompt_cache(s: *mut OxiServer, model: *const c_char) -> i64 {
    guard(-1, || {
        let model = unsafe { opt_str_arg(model, "model") }?;
        Ok(unsafe { server(s) }?.api.clear_prompt_cache(model)?.entries as i64)
    })
}

/// Lets go of the cached experts of the models streamed from disk (model `model`, or all when
/// NULL); they are read from storage again when next needed. Returns the bytes, or -1.
#[cfg(all(feature = "server", not(target_arch = "wasm32")))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_server_free_caches(s: *mut OxiServer, model: *const c_char) -> i64 {
    guard(-1, || {
        let model = unsafe { opt_str_arg(model, "model") }?;
        Ok(unsafe { server(s) }?.api.free_caches(model)? as i64)
    })
}

/// Stops the listener if it runs and frees the server (NULL is ignored).
#[cfg(all(feature = "server", not(target_arch = "wasm32")))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxi_server_free(s: *mut OxiServer) {
    if !s.is_null() {
        guard((), || {
            let s = unsafe { Box::from_raw(s) };
            let running = s.running.lock().unwrap_or_else(|p| p.into_inner()).take();
            if let Some(r) = running {
                r.stop()?;
            }
            Ok(())
        })
    }
}
