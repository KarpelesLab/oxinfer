//! The web GUI's backend ([`super::ServerOptions::web`], `oxinfer web`): the Vue app of `web/`
//! (built into `src/server/webui/` and embedded in the binary) served at `/`, and its management
//! API under `/api/web/`, next to the unchanged OpenAI-compatible `/v1` API.
//!
//! | Endpoint | |
//! |---|---|
//! | `GET /api/web/info` | `{"oxinfer": true, "version", "auth_required", "admin", "role", ...}`; needs no key (`admin`: the server can be managed at all; `role`: of the key sent with it, if any) |
//! | `GET /api/web/status` | the machine, the memory budget, the cache's disk, the models and downloads |
//! | `GET /api/web/catalog` | the tested models ([`crate::advisor`]) with what fits this machine and what is cached, and the presets |
//! | `GET /api/web/presets` | the catalog's presets with whether their base model is downloaded and whether one is listed |
//! | `GET /api/web/cache` | the cache folders ([`crate::model_cache`]) with size, last use, kind, in use |
//! | `POST /api/web/cache/delete` | `{"name"}`: removes a cache folder (refused while in use) |
//! | `GET /api/web/disk` | free and total bytes of the cache's file system |
//! | `POST /api/web/plan` | `{"model"}`: the files a download takes, their sizes, what is missing, whether it fits |
//! | `GET/POST /api/web/downloads` | the download jobs; `{"model"}` starts one (or returns the running one) |
//! | `GET /api/web/downloads/{id}` | one job; `/events` streams it as server-sent events until it ends |
//! | `POST /api/web/downloads/{id}/cancel` | cancels it (the partial file stays, a later download resumes it) |
//! | `GET /api/web/models` | the models clients can use (`/v1/models`), with their load state |
//! | `POST /api/web/models/load` | `{"model", "id", "options"}`: adds the model and loads it in the background; `{"model"}` naming a listed model's id loads that one |
//! | `POST /api/web/models/unload` | `{"id"}`: unloads it (it stays listed and loads again on use); with `"cancel": true` its requests are cancelled first |
//! | `GET /api/web/activity` | the status page: uptime, requests in flight and recent ones, models with memory and device, process, machine and GPU, prompt caches ([`Api::status`]) |
//! | `GET /api/web/requests` | the requests in flight (running and queued) and the running video jobs |
//! | `POST /api/web/requests/{id}/cancel` | cancels one (also `DELETE /api/web/requests/{id}`): it stops at its next token or step and frees its model |
//! | `GET /api/web/prompt-cache` | the prompt caches: per directory the snapshots by model |
//! | `POST /api/web/prompt-cache/clear` | `{"model"}`, `{"fingerprint"}` or `{}` (all), optionally `"dir"`: removes snapshots |
//! | `POST /api/web/caches/free` | `{"model"}` or `{}`: releases streamed and LookAtMyQuant host expert caches |
//! | `GET /api/web/update` | this version, the latest release, whether it is newer and can be installed from here |
//! | `POST /api/web/update` | installs the latest release over this executable and restarts into it ([`allow_self_update`]) |
//! | `GET/POST /api/web/mcp` | local admins only, lists client settings or installs/removes the loopback MCP server with `{"client","action"}` |
//! | `GET /api/web/opencode` | opencode's configuration ([`crate::opencode`]): detected, its file, and per chat model whether it has an entry and whether that is up to date |
//! | `POST /api/web/opencode/add` | `{"model"}`: writes the model's entry (and the `oxinfer` provider) to opencode's configuration |
//! | `POST /api/web/opencode/remove` | `{"model"}`: removes its entry (and the provider when it has no model left) |
//! | `POST /api/web/opencode/plugin` | `{"install"}`: writes (or deletes) the plugin that reports a profile session's outcomes |
//!
//! Every endpoint but `info` needs an API key when the server takes no request without one (its
//! own `--api-key`, or stored keys on a non-loopback listener: [`super::keys`]). A user key reads
//! `status` and `models`, which the page's chat, image and other views need, and nothing else
//! here (403, `forbidden_for_user_key`). Requests that change anything
//! (POST, DELETE) must be JSON and, when the browser sends an `Origin`, come from the page's own
//! origin; on a loopback listener the `Host` must be a loopback name (against DNS rebinding).
//! Bound to a non-loopback address without an API key, the management API is read-only:
//! downloads, deletions, loads, unloads, cancels, cache clearing and updates are refused with 403
//! (`oxinfer web` warns at start). The opencode endpoints also need the request to come from this
//! machine (a loopback listener or a loopback client): they write to the server user's home.

mod mcp;
mod opencode;
mod update;

pub use update::{ASKED_RESTART_WAIT, RESTART_ENV, Restart, allow_self_update, restart_asked};
use update::{Updates, start_update, update_status};
pub(crate) use update::{busy_reason, can_self_update, published_release, update_now};
#[cfg(all(test, feature = "update"))]
pub(crate) use update::{test_busy, test_feed};

use super::keys::Access;
use super::{Api, ApiError, ApiRequest, ApiResponse, ApiResult, ModelSpec, Output};
use crate::server::registry::{Stage, detect_path};
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
#[cfg(feature = "hf")]
use std::sync::atomic::AtomicU64;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

// `ASSETS`: (path, bytes) of every file of the built GUI (build.rs).
include!(concat!(env!("OUT_DIR"), "/webui_assets.rs"));

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

/// A file of the embedded GUI: its bytes and content type.
pub fn asset(path: &str) -> Option<(&'static [u8], &'static str)> {
    let p = path.trim_start_matches('/');
    let p = if p.is_empty() { "index.html" } else { p };
    let (_, bytes) = ASSETS.iter().find(|(n, _)| *n == p)?;
    let ext = p.rsplit('.').next().unwrap_or_default();
    let ct = match ext {
        "html" => "text/html; charset=utf-8",
        "js" | "mjs" => "text/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "woff2" => "font/woff2",
        "woff" => "font/woff",
        "json" => "application/json",
        "wasm" => "application/wasm",
        _ => "application/octet-stream",
    };
    Some((bytes, ct))
}

/// This machine's name (for the page title), without a `.local` / `.localdomain` suffix.
pub(crate) fn hostname() -> Option<String> {
    #[cfg(unix)]
    let name = {
        unsafe extern "C" {
            fn gethostname(name: *mut std::ffi::c_char, len: usize) -> std::ffi::c_int;
        }
        let mut buf = [0u8; 256];
        // SAFETY: the buffer is valid for its length; the name is NUL-terminated within it (or
        // truncated, which the search for the NUL below handles).
        let r = unsafe { gethostname(buf.as_mut_ptr().cast(), buf.len() - 1) };
        (r == 0).then(|| String::from_utf8_lossy(&buf[..buf.iter().position(|&b| b == 0).unwrap_or(0)]).into_owned())
    };
    // (The static Linux binary has no libc to ask.)
    #[cfg(target_os = "fullrust")]
    let name = std::fs::read_to_string("/proc/sys/kernel/hostname")
        .ok()
        .map(|n| n.trim().to_string());
    #[cfg(not(any(unix, target_os = "fullrust")))]
    let name = std::env::var("COMPUTERNAME").ok();
    name.map(|n| n.trim_end_matches(".localdomain").trim_end_matches(".local").to_string())
        .filter(|n| !n.is_empty())
}

/// Whether the GUI is embedded in this build (it is unless `src/server/webui` was missing).
pub fn has_gui() -> bool {
    ASSETS.iter().any(|(n, _)| *n == "index.html")
}

/// One file of a download job.
#[derive(Clone, Debug)]
struct FileProg {
    name: String,
    done: u64,
    total: Option<u64>,
}

#[derive(Debug)]
struct JobState {
    /// `planning`, `downloading`, `verifying`, `done`, `error`, `cancelled`.
    status: &'static str,
    files: Vec<FileProg>,
    /// The file being fetched (1-based index of `count`).
    file: String,
    index: usize,
    count: usize,
    /// Bytes on disk when the job started (resumed files, files already whole).
    start_bytes: Option<u64>,
    /// (time, bytes done) over the last seconds, for the speed.
    samples: VecDeque<(Instant, u64)>,
    error: Option<String>,
    path: Option<String>,
    verification: Option<Value>,
    finished: Option<Instant>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
enum Operation {
    Download,
    Verify,
}

#[cfg(feature = "hf")]
enum JobResult {
    Download(PathBuf),
    Verify(crate::hf::Verification),
}

/// A background cache job. Both operations protect the folder from
/// deletion and support cancellation and progress via the same API.
struct Job {
    operation: Operation,
    id: String,
    spec: String,
    /// The cache folder it writes to.
    folder: Option<PathBuf>,
    cancel: AtomicBool,
    started: Instant,
    st: Mutex<JobState>,
}

impl Job {
    #[cfg(feature = "hf")]
    fn new(id: String, spec: &str, operation: Operation, folder: PathBuf) -> Self {
        Self {
            id,
            operation,
            spec: spec.to_string(),
            folder: Some(folder),
            cancel: AtomicBool::new(false),
            started: Instant::now(),
            st: Mutex::new(JobState {
                status: "planning",
                files: Vec::new(),
                file: String::new(),
                index: 0,
                count: 0,
                start_bytes: None,
                samples: VecDeque::new(),
                error: None,
                path: None,
                verification: None,
                finished: None,
            }),
        }
    }

    fn running(&self) -> bool {
        matches!(lock(&self.st).status, "planning" | "downloading" | "verifying")
    }

    fn to_json(&self) -> Value {
        let s = lock(&self.st);
        let done: u64 = s.files.iter().map(|f| f.done).sum();
        let known: u64 = s.files.iter().map(|f| f.total.unwrap_or(f.done)).sum();
        let listed = self.operation == Operation::Download || s.files.len() == s.count;
        let total = (listed && !s.files.is_empty() && s.files.iter().all(|f| f.total.is_some())).then_some(known);
        let speed = match (s.samples.front(), s.samples.back()) {
            (Some(a), Some(b)) if b.0 > a.0 && s.finished.is_none() => (b.1.saturating_sub(a.1)) as f64 / (b.0 - a.0).as_secs_f64(),
            _ => 0.0,
        };
        let eta = match total {
            Some(t) if speed > 1.0 && t > done => Some(((t - done) as f64 / speed).round()),
            _ => None,
        };
        let elapsed = s.finished.unwrap_or_else(Instant::now).duration_since(self.started).as_secs_f64();
        json!({
            "id": self.id,
            "model": self.spec,
            "operation": self.operation,
            "verification": s.verification,
            "status": s.status,
            "file": s.file,
            "index": s.index,
            "count": s.count,
            "done": done,
            "total": total,
            "known": known,
            "downloaded": if self.operation == Operation::Verify {0} else {done.saturating_sub(s.start_bytes.unwrap_or(done))},
            "speed": speed.round(),
            "eta": eta,
            "elapsed": (elapsed * 10.0).round() / 10.0,
            "error": s.error,
            "path": s.path,
            "files": s.files.iter().map(|f| json!({"name": f.name, "done": f.done, "total": f.total})).collect::<Vec<_>>(),
        })
    }

    /// A progress report of the fetch.
    #[cfg(feature = "hf")]
    fn progress(&self, p: &crate::hf::Progress) -> bool {
        let mut s = lock(&self.st);
        s.status = if self.operation == Operation::Verify {
            "verifying"
        } else {
            "downloading"
        };
        if p.index > 0 {
            s.file = p.file.to_string();
            s.index = p.index;
            s.count = p.count;
        }
        match s.files.iter_mut().find(|f| f.name == p.file) {
            Some(f) => {
                f.done = p.done;
                if p.total.is_some() {
                    f.total = p.total;
                }
            }
            // A file the plan did not know (a component another loader fetches): counted from now.
            None if p.index > 0 => s.files.push(FileProg {
                name: p.file.to_string(),
                done: p.done,
                total: p.total,
            }),
            None => {}
        }
        let done: u64 = s.files.iter().map(|f| f.done).sum();
        if s.start_bytes.is_none() {
            s.start_bytes = Some(done);
        }
        let now = Instant::now();
        if s.samples
            .back()
            .is_none_or(|(t, _)| now.duration_since(*t) >= Duration::from_millis(200))
        {
            s.samples.push_back((now, done));
        }
        while s.samples.len() > 2
            && s.samples
                .front()
                .is_some_and(|(t, _)| now.duration_since(*t) > Duration::from_secs(6))
        {
            s.samples.pop_front();
        }
        !self.cancel.load(Ordering::Relaxed)
    }

    #[cfg(feature = "hf")]
    fn finish(&self, r: anyhow::Result<JobResult>) {
        let mut s = lock(&self.st);
        s.finished = Some(Instant::now());
        match r {
            Ok(JobResult::Verify(v)) => {
                use crate::hf::Checked;
                s.status = "done";
                // Limit the file list carried in cluster status. A completed
                // check can report mismatches, missing files or no hub hash.
                let problems = v
                    .files
                    .iter()
                    .filter(|f| matches!(f.state, Checked::Wrong | Checked::Missing | Checked::NoHash))
                    .take(8)
                    .map(|f| json!({"name":f.name, "note":f.note}))
                    .collect::<Vec<_>>();
                s.verification = Some(json!({
                    "checked": v.count(Checked::Ok),
                    "recorded": v.count(Checked::Recorded),
                    "wrong": v.count(Checked::Wrong),
                    "missing": v.count(Checked::Missing),
                    "no_hash": v.count(Checked::NoHash),
                    "problems": problems,
                }));
            }
            Ok(JobResult::Download(p)) => {
                s.status = "done";
                s.path = Some(p.display().to_string());
                for f in &mut s.files {
                    if let Some(t) = f.total {
                        f.done = t;
                    }
                }
                // What the hub gave this download, for the cluster's placement.
                let done: u64 = s.files.iter().map(|f| f.done).sum();
                let fetched = done.saturating_sub(s.start_bytes.unwrap_or(done));
                super::cluster::place::note_download(fetched, self.started.elapsed().as_secs_f64());
            }
            Err(_) if self.cancel.load(Ordering::Relaxed) => s.status = "cancelled",
            Err(e) => {
                s.status = "error";
                s.error = Some(format!("{e:#}"));
            }
        }
    }
}

/// A model load started from the GUI ([`WebState::start_load`]).
struct LoadJob {
    id: String,
    cancel: AtomicBool,
    started: Instant,
    /// `queued`, `waiting`, `downloading`, `loading`, `ready`, `error`, `cancelled`, and the
    /// stage's details.
    st: Mutex<Value>,
}

/// The downloads and the loads started by hand ([`download_here`], [`load_here`]): from the web
/// GUI, or for another member of the cluster ([`super::cluster::models`]), which is why a
/// server without the GUI has it too.
#[derive(Default)]
pub(crate) struct Work {
    jobs: Mutex<Vec<Arc<Job>>>,
    loads: Mutex<Vec<Arc<LoadJob>>>,
    #[cfg(feature = "hf")]
    next: AtomicU64,
}

impl Work {
    /// A download or a model load started by hand is running.
    pub(crate) fn active(&self) -> bool {
        lock(&self.jobs).iter().any(|j| j.running())
            || lock(&self.loads).iter().any(|l| {
                matches!(
                    lock(&l.st)["state"].as_str(),
                    Some("queued" | "waiting" | "downloading" | "loading")
                )
            })
    }

    #[cfg(feature = "hf")]
    fn new_id(&self, prefix: &str) -> String {
        format!("{prefix}{}", self.next.fetch_add(1, Ordering::Relaxed) + 1)
    }

    /// A download job is writing to `folder`.
    fn downloading(&self, folder: &Path) -> bool {
        let real = std::fs::canonicalize(folder).unwrap_or_else(|_| folder.to_path_buf());
        lock(&self.jobs).iter().any(|j| {
            j.running()
                && j.folder
                    .as_ref()
                    .is_some_and(|f| std::fs::canonicalize(f).unwrap_or_else(|_| f.clone()) == real)
        })
    }
}

/// The web GUI's state in [`Api`].
pub(crate) struct WebState {
    loopback: bool,
    platform: OnceLock<crate::platform::Platform>,
    /// The CPU kernel rates of the catalog's speed estimates, once measured (in the background).
    rates: Mutex<Option<[f64; 7]>>,
    calibrating: AtomicBool,
    /// The release check of `GET /api/web/update` ([`super::ServerOptions::update_check`]).
    updates: Updates,
}

impl WebState {
    pub fn new(opts: &super::ServerOptions) -> Self {
        let loopback = opts.loopback_only();
        WebState {
            loopback,
            platform: OnceLock::new(),
            rates: Mutex::new(None),
            calibrating: AtomicBool::new(false),
            updates: Updates::new(opts),
        }
    }

    pub(super) fn platform(&self) -> &crate::platform::Platform {
        self.platform.get_or_init(crate::platform::detect)
    }
}

fn json_ok(v: Value) -> ApiResult<Output> {
    Ok(Output::Full(ApiResponse::json(200, &v)))
}

fn body(req: &ApiRequest) -> ApiResult<Value> {
    if req.body.is_empty() {
        return Ok(json!({}));
    }
    super::json_body(req)
}

fn str_field<'a>(v: &'a Value, keys: &[&str]) -> Option<&'a str> {
    keys.iter()
        .find_map(|k| v.get(*k).and_then(Value::as_str))
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

/// The host part of a `Host` header or of an origin's authority (`[::1]:8080` gives `::1`).
pub(crate) fn host_name(authority: &str) -> &str {
    let a = authority.trim();
    if let Some(rest) = a.strip_prefix('[') {
        return rest.split(']').next().unwrap_or_default();
    }
    a.rsplit_once(':')
        .filter(|(_, p)| p.bytes().all(|b| b.is_ascii_digit()))
        .map_or(a, |(h, _)| h)
}

pub(crate) fn loopback_name(host: &str) -> bool {
    let h = host.to_ascii_lowercase();
    h == "localhost" || h.ends_with(".localhost") || h.parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

/// Serves the GUI's files and the management API; None for every other request (`/v1`).
pub(crate) fn route(api: &Arc<Api>, w: &WebState, req: &ApiRequest) -> Option<ApiResult<Output>> {
    let path = req.path.as_str();
    let get = req.method.eq_ignore_ascii_case("GET") || req.method.eq_ignore_ascii_case("HEAD");
    if let Some(rest) = path.strip_prefix("/api/web/").or(if path == "/api/web" { Some("") } else { None }) {
        return Some(management(api, w, req, rest.trim_end_matches('/')));
    }
    if get && !path.starts_with("/v1/") && path != "/health" {
        let p = if path == "/" || path.is_empty() { "/index.html" } else { path };
        if let Some((bytes, ct)) = asset(p) {
            return Some(Ok(Output::Full(ApiResponse {
                status: 200,
                content_type: ct.to_string(),
                body: bytes.to_vec(),
            })));
        }
        if p == "/index.html" {
            let msg = "this build has no web GUI (src/server/webui was empty when it was built; run `npm run build:native` in web/)";
            return Some(Err(ApiError::new(404, msg)));
        }
    }
    None
}

fn management(api: &Arc<Api>, w: &WebState, req: &ApiRequest, rest: &str) -> ApiResult<Output> {
    let get = req.method.eq_ignore_ascii_case("GET") || req.method.eq_ignore_ascii_case("HEAD");
    let post = req.method.eq_ignore_ascii_case("POST");
    let delete = req.method.eq_ignore_ascii_case("DELETE");
    // DNS rebinding: a page of another site whose name resolves to 127.0.0.1 sends its own Host.
    if w.loopback
        && api.opts.local_admin
        && let Some(h) = &req.host
        && !loopback_name(host_name(h))
    {
        return Err(ApiError::new(
            403,
            format!("Host {h:?} is not a loopback name; open the GUI at http://localhost or 127.0.0.1"),
        ));
    }
    if rest == "info" && get {
        // (With the key the page has, if any: what it may show.)
        let access = api.access(req).ok();
        return json_ok(json!({
            "oxinfer": true,
            "native": true,
            "version": env!("CARGO_PKG_VERSION"),
            "auth_required": api.key_needed_by(req),
            "admin": api.admin_for(req),
            "role": role_of(access),
            "api_base": "/v1",
            "hostname": hostname(),
            "features": {"hf": cfg!(feature = "hf"), "media": cfg!(feature = "media"), "files": access.is_some() && super::files::available(api,req), "world":cfg!(feature="media"), "file_max_bytes":super::files::upload_limit(api)},
        }));
    }
    let access = api.access(req)?;
    // A user key: what the page's views of the models need, and nothing else.
    if access == Access::User {
        return match rest {
            "status" if get => json_ok(status_user(api, w, req)),
            "models" if get => json_ok(models_user(api, req)),
            _ => Err(super::keys::forbidden(&format!("{} {}", req.method, req.path))),
        };
    }
    if post || delete {
        // Cross-site requests: a form or a text/plain fetch cannot set a JSON content type
        // without a CORS preflight, which is not answered; an Origin must be the page's own.
        let json_ct = req.content_type.as_deref().is_some_and(|c| c.starts_with("application/json"));
        if !json_ct && !req.body.is_empty() {
            return Err(ApiError::new(
                415,
                "the management API takes JSON bodies (Content-Type: application/json)",
            ));
        }
        if !json_ct && req.origin.is_some() {
            return Err(ApiError::new(415, "the management API needs Content-Type: application/json"));
        }
        if let Some(origin) = &req.origin {
            let authority = origin.split_once("://").map(|(_, a)| a).unwrap_or(origin.as_str());
            let same = req.host.as_deref().is_some_and(|h| h.eq_ignore_ascii_case(authority));
            if !same {
                return Err(ApiError::new(403, format!("cross-origin request from {origin} refused")));
            }
        }
        if !api.admin_for(req) {
            return Err(ApiError::new(403, format!("the management API is read-only: {}", api.read_only_why(req))).code("read_only"));
        }
    }
    let cache_dir = api.models.cache_dir();
    let segs: Vec<&str> = rest.split('/').collect();
    match (segs.as_slice(), get, post, delete) {
        (["status"], true, _, _) => {
            // (What this request may do: a request of this machine's own manages a server that
            // is read-only to the network.)
            let mut v = status(api, w);
            v["admin"] = json!(api.admin_for(req));
            v["role"] = json!(api.admin_for(req).then_some("admin"));
            v["auth_required"] = json!(api.key_needed_by(req));
            v["job_callbacks"] = api.callbacks.policy();
            v["profiles_enabled"] = json!(api.admin_for(req) && api.admin() && api.opts.learn_dir.is_some());
            v["media_jobs"] = super::files::jobs::limits(api, req);
            v["response_storage"] = json!(super::openai::responses::store::available(api, req));
            json_ok(v)
        }
        (["catalog"], true, _, _) => json_ok(catalog(api, w)),
        (["presets"], true, _, _) => json_ok(json!({"data": presets(api, &mut CatalogFiles::default())})),
        (["disk"], true, _, _) => {
            let d = crate::model_cache::disk_space(cache_dir);
            json_ok(
                json!({"path": crate::model_cache::root(cache_dir).display().to_string(), "free": d.map(|d| d.0), "total": d.map(|d| d.1)}),
            )
        }
        (["cache"], true, _, _) => json_ok(cache(api)?),
        (["cache", "delete"], _, true, _) => {
            let b = body(req)?;
            let name = str_field(&b, &["name", "model"]).ok_or_else(|| ApiError::bad("cache/delete: no \"name\"").param("name"))?;
            delete_entry(api, name)
        }
        (["cache", name], _, _, true) => delete_entry(api, name),
        (["plan"], _, true, _) => plan(api, &body(req)?),
        #[cfg(feature = "hf")]
        (["ggufs"], _, true, _) => {
            let (repo, variants) = gguf_variants(api, &body(req)?)?;
            json_ok(json!({"repo": repo, "models": variants}))
        }
        (["cache", "verify"], _, true, _) => json_ok(verify_here(api, &body(req)?)?),
        (["downloads"], true, _, _) => {
            let jobs: Vec<Value> = lock(&api.work.jobs).iter().map(|j| j.to_json()).collect();
            json_ok(json!({"data": jobs}))
        }
        (["downloads"], _, true, _) => json_ok(download_here(api, &body(req)?)?),
        (["downloads", id], true, _, _) => json_ok(find_job(api, id)?.to_json()),
        (["downloads", id, "events"], true, _, _) => {
            let j = find_job(api, id)?;
            Ok(Output::Stream {
                content_type: "text/event-stream".into(),
                producer: Box::new(move |sink| {
                    loop {
                        let running = j.running();
                        let v = j.to_json();
                        if !sink(format!("data: {v}\n\n").as_bytes()) || !running {
                            return;
                        }
                        std::thread::sleep(Duration::from_millis(500));
                    }
                }),
            })
        }
        (["downloads", id, "cancel"], _, true, _) | (["downloads", id], _, _, true) => json_ok(cancel_download_here(api, id)?),
        (["update"], true, _, _) => json_ok(update_status(api, w)),
        (["update"], _, true, _) => start_update(api, w),
        (["mcp"], true, _, _) | (["mcp"], _, true, _) => mcp::route(api, req, access, post),
        (["opencode"], true, _, _) => json_ok(opencode::status(api, w, req)),
        (["opencode", "add"], _, true, _) => opencode::change(api, w, req, &body(req)?, true),
        (["opencode", "remove"], _, true, _) => opencode::change(api, w, req, &body(req)?, false),
        (["opencode", "plugin"], _, true, _) => opencode::plugin(api, w, req, &body(req)?),
        (["models"], true, _, _) => json_ok(models(api)),
        (["activity"], true, _, _) => json_ok(api.status()),
        (["requests"], true, _, _) => {
            let data: Vec<Value> = api.requests().iter().map(super::RequestInfo::to_json).collect();
            json_ok(json!({"data": data, "videos": api.videos.running()}))
        }
        (["requests", id, "cancel"], _, true, _) | (["requests", id], _, _, true) => {
            if !api.cancel(id) {
                return Err(ApiError::new(404, format!("no request {id:?} in flight")).code("request_not_found"));
            }
            if api.opts.log {
                eprintln!("[cancelled {id}]");
            }
            json_ok(json!({"id": id, "cancelled": true}))
        }
        (["prompt-cache"], true, _, _) => json_ok(super::status::prompt_cache_json(api, &api.models.status())),
        (["prompt-cache", "clear"], _, true, _) => {
            let b = body(req)?;
            let r = super::status::clear_prompt_cache(
                api,
                str_field(&b, &["model", "id"]),
                str_field(&b, &["fingerprint"]),
                str_field(&b, &["dir"]),
            )?;
            json_ok(json!({"removed": r.entries, "bytes": r.bytes}))
        }
        (["caches", "free"], _, true, _) => {
            let b = body(req)?;
            let freed = super::status::free_caches(api, str_field(&b, &["model", "id"]))?;
            json_ok(json!({"freed": freed}))
        }
        (["models", "load"], _, true, _) => json_ok(load_here(api, &body(req)?)?),
        (["models", "unload"], _, true, _) => json_ok(unload_here(api, &body(req)?)?),
        _ => Err(ApiError::new(404, format!("unknown endpoint {} {}", req.method, req.path))),
    }
}

/// `POST /api/web/models/unload` (and a member's, over a cluster link): unloads a model of this
/// server, or cancels its load.
pub(crate) fn unload_here(api: &Api, b: &Value) -> ApiResult<Value> {
    let id = str_field(b, &["id", "model"]).ok_or_else(|| ApiError::bad("models/unload: no \"id\"").param("id"))?;
    // A load in progress is cancelled where it reports (downloads, waits); a model being
    // read into memory is unloaded once it is in.
    let loading = lock(&api.work.loads).iter().rev().find(|l| l.id == id).cloned().filter(|l| {
        matches!(
            lock(&l.st)["state"].as_str(),
            Some("queued" | "waiting" | "downloading" | "loading")
        )
    });
    if let Some(l) = loading {
        l.cancel.store(true, Ordering::Relaxed);
        return Ok(json!({"id": id, "unloaded": false, "cancelling": true}));
    }
    // In use: its requests cancelled, unloaded once they have stopped.
    if b.get("cancel").and_then(Value::as_bool) == Some(true) {
        let n = api.activity.cancel_model(id);
        let was = api.models.unload_waiting(id, Duration::from_secs(10))?;
        return Ok(json!({"id": id, "unloaded": was, "cancelled": n}));
    }
    let was = api.models.unload(id)?;
    Ok(json!({"id": id, "unloaded": was}))
}

/// `POST /api/web/downloads` (and a member's): starts the download of `model` to this server's
/// cache, or returns the one that runs.
pub(crate) fn download_here(api: &Api, b: &Value) -> ApiResult<Value> {
    let spec = str_field(b, &["model", "spec"]).ok_or_else(|| ApiError::bad("downloads: no \"model\"").param("model"))?;
    // A preset (`kromoss-dmd2`) downloads its base model; its LoRAs come with the load.
    Ok(start_job(api, base_of(spec), Operation::Download)?.to_json())
}

/// Check files already on this member. Fetching replacements stays an
/// explicit CLI action. Presets use the same base as the download plan.
pub(super) fn verify_here(api: &Api, b: &Value) -> ApiResult<Value> {
    let spec = str_field(b, &["model", "spec"]).ok_or_else(|| ApiError::bad("verification needs a model").param("model"))?;
    Ok(start_job(api, base_of(spec), Operation::Verify)?.to_json())
}

/// Cancels download job `id` of this server (the partial file stays).
pub(crate) fn cancel_download_here(api: &Api, id: &str) -> ApiResult<Value> {
    let j = find_job(api, id)?;
    j.cancel.store(true, Ordering::Relaxed);
    Ok(j.to_json())
}

/// The download jobs of this server that run or ended in the last ten minutes, without their
/// file lists: what the other members of a cluster are told.
/// Whether a download runs, or a load asked by hand is queued or under way.
pub(crate) fn work_running(api: &Api) -> bool {
    lock(&api.work.jobs).iter().any(|j| j.running())
        || lock(&api.work.loads).iter().any(|l| {
            matches!(
                lock(&l.st)["state"].as_str(),
                Some("queued" | "waiting" | "downloading" | "loading")
            )
        })
}

pub(crate) fn downloads_brief(api: &Api) -> Vec<Value> {
    lock(&api.work.jobs)
        .iter()
        .filter(|j| lock(&j.st).finished.is_none_or(|t| t.elapsed() < Duration::from_secs(600)))
        .map(|j| {
            let mut v = j.to_json();
            if let Some(o) = v.as_object_mut() {
                o.remove("files");
                o.remove("path");
            }
            v
        })
        .collect()
}

fn find_job(api: &Api, id: &str) -> ApiResult<Arc<Job>> {
    lock(&api.work.jobs)
        .iter()
        .find(|j| j.id == id)
        .cloned()
        .ok_or_else(|| ApiError::new(404, format!("no download {id:?}")))
}

/// The kind of what is in a cache folder, as the server would detect it.
pub(crate) fn cache_kind(e: &crate::model_cache::Entry) -> Option<&'static str> {
    cache_detection(e).map(|(kind, _, _)| kind.as_str())
}

/// Include the pipeline in the same probe so cached models can advertise image operations.
pub(super) fn cache_detection(
    e: &crate::model_cache::Entry,
) -> Option<(super::Kind, Option<super::registry::ImageKind>, std::path::PathBuf)> {
    if !e.usable {
        return None;
    }
    let path = match e.ggufs.first() {
        Some(g) if !e.path.join("config.json").is_file() && !e.path.join("model_index.json").is_file() => e.path.join(g),
        _ => e.path.clone(),
    };
    let (kind, image) = detect_path(&path, e.repo.as_deref().unwrap_or(&e.name));
    Some((kind, image, path))
}

fn cache(api: &Api) -> ApiResult<Value> {
    let cache_dir = api.models.cache_dir();
    let entries = crate::model_cache::list(cache_dir)?;
    let mut v = crate::model_cache::entries_json(cache_dir, &entries);
    let catalog: Vec<&str> = crate::advisor::CATALOG.iter().map(|m| m.repo).collect();
    if let Some(list) = v["entries"].as_array_mut() {
        for (j, e) in list.iter_mut().zip(&entries) {
            let in_catalog: Vec<&&str> = catalog
                .iter()
                .filter(|c| e.repo.as_deref().is_some_and(|r| c.split(':').next() == Some(r)))
                .collect();
            j["catalog"] = json!(in_catalog);
            j["audio_out"] = Value::Null;
            if super::capabilities::describe_cache(j, e).is_none() {
                j["kind"] = Value::Null;
            }
            j["loaded"] = json!(api.models.uses_folder(&e.path));
            j["downloading"] = json!(api.work.downloading(&e.path));
        }
    }
    Ok(v)
}

fn delete_entry(api: &Api, name: &str) -> ApiResult<Output> {
    let cache_dir = api.models.cache_dir();
    let path = crate::model_cache::locate(name, cache_dir).map_err(|e| {
        let msg = format!("{e:#}");
        ApiError::new(if msg.contains("not in the cache") { 404 } else { 400 }, msg).param("name")
    })?;
    if api.models.uses_folder(&path) {
        return Err(ApiError::new(409, format!("{name} is loaded or in use: unload it first")).code("in_use"));
    }
    if api.work.downloading(&path) {
        return Err(ApiError::new(409, format!("{name} is being downloaded: cancel the download first")).code("in_use"));
    }
    let freed = crate::model_cache::remove(name, cache_dir).map_err(ApiError::internal)?;
    api.cluster.disk_changed();
    if api.opts.log {
        eprintln!("[removed {} from the cache ({:.2} GB)]", path.display(), freed as f64 / 1e9);
    }
    json_ok(json!({"name": name, "removed": true, "freed": freed}))
}

/// The model a spec downloads: a preset's base model, else the spec itself.
pub(crate) fn base_of(spec: &str) -> &str {
    match crate::advisor::preset(spec) {
        Some(p) if !Path::new(spec).exists() => p.base,
        _ => spec,
    }
}

// One lookup per repository across all its quants and presets in a
// request. Do not walk unrelated cache entries, or retain stale sizes
// across requests while a download may be running.
#[derive(Default)]
struct CatalogFiles(std::collections::HashMap<String, Option<crate::model_cache::Entry>>);
impl CatalogFiles {
    fn get(&mut self, root: &Path, repo: &str) -> Option<&crate::model_cache::Entry> {
        self.0
            .entry(repo.to_owned())
            .or_insert_with(|| {
                let dir = root.join(crate::model_cache::folder_name(repo).ok()?);
                if !dir.is_dir() {
                    return None;
                }
                crate::model_cache::entry_at(&dir).ok().filter(|e| e.repo.as_deref() == Some(repo))
            })
            .as_ref()
    }
}

/// The catalog's presets ([`crate::advisor::PRESETS`]) with whether their base model is
/// downloaded and whether one is listed under the preset's id.
fn presets(api: &Api, files: &mut CatalogFiles) -> Value {
    let root = crate::model_cache::root(api.models.cache_dir());
    let listed: Vec<String> = api.models.status().into_iter().map(|s| s.spec.id).collect();
    let mut v = crate::advisor::presets_json();
    if let Some(list) = v.as_array_mut() {
        #[cfg(not(feature = "media"))]
        list.retain(|p| p["pipeline"] != crate::longcat_avatar::PIPELINE);
        for p in list {
            let base = p["base"].as_str().unwrap_or_default();
            p["base_cached"] = if base == crate::longcat_avatar::AVATAR_REPO {
                json!(crate::longcat_avatar::cached(base, None, p["id"] == "longcat-avatar-int8", Some(&root)).is_some())
            } else {
                json!(files.get(&root, base).is_some_and(|e| e.usable))
            };
            p["listed"] = json!(listed.iter().any(|id| p["id"] == id.as_str()));
        }
    }
    v
}

/// One listing of the repository, with weight sizes and local cache state.
/// Sidecars depend on load options. Use the normal planner after selection.
#[cfg(feature = "hf")]
pub(super) fn gguf_variants(api: &Api, b: &Value) -> ApiResult<(String, Vec<crate::hf::GgufVariant>)> {
    let body = listed_body(api, b);
    let spec = str_field(&body, &["model", "spec"]).ok_or_else(|| ApiError::bad("expected a hub model").param("model"))?;
    if Path::new(spec).exists() {
        return Err(ApiError::bad("GGUF variants require a hub repository").param("model"));
    }
    let repo = spec.split_once(':').map_or(spec, |(repo, _)| repo);
    let variants = crate::hf::gguf_variants(repo, api.models.cache_dir()).map_err(|e| ApiError::bad(format!("{e:#}")).param("model"))?;
    Ok((repo.to_owned(), variants))
}

pub(super) fn plan(api: &Api, b: &Value) -> ApiResult<Output> {
    let spec = str_field(b, &["model", "spec"]).ok_or_else(|| ApiError::bad("plan: no \"model\"").param("model"))?;
    let shown = spec;
    let spec = base_of(spec);
    let cache_dir = api.models.cache_dir();
    let disk = crate::model_cache::disk_space(cache_dir);
    if Path::new(spec).exists() {
        return json_ok(
            json!({"model": spec, "local": true, "total": 0, "missing": 0, "free": disk.map(|d| d.0), "fits": true, "files": []}),
        );
    }
    #[cfg(feature = "hf")]
    {
        use crate::hf::SetupPlan;
        let result = if b["offer_ggufs"] == true {
            crate::hf::setup_plan(spec, cache_dir)
        } else {
            crate::hf::plan(spec, cache_dir).map(SetupPlan::Ready)
        };
        let p = match result.map_err(|e| ApiError::bad(format!("{e:#}")).param("model"))? {
            SetupPlan::Ready(p) => p,
            SetupPlan::Choose(rows) => return json_ok(json!({"model": shown, "ggufs": rows})),
        };
        let mut v = p.to_json();
        v["model"] = json!(shown);
        v["base"] = json!(spec);
        v["local"] = json!(false);
        v["free"] = json!(disk.map(|d| d.0));
        v["fits"] = json!(disk.is_none_or(|d| d.0 >= p.missing()));
        json_ok(v)
    }
    #[cfg(not(feature = "hf"))]
    Err(ApiError::bad(format!(
        "{shown}: not a local path, and this build cannot fetch models (the `hf` feature)"
    )))
}

fn start_job(api: &Api, spec: &str, operation: Operation) -> ApiResult<Arc<Job>> {
    if Path::new(spec).exists() {
        return Err(ApiError::bad(format!("{spec} is a local path. Cache jobs require a hub model.")).param("model"));
    }
    #[cfg(not(feature = "hf"))]
    {
        let _ = (api, operation);
        Err(ApiError::bad("this build cannot fetch or verify models (the `hf` feature)"))
    }
    #[cfg(feature = "hf")]
    {
        // (One file of a repository goes to the repository's folder.)
        let repo = crate::model_cache::file_spec(spec).map(|(repo, _)| repo);
        let folder_name =
            crate::model_cache::folder_name(repo.as_deref().unwrap_or(spec)).map_err(|e| ApiError::bad(format!("{e:#}")).param("model"))?;
        let cache_dir = api.models.cache_dir().map(Path::to_path_buf);
        let cluster = api.cluster.clone();
        let id = api.work.new_id(if operation == Operation::Verify { "verify-" } else { "dl-" });
        let folder = crate::model_cache::root(cache_dir.as_deref()).join(folder_name);
        let job = Arc::new(Job::new(id, spec, operation, folder));
        {
            let mut jobs = lock(&api.work.jobs);
            // Test and register under the same lock so two concurrent requests
            // for this file cannot both start a worker.
            if let Some(j) = jobs.iter().find(|j| j.spec == spec && j.running()) {
                if j.operation == operation {
                    return Ok(j.clone());
                }
                return Err(ApiError::new(409, format!("{spec} already has a running cache job")).code("cache_busy"));
            }
            // Finished jobs are kept for the GUI, the last 50.
            if jobs.len() >= 50
                && let Some(i) = jobs.iter().position(|j| !j.running())
            {
                jobs.remove(i);
            }
            jobs.push(job.clone());
        }
        let j = job.clone();
        let log = api.opts.log;
        let spawn = std::thread::Builder::new()
            .name(
                if operation == Operation::Verify {
                    "oxinfer-verify"
                } else {
                    "oxinfer-download"
                }
                .into(),
            )
            .spawn(move || {
                if log {
                    eprintln!("[cache {}: {}]", j.id, j.spec);
                }
                // Verification already lists the files. It reports progress
                // for all files, including ones with existing records.
                if operation == Operation::Download
                    && let Ok(p) = crate::hf::plan(&j.spec, cache_dir.as_deref())
                {
                    let mut s = lock(&j.st);
                    s.count = p.files.len();
                    s.files = p
                        .files
                        .iter()
                        .map(|f| FileProg {
                            name: f.name.clone(),
                            done: f.have,
                            total: f.size,
                        })
                        .collect();
                    s.start_bytes = Some(p.files.iter().map(|f| f.have).sum());
                }
                let r = if j.cancel.load(Ordering::Relaxed) {
                    Err(anyhow::anyhow!("download cancelled"))
                } else {
                    let mut hook = |p: &crate::hf::Progress| j.progress(p);
                    crate::hf::with_progress(&mut hook, || match operation {
                        Operation::Download => crate::engine::resolve_model(&j.spec, cache_dir.as_deref()).map(JobResult::Download),
                        Operation::Verify => crate::hf::verify(&j.spec, cache_dir.as_deref(), false).map(JobResult::Verify),
                    })
                };
                if log {
                    match &r {
                        Ok(JobResult::Download(p)) => eprintln!("[download {}: done, {}]", j.id, p.display()),
                        Ok(JobResult::Verify(v)) => eprintln!("[verify {}: done, {} files]", j.id, v.files.len()),
                        Err(e) => eprintln!("[cache {}: {e:#}]", j.id),
                    }
                }
                j.finish(r);
                if operation == Operation::Download {
                    cluster.disk_changed();
                }
            });
        if let Err(e) = spawn {
            job.finish(Err(anyhow::anyhow!("starting cache worker: {e}")));
            return Err(ApiError::internal(e.into()));
        }
        Ok(job)
    }
}

/// `options` of a load: an object of values, `KEY=VALUE,...`, or a list of `KEY=VALUE` (what
/// `GET /api/web/models` gives, in the model's order).
fn load_options(v: Option<&Value>) -> ApiResult<Vec<(String, String)>> {
    let bad = |m: String| ApiError::bad(m).param("options");
    Ok(match v {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::String(s)) => s
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|kv| {
                kv.split_once('=')
                    .map(|(k, v)| (k.trim().to_string(), v.trim().to_string()))
                    .ok_or_else(|| bad(format!("option {kv:?} is not KEY=VALUE")))
            })
            .collect::<ApiResult<_>>()?,
        Some(Value::Object(o)) => o
            .iter()
            .filter(|(_, v)| !v.is_null() && v.as_str() != Some(""))
            .map(|(k, v)| {
                let v = match v {
                    Value::String(s) => s.clone(),
                    Value::Bool(b) => (if *b { "1" } else { "0" }).to_string(),
                    other => other.to_string(),
                };
                (k.clone(), v)
            })
            .collect(),
        Some(Value::Array(a)) => a
            .iter()
            .map(|kv| {
                kv.as_str()
                    .and_then(|kv| kv.split_once('='))
                    .map(|(k, v)| (k.trim().to_string(), v.trim().to_string()))
                    .ok_or_else(|| bad(format!("option {kv} is not \"KEY=VALUE\"")))
            })
            .collect::<ApiResult<_>>()?,
        Some(_) => return Err(bad("options: expected an object, a list of KEY=VALUE or KEY=VALUE,...".into())),
    })
}

/// The model a load names: `{"model", "id", "options"}`.
pub(crate) fn load_spec(b: &Value) -> ApiResult<ModelSpec> {
    let source = str_field(b, &["model", "spec", "source"]).ok_or_else(|| ApiError::bad("models/load: no \"model\"").param("model"))?;
    let mut spec = ModelSpec::new(source).map_err(|e| ApiError::bad(format!("{e:#}")))?;
    if let Some(id) = str_field(b, &["id"]) {
        spec.id = id.to_string();
    } else if Path::new(source).is_absolute() {
        // A path: the folder or file name is a friendlier id.
        let p = Path::new(source);
        let name = p
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| source.to_string());
        spec.id = name;
    }
    spec.options = load_options(b.get("options"))?;
    spec.check().map_err(|e| ApiError::bad(format!("{e:#}")).param("options"))?;
    Ok(spec)
}

/// A load's body with a listed model's id as its `"model"` (and no `"id"`) made that model's:
/// its source, its id and, when the body sets none, its options. `{"model": "ds"}` for a model
/// listed as `ds=org/name:QUANT` so loads that model; read as a source, `ds` would replace the
/// listed entry by a repository of that name, which the load then looks for on the hub. A path
/// that exists is a source whatever is listed under its name.
pub(crate) fn listed_body(api: &Api, b: &Value) -> Value {
    let named = str_field(b, &["model", "spec", "source"]);
    let Some(name) = named.filter(|n| str_field(b, &["id"]).is_none() && !Path::new(n).exists()) else {
        return b.clone();
    };
    let Some(spec) = api.models.status().into_iter().map(|s| s.spec).find(|s| s.id == name) else {
        return b.clone();
    };
    let mut out = b.clone();
    if let Some(o) = out.as_object_mut() {
        o.remove("spec");
        o.remove("source");
        o.insert("model".into(), json!(spec.source));
        o.insert("id".into(), json!(spec.id));
        if o.get("options").is_none_or(Value::is_null) {
            // (As a list: the model's order, which an object would not keep.)
            o.insert(
                "options".into(),
                spec.options.iter().map(|(k, v)| json!(format!("{k}={v}"))).collect(),
            );
        }
    }
    out
}

/// `POST /api/web/models/load` (and a member's, over a cluster link): lists the model on this
/// server and loads it in the background. The answer's state is `queued` until the load's
/// thread runs (at once), then `loading` while the model's files are looked for and read
/// (`waiting` while a request holds the model, `downloading` with the file and its bytes).
pub(crate) fn load_here(api: &Arc<Api>, b: &Value) -> ApiResult<Value> {
    let b = &listed_body(api, b);
    let spec = load_spec(b)?;
    let id = spec.id.clone();
    api.models.add(spec)?;
    let already = api.models.status().into_iter().any(|s| s.spec.id == id && s.loaded);
    let job = Arc::new(LoadJob {
        id: id.clone(),
        cancel: AtomicBool::new(false),
        started: Instant::now(),
        st: Mutex::new(json!({"state": if already { "ready" } else { "queued" }})),
    });
    {
        let mut loads = lock(&api.work.loads);
        loads.retain(|l| l.id != id);
        loads.push(job.clone());
    }
    if !already {
        let api2 = api.clone();
        let j = job.clone();
        std::thread::Builder::new()
            .name("oxinfer-load".into())
            .spawn(move || {
                let mut last = Instant::now() - Duration::from_secs(1);
                let mut on = |s: &Stage| {
                    let v = match s {
                        Stage::Waiting => json!({"state": "waiting"}),
                        Stage::Loading => json!({"state": "loading"}),
                        Stage::Downloading {
                            file,
                            index,
                            count,
                            done,
                            total,
                        } => {
                            // At most five updates a second.
                            if last.elapsed() < Duration::from_millis(200) && total.is_none_or(|t| *done < t) {
                                return !j.cancel.load(Ordering::Relaxed);
                            }
                            last = Instant::now();
                            json!({"state": "downloading", "file": file, "index": index, "count": count, "done": done, "total": total})
                        }
                        Stage::Prompt { .. } => return true,
                    };
                    *lock(&j.st) = v;
                    !j.cancel.load(Ordering::Relaxed)
                };
                // In a cluster, a model that fits no member whole is split between two, as a
                // request for it would have it (a chat request that names it, to that end).
                // (Looking for the files comes first, and may ask the hub: not "queued".)
                *lock(&j.st) = json!({"state": "loading"});
                let naming = ApiRequest::post_json("/v1/chat/completions", &json!({"model": j.id}).to_string());
                let r = super::cluster::auto::split_for(&api2, &naming, "/v1/chat/completions", true)
                    .and_then(|()| api2.models.load_now(&j.id, &mut on));
                let secs = (j.started.elapsed().as_secs_f64() * 10.0).round() / 10.0;
                *lock(&j.st) = match r {
                    // Cancelled while the weights were read in: unloaded again.
                    Ok(_) if j.cancel.load(Ordering::Relaxed) => {
                        let _ = api2.models.unload(&j.id);
                        json!({"state": "cancelled"})
                    }
                    Ok(kind) => json!({"state": "ready", "kind": kind.as_str(), "seconds": secs}),
                    Err(_) if j.cancel.load(Ordering::Relaxed) => json!({"state": "cancelled"}),
                    Err(e) => json!({"state": "error", "error": e.message}),
                };
            })
            .map_err(|e| ApiError::internal(e.into()))?;
    }
    Ok(json!({"id": id, "load": *lock(&job.st)}))
}

/// A listed model's state as the GUI shows it (`ready`, `busy`, `queued`, `waiting`,
/// `downloading`, `loading`, `error`, `unloaded`), with the report of its last load by hand.
pub(crate) fn load_state(api: &Api, s: &super::registry::EntryStatus) -> (&'static str, Option<Value>) {
    let load = lock(&api.work.loads)
        .iter()
        .rev()
        .find(|l| l.id == s.spec.id)
        .map(|l| lock(&l.st).clone());
    let state = if s.loaded {
        if s.busy { "busy" } else { "ready" }
    } else {
        match load.as_ref().and_then(|l| l["state"].as_str()) {
            Some("queued") => "queued",
            Some("waiting") => "waiting",
            Some("downloading") => "downloading",
            Some("loading") => "loading",
            Some("error") => "error",
            _ if s.busy => "loading",
            _ => "unloaded",
        }
    };
    (state, load)
}

/// The role a request has, as the page is told: `admin`, `user`, or null without rights of
/// its own (an open listener's reader, or a key that is refused).
fn role_of(access: Option<Access>) -> Option<&'static str> {
    match access {
        Some(Access::Admin) => Some("admin"),
        Some(Access::User) => Some("user"),
        _ => None,
    }
}

/// `GET /api/web/models` for a user key: the models it can use, without where they come from
/// or their options.
fn models_user(api: &Api, req: &ApiRequest) -> Value {
    let mut v = models(api);
    if let Some(data) = v["data"].as_array_mut() {
        data.retain(|m| m["id"].as_str().is_some_and(|id| api.user_can_use(req, id)));
        for m in data {
            if let Some(o) = m.as_object_mut() {
                for k in ["source", "options", "load"] {
                    o.remove(k);
                }
            }
        }
    }
    v
}

/// `GET /api/web/status` for a user key: the version, the models it can use and whether the
/// server is in a cluster. Not the machine, its memory and disks, the downloads or the address.
fn status_user(api: &Api, w: &WebState, req: &ApiRequest) -> Value {
    json!({
        "version": env!("CARGO_PKG_VERSION"),
        "admin": false,
        "role": "user",
        "loopback": w.loopback,
        "auth_required": api.key_needed(),
        "response_storage": super::openai::responses::store::available(api, req),
        "job_callbacks":api.callbacks.policy(),
        "profiles_enabled":false,
        "media_jobs":super::files::jobs::limits(api, req),
        "models": models_user(api, req)["data"],
        "downloads": [],
        "cluster": api.cluster.others(),
    })
}

fn models(api: &Api) -> Value {
    let data: Vec<Value> = api
        .models
        .status()
        .into_iter()
        .map(|s| {
            let (state, load) = load_state(api, &s);
            let mut row = json!({
                "id": s.spec.id,
                "source": s.spec.source,
                "options": s.spec.options.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>(),
                "kind": s.kind.map(super::Kind::as_str),
                "video_pipeline": null, "world_mode": null,
                "loaded": s.loaded,
                "busy": s.busy,
                "memory": s.bytes,
                "audio_out": null,
                "state": state,
                "load": load,
            });
            api.describe_model(&mut row, &s.spec.id, s.kind, s.caps);
            row
        })
        .collect();
    json!({"data": data})
}

fn status(api: &Api, w: &WebState) -> Value {
    let plat = w.platform();
    let batch = crate::batch::BatchOptions::default();
    let cache_dir = api.models.cache_dir();
    let disk = crate::model_cache::disk_space(cache_dir);
    let downloads: Vec<Value> = lock(&api.work.jobs).iter().map(|j| j.to_json()).collect();
    json!({
        "version": env!("CARGO_PKG_VERSION"),
        "platform": plat.summary(),
        "cores": plat.cpu.cores,
        "chat_defaults": {
            "parallel": api.models.parallel, "max_batch": batch.max_batch, "prompt_rows": batch.prompt_rows,
            "prompt_cache_enabled":api.models.prompt_cache.is_some(),
            "prompt_cache_gb":api.models.prompt_cache_gb.unwrap_or(crate::snapshot::DEFAULT_CAP_GB),
            "decode_share": batch.decode_share, "prompt_share": batch.prompt_share as f64 / (1u64 << 30) as f64,
        },
        "memory": plat.cpu.memory_bytes,
        "memory_available": crate::platform::available_memory(),
        "memory_budget": api.models.budget(),
        "gpus": plat.gpus.iter().map(|g| json!({"backend": g.kind.as_str(), "name": g.name, "memory": g.memory_bytes, "unified": g.unified_memory})).collect::<Vec<_>>(),
        "accelerators": crate::advisor::accelerators(plat, crate::platform::DevicePref::Auto).iter().map(crate::advisor::Accelerator::to_json).collect::<Vec<_>>(),
        "cache": {"path": crate::model_cache::root(cache_dir).display().to_string(), "free": disk.map(|d| d.0), "total": disk.map(|d| d.1)},
        "admin": api.admin(),
        "role": api.admin().then_some("admin"),
        "listen": api.opts.listen,
        "loopback": w.loopback,
        "tls": api.tls().map(|t| t.status()),
        "auth_required": api.key_needed(),
        "models": models(api)["data"],
        "downloads": downloads,
        "cluster": api.cluster.others(),
    })
}

/// The public part of a catalog record. No hardware or registry lookup.
pub(super) fn catalog_kind(m: &crate::advisor::Model) -> Option<&'static str> {
    use crate::advisor::{Cap, Kind};
    if (!cfg!(feature = "media") && m.repo == crate::longcat_avatar::AVATAR_REPO)
        || (crate::magi2::is_repo(m.repo) && !(cfg!(feature = "media") && m.repo == crate::magi2::PREVIEW_REPO))
        || matches!(m.repo, crate::neutrino::REPO | crate::joi::REPO | crate::skycua::REPO)
    {
        return None;
    }
    Some(match m.kind {
        Kind::Chat if m.can(Cap::Rerank) => "rerank",
        Kind::Chat => "chat",
        Kind::Embedding => "embedding",
        Kind::Image => "image",
        Kind::Speech => "transcription",
        Kind::Tts => "speech",
        Kind::Video => "video",
        Kind::Audio if m.can(Cap::VoiceActivityDetection) => "vad",
        Kind::Audio if m.can(Cap::SourceSeparation) => "separation",
        Kind::Audio => "isolation",
        Kind::Music | Kind::ComputerUse => return None,
        Kind::Depth => "depth",
        Kind::Segmentation => "segmentation",
        Kind::Ocr => "ocr",
    })
}

fn catalog(api: &Arc<Api>, w: &WebState) -> Value {
    catalog_for(api, w, crate::advisor::CATALOG.iter(), true)
}

/// Only visit the requested families. Include all their variants so that
/// recommendations are independent of which checkpoint the caller asked for.
pub(super) fn catalog_for(
    api: &Arc<Api>,
    w: &WebState,
    models: impl Iterator<Item = &'static crate::advisor::Model>,
    include_presets: bool,
) -> Value {
    let cache_dir = api.models.cache_dir();
    let mut hw = crate::advisor::Hardware::from_platform(w.platform(), crate::platform::DevicePref::Auto, cache_dir);
    let rates = *lock(&w.rates);
    match rates {
        Some(r) => hw.cpu_rates = r,
        // Timing the kernels takes 2 to 3 seconds: once, in the background.
        None => calibrate_later(api),
    }
    let rows = crate::advisor::survey_models(&hw, models);
    let mut v = crate::advisor::to_json(&hw, &rows);
    let mut files = CatalogFiles::default();
    if let Some(list) = v["models"].as_array_mut() {
        for (m, row) in list.iter_mut().zip(&rows) {
            let repo = row.model.repo;
            // (One file of a repository: in the repository's folder, at its path.)
            let file = crate::model_cache::file_spec(repo);
            let (base, quant) = match (&file, repo.split_once(':')) {
                (Some((r, _)), _) => (r.as_str(), None),
                (None, Some((b, q))) => (b, Some(q)),
                (None, None) => (repo, None),
            };
            // (LTX-2.5 is in the cache under its public mirror.)
            let base = crate::ltx::fetch_repo(base);
            let e = files.get(&hw.cache_dir, base);
            let cached = e.is_some_and(|e| {
                if quant.is_some()
                    || file.is_some()
                    || crate::model_cache::mixed_repo(base)
                    || matches!(
                        base,
                        crate::neutrino::REPO
                            | crate::joi::REPO
                            | crate::skycua::REPO
                            | crate::groova::REPO
                            | crate::longcat_avatar::AVATAR_REPO
                    )
                {
                    row.on_disk
                } else {
                    e.usable
                }
            });
            m["cached"] = json!(cached);
            m["cache_bytes"] = json!(e.map(|e| e.bytes));
            let kind = catalog_kind(row.model);
            if let Some(sd) = super::registry::SdKind::catalog(row.model) {
                m["sd"] = sd.describe();
            }
            m["servable"] = json!(kind.is_some());
            m["server_kind"] = json!(kind);
        }
    }
    v["calibrated"] = json!(rates.is_some());
    if include_presets {
        v["presets"] = presets(api, &mut files);
    }
    v
}

/// Starts timing the CPU kernels for the catalog's speed estimates, once (a background thread).
pub(crate) fn calibrate_later(api: &Arc<Api>) {
    let Some(w) = &api.web else { return };
    if w.calibrating.swap(true, Ordering::Relaxed) {
        return;
    }
    let api = api.clone();
    let _ = std::thread::Builder::new().name("oxinfer-calibrate".into()).spawn(move || {
        let r = crate::advisor::calibrate();
        if let Some(w) = &api.web {
            *lock(&w.rates) = Some(r);
        }
    });
}

#[cfg(all(test, feature = "hf"))]
#[test]
fn verification_jobs_keep_mismatches_distinct_from_errors_and_transfers() {
    use crate::hf::{Checked, Progress, Verification, VerifiedFile};
    let job = || Job::new("verify-1".into(), "org/repo", Operation::Verify, "cache".into());
    let mut progress = Progress {
        file: "model.gguf",
        index: 1,
        count: 2,
        total: Some(50),
        done: 10,
        ..Progress::default()
    };
    let check = job();
    assert!(check.progress(&progress));
    assert_eq!(check.to_json()["status"], "verifying");
    assert!(check.running());
    assert!(check.to_json()["total"].is_null());
    progress.done = 50;
    assert!(check.progress(&progress));
    progress.index = 2;
    progress.file = "config.json";
    assert!(check.progress(&progress));
    let file = |name: &str, state| VerifiedFile {
        name: name.to_string(),
        size: Some(50),
        state,
        note: format!("{state:?}"),
    };
    check.finish(Ok(JobResult::Verify(Verification {
        repo: "org/repo".into(),
        dir: "cache".into(),
        files: vec![file("model.gguf", Checked::Wrong), file("config.json", Checked::Recorded)],
    })));
    let report = check.to_json();
    assert!(!check.running());
    assert_eq!(report["operation"], "verify");
    assert_eq!(report["status"], "done");
    assert_eq!(report["downloaded"], 0);
    assert_eq!(report["verification"]["recorded"], 1);
    assert_eq!(report["verification"]["wrong"], 1);
    assert_eq!(report["verification"]["problems"][0]["name"], "model.gguf");

    let cancelled = job();
    cancelled.cancel.store(true, Ordering::Relaxed);
    assert!(!cancelled.progress(&progress));
    cancelled.finish(Err(anyhow::anyhow!("interrupted")));
    assert_eq!(cancelled.to_json()["status"], "cancelled");
    assert!(cancelled.to_json()["verification"].is_null());
}
