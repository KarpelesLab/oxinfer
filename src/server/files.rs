//! Temporary, key-scoped media on the server that accepted the request.
//! The file ID locates a node. Only its owner or a signed URL can read it.
//! The signed URL is relative to the gateway that the client already trusts.
use super::{Api, ApiError, ApiRequest, ApiResponse, ApiResult, Output, cluster, json_body, media, now};
use purecrypto::hash::HmacSha256;
use purecrypto::rng::{OsRng, RngCore};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

type Owner = [u8; 32];

pub(super) const MAX_BYTES: usize = 256 << 20;
const MAX_FILES: usize = 256;
const MAX_PENDING: usize = 32;
const TTL: u64 = 30 * 60;
const URL_TTL: u64 = 5 * 60;

fn random_id() -> String {
    let mut bytes = [0; 16];
    OsRng.fill_bytes(&mut bytes);
    format!("{:032x}", u128::from_le_bytes(bytes))
}

fn owner(api: &Api, req: &ApiRequest) -> ApiResult<Owner> {
    super::openai::responses::store::owner(api, req)
        .map_err(|_| ApiError::new(403, "temporary files require a direct API key or local client").code("forbidden"))
}

fn missing() -> ApiError {
    ApiError::new(404, "unknown or expired file_id").code("file_not_found")
}

fn full() -> ApiError {
    ApiError::new(507, "temporary file storage is full. Delete unused files or wait for expiry").code("file_store_full")
}

fn too_large() -> ApiError {
    ApiError::new(413, "temporary file or combined media exceeds this server's size limit").code("request_too_large")
}

fn denied() -> ApiError {
    ApiError::new(403, "missing, invalid or expired file signature").code("invalid_file_signature")
}

pub(super) fn available(api: &Api, req: &ApiRequest) -> bool {
    owner(api, req).is_ok()
}

pub(super) fn limits(api: &Api, req: &ApiRequest) -> Value {
    if !available(api, req) {
        return json!({"enabled":false});
    }
    json!({"enabled":true, "max_upload_bytes":upload_limit(api), "max_request_bytes":api.opts.max_body,
        "max_files":MAX_FILES, "capacity_bytes":MAX_BYTES, "max_pending_per_owner":MAX_PENDING,
        "ttl_seconds":TTL, "url_ttl_seconds":URL_TTL, "upload_method":"PUT", "file_mode":["inline","reference"]})
}

pub(super) fn upload_limit(api: &Api) -> usize {
    api.opts.max_body.min(MAX_BYTES)
}

struct Entry {
    owner: Owner,
    filename: String,
    mime: String,
    expected: Option<usize>,
    expires: u64,
    deadline: Instant,
    data: Option<Arc<Vec<u8>>>,
}

/// Hold an immutable upload while decoding it, without keeping the store
/// locked or making another copy for local file-ID inputs.
struct Content {
    mime: String,
    bytes: Arc<Vec<u8>>,
}

impl Entry {
    fn content(&self) -> ApiResult<Content> {
        Ok(Content {
            mime: self.mime.clone(),
            bytes: self
                .data
                .clone()
                .ok_or_else(|| ApiError::new(409, "file upload is pending").code("file_pending"))?,
        })
    }

    fn new(owner: Owner, filename: &str, mime: &str, expected: Option<usize>) -> ApiResult<Self> {
        // Only printable basenames and simple media types. These fields may
        // later be used in a multipart part header, never as filesystem paths.
        if filename.is_empty()
            || filename.len() > 255
            || matches!(filename, "." | "..")
            || filename.chars().any(|c| c.is_control() || matches!(c, '/' | '\\' | '"' | ';'))
        {
            return Err(ApiError::bad("expected a filename without a directory or control characters").param("filename"));
        }
        let token = |s: &str| !s.is_empty() && s.bytes().all(|c| c.is_ascii_alphanumeric() || b".+-_".contains(&c));
        let mime = mime.split(';').next().unwrap_or_default().trim().to_ascii_lowercase();
        if mime.len() > 127 || !mime.split_once('/').is_some_and(|(a, b)| token(a) && token(b)) {
            return Err(ApiError::bad("expected a MIME type such as image/png").param("content_type"));
        }
        Ok(Self {
            owner,
            filename: filename.into(),
            mime,
            expected,
            expires: now() + TTL,
            deadline: Instant::now() + Duration::from_secs(TTL),
            data: None,
        })
    }
}

#[derive(Default)]
struct Entries {
    items: HashMap<String, Entry>,
}

impl Entries {
    fn lookup(&mut self, id: &str, who: Option<Owner>) -> ApiResult<&Entry> {
        self.prune();
        self.items.get(id).filter(|e| who.is_none_or(|o| o == e.owner)).ok_or_else(missing)
    }

    fn prune(&mut self) {
        let time = now();
        let instant = Instant::now();
        self.items.retain(|_, e| time < e.expires && instant < e.deadline);
    }

    fn room(&self, bytes: usize) -> ApiResult<()> {
        if bytes > MAX_BYTES {
            return Err(too_large());
        }
        if self.items.values().filter_map(|e| e.data.as_ref()).map(|b| b.len()).sum::<usize>() > MAX_BYTES - bytes {
            return Err(full());
        }
        Ok(())
    }
}

pub(super) struct Store {
    key: [u8; 32],
    standalone: String,
    entries: Mutex<Entries>,
    jobs: jobs::Jobs,
}

impl Default for Store {
    fn default() -> Self {
        let mut key = [0; 32];
        OsRng.fill_bytes(&mut key);
        Self {
            key,
            standalone: random_id(),
            entries: Default::default(),
            jobs: Default::default(),
        }
    }
}

impl Store {
    fn entries(&self) -> MutexGuard<'_, Entries> {
        self.entries.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(super) fn sweep(&self) {
        self.entries().prune();
        self.jobs.sweep();
    }

    fn mac(&self, method: &str, id: &str, until: u64) -> HmacSha256 {
        HmacSha256::new(&self.key)
            .chain(b"oxinfer temporary file v1\0")
            .chain(method.as_bytes())
            .chain(b"\0")
            .chain(id.as_bytes())
            .chain(&until.to_be_bytes())
    }

    fn verify(&self, req: &ApiRequest, method: &str, id: &str) -> ApiResult<()> {
        let until = req.query_param("expires").and_then(|s| s.parse::<u64>().ok()).ok_or_else(denied)?;
        let raw = req
            .query_param("sig")
            .filter(|s| s.bytes().all(|c| c.is_ascii_hexdigit()))
            .and_then(|s| cluster::ident::unhex::<32>(&s))
            .ok_or_else(denied)?;
        if until <= now() || self.mac(method, id, until).verify(&raw).unwrap_u8() != 1 {
            return Err(denied());
        }
        Ok(())
    }

    fn describe(&self, id: &str, e: &Entry) -> Value {
        let ready = e.data.is_some();
        let (method, field, status) = if ready {
            ("GET", "download_url", "ready")
        } else {
            ("PUT", "upload_url", "pending")
        };
        let until = e.expires.min(now() + URL_TTL);
        let sig = self.mac(method, id, until).finalize();
        let hex = cluster::ident::hex(&sig);
        let mut v = json!({"object":"file","id":id,"file_id":id,"filename":e.filename,"content_type":e.mime,
            "bytes":e.data.as_ref().map(|b|b.len()).or(e.expected),"expires_at":e.expires,
            "status":status,"url_expires_at":until});
        v[field] = json!(format!("/v1/files/{id}/content?expires={until}&sig={hex}"));
        v
    }
}

fn create(api: &Api, entry: Entry) -> ApiResult<Value> {
    let store = &api.files;
    let node = cluster::files::node(api).unwrap_or_else(|| store.standalone.clone());
    let id = format!("file-{node}_{}", random_id());
    let mut entries = store.entries();
    entries.prune();
    if entries.items.len() >= MAX_FILES
        || (entry.data.is_none()
            && entries
                .items
                .values()
                .filter(|e| e.data.is_none() && e.owner == entry.owner)
                .count()
                >= MAX_PENDING)
    {
        return Err(full());
    }
    entries.room(entry.data.as_ref().map_or(0, |b| b.len()))?;
    let descriptor = store.describe(&id, &entry);
    entries.items.insert(id, entry);
    Ok(descriptor)
}

fn reserve(api: &Api, req: &ApiRequest, owner: Owner) -> ApiResult<Output> {
    let entry = if req.content_type.as_deref().is_some_and(|t| t.starts_with("multipart/")) {
        let parts = media::multipart(req.content_type.as_deref(), &req.body)?;
        let mut files = parts.iter().filter(|p| p.name == "file");
        let p = files.next().ok_or_else(|| ApiError::bad("missing file"))?;
        if files.next().is_some() || p.data.is_empty() {
            return Err(ApiError::bad("expected one nonempty file"));
        }
        if p.data.len() > upload_limit(api) {
            return Err(too_large());
        }
        let mut e = Entry::new(
            owner,
            p.filename.as_deref().unwrap_or("upload.bin"),
            p.content_type.as_deref().unwrap_or("application/octet-stream"),
            Some(p.data.len()),
        )?;
        e.data = Some(Arc::new(p.data.to_vec()));
        e
    } else {
        let body = json_body(req)?;
        let field = |name: &'static str, default: &'static str| -> ApiResult<&str> {
            body.get(name).map_or(Ok(default), |v| {
                v.as_str().ok_or_else(|| ApiError::bad("expected a string").param(name))
            })
        };
        let expected = body
            .get("bytes")
            .map(|n| {
                n.as_u64()
                    .and_then(|v| usize::try_from(v).ok())
                    .filter(|&v| v > 0)
                    .ok_or_else(|| ApiError::bad("expected a positive byte count").param("bytes"))
            })
            .transpose()?;
        if expected.is_some_and(|n| n > upload_limit(api)) {
            return Err(too_large());
        }
        Entry::new(
            owner,
            field("filename", "upload.bin")?,
            field("content_type", "application/octet-stream")?,
            expected,
        )?
    };
    let mut v = create(api, entry)?;
    v["max_bytes"] = json!(upload_limit(api));
    Ok(Output::Full(ApiResponse::json(200, &v)))
}

pub(super) fn node_of(id: &str) -> Option<&str> {
    let (node, token) = id.strip_prefix("file-")?.split_once('_')?;
    let hex = |v: &str| v.len() == 32 && v.bytes().all(|c| c.is_ascii_hexdigit());
    (hex(node) && hex(token)).then_some(node)
}

fn target(path: &str) -> ApiResult<(&str, bool)> {
    let rest = path
        .strip_prefix("/v1")
        .unwrap_or(path)
        .strip_prefix("/files/")
        .ok_or_else(missing)?;
    let id = rest.strip_suffix("/content").unwrap_or(rest);
    node_of(id).ok_or_else(missing)?;
    Ok((id, rest != id))
}

/// Called from an authenticated cluster link, or directly below. The only
/// authority for an ownerless call is the method-bound signature.
pub(super) fn local(api: &Arc<Api>, req: &ApiRequest, who: Option<Owner>) -> ApiResult<Output> {
    let (id, content) = target(&req.path)?;
    let store = &api.files;
    let get = req.method.eq_ignore_ascii_case("GET");
    let put = req.method.eq_ignore_ascii_case("PUT");
    if who.is_none() {
        if !content || !(get || put) {
            return Err(denied());
        }
        store.verify(req, if get { "GET" } else { "PUT" }, id)?;
    }
    if put && req.body.len() > upload_limit(api) {
        return Err(too_large());
    }
    let mut entries = store.entries();
    let e = entries.lookup(id, who)?;
    if get && content {
        let data = e.content()?;
        drop(entries);
        return Ok(Output::Full(ApiResponse::new(200, data.mime, data.bytes.as_ref().clone())));
    }
    if get {
        return Ok(Output::Full(ApiResponse::json(200, &store.describe(id, e))));
    }
    if !content && req.method.eq_ignore_ascii_case("DELETE") {
        entries.items.remove(id);
        return Ok(Output::Full(ApiResponse::json(
            200,
            &json!({"object":"file.deleted","id":id,"deleted":true}),
        )));
    }
    if put && content && who.is_none() {
        if e.data.is_some() {
            return Err(ApiError::new(409, "upload already completed").code("file_ready"));
        }
        if req.body.is_empty() || e.expected.is_some_and(|n| n != req.body.len()) {
            return Err(ApiError::bad("empty file or unexpected upload length").param("bytes"));
        }
        entries.room(req.body.len())?;
        let e = entries.items.get_mut(id).unwrap();
        e.data = Some(Arc::new(req.body.clone()));
        return Ok(Output::Full(ApiResponse::json(200, &store.describe(id, e))));
    }
    Err(ApiError::new(
        405,
        "use GET or DELETE on a file and signed PUT or GET on its content",
    ))
}

fn here(api: &Api, node: &str) -> bool {
    node == api.files.standalone || cluster::files::node(api).as_deref() == Some(node)
}

fn route_id(api: &Arc<Api>, req: &ApiRequest, who: Option<Owner>) -> ApiResult<Output> {
    let (id, _) = target(&req.path)?;
    let node = node_of(id).ok_or_else(missing)?;
    if here(api, node) {
        local(api, req, who)
    } else {
        if !api.cluster.enabled() {
            return Err(missing());
        }
        cluster::files::relay(api, req, node, who)
    }
}

pub(super) fn route(api: &Arc<Api>, req: &ApiRequest, path: &str) -> ApiResult<Output> {
    if req.body.len() > api.opts.max_body {
        return Err(too_large());
    }
    if path == "/v1/files" {
        api.access(req)?;
        if !req.method.eq_ignore_ascii_case("POST") {
            return Err(ApiError::new(405, "use POST to create a temporary file"));
        }
        return reserve(api, req, owner(api, req)?);
    }
    let (_, content) = target(&req.path)?;
    let who = if content && (req.query_param("sig").is_some() || req.method.eq_ignore_ascii_case("PUT")) {
        None
    } else {
        api.access(req)?;
        Some(owner(api, req)?)
    };
    route_id(api, req, who)
}

mod input;
pub(super) mod jobs;
mod output;
pub(super) use input::ImageInputs;
pub(super) use output::Batch;

/// Only the authenticated gateway can create output files. A peer or a
/// retried worker receives just the ordinary inference request.
pub(super) struct Inference<'a> {
    pub req: &'a ApiRequest,
    pub images: ImageInputs,
    pub files: Option<Batch>,
}

impl<'a> Inference<'a> {
    pub fn plain(req: &'a ApiRequest) -> Self {
        Self {
            req,
            images: Default::default(),
            files: None,
        }
    }
}

/// Resolve uploads once on the authenticated gateway. A worker needs only
/// the ordinary inference request, never the caller's file credentials.
pub(super) fn infer(
    api: &Arc<Api>,
    req: &ApiRequest,
    path: &str,
    user: bool,
    run: impl FnOnce(&mut Inference<'_>) -> ApiResult<Output>,
) -> ApiResult<Output> {
    let input::Prepared {
        request: prepared,
        save,
        images,
        job,
    } = input::prepare(api, req, path)?;
    if let Some(options) = job {
        return jobs::start(
            api,
            prepared.expect("job fields removed"),
            path,
            images,
            save.expect("job owner checked"),
            options,
            user,
        );
    }
    let mut inference = Inference {
        req: prepared.as_ref().unwrap_or(req),
        images,
        files: save.map(|who| Batch::new(api, who)),
    };
    let out = run(&mut inference)?;
    match inference.files {
        Some(batch) => batch.respond(path, &inference.req.body, out),
        None => Ok(out),
    }
}

#[cfg(test)]
mod tests;
