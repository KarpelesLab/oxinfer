//! Asynchronous media processing. The accepting gateway owns the
//! job. It routes one ordinary request and stores the result as references
//! to temporary files. No bearer token is retained by the worker.
use super::*;
use crate::server::{activity, callback, keys, panic_error, requested_model};
use std::collections::VecDeque;

const MAX_ACTIVE: usize = 8;
const KEEP: usize = 64;
pub(super) const MAX_RESULT: usize = 512 << 10;

pub(in crate::server) fn limits(api: &Api, req: &ApiRequest) -> Value {
    if !available(api, req) {
        return json!({"enabled":false});
    }
    json!({
        "enabled":true, "max_active":MAX_ACTIVE, "max_active_per_owner":MAX_ACTIVE / 2,
        "max_records":KEEP, "ttl_seconds":TTL, "max_inline_result_bytes":MAX_RESULT
    })
}

pub(in crate::server) fn document(path: &str) -> bool {
    matches!(
        path,
        "/v1/audio/transcriptions" | "/v1/audio/translations" | "/v1/audio/languages" | "/v1/audio/answers" | "/v1/ocr"
    )
}

/// Routes which can produce a bounded reference response. Video generation
/// and background Responses have their own job stores and event types.
pub(in crate::server) fn supported(path: &str) -> bool {
    document(path)
        || matches!(
            path,
            "/v1/images/generations"
                | "/v1/images/edits"
                | "/v1/images/world"
                | "/v1/images/depth"
                | "/v1/videos/depth"
                | "/v1/images/segment"
                | "/v1/audio/speech"
                | "/v1/audio/isolations"
                | "/v1/audio/separations"
                | "/v1/audio/segments"
        )
}

// Descriptors can be the whole result (WAV, GLB), a batch entry, or one
// field of a JSON object (segmentation masks, depth and separated tracks).
fn visit_files(v: &mut Value, f: &mut impl FnMut(&mut Value)) {
    if v["file_id"].is_string() {
        f(v);
    }
    match v {
        Value::Array(items) => {
            for item in items {
                visit_files(item, f);
            }
        }
        Value::Object(object) => {
            for item in object.values_mut() {
                visit_files(item, f);
            }
        }
        _ => {}
    }
}

pub(super) struct Options {
    callback: Option<callback::Ticket>,
    format: &'static str,
}

impl Options {
    pub(super) fn take(api: &Api, fields: &mut Value) -> ApiResult<Option<Self>> {
        let setting = fields.as_object_mut().and_then(|m| m.remove("async"));
        let callback = api.callbacks.take(fields)?;
        let requested = match setting {
            None | Some(Value::Null) => callback.is_some(),
            Some(Value::Bool(v)) => v,
            _ => return Err(ApiError::bad("async must be true or false").param("async")),
        };
        if !requested {
            if callback.is_some() {
                return Err(ApiError::bad("callback_url requires an asynchronous media job").param("callback_url"));
            }
            return Ok(None);
        }
        if !matches!(fields.get("stream"), None | Some(Value::Null | Value::Bool(false))) {
            return Err(ApiError::bad("poll asynchronous jobs instead of streaming").param("stream"));
        }
        if fields["stream_format"] == "sse" {
            return Err(ApiError::bad("poll asynchronous jobs instead of streaming").param("stream_format"));
        }
        // Subtitle formats share a text/plain MIME type. Keep only a known
        // format name, never arbitrary form data, in the job record.
        let format = match fields["response_format"].as_str().map(str::trim) {
            Some("srt") => "srt",
            Some("vtt") => "vtt",
            Some("markdown") => "markdown",
            Some("text") => "text",
            Some("verbose_json") => "verbose_json",
            _ => "json",
        };
        Ok(Some(Self { callback, format }))
    }
    pub(super) fn form(api: &Api, parts: &mut Vec<media::Part<'_>>) -> ApiResult<Option<Self>> {
        let control = |name: &str| matches!(name, "async" | "callback_url" | "callback_secret");
        if !parts.iter().any(|p| control(&p.name)) {
            return Ok(None);
        }
        let mut fields = json!({});
        for p in parts
            .iter()
            .filter(|p| control(&p.name) || matches!(p.name.as_str(), "stream" | "stream_format"))
        {
            if fields.get(&p.name).is_some() || p.filename.is_some() {
                return Err(ApiError::bad("expected a single text field for each job option"));
            }
            let s = std::str::from_utf8(&p.data).map_err(|_| ApiError::bad("job options must be UTF-8 text"))?;
            fields[&p.name] = match (p.name.as_str(), s) {
                ("async" | "stream", "true" | "1") => Value::Bool(true),
                ("async" | "stream", "false" | "0") => Value::Bool(false),
                _ => Value::String(s.to_string()),
            };
        }
        if let Some(format) = parts.iter().find(|p| p.name == "response_format" && p.data.len() < 64) {
            fields["response_format"] = format.text().into();
        }
        let options = Self::take(api, &mut fields)?;
        if options.is_some() {
            parts.retain(|p| !control(&p.name));
        }
        Ok(options)
    }
}

#[derive(Default)]
pub(super) struct Jobs(Mutex<VecDeque<Arc<Job>>>);

#[derive(Default)]
struct State {
    task: Option<Arc<activity::Task>>,
    cancelled: bool,
    finished: Option<(Instant, u64)>,
    result: Option<Value>,
    error: Option<Value>,
}

impl State {
    fn status(&self) -> &'static str {
        if self.finished.is_none() {
            if self.task.is_some() { "in_progress" } else { "queued" }
        } else if self.cancelled {
            "cancelled"
        } else if self.error.is_some() {
            "failed"
        } else {
            "completed"
        }
    }
}

pub(in crate::server) struct Job {
    id: String,
    owner: Owner,
    model: Option<String>,
    endpoint: String,
    format: &'static str,
    receipt: Option<callback::Receipt>,
    created: u64,
    submitted: Instant,
    state: Mutex<State>,
}

impl Jobs {
    fn current(&self) -> MutexGuard<'_, VecDeque<Arc<Job>>> {
        let mut queue = self.0.lock().unwrap_or_else(|e| e.into_inner());
        queue.retain(|j| j.state().finished.is_none_or(|(t, _)| t.elapsed() < Duration::from_secs(TTL)));
        queue
    }

    pub(super) fn sweep(&self) {
        drop(self.current());
    }

    fn add(&self, job: &Arc<Job>) -> ApiResult<()> {
        let mut queue = self.current();
        let mut active = 0;
        let mut mine = 0;
        for j in queue.iter() {
            if j.state().finished.is_none() {
                active += 1;
                mine += usize::from(job.owner == j.owner);
            }
        }
        if active >= MAX_ACTIVE || mine >= MAX_ACTIVE / 2 {
            return Err(ApiError::new(429, "too many active media jobs").code("jobs_busy"));
        }
        if queue.len() >= KEEP {
            let i = queue
                .iter()
                .position(|j| j.state().finished.is_some())
                .ok_or_else(|| ApiError::new(429, "media jobs full"))?;
            queue.remove(i);
        }
        queue.push_back(job.clone());
        Ok(())
    }
}

impl Job {
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(in crate::server) fn attach(&self, task: &Arc<activity::Task>) -> ApiResult<()> {
        let mut state = self.state();
        if state.cancelled {
            return Err(activity::cancelled_error());
        }
        state.task = Some(task.clone());
        Ok(())
    }

    fn cancel(&self) {
        let task = {
            let mut state = self.state();
            if state.finished.is_some() {
                return;
            }
            state.cancelled = true;
            state.task.clone()
        };
        if let Some(task) = task {
            task.cancel();
        }
    }

    fn finish(&self, result: ApiResult<Value>) -> &'static str {
        let mut state = self.state();
        if let Some(task) = state.task.take() {
            state.cancelled |= task.cancelled();
        }
        state.finished = Some((Instant::now(), now()));
        match result {
            // Once the files are committed, a late cancel must not orphan them.
            Ok(value) => {
                state.cancelled = false;
                state.result = Some(value);
            }
            Err(err) if err.status == 499 || state.cancelled => state.cancelled = true,
            Err(err) => {
                state.error = Some(if err.message.len() <= 4096 {
                    err.to_json()["error"].take()
                } else {
                    json!({"message":"Media processing failed"})
                });
            }
        }
        state.status()
    }

    fn summary(&self, state: &State) -> Value {
        let mut v = json!({"id":self.id,"object":"job","model":self.model,"endpoint":self.endpoint,"created_at":self.created,
            "status":state.status(),"status_url":format!("/v1/jobs/{}",self.id)});
        // Count queue time, including time waiting for a remote worker.
        // Freeze at completion, independently of callback delivery.
        let elapsed = if let Some((end, timestamp)) = state.finished {
            v["completed_at"] = timestamp.into();
            end.duration_since(self.submitted)
        } else {
            self.submitted.elapsed()
        };
        v["elapsed_ms"] = (elapsed.as_millis() as u64).into();
        if let Some(receipt) = &self.receipt {
            v["callback_status"] = receipt.status().into();
        }
        if let Some(task) = &state.task {
            let p = task.snapshot();
            v["stage"] = p.stage.as_str().into();
            if let Some((step, total)) = p.step {
                v["step"] = step.into();
                v["steps"] = total.into();
            }
        }
        if state.cancelled && state.finished.is_none() {
            v["cancel_requested"] = true.into();
        }
        v
    }

    fn describe(&self, api: &Api) -> Value {
        let state = self.state();
        let mut v = self.summary(&state);
        if let Some(error) = &state.error {
            v["error"] = error.clone();
        }
        if let Some(result) = &state.result {
            v["result"] = result.clone();
        }
        drop(state);
        // A job can outlive a short download signature. Refresh only
        // descriptors still held for this owner. Deletion stays final.
        if let Some(result) = v.get_mut("result") {
            let mut files = api.files.entries();
            visit_files(result, &mut |item| {
                let id = item["file_id"].as_str().unwrap();
                if let Ok(entry) = files.lookup(id, Some(self.owner)) {
                    let mut desc = api.files.describe(id, entry);
                    item["download_url"] = desc["download_url"].take();
                    item["url_expires_at"] = desc["url_expires_at"].take();
                } else {
                    item["status"] = "unavailable".into();
                    let object = item.as_object_mut().unwrap();
                    object.remove("download_url");
                    object.remove("url_expires_at");
                }
            });
        }
        v
    }
}

fn run(api: &Arc<Api>, job: &Job, req: &ApiRequest, path: &str, inputs: InputFiles, user: bool) -> ApiResult<Value> {
    if job.state().cancelled {
        return Err(activity::cancelled_error());
    }
    let mut inference = Inference {
        req,
        inputs,
        files: Some(Batch::new(api, job.owner)),
    };
    let output = api.plan_and_run(&mut inference, path, user, Some(job))?;
    let complete = || ApiError::new(502, "a background job needs a complete media response");
    let batch = inference.files.take().ok_or_else(complete)?;
    let mut result = None;
    let format = document(path).then_some(job.format);
    let out = batch.respond_checked(path, &req.body, output, format, |response, ids| {
        if response.body.len() > MAX_RESULT {
            return Err(ApiError::new(413, "media result metadata exceeds the job limit"));
        }
        let mut value: Value = serde_json::from_slice(&response.body).map_err(|_| complete())?;
        // Accept only files created by this batch. Never persist a worker's
        // arbitrary file reference and later sign it on the gateway.
        let mut pending: std::collections::HashSet<_> = ids.iter().map(String::as_str).collect();
        let mut valid = true;
        visit_files(&mut value, &mut |item| {
            valid &= pending.remove(item["file_id"].as_str().unwrap());
        });
        let generation = matches!(path, "/v1/images/generations" | "/v1/images/edits");
        if !valid
            || !pending.is_empty()
            || (generation
                && (ids.is_empty()
                    || !value["data"]
                        .as_array()
                        .is_some_and(|a| a.len() == ids.len() && a.iter().all(|item| item["file_id"].is_string()))))
        {
            return Err(complete());
        }
        if job.state().cancelled {
            return Err(activity::cancelled_error());
        }
        result = Some(value);
        Ok(())
    })?;
    if let Output::Full(r) = out
        && !(200..300).contains(&r.status)
    {
        let value: Value = serde_json::from_slice(&r.body).unwrap_or_default();
        return Err(ApiError::new(
            r.status,
            value["error"]["message"].as_str().unwrap_or("media processing failed"),
        ));
    }
    result.ok_or_else(complete)
}

pub(super) fn start(
    api: &Arc<Api>,
    mut req: ApiRequest,
    path: &str,
    inputs: InputFiles,
    owner: Owner,
    options: Options,
    user: bool,
) -> ApiResult<Output> {
    // Authentication and upload resolution ran on the submitting request.
    // Keep user keys on the same no-download path in the new thread.
    req.authorization = None;
    let model = requested_model(&req);
    // A panorama with its own depth map needs no model.
    if model.is_none() && path != "/v1/images/world" {
        return Err(ApiError::bad("model is required").param("model"));
    }
    if model.as_ref().is_some_and(|m| m.len() > 4096) {
        return Err(ApiError::bad("model name is too long").param("model"));
    }
    let job = Arc::new(Job {
        id: format!("job_{}", random_id()),
        owner,
        model,
        endpoint: path.to_string(),
        format: options.format,
        receipt: options.callback.as_ref().map(|t| t.receipt.clone()),
        created: now(),
        submitted: Instant::now(),
        state: Default::default(),
    });
    let created = job.describe(api);
    api.files.jobs.add(&job)?;
    let (server, active) = (api.clone(), job.clone());
    std::thread::Builder::new()
        .name("oxinfer-media-job".into())
        .spawn(move || {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                keys::no_fetch_if(user, || run(&server, &active, &req, &active.endpoint, inputs, user))
            }))
            .unwrap_or_else(|e| Err(panic_error(e)));
            let status = active.finish(result.map_err(|e| {
                if user && keys::stopped_fetch(&e) {
                    keys::not_available(active.model.as_deref().unwrap_or_default(), &e.message)
                } else {
                    e
                }
            }));
            if let Some(ticket) = options.callback {
                ticket.finish("job", &active.id, status);
            }
        })
        .map_err(|e| {
            api.files.jobs.current().retain(|j| !Arc::ptr_eq(j, &job));
            ApiError::internal(e.into())
        })?;
    Ok(Output::Full(ApiResponse::json(202, &created)))
}

/// A compact index for reconnecting clients. No result, signed link,
/// failure details or request content is copied into the list.
pub(in crate::server) fn list(api: &Api, req: &ApiRequest) -> ApiResult<Output> {
    let who = owner(api, req)?;
    if !req.method.eq_ignore_ascii_case("GET") {
        return Err(ApiError::new(405, "use GET to list jobs"));
    }
    let limit = req.query_param("limit").map_or(Ok(KEEP), |v| {
        v.parse::<usize>()
            .ok()
            .filter(|n| (1..=KEEP).contains(n))
            .ok_or_else(|| ApiError::bad(format!("limit must be between 1 and {KEEP}")).param("limit"))
    })?;
    let endpoint = req.query_param("endpoint");
    if endpoint.as_deref().is_some_and(|p| !supported(p)) {
        return Err(ApiError::bad("unknown media job endpoint").param("endpoint"));
    }
    let status = req.query_param("status");
    if status
        .as_deref()
        .is_some_and(|s| !matches!(s, "queued" | "in_progress" | "completed" | "failed" | "cancelled"))
    {
        return Err(ApiError::bad("unknown media job status").param("status"));
    }
    let callback = req.query_param("callback_status");
    if callback
        .as_deref()
        .is_some_and(|s| !matches!(s, "pending" | "delivered" | "failed"))
    {
        return Err(ApiError::bad("unknown callback status").param("callback_status"));
    }
    let model = req.query_param("model");
    let jobs: Vec<_> = api.files.jobs.current().iter().rev().filter(|j| j.owner == who).cloned().collect();
    // Find the cursor before applying mutable filters. A queued job can
    // complete or its callback arrive between requests for adjacent pages.
    let start = if let Some(id) = req.query_param("after") {
        jobs.iter().position(|j| j.id == id).ok_or_else(missing_job)? + 1
    } else {
        0
    };
    let mut data = Vec::new();
    let mut more = false;
    for job in &jobs[start..] {
        if endpoint.as_deref().is_some_and(|p| p != job.endpoint) || model.as_ref().is_some_and(|m| job.model.as_ref() != Some(m)) {
            continue;
        }
        let state = job.state();
        if status.as_deref().is_some_and(|s| s != state.status()) {
            continue;
        }
        let row = job.summary(&state);
        if callback.as_deref().is_some_and(|s| row["callback_status"] != s) {
            continue;
        }
        if data.len() == limit {
            more = true;
            break;
        }
        data.push(row);
    }
    let last = data.last().map(|v| &v["id"]);
    Ok(Output::Full(ApiResponse::json(
        200,
        &json!({"object":"list","data":data,"has_more":more,"last_id":last}),
    )))
}

fn missing_job() -> ApiError {
    ApiError::new(404, "unknown or expired job").code("job_not_found")
}

pub(in crate::server) fn route(api: &Api, req: &ApiRequest, rest: &str) -> ApiResult<Output> {
    let who = owner(api, req)?;
    let cancel = rest.strip_suffix("/cancel");
    let id = cancel.unwrap_or(rest);
    let delete = req.method.eq_ignore_ascii_case("DELETE");
    if !(cancel.is_some() && req.method.eq_ignore_ascii_case("POST")
        || cancel.is_none() && (req.method.eq_ignore_ascii_case("GET") || delete))
    {
        return Err(ApiError::new(405, "use GET or DELETE on a job, POST on its /cancel endpoint"));
    }
    let mut queue = api.files.jobs.current();
    let index = queue.iter().position(|j| j.owner == who && j.id == id).ok_or_else(missing_job)?;
    let job = queue[index].clone();
    if delete {
        if job.state().finished.is_none() {
            return Err(ApiError::new(
                409,
                "cancel the job and wait for it to stop before deleting its record",
            ));
        }
        queue.remove(index);
        return Ok(Output::Full(ApiResponse::json(
            200,
            &json!({"object":"job.deleted","id":id,"deleted":true}),
        )));
    }
    drop(queue);
    if cancel.is_some() {
        job.cancel();
    }
    Ok(Output::Full(ApiResponse::json(200, &job.describe(api))))
}
