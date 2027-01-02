//! Per-server Responses history. The budget covers serialized input and reply
//! bytes, including media, tool arguments, reasoning and log probabilities.
//! A child owns its full history, so eviction can't break a later continuation.

use super::*;
use crate::server::{ApiRequest, activity, callback, keys};
use purecrypto::rng::{OsRng, RngCore};
use std::collections::VecDeque;
use std::sync::{
    Mutex,
    atomic::{AtomicUsize, Ordering},
};

type Owner = [u8; 32];

struct Entry {
    owner: Owner,
    id: String,
    input: Arc<[u8]>,
    response: Box<[u8]>,
    /// Only set while a background job may still publish a result.
    task: Option<Arc<activity::Task>>,
    callback: Mutex<Option<Box<callback::Ticket>>>,
    receipt: Option<callback::Receipt>,
}

impl Entry {
    fn notify(&self, status: &str) {
        if let Some(ticket) = self.callback.lock().unwrap_or_else(|e| e.into_inner()).take() {
            ticket.finish("response", &self.id, status);
        }
    }
    fn size(&self) -> usize {
        // Guarantee room for a short terminal error even if other jobs
        // have filled the store while the model was running.
        self.input.len() + self.response.len() + if self.task.is_some() { 1024 } else { 0 }
    }
}

#[derive(Default)]
struct Entries {
    bytes: usize,
    queue: VecDeque<Arc<Entry>>,
}

#[derive(Default)]
pub(in crate::server) struct Store(Mutex<Entries>, Arc<AtomicUsize>);

// Bound workers as well as retained history. Deleting a running entry
// frees its storage, but the thread owns its slot until it actually stops.
const WORKERS: usize = 16;

struct Slot(Arc<AtomicUsize>);
impl Drop for Slot {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

fn busy() -> ApiError {
    ApiError::new(429, "response storage is busy with active jobs, retry later").code("response_store_busy")
}

fn too_large() -> ApiError {
    ApiError::new(413, "the response and its history exceed --response-store-mb").code("response_too_large")
}

fn missing() -> ApiError {
    ApiError::new(404, "unknown or expired response ID").code("response_not_found")
}

impl Store {
    /// Total stored responses and the serialized bytes charged to the budget.
    pub(in crate::server) fn usage(&self) -> (usize, usize) {
        let entries = self.0.lock().unwrap_or_else(|e| e.into_inner());
        (entries.queue.len(), entries.bytes)
    }

    fn slot(&self) -> ApiResult<Slot> {
        let used = self.1.fetch_add(1, Ordering::Relaxed);
        let slot = Slot(self.1.clone());
        if used >= WORKERS {
            return Err(busy());
        }
        Ok(slot)
    }

    fn insert(&self, entry: Entry, limit: usize) -> ApiResult<Arc<Entry>> {
        self.put(entry, limit, None)
    }

    /// Atomically insert, or publish only if the same active job is
    /// still present. Cancellation and completion race to one final result.
    /// Deletion is final. Never evict an active entry to admit a new one.
    fn put(&self, entry: Entry, limit: usize, replace: Option<(&Arc<Entry>, &str)>) -> ApiResult<Arc<Entry>> {
        let size = entry.size();
        let mut entries = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let mut freed = 0;
        let mut old = None;
        if let Some((job, _)) = replace {
            let i = entries
                .queue
                .iter()
                .rposition(|e| e.id == job.id && e.owner == job.owner)
                .ok_or_else(missing)?;
            if !Arc::ptr_eq(&entries.queue[i], job) {
                return Ok(entries.queue[i].clone());
            }
            freed = job.size();
            old = Some(i);
        }
        if size > limit {
            return Err(too_large());
        }
        // Check capacity before removing anything. A refused write must
        // neither evict history nor lose the placeholder it was replacing.
        let space = limit - size;
        if entries.bytes - freed > space {
            let active: usize = entries.queue.iter().filter(|e| e.task.is_some()).map(|e| e.size()).sum();
            if active - freed > space {
                return Err(busy());
            }
        }
        if let Some(i) = old {
            entries.queue.remove(i);
            entries.bytes -= freed;
        }
        while entries.bytes > space || entries.queue.len() >= 4096 {
            let i = entries.queue.iter().position(|e| e.task.is_none()).ok_or_else(busy)?;
            entries.bytes -= entries.queue.remove(i).unwrap().size();
        }
        let entry = Arc::new(entry);
        entries.bytes += size;
        entries.queue.push_back(entry.clone());
        drop(entries);
        // Only the writer that actually installed the terminal result
        // reaches this point. A concurrent cancellation can win instead.
        if let Some((active, status)) = replace {
            active.notify(status);
        }
        Ok(entry)
    }

    fn find(&self, owner: &Owner, id: &str, delete: bool) -> ApiResult<Arc<Entry>> {
        let mut entries = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let index = entries
            .queue
            .iter()
            .rposition(|e| e.id == id && e.owner == *owner)
            .ok_or_else(missing)?;
        if delete {
            let entry = entries.queue.remove(index).unwrap();
            entries.bytes -= entry.size();
            Ok(entry)
        } else {
            Ok(entries.queue[index].clone())
        }
    }
}

/// Called after the API has authenticated the request. A shared credential
/// between peers does not identify the client. A keyless client must be local.
pub(in crate::server) fn owner(api: &Api, req: &ApiRequest) -> ApiResult<Owner> {
    let key = req.bearer();
    if req.forwarded.is_some()
        || req.cluster.is_some()
        || !(api.local(req) || (!key.is_empty() && (api.key_needed() || api.checked_key(key).is_some())))
    {
        return Err(ApiError::new(403, "response storage needs a direct, authenticated request or a local client").code("forbidden"));
    }
    Ok(keys::hash_of(key))
}

/// The same eligibility check as a direct request to store a response.
pub(in crate::server) fn available(api: &Api, req: &ApiRequest) -> bool {
    api.opts.response_store > 0 && owner(api, req).is_ok()
}

pub(in crate::server) fn route(api: &Api, req: &ApiRequest, id: &str) -> ApiResult<Output> {
    let items = id.strip_suffix("/input_items");
    let cancel = id.strip_suffix("/cancel");
    let id = items.or(cancel).unwrap_or(id);
    let delete = req.method.eq_ignore_ascii_case("DELETE");
    if cancel.is_some() {
        if !req.method.eq_ignore_ascii_case("POST") {
            return Err(ApiError::new(405, "cancelling a background response takes POST"));
        }
        let entry = api.responses.find(&owner(api, req)?, id, false)?;
        let mut response = entry.json()?;
        if response["background"] != true {
            return Err(ApiError::bad("only background responses can be cancelled").param("response_id"));
        }
        let result = if let Some(task) = &entry.task {
            response["status"] = "cancelled".into();
            let result = entry.publish(api, &response)?;
            task.cancel();
            result
        } else {
            entry
        };
        return Ok(Output::Full(result.reply()?));
    }
    if items.is_some() && !req.method.eq_ignore_ascii_case("GET") {
        return Err(ApiError::new(405, "response input items take GET"));
    }
    if !delete && !req.method.eq_ignore_ascii_case("GET") {
        return Err(ApiError::new(405, "a stored response takes GET or DELETE"));
    }
    if api.opts.response_store == 0 {
        return Err(missing());
    }
    let entry = api.responses.find(&owner(api, req)?, id, delete)?;
    Ok(Output::Full(if items.is_some() {
        input_page(&entry, req)?
    } else if delete {
        if let Some(task) = &entry.task {
            task.cancel();
            entry.notify("cancelled");
        }
        ApiResponse::json(200, &json!({"id":id,"object":"response.deleted","deleted":true}))
    } else {
        entry.reply()?
    }))
}

/// Assign cursors in chronological order, before sorting or taking a page.
/// Keep model-issued IDs and disambiguate repeated client-supplied IDs.
fn input_page(entry: &Entry, req: &ApiRequest) -> ApiResult<ApiResponse> {
    let reverse = match req.query_param("order").as_deref() {
        Some("asc") => false,
        Some("desc") | None => true,
        _ => return Err(ApiError::bad("order must be asc or desc").param("order")),
    };
    let limit = match req.query_param("limit") {
        None => 20,
        Some(s) => s
            .parse::<usize>()
            .ok()
            .filter(|n| (1..=100).contains(n))
            .ok_or_else(|| ApiError::bad("limit must be from 1 to 100").param("limit"))?,
    };
    let mut items: Vec<Value> = serde_json::from_slice(&entry.input).map_err(|e| ApiError::internal(e.into()))?;
    let mut seen = HashSet::new();
    for (index, item) in items.iter_mut().enumerate() {
        if !item["id"].as_str().is_some_and(|s| !s.is_empty() && seen.insert(s.to_owned())) {
            let prefix = match item["type"].as_str() {
                Some("function_call") => "fc",
                Some("function_call_output") => "fco",
                Some("reasoning") => "rs",
                _ => "msg",
            };
            let id = format!("{prefix}_{}_{index:x}", entry.id);
            seen.insert(id.clone());
            item["id"] = id.into();
        }
    }
    if reverse {
        items.reverse();
    }
    let offset = match req.query_param("after") {
        None => 0,
        Some(id) => {
            items
                .iter()
                .position(|v| v["id"] == id)
                .ok_or_else(|| ApiError::bad("after must name an input item of this response").param("after"))?
                + 1
        }
    };
    let has_more = items.len() - offset > limit;
    let mut page: Vec<_> = items.into_iter().skip(offset).take(limit).collect();
    for item in &mut page {
        returned_item(item);
    }
    Ok(ApiResponse::json(
        200,
        &json!({
            "object":"list", "first_id":page.first().map(|i| &i["id"]), "last_id":page.last().map(|i| &i["id"]),
            "data":page, "has_more":has_more
        }),
    ))
}

/// Expand shorthand text messages for the SDK's returned-item schema.
/// Leave the original stored input untouched for future continuations.
fn returned_item(item: &mut Value) {
    if item["type"].is_null() {
        item["type"] = "message".into();
    }
    if item["status"].is_null() {
        item["status"] = "completed".into();
    }
    match item["type"].as_str() {
        Some("message") => {
            let assistant = item["role"] == "assistant";
            if item["content"].is_string() {
                let text = item["content"].take();
                item["content"] = json!([{"type":"text","text":text}]);
            }
            for p in item["content"].as_array_mut().into_iter().flatten() {
                if p["type"].is_null() || matches!(p["type"].as_str(), Some("text" | "input_text")) {
                    if assistant {
                        *p = text_part(p["text"].as_str().unwrap_or_default(), &[]);
                    } else {
                        p["type"] = "input_text".into();
                    }
                } else if matches!(p["type"].as_str(), Some("input_image" | "image_url")) {
                    p["type"] = "input_image".into();
                    let src = if p["image_url"].is_null() { "image" } else { "image_url" };
                    let mut url = p[src].take();
                    if p["detail"].is_null() {
                        p["detail"] = url.get("detail").cloned().unwrap_or_else(|| "auto".into());
                    }
                    p["image_url"] = if url.is_object() { url["url"].take() } else { url };
                }
            }
        }
        Some("function_call") if item["arguments"].is_object() => {
            item["arguments"] = item["arguments"].to_string().into();
        }
        Some("reasoning") if item["summary"].is_null() => item["summary"] = json!([]),
        _ => {}
    }
}

/// A stateful request must run on the server the client addressed. Avoid
/// examining bodies during peer selection on the ordinary single-server path.
pub(in crate::server) fn local(req: &ApiRequest, path: &str) -> bool {
    #[derive(serde::Deserialize)]
    struct Fields {
        store: Option<bool>,
        background: Option<bool>,
        previous_response_id: Option<String>,
    }
    matches!(path, "/v1/responses" | "/v1/responses/input_tokens")
        && !serde_json::from_slice::<Fields>(&req.body)
            .is_ok_and(|f| f.store != Some(true) && f.background != Some(true) && f.previous_response_id.is_none())
}

pub(super) struct Pending {
    owner: Owner,
    input: Box<[u8]>,
}

fn input_items(body: &mut Value) -> ApiResult<Vec<Value>> {
    match body["input"].take() {
        Value::String(text) => Ok(vec![json!({"role":"user","content":text})]),
        Value::Array(items) if !items.is_empty() => Ok(items),
        _ => Err(input_error("expected text or a nonempty list of input items")),
    }
}

/// Resolve image defaults before saving new inputs so a continuation's
/// settings cannot change the visual tokens of earlier turns.
pub(super) fn keep_image_settings(body: &mut Value) -> ApiResult<()> {
    let pan = boolean(body, "pan_and_scan")?.unwrap_or(false);
    let budget = super::super::image_budget(body)?.unwrap_or(0);
    for item in body.get_mut("input").and_then(Value::as_array_mut).into_iter().flatten() {
        if item["role"] == "user"
            && item["content"].as_array().is_some_and(|parts| {
                // A file part can be an image too. Leave file decoding
                // to chat parsing, which ignores these fields for text.
                parts.iter().any(|p| {
                    matches!(
                        p["type"].as_str(),
                        Some("input_image" | "image_url" | "image" | "input_file" | "file")
                    )
                })
            })
        {
            if item["pan_and_scan"].is_null() {
                item["pan_and_scan"] = pan.into();
            }
            if item["max_soft_tokens"].is_null() {
                item["max_soft_tokens"] = budget.into();
            }
        }
    }
    Ok(())
}

/// Expand only the items, never the old instructions, model or sampling
/// settings. Re-validate tool pairs and media together with the new input.
pub(super) fn prepare(api: &Api, req: &ApiRequest, body: &mut Value, count: bool) -> ApiResult<Option<Pending>> {
    let store = boolean(body, "store")?.unwrap_or(false);
    if !store && string(body, "previous_response_id")?.is_none() {
        return Ok(None);
    }
    let limit = api.opts.response_store;
    if limit == 0 {
        let param = if store { "store" } else { "previous_response_id" };
        return Err(ApiError::bad("response storage is disabled (enable with --response-store-mb or send history in input)").param(param));
    }
    keep_image_settings(body)?;
    let owner = owner(api, req)?;
    if let Some(id) = string(body, "previous_response_id")? {
        let entry = api.responses.find(&owner, id, false).map_err(|e| e.param("previous_response_id"))?;
        #[derive(serde::Deserialize)]
        struct Reply {
            output: Vec<Value>,
            status: String,
        }
        let reply: Reply = serde_json::from_slice(&entry.response).map_err(|e| ApiError::internal(e.into()))?;
        if !matches!(reply.status.as_str(), "completed" | "incomplete") {
            return Err(ApiError::new(409, format!("previous response is {}", reply.status))
                .code("response_not_ready")
                .param("previous_response_id"));
        }
        let mut items: Vec<Value> = serde_json::from_slice(&entry.input).map_err(|e| ApiError::internal(e.into()))?;
        items.extend(reply.output);
        items.extend(input_items(body)?);
        body["input"] = Value::Array(items);
        if serde_json::to_vec(body).map_err(|e| ApiError::internal(e.into()))?.len() > api.opts.max_body {
            return Err(ApiError::new(413, "expanded response history exceeds --max-body-mb").code("request_too_large"));
        }
    }
    if !store || count {
        return Ok(None);
    }
    if body["input"].is_string() {
        body["input"] = Value::Array(input_items(body)?);
    }
    let input = serde_json::to_vec(&body["input"])
        .map_err(|e| ApiError::internal(e.into()))?
        .into_boxed_slice();
    if input.len() >= limit {
        return Err(too_large());
    }
    Ok(Some(Pending { owner, input }))
}

pub(super) fn response_id(api: &Api, pending: &Option<Pending>) -> String {
    if pending.is_none() {
        return api.new_id("resp_");
    }
    let mut bytes = [0u8; 16];
    OsRng.fill_bytes(&mut bytes);
    format!("resp_{:032x}", u128::from_le_bytes(bytes))
}

pub(super) fn save(api: &Api, pending: Option<Pending>, id: &str, response: &Value) -> ApiResult<()> {
    let Some(Pending { owner, input }) = pending else { return Ok(()) };
    let response = serde_json::to_vec(response)
        .map_err(|e| ApiError::internal(e.into()))?
        .into_boxed_slice();
    api.responses
        .insert(
            Entry {
                owner,
                input: input.into(),
                response,
                task: None,
                callback: Default::default(),
                receipt: None,
                id: id.to_owned(),
            },
            api.opts.response_store,
        )
        .map(|_| ())
}

impl Entry {
    // Do not add mutable notification status to stored conversation data.
    fn reply(&self) -> ApiResult<ApiResponse> {
        if let Some(receipt) = &self.receipt {
            let mut v = self.json()?;
            v["callback_status"] = receipt.status().into();
            return Ok(ApiResponse::json(200, &v));
        }
        Ok(ApiResponse::new(200, "application/json", self.response.to_vec()))
    }

    fn json(&self) -> ApiResult<Value> {
        serde_json::from_slice(&self.response).map_err(|e| ApiError::internal(e.into()))
    }

    fn publish(self: &Arc<Self>, api: &Api, response: &Value) -> ApiResult<Arc<Self>> {
        api.responses.put(
            Entry {
                owner: self.owner,
                id: self.id.clone(),
                input: self.input.clone(),
                response: serde_json::to_vec(response)
                    .map_err(|e| ApiError::internal(e.into()))?
                    .into_boxed_slice(),
                task: None,
                callback: Default::default(),
                receipt: self.receipt.clone(),
            },
            api.opts.response_store,
            Some((self, response["status"].as_str().unwrap_or("failed"))),
        )
    }

    // Build failures from the original, small envelope. Keep a terminal
    // status even if the *result* could not fit into the remaining budget.
    fn failed(self: &Arc<Self>, api: &Api, err: &ApiError, cancelled: bool) {
        let Ok(mut response) = self.json() else { return };
        if cancelled {
            response["status"] = "cancelled".into();
        } else {
            response["status"] = "failed".into();
            let mut error = json!({"code":err.code.unwrap_or("server_error"),"message":err.message});
            if error.to_string().len() > 900 {
                error = json!({"code":"server_error","message":"Background response failed. The error was too long to store."});
            }
            response["error"] = error;
        }
        // A simultaneous DELETE may have removed the job.
        let _ = self.publish(api, &response);
    }
}

/// Validate and resolve the model on the original request. Only generation
/// outlives the HTTP connection. Keep the same no-fetch policy, session and
/// conversation time, without retaining a raw Authorization header.
pub(super) fn start(
    api: &Arc<Api>,
    client: &ApiRequest,
    pending: Pending,
    id: String,
    req: ChatRequest,
    mut response: Value,
    callback: Option<callback::Ticket>,
) -> ApiResult<Output> {
    let slot = api.responses.slot()?;
    let mut reg = api.activity.start(
        "chat",
        "/v1/responses",
        Some(req.model.clone()),
        client.peer.clone(),
        client.user_agent.clone(),
        None,
    );
    reg.task.set_conversation_time(activity::conversation_time());
    let entry = api.responses.insert(
        Entry {
            id: id.clone(),
            owner: pending.owner,
            input: pending.input.into(),
            task: Some(reg.task.clone()),
            receipt: callback.as_ref().map(|t| t.receipt.clone()),
            callback: Mutex::new(callback.map(Box::new)),
            response: serde_json::to_vec(&response)
                .map_err(|e| ApiError::internal(e.into()))?
                .into_boxed_slice(),
        },
        api.opts.response_store,
    )?;
    response["status"] = "queued".into();
    if let Some(receipt) = &entry.receipt {
        response["callback_status"] = receipt.status().into();
    }
    let initial = ApiResponse::json(200, &response);
    response.as_object_mut().unwrap().remove("callback_status");
    let server = api.clone();
    let job = entry.clone();
    let local = keys::no_fetch_now();
    let spawn = std::thread::Builder::new().name("oxinfer-response".into()).spawn(move || {
        let _slot = slot;
        let _scope = activity::enter(&reg.task);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if reg.task.cancelled() {
                return Err(activity::cancelled_error());
            }
            keys::no_fetch_if(local, || super::generate_response(&server, &req, &id, &mut response))?;
            if reg.task.cancelled() {
                return Err(activity::cancelled_error());
            }
            job.publish(&server, &response)?;
            Ok(())
        }))
        .unwrap_or_else(|panic| Err(crate::server::panic_error(panic)));
        match result {
            Ok(()) => reg.finish("ok", Some(200)),
            Err(e) => {
                let cancel = reg.task.cancelled();
                let e = if local && keys::stopped_fetch(&e) {
                    keys::not_available(&req.model, &e.message)
                } else {
                    e
                };
                job.failed(&server, &e, cancel);
                if !cancel {
                    reg.finish("error", Some(e.status));
                }
            }
        }
    });
    if let Err(e) = spawn {
        let _ = api.responses.find(&entry.owner, &entry.id, true);
        return Err(ApiError::internal(e.into()));
    }
    Ok(Output::Full(initial))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn responses_store_evicts_whole_entries_and_reclaims_deleted_bytes() {
        let store = Store::default();
        let entry = |id: &str, len| Entry {
            id: id.to_string(),
            owner: [1; 32],
            input: vec![0; len].into(),
            task: None,
            callback: Default::default(),
            receipt: None,
            response: vec![1; 5].into_boxed_slice(),
        };
        let lookup = |id| store.find(&[1; 32], id, false).is_ok();
        store.insert(entry("a", 10), 25).unwrap();
        store.insert(entry("b", 5), 25).unwrap();
        assert!(lookup("a") && lookup("b"));
        assert!(store.insert(entry("oversize", 21), 25).is_err());
        assert!(lookup("a") && lookup("b"));
        store.insert(entry("c", 5), 25).unwrap();
        assert!(!lookup("a") && lookup("b") && lookup("c"));
        assert!(store.find(&[2; 32], "b", true).is_err());
        assert!(store.find(&[1; 32], "c", true).is_ok());
        store.insert(entry("d", 10), 25).unwrap();
        assert!(lookup("b") && !lookup("c") && lookup("d"));
        store.insert(entry("e", 20), 25).unwrap();
        assert!(!lookup("b") && !lookup("d") && lookup("e"));
    }

    #[test]
    fn background_storage_reserves_capacity_and_rejects_late_writes() {
        use crate::server::ServerOptions;
        let opts = ServerOptions::from_pairs("response_store_mb=1; keys_dir=none; prompt_cache=none; api_key=k; log=0").unwrap();
        let api = Api::new(opts).unwrap();
        let store = &api.responses;
        let mut request = ApiRequest::post_json("/v1/responses", r#"{"background":true,"input":"hello"}"#);
        request.authorization = Some("Bearer k".to_string());
        assert!(local(&request, "/v1/responses"));
        let owner = owner(&api, &request).unwrap();
        let slots = (0..WORKERS).map(|_| store.slot().unwrap()).collect::<Vec<_>>();
        assert_eq!(store.slot().err().unwrap().status, 429);
        drop(slots);
        assert!(store.slot().is_ok());
        let entry = |id: &str, n, task| Entry {
            owner,
            id: id.into(),
            input: format!("[{}]", " ".repeat(n)).into_bytes().into(),
            response: br#"{"background":true,"status":"in_progress","output":[]}"#.as_slice().into(),
            task,
            callback: Default::default(),
            receipt: None,
        };
        let callbacks = api.callbacks.capture();
        let notify = |mut job: Entry| {
            let ticket = api
                .callbacks
                .take(&mut json!({"callback_url":"https://hooks.example/status"}))
                .unwrap()
                .unwrap();
            job.receipt = Some(ticket.receipt.clone());
            job.callback = Mutex::new(Some(Box::new(ticket)));
            job
        };
        let reg = || api.activity.start("chat", "/v1/responses", None, None, None, None);
        let pending = reg();
        let que = store
            .insert(notify(entry("resp_1", 100, Some(pending.task.clone()))), 1500)
            .unwrap();
        store.insert(entry("resp_2", 80, None), 1500).unwrap();
        // Cannot fit even by evicting all completed items. Neither entry is lost.
        let full = store.insert(entry("resp_3", 800, None), 1500).err().unwrap();
        assert_eq!(full.status, 429);
        assert_eq!(store.usage().0, 2);
        store.insert(entry("resp_4", 250, None), 1500).unwrap();
        assert!(store.find(&owner, "resp_2", false).is_err());
        assert!(store.find(&owner, "resp_1", false).is_ok());
        assert!(store.find(&[0; 32], "resp_1", true).is_err());
        let next = || json!({"input":"next","previous_response_id":"resp_1"});
        assert_eq!(prepare(&api, &request, &mut next(), false).err().unwrap().status, 409);
        route(&api, &request, "resp_1/cancel").unwrap();
        route(&api, &request, "resp_1/cancel").unwrap();
        assert!(pending.task.cancelled());
        let completed = json!({"status":"completed","output":[]});
        assert_eq!(que.publish(&api, &completed).unwrap().json().unwrap()["status"], "cancelled");
        assert_eq!(prepare(&api, &request, &mut next(), false).err().unwrap().status, 409);
        let deleted = reg();
        let job = store.insert(notify(entry("resp_5", 10, Some(deleted.task.clone()))), 4096).unwrap();
        request.method = "DELETE".into();
        route(&api, &request, "resp_5").unwrap();
        assert!(deleted.task.cancelled());
        assert_eq!(job.publish(&api, &completed).err().unwrap().status, 404);
        assert!(store.find(&owner, "resp_5", false).is_err());
        let large = reg();
        let job = store.insert(notify(entry("resp_6", 0, Some(large.task.clone()))), 4096).unwrap();
        let err = job.publish(&api, &json!({"output":"a".repeat(1<<20)})).err().unwrap();
        job.failed(&api, &err, false);
        let result = store.find(&owner, "resp_6", false).unwrap().json().unwrap();
        assert_eq!(result["status"], "failed");
        assert_eq!(result["error"]["code"], "response_too_large");
        let last = reg();
        let job = store.insert(notify(entry("resp_7", 0, Some(last.task.clone()))), 4096).unwrap();
        job.publish(&api, &completed).unwrap();
        for (id, status) in [
            ("resp_1", "cancelled"),
            ("resp_5", "cancelled"),
            ("resp_6", "failed"),
            ("resp_7", "completed"),
        ] {
            let event = callbacks.next();
            assert_eq!(event["id"], id);
            assert_eq!(event["status"], status);
            assert_eq!(event["status_url"], format!("/v1/responses/{id}"));
            assert!(event.get("error").is_none());
            if id != "resp_5" {
                let stored = store.find(&owner, id, false).unwrap();
                let public: Value = serde_json::from_slice(&stored.reply().unwrap().body).unwrap();
                assert_eq!(public["callback_status"], "delivered");
                assert!(stored.json().unwrap().get("callback_status").is_none());
            }
        }
        assert!(callbacks.empty());
    }

    #[test]
    fn responses_store_limits_and_forwarding() {
        use crate::server::ServerOptions;
        assert_eq!(ServerOptions::default().response_store, 0);
        let mut opts = ServerOptions::from_pairs("response_store_mb=2; keys_dir=none; prompt_cache=none; api_key=k; log=0").unwrap();
        assert_eq!(opts.response_store, 2 << 20);
        assert!(opts.set("response_store_mb", "-1").is_err());
        assert!(opts.set("response_store_mb", &usize::MAX.to_string()).is_err());
        let api = Api::new(opts).unwrap();
        let path = "/v1/responses";
        let mut req = ApiRequest::post_json(path, r#"{"model":"m","store":true,"input":"hi"}"#);
        req.authorization = Some("Bearer k".to_owned());
        assert!(local(&req, path));
        assert!(owner(&api, &req).is_ok());
        req.forwarded = Some("forward".to_string());
        assert_eq!(owner(&api, &req).unwrap_err().status, 403);
        req.forwarded = None;
        req.cluster = Some("other".to_string());
        assert_eq!(owner(&api, &req).unwrap_err().status, 403);
        assert!(!local(&ApiRequest::post_json(path, r#"{"store":false,"input":"hi"}"#), path));
        assert!(local(
            &ApiRequest::post_json(path, r#"{"previous_response_id":"resp_1"}"#),
            "/v1/responses/input_tokens"
        ));
    }
}
