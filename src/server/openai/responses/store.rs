//! Per-server Responses history. The budget covers serialized input and reply
//! bytes, including media, tool arguments, reasoning and log probabilities.
//! A child owns its full history, so eviction can't break a later continuation.

use super::*;
use crate::server::{ApiRequest, keys};
use purecrypto::rng::{OsRng, RngCore};
use std::collections::VecDeque;
use std::sync::Mutex;

type Owner = [u8; 32];

struct Entry {
    owner: Owner,
    id: String,
    input: Box<[u8]>,
    response: Box<[u8]>,
}

impl Entry {
    fn size(&self) -> usize {
        self.input.len() + self.response.len()
    }
}

#[derive(Default)]
struct Entries {
    bytes: usize,
    queue: VecDeque<Arc<Entry>>,
}

#[derive(Default)]
pub(in crate::server) struct Store(Mutex<Entries>);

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

    fn insert(&self, entry: Entry, limit: usize) -> ApiResult<()> {
        let size = entry.size();
        if size > limit {
            return Err(too_large());
        }
        let mut entries = self.0.lock().unwrap_or_else(|e| e.into_inner());
        // Also bound the overhead of small entries. Never hold the lock
        // while encoding, parsing or returning the response to the client.
        while entries.bytes > limit - size || entries.queue.len() >= 4096 {
            entries.bytes -= entries.queue.pop_front().unwrap().size();
        }
        entries.bytes += size;
        entries.queue.push_back(Arc::new(entry));
        Ok(())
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
fn owner(api: &Api, req: &ApiRequest) -> ApiResult<Owner> {
    let key = req.bearer();
    if req.forwarded.is_some()
        || req.cluster.is_some()
        || !(api.local(req) || (!key.is_empty() && (api.key_needed() || api.checked_key(key).is_some())))
    {
        return Err(ApiError::new(403, "response storage needs a direct, authenticated request or a local client").code("forbidden"));
    }
    Ok(keys::hash_of(key))
}

pub(in crate::server) fn route(api: &Api, req: &ApiRequest, id: &str) -> ApiResult<Output> {
    let items = id.strip_suffix("/input_items");
    let id = items.unwrap_or(id);
    let delete = req.method.eq_ignore_ascii_case("DELETE");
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
        ApiResponse::json(200, &json!({"id":id,"object":"response.deleted","deleted":true}))
    } else {
        ApiResponse::new(200, "application/json", entry.response.to_vec())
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
        previous_response_id: Option<String>,
    }
    matches!(path, "/v1/responses" | "/v1/responses/input_tokens")
        && !serde_json::from_slice::<Fields>(&req.body).is_ok_and(|f| f.store != Some(true) && f.previous_response_id.is_none())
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

/// Expand only the items, never the old instructions, model or sampling
/// settings. Re-validate tool pairs and media together with the new input.
pub(super) fn prepare(api: &Api, req: &ApiRequest, body: &mut Value, count: bool) -> ApiResult<Option<Pending>> {
    let store = boolean(body, "store")?.unwrap_or(false);
    let previous = string(body, "previous_response_id")?;
    if !store && previous.is_none() {
        return Ok(None);
    }
    let limit = api.opts.response_store;
    if limit == 0 {
        let param = if store { "store" } else { "previous_response_id" };
        return Err(ApiError::bad("response storage is disabled (enable with --response-store-mb or send history in input)").param(param));
    }
    let owner = owner(api, req)?;
    if let Some(id) = previous {
        let entry = api.responses.find(&owner, id, false).map_err(|e| e.param("previous_response_id"))?;
        let mut items: Vec<Value> = serde_json::from_slice(&entry.input).map_err(|e| ApiError::internal(e.into()))?;
        #[derive(serde::Deserialize)]
        struct Reply {
            output: Vec<Value>,
        }
        let reply: Reply = serde_json::from_slice(&entry.response).map_err(|e| ApiError::internal(e.into()))?;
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
    api.responses.insert(
        Entry {
            owner,
            input,
            response,
            id: id.to_owned(),
        },
        api.opts.response_store,
    )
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
            input: vec![0; len].into_boxed_slice(),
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
