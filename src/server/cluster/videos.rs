//! A video job runs on one member for its whole lifetime. Only a verified
//! cluster link can supply the owner's digest and the no-download policy.
use super::{Api, ApiError, ApiRequest, ApiResponse, ApiResult, Output, files, ident, lock, peer};
use crate::server::{keys, openai::responses::store, requested_model, video};
use std::sync::Arc;

pub(super) const INTERNAL: &str = "/v1/cluster/videos/";

pub(in crate::server) fn new_id(api: &Api) -> String {
    match files::node(api) {
        Some(node) => format!("video_{node}_{}", ident::hex(&super::random_seed()[..16])),
        None => api.new_id("video_"),
    }
}

fn hex(s: &str) -> bool {
    s.len() == 32 && s.bytes().all(|c| c.is_ascii_hexdigit())
}

pub(in crate::server) fn origin(rest: &str) -> Option<&str> {
    let id = rest.split('/').next()?;
    let (node, token) = id.strip_prefix("video_")?.split_once('_')?;
    (hex(node) && hex(token)).then_some(node)
}

fn restricted(api: &Api, req: &ApiRequest) -> bool {
    keys::no_fetch_now() || matches!(api.access(req), Ok(keys::Access::User))
}

/// Keep a usable local pipeline. Otherwise choose a member reporting this
/// model, preferring a loaded one. Never route a job through a static HTTP peer.
pub(in crate::server) fn worker(api: &Api, req: &ApiRequest) -> Option<String> {
    if !api.cluster.enabled() || req.cluster.is_some() || req.forwarded.is_some() {
        return None;
    }
    let model = requested_model(req)?;
    if api.joi(&model).is_some() || api.models.locally_available(&model) == Some(true) {
        return None;
    }
    let user = restricted(api, req);
    let members: Vec<_> = lock(&api.cluster.st)
        .members
        .iter()
        .map(|(id, m)| (id.clone(), m.peer.clone()))
        .collect();
    members
        .into_iter()
        .filter_map(|(id, p)| {
            if !p.is_up() {
                return None;
            }
            let info = p.snapshot()?;
            let m = info["models"]
                .as_array()?
                .iter()
                .find(|m| m["id"] == model && m["kind"] == "video")?;
            let loaded = m["loaded"] == true;
            let disk = loaded || m["on_disk"] == true;
            (disk || !user).then(|| (!loaded, !disk, m["requests"].as_u64().unwrap_or(0), id))
        })
        .min()
        .map(|(_, _, _, id)| id)
}

fn invalid() -> ApiError {
    ApiError::bad("invalid cluster video request")
}

fn check(req: &ApiRequest, to: &str, rest: &str) -> ApiResult<()> {
    let op = rest.split_once('/').map(|(_, op)| op);
    let get = req.method.eq_ignore_ascii_case("GET") || req.method.eq_ignore_ascii_case("HEAD");
    let post = req.method.eq_ignore_ascii_case("POST");
    if !hex(to) || (!rest.is_empty() && origin(rest) != Some(to)) {
        return Err(invalid());
    }
    match op {
        None if rest.is_empty() && (post || get) => Ok(()),
        None if !rest.is_empty() && (get || req.method.eq_ignore_ascii_case("DELETE")) => Ok(()),
        Some("content" | "events") if get => Ok(()),
        Some("cancel") if post => Ok(()),
        _ => Err(ApiError::new(405, "unsupported video operation")),
    }
}

pub(in crate::server) fn relay(api: &Api, req: &ApiRequest, to: &str, rest: &str) -> ApiResult<Output> {
    let owner = store::owner(api, req).map_err(|_| ApiError::new(403, "cluster video jobs need a direct API key or local client"))?;
    forward(api, req, to, rest, owner, restricted(api, req))
}

fn forward(api: &Api, req: &ApiRequest, to: &str, rest: &str, owner: [u8; 32], user: bool) -> ApiResult<Output> {
    check(req, to, rest)?;
    if !peer::moves_on(req.hops) || req.cluster.as_deref() == Some(to) {
        return Err(invalid());
    }
    let mut target = format!("{INTERNAL}{to}/{rest}");
    if rest.ends_with("/content")
        && let Some(v) = req.query_param("variant")
    {
        if !matches!(v.as_str(), "video" | "audio" | "wav" | "thumbnail" | "png") {
            return Err(ApiError::bad("expected video, audio or thumbnail").param("variant"));
        }
        target.push_str("?variant=");
        target.push_str(&v);
    }
    let hash = ident::hex(&owner);
    let hops = (req.hops + 1).to_string();
    let mut headers = vec![
        (files::OWNER, hash.as_str()),
        (peer::HOPS, hops.as_str()),
        (peer::FORWARDED, if user { "video/user" } else { "video/admin" }),
    ];
    if let Some(ct) = req.content_type.as_deref() {
        if ct.len() > (16 << 10) - 16 || ct.contains(['\r', '\n']) {
            return Err(invalid());
        }
        headers.push(("Content-Type", ct));
    }
    // Choose a direct, reverse or intermediate link before sending the body.
    // Do not replay a creation or a mutation once sent.
    let link = files::connect(api, to, req)?;
    let _tracked = api.cluster.track(link.tcp());
    let response = if rest.ends_with("/events") {
        peer::member_events(link, &target, &headers)
    } else {
        let cap = if rest.ends_with("/content") {
            1 << 30
        } else {
            api.opts.max_body.max(1 << 20)
        };
        peer::call_member(link, &req.method, &target, &headers, &req.body, cap).map(Output::Full)
    };
    response.map_err(|_| ApiError::new(502, "video member unavailable").code("peer_unavailable"))
}

pub(super) fn receive(api: &Arc<Api>, req: ApiRequest, auth: Option<&str>) -> ApiResult<Output> {
    if req.cluster.is_none() || !(1..=peer::MAX_HOPS).contains(&req.hops) {
        return Err(invalid());
    }
    let owner = auth
        .filter(|s| s.bytes().all(|c| c.is_ascii_hexdigit()))
        .and_then(ident::unhex::<32>)
        .ok_or_else(invalid)?;
    let user = match req.forwarded.as_deref() {
        Some("video/user") => true,
        Some("video/admin") => false,
        _ => return Err(invalid()),
    };
    let (to, rest) = req
        .path
        .strip_prefix(INTERNAL)
        .and_then(|s| s.split_once('/'))
        .ok_or_else(invalid)?;
    if req.body.len() > api.opts.max_body {
        return Err(ApiError::new(413, "video request too large").code("request_too_large"));
    }
    if files::node(api).as_deref() != Some(to) {
        return forward(api, &req, to, rest, owner, user);
    }
    check(&req, to, rest)?;
    if rest.is_empty() {
        if req.method.eq_ignore_ascii_case("GET") || req.method.eq_ignore_ascii_case("HEAD") {
            return Ok(Output::Full(ApiResponse::json(
                200,
                &serde_json::Value::Array(video::local_jobs(api, owner)),
            )));
        }
        if user {
            let model = requested_model(&req).ok_or_else(invalid)?;
            if api.joi(&model).is_none() && api.models.locally_available(&model) != Some(true) {
                return Err(keys::not_available(&model, "the video worker does not have it on disk"));
            }
        }
        keys::no_fetch_if(user, || video::create_local(api, &req, owner))
    } else {
        video::local(api, &req, rest, owner)
    }
}
