//! A temporary file stays on the member that created it. Only the HTTP
//! parser on a mutual TLS cluster link dispatches the internal file route.
//! Forward the opaque query or the authenticated owner's digest, never a key.

use super::{Api, ApiError, ApiRequest, ApiResult, Link, Output, ident, lock, peer};
use crate::server::files as store;
use serde_json::Value;
use std::sync::Arc;

pub(super) const INTERNAL: &str = "/v1/cluster/files/";
pub(super) const OWNER: &str = "x-oxinfer-file-owner";
const PUBLIC: &str = "/v1/files/";

pub(crate) fn node(api: &Api) -> Option<String> {
    let st = lock(&api.cluster.st);
    st.enabled.then(|| st.ident.node_id.clone())
}

fn invalid() -> ApiError {
    ApiError::bad("invalid cluster file request")
}

fn unavailable() -> ApiError {
    ApiError::new(502, "cluster member unavailable").code("peer_unavailable")
}

/// Return the node id and the suffix to send. Validate the entire request
/// target before writing anything on a member's HTTP connection.
fn address(req: &ApiRequest) -> ApiResult<(&str, &str)> {
    let suffix = req
        .path
        .strip_prefix(PUBLIC)
        .or_else(|| req.path.strip_prefix("/files/"))
        .ok_or_else(invalid)?;
    let (id, content) = suffix.strip_suffix("/content").map_or((suffix, false), |id| (id, true));
    let (node, random) = id.strip_prefix("file-").and_then(|s| s.split_once('_')).ok_or_else(invalid)?;
    let hex = |s: &str| s.len() == 32 && s.bytes().all(|c| c.is_ascii_hexdigit());
    if !hex(node) || !hex(random) {
        return Err(invalid());
    }
    let alternate = if content { "PUT" } else { "DELETE" };
    if !req.method.eq_ignore_ascii_case("GET") && !req.method.eq_ignore_ascii_case(alternate) {
        return Err(ApiError::new(405, "unsupported file method"));
    }
    // The cluster parser accepts at most 16 KiB per request or header line.
    if req.query.len() > (16 << 10) - 128
        || !req.query.bytes().all(|b| b.is_ascii_graphic())
        || req
            .content_type
            .as_ref()
            .is_some_and(|s| s.len() > (16 << 10) - 16 || s.contains(['\r', '\n']))
    {
        return Err(invalid());
    }
    Ok((node, suffix))
}

/// Two clients behind NAT may only reach one another through a third
/// member. Use a member advertising an actual link to the destination.
/// Select it before sending the body and never replay a PUT or DELETE.
pub(super) fn connect(api: &Api, to: &str, req: &ApiRequest) -> ApiResult<Link> {
    let dial = |id: &str| api.cluster.dial(id, "http", &Value::Null);
    match dial(to) {
        Ok(link) => return Ok(link),
        Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied || !peer::moves_on(req.hops + 1) => return Err(unavailable()),
        Err(_) => {}
    }
    let peers: Vec<_> = lock(&api.cluster.st)
        .members
        .iter()
        .filter(|(id, _)| id.as_str() != to && Some(id.as_str()) != req.cluster.as_deref())
        .map(|(id, m)| (id.clone(), m.peer.clone()))
        .collect();
    for (via, p) in peers {
        if p.is_up()
            && p.snapshot()
                .is_some_and(|v| v["links"].as_array().is_some_and(|links| links.iter().any(|l| l["id"] == to)))
            && let Ok(link) = dial(&via)
        {
            return Ok(link);
        }
    }
    Err(unavailable())
}

/// Pass a file operation over a cluster link. No addresses or HTTP headers
/// supplied by the client choose the next member.
pub(crate) fn relay(api: &Arc<Api>, req: &ApiRequest, node: &str, owner: Option<[u8; 32]>) -> ApiResult<Output> {
    let (to, suffix) = address(req)?;
    if to != node || !peer::moves_on(req.hops) || req.cluster.as_deref() == Some(to) {
        return Err(invalid());
    }
    if req.body.len() > api.opts.max_body.min(store::MAX_BYTES) {
        return Err(ApiError::new(413, "file too large").code("request_too_large"));
    }
    let mut target = format!("{INTERNAL}{suffix}");
    if !req.query.is_empty() {
        target.push('?');
        target.push_str(&req.query);
    }
    let auth = owner.map_or_else(|| "signed".to_string(), |hash| ident::hex(&hash));
    let hops = (req.hops + 1).to_string();
    let mut headers = vec![(OWNER, auth.as_str()), (peer::HOPS, hops.as_str())];
    if let Some(ct) = req.content_type.as_deref() {
        headers.push(("Content-Type", ct));
    }
    let link = connect(api, to, req)?;
    let _tracked = api.cluster.track(link.tcp());
    peer::call_member(link, &req.method, &target, &headers, &req.body, store::MAX_BYTES)
        .map(Output::Full)
        .map_err(|_| unavailable())
}

/// Called exclusively from Cluster::serve_http. Keep the original body
/// allocation, including for a relay through an intermediate member.
pub(super) fn receive(api: &Arc<Api>, mut req: ApiRequest, auth: Option<&str>) -> ApiResult<Output> {
    if req.cluster.is_none() || !(1..=peer::MAX_HOPS).contains(&req.hops) {
        return Err(invalid());
    }
    let owner = match auth {
        Some("signed") => None,
        Some(s) if s.bytes().all(|b| b.is_ascii_hexdigit()) => Some(ident::unhex::<32>(s).ok_or_else(invalid)?),
        _ => return Err(invalid()),
    };
    req.path = format!("{PUBLIC}{}", req.path.strip_prefix(INTERNAL).ok_or_else(invalid)?);
    let (to, _) = address(&req)?;
    if req.body.len() > api.opts.max_body.min(store::MAX_BYTES) {
        return Err(ApiError::new(413, "file too large").code("request_too_large"));
    }
    if to == node(api).ok_or_else(unavailable)? {
        store::local(api, &req, owner)
    } else {
        relay(api, &req, to, owner)
    }
}
