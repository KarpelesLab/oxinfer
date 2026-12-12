//! `POST /v1/systemone`: Clef-2's typed decisions (the Jev / SystemOne request and response
//! bodies, see [`crate::clef`]).

use super::media::{TempFiles, to_file};
use super::registry::Kind;
use super::{Api, ApiError, ApiResponse, ApiResult, Output};
use serde_json::Value;
use std::sync::Arc;

/// The request's `images` and `videos` (`data:` and `http(s)://` URLs, or paths where the server
/// allows them) as the files the engine reads.
fn localize(api: &Api, body: &Value, temp: &mut TempFiles) -> ApiResult<Value> {
    let mut body = body.clone();
    for key in ["images", "videos"] {
        let Some(list) = body.get(key).filter(|v| !v.is_null()) else {
            continue;
        };
        let list = list
            .as_array()
            .ok_or_else(|| ApiError::bad(format!("{key} must be a list of strings")).param(key))?;
        let mut out = Vec::with_capacity(list.len());
        for u in list {
            let u = u
                .as_str()
                .ok_or_else(|| ApiError::bad(format!("{key} must be a list of strings")).param(key))?;
            out.push(Value::String(to_file(api, u, temp)?.to_string_lossy().into_owned()));
        }
        body[key] = Value::Array(out);
    }
    Ok(body)
}

/// `POST /v1/systemone`: `model`, `state`, `questions`, optional `images` and `videos`; the
/// response has `model`, `answers` (question ID -> answer) and `usage`.
pub(super) fn systemone(api: &Arc<Api>, body: &Value) -> ApiResult<Output> {
    let model = body
        .get("model")
        .and_then(Value::as_str)
        .ok_or_else(|| ApiError::bad("model and state are required").param("model"))?;
    // (Checked before the model is acquired: a malformed request loads nothing.)
    crate::clef::Request::from_json(body).map_err(|e| ApiError::bad(format!("{e:#}")))?;
    let mut temp = TempFiles::default();
    let body = localize(api, body, &mut temp)?;
    api.models.check(model, Kind::Chat)?;
    let lease = api.models.acquire_chat(model, None)?;
    let mut engine = lease.engine(&[], None, None)?;
    let out = crate::generate::with_prefill_progress(&mut |done, total| super::activity::prompt(done, total), || {
        engine.systemone_json(&body)
    })
    .map_err(|e| ApiError::bad(format!("{e:#}")))?;
    Ok(Output::Full(ApiResponse::json(200, &out)))
}
