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
    api.models.check_chat(model)?;
    // (Checked before the model is acquired: a malformed request loads nothing.)
    crate::clef::Request::from_json(body).map_err(|e| ApiError::bad(format!("{e:#}")))?;
    let mut temp = TempFiles::default();
    let body = localize(api, body, &mut temp)?;
    let lease = api.models.acquire_chat(model, None)?;
    let mut engine = lease.engine(&[], None, None)?;
    let out = crate::generate::with_prefill_progress(&mut |done, total| super::activity::prompt(done, total), || {
        engine.systemone_json(&body)
    })
    .map_err(|e| ApiError::bad(format!("{e:#}")))?;
    Ok(Output::Full(ApiResponse::json(200, &out)))
}

/// JEV, GEV and Jeff use the base language model plus a calibrated decision
/// head. The server configuration selects the head. A request may only
/// choose a question and supply data, never load a different adapter.
pub(super) fn decide(api: &Arc<Api>, body: &Value) -> ApiResult<Output> {
    let model = body
        .get("model")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| ApiError::bad("model is required").param("model"))?;
    let bad = |e: anyhow::Error| ApiError::bad(format!("{e:#}"));
    let mut request = crate::decide::DecisionRequest::from_json(body).map_err(bad)?;
    if !request.attachments.audios.is_empty() || !request.attachments.videos.is_empty() || !body["videos"].is_null() {
        return Err(ApiError::bad("decisions take text and images only").param("attachments"));
    }
    if body.get("decision_from").is_some() {
        return Err(ApiError::bad("decision_from is a model load option").param("decision_from"));
    }
    // Reject a choice-only model's invalid requests before fetching any image
    // or loading weights. The engine checks again against the loaded head.
    let tasks = api.models.lookup(model).and_then(|entry| entry.tasks());
    if let Some(t) = tasks.filter(|t| t.caps.contains(&crate::advisor::Cap::Choice)) {
        if !body["images"].is_null() && !body["images"].as_array().is_some_and(Vec::is_empty) {
            return Err(ApiError::bad("Jeff choice takes text or JSON state only").param("images"));
        }
        crate::decide::jeff::validate(&request, t.choice_max.unwrap_or(255)).map_err(bad)?;
    }
    let mut temp = TempFiles::default();
    for image in &mut request.attachments.images {
        *image = to_file(api, &image.to_string_lossy(), &mut temp)?;
    }
    if !body["images"].is_null() {
        let images = body["images"]
            .as_array()
            .ok_or_else(|| ApiError::bad("images must be an array").param("images"))?;
        for image in images {
            let url = image
                .as_str()
                .ok_or_else(|| ApiError::bad("expected image references").param("images"))?;
            request.attachments.images.push(to_file(api, url, &mut temp)?);
        }
    }
    // Preserve JSON-valued state exactly. Only the two image forms in
    // DecisionRequest::state_parts may cause a read by the engine.
    if let Some(parts) = request.state.as_array_mut() {
        for item in parts {
            let image = if item.get("image").is_some() {
                item.get_mut("image")
            } else if item["type"] == "image_url" {
                if item["image_url"].is_object() {
                    item.pointer_mut("/image_url/url")
                } else {
                    item.get_mut("image_url")
                }
            } else {
                None
            };
            if let Some(slot) = image {
                let url = slot
                    .as_str()
                    .ok_or_else(|| ApiError::bad("expected an image reference").param("state"))?;
                *slot = Value::String(to_file(api, url, &mut temp)?.to_string_lossy().into_owned());
            }
        }
    }
    // Jeff encodes arrays as JSON data. Only Jev interprets them as typed parts.
    if !tasks.is_some_and(|t| t.caps.contains(&crate::advisor::Cap::Choice)) {
        request.state_parts().map_err(bad)?;
    }
    api.models.check(model, Kind::Chat)?;
    let lease = api.models.acquire_chat(model, None)?;
    let mut engine = lease.engine(&[], None, None)?;
    let protocol = engine
        .decision_assets()
        .ok_or_else(|| ApiError::bad("model has no JEV, GEV or Jeff decision head").param("model"))?
        .protocol();
    let decision =
        crate::generate::with_prefill_progress(&mut |done, total| super::activity::prompt(done, total), || engine.decide(&request))
            .map_err(bad)?;
    Ok(Output::Full(ApiResponse::json(200, &decision.to_json(model, &protocol))))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::{ApiRequest, ServerOptions};
    use crate::testdir::TestDir;
    use serde_json::json;

    #[test]
    fn jeff_aliases_only_offer_choices_and_reject_media_before_loading() {
        let opts = ServerOptions::from_pairs(&format!(
            "keys_dir=none;log=0;remote_media=0;local_media=0;update_check=0;threads=2;model=route={0};model=think={0},decision_from=ajax-think-router",
            crate::decide::jeff::REPO
        )).unwrap();
        let api = Api::new(opts).unwrap();
        let rows = api.models_local_json();
        assert_eq!(rows.len(), 2);
        for row in rows {
            let id = row["id"].as_str().unwrap();
            let max = if id == "route" { 93 } else { 5 };
            assert_eq!(row["capabilities"], json!(["decisions", "choice"]), "{row}");
            assert_eq!(row["max_options"], max);
            assert_eq!(row["context_length"], 8192);
            assert_ne!(row["systemone"], true);
            for (state, n, msg) in [
                (json!("s"), max + 1, "Jeff choice"),
                (json!([{"image":"file:///not-read"}]), 2, "Jeff choice"),
                (json!({}), 2, "Jeff live-last"),
            ] {
                let v = json!({"model":id,"kind":"choice","question":"Which?","options":vec!["option";n],"state":state});
                let r = api.handle(&ApiRequest::post_json("/v1/decide", &v.to_string())).collect();
                assert_eq!(r.status, 400);
                assert!(String::from_utf8_lossy(&r.body).contains(msg));
            }
            let chat = json!({"model":id,"stream":true,"max_tokens":1,"messages":[{"role":"user","content":"Hi"}]});
            for (path, v) in [
                ("/v1/chat/completions", chat.clone()),
                ("/v1/messages", chat),
                ("/v1/completions", json!({"model":id,"stream":true,"prompt":"Hi"})),
                ("/v1/responses", json!({"model":id,"stream":true,"input":"Hi"})),
                ("/v1/systemone", json!({"model":id,"state":"Hi","questions":{}})),
            ] {
                let r = api.handle(&ApiRequest::post_json(path, &v.to_string())).collect();
                let body = String::from_utf8_lossy(&r.body);
                assert_eq!(r.status, 400, "{path}: {body}");
                assert!(body.contains("/v1/decide"), "{path}: {body}");
            }
        }
    }

    #[test]
    fn typed_decision_and_base_chat_share_an_alias() {
        let dir = TestDir::new("jev");
        let root = dir.path();
        crate::qwen::tiny::write_dense(root, false).unwrap();
        let mut specials = crate::qwen::tiny::SPECIAL;
        specials[5..].copy_from_slice(&["false", "true"]);
        let tok = crate::inkling::tiny::byte_tokenizer(&specials, 256);
        std::fs::write(root.join("tokenizer.json"), tok.to_string()).unwrap();
        let d = root.join("adapter_vllm");
        std::fs::create_dir(&d).unwrap();
        let head = json!({"slots":{"verbalizers":["false","true","0","1","2","3","4","5","A","B"],
            "ranges":{"noul":[0,2],"score":[2,8],"choice":[8,10]}},
            "merged":true,"bias":vec![0.0;10],"verbalizer_ids":[261,262,48,49,50,51,52,53,65,66]});
        std::fs::write(d.join("decision_head.json"), head.to_string()).unwrap();
        let opts = ServerOptions::from_pairs(&format!(
            "keys_dir=none;log=0;remote_media=0;local_media=0;update_check=0;threads=2;model=m={},device=cpu,parallel=3",
            root.display()
        ))
        .unwrap();
        let api = Api::new(opts).unwrap();
        let check_caps = || {
            let public = &api.models_local_json()[0];
            let caps = public["capabilities"].as_array().unwrap();
            assert!(caps.contains(&json!("decisions")) && caps.contains(&json!("text")), "{public}");
            assert_ne!(public["systemone"], true);
        };
        check_caps();
        let run = |v: Value, expected: u16| {
            let r = api.handle(&ApiRequest::post_json("/v1/decide", &v.to_string())).collect();
            let body: Value = serde_json::from_slice(&r.body).unwrap();
            assert_eq!(r.status, expected, "{body}");
            body
        };
        for spec in [
            json!({"state":[{"image":"file://x"}]}),
            json!({"state":[{"type":"image_url","image_url":{"url":"https://example.invalid/img"}}]}),
            json!({"attachments":{"images":["x"]}}),
            json!({"decision_from":"other"}),
        ] {
            let mut v = json!({"model":"m","kind":"noul","question":"check"});
            v.as_object_mut().unwrap().extend(spec.as_object().unwrap().clone());
            run(v, 400);
        }
        for (kind, n) in [("score", 6), ("noul", 2), ("choice", 2)] {
            let mut v = json!({"model":"m","kind":kind,"state":["data",{"x":1}],"question":"choose"});
            if kind == "choice" {
                v["options"] = json!(["a", "b"]);
            }
            let result = run(v, 200);
            assert_eq!(result["model"], "m");
            assert_eq!(result["probabilities"].as_array().unwrap().len(), n);
            assert_eq!(result["usage"]["completion_tokens"], 0);
        }
        check_caps();
        let chat = json!({"model":"m","messages":[{"role":"user","content":"hi"}],"max_tokens":1});
        assert_eq!(
            api.handle(&ApiRequest::post_json("/v1/chat/completions", &chat.to_string()))
                .collect()
                .status,
            200
        );
    }
}
