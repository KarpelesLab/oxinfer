//! Inspect a served chat model's tokenizer without checking out a session.
use super::{Api, ApiError, ApiResponse, ApiResult, ChatRequest, Kind, Output, Value, boolean, json, prompt_tokens, string};
use crate::server::{learn, registry::ChatLease};

// Bound response expansion, including a long added token repeated many
// times. Peers accept up to 64 MiB for these endpoints.
const MAX_TOKENS: usize = 1 << 20;
const MAX_BYTES: usize = 8 << 20;

fn large() -> ApiError {
    ApiError::new(413, "tokenizer result too large").code("request_too_large")
}

fn model<'a>(api: &'a Api, body: &Value) -> ApiResult<ChatLease<'a>> {
    let name = string(body, "model")?.ok_or_else(|| ApiError::bad("model is required").param("model"))?;
    let id = learn::resolve(api, name)?.0;
    api.models.check(&id, Kind::Chat)?;
    api.models.acquire_chat(&id, None)
}

pub(in crate::server) fn encode(api: &Api, body: &Value) -> ApiResult<Output> {
    let pieces = boolean(body, "return_token_strs")?.unwrap_or(false);
    let count_only = boolean(body, "count_only")?.unwrap_or(false);
    if count_only && pieces {
        return Err(ApiError::bad("count_only cannot return token strings").param("return_token_strs"));
    }
    let raw = string(body, "prompt")?;
    let content = string(body, "content")?;
    let chat = body.get("messages").is_some_and(|v| !v.is_null());
    if [raw.is_some(), content.is_some(), chat].into_iter().filter(|b| *b).count() != 1 {
        return Err(ApiError::bad("supply exactly one of prompt, content or messages"));
    }
    let add = boolean(body, "add_special_tokens")?;
    let alias = boolean(body, "add_special")?;
    if add.is_some() && alias.is_some() && add != alias {
        return Err(ApiError::bad("conflicting add_special and add_special_tokens").param("add_special"));
    }
    let add = add.or(alias).unwrap_or(false);
    let parse = boolean(body, "parse_special")?.unwrap_or(true);
    let suffix = string(body, "suffix")?.filter(|s| !s.is_empty());
    if suffix.is_some() && (chat || add) {
        return Err(ApiError::bad("suffix takes a raw prefix without extra special tokens").param("suffix"));
    }
    let (lease, ids) = if let Some(text) = raw.or(content) {
        if add && !parse {
            return Err(ApiError::bad("literal tokenization cannot also add special tokens").param("add_special_tokens"));
        }
        let lease = model(api, body)?;
        let tok = lease.pool.tokenizer();
        let ids = if let Some(suffix) = suffix {
            tok.encode_infill(text, suffix)
        } else if parse {
            tok.encode(text, add).map(|e| e.get_ids().to_vec())
        } else {
            tok.encode_literal(text)
        }
        .map_err(|e| ApiError::bad(format!("could not encode prompt: {e}")).param(if suffix.is_some() { "suffix" } else { "prompt" }))?;
        (lease, ids)
    } else {
        if add
            || !parse
            || boolean(body, "add_generation_prompt")? == Some(false)
            || boolean(body, "continue_final_message")? == Some(true)
            || !body["chat_template"].is_null()
        {
            return Err(ApiError::bad("messages use the model's chat template and generation prompt").param("messages"));
        }
        let req = ChatRequest::parse(body)?;
        if req.messages.iter().any(|m| !m.media.is_empty()) {
            return Err(ApiError::bad("tokenize accepts text messages only").param("messages"));
        }
        let lease = model(api, body)?;
        let ids = prompt_tokens(api, &lease, &req)?;
        (lease, ids)
    };
    if ids.len() > MAX_TOKENS {
        return Err(large());
    }
    // Long conversations need only two numbers for a context check.
    // Do not allocate a JSON value per ID or encode the array on that path.
    let mut response = json!({"count":ids.len(),"max_model_len":lease.context()});
    if !count_only {
        response["tokens"] = json!(ids);
    }
    if pieces {
        let mut remaining = MAX_BYTES;
        let mut names = Vec::with_capacity(ids.len());
        for &id in &ids {
            // The vocabulary spelling, not text decoded one id at a time.
            let s = lease.pool.tokenizer().token_str(id).ok_or_else(|| unknown(id))?;
            remaining = remaining.checked_sub(s.len()).ok_or_else(large)?;
            names.push(Value::String(s.into()));
        }
        response["token_strs"] = Value::Array(names);
    }
    Ok(Output::Full(ApiResponse::json(200, &response)))
}

fn unknown(id: u32) -> ApiError {
    ApiError::bad(format!("token id {id} is not in this tokenizer's vocabulary")).param("tokens")
}

pub(in crate::server) fn decode(api: &Api, body: &Value) -> ApiResult<Output> {
    let invalid = || ApiError::bad("tokens must be an array of unsigned 32-bit integers").param("tokens");
    let tokens = body["tokens"].as_array().ok_or_else(invalid)?;
    if tokens.len() > MAX_TOKENS {
        return Err(large());
    }
    let skip = boolean(body, "skip_special_tokens")?.unwrap_or(false);
    let ids = tokens
        .iter()
        .map(|v| v.as_u64().and_then(|n| u32::try_from(n).ok()).ok_or_else(invalid))
        .collect::<ApiResult<Vec<_>>>()?;
    let lease = model(api, body)?;
    let tok = lease.pool.tokenizer();
    // decode skips unknown ids, which would silently drop user input.
    let mut remaining = MAX_BYTES;
    for &id in &ids {
        let s = tok.token_str(id).ok_or_else(|| unknown(id))?;
        remaining = remaining.checked_sub(s.len()).ok_or_else(large)?;
    }
    let text = tok
        .decode(&ids, skip)
        .map_err(|e| ApiError::bad(format!("could not decode tokens: {e}")).param("tokens"))?;
    if text.len() > MAX_BYTES {
        return Err(large());
    }
    Ok(Output::Full(ApiResponse::json(200, &json!({"prompt":text,"content":text}))))
}
