//! OpenAI dense vectors, with optional BGE-M3 lexical and token-level outputs.
use super::{Api, ApiError, ApiResponse, ApiResult, Arc, Kind, Loaded, Output, Prompt, Value, count, prompts, string};
use crate::embed::{Embedding, Input, Outputs};
use serde::Serialize;
use std::collections::HashMap;

// Bound the extra token-level response even when all inputs are identical.
// Two full 8,192-token BGE-M3 documents fit.
const MAX_COLBERT_VALUES: usize = 16 * 1024 * 1024;

fn outputs(body: &Value) -> ApiResult<Outputs> {
    let mut out = Outputs::DENSE;
    let invalid = || ApiError::bad("include must be a list of optional outputs: sparse, colbert").param("include");
    if !body["include"].is_null() {
        for head in body["include"].as_array().ok_or_else(invalid)? {
            match head.as_str() {
                Some("sparse") => out.sparse = true,
                Some("colbert") => out.colbert = true,
                _ => return Err(invalid()),
            }
        }
    }
    Ok(out)
}

// Serialize f32s directly. Going through serde_json::Value would widen every
// float and copy each vector several times, especially costly for token rows.
#[derive(Serialize)]
#[serde(untagged)]
enum Vector {
    Float(Vec<f32>),
    Base64(String),
}

#[derive(Serialize)]
struct Vectors {
    embedding: Vector,
    #[serde(skip_serializing_if = "Option::is_none")]
    sparse: Option<Vec<(u32, f32)>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    colbert: Option<Vec<Vector>>,
}

impl Vectors {
    fn new(e: Embedding, base64: bool) -> Self {
        let encode = |v: Vec<f32>| {
            if base64 {
                let bytes = v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
                Vector::Base64(crate::b64::encode(&bytes))
            } else {
                Vector::Float(v)
            }
        };
        Self {
            embedding: encode(e.dense),
            sparse: e.sparse,
            colbert: e.colbert.map(|rows| rows.into_iter().map(encode).collect()),
        }
    }
}

#[derive(Serialize)]
struct Item<'a> {
    object: &'static str,
    index: usize,
    #[serde(flatten)]
    vectors: &'a Vectors,
}

#[derive(Serialize)]
struct Usage {
    prompt_tokens: usize,
    total_tokens: usize,
}

#[derive(Serialize)]
struct Response<'a> {
    object: &'static str,
    data: Vec<Item<'a>>,
    model: &'a str,
    usage: Usage,
}

pub(in crate::server) fn run(api: &Arc<Api>, body: &Value) -> ApiResult<Output> {
    let out = outputs(body)?;
    if crate::server::media::is_audio_input(body) {
        if out != Outputs::DENSE {
            return Err(ApiError::bad("audio input supports only dense embeddings").param("include"));
        }
        return crate::server::media::audio_embeddings(api, body);
    }
    let model = string(body, "model")?.ok_or_else(|| ApiError::bad("model is required").param("model"))?;
    let inputs = prompts(body, "input", 2048)?;
    let base64 = match string(body, "encoding_format")? {
        None | Some("float") => false,
        Some("base64") => true,
        Some(f) => return Err(ApiError::bad(format!("encoding_format {f:?}: expected float or base64")).param("encoding_format")),
    };
    let dims = count(body, "dimensions")?;
    api.models.check(model, Kind::Embedding)?;
    let mut lease = api.models.acquire(model, Kind::Embedding)?;
    let prompt_name = string(body, "prompt_name")?
        .or_else(|| lease.spec().option("prompt_name"))
        .map(str::to_string);
    let Loaded::Embedding(m) = lease.model() else { unreachable!() };
    if let Some(d) = dims
        && (d == 0 || (d > m.emb.dim() && !m.emb.head_dims().contains(&d)))
    {
        return Err(ApiError::bad(format!("cannot give {d} dimensions (the model has {})", m.emb.dim())).param("dimensions"));
    }
    for (name, missing) in [
        ("sparse", out.sparse && !m.emb.has_sparse()),
        ("colbert", out.colbert && !m.emb.has_colbert()),
    ] {
        if missing {
            return Err(ApiError::bad(format!("the model has no {name} head")).param("include"));
        }
    }

    // Scope reuse to this request, where model, prompt and output format
    // are fixed. Text and explicit IDs are distinct even if they decode alike.
    let mut unique = HashMap::new();
    let mut tokens = 0;
    let mut remaining = MAX_COLBERT_VALUES;
    for input in &inputs {
        let (count, values, _) = match unique.entry(input) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(slot) => {
                let source = match input {
                    Prompt::Text(text) => Input::Text(text),
                    Prompt::Tokens(ids) => Input::Tokens(ids),
                };
                let e = m
                    .emb
                    .embed_with(source, prompt_name.as_deref(), dims, out)
                    .map_err(|e| ApiError::bad(format!("{e:#}")).param("input"))?;
                let values = e.colbert.iter().flatten().map(Vec::len).sum::<usize>();
                slot.insert((e.prompt_tokens, values, Vectors::new(e, base64)))
            }
        };
        tokens += *count;
        remaining = remaining.checked_sub(*values).ok_or_else(|| {
            ApiError::bad(format!("at most {MAX_COLBERT_VALUES} ColBERT values per response, split the batch")).param("input")
        })?;
    }
    drop(lease);
    let data = inputs
        .iter()
        .enumerate()
        .map(|(index, input)| Item {
            object: "embedding",
            index,
            vectors: &unique[input].2,
        })
        .collect();
    let response = Response {
        object: "list",
        model,
        data,
        usage: Usage {
            prompt_tokens: tokens,
            total_tokens: tokens,
        },
    };
    let bytes = serde_json::to_vec(&response).map_err(|e| ApiError::internal(e.into()))?;
    Ok(Output::Full(ApiResponse::new(200, "application/json", bytes)))
}
