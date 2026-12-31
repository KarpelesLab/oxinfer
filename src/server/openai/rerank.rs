//! Document ranking. Cross-encoders score pairs in one language session.
//! Embedding models score vectors and release each document after use.
use super::*;
use crate::rerank::{EmbeddingRankOptions, RankWeights, RerankOptions};

pub(in crate::server) fn run(api: &Api, body: &Value) -> ApiResult<Output> {
    let name = string(body, "model")?.ok_or_else(|| ApiError::bad("model is required").param("model"))?;
    let query = string(body, "query")?
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| ApiError::bad("query must contain text").param("query"))?;
    let raw = body["documents"]
        .as_array()
        .filter(|a| (1..=128).contains(&a.len()))
        .ok_or_else(|| ApiError::bad("expected 1 to 128 documents").param("documents"))?;
    let documents = raw
        .iter()
        .enumerate()
        .map(|(i, d)| {
            d.as_str()
                .or_else(|| d["text"].as_str())
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| ApiError::bad(format!("document {i} must be text or an object with text")).param("documents"))
        })
        .collect::<ApiResult<Vec<_>>>()?;
    let opts = RerankOptions {
        instruction: string(body, "instruction")?,
        top_n: count(body, "top_n")?,
        max_length: count(body, "max_length")?,
    };
    if opts.top_n == Some(0) {
        return Err(ApiError::bad("top_n must be positive").param("top_n"));
    }
    if opts.max_length == Some(0) {
        return Err(ApiError::bad("max_length must be positive").param("max_length"));
    }
    if opts.instruction.is_some_and(|s| s.trim().is_empty()) {
        return Err(ApiError::bad("instruction must contain text").param("instruction"));
    }
    if !body["rank_fields"].is_null() && body["rank_fields"] != json!(["text"]) {
        return Err(ApiError::bad("only the text field can be ranked").param("rank_fields"));
    }
    for k in ["max_tokens_per_doc", "max_chunks_per_doc"] {
        if !body[k].is_null() {
            return Err(ApiError::bad(format!("{k} is unsupported, provide complete text pairs")).param(k));
        }
    }
    let echo = boolean(body, "return_documents")?.unwrap_or(false);
    let id = super::super::learn::resolve(api, name)?.0;
    let progress = |_: usize, _: usize| {
        anyhow::ensure!(!super::super::activity::cancelled(), "reranking cancelled");
        Ok(())
    };
    let ranking = if api.models.kind_of(&id)? == Kind::Embedding {
        for k in ["instruction", "max_length"] {
            if !body[k].is_null() {
                return Err(ApiError::bad(format!("{k} is specific to cross-encoders")).param(k));
            }
        }
        let weights: RankWeights = if body["weights"].is_null() {
            RankWeights::default()
        } else if !body["weights"].is_object() {
            return Err(ApiError::bad("weights must be an object").param("weights"));
        } else {
            serde_json::from_value(body["weights"].clone()).map_err(|e| ApiError::bad(format!("invalid weights: {e}")).param("weights"))?
        };
        weights.validate().map_err(|e| ApiError::bad(e.to_string()).param("weights"))?;
        let dimensions = count(body, "dimensions")?;
        let mut lease = api.models.acquire(&id, Kind::Embedding)?;
        let default = lease.spec().option("prompt_name").map(str::to_owned);
        let rank = EmbeddingRankOptions {
            weights,
            top_n: opts.top_n,
            dimensions,
            query_prompt_name: string(body, "query_prompt_name")?.or(default.as_deref()),
            document_prompt_name: string(body, "document_prompt_name")?.or(default.as_deref()),
        };
        let Loaded::Embedding(m) = lease.model() else { unreachable!() };
        m.emb.rerank_with(query, &documents, rank, progress)
    } else {
        for k in ["weights", "dimensions", "query_prompt_name", "document_prompt_name"] {
            if !body[k].is_null() {
                return Err(ApiError::bad(format!("{k} requires an embedding model")).param(k));
            }
        }
        let lease = api.models.acquire_reranker(&id)?;
        let mut engine = lease.engine(&[], None, None)?;
        if !crate::rerank::is_reranker(&engine.info().path) {
            return Err(ApiError::bad("use a Qwen3-Reranker or embedding checkpoint for this endpoint").param("model"));
        }
        engine.rerank_with(query, &documents, opts, progress)
    }
    .map_err(|e| {
        if super::super::activity::cancelled() {
            super::super::activity::cancelled_error()
        } else {
            ApiError::bad(format!("{e:#}"))
        }
    })?;
    let mut results = Vec::with_capacity(ranking.results.len());
    for hit in ranking.results {
        let mut item = json!(hit);
        if echo {
            let d = &raw[hit.index];
            item["document"] = if d.is_string() { json!({"text": d}) } else { d.clone() };
        }
        results.push(item);
    }
    Ok(Output::Full(ApiResponse::json(
        200,
        &json!({
            "model":name, "results":results, "usage":{"prompt_tokens":ranking.prompt_tokens, "total_tokens":ranking.prompt_tokens}
        }),
    )))
}
