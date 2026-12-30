//! Qwen3-Reranker cross-encoders. The model evaluates the query and each
//! document together. The score is the probability of "yes" when the
//! only two possible continuations are "yes" and "no".
//!
//! The input format and default instruction follow Qwen's
//! [model card](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B).

use crate::engine::Engine;
use crate::tokenizer::Tokenizer;
use anyhow::{Context, Result, ensure};
use std::path::Path;

const PREFIX: &str = "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n";
const SUFFIX: &str = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
const DEFAULT_INSTRUCTION: &str = "Given a web search query, retrieve relevant passages that answer the query";

/// Qwen's release includes a sentence-transformers LogitScore head. Its
/// backbone is a causal language model, without an embedding pooling step.
/// Check the metadata so renamed local directories work as well.
pub fn is_reranker(path: &Path) -> bool {
    let Ok(b) = crate::fsx::read(&path.join("modules.json")) else {
        return false;
    };
    let Ok(modules) = serde_json::from_slice::<Vec<serde_json::Value>>(&b) else {
        return false;
    };
    modules
        .iter()
        .any(|m| m["type"].as_str().is_some_and(|s| s.rsplit('.').next() == Some("LogitScore")))
        && crate::config::model_type(path).is_ok_and(|m| m == "qwen3")
}

/// How to score a list of documents.
#[derive(Clone, Copy, Debug, Default)]
#[non_exhaustive]
pub struct RerankOptions<'a> {
    /// A description of the retrieval task. Defaults to web search.
    pub instruction: Option<&'a str>,
    /// How many results to return. By default return every document.
    pub top_n: Option<usize>,
    /// Maximum tokens per complete pair, including the template. Defaults
    /// to 8192 or the model's context limit, whichever is smaller.
    pub max_length: Option<usize>,
}

/// One result, identified by its zero-based position in the input.
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct RankedDocument {
    pub index: usize,
    pub relevance_score: f32,
}

/// Results sorted from most to least relevant, preserving input order on ties.
#[derive(Debug)]
pub struct Ranking {
    pub results: Vec<RankedDocument>,
    /// Tokens processed across all documents, including those outside the top N.
    pub prompt_tokens: usize,
}

struct Pair<'a> {
    tok: &'a Tokenizer,
    header: Vec<u32>,
    footer: Vec<u32>,
    question: String,
    limit: usize,
    yes: usize,
    no: usize,
}

impl<'a> Pair<'a> {
    fn new(tok: &'a Tokenizer, query: &str, instruction: Option<&str>, limit: usize) -> Result<Self> {
        ensure!(!query.trim().is_empty(), "query must contain text");
        let instruction = instruction.unwrap_or(DEFAULT_INSTRUCTION);
        ensure!(!instruction.trim().is_empty(), "instruction must contain text");
        for key in ["<|im_start|>", "<|im_end|>", "<think>", "</think>"] {
            ensure!(tok.added_token_to_id(key).is_some(), "missing Qwen3 reranker marker {key}");
        }
        let header = tok.encode(PREFIX, false)?.get_ids().to_vec();
        let footer = tok.encode(SUFFIX, false)?.get_ids().to_vec();
        let question = format!("<Instruct>: {instruction}\n<Query>: {query}\n<Document>: ");
        let yes = tok.token_to_id("yes").context("no yes token")? as usize;
        let no = tok.token_to_id("no").context("no no token")? as usize;
        ensure!(yes != no, "the reranker's two class tokens must differ");
        Ok(Self {
            tok,
            header,
            footer,
            question,
            limit,
            yes,
            no,
        })
    }
    fn encode(&self, doc: &str) -> Result<Vec<u32>> {
        ensure!(!doc.trim().is_empty(), "document must contain text");
        // Keep the middle in one BPE call. In particular the space after
        // <Document>: can merge with the first word of the document.
        let text = self.tok.encode_literal(&format!("{}{doc}", self.question))?;
        let n = self.header.len() + text.len() + self.footer.len();
        ensure!(n <= self.limit, "pair needs {n} tokens, maximum {}", self.limit);
        let mut ids = Vec::with_capacity(n);
        ids.extend_from_slice(&self.header);
        ids.extend(text);
        ids.extend_from_slice(&self.footer);
        Ok(ids)
    }
}

fn probability(yes: f32, no: f32) -> Result<f32> {
    ensure!(yes.is_finite() && no.is_finite(), "non-finite reranker logit");
    Ok((1.0 / (1.0 + (f64::from(no) - f64::from(yes)).exp())) as f32)
}

impl Engine {
    /// Rerank documents with Qwen3-Reranker. An overlong pair returns an
    /// error. Each pair has a fresh context and leaves the chat session intact.
    pub fn rerank(&mut self, query: &str, documents: &[&str], options: RerankOptions<'_>) -> Result<Ranking> {
        self.rerank_with(query, documents, options, |_, _| Ok(()))
    }

    pub(crate) fn rerank_with(
        &mut self,
        query: &str,
        documents: &[&str],
        options: RerankOptions<'_>,
        mut progress: impl FnMut(usize, usize) -> Result<()>,
    ) -> Result<Ranking> {
        ensure!(is_reranker(&self.info().path), "reranking requires a Qwen3-Reranker checkpoint");
        ensure!(!documents.is_empty(), "at least one document is required");
        let keep = options.top_n.unwrap_or(documents.len());
        ensure!(keep > 0, "top_n must be positive");
        let context = self.capabilities().context.unwrap_or(8192);
        let limit = options.max_length.unwrap_or(context.min(8192));
        ensure!(limit > 0 && limit <= context, "max_length must be in 1..={context}");
        let pair = Pair::new(self.tokenizer(), query, options.instruction, limit)?;
        let (yes, no) = (pair.yes, pair.no);
        let mut prompts = Vec::with_capacity(documents.len());
        let mut prompt_tokens = 0;
        for (i, doc) in documents.iter().enumerate() {
            let ids = pair.encode(doc).with_context(|| format!("document {i}"))?;
            prompt_tokens += ids.len();
            prompts.push(ids);
        }
        let mut results = Vec::with_capacity(documents.len());
        for (index, ids) in prompts.iter().enumerate() {
            progress(index, documents.len())?;
            let logits = self.next_logits_ids(std::slice::from_ref(ids))?;
            let row = logits.first().context("missing reranker output")?;
            let score = probability(
                *row.get(yes).context("missing yes logit")?,
                *row.get(no).context("missing no logit")?,
            )?;
            results.push(RankedDocument {
                index,
                relevance_score: score,
            });
        }
        results.sort_by(|a, b| b.relevance_score.total_cmp(&a.relevance_score));
        results.truncate(keep);
        Ok(Ranking { results, prompt_tokens })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binary_scores_are_stable() {
        assert_eq!(probability(0., 0.).unwrap(), 0.5);
        assert_eq!(probability(1e10, -1e10).unwrap(), 1.);
        assert_eq!(probability(-1e10, 1e10).unwrap(), 0.);
        assert!((probability(21.136217, 15.125727).unwrap() - 0.99755317).abs() < 1e-6);
        assert!(probability(f32::NAN, 1.).is_err());
    }
}
