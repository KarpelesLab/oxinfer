//! Document ranking with [embedding models](crate::embed::Embedder::rerank) and
//! Qwen3-Reranker cross-encoders. For Qwen3-Reranker, the model evaluates the query and each
//! document together. The score is the probability of "yes" when the
//! only two possible continuations are "yes" and "no".
//!
//! The input format and default instruction follow Qwen's
//! [model card](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B).

mod embedding;
pub use embedding::{EmbeddingRankOptions, RankWeights};

use crate::engine::Engine;
use crate::qwen::QwenModel;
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

/// Keep one token for the forward pass that supplies each score. Compare
/// token IDs after encoding the complete pair because BPE can join the
/// last space of the template to the first word of a document.
fn common_prefix(prompts: &[Vec<u32>]) -> usize {
    if prompts.len() < 2 || prompts[1..].iter().all(|p| *p == prompts[0]) {
        return 0;
    }
    let mut prefix = prompts[0].as_slice();
    for ids in &prompts[1..] {
        let n = prefix.iter().zip(ids).take_while(|(a, b)| a == b).count();
        prefix = &prefix[..n];
    }
    prefix.len().min(prompts.iter().map(Vec::len).min().unwrap().saturating_sub(1))
}

/// Keep the original chunk boundaries after sharing. At the split, either
/// share whole chunks or leave enough rows on both sides for the prompt
/// kernel. Short decode passes quantize activations differently on CPUs
/// without a native int8 prompt GEMM.
fn prefix_cut(prompts: &[Vec<u32>], chunk: usize, decode: usize) -> usize {
    let common = common_prefix(prompts);
    let base = common / chunk * chunk;
    let end = prompts.iter().map(Vec::len).min().unwrap_or(0).min(base.saturating_add(chunk));
    let cut = common.min(end.saturating_sub(decode + 1));
    if cut.saturating_sub(base) > decode { cut } else { base }
}

/// Copy only the two answer rows from a quantized host projection. Preserve
/// the original codes and scales so the ordinary activation quantization
/// and dot kernels still apply. Reuse this matrix for the entire request.
fn quantized_answers(head: &crate::model::Weight<'_>, labels: [usize; 2]) -> Option<crate::model::Lin<'static>> {
    use crate::model::{Lin, Weight};
    use crate::quant::{PageVec, Q4Matrix, QBLOCK, QBuf, QMatrix};

    fn pair<T: Copy>(data: &[T], width: usize, labels: [usize; 2]) -> QBuf<T> {
        let mut result = PageVec::zeroed(2 * width);
        for (out, i) in result.chunks_exact_mut(width).zip(labels) {
            out.copy_from_slice(&data[i * width..(i + 1) * width]);
        }
        result.into()
    }
    match head {
        Weight::Q8(m) => Some(Lin::q8(QMatrix {
            q: pair(&m.q, m.n_in, labels),
            scales: pair(&m.scales, m.n_in / QBLOCK, labels),
            n_in: m.n_in,
            n_out: 2,
        })),
        Weight::Q4(m) if m.offsets.is_none() => Some(Lin::q4(Q4Matrix {
            q: pair(&m.q, m.n_in / 2, labels),
            scales: pair(&m.scales, m.n_in / QBLOCK, labels),
            offsets: None,
            n_in: m.n_in,
            n_out: 2,
        })),
        _ => None,
    }
}

/// The full 0.6B head reads 311 MB in BF16 or 175 MB in Q8 per document.
/// Keep the full projection for modified logits, streaming, adapters, and
/// device quantization that can round activations differently.
fn binary_projection<'a>(model: &'a QwenModel<'_>, labels: [usize; 2]) -> impl Fn(&[f32]) -> [f32; 2] + 'a {
    let head = &model.lm_head;
    let plain = model.stream.is_none()
        && model.lamq_head.is_none()
        && head.fold.is_none()
        && head.lora_delta().is_none()
        && model.cfg.granite_scales().is_none()
        && model.cfg.suppress_tokens.is_empty();
    let host = || !crate::gpu::active().is_some_and(|b| b.wants(model.cfg.vocab_size, model.cfg.hidden_size, crate::gpu::asked_rows(1)));
    let small = if plain && model.act_planes.is_none() && host() {
        quantized_answers(&head.w, labels)
    } else {
        None
    };
    move |hidden| {
        let h = hidden.len();
        if let Some(m) = &small {
            let mut scores = [0.; 2];
            crate::model::linear(m, 2, h, hidden, 1, &mut scores);
            return scores;
        }
        if plain && let crate::model::Weight::Bf16(w, _) = &head.w {
            return labels.map(|i| crate::kernels::dot_bf16(&w[i * h..(i + 1) * h], hidden));
        }
        let row = model.logits(hidden, 1);
        labels.map(|i| row[i])
    }
}

fn shared_scores(
    model: &QwenModel<'_>,
    chunk: usize,
    prompts: &[Vec<u32>],
    labels: [usize; 2],
    mut progress: impl FnMut(usize, usize) -> Result<()>,
) -> Result<Vec<RankedDocument>> {
    let _run = crate::engine::run_lock();
    let binary_logits = binary_projection(model, labels);
    let mut session = model.new_session();
    let chunk = crate::batch::chunk_for(model.prefill_chunk(chunk)).max(1);
    let common = prefix_cut(prompts, chunk, crate::kernels::decode_max_tokens());
    let first = chunk - common % chunk;
    let mut results = Vec::with_capacity(prompts.len());
    let mut scores = std::collections::HashMap::new();
    for (index, ids) in prompts.iter().enumerate() {
        progress(index, prompts.len())?;
        let tail = &ids[common..];
        let score = if let Some(&score) = scores.get(tail) {
            score
        } else {
            if index == 0 && common != 0 {
                crate::generate::prefill(model, &mut session, &ids[..common], chunk, &[]);
            }
            session.cut_to(common)?;
            // Finish the partially shared chunk before the next full one.
            // Otherwise a later short final pass could move onto another kernel.
            let rest = if first < chunk && first < tail.len() {
                crate::generate::prefill(model, &mut session, &tail[..first], chunk, &[]);
                &tail[first..]
            } else {
                tail
            };
            let hs = crate::generate::prefill(model, &mut session, rest, chunk, &[]);
            let [yes, no] = binary_logits(&hs[hs.len() - model.cfg.hidden_size..]);
            let score = probability(yes, no)?;
            scores.insert(tail, score);
            score
        };
        results.push(RankedDocument {
            index,
            relevance_score: score,
        });
    }
    Ok(results)
}

impl Engine {
    /// Rerank documents with Qwen3-Reranker. An overlong pair returns an
    /// error. Pairs share a read-only prefix within this request. The chat
    /// session is left intact.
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
        let mut results = if let Some((model, chunk)) = self.rerank_model() {
            let vocab = model.cfg.vocab_size;
            ensure!(yes < vocab && no < vocab, "reranker class outside the vocabulary");
            for ids in &prompts {
                self.tokenizer().validate_ids(ids, vocab)?;
            }
            shared_scores(model, chunk, &prompts, [yes, no], progress)?
        } else {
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
            results
        };
        results.sort_by(|a, b| b.relevance_score.total_cmp(&a.relevance_score));
        results.truncate(keep);
        Ok(Ranking { results, prompt_tokens })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_keeps_a_scoring_token_and_avoids_splitting_a_single_unique_pair() {
        assert_eq!(common_prefix(&[vec![1, 2]]), 0);
        assert_eq!(common_prefix(&[vec![1, 2], vec![1, 2]]), 0);
        assert_eq!(common_prefix(&[vec![1, 2, 3], vec![1, 2], vec![1, 2, 4]]), 1);
        assert_eq!(common_prefix(&[vec![1, 2, 3], vec![1, 2, 4], vec![1, 2, 4, 5]]), 2);
        assert_eq!(common_prefix(&[vec![1, 2], vec![3, 4]]), 0);
    }

    #[test]
    fn two_answer_rows_match_the_complete_quantized_projection() {
        use crate::model::Lin;
        let (rows, h) = (513, 1024);
        let data = (0..rows * h)
            .map(|i| ((i * 113 + i / 7) % 257) as f32 / 128.0 - 1.0)
            .collect::<Vec<_>>();
        let x = &data[97..97 + h];
        for head in [
            Lin::q8(crate::quant::quantize_f32(&data, rows, h)),
            Lin::q4(crate::quant::quantize_q4_f32(&data, rows, h)),
        ] {
            let mut full = vec![0.; rows];
            crate::model::linear(&head, rows, h, x, 1, &mut full);
            for labels in [[73, 2], [rows - 1, 0], [8, 9]] {
                let proj = quantized_answers(&head.w, labels).unwrap();
                let mut two = [0.; 2];
                crate::model::linear(&proj, 2, h, x, 1, &mut two);
                assert_eq!(two, labels.map(|i| full[i]));
            }
        }
    }

    #[test]
    fn shared_query_does_not_create_a_decode_sized_prompt_pass() {
        let cut = |shared, len| {
            let mut second = vec![0; len];
            second[shared] = 1;
            prefix_cut(&[vec![0; len], second], 32, 7)
        };
        assert_eq!(cut(7, 60), 0);
        assert_eq!(cut(8, 60), 8);
        assert_eq!(cut(29, 60), 24);
        assert_eq!(cut(31, 32), 24);
        assert_eq!(cut(33, 40), 32);
        assert_eq!(cut(47, 48), 40);
        assert_eq!(cut(47, 67), 47);
    }

    #[test]
    fn rerank_matches_separate_passes_and_can_cancel_between_documents() {
        use crate::engine::EngineOptions;
        use crate::model::Quant;
        let dir = crate::testdir::path("rerank-prefix");
        crate::qwen::tiny::write_dense(&dir, false).unwrap();
        let mut special = crate::qwen::tiny::SPECIAL;
        special[5..].copy_from_slice(&["yes", "no"]);
        let tok = crate::inkling::tiny::byte_tokenizer(&special, 256);
        std::fs::write(dir.join("tokenizer.json"), serde_json::to_vec(&tok).unwrap()).unwrap();
        std::fs::write(dir.join("modules.json"), r#"[{"type":"cross_encoder.LogitScore"}]"#).unwrap();
        for quant in [Quant::Bf16, Quant::Q8, Quant::Q4] {
            let mut options = EngineOptions::default();
            options.set("device", "cpu").unwrap();
            options.prompt_cache = None;
            options.prefill_chunk = Some(32);
            options.quant = quant;
            let mut engine = Engine::load(dir.to_str().unwrap(), &options).unwrap();
            assert!(engine.rerank_model().is_some());
            let docs = ["A", "A different text", "B", "A"];
            let pair = Pair::new(engine.tokenizer(), "Where?", None, 8192).unwrap();
            let ids = docs.iter().map(|doc| pair.encode(doc).unwrap()).collect::<Vec<_>>();
            let (yes, no) = (pair.yes, pair.no);
            let expected = engine.next_logits_ids(&ids).unwrap();
            let ranking = engine.rerank("Where?", &docs, RerankOptions::default()).unwrap();
            assert_eq!(ranking.prompt_tokens, ids.iter().map(Vec::len).sum::<usize>());
            for doc in ranking.results {
                let logits = &expected[doc.index];
                let reference = probability(logits[yes], logits[no]).unwrap();
                assert!(
                    (reference - doc.relevance_score).abs() < 1e-4,
                    "{quant:?}: {doc:?}, expected {reference}"
                );
            }
            let mut seen = 0;
            let result = engine.rerank_with("Where?", &docs, RerankOptions::default(), |index, total| {
                seen += 1;
                assert_eq!(total, docs.len());
                ensure!(index == 0, "cancelled");
                Ok(())
            });
            assert_eq!(seen, 2);
            assert_eq!(result.unwrap_err().to_string(), "cancelled");
        }
    }

    #[test]
    fn binary_scores_are_stable() {
        assert_eq!(probability(0., 0.).unwrap(), 0.5);
        assert_eq!(probability(1e10, -1e10).unwrap(), 1.);
        assert_eq!(probability(-1e10, 1e10).unwrap(), 0.);
        assert!((probability(21.136217, 15.125727).unwrap() - 0.99755317).abs() < 1e-6);
        assert!(probability(f32::NAN, 1.).is_err());
    }
}
