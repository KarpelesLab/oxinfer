//! Text retrieval with embedding models. Only the query and one distinct
//! document need token vectors at a time, even for a long candidate list.

use super::{RankedDocument, Ranking};
use crate::embed::{Embedder, Embedding, Input, Outputs, cosine};
use anyhow::{Context, Result, ensure};
use std::collections::HashMap;

/// Relative weights of cosine similarity, lexical overlap and ColBERT
/// MaxSim. Omitted fields in a JSON object have zero weight. The default
/// without an object uses only the dense vector.
#[derive(Clone, Copy, Debug, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct RankWeights {
    #[serde(default)]
    pub dense: f32,
    #[serde(default)]
    pub sparse: f32,
    #[serde(default)]
    pub colbert: f32,
}

impl Default for RankWeights {
    fn default() -> Self {
        Self {
            dense: 1.,
            sparse: 0.,
            colbert: 0.,
        }
    }
}

/// Options for [`Embedder::rerank`]. Query and document prompts default
/// to the model's named prompts when present, then its ordinary default.
#[derive(Clone, Copy, Debug, Default)]
#[non_exhaustive]
pub struct EmbeddingRankOptions<'a> {
    pub weights: RankWeights,
    pub top_n: Option<usize>,
    pub dimensions: Option<usize>,
    pub query_prompt_name: Option<&'a str>,
    pub document_prompt_name: Option<&'a str>,
}

impl RankWeights {
    pub fn validate(self) -> Result<()> {
        let weights = [self.dense, self.sparse, self.colbert];
        ensure!(
            weights.iter().all(|x| x.is_finite() && *x >= 0.) && weights.iter().any(|x| *x > 0.),
            "rank weights must be finite, nonnegative and not all zero"
        );
        Ok(())
    }

    fn score(self, query: &Embedding, document: &Embedding) -> Result<f32> {
        let mut score = 0.0f64;
        if self.dense > 0. {
            ensure!(
                query.dense.len() == document.dense.len() && !query.dense.is_empty(),
                "incompatible dense vectors"
            );
            score += f64::from(self.dense) * f64::from(cosine(&query.dense, &document.dense));
        }
        if self.sparse > 0. {
            let q = query.sparse.as_deref().context("missing query sparse vector")?;
            let d = document.sparse.as_deref().context("missing document sparse vector")?;
            // The embedding head emits each token ID once, in ascending order.
            let mut start = 0;
            let mut lexical = 0.0;
            for &(id, w) in q {
                while start < d.len() && d[start].0 < id {
                    start += 1;
                }
                if start == d.len() {
                    break;
                }
                if d[start].0 == id {
                    lexical += f64::from(w) * f64::from(d[start].1);
                }
            }
            score += f64::from(self.sparse) * lexical;
        }
        if self.colbert > 0. {
            let q = query.colbert.as_deref().context("missing query ColBERT vectors")?;
            let d = document.colbert.as_deref().context("missing document ColBERT vectors")?;
            ensure!(
                !q.is_empty() && !d.is_empty(),
                "ColBERT needs at least one projected token on both sides"
            );
            let width = q[0].len();
            ensure!(
                width > 0 && q.iter().chain(d).all(|row| row.len() == width),
                "incompatible ColBERT vectors"
            );
            // The token projections are already normalized. Reduce each row
            // as we go, without a query_tokens x document_tokens matrix.
            let mut maxima = vec![0.0; q.len()];
            let parallel = q.len().saturating_mul(d.len()).saturating_mul(width) >= 1 << 20;
            crate::kernels::for_chunks(&mut maxima, 1, parallel, |i, row| {
                row[0] = d.iter().map(|v| crate::kernels::dot(&q[i], v)).fold(f32::NEG_INFINITY, f32::max);
            });
            score += f64::from(self.colbert) * maxima.into_iter().map(f64::from).sum::<f64>() / q.len() as f64;
        }
        let sum = f64::from(self.dense) + f64::from(self.sparse) + f64::from(self.colbert);
        let score = (score / sum) as f32;
        ensure!(score.is_finite(), "nonfinite embedding relevance score");
        Ok(score)
    }
}

impl Embedding {
    /// Score an existing document against this query. Pass embeddings from
    /// the same model with the heads selected by `weights`. The result is a
    /// weighted mean of the raw scores, which may be negative or exceed one.
    pub fn relevance(&self, document: &Embedding, weights: RankWeights) -> Result<f32> {
        weights.validate()?;
        weights.score(self, document)
    }
}

impl Embedder<'_> {
    /// Rank texts by dense cosine or an explicit blend of the model's heads.
    /// Ties keep input order. Token usage includes the query once and every
    /// document, including duplicates and documents outside the top N.
    pub fn rerank(&self, query: &str, documents: &[&str], options: EmbeddingRankOptions<'_>) -> Result<Ranking> {
        self.rerank_with(query, documents, options, |_, _| Ok(()))
    }

    pub(crate) fn rerank_with(
        &self,
        query: &str,
        documents: &[&str],
        options: EmbeddingRankOptions<'_>,
        mut progress: impl FnMut(usize, usize) -> Result<()>,
    ) -> Result<Ranking> {
        let weights = options.weights;
        weights.validate()?;
        ensure!(!query.trim().is_empty(), "query must contain text");
        ensure!(!documents.is_empty(), "at least one document is required");
        ensure!(documents.iter().all(|d| !d.trim().is_empty()), "documents must contain text");
        let keep = options.top_n.unwrap_or(documents.len());
        ensure!(keep > 0, "top_n must be positive");
        let heads = Outputs {
            sparse: weights.sparse > 0.,
            colbert: weights.colbert > 0.,
        };
        ensure!(!heads.sparse || self.has_sparse(), "this model has no sparse head");
        ensure!(!heads.colbert || self.has_colbert(), "this model has no ColBERT head");
        let qp = options.query_prompt_name.or_else(|| self.prompt("query").map(|_| "query"));
        let dp = options
            .document_prompt_name
            .or_else(|| ["document", "passage"].into_iter().find(|k| self.prompt(k).is_some()));
        let embed = |text, name| self.embed_with(Input::Text(text), name, options.dimensions, heads);
        let q = embed(query, qp).context("query")?;
        let mut prompt_tokens = q.prompt_tokens;
        let mut cache = HashMap::new();
        let mut results = Vec::with_capacity(documents.len());
        for (index, &doc) in documents.iter().enumerate() {
            progress(index, documents.len())?;
            let (relevance_score, tokens) = match cache.entry(doc) {
                std::collections::hash_map::Entry::Occupied(e) => *e.get(),
                std::collections::hash_map::Entry::Vacant(e) => {
                    let other;
                    let d = if doc == query && qp == dp {
                        &q
                    } else {
                        other = embed(doc, dp).with_context(|| format!("document {index}"))?;
                        &other
                    };
                    let score = weights.score(&q, d).with_context(|| format!("document {index}"))?;
                    *e.insert((score, d.prompt_tokens))
                }
            };
            prompt_tokens += tokens;
            results.push(RankedDocument { index, relevance_score });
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
    fn scores_use_matching_ids_and_one_maximum_per_query_row() {
        let q = Embedding {
            dense: vec![3., 4.],
            sparse: Some(vec![(2, 0.5), (7, 1.), (9, 10.)]),
            colbert: Some(vec![vec![1., 0.], vec![0., 1.]]),
            ..Default::default()
        };
        let d = Embedding {
            dense: vec![3., 0.],
            sparse: Some(vec![(1, 3.), (2, 6.), (6, 2.), (7, 2.)]),
            colbert: Some(vec![vec![-0.6, 0.8], vec![-0.8, 0.6], vec![-1., 0.]]),
            ..Default::default()
        };
        let w = RankWeights {
            dense: 1.,
            sparse: 2.,
            colbert: 3.,
        };
        // Cosine = 0.6, lexical = 5, mean MaxSim = (-0.6 + 0.8)/2.
        let got = q.relevance(&d, w).unwrap();
        assert!((got - (0.6 + 10. + 0.3) / 6.).abs() < 1e-6);
        assert_eq!(q.relevance(&d, RankWeights::default()).unwrap(), 0.6);
        assert!(q.relevance(&Embedding::default(), w).is_err());
        assert!(RankWeights { dense: f32::NAN, ..w }.validate().is_err());
        assert!(RankWeights { colbert: -1., ..w }.validate().is_err());
        assert!(serde_json::from_str::<RankWeights>("{}").unwrap().validate().is_err());
        assert!(serde_json::from_str::<RankWeights>(r#"{"unknown":1}"#).is_err());
    }
}
