//! The detector projects the CLIP text encoder's token features, before the
//! separate CLIP pooling and projection used for image/text similarity.

use super::ops::{Block, Linear, Matrix, Stack, Weights, dim, positive};
use crate::kernels::add_inplace;
use crate::sd::clip::ClipTokenizer;
use crate::sd::ops::{LayerNorm, attention};
use crate::tokenizer::Tokenizer;
use anyhow::{Result, ensure};
use serde_json::Value;
use std::path::Path;

enum Tokens {
    Json(Box<Tokenizer>),
    Clip(Box<ClipTokenizer>),
}

pub(super) struct Text {
    tokenizer: Tokens,
    token: Matrix,
    position: Vec<f32>,
    pub blocks: Vec<Block>,
    norm: LayerNorm,
    projection: Linear,
}

impl Text {
    pub fn load(t: &Weights, dir: &Path, cfg: &Value, output: usize) -> Result<Self> {
        let s = Stack::load(cfg, [1024, 16, 4096, 24], false)?;
        let d = s.width;
        let eps = positive(cfg, "layer_norm_eps", 1e-5)?;
        let vocab = dim(cfg, "vocab_size", 49408, 262144)?;
        let positions = dim(cfg, "max_position_embeddings", 32, 1024)?;
        ensure!(positions >= 2, "SAM3 needs room for the CLIP start and end tokens");
        let tokenizer = if crate::fsx::exists(&dir.join("tokenizer.json")) {
            let mut tokenizer = Tokenizer::from_file(dir.join("tokenizer.json"))?;
            tokenizer.with_padding(None).with_truncation(None)?;
            tokenizer.set_id_limit(Some(vocab));
            Tokens::Json(Box::new(tokenizer))
        } else {
            let mut tokenizer = ClipTokenizer::load(dir)?;
            tokenizer.max_len = positions;
            tokenizer.check_tables(vocab, positions)?;
            Tokens::Clip(Box::new(tokenizer))
        };
        let p = "text_encoder.text_model";
        let blocks = (0..s.layers)
            .map(|i| Block::load(t, &format!("{p}.encoder.layers.{i}"), s, eps, true))
            .collect::<Result<_>>()?;
        Ok(Self {
            tokenizer,
            token: t.matrix(&format!("{p}.embeddings.token_embedding.weight"), vocab, d)?,
            position: t.tensor(&format!("{p}.embeddings.position_embedding.weight"), &[positions, d])?,
            blocks,
            norm: t.norm(&format!("{p}.final_layer_norm"), d, eps)?,
            projection: t.linear("text_projection", d, output)?,
        })
    }

    pub fn ids(&self, text: &str) -> Result<Vec<u32>> {
        ensure!(!text.trim().is_empty(), "SAM3 needs a nonempty text prompt");
        let ids = match &self.tokenizer {
            Tokens::Json(tokenizer) => tokenizer.encode(text, true)?.get_ids().to_vec(),
            Tokens::Clip(tokenizer) => {
                let mut ids = vec![tokenizer.bos];
                ids.extend(tokenizer.tokenize(text));
                ids.push(tokenizer.eos);
                ids
            }
        };
        let d = self.norm.width();
        let max = self.position.len() / d;
        ensure!(
            !ids.is_empty() && ids.len() <= max,
            "SAM3 prompt has {} tokens, expected 1 to {max} including special tokens",
            ids.len()
        );
        ensure!(
            ids.iter().all(|&id| (id as usize) < self.token.rows),
            "SAM3 prompt token outside the CLIP vocabulary"
        );
        Ok(ids)
    }

    pub fn forward(&self, ids: &[u32], tick: &mut dyn FnMut() -> Result<()>) -> Result<Vec<f32>> {
        // Padding is to the right. Causal CLIP never sees it and the detector
        // masks it out of every cross-attention and the final text pool.
        let (n, d) = (ids.len(), self.norm.width());
        let mut x = vec![0.0; n * d];
        let table = self.token.table();
        for (row, &id) in x.chunks_exact_mut(d).zip(ids) {
            table.row(id as usize, row);
        }
        add_inplace(&mut x, &self.position[..n * d]);
        for block in &self.blocks {
            block.forward(&mut x, |attn, z| {
                let [q, k, v] = attn.project(z, z, z);
                attn.finish(&attention(&q, &k, &v, n, n, attn.heads, d / attn.heads, true))
            });
            tick()?;
        }
        Ok(self.projection.forward(&self.norm.forward(&x, n)))
    }
}
