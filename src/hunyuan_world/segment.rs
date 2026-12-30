//! Open-vocabulary panorama masks using CIDAS/clipseg-rd64-refined.
//!
//! Four overlapping windows wrap horizontally. Each window's visual
//! features are computed once and reused for all the requested labels.

use super::check_panorama;
use crate::depth_pro::{Deconv, Dense, normalize, resize_bilinear_aa};
use crate::sd::clip::{ClipText, ClipTokenizer};
use crate::sd::ops::{Conv, LayerNorm, Linear, Tensors, add_inplace, attention};
use crate::video::RgbImage;
use anyhow::{Result, ensure};
use std::path::Path;

/// Weights and tokenizer for the optional semantic mask generator.
pub const REPO: &str = "CIDAS/clipseg-rd64-refined";

const SIDE: usize = 352;
const GRID: usize = SIDE / 16;
const TOKENS: usize = GRID * GRID + 1;

fn linear(t: &Tensors, p: &str, input: usize, output: usize) -> Result<Linear> {
    let l = Linear::load(t, p)?;
    l.expect(p, input, output)?;
    Ok(l)
}

fn norm(t: &Tensors, p: &str, d: usize) -> Result<LayerNorm> {
    let l = LayerNorm::load(t, p, 1e-5)?;
    ensure!(l.width() == d, "{p} expected width {d}");
    Ok(l)
}

struct Block {
    pre: LayerNorm,
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    post: LayerNorm,
    up: Linear,
    down: Linear,
}

impl Block {
    fn load(t: &Tensors, p: &str, d: usize, f: usize) -> Result<Self> {
        let attn = |name| linear(t, &format!("{p}.self_attn.{name}_proj"), d, d);
        Ok(Self {
            pre: norm(t, &format!("{p}.layer_norm1"), d)?,
            q: attn("q")?,
            k: attn("k")?,
            v: attn("v")?,
            out: attn("out")?,
            post: norm(t, &format!("{p}.layer_norm2"), d)?,
            up: linear(t, &format!("{p}.mlp.fc1"), d, f)?,
            down: linear(t, &format!("{p}.mlp.fc2"), f, d)?,
        })
    }

    fn attn(&self, x: &[f32], heads: usize) -> Vec<f32> {
        let q = self.q.forward(x, TOKENS);
        let k = self.k.forward(x, TOKENS);
        let v = self.v.forward(x, TOKENS);
        self.out
            .forward(&attention(&q, &k, &v, TOKENS, TOKENS, heads, self.q.n_out / heads, false), TOKENS)
    }

    // The vision transformer is pre-norm with QuickGELU. The decoder uses
    // post-norm and ReLU despite the older checkpoint's decoder_hidden_act.
    fn encode(&self, x: &mut [f32]) {
        let a = self.attn(&self.pre.forward(x, TOKENS), 12);
        add_inplace(x, &a);
        let mut u = self.up.forward(&self.post.forward(x, TOKENS), TOKENS);
        for v in &mut u {
            *v /= 1. + (-1.702 * *v).exp();
        }
        add_inplace(x, &self.down.forward(&u, TOKENS));
    }

    fn decode(&self, mut x: Vec<f32>) -> Vec<f32> {
        let a = self.attn(&x, 4);
        add_inplace(&mut x, &a);
        let mut y = self.pre.forward(&x, TOKENS);
        let mut u = self.up.forward(&y, TOKENS);
        relu(&mut u);
        add_inplace(&mut y, &self.down.forward(&u, TOKENS));
        self.post.forward(&y, TOKENS)
    }
}

fn relu(x: &mut [f32]) {
    for a in x {
        *a = a.max(0.);
    }
}

/// Text-conditioned semantic segmentation for layered world reconstruction.
pub struct ClipSeg {
    tokenizer: ClipTokenizer,
    text: ClipText,
    patch: Dense,
    class: Vec<f32>,
    position: Vec<f32>,
    pre: LayerNorm,
    vision: Vec<Block>,
    reduce: Vec<Linear>,
    scale: Linear,
    bias: Linear,
    decoder: Vec<Block>,
    conv: Conv,
    up: Deconv,
    out: Deconv,
}

impl ClipSeg {
    /// Load the refined RD64 architecture from a local Hugging Face directory.
    pub fn load(dir: &Path) -> Result<Self> {
        let cfg = crate::config::read_config(&dir.join("config.json"))?;
        ensure!(
            cfg["extract_layers"] == serde_json::json!([3, 6, 9])
                && cfg["reduce_dim"] == 64
                && cfg["use_complex_transposed_convolution"] == true,
            "expected a {REPO} configuration"
        );
        let tokenizer = ClipTokenizer::load(dir)?;
        let file = dir.join("model.safetensors");
        let mut t = Tensors::open_renamed(&file, |k| k.strip_prefix("clip.").map(String::from))?;
        t.set_split_f32(true);
        let check = |k: &str, shape: &[usize]| -> Result<()> {
            ensure!(t.shape(k)? == shape, "{k} expected shape {shape:?}");
            Ok(())
        };
        let p = "vision_model.embeddings.patch_embedding.weight";
        check(p, &[768, 3, 16, 16])?;
        let patch = Dense::new(&t.f32(p)?, None, 768, 768)?;
        let class = t.f32("vision_model.embeddings.class_embedding")?;
        let pos = t.f32("vision_model.embeddings.position_embedding.weight")?;
        ensure!(
            class.len() == 768 && pos.len() == 197 * 768,
            "expected CLIP ViT-B/16 position embeddings"
        );
        let mut position = pos[..768].to_vec();
        position.extend(crate::kandinsky_sr::resize_bicubic(&pos[768..], 14, 14, 768, GRID, GRID));
        let pre = norm(&t, "vision_model.pre_layrnorm", 768)?;
        let vision = (0..10)
            .map(|i| Block::load(&t, &format!("vision_model.encoder.layers.{i}"), 768, 3072))
            .collect::<Result<_>>()?;
        let decoder = (0..3)
            .map(|i| Block::load(&t, &format!("decoder.layers.{i}"), 64, 2048))
            .collect::<Result<_>>()?;
        let reduce = (0..3)
            .map(|i| linear(&t, &format!("decoder.reduces.{i}"), 768, 64))
            .collect::<Result<_>>()?;
        let scale = linear(&t, "decoder.film_mul", 512, 64)?;
        let bias = linear(&t, "decoder.film_add", 512, 64)?;
        let tail = "decoder.transposed_convolution";
        check(&format!("{tail}.0.weight"), &[64, 64, 3, 3])?;
        let conv = Conv::load(&t, &format!("{tail}.0"))?;
        let deconv = |i, cin, cout| {
            let name = format!("{tail}.{i}");
            check(&format!("{name}.weight"), &[cin, cout, 4, 4])?;
            check(&format!("{name}.bias"), &[cout])?;
            Deconv::load(&t, &name)
        };
        let up = deconv(2, 64, 32)?;
        let out = deconv(4, 32, 1)?;
        check("text_projection.weight", &[512, 512])?;
        let text = ClipText::from_config(&cfg["text_config"], t)?;
        text.check_tokenizer(&tokenizer)?;
        Ok(Self {
            tokenizer,
            text,
            patch,
            class,
            position,
            pre,
            vision,
            reduce,
            scale,
            bias,
            decoder,
            conv,
            up,
            out,
        })
    }

    fn features(&self, rgb: &[u8]) -> Vec<Vec<f32>> {
        let pixels = normalize(rgb, SIDE, SIDE);
        let mut patches = Vec::with_capacity(3 * SIDE * SIDE);
        for y in 0..GRID {
            for x in 0..GRID {
                for c in 0..3 {
                    for row in 0..16 {
                        let i = ((c * SIDE + y * 16 + row) * SIDE) + x * 16;
                        patches.extend_from_slice(&pixels[i..i + 16]);
                    }
                }
            }
        }
        let mut tokens = self.class.clone();
        tokens.extend(self.patch.fwd(&patches, GRID * GRID));
        add_inplace(&mut tokens, &self.position);
        let mut x = self.pre.forward(&tokens, TOKENS);
        let mut out = Vec::with_capacity(3);
        for (i, b) in self.vision.iter().enumerate() {
            b.encode(&mut x);
            if matches!(i, 3 | 6 | 9) {
                out.push(self.reduce[(9 - i) / 3].forward(&x, TOKENS));
            }
        }
        out.reverse();
        out
    }

    fn logits(&self, features: &[Vec<f32>], label: &[f32]) -> Vec<f32> {
        let scale = self.scale.forward(label, 1);
        let bias = self.bias.forward(label, 1);
        let mut x = features[0].clone();
        for (i, v) in x.iter_mut().enumerate() {
            *v = *v * scale[i % 64] + bias[i % 64];
        }
        for (i, b) in self.decoder.iter().enumerate() {
            if i > 0 {
                add_inplace(&mut x, &features[i]);
            }
            x = b.decode(x);
        }
        let (mut x, h, w) = self.conv.forward(&x[64..], GRID, GRID, 1);
        relu(&mut x);
        let (mut x, h, w) = self.up.fwd(&x, h, w);
        relu(&mut x);
        self.out.fwd(&x, h, w).0
    }

    /// One byte mask (0 or 255) per label, the same dimensions as the
    /// panorama. The threshold is a probability, e.g. 0.5.
    pub fn masks(&self, pano: &RgbImage, labels: &[&str], threshold: f32) -> Result<Vec<Vec<u8>>> {
        check_panorama(pano)?;
        ensure!(threshold > 0. && threshold < 1., "mask threshold must be between 0 and 1");
        ensure!(
            !labels.is_empty() && labels.iter().all(|l| !l.trim().is_empty()),
            "expected non-empty segmentation labels"
        );
        let embeddings: Vec<_> = labels
            .iter()
            .map(|l| self.text.forward_penultimate(&self.tokenizer.encode(l)).1)
            .collect();
        let (w, h) = (pano.width, pano.height);
        let mut scores = vec![vec![0f32; w * h]; labels.len()];
        let mut total = vec![0f32; w];
        let mut tile = Vec::with_capacity(3 * h * h);
        for left in [0, h / 2, h, h + h / 2] {
            tile.clear();
            for row in pano.data.chunks_exact(w * 3) {
                let end = (left + h).min(w);
                tile.extend_from_slice(&row[3 * left..3 * end]);
                tile.extend_from_slice(&row[..3 * (left + h - end)]);
            }
            let image = crate::resample::resize_bilinear_rgb8(&tile, h, h, SIDE, SIDE);
            let features = self.features(&image);
            let mut weights = Vec::with_capacity(h);
            for x in 0..h {
                let q = (std::f32::consts::PI * (x as f32 + 0.5) / h as f32).sin().powi(2);
                total[(left + x) % w] += q;
                weights.push(q);
            }
            for (out, label) in scores.iter_mut().zip(&embeddings) {
                let logits = resize_bilinear_aa(&self.logits(&features, label), 1, SIDE, SIDE, h, h);
                for (src, dst) in logits.chunks_exact(h).zip(out.chunks_exact_mut(w)) {
                    for (x, &v) in src.iter().enumerate() {
                        dst[(left + x) % w] += weights[x] * v;
                    }
                }
            }
        }
        let cut = (threshold / (1. - threshold)).ln();
        scores
            .into_iter()
            .map(|mask| {
                mask.into_iter()
                    .zip(total.iter().cycle())
                    .map(|(s, t)| {
                        ensure!(s.is_finite(), "non-finite CLIPSeg output");
                        Ok(if s > cut * t { 255 } else { 0 })
                    })
                    .collect()
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires the local CLIPSeg checkpoint and reference logits"]
    fn clipseg_reference() -> Result<()> {
        let dir = std::path::PathBuf::from(std::env::var("OXINFER_CLIPSEG_CHECK")?);
        let model = ClipSeg::load(&dir.join("models/clipseg-rd64-refined"))?;
        let rgb = std::fs::read(dir.join("seg.rgb"))?;
        assert_eq!(rgb.len(), SIDE * SIDE * 3);
        let label = model.text.forward_penultimate(&[49406, 2390, 49407]).1;
        let logits = model.logits(&model.features(&rgb), &label);
        let expected = std::fs::read(dir.join("seg.f32"))?;
        assert_eq!(expected.len(), logits.len() * 4);
        let error = expected
            .as_chunks::<4>()
            .0
            .iter()
            .zip(&logits)
            .map(|(x, y)| (f32::from_le_bytes(*x) - y).abs())
            .fold(0., f32::max);
        eprintln!("CLIPSeg max absolute logit difference {error}");
        assert!(logits.iter().all(|v| v.is_finite()) && error < 0.005);
        Ok(())
    }
}
