//! Chroma (`lodestones/Chroma1-HD`, diffusers `ChromaPipeline` / `ChromaTransformer2DModel`):
//! FLUX.1 `[schnell]` with the per-block modulation layers pruned. What differs from FLUX.1 is
//! here; the blocks, RoPE, VAE, T5 encoder and scheduler are the FLUX ones.
//!
//! - No CLIP and no pooled-text projection, no guidance embedding. Every modulation vector of
//!   the transformer (shift / scale / gate of each block and the final shift / scale: 344 vectors
//!   for 19 + 38 blocks) comes from one small network, the [`Approximator`]
//!   (`distilled_guidance_layer`), run on a batch of inputs
//!   `[timestep features | guidance features (of 0) | modulation index features]`
//!   ([`approximator_input`]).
//! - The T5 encoder runs with the tokenizer's attention mask, and the transformer gets a token
//!   mask that keeps the prompt's tokens and the first padding token ([`text_mask`]). diffusers
//!   hands that mask to the attention as a float `mask[i] * mask[j]`, which PyTorch's
//!   `scaled_dot_product_attention` adds to the scores (a boolean mask would exclude keys): a
//!   pair of kept tokens gets `+1`, any pair with a masked token `+0`, so masked padding is
//!   attended `e` times less by the kept tokens instead of not at all. This module reproduces
//!   that (`crate::sd::ops::attention_bias`).
//! - Guidance is true classifier-free guidance against a negative prompt (two passes per step).

use super::transformer::{Layout, silu, timestep_proj};
use super::weights::{Dense, Loader};
use crate::kernels::for_chunks;
use anyhow::{Result, bail};

/// The approximator's sizes (`approximator_*` of `transformer/config.json`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ApproxConfig {
    /// Input width: a quarter for the timestep, a quarter for the guidance value, half for the
    /// modulation index.
    pub channels: usize,
    pub hidden: usize,
    pub layers: usize,
}

impl Default for ApproxConfig {
    fn default() -> Self {
        Self {
            channels: 64,
            hidden: 5120,
            layers: 5,
        }
    }
}

/// The modulation vectors a transformer of `doubles` + `singles` blocks reads: 3 per single
/// block, 6 per stream of a double block, 2 for the output head.
pub fn modulation_count(doubles: usize, singles: usize) -> usize {
    3 * singles + 12 * doubles + 2
}

/// `ChromaCombinedTimestepTextProjEmbeddings`: one row per modulation index `i` in `0..count`,
/// `[timestep_proj(t, c / 4) | timestep_proj(0, c / 4) | timestep_proj(1000 i, c / 2)]` with
/// `c = channels`; `t` is the timestep in [0, 1000] (sigma * 1000). The guidance value is the
/// constant 0 of the reference.
pub fn approximator_input(t: f32, count: usize, channels: usize) -> Vec<f32> {
    let q = channels / 4;
    let mut head = timestep_proj(t, q);
    head.extend(timestep_proj(0.0, q));
    let mut x = Vec::with_capacity(count * channels);
    for i in 0..count {
        x.extend_from_slice(&head);
        x.extend(timestep_proj(i as f32 * 1000.0, channels - 2 * q));
    }
    x
}

/// The transformer's text mask for a prompt of `tokens` tokens (end-of-sequence included)
/// padded to `len`: 1 for the prompt and the first padding token, 0 for the other padding
/// (`mask_indices <= seq_lengths` in `ChromaPipeline._get_t5_prompt_embeds`).
pub fn text_mask(tokens: usize, len: usize) -> Vec<f32> {
    (0..len).map(|i| if i <= tokens { 1.0 } else { 0.0 }).collect()
}

/// The mask over the joint sequence `[text; image]`: the text mask, then ones. None when no
/// token is masked (a constant added to every score changes nothing).
pub fn joint_mask(text: &[f32], n_img: usize) -> Option<Vec<f32>> {
    if text.iter().all(|&m| m == 1.0) {
        return None;
    }
    let mut m = text.to_vec();
    m.resize(text.len() + n_img, 1.0);
    Some(m)
}

/// `ChromaApproximator`: a linear input layer, residual blocks `x + linear_2(silu(linear_1(
/// rms_norm(x))))` and a linear output layer of the transformer's width.
pub struct Approximator<'a> {
    pub cfg: ApproxConfig,
    in_proj: Dense<'a>,
    /// Per block: the RMS norm weight, `linear_1`, `linear_2`.
    blocks: Vec<(Vec<f32>, Dense<'a>, Dense<'a>)>,
    out_proj: Dense<'a>,
}

/// `torch.nn.RMSNorm(eps=None)` in float32: `torch.finfo(torch.float32).eps`.
const RMS_EPS: f64 = 1.192_092_9e-7;

impl<'a> Approximator<'a> {
    /// The tensor name of the input layer, in both layouts.
    pub const PROBE: &'static str = "distilled_guidance_layer.in_proj.weight";

    /// The sizes of the approximator stored in a checkpoint without `config.json`.
    pub fn infer(ld: &Loader, layout: Layout) -> Result<ApproxConfig> {
        let (hidden, channels) = ld.shape2(Self::PROBE)?;
        let lin = if layout == Layout::Bfl { "in_layer" } else { "linear_1" };
        let layers = (0..)
            .take_while(|i| ld.has(&format!("distilled_guidance_layer.layers.{i}.{lin}.weight")))
            .count();
        Ok(ApproxConfig { channels, hidden, layers })
    }

    /// Loads `distilled_guidance_layer.*` (diffusers names, or the original ones: `in_layer` /
    /// `out_layer` / `norms.N.scale`). The weights stay as stored (never quantized at load: 344
    /// rows steer every block).
    pub fn load(ld: &Loader<'a>, layout: Layout, cfg: ApproxConfig, out_dim: usize) -> Result<Self> {
        let p = "distilled_guidance_layer";
        let (l1, l2, nw) = if layout == Layout::Bfl {
            ("in_layer", "out_layer", "scale")
        } else {
            ("linear_1", "linear_2", "weight")
        };
        let in_proj = ld.dense(&format!("{p}.in_proj"), false)?;
        let out_proj = ld.dense(&format!("{p}.out_proj"), false)?;
        // (Grown as the layers are found: a config's count is not trusted with memory.)
        let mut blocks = Vec::new();
        for i in 0..cfg.layers {
            blocks.push((
                ld.f32(&format!("{p}.norms.{i}.{nw}"))?,
                ld.dense(&format!("{p}.layers.{i}.{l1}"), false)?,
                ld.dense(&format!("{p}.layers.{i}.{l2}"), false)?,
            ));
        }
        let a = Self {
            cfg,
            in_proj,
            blocks,
            out_proj,
        };
        a.check(out_dim)?;
        Ok(a)
    }

    /// An approximator over given layers (tests, converters).
    pub fn from_parts(in_proj: Dense<'a>, blocks: Vec<(Vec<f32>, Dense<'a>, Dense<'a>)>, out_proj: Dense<'a>) -> Result<Self> {
        let cfg = ApproxConfig {
            channels: in_proj.n_in,
            hidden: in_proj.n_out,
            layers: blocks.len(),
        };
        let out_dim = out_proj.n_out;
        let a = Self {
            cfg,
            in_proj,
            blocks,
            out_proj,
        };
        a.check(out_dim)?;
        Ok(a)
    }

    fn check(&self, out_dim: usize) -> Result<()> {
        let c = &self.cfg;
        let h = c.hidden;
        if !c.channels.is_multiple_of(8) {
            bail!("Chroma approximator: {} input channels (expected a multiple of 8)", c.channels);
        }
        if (self.in_proj.n_in, self.in_proj.n_out) != (c.channels, h) || (self.out_proj.n_in, self.out_proj.n_out) != (h, out_dim) {
            bail!(
                "Chroma approximator: layers {}x{} .. {}x{} do not fit {} -> {h} -> {out_dim}",
                self.in_proj.n_out,
                self.in_proj.n_in,
                self.out_proj.n_out,
                self.out_proj.n_in,
                c.channels
            );
        }
        for (n, a, b) in &self.blocks {
            if n.len() != h || (a.n_in, a.n_out, b.n_in, b.n_out) != (h, h, h, h) {
                bail!("Chroma approximator: a block is not {h} wide");
            }
        }
        Ok(())
    }

    /// The layers (weight accounting).
    pub fn lins(&self) -> Vec<&Dense<'a>> {
        let mut v = vec![&self.in_proj, &self.out_proj];
        for (_, a, b) in &self.blocks {
            v.extend([a, b]);
        }
        v
    }

    /// `x` is `[rows, channels]`; returns `[rows, out_dim]`.
    pub fn forward(&self, x: &[f32], rows: usize) -> Vec<f32> {
        let h = self.cfg.hidden;
        let mut y = self.in_proj.forward(x, rows);
        for (w, l1, l2) in &self.blocks {
            let mut n = y.clone();
            for_chunks(&mut n, h, rows > 8, |_, r| {
                let ms = r.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / h as f64;
                let inv = (1.0 / (ms + RMS_EPS).sqrt()) as f32;
                for (v, &g) in r.iter_mut().zip(w) {
                    *v = *v * inv * g;
                }
            });
            let mut a = l1.forward(&n, rows);
            for_chunks(&mut a, h, rows > 8, |_, r| r.iter_mut().for_each(|v| *v = silu(*v)));
            let b = l2.forward(&a, rows);
            for (v, &u) in y.iter_mut().zip(&b) {
                *v += u;
            }
        }
        self.out_proj.forward(&y, rows)
    }

    /// Every modulation vector of a `doubles` + `singles` transformer at timestep `t`
    /// (sigma * 1000): `[modulation_count, out_dim]` in the reference's order (single blocks,
    /// the image streams of the double blocks, their text streams, the head's shift and scale).
    pub fn modulations(&self, t: f32, doubles: usize, singles: usize) -> Vec<f32> {
        let n = modulation_count(doubles, singles);
        self.forward(&approximator_input(t, n, self.cfg.channels), n)
    }
}

/// The reference's modulation table (`[modulation_count, d]`, see [`Approximator::modulations`])
/// in the order the FLUX blocks read theirs: per double block `[image: shift, scale, gate,
/// shift, scale, gate | text: the same]`, per single block `[shift, scale, gate]`, then the
/// head's `[scale, shift]`.
pub fn block_order(table: &[f32], d: usize, doubles: usize, singles: usize) -> Vec<f32> {
    assert_eq!(table.len(), modulation_count(doubles, singles) * d, "Chroma modulation table");
    let row = |i: usize| &table[i * d..(i + 1) * d];
    let mut out = Vec::with_capacity(table.len());
    let (img0, txt0) = (3 * singles, 3 * singles + 6 * doubles);
    for b in 0..doubles {
        out.extend_from_slice(&table[(img0 + 6 * b) * d..(img0 + 6 * b + 6) * d]);
        out.extend_from_slice(&table[(txt0 + 6 * b) * d..(txt0 + 6 * b + 6) * d]);
    }
    out.extend_from_slice(&table[..3 * singles * d]);
    let last = modulation_count(doubles, singles) - 2;
    // The head: the reference chunks (shift, scale); FLUX's layout is (scale, shift).
    out.extend_from_slice(row(last + 1));
    out.extend_from_slice(row(last));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Lin;
    use crate::quant::PageVec;

    /// A layer with weights `w(i, j)` and biases `b(i)`, all exactly representable in bf16.
    fn dense(n_out: usize, n_in: usize, w: impl Fn(usize, usize) -> f32, b: impl Fn(usize) -> f32) -> Dense<'static> {
        let mut v = PageVec::<u16>::zeroed(n_out * n_in);
        for i in 0..n_out {
            for j in 0..n_in {
                let x = w(i, j);
                let h = half::bf16::from_f32(x);
                assert_eq!(h.to_f32(), x, "test weight not exact in bf16");
                v[i * n_in + j] = h.to_bits();
            }
        }
        Dense {
            w: Lin::bf16_owned(v),
            b: Some((0..n_out).map(b).collect()),
            n_out,
            n_in,
        }
    }

    /// `((a mod m) - m / 2) / den`: small dyadic values (what `tools/chroma_tiny.py` writes).
    fn pat(a: usize, m: usize, den: f32) -> f32 {
        ((a % m) as f32 - (m / 2) as f32) / den
    }

    /// The tiny approximator of `tools/chroma_tiny.py` (64 -> 16 -> 8, 2 blocks).
    fn tiny() -> Approximator<'static> {
        let (c, h, o) = (64, 16, 8);
        let blocks = (0..2)
            .map(|l| {
                (
                    (0..h).map(|i| 1.0 + pat(i + l, 5, 16.0)).collect(),
                    dense(h, h, |i, j| pat(3 * i + 5 * j + l, 13, 32.0), |i| pat(i + l, 7, 64.0)),
                    dense(h, h, |i, j| pat(7 * i + 2 * j + l + 1, 11, 32.0), |i| pat(2 * i + l, 5, 64.0)),
                )
            })
            .collect();
        Approximator::from_parts(
            dense(h, c, |i, j| pat(5 * i + 3 * j, 17, 64.0), |i| pat(i, 9, 32.0)),
            blocks,
            dense(o, h, |i, j| pat(2 * i + 7 * j, 19, 32.0), |i| pat(3 * i, 7, 16.0)),
        )
        .unwrap()
    }

    /// diffusers 0.43 `ChromaCombinedTimestepTextProjEmbeddings(num_channels=16, out_dim=5)` at
    /// timestep 637.5 (float32), rows 0 and 3: `tools/chroma_tiny.py --print`.
    #[test]
    fn approximator_input_matches_diffusers() {
        let x = approximator_input(637.5, 5, 64);
        assert_eq!(x.len(), 5 * 64);
        let row0: [f32; 12] = [
            -0.970_546_2,
            0.861_149_5,
            0.607_296_47,
            0.257_885_52,
            0.995_788,
            -0.430_597_84,
            0.803_586_3,
            0.979_748_4,
            0.240_915_16,
            0.508_351_8,
            0.794_475_3,
            0.966_175_5,
        ];
        for (i, w) in row0.iter().enumerate() {
            assert!((x[i] - w).abs() < 2e-6, "row 0 [{i}]: {} vs {w}", x[i]);
        }
        // The guidance features: cos(0) then sin(0).
        assert!(x[16..24].iter().all(|&v| v == 1.0) && x[24..32].iter().all(|&v| v == 0.0));
        // Modulation index 0: cos(0) = 1, sin(0) = 0.
        assert!(x[32..48].iter().all(|&v| v == 1.0) && x[48..64].iter().all(|&v| v == 0.0));
        // Row 3 (index features of 3000): the first cosines and sines.
        let r3 = &x[3 * 64..4 * 64];
        assert_eq!(&r3[..32], &x[..32]);
        let want_cos: [f32; 4] = [-0.975_682_2, -0.999_937_2, 0.996_983_4, 0.832_647_3];
        let want_sin: [f32; 4] = [0.219_189_97, 0.011_206_891, -0.077_614_67, -0.553_803_6];
        for i in 0..4 {
            assert!((r3[32 + i] - want_cos[i]).abs() < 3e-5, "cos {i}: {}", r3[32 + i]);
            assert!((r3[48 + i] - want_sin[i]).abs() < 3e-5, "sin {i}: {}", r3[48 + i]);
        }
    }

    /// The tiny approximator against diffusers 0.43's `ChromaApproximator` with the same weights
    /// (`tools/chroma_tiny.py --print`): modulation rows 0 and 4 of 5 at timestep 637.5.
    #[test]
    fn approximator_matches_diffusers() {
        let a = tiny();
        let n = 5;
        let y = a.forward(&approximator_input(637.5, n, 64), n);
        assert_eq!(y.len(), n * 8);
        let want0: [f32; 8] = TINY_ROW0;
        let want4: [f32; 8] = TINY_ROW4;
        for i in 0..8 {
            assert!((y[i] - want0[i]).abs() < 2e-5, "row 0 [{i}]: {} vs {}", y[i], want0[i]);
            assert!(
                (y[4 * 8 + i] - want4[i]).abs() < 2e-5,
                "row 4 [{i}]: {} vs {}",
                y[4 * 8 + i],
                want4[i]
            );
        }
    }

    // Filled from `tools/chroma_tiny.py --print`.
    const TINY_ROW0: [f32; 8] = [
        -0.491_742_25,
        -0.290_238_86,
        0.352_641_88,
        0.343_593_24,
        0.515_206_75,
        0.146_292_27,
        0.286_308_05,
        -0.160_020_65,
    ];
    const TINY_ROW4: [f32; 8] = [
        -0.282_867_3,
        -0.087_518_8,
        0.166_430_7,
        -0.001_090_787_4,
        -0.077_079_27,
        -0.357_091_55,
        0.284_302_68,
        0.069_989_264,
    ];

    #[test]
    fn masks() {
        // 3 tokens (2 pieces + </s>) padded to 8: the prompt and one padding token are kept.
        assert_eq!(text_mask(3, 8), vec![1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
        // A prompt filling the sequence: everything kept, and no mask at all.
        assert_eq!(text_mask(8, 8), vec![1.0; 8]);
        assert_eq!(text_mask(7, 8), vec![1.0; 8]);
        assert!(joint_mask(&text_mask(8, 8), 4).is_none());
        // The empty negative prompt: </s> and one padding token.
        let m = joint_mask(&text_mask(1, 4), 3).unwrap();
        assert_eq!(m, vec![1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
    }

    #[test]
    fn modulation_order() {
        // 19 + 38 blocks: 344 vectors.
        assert_eq!(modulation_count(19, 38), 344);
        // 2 double + 3 single blocks, width 1: the table holds its row numbers.
        let (d, s) = (2, 3);
        let n = modulation_count(d, s);
        let table: Vec<f32> = (0..n).map(|i| i as f32).collect();
        let o = block_order(&table, 1, d, s);
        // Double 0: image rows 9..15, text rows 21..27; double 1: 15..21, 27..33.
        let want: Vec<f32> = (9..15)
            .chain(21..27)
            .chain(15..21)
            .chain(27..33)
            .chain(0..9)
            .chain([34, 33])
            .map(|i| i as f32)
            .collect();
        assert_eq!(o, want);
    }
}
