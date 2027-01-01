//! The ZONOS3-Small audio input path. Both speech references and user audio
//! pass through a 44.16 kHz wave encoder and a bidirectional reference
//! transformer. The resulting rows replace the text and codebook embeddings
//! before the language model's first RMS norm.
mod attention;
mod reference;
mod resample;

use crate::kernels::{self, for_chunks};
use crate::sd::ops::{f32_to_bf16, gelu_erf_f32};
use crate::zonos::file::{Gg, Mat};
use anyhow::{Result, ensure};
use attention::Attention;
use reference::Reference;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

const RATE: usize = 44100;
const FRAME: usize = 2940;
const PATCH: usize = 92;
const LATENT: usize = 1024;
const DIM: usize = 2560;
const SLOTS: usize = 8;
const EPS: f32 = 1e-5;
const LOOKAHEAD: usize = 4;
const BLOCK: usize = 256;

/// The two input GGUF files for ZONOS3-Small.
pub struct Wave {
    filter: resample::Filter,
    stages: Vec<Stage>,
    reference: Reference,
    weight_bytes: usize,
}

fn check(cancel: &AtomicBool) -> Result<()> {
    ensure!(!cancel.load(Ordering::Relaxed), "cancelled");
    Ok(())
}

impl Wave {
    /// Open the directory containing `wave-encoder.gguf` and `refcomp.gguf`.
    pub fn load(dir: &Path) -> Result<Self> {
        let g = Gg::open(&dir.join("wave-encoder.gguf"), "zonos3_wave_encoder")?;
        let r = Gg::open(&dir.join("refcomp.gguf"), "zonos3_refcomp")?;
        ensure!(
            g.usize("sample_rate")? == RATE
                && g.usize("internal_sample_rate")? == 44160
                && g.usize("frame_samples")? == FRAME
                && g.usize("internal_frame_samples")? == 2944
                && g.usize("patch_samples")? == PATCH
                && g.usize("latent_dim")? == LATENT
                && g.usize("lookahead")? == LOOKAHEAD
                && g.usize("stage_count")? == 6
                && g.f64("layer_norm_epsilon")? as f32 == EPS
                && g.f64("rope.freq_base")? == 10000.,
            "unsupported ZONOS3-Small wave encoder layout"
        );
        let mut width = PATCH;
        let mut stages = Vec::new();
        for i in 0..6 {
            let stage = Stage::load(&g, i, width)?;
            width = stage.out.n_out * stage.merge;
            stages.push(stage);
        }
        let filter = resample::Filter::internal(&g.f32("resample.kernel", &resample::KERNEL_SHAPE)?)?;
        let weight_bytes = (g.path.metadata()?.len() + r.path.metadata()?.len()) as usize;
        Ok(Self {
            filter,
            stages,
            reference: Reference::load(&r)?,
            weight_bytes,
        })
    }

    /// Total bytes of the two weight files.
    pub fn bytes(&self) -> usize {
        self.weight_bytes
    }

    /// Mono PCM to rows of 2560 values, grouping 2 frames per voice reference
    /// row or 4 frames per user audio row (ASR, translation and chat).
    /// Checks cancellation between layers and attention tiles.
    pub fn encode_with_cancel(&self, samples: &[f32], sample_rate: usize, compression: usize, cancel: &AtomicBool) -> Result<Vec<f32>> {
        ensure!(matches!(compression, 2 | 4), "ZONOS3-Small expects 2 or 4 frames per row");
        check(cancel)?;
        let mut x = self.filter.patches(samples, sample_rate)?;
        for stage in &self.stages {
            x = stage.forward(x, cancel)?;
        }
        // Training's prepare_batch_frames rounds just these latents to bf16.
        for v in &mut x {
            *v = kernels::bf16_to_f32(f32_to_bf16(*v));
        }
        self.reference.forward(x, compression, cancel)
    }
}

struct Stage {
    input: Option<Mat>,
    layers: Vec<Layer>,
    out: Mat,
    context: usize,
    merge: usize,
}

struct Layer {
    attn_norm: (Vec<f32>, Vec<f32>),
    qkv: Mat,
    out: Mat,
    attn_scale: Vec<f32>,
    ffn_norm: (Vec<f32>, Vec<f32>),
    up: Mat,
    down: Mat,
    ffn_scale: Vec<f32>,
}

impl Stage {
    fn load(g: &Gg, i: usize, input: usize) -> Result<Self> {
        let p = format!("stage.{i}");
        let heads = g.usize(&format!("{p}.heads"))?;
        let context = g.usize(&format!("{p}.context"))?;
        let merge = g.usize(&format!("{p}.merge"))?;
        ensure!(
            heads == [8, 12, 12, 12, 12, 20][i]
                && (1..=1024).contains(&context)
                && merge == if i == 5 { 1 } else { 2 }
                && g.usize(&format!("{p}.layers"))? == 2,
            "invalid ZONOS3-Small wave encoder stage {i}"
        );
        let d = heads * 64;
        let input = if i == 1 {
            ensure!(
                input == d && !g.has(&format!("{p}.in_proj.weight")),
                "unexpected wave stage {i} input"
            );
            None
        } else {
            Some(g.mat(&format!("{p}.in_proj.weight"), d, input)?)
        };
        let out = g.mat(&format!("{p}.out_proj.weight"), [384, 384, 384, 384, 640, LATENT][i], d)?;
        let mut layers = Vec::new();
        for j in 0..2 {
            let p = format!("{p}.layer.{j}");
            let norm = |s: &str| -> Result<_> {
                Ok((
                    g.f32(&format!("{p}.{s}_norm.weight"), &[d])?,
                    g.f32(&format!("{p}.{s}_norm.bias"), &[d])?,
                ))
            };
            layers.push(Layer {
                attn_norm: norm("attn")?,
                qkv: g.mat(&format!("{p}.qkv.weight"), 3 * d, d)?,
                out: g.mat(&format!("{p}.attn_out.weight"), d, d)?,
                attn_scale: g.f32(&format!("{p}.attn_scale"), &[d])?,
                ffn_norm: norm("ffn")?,
                up: g.mat(&format!("{p}.ffn_up.weight"), 4 * d, d)?,
                down: g.mat(&format!("{p}.ffn_down.weight"), d, 4 * d)?,
                ffn_scale: g.f32(&format!("{p}.ffn_scale"), &[d])?,
            });
        }
        Ok(Self {
            input,
            layers,
            out,
            context,
            merge,
        })
    }

    fn forward(&self, mut x: Vec<f32>, cancel: &AtomicBool) -> Result<Vec<f32>> {
        check(cancel)?;
        if let Some(w) = &self.input {
            x = w.mul(&x, x.len() / w.n_in, true);
        }
        let attn = Attention::local(self.context);
        for layer in &self.layers {
            x = layer.forward(&x, &attn, cancel)?;
        }
        check(cancel)?;
        let mut x = self.out.mul(&x, x.len() / self.out.n_in, true);
        if self.merge == 2 {
            merge_pairs(&mut x, self.out.n_out);
        }
        Ok(x)
    }
}

/// Interleave each pair in channel-major order, halving the token rate.
fn merge_pairs(x: &mut [f32], width: usize) {
    for_chunks(x, 2 * width, x.len() > 32768, |_, pair| {
        let mut tmp = [0.; 2 * 640];
        for i in 0..width {
            tmp[2 * i] = pair[i];
            tmp[2 * i + 1] = pair[width + i];
        }
        pair.copy_from_slice(&tmp[..2 * width]);
    });
}

fn layer_norm(x: &[f32], wb: &(Vec<f32>, Vec<f32>)) -> Vec<f32> {
    let d = wb.0.len();
    let mut y = vec![0.; x.len()];
    for_chunks(&mut y, d, x.len() > 32768, |i, out| {
        let row = &x[i * d..(i + 1) * d];
        let mean = row.iter().sum::<f32>() / d as f32;
        let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
        let gain = (var + EPS).sqrt().recip();
        for j in 0..d {
            out[j] = (row[j] - mean) * gain * wb.0[j] + wb.1[j];
        }
    });
    y
}

fn gelu(x: &mut [f32]) {
    for_chunks(x, 4096, x.len() > 32768, |_, row| {
        kernels::wide(|| {
            for v in row {
                *v = gelu_erf_f32(*v);
            }
        })
    });
}

fn add_scaled(x: &mut [f32], delta: &[f32], weight: &[f32]) {
    let d = weight.len();
    for_chunks(x, d, x.len() > 32768, |i, row| {
        let delta = &delta[i * d..(i + 1) * d];
        for j in 0..d {
            row[j] += delta[j] * weight[j];
        }
    });
}

impl Layer {
    fn forward(&self, x: &[f32], attn: &Attention, cancel: &AtomicBool) -> Result<Vec<f32>> {
        // Limit QKV and FFN storage independently of clip duration. Each tile
        // sees the original input on both sides of the query span.
        let d = self.qkv.n_in;
        let mut y = x.to_vec();
        let tile = 8 * BLOCK;
        for (i, out) in y.chunks_mut(tile * d).enumerate() {
            check(cancel)?;
            let n = out.len() / d;
            let first = i * tile;
            let lo = first.saturating_sub(attn.back);
            let hi = (first + n + attn.ahead).min(x.len() / d);
            {
                let a = layer_norm(&x[lo * d..hi * d], &self.attn_norm);
                let qkv = self.qkv.mul(&a, hi - lo, true);
                let values = attn.forward(&qkv, d, first - lo, n, None, cancel)?;
                let delta = self.out.mul(&values, n, true);
                add_scaled(out, &delta, &self.attn_scale);
            }
            check(cancel)?;
            let mut up = self.up.mul(&layer_norm(out, &self.ffn_norm), n, true);
            gelu(&mut up);
            add_scaled(out, &self.down.mul(&up, n, true), &self.ffn_scale);
        }
        Ok(y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merges_interleave_time_within_channel() {
        let mut x = [1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12.];
        merge_pairs(&mut x, 3);
        assert_eq!(x, [1., 4., 2., 5., 3., 6., 7., 10., 8., 11., 9., 12.]);
    }
}
