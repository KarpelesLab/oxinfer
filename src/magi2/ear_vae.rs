//! MAGI-2's audio VAE: εar-VAE (`earlab/EAR_VAE`, `pretrained_weight/ear_vae_44k.pyt`, a
//! `torch.save` state dict), ported from earlab's own code (`model/ear_vae.py`,
//! `model/autoencoders.py`, `model/transformer.py` of
//! <https://github.com/Eps-Acoustic-Revolution-Lab/EAR_VAE>, Apache-2.0).
//!
//! It is Stable Audio's Oobleck autoencoder ([`super::audio_vae::Oobleck`]: strides 2, 4, 4, 4
//! and 8, so 1024 samples of stereo 44.1 kHz per latent of 64 channels) with a small transformer
//! on the latents before the decoder (`transformers`, stable-audio-tools' `ContinuousTransformer`:
//! two pre-norm blocks of width 64, heads of 32 with rotary embeddings over the whole head,
//! bias-free LayerNorms (`beta` a zero buffer), bidirectional attention without biases, a SwiGLU
//! feed-forward of 256). The encoder's posterior is `std = softplus(scale)`; [`EarVae::encode`]
//! returns its mean (earlab's `encode(use_sample=False)`).
//!
//! MAGI-2 ships `audio_latent_stats.safetensors` (`mean` and `std`, 64 values each) to normalize
//! the latents. How MAGI-2 applies them is inferred (its code is not read here): as a
//! per-channel `(z - mean) / std` after encoding and `x * std + mean` before decoding, the way
//! the preview applies its (identity) `SA_RESCALE_MEAN` / `SA_RESCALE_STD`
//! ([`LatentStats`], [`EarVae::decode_normalized`], [`EarVae::encode_normalized`]).

use super::audio_vae::{Oobleck, OobleckConfig, softplus, transpose};
use crate::arktts::codec::Conv;
use crate::safetensors::ModelFiles;
use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

/// The checkpoint's file name in the εar-VAE repository (`pretrained_weight/`).
pub const EAR_VAE_44K: &str = "ear_vae_44k.pyt";

/// `config/model_config.json` of the 44.1 kHz release, used when the checkpoint comes alone (as
/// MAGI-2's instructions download it).
fn release_config() -> Value {
    json!({
        "transformer": {"depth": 2, "config": {"rotary_pos_emb": true, "dim_heads": 32}},
        "encoder": {"config": {"in_channels": 2, "channels": 128, "c_mults": [1, 2, 4, 8, 16],
            "strides": [2, 4, 4, 4, 8], "latent_dim": 128, "use_snake": true}},
        "decoder": {"config": {"out_channels": 2, "channels": 128, "c_mults": [1, 2, 4, 8, 16],
            "strides": [2, 4, 4, 4, 8], "latent_dim": 64, "use_nearest_upsample": false,
            "use_snake": true, "final_tanh": false}},
        "latent_dim": 64, "downsampling_ratio": 1024, "io_channels": 2
    })
}

/// The latent normalization of MAGI-2 (`audio_latent_stats.safetensors`).
#[derive(Clone, Debug)]
pub struct LatentStats {
    pub mean: Vec<f32>,
    pub std: Vec<f32>,
}

impl LatentStats {
    pub fn load(path: &Path) -> Result<Self> {
        let f = ModelFiles::open_file(path, false)?;
        Self::from_files(&f)
    }

    pub fn from_files(f: &ModelFiles) -> Result<Self> {
        let (mean, std) = (f.f32("mean")?, f.f32("std")?);
        if mean.len() != std.len() || mean.is_empty() {
            bail!("audio latent stats: {} means for {} deviations", mean.len(), std.len());
        }
        Ok(Self { mean, std })
    }

    /// `(z - mean) / std` per channel of channel-major `z` (`[channels, t]`).
    pub fn normalize(&self, z: &mut [f32]) {
        self.per_channel(z, |v, m, s| (v - m) / s);
    }

    /// `x * std + mean` per channel of channel-major `x` (`[channels, t]`).
    pub fn denormalize(&self, x: &mut [f32]) {
        self.per_channel(x, |v, m, s| v * s + m);
    }

    fn per_channel(&self, x: &mut [f32], f: impl Fn(f32, f32, f32) -> f32) {
        let t = x.len() / self.mean.len();
        for (c, ch) in x.chunks_mut(t.max(1)).enumerate() {
            let (m, s) = (self.mean[c], self.std[c]);
            ch.iter_mut().for_each(|v| *v = f(*v, m, s));
        }
    }
}

fn layer_norm(x: &[f32], (g, b): &(Vec<f32>, Vec<f32>)) -> Vec<f32> {
    let mut y = x.to_vec();
    crate::mistral4::layer_norm_rows(&mut y, g.len(), g, b, 1e-5);
    y
}

/// A linear layer `[out, in]` as a 1x1 convolution over rows (zero bias when it has none).
fn linear(f: &ModelFiles, p: &str) -> Result<Conv> {
    let n = format!("{p}.weight");
    let shape = f.info(&n).with_context(|| format!("missing tensor {n}"))?.shape.clone();
    let [o, i] = shape[..] else {
        bail!("{n}: expected a matrix, got {shape:?}")
    };
    let b = if f.has(&format!("{p}.bias")) {
        f.f32(&format!("{p}.bias"))?
    } else {
        vec![0.0; o]
    };
    if b.len() != o {
        bail!("{p}.bias: {} values for {o} outputs", b.len());
    }
    Ok(Conv::new(&f.f32(&n)?, [o, i, 1], b, 1, 1))
}

struct Block {
    pre_norm: (Vec<f32>, Vec<f32>),
    qkv: Conv,
    out: Conv,
    ff_norm: (Vec<f32>, Vec<f32>),
    /// To `[x, gate]` of `inner` each.
    ff_in: Conv,
    ff_out: Conv,
}

/// The latent transformer (`ContinuousTransformer` without projections, conditioning or
/// masks).
pub struct LatentTransformer {
    blocks: Vec<Block>,
    dim: usize,
    head_dim: usize,
    /// Rotary inverse frequencies (`rot_dim / 2` of them).
    inv_freq: Vec<f32>,
}

impl LatentTransformer {
    /// The blocks under `{prefix}layers.{i}`, `dim_heads` wide heads.
    pub fn load(f: &ModelFiles, prefix: &str, depth: usize, head_dim: usize, rotary: bool) -> Result<Self> {
        let norm = |p: &str| -> Result<(Vec<f32>, Vec<f32>)> {
            let g = f.f32(&format!("{p}.gamma"))?;
            let b = if f.has(&format!("{p}.beta")) {
                f.f32(&format!("{p}.beta"))?
            } else {
                vec![0.0; g.len()]
            };
            Ok((g, b))
        };
        let mut blocks = Vec::with_capacity(depth);
        for i in 0..depth {
            let p = format!("{prefix}layers.{i}");
            let b = Block {
                pre_norm: norm(&format!("{p}.pre_norm"))?,
                qkv: linear(f, &format!("{p}.self_attn.to_qkv"))?,
                out: linear(f, &format!("{p}.self_attn.to_out"))?,
                ff_norm: norm(&format!("{p}.ff_norm"))?,
                ff_in: linear(f, &format!("{p}.ff.ff.0.proj"))?,
                ff_out: linear(f, &format!("{p}.ff.ff.2"))?,
            };
            blocks.push(b);
        }
        let dim = blocks.first().map_or(0, |b| b.pre_norm.0.len());
        if dim == 0 || head_dim == 0 || !dim.is_multiple_of(head_dim) {
            bail!("{prefix}: width {dim} is not heads of {head_dim}");
        }
        for (i, b) in blocks.iter().enumerate() {
            if b.qkv.c_out != 3 * dim || b.out.c_out != dim || b.ff_out.c_out != dim || b.ff_in.c_out != 2 * b.ff_out.c_in() {
                bail!("{prefix}layers.{i}: projections that do not fit a width of {dim}");
            }
        }
        // `RotaryEmbedding(max(dim_heads // 2, 32))`; the reference rotates at most the head.
        let rot = (head_dim / 2).max(32);
        let name = format!("{prefix}rotary_pos_emb.inv_freq");
        let inv_freq = if !rotary {
            Vec::new()
        } else if f.has(&name) {
            f.f32(&name)?
        } else {
            (0..rot / 2).map(|i| 1.0 / 10000f32.powf((2 * i) as f32 / rot as f32)).collect()
        };
        if 2 * inv_freq.len() > head_dim {
            bail!("{prefix}: rotary embeddings of {} over heads of {head_dim}", 2 * inv_freq.len());
        }
        Ok(Self {
            blocks,
            dim,
            head_dim,
            inv_freq,
        })
    }

    /// Rows `[t, dim]` in place.
    pub fn forward(&self, x: &mut [f32]) {
        let (d, hd) = (self.dim, self.head_dim);
        let t = x.len() / d;
        let heads = d / hd;
        let half = self.inv_freq.len();
        // cos / sin of `pos * inv_freq` (float32 products, as the reference's einsum).
        let rope: Vec<(f32, f32)> = (0..t)
            .flat_map(|p| {
                self.inv_freq.iter().map(move |&f| {
                    let a = p as f32 * f;
                    (a.cos(), a.sin())
                })
            })
            .collect();
        let rotate = |v: &mut [f32], p: usize| {
            // `t * cos + rotate_half(t) * sin` over the first `2 * half` values, the frequencies
            // repeated (`cat(freqs, freqs)`).
            for i in 0..half {
                let (c, s) = rope[p * half + i];
                let (a, b) = (v[i], v[i + half]);
                v[i] = a * c - b * s;
                v[i + half] = b * c + a * s;
            }
        };
        let scale = 1.0 / (hd as f32).sqrt();
        for b in &self.blocks {
            let h = layer_norm(x, &b.pre_norm);
            let (mut qkv, _) = b.qkv.forward(&h, t);
            for (p, row) in qkv.chunks_mut(3 * d).enumerate() {
                for head in row[..2 * d].chunks_mut(hd) {
                    rotate(head, p);
                }
            }
            let mut att = vec![0f32; t * d];
            crate::kernels::for_chunks(&mut att, d, t > 1, |r, o| {
                let q = &qkv[r * 3 * d..r * 3 * d + d];
                let mut s = vec![0f32; t];
                for h in 0..heads {
                    let qh = &q[h * hd..(h + 1) * hd];
                    for (j, sj) in s.iter_mut().enumerate() {
                        let k = &qkv[j * 3 * d + d + h * hd..][..hd];
                        *sj = qh.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() * scale;
                    }
                    let m = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let mut z = 0f32;
                    s.iter_mut().for_each(|v| {
                        *v = (*v - m).exp();
                        z += *v;
                    });
                    let oh = &mut o[h * hd..(h + 1) * hd];
                    for (j, &pj) in s.iter().enumerate() {
                        let v = &qkv[j * 3 * d + 2 * d + h * hd..][..hd];
                        let w = pj / z;
                        oh.iter_mut().zip(v).for_each(|(a, &vv)| *a += w * vv);
                    }
                }
            });
            let (o, _) = b.out.forward(&att, t);
            x.iter_mut().zip(&o).for_each(|(v, &a)| *v += a);
            let h = layer_norm(x, &b.ff_norm);
            let (g, _) = b.ff_in.forward(&h, t);
            let inner = b.ff_out.c_in();
            let mut a = vec![0f32; t * inner];
            for (row, gr) in a.chunks_mut(inner).zip(g.chunks(2 * inner)) {
                for (i, v) in row.iter_mut().enumerate() {
                    let gate = gr[inner + i];
                    *v = gr[i] * gate / (1.0 + (-gate).exp());
                }
            }
            let (o, _) = b.ff_out.forward(&a, t);
            x.iter_mut().zip(&o).for_each(|(v, &a)| *v += a);
        }
    }
}

/// εar-VAE: the Oobleck autoencoder, the latent transformer, and MAGI-2's latent statistics
/// when loaded.
pub struct EarVae {
    pub vae: Oobleck,
    pub transformer: Option<LatentTransformer>,
    pub stats: Option<LatentStats>,
}

impl EarVae {
    /// Loads εar-VAE from `path`: the checkpoint (`ear_vae_44k.pyt`, or a safetensors file of the
    /// same tensors), or a folder holding it (earlab's layout `pretrained_weight/` and `config/`,
    /// or the file beside a `model_config.json`). The configuration is `model_config.json` beside
    /// the checkpoint or in `../config/`, else the 44.1 kHz release's. MAGI-2's
    /// `audio_latent_stats.safetensors`, when found beside the checkpoint or in its parent folder,
    /// is attached as [`EarVae::stats`].
    pub fn load(path: &Path) -> Result<Self> {
        let weights = if path.is_dir() {
            [path.join(EAR_VAE_44K), path.join("pretrained_weight").join(EAR_VAE_44K)]
                .into_iter()
                .find(|p| p.is_file())
                .with_context(|| format!("{}: no {EAR_VAE_44K}", path.display()))?
        } else {
            path.to_path_buf()
        };
        let dir = weights.parent().map(Path::to_path_buf).unwrap_or_default();
        let up = dir.parent().map(Path::to_path_buf).unwrap_or_default();
        let near = |name: &str, extra: &[PathBuf]| -> Option<PathBuf> {
            let mut c = vec![dir.join(name), up.join(name)];
            c.extend_from_slice(extra);
            if path.is_dir() {
                c.insert(0, path.join(name));
            }
            c.into_iter().find(|p| p.is_file())
        };
        let cfg = match near("model_config.json", &[up.join("config").join("model_config.json")]) {
            Some(p) => crate::config::read_config(&p)?,
            None => release_config(),
        };
        let files = ModelFiles::open_file(&weights, false)?;
        let mut vae = Self::from_files(&cfg, &files, true)?;
        if let Some(p) = near("audio_latent_stats.safetensors", &[]) {
            vae.stats = Some(LatentStats::load(&p)?);
        }
        Ok(vae)
    }

    /// From earlab's `model_config.json` (`encoder`, `decoder`, `transformer`) and the state
    /// dict's tensors; the sample rate follows the hop (1024: 44.1 kHz, 960: 48 kHz).
    pub fn from_files(c: &Value, f: &ModelFiles, encoder: bool) -> Result<Self> {
        let dec = c.pointer("/decoder/config").context("εar-VAE config: no decoder.config")?;
        let mut cfg = OobleckConfig::from_json(dec, c.pointer("/encoder/config"), 44100)?;
        cfg.sample_rate = c
            .get("sample_rate")
            .and_then(|v| v.as_u64())
            .map_or(if cfg.hop() == 960 { 48000 } else { 44100 }, |v| v as u32);
        let transformer = match c.get("transformer") {
            Some(t) if !t.is_null() => {
                let depth = t
                    .get("depth")
                    .and_then(|v| v.as_u64())
                    .context("εar-VAE config: no transformer.depth")?;
                let tc = t.get("config");
                let head = tc.and_then(|c| c.get("dim_heads")).and_then(|v| v.as_u64()).unwrap_or(64);
                let rotary = tc.and_then(|c| c.get("rotary_pos_emb")).and_then(|v| v.as_bool()).unwrap_or(true);
                for k in ["dim_in", "dim_out", "cond_token_dim", "global_cond_dim"] {
                    if tc.and_then(|c| c.get(k)).is_some_and(|v| !v.is_null()) {
                        bail!("εar-VAE config: transformer.{k} is not supported");
                    }
                }
                for k in ["causal", "conformer", "cross_attend", "use_sinusoidal_emb", "use_abs_pos_emb"] {
                    if tc.and_then(|c| c.get(k)).and_then(|v| v.as_bool()).unwrap_or(false) {
                        bail!("εar-VAE config: transformer.{k} is not supported");
                    }
                }
                let tr = LatentTransformer::load(f, "transformers.", depth as usize, head as usize, rotary)?;
                if tr.dim != cfg.latent_dim {
                    bail!("εar-VAE: a transformer of {} for {} latent channels", tr.dim, cfg.latent_dim);
                }
                Some(tr)
            }
            _ => None,
        };
        Ok(Self {
            vae: Oobleck::load(f, "", cfg, encoder)?,
            transformer,
            stats: None,
        })
    }

    pub fn sample_rate(&self) -> u32 {
        self.vae.cfg.sample_rate
    }

    /// Latent channels (64).
    pub fn latent_channels(&self) -> usize {
        self.vae.cfg.latent_dim
    }

    /// Samples per latent (1024).
    pub fn hop(&self) -> usize {
        self.vae.cfg.hop()
    }

    /// Latents `[latent_channels, t]` in the VAE's own scale to stereo audio `[2, t * hop]`.
    pub fn decode(&self, latents: &[f32]) -> Result<Vec<f32>> {
        let c = self.latent_channels();
        if latents.is_empty() || !latents.len().is_multiple_of(c) {
            bail!("εar-VAE: {} values are not {c} latent channels", latents.len());
        }
        self.decode_rows(&transpose(latents, c, latents.len() / c))
    }

    /// Latent rows `[t, latent_channels]` in the VAE's own scale to `[2, t * hop]`.
    pub fn decode_rows(&self, rows: &[f32]) -> Result<Vec<f32>> {
        let mut z = rows.to_vec();
        if let Some(tr) = &self.transformer {
            tr.forward(&mut z);
        }
        self.vae.decode_rows(&z)
    }

    /// Normalized latents `[latent_channels, t]` (MAGI-2's scale): `x * std + mean`, then
    /// [`EarVae::decode`].
    pub fn decode_normalized(&self, latents: &[f32]) -> Result<Vec<f32>> {
        let stats = self.stats.as_ref().context("εar-VAE: no latent statistics loaded")?;
        let mut z = latents.to_vec();
        stats.denormalize(&mut z);
        self.decode(&z)
    }

    /// Stereo audio `[2, n]` at the sample rate to the posterior mean `[latent_channels,
    /// ceil(n / hop)]` (the audio zero-padded to whole latents).
    pub fn encode(&self, pcm: &[f32]) -> Result<Vec<f32>> {
        Ok(self.encode_posterior(pcm)?.0)
    }

    /// The posterior's mean and standard deviation (`softplus(scale)`), each
    /// `[latent_channels, t]`.
    pub fn encode_posterior(&self, pcm: &[f32]) -> Result<(Vec<f32>, Vec<f32>)> {
        let (m, s) = self.vae.encode_rows(pcm, softplus)?;
        let c = self.latent_channels();
        let t = m.len() / c;
        Ok((transpose(&m, t, c), transpose(&s, t, c)))
    }

    /// [`EarVae::encode`] normalized with MAGI-2's statistics: `(mean - stats.mean) / stats.std`.
    pub fn encode_normalized(&self, pcm: &[f32]) -> Result<Vec<f32>> {
        let stats = self.stats.as_ref().context("εar-VAE: no latent statistics loaded")?;
        let mut z = self.encode(pcm)?;
        stats.normalize(&mut z);
        Ok(z)
    }
}

#[cfg(all(test, has_test_data))]
mod tests {
    use super::*;
    use crate::magi2::audio_vae::tests::{fixture, max_diff};

    fn ear() -> (ModelFiles, EarVae) {
        let f = fixture("magi2_audio_ear_tiny.safetensors");
        let c: Value = serde_json::from_str(f.metadata("config").unwrap()).unwrap();
        let mut vae = EarVae::from_files(&c, &f, true).unwrap();
        vae.stats = Some(LatentStats {
            mean: f.f32("test.stats.mean").unwrap(),
            std: f.f32("test.stats.std").unwrap(),
        });
        (f, vae)
    }

    /// `tools/magi2_audio_tiny.py`: a tiny εar-VAE (strides 2 and 4, 32 latent channels, two
    /// transformer blocks of one 32-wide head) through earlab's code in float32.
    #[test]
    fn transformer_matches_the_reference() {
        let (f, vae) = ear();
        let lat = f.f32("test.latents").unwrap();
        let mut z = transpose(&lat, 32, lat.len() / 32);
        vae.transformer.as_ref().unwrap().forward(&mut z);
        assert!(max_diff(&z, &f.f32("test.transformed").unwrap()) < 1e-4);
    }

    #[test]
    fn decode_matches_the_reference() {
        let (f, vae) = ear();
        assert_eq!((vae.hop(), vae.latent_channels(), vae.sample_rate()), (8, 32, 44100));
        let lat = f.f32("test.latents").unwrap();
        let want = f.f32("test.decoded").unwrap();
        let peak = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1.0);
        let d = max_diff(&vae.decode(&lat).unwrap(), &want);
        assert!(d < 2e-5 * peak, "max diff {d}");
        let d = max_diff(&vae.decode_normalized(&lat).unwrap(), &f.f32("test.decoded_norm").unwrap());
        assert!(d < 1e-4 * peak, "normalized: max diff {d}");
    }

    #[test]
    fn encode_matches_the_reference() {
        let (f, vae) = ear();
        let w = f.f32("test.wave").unwrap();
        let (m, s) = vae.encode_posterior(&w).unwrap();
        assert!(max_diff(&m, &f.f32("test.enc_mean").unwrap()) < 1e-4);
        assert!(max_diff(&s, &f.f32("test.enc_std").unwrap()) < 1e-4);
        // Normalization inverts denormalization.
        let mut z = vae.encode_normalized(&w).unwrap();
        vae.stats.as_ref().unwrap().denormalize(&mut z);
        assert!(max_diff(&z, &m) < 1e-5);
    }
}
