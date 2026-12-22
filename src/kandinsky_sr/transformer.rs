//! The Kandinsky ImageSR 2.0 transformer (`kandinsky_image_sr`'s
//! `KandinskyImageSRBakedTransformer3DModel`): the visual blocks of diffusers'
//! `Kandinsky5Transformer3DModel` with everything that depends on the text removed.
//!
//! The super-resolution model always runs on the zero text, so its release has no text encoder,
//! no text blocks and no cross-attention: what those contributed is stored as tables with one
//! row per supported timestep (`baked_timesteps` of `config.json`):
//!
//! - `time_embed_table` `[T, time_dim]`: the timestep embedding (plus the pooled zero text's);
//! - `visual_transformer_blocks.N.xattn_bias_table` `[T, d]`: what the block's cross-attention
//!   added to every token;
//! - `visual_transformer_blocks.N.visual_modulation_table` `[T, 6 d]`: the block's modulation,
//!   `[shift, scale, gate]` of the self-attention then of the feed-forward (a bundle without
//!   `baked_visual_modulation` has the layer instead, `visual_modulation.out_layer`, `9 d` wide
//!   with the cross-attention's third in the middle).
//!
//! A block is: layer norm (no parameters, eps 1e-5) modulated, self-attention (q / k / v with
//! biases, RMS norm of q and k per head, rotary embeddings, q and k rounded to bf16 as the
//! reference's `apply_rotary` does whatever the precision), gated; plus the cross-attention row;
//! layer norm modulated, a GELU (erf) feed-forward without biases, gated. The rotary axes are
//! `[t, y, x]` (`axes_dims`), an image being one frame at `t = 0`. Latents enter as 2 x 2
//! patches (`[dy, dx, channel]` order) and leave through a modulated norm and a linear layer
//! (`[channel, dy, dx]` order).

use crate::flux::rope::Rope;
use crate::flux::transformer::{gated_add, ln_mod_eps, rms_heads_eps, silu};
use crate::flux::weights::{Dense, Loader, forward_many};
use crate::kernels::for_chunks;
use crate::model::Quant;
use crate::safetensors::ModelFiles;
use anyhow::{Context, Result, bail};
use std::path::Path;

/// `nn.LayerNorm`'s default eps (the reference's norms are built without one).
const LN_EPS: f64 = 1e-5;
/// `nn.RMSNorm` without an eps: PyTorch then uses the input type's machine epsilon (float32's,
/// the reference norms q and k in float32).
const RMS_EPS: f32 = f32::EPSILON;
/// Positions per rotary axis the reference has tables for (`Kandinsky5RoPE3D.max_pos`).
pub const MAX_POS: usize = 128;

/// `transformer/config.json`.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Config {
    /// Channels of a latent pixel (the VAE's 16).
    pub in_dim: usize,
    pub out_dim: usize,
    pub time_dim: usize,
    pub model_dim: usize,
    pub ff_dim: usize,
    pub blocks: usize,
    /// Rotary widths of `[t, y, x]`; their sum is a head's width.
    pub axes: [usize; 3],
    /// The timesteps (in `(0, 1)`) the tables have a row for.
    pub timesteps: Vec<f64>,
    /// The side of the latent tile the reference runs the model on (128: 1024 pixels).
    pub latent_size: usize,
    /// The blocks' modulation is a table (else a layer applied to the timestep embedding).
    pub baked_modulation: bool,
}

impl Config {
    pub fn head_dim(&self) -> usize {
        self.axes.iter().sum()
    }

    pub fn heads(&self) -> usize {
        self.model_dim / self.head_dim()
    }

    pub fn from_json(c: &serde_json::Value) -> Result<Self> {
        let u = |k: &str, d: usize| c[k].as_u64().map_or(d, |v| v as usize);
        let list = |k: &str| -> Option<Vec<usize>> {
            c[k].as_array()
                .map(|a| a.iter().filter_map(|v| v.as_u64().map(|x| x as usize)).collect())
        };
        if let Some(class) = c["_class_name"].as_str()
            && class != "KandinskyImageSRBakedTransformer3DModel"
        {
            bail!("transformer class {class} is not supported (the baked ImageSR transformer is)");
        }
        let patch = list("patch_size").unwrap_or_else(|| vec![1, 2, 2]);
        if patch != [1, 2, 2] {
            bail!("patch_size {patch:?} is not supported (1, 2, 2 is)");
        }
        if c["visual_cond"].as_bool().unwrap_or(false) {
            bail!("visual_cond transformers are not supported");
        }
        if let Some(a) = c["attention_type"].as_str()
            && a != "regular"
        {
            bail!("attention_type {a:?} is not supported (regular is)");
        }
        let axes = list("axes_dims").unwrap_or_else(|| vec![16, 24, 24]);
        let [at, ay, ax] = axes[..] else {
            bail!("axes_dims {axes:?}: expected three rotary axes");
        };
        let model_dim = u("model_dim", 2560);
        let head = at + ay + ax;
        if head == 0 || axes.iter().any(|a| a % 2 != 0) || !model_dim.is_multiple_of(head) {
            bail!("rotary axes {axes:?} do not make heads of a {model_dim}-wide model");
        }
        let timesteps: Vec<f64> = c["baked_timesteps"]
            .as_array()
            .map(|a| a.iter().filter_map(|v| v.as_f64()).collect())
            .unwrap_or_default();
        if timesteps.is_empty() {
            bail!("no baked_timesteps: only the baked (text-free) ImageSR transformer is supported");
        }
        let blocks = u("num_visual_blocks", 50);
        if blocks == 0 {
            bail!("num_visual_blocks 0: a transformer of no block");
        }
        crate::config::check_layer_count(blocks)?;
        Ok(Self {
            in_dim: u("in_visual_dim", 16),
            out_dim: u("out_visual_dim", 16),
            time_dim: u("time_dim", 512),
            model_dim,
            ff_dim: u("ff_dim", 10240),
            blocks,
            axes: [at, ay, ax],
            timesteps,
            latent_size: u("baked_latent_size", 128),
            baked_modulation: c["baked_visual_modulation"].as_bool().unwrap_or(false),
        })
    }
}

/// A block's modulation: a row per timestep, or the layer that makes it.
enum Modulation {
    /// `[T, 6 d]`.
    Table(Vec<f32>),
    /// `time_dim` to `9 d`.
    Layer(Box<Dense<'static>>),
}

struct Block {
    /// `to_query`, `to_key`, `to_value`.
    qkv: [Dense<'static>; 3],
    /// RMS norm weights of q and k, one head wide.
    norms: [Vec<f32>; 2],
    out: Dense<'static>,
    ff: [Dense<'static>; 2],
    modulation: Modulation,
    /// `[T, d]`.
    xattn: Vec<f32>,
}

impl Block {
    fn bytes(&self) -> usize {
        self.qkv.iter().chain([&self.out]).chain(&self.ff).map(|l| l.bytes()).sum::<usize>()
            + self.xattn.len() * 4
            + match &self.modulation {
                Modulation::Table(t) => t.len() * 4,
                Modulation::Layer(l) => l.bytes(),
            }
    }
}

pub struct SrTransformer {
    pub cfg: Config,
    embed: Dense<'static>,
    /// `[T, time_dim]`.
    time_table: Vec<f32>,
    blocks: Vec<Block>,
    /// The output modulation: `time_dim` to `[shift, scale]`.
    out_mod: Dense<'static>,
    out: Dense<'static>,
    /// Round q and k to bf16 after the rotary embedding, as the reference does (see the module
    /// docs). `OXINFER_KANDINSKY_SR_QK_ROUND=0` at load turns it off, for reference checks: with
    /// the rounding the network amplifies float32 rounding differences a thousand times.
    pub qk_round: bool,
    /// Bytes of weights held (borrowed from the mapped checkpoint or quantized copies).
    pub weight_bytes: usize,
    // Declared last: dropped after every layer borrowing it.
    _files: Box<ModelFiles>,
}

/// Rounds to bf16 and back (ties to even), as `tensor.to(torch.bfloat16)`.
fn round_bf16(x: &mut [f32]) {
    for_chunks(x, 1 << 14, x.len() > 1 << 15, |_, c| {
        for v in c {
            *v = half::bf16::from_f32(*v).to_f32();
        }
    });
}

fn gelu_inplace(x: &mut [f32]) {
    for_chunks(x, 1 << 14, x.len() > 1 << 15, |_, c| {
        crate::kernels::wide(|| c.iter_mut().for_each(|v| *v = crate::sd::ops::gelu_erf_f32(*v)))
    });
}

impl SrTransformer {
    /// Loads a `transformer/` folder (`config.json` and safetensors weights). Float block
    /// matrices are quantized to `quant` (bf16 keeps them as stored, borrowed from the mapping).
    pub fn load(dir: &Path, quant: Quant) -> Result<Self> {
        let cfg_path = dir.join("config.json");
        let cfg = Config::from_json(&crate::config::read_config(&cfg_path)?)?;
        let files = Box::new(ModelFiles::open(dir, cfg!(target_arch = "wasm32"))?);
        // SAFETY: the box's heap block does not move, and every layer borrowing it is dropped
        // before `_files` (field order).
        let fs: &'static ModelFiles = unsafe { &*(files.as_ref() as *const ModelFiles) };
        let ld = Loader { files: fs, quant };
        let (d, nt) = (cfg.model_dim, cfg.timesteps.len());
        let table = |name: &str, width: usize| -> Result<Vec<f32>> {
            let v = ld.f32(name)?;
            if v.len() != nt * width {
                bail!("{name}: {} values, expected {nt} timesteps of {width}", v.len());
            }
            Ok(v)
        };
        let embed = ld.dense("visual_embeddings.in_layer", false)?;
        if (embed.n_out, embed.n_in) != (d, 4 * cfg.in_dim) {
            bail!(
                "visual_embeddings.in_layer is {} from {}, the configuration says {d} from {}",
                embed.n_out,
                embed.n_in,
                4 * cfg.in_dim
            );
        }
        let hd = cfg.head_dim();
        let blocks = (0..cfg.blocks)
            .map(|i| {
                let p = format!("visual_transformer_blocks.{i}");
                let norm = |n: &str| -> Result<Vec<f32>> {
                    let v = ld.f32(&format!("{p}.self_attention.{n}.weight"))?;
                    if v.len() != hd {
                        bail!("{p}.self_attention.{n}: {} values for heads of {hd}", v.len());
                    }
                    Ok(v)
                };
                let modulation = if cfg.baked_modulation {
                    Modulation::Table(table(&format!("{p}.visual_modulation_table"), 6 * d)?)
                } else {
                    let l = ld.dense(&format!("{p}.visual_modulation.out_layer"), false)?;
                    if (l.n_out, l.n_in) != (9 * d, cfg.time_dim) {
                        bail!("{p}.visual_modulation.out_layer is {} from {}", l.n_out, l.n_in);
                    }
                    Modulation::Layer(Box::new(l))
                };
                let qkv = [
                    ld.dense(&format!("{p}.self_attention.to_query"), true)?,
                    ld.dense(&format!("{p}.self_attention.to_key"), true)?,
                    ld.dense(&format!("{p}.self_attention.to_value"), true)?,
                ];
                let out = ld.dense(&format!("{p}.self_attention.out_layer"), true)?;
                let ff = [
                    ld.dense(&format!("{p}.feed_forward.in_layer"), true)?,
                    ld.dense(&format!("{p}.feed_forward.out_layer"), true)?,
                ];
                // (The block's layers at its width: the passes slice by it.)
                let f = ff[0].n_out;
                if qkv.iter().chain([&out]).any(|l| (l.n_out, l.n_in) != (d, d))
                    || f == 0
                    || ff[0].n_in != d
                    || (ff[1].n_out, ff[1].n_in) != (d, f)
                {
                    bail!("{p}: attention or feed-forward layers that are not {d} wide");
                }
                Ok(Block {
                    qkv,
                    norms: [norm("query_norm")?, norm("key_norm")?],
                    out,
                    ff,
                    modulation,
                    xattn: table(&format!("{p}.xattn_bias_table"), d)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let out_mod = ld.dense("out_layer.modulation.out_layer", false)?;
        let out = ld.dense("out_layer.out_layer", false)?;
        if (out_mod.n_out, out_mod.n_in, out.n_out, out.n_in) != (2 * d, cfg.time_dim, 4 * cfg.out_dim, d) {
            bail!(
                "the output layers do not match the configuration ({d} wide, {} channels)",
                cfg.out_dim
            );
        }
        let time_table = table("time_embed_table", cfg.time_dim)?;
        let weight_bytes =
            embed.bytes() + out_mod.bytes() + out.bytes() + time_table.len() * 4 + blocks.iter().map(|b| b.bytes()).sum::<usize>();
        Ok(Self {
            cfg,
            embed,
            time_table,
            blocks,
            out_mod,
            out,
            qk_round: std::env::var("OXINFER_KANDINSKY_SR_QK_ROUND").map_or(true, |v| v != "0"),
            weight_bytes,
            _files: files,
        })
    }

    /// The table row of timestep `t` (in `(0, 1)`), which must be one of `cfg.timesteps` within
    /// 1e-6 as the reference requires.
    pub fn timestep_index(&self, t: f64) -> Result<usize> {
        self.cfg.timesteps.iter().position(|&b| (t - b).abs() <= 1e-6).with_context(|| {
            format!(
                "timestep {t} is not one this model has tables for ({})",
                self.cfg.timesteps.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(", ")
            )
        })
    }

    /// The rotary tables of an `h` x `w` grid of tokens (`[0, y, x]`, row-major), in float32 as
    /// the reference computes them: frequencies `exp(-ln(10000) i / n)` over the `n` pairs of an
    /// axis, angles divided by the axis' `scale` (`model_index.json`'s `scale_factor`).
    pub fn rope(&self, h: usize, w: usize, scale: [f32; 3]) -> Rope {
        assert!(
            h <= MAX_POS && w <= MAX_POS,
            "a {h}x{w} token grid is beyond the {MAX_POS} rotary positions"
        );
        let dim = self.cfg.head_dim();
        let freqs = |n: usize| -> Vec<f32> { (0..n).map(|i| (-(10000f64.ln() as f32) * i as f32 / n as f32).exp()).collect() };
        let [ft, fy, fx] = self.cfg.axes.map(|a| freqs(a / 2));
        let rows = h * w;
        let mut cos = vec![0f32; rows * dim];
        let mut sin = vec![0f32; rows * dim];
        for y in 0..h {
            for x in 0..w {
                let mut o = (y * w + x) * dim;
                for (pos, f, s) in [(0f32, &ft, scale[0]), (y as f32, &fy, scale[1]), (x as f32, &fx, scale[2])] {
                    for &fr in f {
                        let a = pos * fr / s;
                        let (sn, cs) = (a.sin(), a.cos());
                        cos[o] = cs;
                        cos[o + 1] = cs;
                        sin[o] = sn;
                        sin[o + 1] = sn;
                        o += 2;
                    }
                }
            }
        }
        Rope { cos, sin, rows, dim }
    }

    /// The tokens of a channels-last latent `[h * w, in_dim]`: 2 x 2 patches, feature
    /// `(2 dy + dx) * in_dim + channel`.
    fn patchify(&self, z: &[f32], h: usize, w: usize) -> Vec<f32> {
        let c = self.cfg.in_dim;
        let (h2, w2) = (h / 2, w / 2);
        let mut t = vec![0f32; h2 * w2 * 4 * c];
        for_chunks(&mut t, 4 * c, h2 * w2 > 64, |i, r| {
            let (y, x) = (i / w2, i % w2);
            for dy in 0..2 {
                for dx in 0..2 {
                    let src = &z[((2 * y + dy) * w + 2 * x + dx) * c..][..c];
                    r[(2 * dy + dx) * c..][..c].copy_from_slice(src);
                }
            }
        });
        t
    }

    /// The model's prediction (the flow velocity) for the channels-last latent `z`
    /// (`[h * w, in_dim]`, `h` and `w` even) at the timestep of table row `ti`
    /// ([`Self::timestep_index`]); `rope` is [`Self::rope`] of `(h / 2, w / 2)`. Returns
    /// `[h * w, out_dim]`. `after_block(i, tokens)` sees the tokens after each block.
    pub fn forward_with(
        &self,
        z: &[f32],
        h: usize,
        w: usize,
        ti: usize,
        rope: &Rope,
        after_block: &mut dyn FnMut(usize, &[f32]),
    ) -> Vec<f32> {
        let cfg = &self.cfg;
        let (d, heads, hd) = (cfg.model_dim, cfg.heads(), cfg.head_dim());
        assert!(h.is_multiple_of(2) && w.is_multiple_of(2), "latent sides must be even");
        assert_eq!(z.len(), h * w * cfg.in_dim, "latent size");
        let n = (h / 2) * (w / 2);
        assert_eq!(rope.rows, n, "rope table rows");
        assert!(ti < cfg.timesteps.len(), "timestep row");
        let st: Vec<f32> = self.time_table[ti * cfg.time_dim..][..cfg.time_dim]
            .iter()
            .map(|&v| silu(v))
            .collect();
        let mut x = self.embed.forward(&self.patchify(z, h, w), n);
        for (i, b) in self.blocks.iter().enumerate() {
            // [shift, scale, gate] of the self-attention, then of the feed-forward.
            let m: Vec<f32> = match &b.modulation {
                Modulation::Table(t) => t[ti * 6 * d..][..6 * d].to_vec(),
                Modulation::Layer(l) => {
                    let v = l.forward_vec(&st);
                    [&v[..3 * d], &v[6 * d..]].concat()
                }
            };
            let hn = ln_mod_eps(&x, n, &m[d..2 * d], &m[..d], LN_EPS);
            let mut ys = forward_many(&b.qkv.iter().collect::<Vec<_>>(), &hn, n);
            drop(hn);
            let v = ys.pop().unwrap();
            let mut k = ys.pop().unwrap();
            let mut q = ys.pop().unwrap();
            for (t, wn) in [(&mut q, &b.norms[0]), (&mut k, &b.norms[1])] {
                rms_heads_eps(t, wn, hd, RMS_EPS);
                rope.apply(t, heads);
                if self.qk_round {
                    round_bf16(t);
                }
            }
            let a = crate::sd::ops::attention(&q, &k, &v, n, n, heads, hd, false);
            drop((q, k, v));
            gated_add(&mut x, &b.out.forward(&a, n), &m[2 * d..3 * d]);
            drop(a);
            let bias = &b.xattn[ti * d..][..d];
            for_chunks(&mut x, d, n > 16, |_, row| {
                for (v, &c) in row.iter_mut().zip(bias) {
                    *v += c;
                }
            });
            let hn = ln_mod_eps(&x, n, &m[4 * d..5 * d], &m[3 * d..4 * d], LN_EPS);
            let mut f = b.ff[0].forward(&hn, n);
            drop(hn);
            gelu_inplace(&mut f);
            gated_add(&mut x, &b.ff[1].forward(&f, n), &m[5 * d..]);
            after_block(i, &x);
        }
        let om = self.out_mod.forward_vec(&st);
        let y = self.out.forward(&ln_mod_eps(&x, n, &om[d..], &om[..d], LN_EPS), n);
        // Token features are [channel, dy, dx]: FLUX's packing.
        crate::flux::vae::unpack(&y, h, w, cfg.out_dim)
    }

    /// [`Self::forward_with`] without the per-block callback.
    pub fn forward(&self, z: &[f32], h: usize, w: usize, ti: usize, rope: &Rope) -> Vec<f32> {
        self.forward_with(z, h, w, ti, rope, &mut |_, _| {})
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_of_the_release() {
        let c = Config::from_json(&serde_json::json!({
            "_class_name": "KandinskyImageSRBakedTransformer3DModel", "attention_type": "regular", "axes_dims": [32, 48, 48],
            "baked_latent_size": 128, "baked_timesteps": [0.005, 0.15, 0.244], "ff_dim": 10240, "in_visual_dim": 16,
            "model_dim": 2560, "num_visual_blocks": 50, "out_visual_dim": 16, "patch_size": [1, 2, 2], "time_dim": 512,
            "visual_cond": false, "baked_visual_modulation": true
        }))
        .unwrap();
        assert_eq!((c.heads(), c.head_dim(), c.blocks, c.latent_size), (20, 128, 50, 128));
        assert!(c.baked_modulation);
        let bad = |v: serde_json::Value| Config::from_json(&v).is_err();
        // The text-conditioned Kandinsky 5 transformer, other patches, no tables.
        assert!(bad(
            serde_json::json!({"_class_name": "Kandinsky5Transformer3DModel", "baked_timesteps": [0.1]})
        ));
        assert!(bad(serde_json::json!({"patch_size": [1, 1, 1], "baked_timesteps": [0.1]})));
        assert!(bad(serde_json::json!({"visual_cond": true, "baked_timesteps": [0.1]})));
        assert!(bad(serde_json::json!({"attention_type": "nabla", "baked_timesteps": [0.1]})));
        assert!(bad(serde_json::json!({})));
    }
}
