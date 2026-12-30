//! The FLUX.1 rectified-flow transformer (diffusers `FluxTransformer2DModel`, BFL `Flux`):
//! 19 double-stream blocks (separate weights for text and image tokens, joint attention) and 38
//! single-stream blocks (one fused attention + MLP over the joint sequence), adaptive layer-norm
//! modulation from the timestep / guidance / pooled-text embedding, QK RMS norms and 3-axis RoPE.
//!
//! Weights load from a diffusers folder (`transformer/`, split `to_q`/`to_k`/`to_v`) or from the
//! original BFL layout (fused `qkv` / `linear1`, e.g. GGUF files), split into the same layers.
//!
//! Chroma (`ChromaTransformer2DModel`, see [`super::chroma`]) is the same network without the
//! modulation layers, the timestep / guidance / pooled-text embedders: its modulation vectors
//! come from one small approximator network, and its attention takes a token mask.

use super::chroma::{ApproxConfig, Approximator};
use super::rope::Rope;
use super::weights::{Dense, Loader, forward_many};
use crate::kernels::{for_chunks, gelu_tanh};
use crate::model::Quant;
use crate::safetensors::ModelFiles;
use anyhow::{Context, Result, bail};
use std::path::Path;

/// Architecture hyper-parameters (`transformer/config.json`).
#[derive(Clone, Debug, PartialEq, Default)]
#[non_exhaustive]
pub struct Config {
    pub in_channels: usize,
    pub out_channels: usize,
    pub num_layers: usize,
    pub num_single_layers: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub joint_dim: usize,
    pub pooled_dim: usize,
    pub guidance_embeds: bool,
    pub axes: Vec<usize>,
    pub theta: f64,
    /// Chroma: the approximator that replaces the modulation layers and embedders.
    pub chroma: Option<ApproxConfig>,
}

impl Config {
    pub fn hidden(&self) -> usize {
        self.heads * self.head_dim
    }

    /// An error unless the sizes make a transformer: heads, an even head width whose pairs the
    /// three rotary axes cover (each axis rotates pairs of it; a token's position is
    /// `[index, row, column]`).
    pub fn check(&self) -> Result<()> {
        let rotary: usize = self.axes.iter().sum();
        if self.heads == 0 || self.head_dim == 0 || self.axes.len() != 3 || self.axes.iter().any(|a| a % 2 == 1) || rotary != self.head_dim
        {
            bail!(
                "transformer config: {} heads of {} with rotary axes {:?} (even, summing to the head width)",
                self.heads,
                self.head_dim,
                self.axes
            );
        }
        if self.hidden() > 1 << 20 {
            bail!("transformer config: implausible width {}", self.hidden());
        }
        Ok(())
    }

    fn from_json(c: &serde_json::Value) -> Result<Self> {
        let u = |k: &str, d: usize| c[k].as_u64().map(|v| v as usize).unwrap_or(d);
        if u("patch_size", 1) != 1 {
            bail!("patch_size {} is not supported", u("patch_size", 1));
        }
        // Another Chroma transformer class is another network.
        let class = c["_class_name"].as_str().unwrap_or("");
        if class.starts_with("Chroma") && class != "ChromaTransformer2DModel" {
            bail!("{class} is not supported (ChromaTransformer2DModel is)");
        }
        let chroma = (class == "ChromaTransformer2DModel").then(|| {
            let d = ApproxConfig::default();
            ApproxConfig {
                channels: u("approximator_num_channels", d.channels),
                hidden: u("approximator_hidden_dim", d.hidden),
                layers: u("approximator_layers", d.layers),
            }
        });
        let in_channels = u("in_channels", 64);
        Ok(Self {
            in_channels,
            out_channels: c["out_channels"].as_u64().map(|v| v as usize).unwrap_or(in_channels),
            num_layers: u("num_layers", 19),
            num_single_layers: u("num_single_layers", 38),
            heads: u("num_attention_heads", 24),
            head_dim: u("attention_head_dim", 128),
            joint_dim: u("joint_attention_dim", 4096),
            pooled_dim: u("pooled_projection_dim", 768),
            guidance_embeds: c["guidance_embeds"].as_bool().unwrap_or(false),
            axes: match c["axes_dims_rope"].as_array() {
                Some(a) => a
                    .iter()
                    .map(|v| v.as_u64().map(|x| x as usize).context("axes_dims_rope: not sizes"))
                    .collect::<Result<_>>()?,
                None => vec![16, 56, 56],
            },
            theta: 10000.0,
            chroma,
        })
    }
}

/// Tensor naming of the checkpoint.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Layout {
    Diffusers,
    /// The original black-forest-labs names (`double_blocks.N.img_attn.qkv`, ...).
    Bfl,
}

/// The feed-forward activation of a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Act {
    /// FLUX.1: `gelu(x)` (tanh approximation).
    Gelu,
    /// FLUX.2: `silu(x[..n / 2]) * x[n / 2..]` (the gate half first), halving the width.
    SwiGlu,
}

/// A double-stream block: separate modulation, projections and MLPs for the image and text
/// tokens, one joint attention over `[text; image]`.
pub struct DoubleBlock<'a> {
    /// The modulation layers (None in Chroma, whose modulations are given: [`Self::forward_mods`]).
    img_mod: Option<Dense<'a>>,
    txt_mod: Option<Dense<'a>>,
    img_qkv: Vec<Dense<'a>>,
    txt_qkv: Vec<Dense<'a>>,
    norms: [Vec<f32>; 4], // img q, img k, txt q, txt k
    img_out: Dense<'a>,
    txt_out: Dense<'a>,
    img_mlp: [Dense<'a>; 2],
    txt_mlp: [Dense<'a>; 2],
    /// The MLPs' activation (FLUX.2's layers also go by other names: [`Self::load_flux2`]).
    act: Act,
    pub heads: usize,
    pub head_dim: usize,
}

/// A single-stream block over the joint sequence: one modulation, q / k / v and the MLP input
/// from the same normalized activations, attention and MLP outputs projected together.
pub struct SingleBlock<'a> {
    /// The modulation layer (None in Chroma).
    modl: Option<Dense<'a>>,
    /// q, k, v, mlp-in: all reading the same normalized input.
    proj: Vec<Dense<'a>>,
    norms: [Vec<f32>; 2],
    out: Dense<'a>,
    /// The activation of the MLP half (see [`DoubleBlock`]).
    act: Act,
    pub heads: usize,
    pub head_dim: usize,
}

impl<'a> DoubleBlock<'a> {
    /// Block `i` (`transformer_blocks.{i}` / `double_blocks.{i}`) of a `heads` x `head_dim`
    /// model; the matrices are quantized as the loader says.
    pub fn load(ld: &Loader<'a>, layout: Layout, i: usize, heads: usize, head_dim: usize) -> Result<Self> {
        Self::load_with(ld, layout, i, heads, head_dim, true)
    }

    /// [`Self::load`]; without `modulated`, a block that has no modulation layers (Chroma).
    pub fn load_with(ld: &Loader<'a>, layout: Layout, i: usize, heads: usize, head_dim: usize, modulated: bool) -> Result<Self> {
        let d = heads * head_dim;
        let bfl = layout == Layout::Bfl;
        let (dp, bp) = (format!("transformer_blocks.{i}"), format!("double_blocks.{i}"));
        let p = |dn: &str, bn: &str| if bfl { format!("{bp}.{bn}") } else { format!("{dp}.{dn}") };
        let qkv = |dn: [&str; 3], bn: &str| -> Result<Vec<Dense<'a>>> {
            if bfl {
                ld.split(&p("", bn), &[d, d, d], true)
            } else {
                dn.iter().map(|x| ld.dense(&p(x, ""), true)).collect()
            }
        };
        let norm = |dn: &str, bn: &str| {
            ld.f32(&if bfl {
                format!("{bp}.{bn}.scale")
            } else {
                format!("{dp}.{dn}.weight")
            })
        };
        Ok(Self {
            img_mod: modulated.then(|| ld.dense(&p("norm1.linear", "img_mod.lin"), true)).transpose()?,
            txt_mod: modulated
                .then(|| ld.dense(&p("norm1_context.linear", "txt_mod.lin"), true))
                .transpose()?,
            img_qkv: qkv(["attn.to_q", "attn.to_k", "attn.to_v"], "img_attn.qkv")?,
            txt_qkv: qkv(["attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj"], "txt_attn.qkv")?,
            norms: [
                norm("attn.norm_q", "img_attn.norm.query_norm")?,
                norm("attn.norm_k", "img_attn.norm.key_norm")?,
                norm("attn.norm_added_q", "txt_attn.norm.query_norm")?,
                norm("attn.norm_added_k", "txt_attn.norm.key_norm")?,
            ],
            img_out: ld.dense(&p("attn.to_out.0", "img_attn.proj"), true)?,
            txt_out: ld.dense(&p("attn.to_add_out", "txt_attn.proj"), true)?,
            img_mlp: [
                ld.dense(&p("ff.net.0.proj", "img_mlp.0"), true)?,
                ld.dense(&p("ff.net.2", "img_mlp.2"), true)?,
            ],
            txt_mlp: [
                ld.dense(&p("ff_context.net.0.proj", "txt_mlp.0"), true)?,
                ld.dense(&p("ff_context.net.2", "txt_mlp.2"), true)?,
            ],
            act: Act::Gelu,
            heads,
            head_dim,
        })
    }

    /// Block `i` of a FLUX.2 transformer (`Flux2TransformerBlock`): no modulation layers of its
    /// own (the model has one set for all blocks: [`Self::forward_mods`]), no biases, SwiGLU
    /// MLPs (`ff.linear_in` / `ff.linear_out`; BFL names as FLUX.1's).
    pub fn load_flux2(ld: &Loader<'a>, layout: Layout, i: usize, heads: usize, head_dim: usize) -> Result<Self> {
        let d = heads * head_dim;
        let bfl = layout == Layout::Bfl;
        let (dp, bp) = (format!("transformer_blocks.{i}"), format!("double_blocks.{i}"));
        let p = |dn: &str, bn: &str| if bfl { format!("{bp}.{bn}") } else { format!("{dp}.{dn}") };
        let qkv = |dn: [&str; 3], bn: &str| -> Result<Vec<Dense<'a>>> {
            if bfl {
                ld.split(&p("", bn), &[d, d, d], true)
            } else {
                dn.iter().map(|x| ld.dense(&p(x, ""), true)).collect()
            }
        };
        let norm = |dn: &str, bn: &str| {
            ld.f32(&if bfl {
                format!("{bp}.{bn}.scale")
            } else {
                format!("{dp}.{dn}.weight")
            })
        };
        Ok(Self {
            img_mod: None,
            txt_mod: None,
            img_qkv: qkv(["attn.to_q", "attn.to_k", "attn.to_v"], "img_attn.qkv")?,
            txt_qkv: qkv(["attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj"], "txt_attn.qkv")?,
            norms: [
                norm("attn.norm_q", "img_attn.norm.query_norm")?,
                norm("attn.norm_k", "img_attn.norm.key_norm")?,
                norm("attn.norm_added_q", "txt_attn.norm.query_norm")?,
                norm("attn.norm_added_k", "txt_attn.norm.key_norm")?,
            ],
            img_out: ld.dense(&p("attn.to_out.0", "img_attn.proj"), true)?,
            txt_out: ld.dense(&p("attn.to_add_out", "txt_attn.proj"), true)?,
            img_mlp: [
                ld.dense(&p("ff.linear_in", "img_mlp.0"), true)?,
                ld.dense(&p("ff.linear_out", "img_mlp.2"), true)?,
            ],
            txt_mlp: [
                ld.dense(&p("ff_context.linear_in", "txt_mlp.0"), true)?,
                ld.dense(&p("ff_context.linear_out", "txt_mlp.2"), true)?,
            ],
            act: Act::SwiGlu,
            heads,
            head_dim,
        })
    }

    /// Bytes of weights held.
    pub fn bytes(&self) -> usize {
        self.lins().iter().map(|l| l.bytes()).sum()
    }

    /// An error unless the weights are the shapes of a block of `heads` x `head_dim` (what the
    /// forward pass reads them as): `name` names the block.
    pub fn check(&self, name: &str) -> Result<()> {
        let d = self.heads * self.head_dim;
        for (i, m) in self.img_mod.iter().chain(&self.txt_mod).enumerate() {
            m.expect(&format!("{name} modulation {i}"), d, 6 * d)?;
        }
        for (i, l) in self
            .img_qkv
            .iter()
            .chain(&self.txt_qkv)
            .chain([&self.img_out, &self.txt_out])
            .enumerate()
        {
            l.expect(&format!("{name} attention {i}"), d, d)?;
        }
        check_norms(name, &self.norms, self.head_dim)?;
        check_mlp(&format!("{name} image MLP"), &self.img_mlp, d, self.act)?;
        check_mlp(&format!("{name} text MLP"), &self.txt_mlp, d, self.act)
    }

    /// The block as the device's whole-pass plans take it, including supported LoRA updates.
    pub(crate) fn device_block(&self) -> Option<crate::gpu::dit::FluxDouble<'_>> {
        Some(crate::gpu::dit::FluxDouble {
            img_qkv: dit_qkv(&self.img_qkv)?,
            txt_qkv: dit_qkv(&self.txt_qkv)?,
            norms: [&self.norms[0], &self.norms[1], &self.norms[2], &self.norms[3]],
            img_out: dit_attn(&self.img_out)?,
            txt_out: dit_attn(&self.txt_out)?,
            img_mlp: [dit_lin(&self.img_mlp[0])?, dit_lin(&self.img_mlp[1])?],
            txt_mlp: [dit_lin(&self.txt_mlp[0])?, dit_lin(&self.txt_mlp[1])?],
        })
    }

    /// The block's linear layers (weight streaming: their memory ranges).
    pub fn lins(&self) -> Vec<&Dense<'a>> {
        [&self.img_out, &self.txt_out]
            .into_iter()
            .chain(&self.img_mod)
            .chain(&self.txt_mod)
            .chain(&self.img_qkv)
            .chain(&self.txt_qkv)
            .chain(&self.img_mlp)
            .chain(&self.txt_mlp)
            .collect()
    }

    /// Every linear layer under its diffusers module name (below `transformer_blocks.{i}.`).
    pub fn named_mut(&mut self) -> Vec<(&'static str, &mut Dense<'a>)> {
        let [iq, ik, iv] = &mut self.img_qkv[..] else { unreachable!() };
        let [tq, tk, tv] = &mut self.txt_qkv[..] else { unreachable!() };
        let [im0, im1] = &mut self.img_mlp;
        let [tm0, tm1] = &mut self.txt_mlp;
        let mut v: Vec<(&'static str, &mut Dense<'a>)> = Vec::new();
        v.extend(self.img_mod.as_mut().map(|l| ("norm1.linear", l)));
        v.extend(self.txt_mod.as_mut().map(|l| ("norm1_context.linear", l)));
        v.extend([
            ("attn.to_q", iq),
            ("attn.to_k", ik),
            ("attn.to_v", iv),
            ("attn.add_q_proj", tq),
            ("attn.add_k_proj", tk),
            ("attn.add_v_proj", tv),
            ("attn.to_out.0", &mut self.img_out),
            ("attn.to_add_out", &mut self.txt_out),
        ]);
        v.extend(match self.act {
            Act::Gelu => [
                ("ff.net.0.proj", im0),
                ("ff.net.2", im1),
                ("ff_context.net.0.proj", tm0),
                ("ff_context.net.2", tm1),
            ],
            Act::SwiGlu => [
                ("ff.linear_in", im0),
                ("ff.linear_out", im1),
                ("ff_context.linear_in", tm0),
                ("ff_context.linear_out", tm1),
            ],
        });
        v
    }

    /// The QK norm weights under their diffusers names.
    pub fn norms_mut(&mut self) -> Vec<(&'static str, &mut Vec<f32>)> {
        let [a, b, c, d] = &mut self.norms;
        vec![
            ("attn.norm_q", a),
            ("attn.norm_k", b),
            ("attn.norm_added_q", c),
            ("attn.norm_added_k", d),
        ]
    }

    /// Updates the image (`hi`, `[n_img, d]`) and text (`ht`, `[n_txt, d]`) streams. `st` is
    /// SiLU of the conditioning vector; `rope` covers `n_txt + n_img` tokens, text first.
    pub fn forward(&self, hi: &mut [f32], n_img: usize, ht: &mut [f32], n_txt: usize, st: &[f32], rope: &Rope) {
        let (mi, mt) = self.modulations(st);
        self.forward_mods(hi, n_img, ht, n_txt, &mi, &mt, None, rope);
    }

    /// The image and text modulations (`6 d` each) from `st`.
    fn modulations(&self, st: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let l = |m: &Option<Dense>| m.as_ref().expect("a block without modulation layers").forward_vec(st);
        (l(&self.img_mod), l(&self.txt_mod))
    }

    /// [`Self::forward`] with the modulations given: `mi` (image) and `mt` (text) hold
    /// `[shift, scale, gate]` of the attention then of the MLP (`6 d`). `mask`, one value per
    /// token of `[text; image]`, adds `mask[i] * mask[j]` to the attention scores (Chroma).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_mods(
        &self,
        hi: &mut [f32],
        n_img: usize,
        ht: &mut [f32],
        n_txt: usize,
        mi: &[f32],
        mt: &[f32],
        mask: Option<&[f32]>,
        rope: &Rope,
    ) {
        let d = self.heads * self.head_dim;
        let nt = n_txt + n_img;
        let (mi, mt) = (chunks(mi, d), chunks(mt, d));
        // [0] shift, [1] scale, [2] gate (attention), [3..6] the same for the MLP.
        let xi = ln_mod(hi, n_img, mi[1], mi[0]);
        let xt = ln_mod(ht, n_txt, mt[1], mt[0]);
        let (mut q, mut k, mut v) = (vec![0f32; nt * d], vec![0f32; nt * d], vec![0f32; nt * d]);
        {
            let (qt, qi) = q.split_at_mut(n_txt * d);
            let (kt, ki) = k.split_at_mut(n_txt * d);
            let (vt, vi) = v.split_at_mut(n_txt * d);
            forward_many_into(&self.txt_qkv, &xt, n_txt, &mut [qt, kt, vt]);
            forward_many_into(&self.img_qkv, &xi, n_img, &mut [qi, ki, vi]);
            rms_heads(qt, &self.norms[2], self.head_dim);
            rms_heads(kt, &self.norms[3], self.head_dim);
            rms_heads(qi, &self.norms[0], self.head_dim);
            rms_heads(ki, &self.norms[1], self.head_dim);
        }
        drop((xi, xt));
        rope.apply(&mut q, self.heads);
        rope.apply(&mut k, self.heads);
        let a = attend(&q, &k, &v, nt, self.heads, self.head_dim, mask);
        drop((q, k, v));
        let (at, ai) = a.split_at(n_txt * d);
        gated_add(hi, &self.img_out.forward(ai, n_img), mi[2]);
        gated_add(ht, &self.txt_out.forward(at, n_txt), mt[2]);
        drop(a);
        let xi = ln_mod(hi, n_img, mi[4], mi[3]);
        gated_add(hi, &mlp_act(&self.img_mlp, &xi, n_img, self.act), mi[5]);
        drop(xi);
        let xt = ln_mod(ht, n_txt, mt[4], mt[3]);
        gated_add(ht, &mlp_act(&self.txt_mlp, &xt, n_txt, self.act), mt[5]);
    }
}

impl<'a> SingleBlock<'a> {
    /// Block `i` (`single_transformer_blocks.{i}` / `single_blocks.{i}`).
    pub fn load(ld: &Loader<'a>, layout: Layout, i: usize, heads: usize, head_dim: usize) -> Result<Self> {
        Self::load_with(ld, layout, i, heads, head_dim, true)
    }

    /// [`Self::load`]; without `modulated`, a block that has no modulation layer (Chroma).
    pub fn load_with(ld: &Loader<'a>, layout: Layout, i: usize, heads: usize, head_dim: usize, modulated: bool) -> Result<Self> {
        let d = heads * head_dim;
        let bfl = layout == Layout::Bfl;
        let (dp, bp) = (format!("single_transformer_blocks.{i}"), format!("single_blocks.{i}"));
        let p = |dn: &str, bn: &str| if bfl { format!("{bp}.{bn}") } else { format!("{dp}.{dn}") };
        let proj = if bfl {
            let (r, _) = ld.shape2(&format!("{bp}.linear1.weight"))?;
            if r <= 3 * d {
                bail!("{bp}.linear1 has {r} rows, expected more than {}", 3 * d);
            }
            ld.split(&format!("{bp}.linear1"), &[d, d, d, r - 3 * d], true)?
        } else {
            ["attn.to_q", "attn.to_k", "attn.to_v", "proj_mlp"]
                .iter()
                .map(|x| ld.dense(&format!("{dp}.{x}"), true))
                .collect::<Result<_>>()?
        };
        let norm = |dn: &str, bn: &str| {
            ld.f32(&if bfl {
                format!("{bp}.{bn}.scale")
            } else {
                format!("{dp}.{dn}.weight")
            })
        };
        Ok(Self {
            modl: modulated.then(|| ld.dense(&p("norm.linear", "modulation.lin"), true)).transpose()?,
            proj,
            norms: [norm("attn.norm_q", "norm.query_norm")?, norm("attn.norm_k", "norm.key_norm")?],
            out: ld.dense(&p("proj_out", "linear2"), true)?,
            act: Act::Gelu,
            heads,
            head_dim,
        })
    }

    /// Block `i` of a FLUX.2 transformer (`Flux2SingleTransformerBlock`): no modulation layer,
    /// no biases, q / k / v and the SwiGLU MLP's input in one matrix in both layouts
    /// (`attn.to_qkv_mlp_proj` / `linear1`), split here by rows; `attn.to_out` / `linear2`.
    pub fn load_flux2(ld: &Loader<'a>, layout: Layout, i: usize, heads: usize, head_dim: usize) -> Result<Self> {
        let d = heads * head_dim;
        let bfl = layout == Layout::Bfl;
        let (dp, bp) = (format!("single_transformer_blocks.{i}"), format!("single_blocks.{i}"));
        let p = |dn: &str, bn: &str| if bfl { format!("{bp}.{bn}") } else { format!("{dp}.{dn}") };
        let fused = p("attn.to_qkv_mlp_proj", "linear1");
        let (r, _) = ld.shape2(&format!("{fused}.weight"))?;
        if r <= 3 * d || !(r - 3 * d).is_multiple_of(2) {
            bail!("{fused} has {r} rows, expected {} and an even number more", 3 * d);
        }
        let norm = |dn: &str, bn: &str| {
            ld.f32(&if bfl {
                format!("{bp}.{bn}.scale")
            } else {
                format!("{dp}.{dn}.weight")
            })
        };
        Ok(Self {
            modl: None,
            proj: ld.split(&fused, &[d, d, d, r - 3 * d], true)?,
            norms: [norm("attn.norm_q", "norm.query_norm")?, norm("attn.norm_k", "norm.key_norm")?],
            out: ld.dense(&p("attn.to_out", "linear2"), true)?,
            act: Act::SwiGlu,
            heads,
            head_dim,
        })
    }

    pub fn bytes(&self) -> usize {
        self.lins().iter().map(|l| l.bytes()).sum()
    }

    /// [`DoubleBlock::check`] for a single-stream block.
    pub fn check(&self, name: &str) -> Result<()> {
        let d = self.heads * self.head_dim;
        if let Some(m) = &self.modl {
            m.expect(&format!("{name} modulation"), d, 3 * d)?;
        }
        for (i, l) in self.proj[..3].iter().enumerate() {
            l.expect(&format!("{name} attention {i}"), d, d)?;
        }
        check_norms(name, &self.norms, self.head_dim)?;
        let mlp = &self.proj[3];
        match mlp_hidden(mlp.n_out, self.act) {
            Some(h) if mlp.n_in == d && (self.out.n_in, self.out.n_out) == (d + h, d) => Ok(()),
            _ => bail!(
                "{name}: an MLP of {} x {} and an output of {} x {} in a {d}-wide block",
                mlp.n_out,
                mlp.n_in,
                self.out.n_out,
                self.out.n_in
            ),
        }
    }

    /// The block as the device's whole-pass plans take it (see [`DoubleBlock::device_block`]).
    pub(crate) fn device_block(&self) -> Option<crate::gpu::dit::FluxSingle<'_>> {
        Some(crate::gpu::dit::FluxSingle {
            qkv: dit_qkv(&self.proj[..3])?,
            mlp: dit_lin(&self.proj[3])?,
            norms: [&self.norms[0], &self.norms[1]],
            out: dit_attn(&self.out)?,
        })
    }

    /// The block's linear layers.
    pub fn lins(&self) -> Vec<&Dense<'a>> {
        [&self.out].into_iter().chain(&self.modl).chain(&self.proj).collect()
    }

    /// Every linear layer under its diffusers module name (below `single_transformer_blocks.{i}.`).
    pub fn named_mut(&mut self) -> Vec<(&'static str, &mut Dense<'a>)> {
        let [q, k, v, m] = &mut self.proj[..] else { unreachable!() };
        let mut l: Vec<(&'static str, &mut Dense<'a>)> = Vec::new();
        l.extend(self.modl.as_mut().map(|l| ("norm.linear", l)));
        // (FLUX.2: the four row blocks of `attn.to_qkv_mlp_proj`, and `attn.to_out`.)
        let (mlp, out) = match self.act {
            Act::Gelu => ("proj_mlp", "proj_out"),
            Act::SwiGlu => ("attn.to_mlp", "attn.to_out"),
        };
        l.extend([("attn.to_q", q), ("attn.to_k", k), ("attn.to_v", v), (mlp, m), (out, &mut self.out)]);
        l
    }

    /// The QK norm weights under their diffusers names.
    pub fn norms_mut(&mut self) -> Vec<(&'static str, &mut Vec<f32>)> {
        let [a, b] = &mut self.norms;
        vec![("attn.norm_q", a), ("attn.norm_k", b)]
    }

    /// Updates the joint sequence `h` (`[nt, d]`, text first).
    pub fn forward(&self, h: &mut [f32], nt: usize, st: &[f32], rope: &Rope) {
        let m = self.modl.as_ref().expect("a block without a modulation layer").forward_vec(st);
        self.forward_mods(h, nt, &m, None, rope);
    }

    /// [`Self::forward`] with the modulation given: `m` holds `[shift, scale, gate]` (`3 d`);
    /// `mask` as in [`DoubleBlock::forward_mods`].
    pub fn forward_mods(&self, h: &mut [f32], nt: usize, m: &[f32], mask: Option<&[f32]>, rope: &Rope) {
        let d = self.heads * self.head_dim;
        let m = chunks(m, d);
        let x = ln_mod(h, nt, m[1], m[0]);
        let mut ys = forward_many(&self.proj.iter().collect::<Vec<_>>(), &x, nt);
        drop(x);
        let mut mlp_in = ys.pop().unwrap();
        let v = ys.pop().unwrap();
        let mut k = ys.pop().unwrap();
        let mut q = ys.pop().unwrap();
        rms_heads(&mut q, &self.norms[0], self.head_dim);
        rms_heads(&mut k, &self.norms[1], self.head_dim);
        rope.apply(&mut q, self.heads);
        rope.apply(&mut k, self.heads);
        let a = attend(&q, &k, &v, nt, self.heads, self.head_dim, mask);
        drop((q, k, v));
        activate(&mut mlp_in, nt, self.act);
        let dm = mlp_in.len() / nt;
        let w = d + dm;
        let mut cat = vec![0f32; nt * w];
        for_chunks(&mut cat, w, true, |r, row| {
            row[..d].copy_from_slice(&a[r * d..(r + 1) * d]);
            row[d..].copy_from_slice(&mlp_in[r * dm..(r + 1) * dm]);
        });
        drop((a, mlp_in));
        gated_add(h, &self.out.forward(&cat, nt), m[2]);
    }
}

pub struct FluxTransformer {
    pub cfg: Config,
    pub layout: Layout,
    x_emb: Dense<'static>,
    /// A LoRA over more input channels than the checkpoint's `x_embedder` reads (BFL's Canny /
    /// Depth control LoRAs: 128 against 64): the stored layer reads the first channels, this
    /// update all of them (the same as diffusers' zero-padded, expanded `x_embedder`).
    x_ext: Option<Box<crate::lora::LoraDelta>>,
    ctx_emb: Dense<'static>,
    /// The timestep, guidance and pooled-text embedders (FLUX.1; None in Chroma).
    time: Option<[Dense<'static>; 2]>,
    guide: Option<[Dense<'static>; 2]>,
    text: Option<[Dense<'static>; 2]>,
    /// Final modulation: (scale, shift) halves (None in Chroma).
    norm_out: Option<[Dense<'static>; 2]>,
    /// Chroma: the network every modulation vector comes from.
    pub approximator: Option<Approximator<'static>>,
    proj_out: Dense<'static>,
    pub doubles: Vec<DoubleBlock<'static>>,
    pub singles: Vec<SingleBlock<'static>>,
    /// Bytes of weights held (borrowed from the mapped checkpoint or quantized copies).
    pub weight_bytes: usize,
    /// Whole passes on the device (see [`FluxTransformer::set_device_passes`]).
    device_passes: std::sync::atomic::AtomicBool,
    /// The operands of whole passes' products (see [`FluxTransformer::set_device_inputs`]).
    device_inputs: std::sync::Mutex<Option<crate::gpu::dit::InputPrecision>>,
    /// The device session of whole passes (its activation buffers), made on first use.
    gpu: std::sync::Mutex<Option<Box<dyn crate::gpu::dit::FluxSession>>>,
    // Declared last: dropped after every layer borrowing it.
    _files: Box<ModelFiles>,
}

/// The prefix of the transformer's tensors in ComfyUI checkpoints.
const COMFY_PREFIX: &str = "model.diffusion_model.";

/// Optional `OXINFER_FLUX_LAYERS=D,S`: run only the first D double and S single blocks (for
/// reference checks against a truncated diffusers model).
pub(crate) fn layer_limit() -> Option<(usize, usize)> {
    let v = std::env::var("OXINFER_FLUX_LAYERS").ok()?;
    let (a, b) = v.split_once(',')?;
    Some((a.trim().parse().ok()?, b.trim().parse().ok()?))
}

impl FluxTransformer {
    /// Loads `dir` (a diffusers `transformer/` folder), a single GGUF file in BFL layout, or a
    /// single safetensors file (BFL layout: `flux1-dev.safetensors`, with or without ComfyUI's
    /// `model.diffusion_model.` prefix; or diffusers names). Float weights are quantized to
    /// `quant` (bf16 keeps them as stored, borrowed from the mapping); GGUF weights run in their
    /// own format whatever `quant` says.
    pub fn load(path: &Path, quant: Quant) -> Result<Self> {
        let gguf = crate::gguf::is_gguf(path);
        let in_memory = cfg!(target_arch = "wasm32");
        // Mapped (zero-copy where the stored format runs as is; the page cache streams it).
        let files = if !gguf && path.is_file() {
            let mut f = ModelFiles::open_file(path, in_memory)?;
            if f.names().any(|n| n.starts_with(COMFY_PREFIX)) {
                // A checkpoint that bundles other models: only the transformer's tensors.
                f.rename(|n| Some(n.strip_prefix(COMFY_PREFIX).map_or_else(|| format!("other.{n}"), str::to_string)));
            }
            f
        } else {
            ModelFiles::open(path, in_memory)?
        };
        for n in ["img_in.weight", "x_embedder.weight"] {
            if let Some(i) = files.info(n)
                && !matches!(i.dtype.as_str(), "BF16" | "F16" | "F32")
                && files.ggml(n).is_none()
            {
                bail!(
                    "{}: weights stored as {} are not supported (fp8 checkpoints: use the bf16 / fp16 file or a GGUF quant)",
                    path.display(),
                    i.dtype
                );
            }
        }
        let files = Box::new(files);
        // SAFETY: the box's heap block does not move, and every layer borrowing it is dropped
        // before `_files` (field order).
        let fs: &'static ModelFiles = unsafe { &*(files.as_ref() as *const ModelFiles) };
        let layout = if fs.has("img_in.weight") { Layout::Bfl } else { Layout::Diffusers };
        let ld = Loader { files: fs, quant };
        let mut cfg = if !gguf && !path.is_file() && crate::fsx::exists(&path.join("config.json")) {
            Config::from_json(&crate::config::read_config(&path.join("config.json"))?)?
        } else {
            Self::infer_config(&ld, layout)?
        };
        if let Some((d, s)) = layer_limit() {
            cfg.num_layers = cfg.num_layers.min(d);
            cfg.num_single_layers = cfg.num_single_layers.min(s);
        }
        cfg.check()?;
        let d = cfg.hidden();
        let bfl = layout == Layout::Bfl;
        let n = |dn: &str, bn: &str| if bfl { bn.to_string() } else { dn.to_string() };
        let top = |dn: &str, bn: &str| ld.dense(&n(dn, bn), false);
        let mut x_emb = top("x_embedder", "img_in")?;
        let ctx_emb = top("context_embedder", "txt_in")?;
        let flux = cfg.chroma.is_none();
        let approximator = cfg.chroma.map(|a| Approximator::load(&ld, layout, a, d)).transpose()?;
        let time = if flux {
            Some([
                top("time_text_embed.timestep_embedder.linear_1", "time_in.in_layer")?,
                top("time_text_embed.timestep_embedder.linear_2", "time_in.out_layer")?,
            ])
        } else {
            None
        };
        let guide = if cfg.guidance_embeds {
            Some([
                top("time_text_embed.guidance_embedder.linear_1", "guidance_in.in_layer")?,
                top("time_text_embed.guidance_embedder.linear_2", "guidance_in.out_layer")?,
            ])
        } else {
            None
        };
        let text = if flux {
            Some([
                top("time_text_embed.text_embedder.linear_1", "vector_in.in_layer")?,
                top("time_text_embed.text_embedder.linear_2", "vector_in.out_layer")?,
            ])
        } else {
            None
        };
        let norm_out = if flux {
            let mut v = ld.split(&n("norm_out.linear", "final_layer.adaLN_modulation.1"), &[d, d], false)?;
            let (b, a) = (v.pop().unwrap(), v.pop().unwrap());
            // diffusers stores (scale, shift); BFL (shift, scale).
            Some(if bfl { [b, a] } else { [a, b] })
        } else {
            None
        };
        let mut proj_out = top("proj_out", "final_layer.linear")?;
        if gguf && crate::gpu::active().is_some_and(|b| b.name() == "metal") {
            compact_image_projection(&mut x_emb);
            compact_image_projection(&mut proj_out);
        }
        let (heads, hd) = (cfg.heads, cfg.head_dim);
        let doubles = (0..cfg.num_layers)
            .map(|i| DoubleBlock::load_with(&ld, layout, i, heads, hd, flux))
            .collect::<Result<Vec<_>>>()?;
        let singles = (0..cfg.num_single_layers)
            .map(|i| SingleBlock::load_with(&ld, layout, i, heads, hd, flux))
            .collect::<Result<Vec<_>>>()?;
        // The widths the config gives, against the weights' (the forward pass sizes its inputs
        // and activations by the config).
        x_emb.expect("x_embedder", cfg.in_channels, d)?;
        ctx_emb.expect("context_embedder", cfg.joint_dim, d)?;
        proj_out.expect("proj_out", d, cfg.out_channels)?;
        for (name, l, n_in) in [("timestep", &time, 256), ("guidance", &guide, 256), ("text", &text, cfg.pooled_dim)] {
            if let Some([a, b]) = l {
                a.expect(&format!("{name} embedder"), n_in, d)?;
                b.expect(&format!("{name} embedder"), d, d)?;
            }
        }
        for l in norm_out.iter().flatten() {
            l.expect("norm_out", d, d)?;
        }
        for (i, b) in doubles.iter().enumerate() {
            b.check(&format!("double block {i}"))?;
        }
        for (i, b) in singles.iter().enumerate() {
            b.check(&format!("single block {i}"))?;
        }
        let weight_bytes = [&x_emb, &ctx_emb, &proj_out]
            .into_iter()
            .chain(time.iter().flatten())
            .chain(text.iter().flatten())
            .chain(norm_out.iter().flatten())
            .chain(guide.iter().flatten())
            .chain(approximator.iter().flat_map(|a| a.lins()))
            .map(|l| l.bytes())
            .sum::<usize>()
            + doubles.iter().map(|b| b.bytes()).sum::<usize>()
            + singles.iter().map(|b| b.bytes()).sum::<usize>();
        Ok(Self {
            cfg,
            layout,
            x_emb,
            x_ext: None,
            ctx_emb,
            time,
            guide,
            text,
            norm_out,
            approximator,
            proj_out,
            doubles,
            singles,
            weight_bytes,
            device_passes: std::sync::atomic::AtomicBool::new(device_passes_default()),
            device_inputs: std::sync::Mutex::new(None),
            gpu: std::sync::Mutex::new(None),
            _files: files,
        })
    }

    /// The configuration of a checkpoint without `config.json` (GGUF / BFL single files).
    fn infer_config(ld: &Loader, layout: Layout) -> Result<Config> {
        let (pre_d, pre_s, xe, ce, ve) = match layout {
            Layout::Bfl => ("double_blocks", "single_blocks", "img_in", "txt_in", "vector_in.in_layer"),
            Layout::Diffusers => (
                "transformer_blocks",
                "single_transformer_blocks",
                "x_embedder",
                "context_embedder",
                "time_text_embed.text_embedder.linear_1",
            ),
        };
        let count = |p: &str, probe: &str| (0..).take_while(|i| ld.has(&format!("{p}.{i}.{probe}"))).count();
        // Layers every variant has (Chroma has no modulation layers).
        let (num_layers, num_single_layers) = match layout {
            Layout::Bfl => (count(pre_d, "img_attn.proj.weight"), count(pre_s, "linear2.weight")),
            Layout::Diffusers => (count(pre_d, "attn.to_q.weight"), count(pre_s, "proj_out.weight")),
        };
        let (d, in_channels) = ld.shape2(&format!("{xe}.weight")).context("not a FLUX transformer")?;
        let (_, joint_dim) = ld.shape2(&format!("{ce}.weight"))?;
        // Chroma: the approximator instead of the embedders (no pooled text).
        let chroma = ld.has(Approximator::PROBE).then(|| Approximator::infer(ld, layout)).transpose()?;
        let pooled_dim = match chroma {
            Some(_) => 0,
            None => ld.shape2(&format!("{ve}.weight"))?.1,
        };
        // The QK norm scales are one head wide (128 in every released FLUX.1).
        let qn = match layout {
            Layout::Bfl => "double_blocks.0.img_attn.norm.query_norm.scale",
            Layout::Diffusers => "transformer_blocks.0.attn.norm_q.weight",
        };
        let head_dim = ld
            .files
            .info(qn)
            .and_then(|i| i.shape.first().copied())
            .filter(|&h| h > 0)
            .unwrap_or(128);
        if !d.is_multiple_of(head_dim) || num_layers + num_single_layers == 0 {
            bail!("unexpected FLUX transformer shape (hidden {d}, {num_layers} + {num_single_layers} blocks)");
        }
        let guidance_embeds = match layout {
            Layout::Bfl => ld.has("guidance_in.in_layer.weight"),
            Layout::Diffusers => ld.has("time_text_embed.guidance_embedder.linear_1.weight"),
        };
        let pn = if layout == Layout::Bfl {
            "final_layer.linear.weight"
        } else {
            "proj_out.weight"
        };
        Ok(Config {
            in_channels,
            // FLUX.1 Fill / Canny / Depth read more channels than they predict.
            out_channels: ld.shape2(pn).map_or(in_channels, |s| s.0),
            num_layers,
            num_single_layers,
            heads: d / head_dim,
            head_dim,
            joint_dim,
            pooled_dim,
            guidance_embeds,
            // 16 / 56 / 56 of 128: an eighth for the index axis, the rest halved.
            axes: vec![head_dim / 8, (head_dim - head_dim / 8) / 2, (head_dim - head_dim / 8) / 2],
            theta: 10000.0,
            chroma,
        })
    }

    /// Every linear layer under its diffusers module name (`transformer_blocks.0.attn.to_q`,
    /// `x_embedder`, ...); the final modulation layer, stored as two halves, is
    /// `norm_out.linear.scale` and `norm_out.linear.shift`.
    pub fn named_layers_mut(&mut self) -> Vec<(String, &mut Dense<'static>)> {
        let mut v: Vec<(String, &mut Dense<'static>)> = Vec::new();
        v.push(("x_embedder".into(), &mut self.x_emb));
        v.push(("context_embedder".into(), &mut self.ctx_emb));
        v.push(("proj_out".into(), &mut self.proj_out));
        if let Some([a, b]) = &mut self.norm_out {
            v.push(("norm_out.linear.scale".into(), a));
            v.push(("norm_out.linear.shift".into(), b));
        }
        let emb = [
            ("timestep_embedder", self.time.as_mut()),
            ("guidance_embedder", self.guide.as_mut()),
            ("text_embedder", self.text.as_mut()),
        ];
        for (n, l) in emb {
            if let Some([a, b]) = l {
                v.push((format!("time_text_embed.{n}.linear_1"), a));
                v.push((format!("time_text_embed.{n}.linear_2"), b));
            }
        }
        for (i, b) in self.doubles.iter_mut().enumerate() {
            v.extend(b.named_mut().into_iter().map(|(n, l)| (format!("transformer_blocks.{i}.{n}"), l)));
        }
        for (i, b) in self.singles.iter_mut().enumerate() {
            v.extend(
                b.named_mut()
                    .into_iter()
                    .map(|(n, l)| (format!("single_transformer_blocks.{i}.{n}"), l)),
            );
        }
        v
    }

    /// The QK norm weights under their diffusers names (`transformer_blocks.0.attn.norm_q`).
    pub fn named_norms_mut(&mut self) -> Vec<(String, &mut Vec<f32>)> {
        let mut v: Vec<(String, &mut Vec<f32>)> = Vec::new();
        for (i, b) in self.doubles.iter_mut().enumerate() {
            v.extend(b.norms_mut().into_iter().map(|(n, l)| (format!("transformer_blocks.{i}.{n}"), l)));
        }
        for (i, b) in self.singles.iter_mut().enumerate() {
            v.extend(
                b.norms_mut()
                    .into_iter()
                    .map(|(n, l)| (format!("single_transformer_blocks.{i}.{n}"), l)),
            );
        }
        v
    }

    /// Widens the input to `in_channels` with a low-rank update over all of them (see `x_ext`).
    pub(crate) fn set_input_extension(&mut self, in_channels: usize, ext: Box<crate::lora::LoraDelta>) {
        self.cfg.in_channels = in_channels;
        self.x_ext = Some(ext);
    }

    /// The conditioning vector: timestep (+ guidance) embeddings plus the pooled-text projection.
    /// `t` is the timestep in [0, 1000] (sigma * 1000), `guidance` the distilled guidance scale.
    pub fn temb(&self, t: f32, guidance: Option<f32>, pooled: &[f32]) -> Vec<f32> {
        let mlp = |l: &[Dense; 2], x: &[f32]| {
            let mut h = l[0].forward_vec(x);
            h.iter_mut().for_each(|v| *v = silu(*v));
            l[1].forward_vec(&h)
        };
        let (time, text) = self.time.as_ref().zip(self.text.as_ref()).expect("FLUX.1 embedders (not Chroma)");
        let mut e = mlp(time, &timestep_proj(t, 256));
        if let (Some(g), Some(gs)) = (&self.guide, guidance) {
            add(&mut e, &mlp(g, &timestep_proj(gs * 1000.0, 256)));
        }
        add(&mut e, &mlp(text, pooled));
        e
    }

    /// True for a Chroma transformer (modulations from the approximator, a token mask).
    pub fn is_chroma(&self) -> bool {
        self.approximator.is_some()
    }

    /// Chroma: every block's modulations and the head's at timestep `t` (sigma * 1000), in the
    /// layout [`Self::forward_mods`] reads. They depend on the timestep only: one table serves
    /// the conditional and the unconditional pass of a step.
    pub fn chroma_mods(&self, t: f32) -> Vec<f32> {
        self.chroma_block_mods(&self.chroma_table(t))
    }

    /// Chroma: the approximator's output at timestep `t`, `[modulation_count, d]` in the
    /// reference's order (`pooled_temb` in diffusers). Always on the CPU kernels in float32,
    /// like FLUX.1's modulation vectors: these rows steer every block, and a device's
    /// half-precision products would move them all.
    pub fn chroma_table(&self, t: f32) -> Vec<f32> {
        let a = self.approximator.as_ref().expect("a Chroma transformer");
        crate::gpu::on_cpu(|| a.modulations(t, self.doubles.len(), self.singles.len()))
    }

    /// [`Self::chroma_table`]'s rows in the layout [`Self::forward_mods`] reads.
    pub fn chroma_block_mods(&self, table: &[f32]) -> Vec<f32> {
        super::chroma::block_order(table, self.cfg.hidden(), self.doubles.len(), self.singles.len())
    }

    /// Runs whole transformer passes on the accelerator when it has them (the default; also
    /// `OXINFER_FLUX_DEVICE_PASS=0`): every block in a few command buffers with the
    /// activations kept on the device. Off, each matmul and attention goes to the device on its
    /// own and the rest runs on the CPU. Same arithmetic either way (matrix-unit GEMMs on half
    /// operands, the same attention kernel); the row work runs in f32 on the device instead of
    /// the CPU.
    pub fn set_device_passes(&self, on: bool) {
        self.device_passes.store(on, std::sync::atomic::Ordering::Relaxed);
        if !on {
            self.release_device();
        }
    }

    /// How whole passes feed their products where the device has both forms (CUDA): `Split`,
    /// every projection's input rows and the attention's operands as pairs of halves
    /// (`hi + lo 2^-11`: float32 results to rounding, the weights' values as stored), or `Half`,
    /// single halves against the weights' values rounded to float16 (about twice as fast, the
    /// prediction about 5e-4 off per pass). None: the device's default (CUDA: split, or
    /// `OXINFER_FLUX_INPUTS=half`; Metal's matrix units take halves).
    pub fn set_device_inputs(&self, inputs: Option<crate::gpu::dit::InputPrecision>) {
        *self.device_inputs.lock().unwrap_or_else(|e| e.into_inner()) = inputs;
    }

    fn device_inputs(&self) -> Option<crate::gpu::dit::InputPrecision> {
        *self.device_inputs.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Drops the device session's buffers (made again on the next device pass).
    pub fn release_device(&self) {
        *self.gpu.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    /// A pass as one device pass; None when the device has no FLUX plan or declines this call
    /// (unsupported adapters or shapes, a widened input, a layer without a device copy).
    /// The modulations are given ([`Mods::Given`], Chroma) or come from FLUX.1's modulation
    /// layers ([`Mods::Silu`]); `mask` is Chroma's token mask.
    #[allow(clippy::too_many_arguments)]
    fn forward_device(
        &self,
        img: &[f32],
        n_img: usize,
        txt: &[f32],
        n_txt: usize,
        mods: Mods,
        mask: Option<&[f32]>,
        rope: &Rope,
    ) -> Option<Vec<f32>> {
        use crate::gpu::dit::FluxInput;
        if !self.device_passes.load(std::sync::atomic::Ordering::Relaxed) || self.x_ext.is_some() {
            return None;
        }
        let be = crate::gpu::active()?;
        // Chroma's passes (given modulations, a token mask) where the device's plan takes them.
        if (mask.is_some() || matches!(mods, Mods::Given(_))) && !be.flux_session_masks() {
            return None;
        }
        let c = &self.cfg;
        if c.head_dim != 128 || !n_txt.is_multiple_of(128) || rope.dim != 128 {
            return None;
        }
        let _t = crate::prof::start(crate::prof::Cat::Matmul);
        let mut sess = self.gpu.lock().unwrap_or_else(|e| e.into_inner());
        if sess.is_none() {
            *sess = Some(be.flux_session()?);
        }
        let _tp = crate::sd::ops::timing::start(crate::sd::ops::timing::PASS);
        let model = self.device_model();
        if model.is_none() {
            device_note(be.name());
        }
        let model = model?;
        // The modulations of this timestep.
        let t0 = std::time::Instant::now();
        let computed;
        let mods = match mods {
            Mods::Given(m) => m,
            Mods::Silu(st) => {
                computed = self.modulations(be, st, self.norm_out.as_ref()?);
                &computed
            }
        };
        // One angle per rotary pair.
        let half = |t: &[f32]| t.iter().step_by(2).copied().collect::<Vec<f32>>();
        let (cos, sin) = (half(&rope.cos), half(&rope.sin));
        let inp = FluxInput {
            img,
            n_img,
            txt,
            n_txt,
            cos: &cos,
            sin: &sin,
            mods,
            img_split: n_img,
            mods2: &[],
            n_out: n_img,
            mask,
        };
        let mut out = Vec::new();
        let t1 = std::time::Instant::now();
        let ok = sess.as_mut()?.forward(&model, &inp, &mut out);
        if std::env::var_os("OXINFER_FLUX_TRACE").is_some() {
            eprintln!(
                "[flux pass: mods {:.0} ms, device {:.0} ms]",
                (t1 - t0).as_secs_f64() * 1e3,
                t1.elapsed().as_secs_f64() * 1e3
            );
        }
        ok.then_some(out)
    }

    /// The transformer as the device's whole-pass plans take it, including supported LoRA updates.
    fn device_model(&self) -> Option<crate::gpu::dit::FluxModel<'_>> {
        use crate::gpu::dit::FluxModel;
        let c = &self.cfg;
        let d = c.hidden();
        let doubles = self.doubles.iter().map(|b| b.device_block()).collect::<Option<Vec<_>>>()?;
        let singles = self.singles.iter().map(|b| b.device_block()).collect::<Option<Vec<_>>>()?;
        Some(FluxModel {
            dim: d,
            heads: c.heads,
            head_dim: c.head_dim,
            x_emb: dit_lin(&self.x_emb)?,
            ctx_emb: Some(dit_lin(&self.ctx_emb)?),
            doubles,
            singles,
            proj_out: dit_lin(&self.proj_out)?,
            half_attention: !crate::gpu::exact_attention(),
            split_attention: false,
            inputs: self.device_inputs(),
            swiglu: false,
        })
    }

    /// Every block's modulation vectors and the head's (the layout of
    /// [`crate::gpu::dit::FluxInput::mods`]) from `st` (SiLU of the conditioning vector): one
    /// device submission of matrix-vector products with float32 activations when the device
    /// takes them, else on the CPU.
    fn modulations(&self, be: &dyn crate::gpu::Backend, st: &[f32], norm_out: &[Dense<'static>; 2]) -> Vec<f32> {
        let mut layers: Vec<&Dense> = Vec::with_capacity(2 * self.doubles.len() + self.singles.len() + 2);
        for b in &self.doubles {
            layers.extend(b.img_mod.iter().chain(&b.txt_mod));
        }
        layers.extend(self.singles.iter().flat_map(|b| &b.modl));
        layers.extend(norm_out);
        let total: usize = layers.iter().map(|l| l.n_out).sum();
        let mut mods = vec![0f32; total];
        let devs: Option<Vec<_>> = layers
            .iter()
            .map(|l| {
                (!l.w.has_lora() && l.w.fold.is_none())
                    .then(|| l.w.device_weight(l.n_out, l.n_in))
                    .flatten()
            })
            .collect();
        let on_device = devs.is_some_and(|devs| {
            let mut rest = &mut mods[..];
            let mut jobs = Vec::with_capacity(layers.len());
            for (l, dev) in layers.iter().zip(devs) {
                let (y, r) = rest.split_at_mut(l.n_out);
                rest = r;
                jobs.push(crate::gpu::RowsJob {
                    w: l.w.as_ref(),
                    dev,
                    up: None,
                    n_out: l.n_out,
                    y,
                });
            }
            be.matvec_rows(st, 1, st.len(), &mut jobs)
        });
        let mut o = 0;
        for l in &layers {
            let y = &mut mods[o..o + l.n_out];
            if on_device {
                if let Some(b) = &l.b {
                    add(y, b);
                }
            } else {
                y.copy_from_slice(&l.forward_vec(st));
            }
            o += l.n_out;
        }
        mods
    }

    /// One denoising call. `img` is `[n_img, in_channels]` (packed latent tokens: the noisy
    /// latent first, then any reference tokens), `txt` `[n_txt, joint_dim]` (T5 states),
    /// `rope` covers the `n_txt + n_img` tokens in that order. Returns `[n_img, out_channels]`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        img: &[f32],
        n_img: usize,
        txt: &[f32],
        n_txt: usize,
        pooled: &[f32],
        t: f32,
        guidance: Option<f32>,
        rope: &Rope,
    ) -> Vec<f32> {
        let c = &self.cfg;
        let d = c.hidden();
        let nt = n_txt + n_img;
        assert_eq!(rope.rows, nt, "rope table rows");
        let temb = self.temb(t, guidance, pooled);
        let st: Vec<f32> = temb.iter().map(|&v| silu(v)).collect();
        if let Some(v) = self.forward_device(img, n_img, txt, n_txt, Mods::Silu(&st), None, rope) {
            return v;
        }
        // Every modulation, in the layout of `forward_mods`.
        let norm_out = self.norm_out.as_ref().expect("FLUX.1 modulation layers (not Chroma)");
        let mut mods = Vec::with_capacity((12 * self.doubles.len() + 3 * self.singles.len() + 2) * d);
        for b in &self.doubles {
            let (mi, mt) = b.modulations(&st);
            mods.extend(mi);
            mods.extend(mt);
        }
        for b in &self.singles {
            mods.extend(b.modl.as_ref().expect("FLUX.1 modulation layers").forward_vec(&st));
        }
        mods.extend(norm_out[0].forward_vec(&st));
        mods.extend(norm_out[1].forward_vec(&st));
        self.forward_mods_host(img, n_img, txt, n_txt, &mods, None, rope)
    }

    /// One denoising call with the modulations given (Chroma: [`Self::chroma_mods`]): per
    /// double block `[image: shift, scale, gate, shift, scale, gate | text: the same]`
    /// (`12 d`), per single block `[shift, scale, gate]` (`3 d`), then the head's
    /// `[scale, shift]`. `mask` has one value per token of `[text; image]`; the attention adds
    /// `mask[i] * mask[j]` to its scores (see [`super::chroma`]). One device pass where the
    /// accelerator has a plan for it (CUDA; see [`Self::set_device_passes`]), else block by
    /// block (matmuls and attention on the device when one is active).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_mods(
        &self,
        img: &[f32],
        n_img: usize,
        txt: &[f32],
        n_txt: usize,
        mods: &[f32],
        mask: Option<&[f32]>,
        rope: &Rope,
    ) -> Vec<f32> {
        let d = self.cfg.hidden();
        let nt = n_txt + n_img;
        assert_eq!(rope.rows, nt, "rope table rows");
        assert_eq!(
            mods.len(),
            (12 * self.doubles.len() + 3 * self.singles.len() + 2) * d,
            "modulation table"
        );
        assert!(mask.is_none_or(|m| m.len() == nt), "token mask length");
        if let Some(v) = self.forward_device(img, n_img, txt, n_txt, Mods::Given(mods), mask, rope) {
            return v;
        }
        self.forward_mods_host(img, n_img, txt, n_txt, mods, mask, rope)
    }

    /// [`Self::forward_mods`] block by block.
    #[allow(clippy::too_many_arguments)]
    fn forward_mods_host(
        &self,
        img: &[f32],
        n_img: usize,
        txt: &[f32],
        n_txt: usize,
        mods: &[f32],
        mask: Option<&[f32]>,
        rope: &Rope,
    ) -> Vec<f32> {
        let c = &self.cfg;
        let d = c.hidden();
        let nt = n_txt + n_img;
        let (nd, ns) = (self.doubles.len(), self.singles.len());
        let mut hi = match &self.x_ext {
            None => self.x_emb.forward(img, n_img),
            Some(ext) => {
                let (ci, cb) = (c.in_channels, self.x_emb.n_in);
                let base: Vec<f32> = img.chunks_exact(ci).flat_map(|r| r[..cb].iter().copied()).collect();
                let mut y = self.x_emb.forward(&base, n_img);
                ext.apply(img, n_img, &mut y);
                y
            }
        };
        let mut ht = self.ctx_emb.forward(txt, n_txt);
        for (i, b) in self.doubles.iter().enumerate() {
            let m = &mods[i * 12 * d..(i + 1) * 12 * d];
            b.forward_mods(&mut hi, n_img, &mut ht, n_txt, &m[..6 * d], &m[6 * d..], mask, rope);
            if i == 0 {
                dump_stage("double0_img", &hi);
                dump_stage("double0_txt", &ht);
            }
        }
        // Single-stream blocks over the joint sequence [text; image].
        let mut h = ht;
        h.extend_from_slice(&hi);
        drop(hi);
        let m0 = 12 * nd * d;
        for (i, b) in self.singles.iter().enumerate() {
            b.forward_mods(&mut h, nt, &mods[m0 + i * 3 * d..m0 + (i + 1) * 3 * d], mask, rope);
        }
        let hi = &h[n_txt * d..];
        dump_stage("last_block_img", hi);
        let m = &mods[m0 + 3 * ns * d..];
        let x = ln_mod(hi, n_img, &m[..d], &m[d..]);
        self.proj_out.forward(&x, n_img)
    }
}

/// Where a device pass takes its modulation vectors from.
enum Mods<'a> {
    /// The table of [`FluxTransformer::forward_mods`].
    Given(&'a [f32]),
    /// FLUX.1's modulation layers over SiLU of the conditioning vector.
    Silu(&'a [f32]),
}

/// Says once why a device with whole-pass plans runs this transformer operation by operation.
fn device_note(device: &str) {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        eprintln!(
            "[flux: no whole passes on {device}: a layer has an unsupported LoRA update or no device copy (device memory short, or a weight format without device kernels); running operation by operation]"
        )
    });
}

/// Joint attention over `nt` tokens; with a token `mask`, `mask[i] * mask[j]` added to the
/// scaled scores.
fn attend(q: &[f32], k: &[f32], v: &[f32], nt: usize, heads: usize, head_dim: usize, mask: Option<&[f32]>) -> Vec<f32> {
    match mask {
        None => crate::sd::ops::attention(q, k, v, nt, nt, heads, head_dim, false),
        Some(m) => crate::sd::ops::attention_bias(q, k, v, nt, nt, heads, head_dim, m, m),
    }
}

/// The file-name suffix of the pass whose activations [`dump_stage`] writes (None: no pass).
static STAGE_DUMP: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

/// Reference checks: the passes run until the next call write their activations after the first
/// double block and after the last block into `OXINFER_FLUX_DUMP` as `NAME{suffix}.bin`
/// (None: stop).
pub(crate) fn set_stage_dump(suffix: Option<String>) {
    *STAGE_DUMP.lock().unwrap_or_else(|e| e.into_inner()) = suffix;
}

/// One activation of a pass chosen by [`set_stage_dump`] (f32 LE).
fn dump_stage(name: &str, x: &[f32]) {
    let tag = STAGE_DUMP.lock().unwrap_or_else(|e| e.into_inner()).clone();
    if let (Some(tag), Some(d)) = (tag, std::env::var_os("OXINFER_FLUX_DUMP")) {
        let _ = std::fs::write(
            Path::new(&d).join(format!("{name}{tag}.bin")),
            x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
        );
    }
}

/// Fill GGUFs can store the small input and output projections as f32 despite
/// every value being bf16. Recover the original bf16 bits so Metal can use its
/// GEMMs for the full pass. Leave genuine f32 projections on the f32 path.
fn compact_image_projection(d: &mut Dense) {
    use crate::model::{Lin, Weight};
    let Weight::Gguf(m) = &d.w.w else { return };
    let (values, tail) = m.data.as_chunks::<4>();
    if m.kind != crate::ggml::GgmlType::F32 || !tail.is_empty() || values.iter().any(|a| a[0] != 0 || a[1] != 0) {
        return;
    }
    let mut w = crate::quant::PageVec::<u16>::zeroed(values.len());
    for (o, a) in w.iter_mut().zip(values) {
        *o = u16::from_le_bytes([a[2], a[3]]);
    }
    d.w = Lin::bf16_owned(w);
}

/// Whether FLUX transformers run whole device passes unless told otherwise
/// (`OXINFER_FLUX_DEVICE_PASS=0` turns them off).
pub(crate) fn device_passes_default() -> bool {
    std::env::var("OXINFER_FLUX_DEVICE_PASS").map_or(true, |v| v != "0")
}

/// `l(x)` of every layer over one vector `x`: one device submission of float32 matrix-vector
/// products when every layer has a device copy (the biases added here), else on the CPU (a
/// pass's modulation vectors).
pub(crate) fn forward_vecs(be: &dyn crate::gpu::Backend, layers: &[&Dense], x: &[f32]) -> Vec<Vec<f32>> {
    let mut ys: Vec<Vec<f32>> = layers.iter().map(|l| vec![0f32; l.n_out]).collect();
    let devs: Option<Vec<_>> = layers
        .iter()
        .map(|l| {
            (!l.w.has_lora() && l.w.fold.is_none())
                .then(|| l.w.device_weight(l.n_out, l.n_in))
                .flatten()
        })
        .collect();
    let on_device = devs.is_some_and(|devs| {
        let mut jobs: Vec<crate::gpu::RowsJob> = layers
            .iter()
            .zip(devs)
            .zip(ys.iter_mut())
            .map(|((l, dev), y)| crate::gpu::RowsJob {
                w: l.w.as_ref(),
                dev,
                up: None,
                n_out: l.n_out,
                y,
            })
            .collect();
        be.matvec_rows(x, 1, x.len(), &mut jobs)
    });
    for (l, y) in layers.iter().zip(ys.iter_mut()) {
        if on_device {
            if let Some(b) = &l.b {
                add(y, b);
            }
        } else {
            *y = l.forward_vec(x);
        }
    }
    ys
}

/// A layer as the device's whole-pass plans see it; None with a LoRA update attached or a
/// weight the device has no state for.
pub(crate) fn dit_lin<'a>(d: &'a Dense) -> Option<crate::gpu::dit::Lin<'a>> {
    if d.w.has_lora() {
        return None;
    }
    dit_weight(&d.w, d.n_out, d.n_in, d.b.as_deref())
}

fn dit_weight<'a>(w: &'a crate::model::Lin, n_out: usize, n_in: usize, bias: Option<&'a [f32]>) -> Option<crate::gpu::dit::Lin<'a>> {
    Some(crate::gpu::dit::Lin {
        w: w.as_ref(),
        dev: w.device_weight(n_out, n_in)?,
        n_out,
        n_in,
        bias,
        side: None,
        side_gains: Vec::new(),
        rot: None,
    })
}

/// Low-rank attention updates (HunyuanWorld) stay separate from the base weights, even
/// for GGUF. Only FLUX block projections take this path, never T5 or SD3 layers.
fn dit_attn<'a>(d: &'a Dense) -> Option<crate::gpu::dit::Lin<'a>> {
    let mut l = dit_weight(&d.w, d.n_out, d.n_in, d.b.as_deref())?;
    if let Some(delta) = d.w.lora_delta() {
        if delta.shape() != (d.n_out, d.n_in) {
            return None;
        }
        let ([down, up], rank) = delta.bf16_pair()?;
        l.side = Some((
            Box::new(dit_weight(down, rank, d.n_in, None)?),
            Box::new(dit_weight(up, d.n_out, rank, None)?),
        ));
    }
    Some(l)
}

/// Three layers (q, k, v) as [`dit_attn`] gives them.
fn dit_qkv<'a>(l: &'a [Dense]) -> Option<[crate::gpu::dit::Lin<'a>; 3]> {
    Some([dit_attn(&l[0])?, dit_attn(&l[1])?, dit_attn(&l[2])?])
}

pub(crate) fn forward_many_into(ls: &[Dense], x: &[f32], rows: usize, outs: &mut [&mut [f32]]) {
    let n_in = ls[0].n_in;
    {
        let mut jobs: Vec<(&crate::model::Lin, usize, &mut [f32])> =
            ls.iter().zip(outs.iter_mut()).map(|(l, y)| (&l.w, l.n_out, &mut **y)).collect();
        crate::model::linear_multi(&mut jobs, n_in, x, rows);
    }
    for (l, y) in ls.iter().zip(outs.iter_mut()) {
        if let Some(b) = &l.b {
            for_chunks(y, l.n_out, rows > 64, |_, r| {
                for (v, &bb) in r.iter_mut().zip(b) {
                    *v += bb;
                }
            });
        }
    }
}

pub(crate) fn mlp(l: &[Dense; 2], x: &[f32], rows: usize) -> Vec<f32> {
    let mut h = l[0].forward(x, rows);
    gelu_inplace(&mut h);
    l[1].forward(&h, rows)
}

/// [`mlp`] with the activation `act`.
/// The hidden width an MLP whose input layer has `n_out` outputs hands its output layer (SwiGLU
/// halves it); None when `act` cannot split it.
fn mlp_hidden(n_out: usize, act: Act) -> Option<usize> {
    match act {
        Act::Gelu => Some(n_out),
        Act::SwiGlu => n_out.is_multiple_of(2).then_some(n_out / 2),
    }
}

/// An error unless the MLP `l` maps `d` to `d` through a hidden width its layers agree on.
fn check_mlp(name: &str, l: &[Dense; 2], d: usize, act: Act) -> Result<()> {
    let hidden = mlp_hidden(l[0].n_out, act);
    if l[0].n_in != d || l[1].n_out != d || hidden != Some(l[1].n_in) {
        bail!(
            "{name}: an MLP of {} x {} then {} x {} weights in a {d}-wide block",
            l[0].n_out,
            l[0].n_in,
            l[1].n_out,
            l[1].n_in
        );
    }
    Ok(())
}

/// An error unless each norm weight of `norms` is one head (`hd`) wide.
fn check_norms(name: &str, norms: &[Vec<f32>], hd: usize) -> Result<()> {
    if let Some(n) = norms.iter().find(|n| n.len() != hd) {
        bail!("{name}: a QK norm of {} values for heads of {hd}", n.len());
    }
    Ok(())
}

pub(crate) fn mlp_act(l: &[Dense; 2], x: &[f32], rows: usize, act: Act) -> Vec<f32> {
    let mut h = l[0].forward(x, rows);
    activate(&mut h, rows, act);
    l[1].forward(&h, rows)
}

/// `act` over the `rows` rows of `x` in place (SwiGLU leaves rows of half the width).
pub(crate) fn activate(x: &mut Vec<f32>, rows: usize, act: Act) {
    match act {
        Act::Gelu => gelu_inplace(x),
        Act::SwiGlu => {
            let w = x.len() / rows.max(1);
            let half = w / 2;
            let mut y = vec![0f32; rows * half];
            for_chunks(&mut y, half, rows > 16, |r, o| {
                let row = &x[r * w..(r + 1) * w];
                for i in 0..half {
                    o[i] = silu(row[i]) * row[half + i];
                }
            });
            *x = y;
        }
    }
}

fn gelu_inplace(x: &mut [f32]) {
    for_chunks(x, 1 << 16, x.len() > 1 << 16, |_, c| c.iter_mut().for_each(|v| *v = gelu_tanh(*v)));
}

#[inline]
pub(crate) fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

pub(crate) fn add(a: &mut [f32], b: &[f32]) {
    for (x, &y) in a.iter_mut().zip(b) {
        *x += y;
    }
}

fn chunks(v: &[f32], d: usize) -> Vec<&[f32]> {
    v.chunks(d).collect()
}

/// `x += gate * y` per row (`gate` has one value per channel).
pub(crate) fn gated_add(x: &mut [f32], y: &[f32], gate: &[f32]) {
    let d = gate.len();
    for_chunks(x, d, x.len() > d * 16, |r, row| {
        let yr = &y[r * d..(r + 1) * d];
        for ((a, &b), &g) in row.iter_mut().zip(yr).zip(gate) {
            *a += g * b;
        }
    });
}

/// Layer norm without affine parameters (eps 1e-6), then `* (1 + scale) + shift` per channel.
pub fn ln_mod(x: &[f32], rows: usize, scale: &[f32], shift: &[f32]) -> Vec<f32> {
    ln_mod_eps(x, rows, scale, shift, 1e-6)
}

/// [`ln_mod`] with the norm's `eps` given (PyTorch's `nn.LayerNorm` default is 1e-5).
pub(crate) fn ln_mod_eps(x: &[f32], rows: usize, scale: &[f32], shift: &[f32], eps: f64) -> Vec<f32> {
    let d = scale.len();
    debug_assert_eq!(x.len(), rows * d);
    let mut y = vec![0f32; rows * d];
    for_chunks(&mut y, d, rows > 16, |r, out| {
        let row = &x[r * d..(r + 1) * d];
        let mean = row.iter().map(|&v| v as f64).sum::<f64>() / d as f64;
        let var = row.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / d as f64;
        let inv = (1.0 / (var + eps).sqrt()) as f32;
        let m = mean as f32;
        for i in 0..d {
            out[i] = (row[i] - m) * inv * (1.0 + scale[i]) + shift[i];
        }
    });
    y
}

/// RMS norm (eps 1e-6, weight `w`) of every `dh`-wide head of `x`.
pub(crate) fn rms_heads(x: &mut [f32], w: &[f32], dh: usize) {
    rms_heads_eps(x, w, dh, 1e-6)
}

/// [`rms_heads`] with the norm's `eps` given.
pub(crate) fn rms_heads_eps(x: &mut [f32], w: &[f32], dh: usize, eps: f32) {
    for_chunks(x, dh * 32, x.len() > dh * 64, |_, c| {
        for h in c.chunks_mut(dh) {
            let ms = h.iter().map(|&v| v * v).sum::<f32>() / dh as f32;
            let inv = 1.0 / (ms + eps).sqrt();
            for (v, &g) in h.iter_mut().zip(w) {
                *v = *v * inv * g;
            }
        }
    });
}

/// Sinusoidal timestep features in f32 as diffusers' `Timesteps(dim, flip_sin_to_cos=True,
/// downscale_freq_shift=0)`: `[cos(t * f_i), sin(t * f_i)]`, `f_i = 10000^(-i / (dim / 2))`.
pub fn timestep_proj(t: f32, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let mut e = vec![0f32; dim];
    let l = -(10000f32.ln());
    for i in 0..half {
        let f = (l * i as f32 / half as f32).exp();
        let a = (t * f) as f64;
        e[i] = a.cos() as f32;
        e[half + i] = a.sin() as f32;
    }
    e
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn image_projection_compacts_only_exact_bf16_values() {
        use crate::model::{Lin, Weight};
        for x in [0.25f32, 0.250001] {
            let mut values = [-1.25f32; 64];
            values[63] = x;
            let bytes = values.into_iter().flat_map(f32::to_le_bytes).collect::<Vec<_>>();
            let mut d = Dense {
                n_in: 32,
                n_out: 2,
                w: Lin::from_gguf(crate::ggml::GgmlType::F32, &bytes, 2, 32).unwrap(),
                b: None,
            };
            compact_image_projection(&mut d);
            assert_eq!(matches!(d.w.w, Weight::Bf16(..)), x == 0.25);
            let mut got = [0.; 64];
            assert!(d.w.rows(&[0, 1], 32, &mut got));
            assert_eq!(got, values);
        }
    }

    /// Local weights only. Use OXINFER_FLUX_LAYERS=1,1 for a short CPU comparison,
    /// OXINFER_FLUX_MODEL=path/to/transformer (or a GGUF) and OXINFER_WORLD_ADAPTER=path/to/lora.safetensors.
    /// Optionally supply 128 T5 rows and the pooled CLIP vector as t5_in.bin and
    /// pooled_in.bin in OXINFER_FLUX_DUMP (f32 little endian).
    #[test]
    #[ignore]
    fn world_device_pass() -> Result<()> {
        use crate::flux::lora::{LoraSpec, apply, check_hunyuan_world};
        let (Some(model), Some(adapter)) = (std::env::var_os("OXINFER_FLUX_MODEL"), std::env::var_os("OXINFER_WORLD_ADAPTER")) else {
            eprintln!("set OXINFER_FLUX_MODEL and OXINFER_WORLD_ADAPTER to local files");
            return Ok(());
        };
        let rank = check_hunyuan_world(Path::new(&adapter))?;
        let be = crate::gpu::ensure(crate::platform::DevicePref::Auto)?.context("requires CUDA or Metal")?;
        let mut tr = FluxTransformer::load(Path::new(&model), Quant::Bf16)?;
        let report = apply(
            &mut tr,
            &[LoraSpec {
                path: adapter.into(),
                scale: 1.0,
            }],
        )?;
        eprintln!("{}: rank {rank} {}", be.name(), report[0]);
        let cfg = &tr.cfg;
        // At least eight image tokens for f32 CPU GGUF products, and a partial GPU tile.
        let (nt, h, w) = (128, 3, 5);
        let rope = Rope::new(&Rope::flux_ids(nt, h, w, &[]), &cfg.axes, cfg.theta);
        let mut rng = crate::sd::ops::Rng::new(42);
        let mut img = rng.normals(h * w * cfg.in_channels);
        if cfg.in_channels == 384 {
            // Fill expects 64 noisy channels, 64 masked latent channels, then a
            // binary 16x16 mask. Keep the center and outpaint on either side.
            for (r, patch) in img.as_chunks_mut::<384>().0.iter_mut().enumerate() {
                let masked = r % w != w / 2;
                if masked {
                    patch[64..128].fill(0.);
                }
                patch[128..].fill(if masked { 1. } else { 0. });
            }
        }
        let txt = super::super::read_override("t5_in.bin", nt * cfg.joint_dim)?.unwrap_or_else(|| vec![0.; nt * cfg.joint_dim]);
        let pooled = super::super::read_override("pooled_in.bin", cfg.pooled_dim)?.unwrap_or_else(|| vec![0.; cfg.pooled_dim]);
        let st: Vec<_> = tr.temb(500.0, Some(30.0), &pooled).into_iter().map(silu).collect();
        let run = || tr.forward_device(&img, h * w, &txt, nt, Mods::Silu(&st), None, &rope);
        run().context("whole device pass declined")?;
        let t = std::time::Instant::now();
        let got = run().context("second device pass declined")?;
        let elapsed = t.elapsed();
        let t = std::time::Instant::now();
        let want = crate::gpu::on_cpu(|| tr.forward(&img, h * w, &txt, nt, &pooled, 500.0, Some(30.0), &rope));
        assert_eq!(want.len(), got.len());
        let diff = want.iter().zip(&got).map(|(a, b)| ((a - b) as f64).powi(2)).sum::<f64>();
        let norm = want.iter().map(|a| (*a as f64).powi(2)).sum::<f64>();
        let rel = (diff / norm).sqrt();
        eprintln!("GPU {elapsed:?}, CPU {:?}, relative L2 {rel:.3e}", t.elapsed());
        assert!(rel < 0.01);
        Ok(())
    }

    #[test]
    fn chroma_config() {
        // `transformer/config.json` of lodestones/Chroma1-HD.
        let c = Config::from_json(&serde_json::json!({
            "_class_name": "ChromaTransformer2DModel", "approximator_hidden_dim": 5120, "approximator_layers": 5,
            "approximator_num_channels": 64, "attention_head_dim": 128, "axes_dims_rope": [16, 56, 56],
            "guidance_embeds": false, "in_channels": 64, "joint_attention_dim": 4096, "num_attention_heads": 24,
            "num_layers": 19, "num_single_layers": 38, "out_channels": null, "patch_size": 1,
            "pooled_projection_dim": 768
        }))
        .unwrap();
        assert_eq!(
            c.chroma,
            Some(ApproxConfig {
                channels: 64,
                hidden: 5120,
                layers: 5
            })
        );
        assert_eq!((c.hidden(), c.in_channels, c.out_channels), (3072, 64, 64));
        assert_eq!((c.num_layers, c.num_single_layers, c.axes.as_slice()), (19, 38, &[16, 56, 56][..]));
        assert!(!c.guidance_embeds);
        // FLUX.1 configs have no approximator; another Chroma transformer class is refused.
        let f = Config::from_json(&serde_json::json!({"_class_name": "FluxTransformer2DModel", "guidance_embeds": true})).unwrap();
        assert!(f.chroma.is_none() && f.guidance_embeds);
        let e = Config::from_json(&serde_json::json!({"_class_name": "ChromaOtherTransformer2DModel"})).unwrap_err();
        assert!(e.to_string().contains("not supported"), "{e}");
    }
}
