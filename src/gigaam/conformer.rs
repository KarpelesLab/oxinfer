//! GigaAM's Conformer encoder (`gigaam/encoder.py`, `ConformerEncoder`), as the v1, v2, v3,
//! multilingual and VAD checkpoints configure it:
//!
//! - `pre_encode` (`StridingSubsampling`): `log2(subsampling_factor)` stride-2 convolutions with
//!   ReLU, over time (`conv1d`: the mel bins are the channels) or over time and frequency
//!   (`conv2d`: one input channel, then a linear map of the channels and remaining bins to
//!   `d_model`). Padding `(kernel - 1) / 2`.
//! - `n_layers` macaron blocks (`ConformerLayer`): half a feed-forward (SiLU), self-attention,
//!   the convolution module (pointwise to `2 d`, GLU, depthwise `conv_kernel_size` over time,
//!   batch norm from the running statistics or a layer norm, SiLU, pointwise), the other half
//!   feed-forward, a final LayerNorm; pre-LayerNorm before each part.
//! - Self-attention: `rotary` (`RotaryPositionMultiHeadAttention`: rotary positions of base
//!   `rope_base` or `pos_emb_max_len`, by default applied to the normalized input *before* the
//!   query and key projections, `apply_rope_before_projections: false` after them) or
//!   `rel_pos` (`RelPositionMultiHeadAttention`: Transformer-XL relative positions with the
//!   `pos_bias_u` / `pos_bias_v` biases and sinusoidal relative embeddings).
//!
//! One recording at a time: with a single input the reference applies no attention mask and its
//! padding masks cover nothing, so none are needed here.

use super::features::Features;
use super::weights::{Dense, LayerNorm, Weights, silu};
use super::{EncodeOptions, Encoded, Encoder};
use crate::kernels::{apply_rope, for_chunks, rope_tables, scale_inplace};
use crate::model::{LayerCache, attention_masked};
use anyhow::{Context, Result, bail};
use serde_json::Value;

/// The `ConformerEncoder` constructor arguments.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct ConformerConfig {
    pub feat_in: usize,
    pub n_layers: usize,
    pub d_model: usize,
    /// `conv1d` or `conv2d`.
    pub subsampling: String,
    pub subs_kernel_size: usize,
    pub subsampling_factor: usize,
    pub ff_expansion_factor: usize,
    /// `rotary` or `rel_pos`.
    pub self_attention_model: String,
    pub n_heads: usize,
    pub pos_emb_max_len: usize,
    /// `batch_norm` or `layer_norm`.
    pub conv_norm_type: String,
    pub conv_kernel_size: usize,
    pub apply_rope_before_projections: bool,
    pub rope_base: Option<f64>,
}

impl ConformerConfig {
    /// From the `encoder` section (the reference's defaults for what it leaves out).
    pub fn from_json(v: &Value) -> Result<Self> {
        let int = |k: &str, d: usize| v.get(k).and_then(Value::as_u64).map_or(d, |x| x as usize);
        let s = |k: &str, d: &str| v.get(k).and_then(Value::as_str).unwrap_or(d).to_string();
        let c = Self {
            feat_in: int("feat_in", 64),
            n_layers: int("n_layers", 16),
            d_model: int("d_model", 768),
            subsampling: s("subsampling", "conv2d"),
            subs_kernel_size: int("subs_kernel_size", 3),
            subsampling_factor: int("subsampling_factor", 4),
            ff_expansion_factor: int("ff_expansion_factor", 4),
            self_attention_model: s("self_attention_model", "rotary"),
            n_heads: int("n_heads", 16),
            pos_emb_max_len: int("pos_emb_max_len", 5000),
            conv_norm_type: s("conv_norm_type", "batch_norm"),
            conv_kernel_size: int("conv_kernel_size", 31),
            apply_rope_before_projections: v.get("apply_rope_before_projections").and_then(Value::as_bool).unwrap_or(true),
            rope_base: v.get("rope_base").and_then(Value::as_f64),
        };
        if !matches!(c.subsampling.as_str(), "conv1d" | "conv2d") {
            bail!("encoder: subsampling {} (conv1d or conv2d)", c.subsampling);
        }
        if !matches!(c.self_attention_model.as_str(), "rotary" | "rel_pos") {
            bail!("encoder: self_attention_model {} (rotary or rel_pos)", c.self_attention_model);
        }
        if !matches!(c.conv_norm_type.as_str(), "batch_norm" | "layer_norm") {
            bail!("encoder: conv_norm_type {} (batch_norm or layer_norm)", c.conv_norm_type);
        }
        if !c.d_model.is_multiple_of(c.n_heads) || c.conv_kernel_size.is_multiple_of(2) || !c.subsampling_factor.is_power_of_two() {
            bail!(
                "encoder: unsupported sizes (d_model {}, heads {}, kernel {})",
                c.d_model,
                c.n_heads,
                c.conv_kernel_size
            );
        }
        if v.get("use_causal_conv_chunking").and_then(Value::as_bool).unwrap_or(false) {
            bail!("encoder: use_causal_conv_chunking (a streaming Conformer) is not supported");
        }
        Ok(c)
    }

    fn stages(&self) -> usize {
        self.subsampling_factor.trailing_zeros() as usize
    }

    /// `StridingSubsampling.calc_output_length` after `stages` stages.
    pub fn out_len(&self, frames: usize, stages: usize) -> usize {
        let (k, p) = (self.subs_kernel_size, (self.subs_kernel_size - 1) / 2);
        let mut n = frames;
        for _ in 0..stages {
            n = if n + 2 * p < k { 0 } else { (n + 2 * p - k) / 2 + 1 };
        }
        n
    }
}

/// A strided convolution as a matmul over gathered taps.
struct Conv {
    /// `[out, in * taps]` (torch's weight flattened).
    w: Dense,
}

enum Subsampling {
    /// Over time; each `[out, in, k]`.
    Conv1d(Vec<Conv>),
    /// Over time and frequency; each `[out, in, k, k]`, then `out` (`[d, channels * bins]`).
    Conv2d(Vec<Conv>, Box<Dense>),
}

enum Attention {
    Rotary,
    RelPos(Box<RelPos>),
}

struct RelPos {
    pos: Dense,
    /// `[heads, d_k]`.
    u: Vec<f32>,
    v: Vec<f32>,
}

enum ConvNorm {
    /// `x * scale + shift` per channel (eval-mode batch norm).
    Batch {
        scale: Vec<f32>,
        shift: Vec<f32>,
    },
    Layer(LayerNorm),
}

struct Layer {
    norm_ff1: LayerNorm,
    ff1: (Dense, Dense),
    norm_att: LayerNorm,
    q: Dense,
    k: Dense,
    v: Dense,
    o: Dense,
    att: Attention,
    norm_conv: LayerNorm,
    pw1: Dense,
    /// `[d, kernel]`.
    dw: Vec<f32>,
    dw_b: Vec<f32>,
    conv_norm: ConvNorm,
    pw2: Dense,
    norm_ff2: LayerNorm,
    ff2: (Dense, Dense),
    norm_out: LayerNorm,
}

/// The Conformer encoder.
pub struct Conformer {
    pub cfg: ConformerConfig,
    pre: Subsampling,
    layers: Vec<Layer>,
    /// Rotary inverse frequencies (`d_k / 2`).
    inv_freq: Vec<f32>,
}

impl Conformer {
    /// The encoder of `section` with its weights under `p` (`encoder.`).
    pub fn load(section: &Value, w: &Weights, p: &str) -> Result<Self> {
        let c = ConformerConfig::from_json(section)?;
        let (d, k) = (c.d_model, c.subs_kernel_size);
        let mut convs = Vec::new();
        let conv2d = c.subsampling == "conv2d";
        let mut in_ch = if conv2d { 1 } else { c.feat_in };
        for s in 0..c.stages() {
            // Conv layers sit at 0, 2, 4, ... of the Sequential (ReLUs between).
            let name = format!("{p}pre_encode.conv.{}", 2 * s);
            let taps = if conv2d { k * k } else { k };
            convs.push(Conv {
                w: w.dense(&name, d, in_ch * taps)?,
            });
            in_ch = d;
        }
        let pre = if conv2d {
            let bins = c.out_len(c.feat_in, c.stages());
            Subsampling::Conv2d(convs, Box::new(w.dense(&format!("{p}pre_encode.out"), d, d * bins)?))
        } else {
            Subsampling::Conv1d(convs)
        };
        let ff = c.ff_expansion_factor * d;
        let (nh, dk) = (c.n_heads, d / c.n_heads);
        let mut layers = Vec::with_capacity(c.n_layers);
        for l in 0..c.n_layers {
            let lp = format!("{p}layers.{l}.");
            let ln = |n: &str| w.layer_norm(&format!("{lp}{n}"), d);
            let att = if c.self_attention_model == "rel_pos" {
                Attention::RelPos(Box::new(RelPos {
                    pos: w.dense(&format!("{lp}self_attn.linear_pos"), d, d)?,
                    u: w.f32_shaped(&format!("{lp}self_attn.pos_bias_u"), &[nh, dk])?,
                    v: w.f32_shaped(&format!("{lp}self_attn.pos_bias_v"), &[nh, dk])?,
                }))
            } else {
                Attention::Rotary
            };
            let bn = format!("{lp}conv.batch_norm");
            let conv_norm = if c.conv_norm_type == "batch_norm" {
                let g = w.f32_n(&format!("{bn}.weight"), d)?;
                let b = w.f32_n(&format!("{bn}.bias"), d)?;
                let m = w.f32_n(&format!("{bn}.running_mean"), d)?;
                let var = w.f32_n(&format!("{bn}.running_var"), d)?;
                // (x - m) / sqrt(var + eps) * g + b, as one scale and shift.
                let scale: Vec<f32> = g.iter().zip(&var).map(|(g, v)| g / (v + 1e-5).sqrt()).collect();
                let shift = b.iter().zip(&m).zip(&scale).map(|((b, m), s)| b - m * s).collect();
                ConvNorm::Batch { scale, shift }
            } else {
                ConvNorm::Layer(w.layer_norm(&bn, d)?)
            };
            layers.push(Layer {
                norm_ff1: ln("norm_feed_forward1")?,
                ff1: (
                    w.dense(&format!("{lp}feed_forward1.linear1"), ff, d)?,
                    w.dense(&format!("{lp}feed_forward1.linear2"), d, ff)?,
                ),
                norm_att: ln("norm_self_att")?,
                q: w.dense(&format!("{lp}self_attn.linear_q"), d, d)?,
                k: w.dense(&format!("{lp}self_attn.linear_k"), d, d)?,
                v: w.dense(&format!("{lp}self_attn.linear_v"), d, d)?,
                o: w.dense(&format!("{lp}self_attn.linear_out"), d, d)?,
                att,
                norm_conv: ln("norm_conv")?,
                pw1: w.dense(&format!("{lp}conv.pointwise_conv1"), 2 * d, d)?,
                dw: w.f32_n(&format!("{lp}conv.depthwise_conv.weight"), d * c.conv_kernel_size)?,
                dw_b: w.f32_n(&format!("{lp}conv.depthwise_conv.bias"), d)?,
                conv_norm,
                pw2: w.dense(&format!("{lp}conv.pointwise_conv2"), d, d)?,
                norm_ff2: ln("norm_feed_forward2")?,
                ff2: (
                    w.dense(&format!("{lp}feed_forward2.linear1"), ff, d)?,
                    w.dense(&format!("{lp}feed_forward2.linear2"), d, ff)?,
                ),
                norm_out: ln("norm_out")?,
            });
        }
        let base = c.rope_base.unwrap_or(c.pos_emb_max_len as f64) as f32;
        // 1 / base ** (arange(0, dim, 2).float() / dim), in float32 as torch.
        let inv_freq = (0..dk / 2).map(|i| 1.0 / base.powf((2 * i) as f32 / dk as f32)).collect();
        Ok(Self {
            cfg: c,
            pre,
            layers,
            inv_freq,
        })
    }

    /// The subsampled features `[t, d]`.
    fn subsample(&self, f: &Features) -> Result<(Vec<f32>, usize)> {
        let c = &self.cfg;
        let (k, p) = (c.subs_kernel_size, (c.subs_kernel_size - 1) / 2);
        if f.n_mels != c.feat_in {
            bail!("encoder: {} mel bins, the model takes {}", f.n_mels, c.feat_in);
        }
        match &self.pre {
            Subsampling::Conv1d(convs) => {
                let (mut x, mut t, mut ch) = (f.data.clone(), f.frames, c.feat_in);
                for conv in convs {
                    let to = c.out_len(t, 1);
                    // Taps: row `o`, column `ci * k + j` = x[2 o + j - p][ci].
                    let mut cols = vec![0f32; to * ch * k];
                    for_chunks(&mut cols, ch * k, to > 64, |o, row| {
                        for j in 0..k {
                            let ti = (2 * o + j) as isize - p as isize;
                            if ti < 0 || ti as usize >= t {
                                continue;
                            }
                            let src = &x[ti as usize * ch..(ti as usize + 1) * ch];
                            for (ci, &v) in src.iter().enumerate() {
                                row[ci * k + j] = v;
                            }
                        }
                    });
                    x = conv.w.forward(&cols, to);
                    relu(&mut x);
                    t = to;
                    ch = c.d_model;
                }
                Ok((x, t))
            }
            Subsampling::Conv2d(convs, out) => {
                // Channel-last maps `[t][f][ch]`.
                let (mut x, mut t, mut fq, mut ch) = (f.data.clone(), f.frames, c.feat_in, 1usize);
                for conv in convs {
                    let (to, fo) = (c.out_len(t, 1), c.out_len(fq, 1));
                    let mut y = vec![0f32; to * fo * c.d_model];
                    // Output time steps per block, bounding the gathered taps' memory.
                    let block = (1usize << 22).div_ceil(fo * ch * k * k).max(1);
                    let mut t0 = 0;
                    while t0 < to {
                        let tb = block.min(to - t0);
                        let rows = tb * fo;
                        let width = ch * k * k;
                        let mut cols = vec![0f32; rows * width];
                        for_chunks(&mut cols, width, rows > 64, |r, row| {
                            let (o, g) = (t0 + r / fo, r % fo);
                            for a in 0..k {
                                let ti = (2 * o + a) as isize - p as isize;
                                if ti < 0 || ti as usize >= t {
                                    continue;
                                }
                                for b in 0..k {
                                    let fi = (2 * g + b) as isize - p as isize;
                                    if fi < 0 || fi as usize >= fq {
                                        continue;
                                    }
                                    let src = &x[(ti as usize * fq + fi as usize) * ch..][..ch];
                                    for (ci, &v) in src.iter().enumerate() {
                                        row[(ci * k + a) * k + b] = v;
                                    }
                                }
                            }
                        });
                        conv.w
                            .forward_into(&cols, rows, &mut y[t0 * fo * c.d_model..(t0 + tb) * fo * c.d_model]);
                        t0 += tb;
                    }
                    relu(&mut y);
                    (x, t, fq, ch) = (y, to, fo, c.d_model);
                }
                // [t][f][ch] -> [t][ch * f + f'] as torch flattens `[b, t, c, f]`.
                let mut flat = vec![0f32; t * ch * fq];
                for ti in 0..t {
                    for fi in 0..fq {
                        for ci in 0..ch {
                            flat[ti * ch * fq + ci * fq + fi] = x[(ti * fq + fi) * ch + ci];
                        }
                    }
                }
                Ok((out.forward(&flat, t), t))
            }
        }
    }

    /// The encoder output `[t, d]` of features.
    pub fn forward(&self, f: &Features) -> Result<Encoded> {
        let c = &self.cfg;
        let (d, nh) = (c.d_model, c.n_heads);
        let dk = d / nh;
        let (mut x, t) = self.subsample(f)?;
        if t == 0 {
            return Ok(Encoded::new(Vec::new(), d));
        }
        let positions: Vec<usize> = (0..t).collect();
        let (cos, sin) = rope_tables(&positions, &self.inv_freq);
        let half = dk / 2;
        let rope = |y: &mut [f32]| {
            for_chunks(y, dk, y.len() > 4096, |i, head| {
                let ti = i / nh;
                apply_rope(head, &cos[ti * half..(ti + 1) * half], &sin[ti * half..(ti + 1) * half]);
            });
        };
        // Relative positions T-1 .. -(T-1) for rel_pos.
        let rel_pe = (c.self_attention_model == "rel_pos").then(|| rel_positions(t, d));
        let ffd = c.ff_expansion_factor * d;
        let mut hbuf = vec![0f32; t * ffd];
        for layer in &self.layers {
            // Half feed-forward.
            let h = layer.norm_ff1.forward(&x);
            feed_forward(&layer.ff1, &h, t, &mut hbuf, &mut x, 0.5);
            // Self-attention.
            let h = layer.norm_att.forward(&x);
            let att = match &layer.att {
                Attention::Rotary => {
                    let (mut q, mut k);
                    if c.apply_rope_before_projections {
                        let mut hr = h.clone();
                        rope(&mut hr);
                        q = layer.q.forward(&hr, t);
                        k = layer.k.forward(&hr, t);
                    } else {
                        q = layer.q.forward(&h, t);
                        k = layer.k.forward(&h, t);
                        rope(&mut q);
                        rope(&mut k);
                    }
                    let v = layer.v.forward(&h, t);
                    scale_inplace(&mut q, (dk as f32).powf(-0.5));
                    let mut cache = LayerCache::new(nh, dk);
                    cache.push(&k, &v, t);
                    let mut o = vec![0f32; t * d];
                    attention_masked(&q, &cache, nh, t, 0, None, false, &mut o);
                    drop(k);
                    o
                }
                Attention::RelPos(rp) => {
                    let RelPos { pos, u, v: vb } = &**rp;
                    let q = layer.q.forward(&h, t);
                    let k = layer.k.forward(&h, t);
                    let v = layer.v.forward(&h, t);
                    let p = pos.forward(rel_pe.as_ref().unwrap(), 2 * t - 1);
                    rel_attention(&q, &k, &v, &p, u, vb, t, nh, dk)
                }
            };
            let o = layer.o.forward(&att, t);
            add(&mut x, &o, 1.0);
            // Convolution module.
            let h = layer.norm_conv.forward(&x);
            let a = layer.pw1.forward(&h, t);
            let mut g = vec![0f32; t * d];
            for_chunks(&mut g, d, t > 64, |ti, row| {
                let r = &a[ti * 2 * d..(ti + 1) * 2 * d];
                for (ci, v) in row.iter_mut().enumerate() {
                    *v = r[ci] * super::weights::sigmoid(r[d + ci]);
                }
            });
            let ks = c.conv_kernel_size;
            let pad = (ks - 1) / 2;
            let mut y = vec![0f32; t * d];
            for_chunks(&mut y, d, t > 64, |ti, row| {
                for (ci, out) in row.iter_mut().enumerate() {
                    let wr = &layer.dw[ci * ks..(ci + 1) * ks];
                    let mut s = 0f32;
                    for (j, &wv) in wr.iter().enumerate() {
                        let si = (ti + j) as isize - pad as isize;
                        if si >= 0 && (si as usize) < t {
                            s += wv * g[si as usize * d + ci];
                        }
                    }
                    *out = s + layer.dw_b[ci];
                }
            });
            match &layer.conv_norm {
                ConvNorm::Batch { scale, shift } => {
                    for_chunks(&mut y, d, t > 64, |_, row| {
                        for ((v, &s), &b) in row.iter_mut().zip(scale).zip(shift) {
                            *v = *v * s + b;
                        }
                    });
                }
                ConvNorm::Layer(n) => n.forward_inplace(&mut y),
            }
            for v in y.iter_mut() {
                *v = silu(*v);
            }
            let o = layer.pw2.forward(&y, t);
            add(&mut x, &o, 1.0);
            // The other half feed-forward, then the block's norm.
            let h = layer.norm_ff2.forward(&x);
            feed_forward(&layer.ff2, &h, t, &mut hbuf, &mut x, 0.5);
            layer.norm_out.forward_inplace(&mut x);
        }
        Ok(Encoded::new(x, d))
    }
}

impl Encoder for Conformer {
    fn dim(&self) -> usize {
        self.cfg.d_model
    }
    fn subsampling(&self) -> usize {
        self.cfg.subsampling_factor
    }
    fn encode(&self, feats: &Features, opts: &EncodeOptions) -> Result<Encoded> {
        if opts.future_context_ms.is_some() {
            bail!("the Conformer GigaAM models do not stream (no future context)");
        }
        self.forward(feats).context("Conformer encoder")
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

fn relu(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = v.max(0.0);
    }
}

/// `x += s * y`.
fn add(x: &mut [f32], y: &[f32], s: f32) {
    let d = 4096.min(x.len().max(1));
    for_chunks(x, d, x.len() > 65536, |i, r| {
        let o = &y[i * d..i * d + r.len()];
        if s == 1.0 {
            for (a, b) in r.iter_mut().zip(o) {
                *a += b;
            }
        } else {
            for (a, b) in r.iter_mut().zip(o) {
                *a += b * s;
            }
        }
    });
}

/// `x += s * linear2(silu(linear1(h)))`.
fn feed_forward(ff: &(Dense, Dense), h: &[f32], t: usize, buf: &mut [f32], x: &mut [f32], s: f32) {
    let n = ff.0.n_out;
    ff.0.forward_into(h, t, &mut buf[..t * n]);
    for_chunks(&mut buf[..t * n], n, t > 16, |_, r| {
        for v in r.iter_mut() {
            *v = silu(*v);
        }
    });
    let o = ff.1.forward(&buf[..t * n], t);
    add(x, &o, s);
}

/// `RelPositionalEmbedding`'s rows for relative positions `t-1` down to `-(t-1)`: sine at the
/// even dimensions, cosine at the odd ones (float32 as torch computes them).
fn rel_positions(t: usize, d: usize) -> Vec<f32> {
    let n = 2 * t - 1;
    let step = -((10000.0f64).ln() / d as f64) as f32;
    let div: Vec<f32> = (0..d / 2).map(|i| ((2 * i) as f32 * step).exp()).collect();
    let mut pe = vec![0f32; n * d];
    for r in 0..n {
        let pos = (t as isize - 1 - r as isize) as f32;
        for (i, &dv) in div.iter().enumerate() {
            let a = pos * dv;
            pe[r * d + 2 * i] = a.sin();
            pe[r * d + 2 * i + 1] = a.cos();
        }
    }
    pe
}

/// Transformer-XL attention: `((q + u) . k_j + (q + v) . p_{i - j}) / sqrt(d_k)`, softmax,
/// over the values. `p` holds the projected relative positions `t-1 .. -(t-1)`. Per head, the
/// two score matrices and the weighted values are matrix products.
#[allow(clippy::too_many_arguments)]
fn rel_attention(q: &[f32], k: &[f32], v: &[f32], p: &[f32], u: &[f32], vb: &[f32], t: usize, nh: usize, dk: usize) -> Vec<f32> {
    let d = nh * dk;
    let np = 2 * t - 1;
    let scale = 1.0 / (dk as f32).sqrt();
    let mut out = vec![0f32; t * d];
    let head = |x: &[f32], rows: usize, h: usize| -> Vec<f32> {
        let mut o = vec![0f32; rows * dk];
        for r in 0..rows {
            o[r * dk..(r + 1) * dk].copy_from_slice(&x[r * d + h * dk..r * d + (h + 1) * dk]);
        }
        o
    };
    for h in 0..nh {
        let qh = head(q, t, h);
        let add = |b: &[f32]| -> Vec<f32> {
            let mut x = qh.clone();
            for r in x.chunks_mut(dk) {
                for (a, c) in r.iter_mut().zip(&b[h * dk..(h + 1) * dk]) {
                    *a += c;
                }
            }
            x
        };
        let (qu, qv) = (add(u), add(vb));
        let kd = Dense::new(&head(k, t, h), None, t, dk).expect("key matrix");
        let pd = Dense::new(&head(p, np, h), None, np, dk).expect("position matrix");
        let ac = kd.forward(&qu, t);
        let bd = pd.forward(&qv, t);
        let mut s = vec![0f32; t * t];
        for_chunks(&mut s, t, t > 64, |i, row| {
            let (a, b) = (&ac[i * t..(i + 1) * t], &bd[i * np + (t - 1 - i)..][..t]);
            for ((x, &aa), &bb) in row.iter_mut().zip(a).zip(b) {
                *x = (aa + bb) * scale;
            }
            let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0f32;
            for x in row.iter_mut() {
                *x = (*x - m).exp();
                sum += *x;
            }
            for x in row.iter_mut() {
                *x /= sum;
            }
        });
        // `[dk, t]`: the head's values transposed, as the weight of the product.
        let vh = head(v, t, h);
        let mut vt = vec![0f32; dk * t];
        for j in 0..t {
            for c in 0..dk {
                vt[c * t + j] = vh[j * dk + c];
            }
        }
        let o = Dense::new(&vt, None, dk, t).expect("value matrix").forward(&s, t);
        for r in 0..t {
            out[r * d + h * dk..r * d + (h + 1) * dk].copy_from_slice(&o[r * dk..(r + 1) * dk]);
        }
    }
    out
}
