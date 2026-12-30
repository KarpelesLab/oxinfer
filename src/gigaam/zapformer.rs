//! GigaAM's Zapformer encoder (GigaAM-v4, GigaAM-Multilingual-v2): a causal convolutional
//! frontend (three 3x3 convolutions, the last two of stride 2, and a ConvNeXt block: 40 ms
//! frames from 10 ms log-mel features) and stacks of Zapformer layers at their own widths and
//! frame rates (`downsampling_factor` "1,2,1": the middle stack runs on pairs of frames), each
//! stack entered and left through one orthogonal projection with a learned bypass of its
//! layers' outputs. A layer is a feed-forward, a gated RoPE self-attention whose queries and keys
//! read the layer's input and whose values read the feed-forward's output, an optional
//! convolution module (a depthwise convolution plus a masked mean of the visible frames) and an
//! optional second feed-forward, blended into its input at a quarter and RMS-normalized.
//!
//! Ported from Sber's reference (`gigaam/encoder.py`, MIT, github.com/salute-developers/GigaAM
//! at 323ca69: `ZapformerEncoder` and its parts). `dual_mode` checkpoints run full-context
//! (every frame sees every frame) and chunked: chunks of 4, 8 or 16 frames (160, 320, 640 ms of
//! "future context") that see their own chunk and the 32 frames before each frame. The chunked
//! form runs on whole audio ([`Zapformer::forward_chunked`], the reference's
//! `_forward_batch`) or on audio as it arrives ([`Zapformer::stream`], `_stream_forward`), with
//! per-layer caches of the last frames' attention inputs and convolution history.
//!
//! Activations are row-major `[frames, width]` float32 throughout.

use super::Weights;
use super::language::{Film, LanguageConditioning};
use crate::kernels::{axpy, dot, for_chunks};
use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;

/// `y = x m^T` for the rows of `x` (`m` is `[n_out, n_in]`).
fn matmul(m: &[f32], n_out: usize, n_in: usize, x: &[f32], t: usize) -> Vec<f32> {
    if t == 0 {
        return Vec::new();
    }
    crate::sd::ops::matmul_f32(m, n_out, n_in, x, t)
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// The encoder's activation: `SiLU` (GigaAM-v4's `activation: SiLU`) or the reference's default
/// "swish" pair, shifted and tilted SiLUs: `SwishR` everywhere but the frontend's ConvNeXt block,
/// which takes `SwishL`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Act {
    Silu,
    SwishR,
    SwishL,
}

impl Act {
    #[inline]
    pub fn apply(self, x: f32) -> f32 {
        match self {
            Act::Silu => silu(x),
            Act::SwishR => silu(0.683_202_86 * x - 0.316_02) - 0.012_898_006_5 * x + 0.133_248_58,
            Act::SwishL => silu(0.639_521_6 * x - 2.087_040_7) - 0.021_007_253 * x + 0.230_331_64,
        }
    }
    fn rows(self, x: &mut [f32], width: usize) {
        for_chunks(x, width.max(1) * 64, x.len() > 1 << 14, |_, r| {
            for v in r {
                *v = self.apply(*v);
            }
        });
    }
}

/// The reference's `_zap_tuple`: "1,2,1", an integer or a list; one value repeated `count` times.
fn zap_tuple(v: &Value, count: Option<usize>) -> Result<Vec<i64>> {
    let mut out: Vec<i64> = match v {
        Value::String(s) => s
            .split(',')
            .map(|p| p.trim().parse::<i64>().with_context(|| format!("bad integer list {s:?}")))
            .collect::<Result<_>>()?,
        Value::Number(n) => vec![n.as_i64().context("expected an integer")?],
        Value::Array(a) => a.iter().map(|x| x.as_i64().context("expected integers")).collect::<Result<_>>()?,
        _ => bail!("expected an integer list, got {v}"),
    };
    if let Some(n) = count
        && out.len() == 1
    {
        out = vec![out[0]; n];
    }
    Ok(out)
}

fn usizes(v: &Value, count: usize, key: &str) -> Result<Vec<usize>> {
    let t = zap_tuple(v, Some(count)).with_context(|| format!("encoder.{key}"))?;
    ensure!(t.len() == count, "encoder.{key}: {} values for {count} stacks", t.len());
    t.into_iter()
        .map(|x| usize::try_from(x).with_context(|| format!("encoder.{key}: negative value")))
        .collect()
}

/// A Zapformer encoder's configuration (the `encoder` section of a GigaAM config, the
/// reference's `ZapformerEncoder` arguments with its defaults).
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct ZapformerConfig {
    pub in_channels: usize,
    pub frontend_channels: [usize; 3],
    pub causal_frontend: bool,
    /// Per stack: frames per row (1, 2, 1).
    pub downsampling: Vec<usize>,
    pub dims: Vec<usize>,
    pub layers: Vec<usize>,
    pub heads: Vec<usize>,
    pub qdims: Vec<usize>,
    pub vdims: Vec<usize>,
    pub ff_multiple: Vec<usize>,
    /// Per stack: the depthwise kernel, 0 for stacks without convolution modules (and second
    /// feed-forwards).
    pub kernels: Vec<usize>,
    /// The frontend's output width (`embed_dim`, default the first stack's).
    pub embed_dim: usize,
    pub max_seq_len: usize,
    pub act: Act,
    /// Trained chunk sizes (frames) with their attention windows `(left, right)`; -1 is full
    /// context. Chunk sizes not listed get `(left_context, 0)`.
    pub context_modes: Vec<(i64, (i64, i64))>,
}

impl ZapformerConfig {
    /// From the `encoder` section of a GigaAM config (`cfg.encoder` of the HF `config.json`).
    pub fn from_json(e: &Value) -> Result<Self> {
        let get = |k: &str, d: Value| e.get(k).cloned().unwrap_or(d);
        let ds = usizes(&get("downsampling_factor", "1,2,4,2".into()), 0, "downsampling_factor").or_else(|_| -> Result<Vec<usize>> {
            Ok(zap_tuple(&get("downsampling_factor", "1,2,4,2".into()), None)?
                .into_iter()
                .map(|x| x.max(1) as usize)
                .collect())
        })?;
        let n = ds.len();
        ensure!(n > 0 && ds.iter().all(|&d| d > 0), "encoder.downsampling_factor: {ds:?}");
        let dims = usizes(&get("encoder_dim", "320,512,768,512".into()), n, "encoder_dim")?;
        let layers = usizes(&get("num_encoder_layers", "6,8,14,8".into()), n, "num_encoder_layers")?;
        let heads = usizes(&get("num_heads", "4,4,4,4".into()), n, "num_heads")?;
        let vdims = usizes(&get("value_head_dim", "96,96,96,96".into()), n, "value_head_dim")?;
        let ff_multiple = usizes(&get("feedforward_multiple", "4,4,3,4".into()), n, "feedforward_multiple")?;
        let kernels = usizes(&get("conv_params", "31,31,15,31".into()), n, "conv_params")?;
        let qdims = match e.get("query_head_dim") {
            Some(v) if !v.is_null() => usizes(v, n, "query_head_dim")?,
            _ => dims.iter().zip(&heads).map(|(d, h)| d / h).collect(),
        };
        let fc = usizes(&get("frontend_channels", "8,32,128".into()), 3, "frontend_channels")?;
        let act = match get("activation", "swish".into()).as_str() {
            Some(a) if a.eq_ignore_ascii_case("silu") => Act::Silu,
            _ => Act::SwishR,
        };
        let dual = get("dual_mode", false.into()).as_bool().unwrap_or(false);
        let causal = get("causal", false.into()).as_bool().unwrap_or(false);
        let context_modes = if dual {
            let chunks = zap_tuple(&get("chunk_size", (-1).into()), None)?;
            let w = get("window_size", serde_json::json!([-1, -1]));
            let pair = |v: &Value| -> Result<(i64, i64)> {
                let t = zap_tuple(v, None)?;
                ensure!(t.len() == 2, "encoder.window_size: expected pairs");
                Ok((t[0], t[1]))
            };
            let windows: Vec<(i64, i64)> = match &w {
                Value::Array(a) if a.first().is_some_and(Value::is_array) => a.iter().map(pair).collect::<Result<_>>()?,
                _ => vec![pair(&w)?; chunks.len()],
            };
            chunks.into_iter().zip(windows).collect()
        } else {
            if causal {
                bail!("a causal single-mode Zapformer (dual_mode false, causal true) is not supported");
            }
            vec![(-1, (-1, -1))]
        };
        let embed_dim = match e.get("embed_dim") {
            Some(v) if !v.is_null() => v.as_u64().context("encoder.embed_dim")? as usize,
            _ => dims[0],
        };
        let cfg = Self {
            in_channels: get("in_channels", 64.into()).as_u64().context("encoder.in_channels")? as usize,
            frontend_channels: [fc[0], fc[1], fc[2]],
            causal_frontend: get("causal_frontend", false.into()).as_bool().unwrap_or(false),
            downsampling: ds,
            dims,
            layers,
            heads,
            qdims,
            vdims,
            ff_multiple,
            kernels,
            embed_dim,
            max_seq_len: get("max_seq_len", 10000.into()).as_u64().unwrap_or(10000) as usize,
            act,
            context_modes,
        };
        for (i, &q) in cfg.qdims.iter().enumerate() {
            ensure!(q % 2 == 0 && q > 0, "stack {i}: query head dim {q} must be even");
        }
        ensure!(cfg.in_channels >= 7, "encoder.in_channels {} is too small", cfg.in_channels);
        Ok(cfg)
    }

    /// The frequency bins left after the frontend's two strided convolutions.
    pub fn frontend_bins(&self) -> usize {
        ((self.in_channels - 1) / 2 - 1) / 2
    }

    /// The output width (the frontend's: every stack returns to it).
    pub fn d_model(&self) -> usize {
        self.embed_dim
    }

    /// The width of each layer, in order (the reference's `layer_dims`).
    pub fn layer_dims(&self) -> Vec<usize> {
        self.dims
            .iter()
            .zip(&self.layers)
            .flat_map(|(&d, &n)| std::iter::repeat_n(d, n))
            .collect()
    }

    /// Feature frames per encoder frame.
    pub fn subsampling(&self) -> usize {
        4
    }

    /// The attention window of a chunk size (the reference's `_context_window`).
    fn window(&self, chunk: i64, left_context: usize) -> (i64, i64) {
        self.context_modes
            .iter()
            .find(|(c, _)| *c == chunk)
            .map(|&(_, w)| w)
            .unwrap_or((left_context as i64, 0))
    }

    /// The chunk sizes (frames, > 0) the checkpoint was trained with.
    pub fn chunk_sizes(&self) -> Vec<usize> {
        self.context_modes
            .iter()
            .filter(|(c, _)| *c > 0)
            .map(|(c, _)| *c as usize)
            .collect()
    }
}

/// A linear layer in float32, its matrix `[n_out, n_in]`.
pub(crate) struct Linear {
    pub(crate) w: Vec<f32>,
    pub(crate) b: Option<Vec<f32>>,
    pub(crate) n_out: usize,
    pub(crate) n_in: usize,
}

impl Linear {
    pub(crate) fn load(files: &Weights, p: &str, n_out: usize, n_in: usize, bias: bool) -> Result<Self> {
        Ok(Self {
            w: tensor(files, &format!("{p}.weight"), n_out * n_in)?,
            b: if bias {
                Some(tensor(files, &format!("{p}.bias"), n_out)?)
            } else {
                None
            },
            n_out,
            n_in,
        })
    }
    pub(crate) fn forward(&self, x: &[f32], t: usize) -> Vec<f32> {
        debug_assert_eq!(x.len(), t * self.n_in);
        let mut y = matmul(&self.w, self.n_out, self.n_in, x, t);
        if let Some(b) = &self.b {
            let n = self.n_out;
            for_chunks(&mut y, n * 16, t > 64, |_, r| {
                for row in r.chunks_mut(n) {
                    for (v, &bb) in row.iter_mut().zip(b) {
                        *v += bb;
                    }
                }
            });
        }
        y
    }
}

/// A float32 copy of tensor `name` of `n` values (float16 and bfloat16 checkpoints widened).
pub(crate) fn tensor(files: &Weights, name: &str, n: usize) -> Result<Vec<f32>> {
    let shape = files.shape(name)?;
    let have: usize = shape.iter().product();
    ensure!(have == n, "tensor {name} has shape {shape:?}, expected {n} values");
    files.f32(name)
}

/// RMSNorm with a weight and eps 1e-6 (the reference's `RMSNormTorch`), over rows of `n`.
fn rms_rows(x: &[f32], n: usize, w: &[f32]) -> Vec<f32> {
    let mut y = x.to_vec();
    rms_rows_inplace(&mut y, n, w);
    y
}

fn rms_rows_inplace(x: &mut [f32], n: usize, w: &[f32]) {
    for_chunks(x, n * 8, x.len() > n * 64, |_, r| {
        for row in r.chunks_mut(n) {
            let ms = row.iter().map(|v| v * v).sum::<f32>() / n as f32;
            let inv = 1.0 / (ms + 1e-6).sqrt();
            for (v, &wi) in row.iter_mut().zip(w) {
                *v = *v * inv * wi;
            }
        }
    });
}

/// Zeroes the rows from `valid` on.
fn mask_rows(x: &mut [f32], width: usize, valid: usize) {
    let start = (valid * width).min(x.len());
    x[start..].fill(0.0);
}

// ---- frontend ---------------------------------------------------------------------------------

/// A 2-D convolution `[c_out, c_in / groups, kt, kf]` over channels-last maps `[t][f][c]`.
struct Conv2d {
    /// groups 1: `[c_out][kt][kf][c_in]` (im2col order); depthwise: `[c][kt][kf]`.
    w: Vec<f32>,
    b: Vec<f32>,
    c_in: usize,
    c_out: usize,
    k: usize,
    depthwise: bool,
}

impl Conv2d {
    fn load(files: &Weights, p: &str, c_in: usize, c_out: usize, k: usize, depthwise: bool) -> Result<Self> {
        let per = if depthwise { 1 } else { c_in };
        let raw = tensor(files, &format!("{p}.weight"), c_out * per * k * k)?;
        let w = if depthwise {
            raw
        } else {
            let mut w = vec![0f32; raw.len()];
            for o in 0..c_out {
                for c in 0..c_in {
                    for kt in 0..k {
                        for kf in 0..k {
                            w[((o * k + kt) * k + kf) * c_in + c] = raw[((o * c_in + c) * k + kt) * k + kf];
                        }
                    }
                }
            }
            w
        };
        Ok(Self {
            w,
            b: tensor(files, &format!("{p}.bias"), c_out)?,
            c_in,
            c_out,
            k,
            depthwise,
        })
    }

    /// Convolves `x` (`[t][f][c_in]`) with zero padding `(top, bottom)` in time and `(pf, pf)` in
    /// frequency, at stride `stride` on both axes: `([t'][f'][c_out], t', f')`.
    fn forward(&self, x: &[f32], t: usize, f: usize, pad_t: (usize, usize), pf: usize, stride: usize) -> (Vec<f32>, usize, usize) {
        let k = self.k;
        let tp = t + pad_t.0 + pad_t.1;
        let fp = f + 2 * pf;
        if tp < k || fp < k {
            return (Vec::new(), 0, 0);
        }
        let to = (tp - k) / stride + 1;
        let fo = (fp - k) / stride + 1;
        let ci = self.c_in;
        let at = |ti: usize, fi: usize| -> Option<usize> {
            let (ti, fi) = (ti as isize - pad_t.0 as isize, fi as isize - pf as isize);
            (ti >= 0 && (ti as usize) < t && fi >= 0 && (fi as usize) < f).then(|| (ti as usize * f + fi as usize) * ci)
        };
        if self.depthwise {
            let c = self.c_out;
            let mut y = vec![0f32; to * fo * c];
            for_chunks(&mut y, fo * c, to > 1, |ot, row| {
                for of in 0..fo {
                    let o = &mut row[of * c..(of + 1) * c];
                    o.copy_from_slice(&self.b);
                    for kt in 0..k {
                        for kf in 0..k {
                            if let Some(base) = at(ot * stride + kt, of * stride + kf) {
                                let xr = &x[base..base + c];
                                for (ch, (ov, &xv)) in o.iter_mut().zip(xr).enumerate() {
                                    *ov += self.w[(ch * k + kt) * k + kf] * xv;
                                }
                            }
                        }
                    }
                }
            });
            return (y, to, fo);
        }
        // im2col then one GEMM.
        let cols = k * k * ci;
        let mut patches = vec![0f32; to * fo * cols];
        for_chunks(&mut patches, fo * cols, to > 1, |ot, row| {
            for of in 0..fo {
                let pr = &mut row[of * cols..(of + 1) * cols];
                for kt in 0..k {
                    for kf in 0..k {
                        if let Some(base) = at(ot * stride + kt, of * stride + kf) {
                            pr[(kt * k + kf) * ci..(kt * k + kf + 1) * ci].copy_from_slice(&x[base..base + ci]);
                        }
                    }
                }
            }
        });
        let mut y = matmul(&self.w, self.c_out, cols, &patches, to * fo);
        let c = self.c_out;
        let big = y.len() > c * 256;
        for_chunks(&mut y, c * 64, big, |_, r| {
            for px in r.chunks_mut(c) {
                for (v, &b) in px.iter_mut().zip(&self.b) {
                    *v += b;
                }
            }
        });
        (y, to, fo)
    }
}

/// Zeroes the time rows from `valid` on of a `[t][f][c]` map.
fn mask_time(x: &mut [f32], f: usize, c: usize, valid: usize) {
    mask_rows(x, f * c, valid);
}

struct ConvNeXt {
    dw: Conv2d,
    pw1: Linear,
    pw2: Linear,
    causal: bool,
}

struct Frontend {
    convs: [Conv2d; 3],
    convnext: ConvNeXt,
    out: Linear,
    causal: bool,
    act: Act,
    /// The ConvNeXt block's (`SwishL` where the rest is `SwishR`).
    act_l: Act,
    mels: usize,
}

/// The frontend's stream caches: the last input rows of each convolution and of the ConvNeXt
/// block (the reference's `EncoderStreamState.frontend`).
#[derive(Clone, Default)]
struct FrontendCache {
    rows: Vec<Vec<f32>>,
}

impl Frontend {
    fn load(files: &Weights, p: &str, c: &ZapformerConfig) -> Result<Self> {
        let [c1, c2, c3] = c.frontend_channels;
        let k_next = if c.causal_frontend { 3 } else { 7 };
        Ok(Self {
            convs: [
                Conv2d::load(files, &format!("{p}conv1"), 1, c1, 3, false)?,
                Conv2d::load(files, &format!("{p}conv2"), c1, c2, 3, false)?,
                Conv2d::load(files, &format!("{p}conv3"), c2, c3, 3, false)?,
            ],
            convnext: ConvNeXt {
                dw: Conv2d::load(files, &format!("{p}convnext.depthwise_conv"), c3, c3, k_next, true)?,
                pw1: Linear::load(files, &format!("{p}convnext.pointwise_conv1"), 3 * c3, c3, true)?,
                pw2: Linear::load(files, &format!("{p}convnext.pointwise_conv2"), c3, 3 * c3, true)?,
                causal: c.causal_frontend,
            },
            out: Linear::load(files, &format!("{p}out"), c.embed_dim, c3 * c.frontend_bins(), true)?,
            causal: c.causal_frontend,
            act: c.act,
            act_l: if c.act == Act::Silu { Act::Silu } else { Act::SwishL },
            mels: c.in_channels,
        })
    }

    /// The ConvNeXt block's pointwise part added to `x` (`[t][f][c]`), given its depthwise
    /// output `y`.
    fn convnext_tail(&self, x: &mut [f32], y: &[f32], pixels: usize) {
        let cn = &self.convnext;
        let mut h = cn.pw1.forward(y, pixels);
        self.act_l.rows(&mut h, cn.pw1.n_out);
        let z = cn.pw2.forward(&h, pixels);
        for (a, b) in x.iter_mut().zip(&z) {
            *a += b;
        }
    }

    /// The output projection of the final map `[t][f][c]`: `[t, d]`, rows from `valid` zeroed.
    fn project(&self, x: &[f32], t: usize, f: usize, valid: usize) -> Vec<f32> {
        let c = self.convnext.dw.c_out;
        // The reference flattens (channel, frequency).
        let mut flat = vec![0f32; t * c * f];
        for_chunks(&mut flat, c * f, t > 1, |ti, r| {
            for fi in 0..f {
                for ci in 0..c {
                    r[ci * f + fi] = x[(ti * f + fi) * c + ci];
                }
            }
        });
        let mut y = self.out.forward(&flat, t);
        mask_rows(&mut y, self.out.n_out, valid);
        y
    }

    /// Whole-utterance frontend of features `[frames, mels]` of which `len` are valid: `[t, d]`
    /// and the valid frames.
    fn forward(&self, feats: &[f32], frames: usize, len: usize) -> (Vec<f32>, usize, usize) {
        let mut x = feats[..frames * self.mels].to_vec();
        mask_rows(&mut x, self.mels, len);
        let (mut t, mut f, mut len) = (frames, self.mels, len);
        for (i, conv) in self.convs.iter().enumerate() {
            let (pad_t, pf, stride) = match (i, self.causal) {
                (0, true) => ((2, 0), 1, 1),
                (0, false) => ((1, 1), 1, 1),
                _ => ((1, 1), 0, 2),
            };
            let (mut y, to, fo) = conv.forward(&x, t, f, pad_t, pf, stride);
            self.act.rows(&mut y, conv.c_out);
            if i > 0 {
                len = len.div_ceil(2);
            }
            mask_time(&mut y, fo, conv.c_out, len);
            (x, t, f) = (y, to, fo);
        }
        let cn = &self.convnext;
        let (pad_t, pf) = if cn.causal { ((2, 0), 1) } else { ((3, 3), 3) };
        let (y, _, _) = cn.dw.forward(&x, t, f, pad_t, pf, 1);
        self.convnext_tail(&mut x, &y, t * f);
        (self.project(&x, t, f, len), t, len)
    }

    /// One stream step of the frontend on features `[frames, mels]` (`len` valid), continuing
    /// `cache`: `[frames / 4, d]` and the valid frames.
    fn forward_stream(&self, feats: &[f32], frames: usize, len: usize, cache: &mut FrontendCache) -> (Vec<f32>, usize, usize) {
        let mut x = feats[..frames * self.mels].to_vec();
        mask_rows(&mut x, self.mels, len);
        let (mut t, mut f, mut len) = (frames, self.mels, len);
        let first = cache.rows.is_empty();
        let mut caches = Vec::with_capacity(4);
        let join = |past: Option<&Vec<f32>>, x: &[f32], context: usize, row: usize| -> Vec<f32> {
            let mut j = match past {
                Some(p) => p.clone(),
                None => vec![0f32; context * row],
            };
            j.extend_from_slice(x);
            j
        };
        // The `context` rows of `joined` that end at valid row `len` (the reference's `_tail`).
        let tail = |joined: &[f32], len: usize, context: usize, row: usize| joined[len * row..(len + context) * row].to_vec();
        for (i, conv) in self.convs.iter().enumerate() {
            let context = if i == 0 { 2 } else { 1 };
            let row = f * conv.c_in;
            let joined = join(if first { None } else { Some(&cache.rows[i]) }, &x, context, row);
            caches.push(tail(&joined, len, context, row));
            let (pf, stride) = if i == 0 { (1, 1) } else { (0, 2) };
            let (mut y, to, fo) = conv.forward(&joined, t + context, f, (0, 0), pf, stride);
            self.act.rows(&mut y, conv.c_out);
            if i > 0 {
                len = len.div_ceil(2);
            }
            mask_time(&mut y, fo, conv.c_out, len);
            (x, t, f) = (y, to, fo);
        }
        let cn = &self.convnext;
        let row = f * cn.dw.c_out;
        let joined = join(if first { None } else { Some(&cache.rows[3]) }, &x, 2, row);
        caches.push(tail(&joined, len, 2, row));
        let (y, _, _) = cn.dw.forward(&joined, t + 2, f, (0, 0), 1, 1);
        self.convnext_tail(&mut x, &y, t * f);
        cache.rows = caches;
        (self.project(&x, t, f, len), t, len)
    }
}

// ---- layers -----------------------------------------------------------------------------------

struct FeedForward {
    inp: Linear,
    out: Linear,
}

impl FeedForward {
    fn forward(&self, x: &[f32], t: usize, act: Act) -> Vec<f32> {
        let mut h = self.inp.forward(x, t);
        act.rows(&mut h, self.inp.n_out);
        self.out.forward(&h, t)
    }
}

/// Which keys each query sees.
enum Keys<'a> {
    /// Every query sees the first `n` keys (full context; padding is at the end).
    Prefix(usize),
    /// `[queries, keys]`, true where visible.
    Mask(&'a [bool]),
}

struct Attention {
    in_norm: Vec<f32>,
    qk: Linear,
    vg: Linear,
    out: Linear,
    heads: usize,
    qdim: usize,
    vdim: usize,
}

/// Rotates the pairs `(2j, 2j + 1)` of every head of row `x` (the reference's `apply_rope`).
fn rope_row(x: &mut [f32], heads: usize, qdim: usize, cos: &[f32], sin: &[f32]) {
    let half = qdim / 2;
    for h in 0..heads {
        let v = &mut x[h * qdim..(h + 1) * qdim];
        for j in 0..half {
            let (x0, x1) = (v[2 * j], v[2 * j + 1]);
            v[2 * j] = x0 * cos[j] - x1 * sin[j];
            v[2 * j + 1] = x0 * sin[j] + x1 * cos[j];
        }
    }
}

impl Attention {
    /// Attention of the queries `offset..n` of `x_qk` over the keys and values of all `n` rows
    /// (`x_qk` for the queries and keys, `x_vg` for the values and gates), the rows' rotary
    /// tables in `rope` (row `i` at position `i`): `[n - offset, d]`.
    fn forward(&self, x_qk: &[f32], x_vg: &[f32], n: usize, offset: usize, rope: (&[f32], &[f32]), keys: Keys) -> Vec<f32> {
        let d = self.in_norm.len();
        let (h, qd, vd) = (self.heads, self.qdim, self.vdim);
        let half = qd / 2;
        let tq = n - offset;
        let normed = rms_rows(x_qk, d, &self.in_norm);
        let qk = self.qk.forward(&normed, n);
        let hq = h * qd;
        let mut q = vec![0f32; tq * hq];
        let mut k = vec![0f32; n * hq];
        for_chunks(&mut k, hq, n > 32, |i, r| {
            r.copy_from_slice(&qk[i * 2 * hq + hq..(i + 1) * 2 * hq]);
            let p = i;
            rope_row(r, h, qd, &rope.0[p * half..(p + 1) * half], &rope.1[p * half..(p + 1) * half]);
        });
        for_chunks(&mut q, hq, tq > 32, |i, r| {
            let i = i + offset;
            r.copy_from_slice(&qk[i * 2 * hq..i * 2 * hq + hq]);
            let p = i;
            rope_row(r, h, qd, &rope.0[p * half..(p + 1) * half], &rope.1[p * half..(p + 1) * half]);
        });
        let vg = self.vg.forward(x_vg, n);
        let hv = h * vd;
        let mut v = vec![0f32; n * hv];
        for_chunks(&mut v, hv, n > 32, |i, r| {
            let row = &vg[i * 3 * hv..(i + 1) * 3 * hv];
            for (j, o) in r.iter_mut().enumerate() {
                *o = row[j] * sigmoid(row[hv + j]);
            }
        });
        let mut att = match keys {
            Keys::Prefix(nk) if qd == vd && nk == n => crate::sd::ops::attention_fast(&q, &k, &v, tq, nk, h, qd),
            Keys::Prefix(nk) if qd == vd => crate::sd::ops::attention_fast(&q, &k[..nk * hq], &v[..nk * hv], tq, nk, h, qd),
            Keys::Prefix(nk) => {
                let m: Vec<bool> = (0..tq * n).map(|i| i % n < nk).collect();
                self.masked(&q, &k, &v, tq, n, &m)
            }
            Keys::Mask(m) => self.masked(&q, &k, &v, tq, n, m),
        };
        for_chunks(&mut att, hv, tq > 32, |i, r| {
            let g = &vg[(i + offset) * 3 * hv + 2 * hv..(i + offset + 1) * 3 * hv];
            for (o, &gv) in r.iter_mut().zip(g) {
                *o *= sigmoid(gv);
            }
        });
        self.out.forward(&att, tq)
    }

    /// Masked attention (PyTorch's SDPA with a boolean mask: a query that sees no key gets the
    /// uniform average of every value, as the reference's zeroed query does).
    fn masked(&self, q: &[f32], k: &[f32], v: &[f32], tq: usize, tk: usize, mask: &[bool]) -> Vec<f32> {
        let (h, qd, vd) = (self.heads, self.qdim, self.vdim);
        let (hq, hv) = (h * qd, h * vd);
        let scale = 1.0 / (qd as f32).sqrt();
        let mut out = vec![0f32; tq * hv];
        for_chunks(&mut out, hv, tq > 4, |i, r| {
            let m = &mask[i * tk..(i + 1) * tk];
            let any = m.iter().any(|&b| b);
            let mut s = vec![0f32; tk];
            for hh in 0..h {
                let qi = &q[i * hq + hh * qd..i * hq + (hh + 1) * qd];
                let mut mx = f32::NEG_INFINITY;
                for j in 0..tk {
                    if !any || m[j] {
                        s[j] = if any {
                            dot(qi, &k[j * hq + hh * qd..j * hq + (hh + 1) * qd]) * scale
                        } else {
                            0.0
                        };
                        mx = mx.max(s[j]);
                    }
                }
                let mut sum = 0f32;
                for j in 0..tk {
                    if !any || m[j] {
                        s[j] = (s[j] - mx).exp();
                        sum += s[j];
                    }
                }
                let o = &mut r[hh * vd..(hh + 1) * vd];
                for j in 0..tk {
                    if !any || m[j] {
                        axpy(o, s[j] / sum, &v[j * hv + hh * vd..j * hv + (hh + 1) * vd]);
                    }
                }
            }
        });
        out
    }
}

struct ConvModule {
    inp: Linear,
    /// `[d, kernel]`.
    dw: Vec<f32>,
    dw_b: Vec<f32>,
    mean_w: Vec<f32>,
    out: Linear,
    kernel: usize,
}

/// A convolution module's stream caches.
#[derive(Clone, Default)]
struct ConvCache {
    /// The last frames of the module's (masked) input, `[n, d]`.
    mean: Vec<f32>,
    /// The last `kernel / 2` frames, `[radius, d]`.
    conv: Vec<f32>,
}

impl ConvModule {
    /// The module's input projection: the masked values `[t, d]` and the gates.
    fn split(&self, x: &[f32], t: usize, valid: &[bool]) -> (Vec<f32>, Vec<f32>) {
        let d = self.dw_b.len();
        let both = self.inp.forward(x, t);
        let mut a = vec![0f32; t * d];
        let mut g = vec![0f32; t * d];
        for i in 0..t {
            if valid[i] {
                a[i * d..(i + 1) * d].copy_from_slice(&both[i * 2 * d..i * 2 * d + d]);
            }
            g[i * d..(i + 1) * d].copy_from_slice(&both[i * 2 * d + d..(i + 1) * 2 * d]);
        }
        (a, g)
    }

    /// `out_proj(act((conv + mean) * sigmoid(gate)))`.
    fn finish(&self, mut y: Vec<f32>, mean: &[f32], per_row_mean: bool, g: &[f32], act: Act) -> Vec<f32> {
        let d = self.dw_b.len();
        let t = y.len() / d;
        for_chunks(&mut y, d, t > 32, |i, r| {
            let m = if per_row_mean { &mean[i * d..(i + 1) * d] } else { mean };
            for (c, v) in r.iter_mut().enumerate() {
                *v = act.apply((*v + m[c]) * sigmoid(g[i * d + c]));
            }
        });
        self.out.forward(&y, t)
    }

    /// Full context: every valid frame (the first `valid`) in the mean, a symmetric depthwise
    /// convolution.
    fn forward_full(&self, x: &[f32], t: usize, valid: usize, act: Act) -> Vec<f32> {
        let d = self.dw_b.len();
        let vm: Vec<bool> = (0..t).map(|i| i < valid).collect();
        let (a, g) = self.split(x, t, &vm);
        let mut mean = vec![0f32; d];
        for row in a.chunks(d).take(valid) {
            for (m, &v) in mean.iter_mut().zip(row) {
                *m += v;
            }
        }
        let inv = valid.max(1) as f32;
        for (m, &w) in mean.iter_mut().zip(&self.mean_w) {
            *m = *m / inv * w;
        }
        let (k, ctx) = (self.kernel, (self.kernel - 1) / 2);
        let mut y = vec![0f32; t * d];
        for_chunks(&mut y, d, t > 32, |i, r| {
            r.copy_from_slice(&self.dw_b);
            for j in 0..k {
                let s = i as isize + j as isize - ctx as isize;
                if s < 0 || s as usize >= t {
                    continue;
                }
                let xr = &a[s as usize * d..(s as usize + 1) * d];
                for (c, (o, &xv)) in r.iter_mut().zip(xr).enumerate() {
                    *o += self.dw[c * k + j] * xv;
                }
            }
        });
        self.finish(y, &mean, false, &g, act)
    }

    /// A stream step (the reference's cached branch with `_streaming_convolution`): `context`
    /// is the attention's `[t, n_past + t]` visibility, `cache_len` the frames kept, `chunk` the
    /// chunk size and `position` the first frame's index, both in this stack's frames.
    #[allow(clippy::too_many_arguments)]
    fn forward_stream(
        &self,
        x: &[f32],
        t: usize,
        valid: &[bool],
        context: &[bool],
        cache: &mut ConvCache,
        cache_len: usize,
        chunk: usize,
        position: usize,
        act: Act,
    ) -> Vec<f32> {
        let d = self.dw_b.len();
        let (a, g) = self.split(x, t, valid);
        let mut history = std::mem::take(&mut cache.mean);
        history.extend_from_slice(&a);
        let nk = history.len() / d;
        let mut mean = vec![0f32; t * d];
        for_chunks(&mut mean, d, t > 4, |i, r| {
            let m = &context[i * nk..(i + 1) * nk];
            let mut n = 0usize;
            for (j, &on) in m.iter().enumerate() {
                if on {
                    n += 1;
                    for (o, &v) in r.iter_mut().zip(&history[j * d..(j + 1) * d]) {
                        *o += v;
                    }
                }
            }
            let inv = n.max(1) as f32;
            for (o, &w) in r.iter_mut().zip(&self.mean_w) {
                *o = *o / inv * w;
            }
        });
        let keep = cache_len.min(nk);
        cache.mean = history[(nk - keep) * d..].to_vec();
        let (k, radius) = (self.kernel, self.kernel / 2);
        let mut joined = if cache.conv.is_empty() {
            vec![0f32; radius * d]
        } else {
            std::mem::take(&mut cache.conv)
        };
        joined.extend_from_slice(&a);
        cache.conv = joined[joined.len() - radius * d..].to_vec();
        let mut y = vec![0f32; t * d];
        for_chunks(&mut y, d, t > 32, |i, r| {
            r.copy_from_slice(&self.dw_b);
            // Past and present: joined rows i..=i + radius against taps 0..=radius.
            for j in 0..=radius {
                let xr = &joined[(i + j) * d..(i + j + 1) * d];
                for (c, (o, &xv)) in r.iter_mut().zip(xr).enumerate() {
                    *o += xv * self.dw[c * k + j];
                }
            }
            // Future taps within the chunk.
            let phase = (position + i) % chunk;
            for j in 1..=radius {
                if phase + j >= chunk || i + j >= t {
                    continue;
                }
                let xr = &a[(i + j) * d..(i + j + 1) * d];
                for (c, (o, &xv)) in r.iter_mut().zip(xr).enumerate() {
                    *o += xv * self.dw[c * k + radius + j];
                }
            }
        });
        self.finish(y, &mean, true, &g, act)
    }
}

struct Layer {
    ff1: FeedForward,
    ff2: Option<FeedForward>,
    attn: Attention,
    conv: Option<ConvModule>,
    norm: Vec<f32>,
}

/// A layer's stream caches (the reference's `ZapformerLayerStreamState`).
#[derive(Clone, Default)]
struct LayerCache {
    /// The last frames of the layer's input (queries and keys), `[n, d]`.
    query: Vec<f32>,
    /// The last frames after the first feed-forward (values), `[n, d]`.
    value: Vec<f32>,
    conv: ConvCache,
}

fn add(a: &mut [f32], b: &[f32]) {
    for (x, y) in a.iter_mut().zip(b) {
        *x += y;
    }
}

impl Layer {
    /// `norm(residual + 0.25 (x - residual))`.
    fn blend(&self, residual: &[f32], mut x: Vec<f32>) -> Vec<f32> {
        for (v, &r) in x.iter_mut().zip(residual) {
            *v = r + 0.25 * (*v - r);
        }
        rms_rows_inplace(&mut x, self.norm.len(), &self.norm);
        x
    }

    fn forward_full(&self, x: &[f32], t: usize, valid: usize, rope: (&[f32], &[f32]), act: Act) -> Vec<f32> {
        let mut y = x.to_vec();
        add(&mut y, &self.ff1.forward(x, t, act));
        let a = self.attn.forward(x, &y, t, 0, rope, Keys::Prefix(valid));
        add(&mut y, &a);
        if let Some(c) = &self.conv {
            let o = c.forward_full(&y, t, valid, act);
            add(&mut y, &o);
        }
        if let Some(f) = &self.ff2 {
            let o = f.forward(&y, t, act);
            add(&mut y, &o);
        }
        self.blend(x, y)
    }
}

struct Stack {
    /// `[dim, input]` scaled by `input^-1/2 / 0.3`.
    proj: Vec<f32>,
    /// Its transpose.
    proj_t: Vec<f32>,
    residual_scales: Vec<f32>,
    input_scale: f32,
    layers: Vec<Layer>,
    dim: usize,
    input: usize,
    ds: usize,
    qdim: usize,
}

/// The encoder's stream state (the reference's `EncoderStreamState`): the features not yet
/// encoded, the next frame's index and the caches.
#[derive(Clone)]
pub struct ZapformerState {
    pending: Vec<f32>,
    /// Encoder frames emitted so far.
    position: usize,
    chunk: usize,
    left_context: usize,
    frontend: FrontendCache,
    layers: Vec<LayerCache>,
}

impl ZapformerState {
    /// The chunk size in encoder frames.
    pub fn chunk(&self) -> usize {
        self.chunk
    }
    /// Encoder frames emitted so far.
    pub fn position(&self) -> usize {
        self.position
    }
}

/// A Zapformer encoder (frontend, stacks, output norm) with its optional per-layer language
/// FiLM.
pub struct Zapformer {
    cfg: ZapformerConfig,
    frontend: Frontend,
    stacks: Vec<Stack>,
    out_scale: f32,
    out_eps: f32,
    /// Per query head dim: the checkpoint's rotary tables `[max_seq_len, qdim / 2]`.
    rope: Vec<(usize, Vec<f32>, Vec<f32>)>,
    film: Option<Film>,
}

fn scalar(files: &Weights, name: &str) -> Result<f32> {
    Ok(tensor(files, name, 1)?[0])
}

/// The rotary table the reference computes (`RoPETable`), for checkpoints without theirs.
/// The rotary tables of a checkpoint that does not store them (the GGUF conversions), as every
/// released checkpoint stores them: the reference's `RoPETable` (float32 `inv_freq = 1 /
/// 10000^(2i/dim)` and angles `t * inv_freq`, the sines and cosines of PyTorch's float32 kernels)
/// rounded to float16. Here each value is the correctly rounded float32 sine or cosine of the
/// same float32 angle, rounded to float16, which is the stored value everywhere but where
/// PyTorch's kernel rounds the other way: those few values ([`ROPE_FIXES`]) are taken as stored.
/// For the released widths (32 and 64) the tables equal the stored ones, all 10000 positions.
fn rope_table(dim: usize, len: usize) -> (Vec<f32>, Vec<f32>) {
    let half = dim / 2;
    let inv: Vec<f32> = (0..half)
        .map(|i| 1.0 / (10000f64.powf(((2 * i) as f32 / dim as f32) as f64) as f32))
        .collect();
    let r16 = |v: f64| half::f16::from_f32(v as f32).to_f32();
    let mut cos = vec![0f32; len * half];
    let mut sin = vec![0f32; len * half];
    for t in 0..len {
        for j in 0..half {
            let a = (t as f32 * inv[j]) as f64;
            cos[t * half + j] = r16(a.cos());
            sin[t * half + j] = r16(a.sin());
        }
    }
    for &(d, t, j, is_sin, bits) in ROPE_FIXES {
        if d == dim && t < len {
            let v = half::f16::from_bits(bits).to_f32();
            if is_sin {
                sin[t * half + j] = v;
            } else {
                cos[t * half + j] = v;
            }
        }
    }
    (cos, sin)
}

/// The values of the released rotary tables (width, position, pair, sine, float16 bits) where
/// PyTorch's float32 sine or cosine is not the correctly rounded one after float16 rounding
/// (found against `ai-sage/GigaAM-v4` and `ai-sage/GigaAM-Multilingual-v2`, whose stacks all
/// store the same table).
const ROPE_FIXES: &[(usize, usize, usize, bool, u16)] = &[
    (32, 5621, 5, false, 0xb5ab),
    (32, 7462, 8, false, 0x39b2),
    (32, 825, 1, true, 0xbad5),
    (32, 942, 1, true, 0x3b78),
    (64, 971, 11, false, 0xbbf4),
    (64, 5621, 10, false, 0xb5ab),
    (64, 7462, 16, false, 0x39b2),
    (64, 9593, 17, false, 0xbb99),
    (64, 9710, 19, false, 0xbbf4),
    (64, 825, 2, true, 0xbad5),
    (64, 942, 2, true, 0x3b78),
];

impl Zapformer {
    /// The encoder under `p` (`model.encoder.` in the HF checkpoints).
    pub fn load(files: &Weights, p: &str, cfg: &ZapformerConfig) -> Result<Self> {
        let c = cfg;
        let frontend = Frontend::load(files, &format!("{p}encoder_embed."), c)?;
        let mut stacks = Vec::new();
        for (s, &ds) in c.downsampling.iter().enumerate() {
            let sp = format!("{p}encoder.encoders.{s}.");
            let (dim, input) = (c.dims[s], ds * c.embed_dim);
            let scale = (input as f32).powf(-0.5) / 0.3;
            // (A conversion that stores the projection scaled: `proj.weight_scaled`, see
            // `super::gguf`.)
            let scaled = format!("{sp}proj.weight_scaled");
            let proj: Vec<f32> = if files.has(&scaled) {
                tensor(files, &scaled, dim * input)?
            } else {
                tensor(files, &format!("{sp}proj.weight"), dim * input)?
                    .iter()
                    .map(|v| v * scale)
                    .collect()
            };
            let mut proj_t = vec![0f32; dim * input];
            for o in 0..dim {
                for i in 0..input {
                    proj_t[i * dim + o] = proj[o * input + i];
                }
            }
            let (h, qd, vd, k) = (c.heads[s], c.qdims[s], c.vdims[s], c.kernels[s]);
            let inter = dim * c.ff_multiple[s];
            let mut layers = Vec::new();
            for l in 0..c.layers[s] {
                let lp = format!("{sp}layers.{l}.");
                let ff = |n: &str| -> Result<FeedForward> {
                    Ok(FeedForward {
                        inp: Linear::load(files, &format!("{lp}{n}.in_proj"), inter, dim, true)?,
                        out: Linear::load(files, &format!("{lp}{n}.out_proj"), dim, inter, true)?,
                    })
                };
                let conv = if k > 0 {
                    let cp = format!("{lp}conv_module.");
                    Some(ConvModule {
                        inp: Linear::load(files, &format!("{cp}in_proj"), 2 * dim, dim, true)?,
                        dw: tensor(files, &format!("{cp}depthwise_conv.weight"), dim * k)?,
                        dw_b: tensor(files, &format!("{cp}depthwise_conv.bias"), dim)?,
                        mean_w: tensor(files, &format!("{cp}weighted_mean.weights"), dim)?,
                        out: Linear::load(files, &format!("{cp}out_proj"), dim, dim, true)?,
                        kernel: k,
                    })
                } else {
                    None
                };
                let ap = format!("{lp}self_attn.");
                layers.push(Layer {
                    ff1: ff("feed_forward1")?,
                    ff2: if k > 0 { Some(ff("feed_forward2")?) } else { None },
                    attn: Attention {
                        in_norm: tensor(files, &format!("{ap}in_norm.weight"), dim)?,
                        qk: Linear::load(files, &format!("{ap}qk_in_proj"), 2 * h * qd, dim, true)?,
                        vg: Linear::load(files, &format!("{ap}vg_in_proj"), 3 * h * vd, dim, true)?,
                        out: Linear::load(files, &format!("{ap}out_proj"), dim, h * vd, true)?,
                        heads: h,
                        qdim: qd,
                        vdim: vd,
                    },
                    conv,
                    norm: tensor(files, &format!("{lp}norm.weight"), dim)?,
                });
            }
            let n = c.layers[s];
            stacks.push(Stack {
                proj,
                proj_t,
                residual_scales: tensor(files, &format!("{sp}residual_scales"), n + 1)?,
                input_scale: scalar(files, &format!("{sp}input_scale"))?,
                layers,
                dim,
                input,
                ds,
                qdim: qd,
            });
        }
        let mut rope = Vec::new();
        let mut qs = c.qdims.clone();
        qs.sort_unstable();
        qs.dedup();
        for q in qs {
            let name = |w: &str| format!("{p}encoder.rope_bank.tables.ed{q}_S{}_b10000.{w}", c.max_seq_len);
            let half = q / 2;
            let (cos, sin) = if files.has(&name("cos")) {
                (
                    tensor(files, &name("cos"), c.max_seq_len * half)?,
                    tensor(files, &name("sin"), c.max_seq_len * half)?,
                )
            } else {
                rope_table(q, c.max_seq_len)
            };
            rope.push((q, cos, sin));
        }
        Ok(Self {
            frontend,
            stacks,
            out_scale: scalar(files, &format!("{p}encoder.out_norm.scale"))?,
            out_eps: scalar(files, &format!("{p}encoder.out_norm.eps"))?,
            rope,
            film: None,
            cfg: c.clone(),
        })
    }

    /// Attaches the language FiLM (the reference's `encoder.language_film`).
    pub fn set_film(&mut self, film: Option<Film>) {
        self.film = film;
    }

    pub fn config(&self) -> &ZapformerConfig {
        &self.cfg
    }

    fn rope_for(&self, qdim: usize) -> (&[f32], &[f32]) {
        let (_, c, s) = self.rope.iter().find(|(q, _, _)| *q == qdim).expect("a table per head dim");
        (c, s)
    }

    /// The reference's `RmsNorm` (learned scale and eps) over the rows of `x`.
    fn out_norm(&self, x: &mut [f32]) {
        let d = self.cfg.embed_dim;
        let (scale, eps2) = (self.out_scale, self.out_eps * self.out_eps);
        for_chunks(x, d * 8, x.len() > d * 64, |_, r| {
            for row in r.chunks_mut(d) {
                let ms = row.iter().map(|v| v * v).sum::<f32>() / d as f32 + eps2;
                let f = scale / ms.sqrt();
                for v in row {
                    *v *= f;
                }
            }
        });
    }

    fn film(&self, x: &mut [f32], layer: usize, lang: Option<&LanguageConditioning>) {
        if let (Some(film), Some(l)) = (&self.film, lang) {
            film.apply(x, layer, &l.embedding);
        }
    }

    /// Whole-utterance, full-context encoding of features `[frames, mels]` (row-major, the
    /// first `valid` frames the audio's): `[t, d]` for the `t = ceil(frames / 4)` encoder
    /// frames, and the valid ones (`ceil(valid / 4)`).
    pub fn forward(
        &self,
        feats: &[f32],
        frames: usize,
        valid: usize,
        lang: Option<&LanguageConditioning>,
    ) -> Result<(Vec<f32>, usize, usize)> {
        let d = self.cfg.embed_dim;
        ensure!(
            feats.len() >= frames * self.cfg.in_channels && valid <= frames,
            "features: {frames} frames of {} expected",
            self.cfg.in_channels
        );
        let max_ds = *self.cfg.downsampling.iter().max().unwrap();
        let t = frames.div_ceil(self.cfg.subsampling()).div_ceil(max_ds) * max_ds;
        ensure!(
            t <= self.cfg.max_seq_len,
            "{frames} feature frames make {t} encoder frames, past the rotary tables' {} (split long audio)",
            self.cfg.max_seq_len
        );
        let (mut x, original, len) = self.frontend.forward(feats, frames, valid);
        if original == 0 {
            return Ok((Vec::new(), 0, 0));
        }
        let t = original.div_ceil(max_ds) * max_ds;
        x.resize(t * d, 0.0);
        let mut layer_index = 0;
        for st in &self.stacks {
            let ds = st.ds;
            if ds > 1 {
                mask_rows(&mut x, d, len);
            }
            let n = t / ds;
            let nv = len.div_ceil(ds);
            let rope = self.rope_for(st.qdim);
            let mut y = matmul(&st.proj, st.dim, st.input, &x, n);
            let mut bypass: Vec<f32> = y.iter().map(|v| st.residual_scales[0] * v).collect();
            for v in y.iter_mut() {
                *v *= st.input_scale;
            }
            for (i, layer) in st.layers.iter().enumerate() {
                y = layer.forward_full(&y, n, nv, rope, self.cfg.act);
                self.film(&mut y, layer_index + i, lang);
                axpy(&mut bypass, st.residual_scales[i + 1], &y);
            }
            layer_index += st.layers.len();
            add(&mut x, &matmul(&st.proj_t, st.input, st.dim, &bypass, n));
        }
        x.truncate(original * d);
        self.out_norm(&mut x);
        Ok((x, original, len))
    }

    /// A fresh stream state for chunks of `chunk` encoder frames that see `left_context`
    /// frames back (the reference's `create_stream_state`).
    pub fn stream_state(&self, chunk: usize, left_context: usize) -> ZapformerState {
        ZapformerState {
            pending: Vec::new(),
            position: 0,
            chunk: chunk.max(1),
            left_context,
            frontend: FrontendCache::default(),
            layers: vec![LayerCache::default(); self.stacks.iter().map(|s| s.layers.len()).sum()],
        }
    }

    /// Chunked encoding of a whole utterance (the reference's `_forward_batch`: the stream
    /// machinery on all the frames at once): `[t, d]`, `t = ceil(frames / 4)`, and the valid
    /// frames.
    pub fn forward_chunked(
        &self,
        feats: &[f32],
        frames: usize,
        valid: usize,
        chunk: usize,
        left_context: usize,
        lang: Option<&LanguageConditioning>,
    ) -> Result<(Vec<f32>, usize, usize)> {
        ensure!(self.cfg.causal_frontend, "chunked Zapformer encoding needs a causal frontend");
        let mels = self.cfg.in_channels;
        let mut state = self.stream_state(chunk, left_context);
        let sub = self.cfg.subsampling();
        let padded = frames.div_ceil(sub) * sub;
        let mut f = feats[..frames * mels].to_vec();
        f.resize(padded * mels, 0.0);
        let (mut x, t, len) = self.frontend.forward_stream(&f, padded, valid, &mut state.frontend);
        let max_ds = *self.cfg.downsampling.iter().max().unwrap();
        let tp = t.div_ceil(max_ds) * max_ds;
        x.resize(tp * self.cfg.embed_dim, 0.0);
        let mut out = self.forward_chunk(x, tp, len, &mut state, lang);
        let original = frames.div_ceil(sub);
        out.truncate(original * self.cfg.embed_dim);
        Ok((out, original, len))
    }

    /// Feeds features `[frames, mels]` to the stream: the encoder frames that are complete
    /// (whole chunks; everything left with `last`), `[n, d]`.
    pub fn stream(&self, state: &mut ZapformerState, feats: &[f32], last: bool, lang: Option<&LanguageConditioning>) -> Result<Vec<f32>> {
        ensure!(self.cfg.causal_frontend, "streaming Zapformer encoding needs a causal frontend");
        let mels = self.cfg.in_channels;
        ensure!(feats.len().is_multiple_of(mels), "features are not whole frames of {mels}");
        let max_ds = *self.cfg.downsampling.iter().max().unwrap();
        ensure!(
            state.chunk.is_multiple_of(max_ds),
            "a stream chunk of {} frames does not pack into rows of {max_ds}",
            state.chunk
        );
        state.pending.extend_from_slice(feats);
        let size = self.cfg.subsampling() * state.chunk;
        let total = state.pending.len() / mels;
        let count = if last { total } else { total / size * size };
        if count == 0 {
            return Ok(Vec::new());
        }
        let mut ready: Vec<f32> = state.pending.drain(..count * mels).collect();
        let padded = count.div_ceil(size) * size;
        ready.resize(padded * mels, 0.0);
        let mut fc = std::mem::take(&mut state.frontend);
        let (x, t, len) = self.frontend.forward_stream(&ready, padded, count, &mut fc);
        state.frontend = fc;
        let mut out = self.forward_chunk(x, t, len, state, lang);
        out.truncate(len * self.cfg.embed_dim);
        state.position += len;
        Ok(out)
    }

    /// The stacks on frontend frames `x` (`[t, d]`, `len` valid) continuing `state` (the
    /// reference's `_forward_chunk`).
    fn forward_chunk(
        &self,
        mut x: Vec<f32>,
        t: usize,
        len: usize,
        state: &mut ZapformerState,
        lang: Option<&LanguageConditioning>,
    ) -> Vec<f32> {
        let d = self.cfg.embed_dim;
        let mut idx = 0;
        for st in &self.stacks {
            let ds = st.ds;
            if ds > 1 {
                mask_rows(&mut x, d, len);
            }
            let n = t / ds;
            let valid: Vec<bool> = (0..n).map(|i| i * ds < len).collect();
            let mut y = matmul(&st.proj, st.dim, st.input, &x, n);
            let mut bypass: Vec<f32> = y.iter().map(|v| st.residual_scales[0] * v).collect();
            for v in y.iter_mut() {
                *v *= st.input_scale;
            }
            for (i, layer) in st.layers.iter().enumerate() {
                let mut cache = std::mem::take(&mut state.layers[idx]);
                y = self.stream_layer(layer, st, &y, n, &valid, &mut cache, state);
                state.layers[idx] = cache;
                self.film(&mut y, idx, lang);
                axpy(&mut bypass, st.residual_scales[i + 1], &y);
                idx += 1;
            }
            add(&mut x, &matmul(&st.proj_t, st.input, st.dim, &bypass, n));
        }
        self.out_norm(&mut x);
        x
    }

    /// One layer on `n` new frames with its caches (the reference's `_stream_layer` and
    /// `_stream_geometry`).
    #[allow(clippy::too_many_arguments)]
    fn stream_layer(
        &self,
        layer: &Layer,
        st: &Stack,
        x: &[f32],
        n: usize,
        valid: &[bool],
        cache: &mut LayerCache,
        state: &ZapformerState,
    ) -> Vec<f32> {
        let (dim, ds) = (st.dim, st.ds);
        let act = self.cfg.act;
        let cache_len = state.left_context / ds;
        let position = state.position;
        let mut xv = x.to_vec();
        add(&mut xv, &layer.ff1.forward(x, n, act));
        let mut hq = std::mem::take(&mut cache.query);
        hq.extend_from_slice(x);
        let mut hv = std::mem::take(&mut cache.value);
        hv.extend_from_slice(&xv);
        let nk = hq.len() / dim;
        let n_past = nk - n;
        // Positions in encoder frames: queries `position + i ds`, keys from `n_past` back.
        let chunk = state.chunk as i64;
        let (left, right) = self.cfg.window(chunk, state.left_context);
        let mut context = vec![false; n * nk];
        for i in 0..n {
            let qp = (position + i * ds) as i64;
            for j in 0..nk {
                let kp = (position + j * ds) as i64 - (n_past * ds) as i64;
                let mut ok = qp.div_euclid(chunk) == kp.div_euclid(chunk);
                if (left, right) != (-1, -1) {
                    ok |= (left < 0 || kp >= qp - left) && (right < 0 || kp <= qp + right);
                }
                let key_valid = j < n_past || valid[j - n_past];
                context[i * nk + j] = ok && key_valid;
            }
        }
        let a = layer
            .attn
            .forward(&hq, &hv, nk, n_past, self.rope_for(st.qdim), Keys::Mask(&context));
        let keep = cache_len.min(nk);
        cache.query = hq[(nk - keep) * dim..].to_vec();
        cache.value = hv[(nk - keep) * dim..].to_vec();
        let mut y = xv;
        add(&mut y, &a);
        if let Some(c) = &layer.conv {
            let o = c.forward_stream(
                &y,
                n,
                valid,
                &context,
                &mut cache.conv,
                cache_len,
                state.chunk / ds,
                position / ds,
                act,
            );
            add(&mut y, &o);
        }
        if let Some(f) = &layer.ff2 {
            let o = f.forward(&y, n, act);
            add(&mut y, &o);
        }
        layer.blend(x, y)
    }
}

#[cfg(all(test, has_test_data))]
#[path = "zapformer_tests.rs"]
mod tests;
