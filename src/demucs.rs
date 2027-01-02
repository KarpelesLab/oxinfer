//! Demucs v4, the Hybrid Transformer Demucs (`htdemucs`): music source separation, a stereo
//! 44.1 kHz mix in, one stereo waveform per stem out (drums, bass, other, vocals; guitar and
//! piano too with `htdemucs_6s`), written from the reference package
//! ([adefossez/demucs](https://github.com/adefossez/demucs), the maintained fork of
//! facebookresearch/demucs: `htdemucs.py`, `hdemucs.py`, `demucs.py`, `transformer.py`,
//! `spec.py`, `apply.py`, `states.py`, `repo.py`; MIT).
//!
//! The released checkpoints are read as they are: `.th` files, `torch.save` archives of a dict
//! with the model's class (`klass`), its constructor arguments (`kwargs`) and its half-precision
//! state ([`crate::torch::read_object`]: nothing of the pickle is executed). The architecture
//! comes from those arguments and the tensors' shapes; a class or an option that is not
//! implemented here is an error at load.
//!
//! The network ([`DemucsConfig`]), two U-Nets side by side with a transformer between them:
//! - the spectral branch works on the STFT of the mix (n_fft 4096, hop 1024, the top bin
//!   dropped, real and imaginary parts as channels), normalized by its mean and deviation: four
//!   encoder layers, each a convolution over frequency (kernel 8, stride 4: 2048 bins down to
//!   8), GELU, a residual DConv branch (two dilated 3-tap convolutions along time through a
//!   bottleneck of an eighth of the channels, GroupNorm, GELU, a GLU and a LayerScale) and a 1x1
//!   "rewrite" convolution with a GLU; a learned frequency embedding is added after the first;
//! - the time branch does the same on the normalized waveform with convolutions along time
//!   (kernel 8, stride 4);
//! - between encoder and decoder the two (384 channels each, brought to 512 except in
//!   `htdemucs_6s`) go through the cross-domain transformer: sinusoidal positions (2-D for the
//!   spectral tokens, 1-D for the time ones), then five pre-norm layers that alternate self
//!   attention within each branch and cross attention from each branch to the other, each with
//!   LayerScale and a GroupNorm over the whole sequence at its end;
//! - four decoder layers per branch mirror the encoders (skip connection added, 3x3 or 3-tap
//!   rewrite with a GLU, DConv, transposed convolution);
//! - the spectral output is, per stem, a complex spectrogram (denormalized, inverse STFT), the
//!   time output a waveform; the two are added.
//!
//! A track runs as the reference's `apply_model` runs it ([`Demucs::separate`]): normalized by
//! the mean and deviation of its mono mix, cut into segments of the training length (7.8 s)
//! that advance by three quarters of it, each segment's output weighted by a triangular window
//! and the sum divided by the windows' sum. A bag of models (`htdemucs_ft`: four fine-tuned
//! models, one per stem) runs each model over the track and averages the stems with the bag's
//! weights. `shifts` averages the separations of the track delayed by different amounts: the
//! reference draws the delays at random (and defaults to one in its command), here they are
//! spread evenly over the half second, so a run is reproducible, and the default is none.
//!
//! Everything runs in f32, as the reference does on a CPU. The convolutions are matmuls over
//! gathered taps through the shared driver ([`crate::model`]: the CPU kernels, or the GPU backend
//! for the large ones), the attention uses the shared dot-product and weighted-sum kernels.

use crate::ggml::{GgmlType, GgufMatrix};
use crate::kernels::{
    ScratchScope, dots, fast_exp, for_chunks, recycle, scratch, scratch_zeroed, softmax_inplace, weighted_values, wide, wide_fn,
};
use crate::model::{Lin, linear};
use crate::platform::DevicePref;
use crate::torch::{PyValue, TorchTensor};
use crate::voice_isolator::Fft;
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Where the released checkpoints are: `ROOT_URL/<signature>-<first 8 hex of the sha256>.th`.
pub const ROOT_URL: &str = "https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/";
/// The cache folder (under the hub cache) the checkpoints are downloaded into.
pub const CACHE_FOLDER: &str = "facebookresearch--demucs";
/// The model loaded when none is named.
pub const DEFAULT_MODEL: &str = "htdemucs";

/// The released Hybrid Transformer checkpoints (`demucs/remote/files.txt`): signature and the
/// first 8 hex digits of the file's sha256, which its name carries.
pub const FILES: &[(&str, &str)] = &[
    ("955717e8", "8726e21a"),
    ("f7e0c4bc", "ba3fe64a"),
    ("d12395a8", "e57c48e6"),
    ("92cfc3b6", "ef3bcb9c"),
    ("04573f0d", "f3cf25b2"),
    ("5c90dfd2", "34c22ccb"),
];

/// The named models (`demucs/remote/*.yaml`): their checkpoints, and whether each checkpoint
/// gives one stem only (`htdemucs_ft`: the identity weights of its bag).
pub const MODELS: &[(&str, &[&str], bool)] = &[
    ("htdemucs", &["955717e8"], false),
    ("htdemucs_ft", &["f7e0c4bc", "d12395a8", "92cfc3b6", "04573f0d"], true),
    ("htdemucs_6s", &["5c90dfd2"], false),
];

// ---------------------------------------------------------------------------------------------
// Configuration.

/// The constructor arguments of a checkpoint's `HTDemucs` (the reference's defaults where the
/// checkpoint gives none).
#[derive(Clone, Debug, Serialize)]
#[non_exhaustive]
pub struct DemucsConfig {
    pub sources: Vec<String>,
    pub audio_channels: usize,
    pub channels: usize,
    pub channels_time: Option<usize>,
    pub growth: f64,
    pub nfft: usize,
    pub depth: usize,
    pub rewrite: bool,
    pub freq_emb: f64,
    pub emb_scale: f64,
    pub kernel_size: usize,
    pub stride: usize,
    pub context: usize,
    pub context_enc: usize,
    pub norm_starts: usize,
    pub norm_groups: usize,
    pub dconv_mode: usize,
    pub dconv_depth: i64,
    pub dconv_comp: f64,
    pub bottom_channels: usize,
    pub t_layers: usize,
    pub t_heads: usize,
    pub t_norm_in: bool,
    pub t_norm_in_group: usize,
    pub t_group_norm: usize,
    pub t_norm_first: bool,
    pub t_norm_out: usize,
    pub t_max_period: f64,
    pub t_layer_scale: bool,
    pub t_gelu: bool,
    pub t_weight_pos_embed: f64,
    pub t_cross_first: bool,
    pub samplerate: u32,
    /// The training segment in seconds (`39/5` in the released models).
    pub segment: f64,
    /// The training segment in samples, `int(segment * samplerate)`: what every segment is
    /// padded to when `use_train_segment` is set.
    pub train_len: usize,
    pub use_train_segment: bool,
}

/// `int(seconds * rate)` for a segment given as a Python number or a `fractions.Fraction`.
fn segment_of(v: &PyValue, rate: u32) -> Result<(f64, usize)> {
    let frac = |n: i64, d: i64| -> Result<(f64, usize)> {
        if n <= 0 || d <= 0 {
            bail!("segment {n}/{d} is not positive");
        }
        Ok((n as f64 / d as f64, (rate as i128 * n as i128 / d as i128) as usize))
    };
    match v {
        PyValue::Call(g, a) if g == "fractions.Fraction" => match a.as_slice() {
            [PyValue::Str(s)] => {
                let (n, d) = s.split_once('/').unwrap_or((s, "1"));
                frac(
                    n.trim().parse().with_context(|| format!("segment {s:?}"))?,
                    d.trim().parse().with_context(|| format!("segment {s:?}"))?,
                )
            }
            [PyValue::Int(n)] => frac(*n, 1),
            [PyValue::Int(n), PyValue::Int(d)] => frac(*n, *d),
            _ => bail!("segment: unsupported Fraction arguments {a:?}"),
        },
        PyValue::Int(n) => frac(*n, 1),
        PyValue::Float(f) if *f > 0.0 && f.is_finite() => Ok((*f, (*f * rate as f64) as usize)),
        _ => bail!("segment: unsupported value {v:?}"),
    }
}

impl DemucsConfig {
    /// From a checkpoint's `args` and `kwargs`; anything this implementation does not run is an
    /// error.
    pub fn from_kwargs(args: &PyValue, kw: &PyValue) -> Result<Self> {
        if !matches!(kw, PyValue::Dict(_)) {
            bail!("kwargs is not a dict");
        }
        let pos = args.items().unwrap_or(&[]);
        if pos.len() > 1 {
            bail!("{} positional constructor arguments (at most `sources` is expected)", pos.len());
        }
        let get = |k: &str| kw.get(k).filter(|v| !matches!(v, PyValue::None));
        let int = |k: &str, d: i64| -> Result<i64> {
            match get(k) {
                Some(v) => v.as_i64().with_context(|| format!("{k}: expected an integer, got {v:?}")),
                None => Ok(d),
            }
        };
        let uint = |k: &str, d: usize| -> Result<usize> { usize::try_from(int(k, d as i64)?).with_context(|| format!("{k} is negative")) };
        let float = |k: &str, d: f64| -> Result<f64> {
            match get(k) {
                Some(v) => v.as_f64().with_context(|| format!("{k}: expected a number, got {v:?}")),
                None => Ok(d),
            }
        };
        let truthy = |k: &str, d: bool| kw.get(k).map_or(d, |v| v.truthy());
        let sources = kw
            .get("sources")
            .or(pos.first())
            .and_then(|v| v.items())
            .context("no `sources`")?
            .iter()
            .map(|s| s.as_str().map(str::to_string).context("sources: not strings"))
            .collect::<Result<Vec<_>>>()?;
        if sources.is_empty() {
            bail!("no sources");
        }
        // What is not implemented: say which option, never run something else instead.
        if !truthy("cac", true) {
            bail!("cac=False (magnitude masks with Wiener filtering) is not implemented");
        }
        if truthy("multi_freqs", false) {
            bail!("multi_freqs (per-band layers) is not implemented");
        }
        let emb = kw.get("t_emb").and_then(|v| v.as_str()).unwrap_or("sin");
        if emb != "sin" {
            bail!("t_emb={emb:?} is not implemented (only the sinusoidal positions are)");
        }
        if truthy("t_sparse_self_attn", false) || truthy("t_sparse_cross_attn", false) {
            bail!("sparse attention (t_sparse_self_attn / t_sparse_cross_attn) is not implemented");
        }
        if int("t_sin_random_shift", 0)? != 0 {
            bail!("t_sin_random_shift != 0 (positions shifted at random on every call) is not implemented");
        }
        let samplerate = u32::try_from(int("samplerate", 44100)?).context("samplerate")?;
        // (An audio rate: the track is resampled to it. 44.1 kHz in the releases.)
        if !(1..=192_000).contains(&samplerate) {
            bail!("samplerate={samplerate}: not an audio rate (1 to 192000)");
        }
        let (segment, train_len) = match get("segment") {
            Some(v) => segment_of(v, samplerate)?,
            None => (10.0, 10 * samplerate as usize),
        };
        let c = Self {
            sources,
            audio_channels: uint("audio_channels", 2)?,
            channels: uint("channels", 48)?,
            channels_time: get("channels_time").map(|_| uint("channels_time", 0)).transpose()?,
            growth: float("growth", 2.0)?,
            nfft: uint("nfft", 4096)?,
            depth: uint("depth", 4)?,
            rewrite: truthy("rewrite", true),
            freq_emb: float("freq_emb", 0.2)?,
            emb_scale: float("emb_scale", 10.0)?,
            kernel_size: uint("kernel_size", 8)?,
            stride: uint("stride", 4)?,
            context: uint("context", 1)?,
            context_enc: uint("context_enc", 0)?,
            norm_starts: uint("norm_starts", 4)?,
            norm_groups: uint("norm_groups", 4)?,
            dconv_mode: uint("dconv_mode", 1)?,
            dconv_depth: int("dconv_depth", 2)?,
            dconv_comp: float("dconv_comp", 8.0)?,
            bottom_channels: uint("bottom_channels", 0)?,
            t_layers: uint("t_layers", 5)?,
            t_heads: uint("t_heads", 8)?,
            t_norm_in: truthy("t_norm_in", true),
            t_norm_in_group: uint("t_norm_in_group", 0)?,
            t_group_norm: uint("t_group_norm", 0)?,
            t_norm_first: truthy("t_norm_first", true),
            t_norm_out: uint("t_norm_out", 1)?,
            t_max_period: float("t_max_period", 10000.0)?,
            t_layer_scale: truthy("t_layer_scale", true),
            t_gelu: truthy("t_gelu", true),
            t_weight_pos_embed: float("t_weight_pos_embed", 1.0)?,
            t_cross_first: truthy("t_cross_first", false),
            samplerate,
            segment,
            train_len,
            use_train_segment: truthy("use_train_segment", true),
        };
        if c.audio_channels == 0 || c.depth == 0 || c.stride == 0 || c.t_heads == 0 {
            bail!("audio_channels, depth, stride and t_heads must be positive");
        }
        if !c.nfft.is_power_of_two() || c.nfft < 16 {
            bail!("nfft={} is not a power of two", c.nfft);
        }
        if c.kernel_size < c.stride || !(c.kernel_size - c.stride).is_multiple_of(2) || c.kernel_size / 4 * 2 != c.kernel_size - c.stride {
            bail!("kernel_size={} with stride={} is not implemented", c.kernel_size, c.stride);
        }
        // Every layer of HTDemucs must be a frequency layer with bins left over: its transformer
        // takes a 2-D spectral input. (The layers that merge the branches belong to HDemucs.)
        let mut freqs = c.nfft / 2;
        for i in 0..c.depth {
            if freqs <= c.kernel_size || !freqs.is_multiple_of(c.stride) {
                bail!(
                    "depth={} with nfft={}: layer {i} would merge the two branches ({freqs} bins), which is not implemented",
                    c.depth,
                    c.nfft
                );
            }
            freqs /= c.stride;
        }
        if c.dconv_depth == 0 && c.dconv_mode != 0 {
            bail!("dconv_depth=0");
        }
        // (The rewrite convolutions' reach: 1 and 0 in the releases.)
        if c.context > 64 || c.context_enc > 64 {
            bail!("context={} / context_enc={}: more than 64", c.context, c.context_enc);
        }
        if c.norm_groups == 0 && c.norm_starts < c.depth {
            bail!("norm_groups=0 with normalized layers");
        }
        Ok(c)
    }
}

// ---------------------------------------------------------------------------------------------
// The checkpoint's state.

/// The state dict of a checkpoint: tensors by name, each taken once.
struct State<'a> {
    bytes: &'a [u8],
    map: HashMap<&'a str, &'a TorchTensor>,
    used: HashSet<String>,
    params: usize,
}

impl<'a> State<'a> {
    fn new(bytes: &'a [u8], state: &'a PyValue) -> Result<Self> {
        let PyValue::Dict(d) = state else { bail!("state is not a dict") };
        let mut map = HashMap::new();
        for (k, v) in d {
            match (k, v) {
                (PyValue::Str(k), PyValue::Tensor(t)) => {
                    map.insert(k.as_str(), t);
                }
                (PyValue::Str(k), _) if k == "__quantized" => {
                    bail!("a quantized (DiffQ) checkpoint: not implemented")
                }
                (k, v) => bail!("state entry {k:?} is not a tensor ({v:?})"),
            }
        }
        Ok(Self {
            bytes,
            map,
            used: HashSet::new(),
            params: 0,
        })
    }

    fn has(&self, name: &str) -> bool {
        self.map.contains_key(name)
    }

    /// The tensor's values as f32 and its shape.
    fn take(&mut self, name: &str) -> Result<(Vec<f32>, &'a [usize])> {
        let t = *self.map.get(name).with_context(|| format!("no tensor {name}"))?;
        let b = &self.bytes[t.start..t.end];
        let v: Vec<f32> = match t.dtype {
            "F16" => b.as_chunks::<2>().0.iter().map(|c| half::f16::from_le_bytes(*c).to_f32()).collect(),
            "F32" => b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect(),
            "F64" => b.as_chunks::<8>().0.iter().map(|c| f64::from_le_bytes(*c) as f32).collect(),
            d => bail!("tensor {name}: dtype {d} is not supported"),
        };
        if v.iter().any(|x| !x.is_finite()) {
            bail!("tensor {name} holds NaN or infinite values");
        }
        if self.used.insert(name.to_string()) {
            self.params += v.len();
        }
        Ok((v, &t.shape))
    }

    /// A vector of `n` values.
    fn vec(&mut self, name: &str, n: usize) -> Result<Vec<f32>> {
        let (v, s) = self.take(name)?;
        if s != [n] {
            bail!("tensor {name}: shape {s:?}, expected [{n}]");
        }
        Ok(v)
    }

    /// The names nothing took: an architecture this implementation does not know.
    fn unused(&self) -> Vec<&str> {
        let mut v: Vec<&str> = self.map.keys().copied().filter(|k| !self.used.contains(*k)).collect();
        v.sort_unstable();
        v
    }
}

// ---------------------------------------------------------------------------------------------
// Tensors and layers.

/// A feature map `[t][f][c]` (time, frequency, channel: channels last, so a row is a matmul
/// input). The time branch has `f == 1`. The transformer's token order (`t * f_count + f`) is
/// this layout.
#[derive(Clone, Debug)]
struct Grid {
    t: usize,
    f: usize,
    c: usize,
    d: Vec<f32>,
}

impl Grid {
    /// With unspecified contents: for a map that is written whole.
    fn new(t: usize, f: usize, c: usize) -> Self {
        Self {
            t,
            f,
            c,
            d: scratch(t * f * c),
        }
    }
    fn zeros(t: usize, f: usize, c: usize) -> Self {
        Self {
            t,
            f,
            c,
            d: scratch_zeroed(t * f * c),
        }
    }
    fn rows(&self) -> usize {
        self.t * self.f
    }
}

/// The large maps are megabytes each and the same sizes for every segment: they go back to the
/// scratch pool ([`crate::kernels::scratch`]) while a track is being separated.
impl Drop for Grid {
    fn drop(&mut self) {
        recycle(std::mem::take(&mut self.d));
    }
}

/// A linear map `[rows][n_in] -> [rows][n_out]` with its bias, through the shared matmul driver.
struct Dense {
    w: Lin<'static>,
    b: Option<Vec<f32>>,
    n_out: usize,
    n_in: usize,
}

impl Dense {
    fn new(w: &[f32], b: Option<Vec<f32>>, n_out: usize, n_in: usize) -> Result<Self> {
        if w.len() != n_out * n_in || b.as_ref().is_some_and(|b| b.len() != n_out) {
            bail!("weight of {} values, expected {n_out} x {n_in}", w.len());
        }
        let bytes: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
        Ok(Self {
            w: Lin::gguf(GgufMatrix::from_bytes(GgmlType::F32, &bytes, n_out, n_in)?),
            b,
            n_out,
            n_in,
        })
    }

    /// `x` `[rows][n_in]` into `y` `[rows][n_out]`.
    fn fwd_into(&self, x: &[f32], rows: usize, y: &mut [f32]) {
        if rows == 0 {
            return;
        }
        let _p = crate::prof::phase(0, "demucs matmul");
        linear(
            &self.w,
            self.n_out,
            self.n_in,
            &x[..rows * self.n_in],
            rows,
            &mut y[..rows * self.n_out],
        );
        if let Some(b) = &self.b {
            let c = self.n_out;
            for_chunks(&mut y[..rows * c], row_block(c) * c, rows * c > 65536, |_, block| {
                for r in block.chunks_mut(c) {
                    for (v, &bb) in r.iter_mut().zip(b) {
                        *v += bb;
                    }
                }
            });
        }
    }

    fn fwd(&self, x: &[f32], rows: usize) -> Vec<f32> {
        let mut y = scratch(rows * self.n_out);
        self.fwd_into(x, rows, &mut y);
        y
    }
}

/// Rows of width `c` a parallel task takes.
fn row_block(c: usize) -> usize {
    (16384 / c.max(1)).max(1)
}

fn map_inplace(x: &mut [f32], f: impl Fn(f32) -> f32 + Sync) {
    let _p = crate::prof::phase(4, "demucs elementwise");
    for_chunks(x, 16384, x.len() > 32768, |_, c| wide(|| c.iter_mut().for_each(|v| *v = f(*v))));
}

/// GELU with the exact erf (`F.gelu`), in f32 at the CPU's vector width
/// ([`crate::sd::ops::gelu_erf_f32`]).
#[inline(always)]
fn gelu(x: f32) -> f32 {
    crate::sd::ops::gelu_erf_f32(x)
}

fn gelu_inplace(x: &mut [f32]) {
    map_inplace(x, gelu);
}

fn add_inplace(a: &mut [f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for_chunks(a, 16384, a.len() > 32768, |i, c| {
        for (v, &w) in c.iter_mut().zip(&b[i * 16384..]) {
            *v += w;
        }
    });
}

/// `torch.nn.functional.glu` over the channels: the first half times the sigmoid of the second.
fn glu(x: &[f32], c2: usize) -> Vec<f32> {
    let _p = crate::prof::phase(4, "demucs elementwise");
    let c = c2 / 2;
    let rows = x.len() / c2;
    let mut y = scratch(rows * c);
    let rb = row_block(c2);
    for_chunks(&mut y, rb * c, rows * c2 > 32768, |i, block| {
        glu_rows(block, &x[i * rb * c2..][..block.len() * 2], c)
    });
    y
}

wide_fn!(
    /// [`glu`] of the `2 c`-wide rows of `x` into the `c`-wide rows of `y`.
    fn glu_rows(y: &mut [f32], x: &[f32], c: usize) = glu_rows_body
);

#[inline(always)]
fn glu_rows_body(y: &mut [f32], x: &[f32], c: usize) {
    for (o, r) in y.chunks_mut(c).zip(x.chunks(2 * c)) {
        let (a, b) = r.split_at(c);
        for ((o, &a), &b) in o.iter_mut().zip(a).zip(b) {
            *o = a / (1.0 + fast_exp(-b));
        }
    }
}

/// `x[r] += scale * y[r]` for rows of `scale.len()` channels (a LayerScale'd residual).
fn add_scaled(x: &mut [f32], y: &[f32], scale: &[f32]) {
    let _p = crate::prof::phase(4, "demucs elementwise");
    let c = scale.len();
    let rb = row_block(c);
    for_chunks(x, rb * c, x.len() > 32768, |i, block| {
        add_scaled_rows(block, &y[i * rb * c..][..block.len()], scale)
    });
}

wide_fn!(
    /// [`add_scaled`] over a block of rows.
    fn add_scaled_rows(x: &mut [f32], y: &[f32], scale: &[f32]) = add_scaled_rows_body
);

#[inline(always)]
fn add_scaled_rows_body(x: &mut [f32], y: &[f32], scale: &[f32]) {
    let c = scale.len();
    for (o, r) in x.chunks_mut(c).zip(y.chunks(c)) {
        for ((o, &r), &s) in o.iter_mut().zip(r).zip(scale) {
            *o += s * r;
        }
    }
}

wide_fn!(
    /// Sum and sum of squares in f64 (four lanes, which AVX2 holds in one register: the same
    /// sums as the baseline build's two registers of two).
    fn sums(s: &[f32]) -> (f64, f64) = sums_body
);

#[inline(always)]
fn sums_body(s: &[f32]) -> (f64, f64) {
    let (mut a, mut q) = ([0f64; 4], [0f64; 4]);
    let (c4, tail) = s.as_chunks::<4>();
    for c in c4 {
        for k in 0..4 {
            let v = c[k] as f64;
            a[k] += v;
            q[k] += v * v;
        }
    }
    let (mut sa, mut sq) = (a[0] + a[1] + a[2] + a[3], q[0] + q[1] + q[2] + q[3]);
    for &v in tail {
        sa += v as f64;
        sq += v as f64 * v as f64;
    }
    (sa, sq)
}

/// Sum and sum of squares of the whole of `x`, over the pool.
fn sums_par(x: &[f32]) -> (f64, f64) {
    const B: usize = 1 << 16;
    let n = x.len().div_ceil(B);
    let slots: Vec<std::sync::Mutex<(f64, f64)>> = (0..n).map(|_| std::sync::Mutex::new((0.0, 0.0))).collect();
    crate::pool::run(n, &|i| {
        *slots[i].lock().unwrap() = sums(&x[i * B..((i + 1) * B).min(x.len())]);
    });
    slots.iter().fold((0.0, 0.0), |a, s| {
        let v = *s.lock().unwrap();
        (a.0 + v.0, a.1 + v.1)
    })
}

/// Mean and unbiased standard deviation (`torch.std`) of `x`.
fn mean_std(x: &[f32]) -> (f32, f32) {
    let n = x.len() as f64;
    let (s, q) = sums_par(x);
    let mean = s / n;
    let var = if x.len() > 1 {
        ((q - s * mean) / (n - 1.0)).max(0.0)
    } else {
        f64::NAN
    };
    (mean as f32, var.sqrt() as f32)
}

/// A normalization's affine parameters.
struct Affine {
    w: Vec<f32>,
    b: Vec<f32>,
}

impl Affine {
    fn load(st: &mut State, p: &str, c: usize) -> Result<Self> {
        Ok(Self {
            w: st.vec(&format!("{p}.weight"), c)?,
            b: st.vec(&format!("{p}.bias"), c)?,
        })
    }
}

/// A layer's group norms (`norm`: it has them) split its `c` channels in `groups` groups, as
/// `torch.nn.GroupNorm` requires.
fn check_groups(p: &str, norm: bool, c: usize, groups: usize) -> Result<()> {
    if norm && (groups == 0 || !c.is_multiple_of(groups)) {
        bail!("{p}: {c} channels in {groups} norm groups");
    }
    Ok(())
}

/// `torch.nn.GroupNorm(groups, c)` (eps 1e-5) over rows of `c` channels, where the rows with the
/// same `row % per` form one sample: `per == 1` normalizes each group over every row (the
/// encoder's norms over frequency and time, the transformer's over the sequence), `per == f`
/// over the rows of one frequency (the DConv branch, which sees each frequency as a sample).
fn group_norm(d: &mut [f32], c: usize, groups: usize, per: usize, a: &Affine) {
    let rows = d.len() / c;
    if rows == 0 {
        return;
    }
    let _p = crate::prof::phase(2, "demucs norm");
    let cg = c / groups;
    let nstat = per * groups;
    let rb = row_block(c).max(1);
    let nchunks = rows.div_ceil(rb);
    let slots: Vec<std::sync::Mutex<Vec<f64>>> = (0..nchunks).map(|_| std::sync::Mutex::new(Vec::new())).collect();
    {
        let d = &*d;
        crate::pool::run(nchunks, &|i| {
            let mut st = vec![0f64; nstat * 2];
            for r in i * rb..((i + 1) * rb).min(rows) {
                let key = (r % per) * groups;
                for g in 0..groups {
                    let (s, q) = sums(&d[r * c + g * cg..][..cg]);
                    st[(key + g) * 2] += s;
                    st[(key + g) * 2 + 1] += q;
                }
            }
            *slots[i].lock().unwrap() = st;
        });
    }
    let mut st = vec![0f64; nstat * 2];
    for s in &slots {
        for (a, b) in st.iter_mut().zip(s.lock().unwrap().iter()) {
            *a += b;
        }
    }
    let n = ((rows / per) * cg) as f64;
    // (mean, 1 / sqrt(var + eps)) per (sample, group)
    let mi: Vec<(f32, f32)> = st
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&[s, q]| {
            let mean = s / n;
            let var = (q / n - mean * mean).max(0.0);
            (mean as f32, (1.0 / (var + 1e-5).sqrt()) as f32)
        })
        .collect();
    for_chunks(d, rb * c, rows * c > 32768, |i, block| {
        group_norm_rows(block, i * rb, per, groups, &mi, &a.w, &a.b)
    });
}

wide_fn!(
    /// The affine step of [`group_norm`] over a block of rows starting at row `r0`: `mi` holds
    /// (mean, 1 / deviation) per (sample, group).
    fn group_norm_rows(block: &mut [f32], r0: usize, per: usize, groups: usize, mi: &[(f32, f32)], w: &[f32], b: &[f32]) = group_norm_rows_body
);

#[inline(always)]
fn group_norm_rows_body(block: &mut [f32], r0: usize, per: usize, groups: usize, mi: &[(f32, f32)], w: &[f32], b: &[f32]) {
    let c = w.len();
    let cg = c / groups;
    for (j, row) in block.chunks_mut(c).enumerate() {
        let key = ((r0 + j) % per) * groups;
        for g in 0..groups {
            let (mean, inv) = mi[key + g];
            let (row, w, b) = (&mut row[g * cg..(g + 1) * cg], &w[g * cg..(g + 1) * cg], &b[g * cg..(g + 1) * cg]);
            for ((v, &w), &b) in row.iter_mut().zip(w).zip(b) {
                *v = (*v - mean) * inv * w + b;
            }
        }
    }
}

/// `torch.nn.LayerNorm(c)` (eps 1e-5) of every row.
fn layer_norm(d: &mut [f32], c: usize, a: &Affine) {
    let _p = crate::prof::phase(2, "demucs norm");
    let rb = row_block(c);
    for_chunks(d, rb * c, d.len() > 32768, |_, block| layer_norm_rows(block, &a.w, &a.b));
}

wide_fn!(
    /// [`layer_norm`] over a block of rows (the sums in order, as before: only the affine step
    /// is wider).
    fn layer_norm_rows(block: &mut [f32], w: &[f32], b: &[f32]) = layer_norm_rows_body
);

#[inline(always)]
fn layer_norm_rows_body(block: &mut [f32], w: &[f32], b: &[f32]) {
    let c = w.len();
    for row in block.chunks_mut(c) {
        let n = c as f32;
        let mean = row.iter().sum::<f32>() / n;
        let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
        let inv = 1.0 / (var + 1e-5).sqrt();
        for ((v, &w), &b) in row.iter_mut().zip(w).zip(b) {
            *v = (*v - mean) * inv * w + b;
        }
    }
}

/// A convolution as a matmul over gathered taps: output `(to, fo)` reads the inputs at
/// `(to * st + dt, fo * sf + df)` for each tap `(dt, df)` (zero outside), its matrix row being
/// `[tap][channel]`.
struct Conv {
    lin: Dense,
    taps: Vec<(isize, isize)>,
    st: usize,
    sf: usize,
    cin: usize,
    cout: usize,
}

impl Conv {
    /// From a torch weight `[cout][cin][taps]` (the kernel positions flattened in `taps`' order).
    fn new(w: &[f32], b: Vec<f32>, cout: usize, cin: usize, taps: Vec<(isize, isize)>, st: usize, sf: usize) -> Result<Self> {
        let nt = taps.len();
        if w.len() != cout * cin * nt {
            bail!("convolution weight of {} values, expected {cout} x {cin} x {nt}", w.len());
        }
        let mut m = vec![0f32; w.len()];
        for o in 0..cout {
            for i in 0..cin {
                for k in 0..nt {
                    m[(o * nt + k) * cin + i] = w[(o * cin + i) * nt + k];
                }
            }
        }
        Ok(Self {
            lin: Dense::new(&m, Some(b), cout, cin * nt)?,
            taps,
            st,
            sf,
            cin,
            cout,
        })
    }

    /// Loads `{p}.weight` / `{p}.bias`, a `Conv1d` (`[cout][cin][k]`, taps along time) or a
    /// `Conv2d` (`[cout][cin][kf][kt]`); `taps(kf, kt)` gives the tap list for the kernel's size
    /// in the weight's own order.
    fn load(st: &mut State, p: &str, taps: impl Fn(usize, usize) -> Vec<(isize, isize)>, strides: (usize, usize)) -> Result<Self> {
        let (w, shape) = st.take(&format!("{p}.weight"))?;
        let (cout, cin, kf, kt) = match *shape {
            [o, i, k] => (o, i, 1, k),
            [o, i, kf, kt] => (o, i, kf, kt),
            _ => bail!("{p}.weight: shape {shape:?} is not a convolution's"),
        };
        let t = taps(kf, kt);
        if t.len() != kf * kt {
            bail!("{p}.weight: kernel {kf} x {kt} is not the expected one");
        }
        let b = st.vec(&format!("{p}.bias"), cout)?;
        Self::new(&w, b, cout, cin, t, strides.0, strides.1).with_context(|| p.to_string())
    }

    /// The output of size `to` x `fo`.
    fn fwd(&self, x: &Grid, to: usize, fo: usize) -> Grid {
        assert_eq!(x.c, self.cin);
        let mut y = Grid::new(to, fo, self.cout);
        let rows = to * fo;
        let (nt, cin) = (self.taps.len(), self.cin);
        if nt == 1 && self.taps[0] == (0, 0) && self.st == 1 && self.sf == 1 && to == x.t && fo == x.f {
            self.lin.fwd_into(&x.d, rows, &mut y.d);
            return y;
        }
        let n_in = nt * cin;
        // The taps of one output are one run of the input when they follow each other in memory.
        let off = |&(dt, df): &(isize, isize)| (dt * x.f as isize + df) * cin as isize;
        let contig = self
            .taps
            .iter()
            .enumerate()
            .all(|(j, t)| off(t) == off(&self.taps[0]) + (j * cin) as isize);
        // In blocks of rows, so the gathered input stays bounded (32 MB).
        let block = ((8 << 20) / n_in).max(1);
        let mut buf = scratch(block.min(rows) * n_in);
        let rb = row_block(n_in);
        let mut r0 = 0;
        while r0 < rows {
            let n = block.min(rows - r0);
            let pg = crate::prof::phase(1, "demucs gather");
            for_chunks(&mut buf[..n * n_in], rb * n_in, n * n_in > 32768, |ci, chunk| {
                for (j, row) in chunk.chunks_mut(n_in).enumerate() {
                    let r = r0 + ci * rb + j;
                    let (t0, f0) = ((r / fo * self.st) as isize, (r % fo * self.sf) as isize);
                    let inside = |&(dt, df): &(isize, isize)| {
                        let (t, f) = (t0 + dt, f0 + df);
                        (t >= 0 && f >= 0 && (t as usize) < x.t && (f as usize) < x.f).then(|| (t as usize * x.f + f as usize) * cin)
                    };
                    if contig
                        && let (Some(a), Some(_)) = (inside(&self.taps[0]), inside(&self.taps[nt - 1]))
                        && self.taps.iter().all(|t| inside(t).is_some())
                    {
                        row.copy_from_slice(&x.d[a..a + n_in]);
                        continue;
                    }
                    for (k, tap) in self.taps.iter().enumerate() {
                        let o = &mut row[k * cin..(k + 1) * cin];
                        match inside(tap) {
                            Some(a) => o.copy_from_slice(&x.d[a..a + cin]),
                            None => o.fill(0.0),
                        }
                    }
                }
            });
            drop(pg);
            self.lin.fwd_into(&buf, n, &mut y.d[r0 * self.cout..]);
            r0 += n;
        }
        recycle(buf);
        y
    }
}

/// A transposed convolution along one axis (kernel `k`, stride `s`, no padding): a matmul to
/// `[k][cout]` per input position, added into the output at `position * s`.
struct ConvT {
    lin: Dense,
    bias: Vec<f32>,
    k: usize,
    s: usize,
    cout: usize,
    /// Along frequency (the spectral branch) or along time.
    freq: bool,
}

impl ConvT {
    /// Loads a `ConvTranspose1d` (`[cin][cout][k]`) or the `ConvTranspose2d` over frequency
    /// (`[cin][cout][k][1]`).
    fn load(st: &mut State, p: &str, freq: bool, s: usize) -> Result<Self> {
        let (w, shape) = st.take(&format!("{p}.weight"))?;
        let (cin, cout, k) = match (shape, freq) {
            (&[i, o, k], false) => (i, o, k),
            (&[i, o, k, 1], true) => (i, o, k),
            _ => bail!("{p}.weight: shape {shape:?} is not the expected transposed convolution"),
        };
        if k < s {
            bail!("{p}: kernel {k} smaller than the stride {s}");
        }
        let mut m = vec![0f32; w.len()];
        for i in 0..cin {
            for o in 0..cout {
                for kk in 0..k {
                    m[(kk * cout + o) * cin + i] = w[(i * cout + o) * k + kk];
                }
            }
        }
        Ok(Self {
            lin: Dense::new(&m, None, k * cout, cin)?,
            bias: st.vec(&format!("{p}.bias"), cout)?,
            k,
            s,
            cout,
            freq,
        })
    }

    /// The whole output: `(n - 1) * s + k` positions along the axis.
    fn fwd(&self, x: &Grid) -> Grid {
        let (k, s, co) = (self.k, self.s, self.cout);
        let y = self.lin.fwd(&x.d, x.rows());
        let kc = k * co;
        let _p = crate::prof::phase(1, "demucs gather");
        let mut out = if self.freq {
            Grid::zeros(x.t, (x.f - 1) * s + k, co)
        } else {
            assert_eq!(x.f, 1, "a transposed convolution along time takes the time branch");
            Grid::zeros((x.t - 1) * s + k, 1, co)
        };
        let bias = |row: &mut [f32]| {
            for r in row.chunks_mut(co) {
                for (v, &b) in r.iter_mut().zip(&self.bias) {
                    *v += b;
                }
            }
        };
        if self.freq {
            let fo = out.f;
            for_chunks(&mut out.d, fo * co, x.rows() * kc > 32768, |t, row| {
                for f in 0..x.f {
                    let src = &y[(t * x.f + f) * kc..][..kc];
                    for (v, &a) in row[f * s * co..][..kc].iter_mut().zip(src) {
                        *v += a;
                    }
                }
                bias(row);
            });
        } else {
            // Output position `p` takes tap `p - t * s` of each input `t` whose kernel covers it,
            // in the order of `t` (the order of the sums when the inputs are walked instead).
            let (nt, np) = (x.t, out.t);
            let pb = (16384 / co).max(1);
            for_chunks(&mut out.d, pb * co, np * co > 32768, |i, block| {
                for (j, row) in block.chunks_mut(co).enumerate() {
                    let p = i * pb + j;
                    let t_lo = (p + 1).saturating_sub(k).div_ceil(s);
                    let t_hi = (p / s).min(nt - 1);
                    for t in t_lo..=t_hi {
                        let src = &y[t * kc + (p - t * s) * co..][..co];
                        for (v, &a) in row.iter_mut().zip(src) {
                            *v += a;
                        }
                    }
                }
                bias(block);
            });
        }
        recycle(y);
        out
    }
}

/// One layer of a DConv residual branch.
struct DConvLayer {
    conv1: Conv,
    norm1: Affine,
    conv2: Conv,
    norm2: Affine,
    scale: Vec<f32>,
}

/// The DConv branch of `channels` at `{p}` (`{p}.layers.N.{0,1,3,4,6}`).
fn load_dconv(st: &mut State, p: &str, channels: usize, cfg: &DemucsConfig) -> Result<Vec<DConvLayer>> {
    let depth = cfg.dconv_depth.unsigned_abs() as usize;
    let hidden = (channels as f64 / cfg.dconv_comp) as usize;
    (0..depth)
        .map(|d| {
            let q = format!("{p}.layers.{d}");
            let dil = if cfg.dconv_depth > 0 { 1isize << d } else { 1 };
            let conv1 = Conv::load(
                st,
                &format!("{q}.0"),
                |_, k| (0..k as isize).map(|j| ((j - k as isize / 2) * dil, 0)).collect(),
                (1, 1),
            )?;
            if conv1.cout != hidden || conv1.cin != channels || conv1.taps.len().is_multiple_of(2) {
                bail!(
                    "{q}.0: {} -> {} channels with {} taps, expected {channels} -> {hidden} with an odd kernel",
                    conv1.cin,
                    conv1.cout,
                    conv1.taps.len()
                );
            }
            let conv2 = Conv::load(st, &format!("{q}.3"), |_, k| vec![(0, 0); k], (1, 1))?;
            if conv2.taps.len() != 1 || conv2.cout != 2 * channels || conv2.cin != hidden {
                bail!("{q}.3: not the expected 1x1 convolution");
            }
            Ok(DConvLayer {
                conv1,
                norm1: Affine::load(st, &format!("{q}.1"), hidden)?,
                conv2,
                norm2: Affine::load(st, &format!("{q}.4"), 2 * channels)?,
                scale: st.vec(&format!("{q}.6.scale"), channels)?,
            })
        })
        .collect()
}

/// `x += layer(x)` for every layer: each frequency is a sample of its own (convolutions along
/// time, GroupNorm over the channels and frames of that frequency).
fn dconv(layers: &[DConvLayer], x: &mut Grid) {
    for l in layers {
        let mut h = l.conv1.fwd(x, x.t, x.f);
        group_norm(&mut h.d, h.c, 1, x.f, &l.norm1);
        gelu_inplace(&mut h.d);
        let mut y = l.conv2.fwd(&h, x.t, x.f);
        group_norm(&mut y.d, y.c, 1, x.f, &l.norm2);
        let y = glu(&y.d, y.c);
        add_scaled(&mut x.d, &y, &l.scale);
        recycle(y);
    }
}

/// An encoder layer (`HEncLayer`).
struct Enc {
    conv: Conv,
    norm1: Option<Affine>,
    dconv: Option<Vec<DConvLayer>>,
    rewrite: Option<(Conv, Option<Affine>)>,
    freq: bool,
    stride: usize,
    kernel: usize,
    pad: usize,
    groups: usize,
}

impl Enc {
    fn load(st: &mut State, p: &str, freq: bool, norm: bool, cfg: &DemucsConfig) -> Result<Self> {
        let (kernel, stride) = (cfg.kernel_size, cfg.stride);
        let pad = kernel / 4;
        let along = |k: usize, lo: isize, f: bool| -> Vec<(isize, isize)> {
            (0..k as isize).map(|j| if f { (0, j - lo) } else { (j - lo, 0) }).collect()
        };
        let conv = Conv::load(
            st,
            &format!("{p}.conv"),
            |kf, kt| along(kf * kt, pad as isize, freq),
            if freq { (1, stride) } else { (stride, 1) },
        )?;
        if conv.taps.len() != kernel {
            bail!("{p}.conv: kernel {} instead of {kernel}", conv.taps.len());
        }
        let c = conv.cout;
        check_groups(p, norm, c, cfg.norm_groups)?;
        let ctx = cfg.context_enc as isize;
        let rewrite = if cfg.rewrite {
            let r = Conv::load(
                st,
                &format!("{p}.rewrite"),
                |kf, kt| {
                    let side = |k: usize| (0..k as isize).map(move |j| j - ctx);
                    if freq {
                        side(kf).flat_map(|df| side(kt).map(move |dt| (dt, df))).collect()
                    } else {
                        side(kt).map(|dt| (dt, 0)).collect()
                    }
                },
                (1, 1),
            )?;
            let side = 1 + 2 * cfg.context_enc;
            if r.taps.len() != if freq { side * side } else { side } || r.cout != 2 * c || r.cin != c {
                bail!("{p}.rewrite: not the expected convolution");
            }
            let n = norm.then(|| Affine::load(st, &format!("{p}.norm2"), 2 * c)).transpose()?;
            Some((r, n))
        } else {
            None
        };
        Ok(Self {
            norm1: norm.then(|| Affine::load(st, &format!("{p}.norm1"), c)).transpose()?,
            dconv: (cfg.dconv_mode & 1 != 0)
                .then(|| load_dconv(st, &format!("{p}.dconv"), c, cfg))
                .transpose()?,
            rewrite,
            conv,
            freq,
            stride,
            kernel,
            pad,
            groups: cfg.norm_groups,
        })
    }

    fn fwd(&self, x: &Grid) -> Grid {
        // Padded so that the output is the input's size over the stride (the time branch pads
        // its input on the right to a multiple of the stride first: zeros either way).
        let (to, fo) = if self.freq {
            (x.t, (x.f + 2 * self.pad - self.kernel) / self.stride + 1)
        } else {
            (x.t.div_ceil(self.stride), 1)
        };
        let mut y = self.conv.fwd(x, to, fo);
        if let Some(n) = &self.norm1 {
            group_norm(&mut y.d, y.c, self.groups, 1, n);
        }
        gelu_inplace(&mut y.d);
        if let Some(d) = &self.dconv {
            dconv(d, &mut y);
        }
        match &self.rewrite {
            Some((r, n)) => {
                let mut z = r.fwd(&y, y.t, y.f);
                if let Some(n) = n {
                    group_norm(&mut z.d, z.c, self.groups, 1, n);
                }
                Grid {
                    t: z.t,
                    f: z.f,
                    c: z.c / 2,
                    d: glu(&z.d, z.c),
                }
            }
            None => y,
        }
    }
}

/// A decoder layer (`HDecLayer`).
struct Dec {
    rewrite: Option<(Conv, Option<Affine>)>,
    dconv: Option<Vec<DConvLayer>>,
    conv_tr: ConvT,
    norm2: Option<Affine>,
    freq: bool,
    pad: usize,
    last: bool,
    groups: usize,
}

impl Dec {
    fn load(st: &mut State, p: &str, freq: bool, norm: bool, last: bool, cfg: &DemucsConfig) -> Result<Self> {
        let conv_tr = ConvT::load(st, &format!("{p}.conv_tr"), freq, cfg.stride)?;
        if conv_tr.k != cfg.kernel_size {
            bail!("{p}.conv_tr: kernel {} instead of {}", conv_tr.k, cfg.kernel_size);
        }
        let chin = conv_tr.lin.n_in;
        check_groups(p, norm, chin, cfg.norm_groups)?;
        check_groups(p, norm, conv_tr.cout, cfg.norm_groups)?;
        let ctx = cfg.context as isize;
        let rewrite = if cfg.rewrite {
            let r = Conv::load(
                st,
                &format!("{p}.rewrite"),
                |kf, kt| {
                    let side = |k: usize| (0..k as isize).map(move |j| j - ctx);
                    if freq {
                        side(kf).flat_map(|df| side(kt).map(move |dt| (dt, df))).collect()
                    } else {
                        side(kt).map(|dt| (dt, 0)).collect()
                    }
                },
                (1, 1),
            )?;
            let side = 1 + 2 * cfg.context;
            if r.taps.len() != if freq { side * side } else { side } || r.cout != 2 * chin || r.cin != chin {
                bail!("{p}.rewrite: not the expected convolution");
            }
            let n = norm.then(|| Affine::load(st, &format!("{p}.norm1"), 2 * chin)).transpose()?;
            Some((r, n))
        } else {
            None
        };
        Ok(Self {
            rewrite,
            dconv: (cfg.dconv_mode & 2 != 0)
                .then(|| load_dconv(st, &format!("{p}.dconv"), chin, cfg))
                .transpose()?,
            norm2: norm.then(|| Affine::load(st, &format!("{p}.norm2"), conv_tr.cout)).transpose()?,
            conv_tr,
            freq,
            pad: cfg.kernel_size / 4,
            last,
            groups: cfg.norm_groups,
        })
    }

    /// `x + skip` through the layer; the time branch's output is cut to `length`.
    fn fwd(&self, mut x: Grid, skip: &Grid, length: usize) -> Grid {
        add_inplace(&mut x.d, &skip.d);
        let mut y = match &self.rewrite {
            Some((r, n)) => {
                let mut z = r.fwd(&x, x.t, x.f);
                if let Some(n) = n {
                    group_norm(&mut z.d, z.c, self.groups, 1, n);
                }
                Grid {
                    t: z.t,
                    f: z.f,
                    c: z.c / 2,
                    d: glu(&z.d, z.c),
                }
            }
            None => x,
        };
        if let Some(d) = &self.dconv {
            dconv(d, &mut y);
        }
        let mut z = self.conv_tr.fwd(&y);
        if let Some(n) = &self.norm2 {
            group_norm(&mut z.d, z.c, self.groups, 1, n);
        }
        let c = z.c;
        let mut out = if self.freq {
            let fo = z.f - 2 * self.pad;
            let mut o = Grid::new(z.t, fo, c);
            for t in 0..z.t {
                o.d[t * fo * c..(t + 1) * fo * c].copy_from_slice(&z.d[(t * z.f + self.pad) * c..][..fo * c]);
            }
            o
        } else {
            assert!(self.pad + length <= z.t, "decoder output shorter than the encoder's input");
            Grid {
                t: length,
                f: 1,
                c,
                d: z.d[self.pad * c..(self.pad + length) * c].to_vec(),
            }
        };
        if !self.last {
            gelu_inplace(&mut out.d);
        }
        out
    }
}

// ---------------------------------------------------------------------------------------------
// The cross-domain transformer.

/// `create_sin_embedding` of the reference: `[length][dim]`, cosines then sines, in f32 as torch
/// computes them.
pub fn sin_embedding(length: usize, dim: usize, shift: usize, max_period: f64) -> Vec<f32> {
    let half = dim / 2;
    let mut out = vec![0f32; length * dim];
    for p in 0..length {
        for a in 0..half {
            let den = (max_period as f32).powf(a as f32 / (half as f32 - 1.0));
            let phase = (shift + p) as f32 / den;
            out[p * dim + a] = phase.cos();
            out[p * dim + half + a] = phase.sin();
        }
    }
    out
}

/// `create_2d_sin_embedding` of the reference for `height` frequencies and `width` frames, in
/// this module's layout `[width][height][dim]`: the first half of the channels encodes the frame
/// (sine, cosine interleaved), the second half the frequency.
pub fn sin_embedding_2d(dim: usize, height: usize, width: usize, max_period: f64) -> Vec<f32> {
    let d = dim / 2;
    let div: Vec<f32> = (0..d)
        .step_by(2)
        .map(|i| (i as f32 * (-(max_period.ln() / d as f64)) as f32).exp())
        .collect();
    let mut out = vec![0f32; width * height * dim];
    for w in 0..width {
        for h in 0..height {
            let o = &mut out[(w * height + h) * dim..][..dim];
            for (i, &dv) in div.iter().enumerate() {
                let (pw, ph) = (w as f32 * dv, h as f32 * dv);
                o[2 * i] = pw.sin();
                o[2 * i + 1] = pw.cos();
                o[d + 2 * i] = ph.sin();
                o[d + 2 * i + 1] = ph.cos();
            }
        }
    }
    out
}

/// A copy of `x` in a scratch buffer.
fn dup(x: &[f32]) -> Vec<f32> {
    let mut y = scratch(x.len());
    y.copy_from_slice(x);
    y
}

/// A normalization of the transformer over tokens `[n][c]`.
enum TNorm {
    Layer(Affine),
    /// `MyGroupNorm`: a GroupNorm over the whole sequence.
    Group(usize, Affine),
}

impl TNorm {
    fn load(st: &mut State, p: &str, c: usize, groups: usize) -> Result<Self> {
        let a = Affine::load(st, p, c)?;
        Ok(if groups > 0 {
            if !c.is_multiple_of(groups) {
                bail!("{p}: {c} channels in {groups} groups");
            }
            TNorm::Group(groups, a)
        } else {
            TNorm::Layer(a)
        })
    }
    fn apply(&self, d: &mut [f32], c: usize) {
        match self {
            TNorm::Layer(a) => layer_norm(d, c, a),
            TNorm::Group(g, a) => group_norm(d, c, *g, 1, a),
        }
    }
    fn of(&self, x: &[f32], c: usize) -> Vec<f32> {
        let mut y = dup(x);
        self.apply(&mut y, c);
        y
    }
}

/// `torch.nn.MultiheadAttention`: queries from one sequence, keys and values from another (or
/// the same).
struct Mha {
    q: Dense,
    kv: Dense,
    out: Dense,
    heads: usize,
}

/// Queries times keys from which [`Mha::fwd`] takes the blocked attention (a released model's
/// segment has 1344 and 2688 tokens; a query against every key, one at a time, below).
const BLOCKED_ATTENTION: usize = 256 * 256;

impl Mha {
    fn load(st: &mut State, p: &str, c: usize, heads: usize) -> Result<Self> {
        let (w, shape) = st.take(&format!("{p}.in_proj_weight"))?;
        if shape != [3 * c, c] {
            bail!("{p}.in_proj_weight: shape {shape:?}, expected [{}, {c}]", 3 * c);
        }
        let b = st.vec(&format!("{p}.in_proj_bias"), 3 * c)?;
        let (ow, oshape) = st.take(&format!("{p}.out_proj.weight"))?;
        if oshape != [c, c] {
            bail!("{p}.out_proj.weight: shape {oshape:?}");
        }
        Ok(Self {
            q: Dense::new(&w[..c * c], Some(b[..c].to_vec()), c, c)?,
            kv: Dense::new(&w[c * c..], Some(b[c..].to_vec()), 2 * c, c)?,
            out: Dense::new(&ow, Some(st.vec(&format!("{p}.out_proj.bias"), c)?), c, c)?,
            heads,
        })
    }

    /// `query` `[nq][c]` attending to `key` `[nk][c]`.
    fn fwd(&self, query: &[f32], key: &[f32], c: usize) -> Vec<f32> {
        let (nq, nk, heads) = (query.len() / c, key.len() / c, self.heads);
        let hd = c / heads;
        let mut q = self.q.fwd(query, nq);
        let kv = self.kv.fwd(key, nk);
        let pa = crate::prof::phase(3, "demucs attention");
        if nq * nk >= BLOCKED_ATTENTION {
            // The blocked attention of `sd::ops`: a task per head and 32 queries, the scores and
            // the weighted values as products on the GEMM tiles over blocks of 64 keys (16 x 16
            // with AVX-512), the softmax's exponentials at the vector width. It takes the keys
            // and the values apart, and scales the queries itself.
            let mut kh = scratch(nk * c);
            let mut vh = scratch(nk * c);
            for_chunks(&mut kh, c, nk > 64, |j, row| row.copy_from_slice(&kv[j * 2 * c..][..c]));
            for_chunks(&mut vh, c, nk > 64, |j, row| row.copy_from_slice(&kv[j * 2 * c + c..][..c]));
            let o = crate::sd::ops::attention_fast_cpu(&q, &kh, &vh, nq, nk, heads, hd);
            drop(pa);
            let y = self.out.fwd(&o, nq);
            for v in [q, kv, kh, vh] {
                recycle(v);
            }
            return y;
        }
        let scale = 1.0 / (hd as f32).sqrt();
        map_inplace(&mut q, |v| v * scale);
        // Keys and values per head, each head's rows together.
        let mut kh = scratch(nk * c);
        let mut vh = scratch(nk * c);
        for j in 0..nk {
            for h in 0..heads {
                kh[(h * nk + j) * hd..][..hd].copy_from_slice(&kv[j * 2 * c + h * hd..][..hd]);
                vh[(h * nk + j) * hd..][..hd].copy_from_slice(&kv[j * 2 * c + c + h * hd..][..hd]);
            }
        }
        let mut o = scratch(nq * c);
        // A block of queries per task; each (query, head) scores every key, then sums the values.
        const QB: usize = 4;
        for_chunks(&mut o, QB * c, nq > QB, |ci, block| {
            let mut sc = vec![0f32; nk];
            for (j, row) in block.chunks_mut(c).enumerate() {
                let qi = &q[(ci * QB + j) * c..][..c];
                for h in 0..heads {
                    dots(&qi[h * hd..(h + 1) * hd], &kh[h * nk * hd..(h + 1) * nk * hd], hd, &mut sc);
                    softmax_inplace(&mut sc);
                    weighted_values(&sc, &vh[h * nk * hd..(h + 1) * nk * hd], hd, hd, &mut row[h * hd..(h + 1) * hd]);
                }
            }
        });
        drop(pa);
        let y = self.out.fwd(&o, nq);
        for v in [q, kv, kh, vh, o] {
            recycle(v);
        }
        y
    }
}

/// A layer of the transformer: self attention (`MyTransformerEncoderLayer`) or cross attention
/// (`CrossTransformerEncoderLayer`), then the feed-forward.
struct TLayer {
    cross: bool,
    attn: Mha,
    lin1: Dense,
    lin2: Dense,
    norm1: TNorm,
    norm2: TNorm,
    /// The cross layer's norm before the feed-forward.
    norm3: Option<TNorm>,
    norm_out: Option<TNorm>,
    gamma1: Option<Vec<f32>>,
    gamma2: Option<Vec<f32>>,
    norm_first: bool,
    gelu: bool,
}

impl TLayer {
    fn load(st: &mut State, p: &str, c: usize, cross: bool, cfg: &DemucsConfig) -> Result<Self> {
        let attn = Mha::load(
            st,
            &format!("{p}.{}", if cross { "cross_attn" } else { "self_attn" }),
            c,
            cfg.t_heads,
        )?;
        let lin = |st: &mut State, n: &str| -> Result<Dense> {
            let (w, shape) = st.take(&format!("{p}.{n}.weight"))?;
            let [o, i] = *shape else { bail!("{p}.{n}.weight: shape {shape:?}") };
            Dense::new(&w, Some(st.vec(&format!("{p}.{n}.bias"), o)?), o, i)
        };
        let (lin1, lin2) = (lin(st, "linear1")?, lin(st, "linear2")?);
        if lin1.n_in != c || lin2.n_out != c || lin2.n_in != lin1.n_out {
            bail!(
                "{p}: feed-forward of {} -> {} -> {} for {c} channels",
                lin1.n_in,
                lin1.n_out,
                lin2.n_out
            );
        }
        let gamma = |st: &mut State, n: &str| cfg.t_layer_scale.then(|| st.vec(&format!("{p}.{n}.scale"), c)).transpose();
        Ok(Self {
            cross,
            attn,
            lin1,
            lin2,
            norm1: TNorm::load(st, &format!("{p}.norm1"), c, cfg.t_group_norm)?,
            norm2: TNorm::load(st, &format!("{p}.norm2"), c, cfg.t_group_norm)?,
            norm3: cross
                .then(|| TNorm::load(st, &format!("{p}.norm3"), c, cfg.t_group_norm))
                .transpose()?,
            norm_out: (cfg.t_norm_first && cfg.t_norm_out > 0)
                .then(|| TNorm::load(st, &format!("{p}.norm_out"), c, cfg.t_norm_out))
                .transpose()?,
            gamma1: gamma(st, "gamma_1")?,
            gamma2: gamma(st, "gamma_2")?,
            norm_first: cfg.t_norm_first,
            gelu: cfg.t_gelu,
        })
    }

    fn ff(&self, x: &[f32], c: usize) -> Vec<f32> {
        let n = x.len() / c;
        let mut h = self.lin1.fwd(x, n);
        if self.gelu {
            gelu_inplace(&mut h);
        } else {
            map_inplace(&mut h, |v| v.max(0.0));
        }
        let y = self.lin2.fwd(&h, n);
        recycle(h);
        y
    }

    fn residual(x: &mut [f32], y: &[f32], gamma: &Option<Vec<f32>>) {
        match gamma {
            Some(g) => add_scaled(x, y, g),
            None => add_inplace(x, y),
        }
    }

    /// `x` `[n][c]` through the layer; a cross layer attends to `other`.
    fn fwd(&self, mut x: Vec<f32>, other: Option<&[f32]>, c: usize) -> Vec<f32> {
        if self.norm_first {
            let a = match (self.cross, other) {
                (true, Some(k)) => {
                    let (hq, hk) = (self.norm1.of(&x, c), self.norm2.of(k, c));
                    let a = self.attn.fwd(&hq, &hk, c);
                    recycle(hq);
                    recycle(hk);
                    a
                }
                _ => {
                    let h = self.norm1.of(&x, c);
                    let a = self.attn.fwd(&h, &h, c);
                    recycle(h);
                    a
                }
            };
            Self::residual(&mut x, &a, &self.gamma1);
            recycle(a);
            let pre = if self.cross { self.norm3.as_ref().unwrap() } else { &self.norm2 };
            let h = pre.of(&x, c);
            let f = self.ff(&h, c);
            Self::residual(&mut x, &f, &self.gamma2);
            recycle(h);
            recycle(f);
            if let Some(n) = &self.norm_out {
                n.apply(&mut x, c);
            }
        } else {
            let a = match (self.cross, other) {
                (true, Some(k)) => self.attn.fwd(&x, k, c),
                _ => self.attn.fwd(&x, &x, c),
            };
            Self::residual(&mut x, &a, &self.gamma1);
            self.norm1.apply(&mut x, c);
            let f = self.ff(&x, c);
            Self::residual(&mut x, &f, &self.gamma2);
            self.norm2.apply(&mut x, c);
        }
        x
    }
}

/// `CrossTransformerEncoder` with the 1x1 convolutions that bring both branches to its width.
struct Transformer {
    /// (spectral, time) to the transformer's width and back, when `bottom_channels` is set.
    up: Option<(Dense, Dense)>,
    down: Option<(Dense, Dense)>,
    norm_in: Option<(TNorm, TNorm)>,
    layers: Vec<(TLayer, TLayer)>,
    dim: usize,
    max_period: f64,
    weight_pos: f32,
}

impl Transformer {
    fn load(st: &mut State, channels: usize, cfg: &DemucsConfig) -> Result<Self> {
        let conv1 = |st: &mut State, p: &str| -> Result<Dense> {
            let (w, shape) = st.take(&format!("{p}.weight"))?;
            let [o, i, 1] = *shape else { bail!("{p}.weight: shape {shape:?}") };
            Dense::new(&w, Some(st.vec(&format!("{p}.bias"), o)?), o, i)
        };
        let (up, down, dim) = if cfg.bottom_channels > 0 {
            let up = (conv1(st, "channel_upsampler")?, conv1(st, "channel_upsampler_t")?);
            let down = (conv1(st, "channel_downsampler")?, conv1(st, "channel_downsampler_t")?);
            for d in [&up.0, &up.1] {
                if d.n_in != channels || d.n_out != cfg.bottom_channels {
                    bail!("channel_upsampler: {} -> {} channels", d.n_in, d.n_out);
                }
            }
            for d in [&down.0, &down.1] {
                if d.n_out != channels || d.n_in != cfg.bottom_channels {
                    bail!("channel_downsampler: {} -> {} channels", d.n_in, d.n_out);
                }
            }
            (Some(up), Some(down), cfg.bottom_channels)
        } else {
            (None, None, channels)
        };
        if !dim.is_multiple_of(cfg.t_heads) || !dim.is_multiple_of(4) || dim < 8 {
            bail!("transformer width {dim} with {} heads", cfg.t_heads);
        }
        let p = "crosstransformer";
        let norm_in = if cfg.t_norm_in || cfg.t_norm_in_group > 0 {
            let g = if cfg.t_norm_in { 0 } else { cfg.t_norm_in_group };
            Some((
                TNorm::load(st, &format!("{p}.norm_in"), dim, g)?,
                TNorm::load(st, &format!("{p}.norm_in_t"), dim, g)?,
            ))
        } else {
            None
        };
        let parity = cfg.t_cross_first as usize;
        let layers = (0..cfg.t_layers)
            .map(|i| {
                let cross = i % 2 != parity;
                Ok((
                    TLayer::load(st, &format!("{p}.layers.{i}"), dim, cross, cfg)?,
                    TLayer::load(st, &format!("{p}.layers_t.{i}"), dim, cross, cfg)?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            up,
            down,
            norm_in,
            layers,
            dim,
            max_period: cfg.t_max_period,
            weight_pos: cfg.t_weight_pos_embed as f32,
        })
    }

    /// The spectral tokens `x` (`[t][f][c]`) and the time tokens `xt` (`[t][1][c]`) through the
    /// transformer, back at their own width.
    fn fwd(&self, x: &Grid, xt: &Grid) -> (Grid, Grid) {
        let c = self.dim;
        let (mut a, mut b) = match &self.up {
            Some((u, ut)) => (u.fwd(&x.d, x.rows()), ut.fwd(&xt.d, xt.rows())),
            None => (x.d.clone(), xt.d.clone()),
        };
        if let Some((n, nt)) = &self.norm_in {
            n.apply(&mut a, c);
            nt.apply(&mut b, c);
        }
        let add_pos = |v: &mut [f32], pos: &[f32]| {
            for (v, &p) in v.iter_mut().zip(pos) {
                *v += self.weight_pos * p;
            }
        };
        add_pos(&mut a, &sin_embedding_2d(c, x.f, x.t, self.max_period));
        add_pos(&mut b, &sin_embedding(xt.t, c, 0, self.max_period));
        for (l, lt) in &self.layers {
            if l.cross {
                let na = l.fwd(dup(&a), Some(&b), c);
                b = lt.fwd(b, Some(&a), c);
                a = na;
            } else {
                a = l.fwd(a, None, c);
                b = lt.fwd(b, None, c);
            }
        }
        let (a, b) = match &self.down {
            Some((d, dt)) => (d.fwd(&a, x.rows()), dt.fwd(&b, xt.rows())),
            None => (a, b),
        };
        (
            Grid {
                t: x.t,
                f: x.f,
                c: x.c,
                d: a,
            },
            Grid {
                t: xt.t,
                f: 1,
                c: xt.c,
                d: b,
            },
        )
    }
}

// ---------------------------------------------------------------------------------------------
// STFT.

/// The reference's spectrogram and its inverse (`spec.py`, `HTDemucs._spec` / `_ispec`):
/// `torch.stft` with a periodic Hann window of `nfft`, hop `nfft / 4`, `center=True` (reflect)
/// and `normalized=True`.
pub struct Stft {
    nfft: usize,
    hop: usize,
    window: Vec<f32>,
    fft: Fft,
}

/// `x` padded by reflection (without repeating the edge sample), as `F.pad(mode="reflect")`.
fn reflect_pad(x: &[f32], left: usize, right: usize) -> Vec<f32> {
    let n = x.len();
    assert!(left < n && right < n, "reflect padding needs more samples than the padding");
    let mut y = Vec::with_capacity(left + n + right);
    y.extend((0..left).map(|i| x[left - i]));
    y.extend_from_slice(x);
    y.extend((0..right).map(|i| x[n - 2 - i]));
    y
}

/// The reference's `pad1d(mode="reflect")`: an input no longer than the padding gets zeros on
/// the right first.
fn pad1d_reflect(x: &[f32], left: usize, right: usize) -> Vec<f32> {
    let n = x.len();
    let max_pad = left.max(right);
    if n <= max_pad {
        let extra = max_pad - n + 1;
        let extra_right = right.min(extra);
        let extra_left = extra - extra_right;
        let mut z = vec![0f32; extra_left];
        z.extend_from_slice(x);
        z.resize(extra_left + n + extra_right, 0.0);
        return reflect_pad(&z, left - extra_left, right - extra_right);
    }
    reflect_pad(x, left, right)
}

impl Stft {
    pub fn new(nfft: usize) -> Self {
        let window = (0..nfft)
            .map(|i| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / nfft as f64).cos()) as f32)
            .collect();
        Self {
            nfft,
            hop: nfft / 4,
            window,
            fft: Fft::new(nfft),
        }
    }

    /// Frames of a signal of `len` samples: `ceil(len / hop)`.
    pub fn frames(&self, len: usize) -> usize {
        len.div_ceil(self.hop)
    }

    /// `_spec`: the spectrogram of `x`, `frames(x.len())` frames of `nfft / 2` bins (the top bin
    /// dropped), as (real, imaginary) `[frame][bin]`. The signal is padded so that frame `i`
    /// is centered on sample `i * hop + hop / 2`.
    pub fn spec(&self, x: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let (n, hl) = (self.nfft, self.hop);
        let le = self.frames(x.len());
        let pad = hl / 2 * 3;
        let x = pad1d_reflect(x, pad, pad + le * hl - x.len());
        // torch.stft(center=True): n / 2 more on each side; the frames kept are 2..2 + le.
        let x = reflect_pad(&x, n / 2, n / 2);
        let bins = n / 2;
        let norm = 1.0 / (n as f32).sqrt();
        let mut re = vec![0f32; le * bins];
        let mut im = vec![0f32; le * bins];
        let (mut fr, mut fi) = (vec![0f32; n], vec![0f32; n]);
        for t in 0..le {
            let s = &x[(t + 2) * hl..][..n];
            for ((o, &v), &w) in fr.iter_mut().zip(s).zip(&self.window) {
                *o = v * w;
            }
            fi.fill(0.0);
            self.fft.run(&mut fr, &mut fi, false);
            for k in 0..bins {
                re[t * bins + k] = fr[k] * norm;
                im[t * bins + k] = fi[k] * norm;
            }
        }
        (re, im)
    }

    /// `_ispec`: the `length` samples of a spectrogram of `frames` frames of `nfft / 2` bins
    /// (`[frame][bin]`), the inverse of [`Stft::spec`].
    pub fn ispec(&self, re: &[f32], im: &[f32], frames: usize, length: usize) -> Vec<f32> {
        let (n, hl) = (self.nfft, self.hop);
        let bins = n / 2;
        assert_eq!(re.len(), frames * bins);
        let pad = hl / 2 * 3;
        // torch.istft over the frames with two empty ones on each side: frame `j` covers
        // `(j + 2) * hl ..` of the overlap-add, whose first `n / 2` samples `center` removes;
        // sample `i` of the result is at `n / 2 + pad + i`.
        let total = n + hl * (frames + 3);
        let mut ola = vec![0f32; total];
        let norm = 1.0 / (n as f32).sqrt();
        let (mut fr, mut fi) = (vec![0f32; n], vec![0f32; n]);
        for t in 0..frames {
            fr[0] = re[t * bins];
            fi[0] = 0.0;
            fr[bins] = 0.0;
            fi[bins] = 0.0;
            for k in 1..bins {
                let (a, b) = (re[t * bins + k], im[t * bins + k]);
                fr[k] = a;
                fi[k] = b;
                fr[n - k] = a;
                fi[n - k] = -b;
            }
            self.fft.run(&mut fr, &mut fi, true);
            for ((o, &v), &w) in ola[(t + 2) * hl..][..n].iter_mut().zip(&fr).zip(&self.window) {
                *o += v * norm * w;
            }
        }
        let start = n / 2 + pad;
        assert!(start + length <= total, "length beyond the spectrogram's frames");
        // The windows' squares over every frame (the empty ones included) that covers a sample.
        (0..length)
            .map(|i| {
                let p = start + i;
                let j0 = (p + 1).saturating_sub(n).div_ceil(hl);
                let j1 = (p / hl).min(frames + 3);
                let env: f32 = (j0..=j1).map(|j| self.window[p - j * hl]).map(|w| w * w).sum();
                ola[p] / env
            })
            .collect()
    }
}

// ---------------------------------------------------------------------------------------------
// One model.

/// A tensor of the forward pass, for comparison with the reference: `[c][f][t]` for the spectral
/// branch, `[c][t]` for the time branch and the output.
#[derive(Clone, Debug)]
pub struct Stage {
    pub name: String,
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

fn record(trace: &mut Option<&mut Vec<Stage>>, name: &str, g: &Grid) {
    let Some(tr) = trace else { return };
    let mut data = vec![0f32; g.d.len()];
    for t in 0..g.t {
        for f in 0..g.f {
            for c in 0..g.c {
                data[(c * g.f + f) * g.t + t] = g.d[(t * g.f + f) * g.c + c];
            }
        }
    }
    let shape = if g.f == 1 && name.starts_with('t') {
        vec![g.c, g.t]
    } else {
        vec![g.c, g.f, g.t]
    };
    tr.push(Stage {
        name: name.to_string(),
        shape,
        data,
    });
}

/// One `HTDemucs`.
struct Net {
    cfg: DemucsConfig,
    stft: Stft,
    enc: Vec<Enc>,
    tenc: Vec<Enc>,
    dec: Vec<Dec>,
    tdec: Vec<Dec>,
    /// `[bins after the first layer][channels]`, already times `emb_scale * freq_emb`.
    freq_emb: Option<Vec<f32>>,
    transformer: Option<Transformer>,
    params: usize,
}

impl Net {
    /// From the bytes of a `.th` file.
    fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if !crate::torch::is_torch_zip(bytes) {
            bail!("not a torch.save archive");
        }
        Self::load(bytes, &crate::torch::read_object(bytes)?)
    }

    fn load(bytes: &[u8], obj: &PyValue) -> Result<Self> {
        let klass = match obj.get("klass") {
            Some(PyValue::Global(g)) => g.as_str(),
            _ => bail!("not a Demucs checkpoint (no `klass`)"),
        };
        if klass != "demucs.htdemucs.HTDemucs" {
            bail!("model class {klass} is not implemented (only demucs.htdemucs.HTDemucs is: htdemucs, htdemucs_ft, htdemucs_6s)");
        }
        let cfg = DemucsConfig::from_kwargs(obj.get("args").unwrap_or(&PyValue::None), obj.get("kwargs").context("no `kwargs`")?)?;
        let mut st = State::new(bytes, obj.get("state").context("no `state`")?)?;
        let depth = cfg.depth;
        let mut enc = Vec::new();
        let mut tenc = Vec::new();
        let mut dec = Vec::new();
        let mut tdec = Vec::new();
        for i in 0..depth {
            let norm = i >= cfg.norm_starts;
            enc.push(Enc::load(&mut st, &format!("encoder.{i}"), true, norm, &cfg)?);
            tenc.push(Enc::load(&mut st, &format!("tencoder.{i}"), false, norm, &cfg)?);
            // The decoders are stored deepest first.
            let j = depth - 1 - i;
            dec.push(Dec::load(
                &mut st,
                &format!("decoder.{i}"),
                true,
                j >= cfg.norm_starts,
                j == 0,
                &cfg,
            )?);
            tdec.push(Dec::load(
                &mut st,
                &format!("tdecoder.{i}"),
                false,
                j >= cfg.norm_starts,
                j == 0,
                &cfg,
            )?);
        }
        let ch = cfg.audio_channels;
        if enc[0].conv.cin != 2 * ch || tenc[0].conv.cin != ch {
            bail!(
                "the first layers take {} and {} channels for {ch} audio channels",
                enc[0].conv.cin,
                tenc[0].conv.cin
            );
        }
        let outs = cfg.sources.len() * ch;
        if dec[depth - 1].conv_tr.cout != 2 * outs || tdec[depth - 1].conv_tr.cout != outs {
            bail!(
                "the last layers give {} and {} channels for {} sources",
                dec[depth - 1].conv_tr.cout,
                tdec[depth - 1].conv_tr.cout,
                cfg.sources.len()
            );
        }
        let out_c = |e: &Enc| e.rewrite.as_ref().map_or(e.conv.cout, |r| r.0.cout / 2);
        let freq_emb = if cfg.freq_emb != 0.0 && st.has("freq_emb.embedding.weight") {
            let (mut w, shape) = st.take("freq_emb.embedding.weight")?;
            let bins = cfg.nfft / 2 / cfg.stride;
            if shape != [bins, out_c(&enc[0])] {
                bail!("freq_emb.embedding.weight: shape {shape:?}");
            }
            // `ScaledEmbedding` times its scale, then the embedding's weight in the sum.
            let (es, fs) = (cfg.emb_scale as f32, cfg.freq_emb as f32);
            w.iter_mut().for_each(|v| *v = *v * es * fs);
            Some(w)
        } else {
            None
        };
        let bottom = out_c(&enc[depth - 1]);
        if out_c(&tenc[depth - 1]) != bottom {
            bail!("the two branches end with different widths");
        }
        let transformer = (cfg.t_layers > 0).then(|| Transformer::load(&mut st, bottom, &cfg)).transpose()?;
        let unused = st.unused();
        if !unused.is_empty() {
            bail!(
                "the checkpoint has {} tensors this implementation does not use (an option that is not implemented?): {}{}",
                unused.len(),
                unused.iter().take(6).copied().collect::<Vec<_>>().join(", "),
                if unused.len() > 6 { ", ..." } else { "" }
            );
        }
        Ok(Self {
            stft: Stft::new(cfg.nfft),
            params: st.params,
            cfg,
            enc,
            tenc,
            dec,
            tdec,
            freq_emb,
            transformer,
        })
    }

    /// `HTDemucs.forward` of one mix `[channel][sample]` (no longer than the training segment
    /// when the model uses it): `[source * channels + channel][sample]`.
    fn forward(&self, mix: &[Vec<f32>], mut trace: Option<&mut Vec<Stage>>) -> Result<Vec<Vec<f32>>> {
        let cfg = &self.cfg;
        let ch = cfg.audio_channels;
        if mix.len() != ch {
            bail!("{} channels given to a model of {ch}", mix.len());
        }
        let given = mix[0].len();
        if mix.iter().any(|c| c.len() != given) || given == 0 {
            bail!("the channels must have the same, non-zero length");
        }
        let length = if cfg.use_train_segment {
            if given > cfg.train_len {
                bail!(
                    "a segment of {given} samples is longer than the training segment ({})",
                    cfg.train_len
                );
            }
            cfg.train_len
        } else {
            given
        };
        let padded: Vec<Vec<f32>>;
        let mix = if length != given {
            padded = mix
                .iter()
                .map(|c| {
                    let mut v = c.clone();
                    v.resize(length, 0.0);
                    v
                })
                .collect();
            &padded
        } else {
            mix
        };
        let bins = cfg.nfft / 2;
        let frames = self.stft.frames(length);

        // The spectral input: real and imaginary parts as channels, normalized.
        let ps = crate::prof::phase(5, "demucs stft");
        let mut x = Grid::new(frames, bins, 2 * ch);
        for (c, m) in mix.iter().enumerate() {
            let (re, im) = self.stft.spec(m);
            for i in 0..frames * bins {
                x.d[i * 2 * ch + 2 * c] = re[i];
                x.d[i * 2 * ch + 2 * c + 1] = im[i];
            }
        }
        drop(ps);
        record(&mut trace, "spec", &x);
        let (mean, std) = mean_std(&x.d);
        map_inplace(&mut x.d, |v| (v - mean) / (1e-5 + std));
        // The time input.
        let mut xt = Grid::new(length, 1, ch);
        for (c, m) in mix.iter().enumerate() {
            for (i, &v) in m.iter().enumerate() {
                xt.d[i * ch + c] = v;
            }
        }
        let (meant, stdt) = mean_std(&xt.d);
        map_inplace(&mut xt.d, |v| (v - meant) / (1e-5 + stdt));

        let mut saved: Vec<Grid> = Vec::with_capacity(cfg.depth);
        let mut saved_t: Vec<Grid> = Vec::with_capacity(cfg.depth);
        let mut lengths_t = Vec::with_capacity(cfg.depth);
        for i in 0..cfg.depth {
            let src = saved_t.last().unwrap_or(&xt);
            lengths_t.push(src.t);
            let yt = self.tenc[i].fwd(src);
            record(&mut trace, &format!("tenc{i}"), &yt);
            saved_t.push(yt);
            let mut y = self.enc[i].fwd(saved.last().unwrap_or(&x));
            if i == 0
                && let Some(e) = &self.freq_emb
            {
                let (f, c) = (y.f, y.c);
                if e.len() != f * c {
                    bail!("frequency embedding of {} values for {f} bins of {c} channels", e.len());
                }
                for_chunks(&mut y.d, f * c, true, |_, row| {
                    for (v, &w) in row.iter_mut().zip(e) {
                        *v += w;
                    }
                });
            }
            record(&mut trace, &format!("enc{i}"), &y);
            saved.push(y);
        }
        drop(x);
        drop(xt);
        let mut x = saved.last().unwrap().clone();
        let mut xt = saved_t.last().unwrap().clone();
        if let Some(tr) = &self.transformer {
            (x, xt) = tr.fwd(&x, &xt);
            record(&mut trace, "transformer", &x);
            record(&mut trace, "ttransformer", &xt);
        }
        for i in 0..cfg.depth {
            let skip = saved.pop().unwrap();
            x = self.dec[i].fwd(x, &skip, 0);
            record(&mut trace, &format!("dec{i}"), &x);
            let skip = saved_t.pop().unwrap();
            xt = self.tdec[i].fwd(xt, &skip, lengths_t.pop().unwrap());
            record(&mut trace, &format!("tdec{i}"), &xt);
        }
        if x.t != frames || x.f != bins || xt.t != length {
            bail!(
                "the decoders returned {} x {} bins and {} samples for {frames} x {bins} and {length}",
                x.t,
                x.f,
                xt.t
            );
        }

        // Per stem and channel: the inverse STFT of the denormalized spectral output plus the
        // denormalized time output.
        let _ps = crate::prof::phase(5, "demucs stft");
        let n_out = cfg.sources.len() * ch;
        let slots: Vec<std::sync::Mutex<Vec<f32>>> = (0..n_out).map(|_| std::sync::Mutex::new(Vec::new())).collect();
        let (xr, xtr) = (&x, &xt);
        crate::pool::run(n_out, &|o| {
            let mut re = vec![0f32; frames * bins];
            let mut im = vec![0f32; frames * bins];
            for i in 0..frames * bins {
                re[i] = xr.d[i * xr.c + 2 * o] * std + mean;
                im[i] = xr.d[i * xr.c + 2 * o + 1] * std + mean;
            }
            let mut y = self.stft.ispec(&re, &im, frames, length);
            for (i, v) in y.iter_mut().enumerate() {
                *v += xtr.d[i * xtr.c + o] * stdt + meant;
            }
            y.truncate(given);
            *slots[o].lock().unwrap() = y;
        });
        Ok(slots.into_iter().map(|s| s.into_inner().unwrap()).collect())
    }
}

// ---------------------------------------------------------------------------------------------
// The public API.

/// How a model is loaded.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct DemucsOptions {
    /// Compute device (process-wide; set by the first model loaded).
    pub device: DevicePref,
    /// CPU worker threads (process-wide).
    pub threads: Option<usize>,
    /// Where the released checkpoints are downloaded (default: the hub cache).
    pub cache_dir: Option<PathBuf>,
}

impl Default for DemucsOptions {
    fn default() -> Self {
        Self {
            device: DevicePref::Auto,
            threads: None,
            cache_dir: None,
        }
    }
}

impl DemucsOptions {
    pub const KEYS: &'static [&'static str] = &["device", "threads", "cache_dir"];

    /// Sets an option by key (see [`DemucsOptions::KEYS`]).
    pub fn set(&mut self, key: &str, value: &str) -> Result<()> {
        match key {
            "device" => self.device = DevicePref::parse(value).with_context(|| format!("device: unknown device {value:?}"))?,
            "threads" => self.threads = Some(value.parse().with_context(|| format!("threads: {value:?}"))?),
            "cache_dir" => self.cache_dir = Some(PathBuf::from(value)),
            _ => bail!("unknown demucs option {key:?} (known: {})", Self::KEYS.join(", ")),
        }
        Ok(())
    }
}

/// How a track is separated (the arguments of the reference's `apply_model`).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
#[non_exhaustive]
pub struct SeparateOptions {
    /// Separations of the track delayed by different amounts (within half a second) to average;
    /// 0 (default) separates it once, as it is. The reference draws the delays at random; here
    /// they are spread evenly, delay `k` of `n` being `(2k + 1) / 2n` of the half second.
    pub shifts: usize,
    /// The delays to use instead, in samples (at most half a second each).
    pub shift_offsets: Option<Vec<usize>>,
    /// Cut the track into segments (default). Without it the track must fit one segment.
    pub split: bool,
    /// How much of a segment overlaps the next (default 0.25).
    pub overlap: f64,
    /// Segment length in seconds, at most the model's training segment (default: that one).
    pub segment: Option<f64>,
}

impl Default for SeparateOptions {
    fn default() -> Self {
        Self {
            shifts: 0,
            shift_offsets: None,
            split: true,
            overlap: 0.25,
            segment: None,
        }
    }
}

impl SeparateOptions {
    pub const KEYS: &'static [&'static str] = &["shifts", "split", "overlap", "segment"];

    /// Sets an option by key (see [`SeparateOptions::KEYS`]).
    pub fn set(&mut self, key: &str, value: &str) -> Result<()> {
        match key {
            "shifts" => self.shifts = value.parse().with_context(|| format!("shifts: {value:?}"))?,
            "split" => {
                self.split = match value {
                    "" | "1" | "true" | "yes" | "on" => true,
                    "0" | "false" | "no" | "off" => false,
                    _ => bail!("split: expected a boolean, got {value:?}"),
                }
            }
            "overlap" => self.overlap = value.parse().with_context(|| format!("overlap: {value:?}"))?,
            "segment" => self.segment = Some(value.parse().with_context(|| format!("segment: {value:?}"))?),
            _ => bail!("unknown separation option {key:?} (known: {})", Self::KEYS.join(", ")),
        }
        Ok(())
    }
}

/// What was loaded.
#[derive(Clone, Debug, Serialize, Default)]
#[non_exhaustive]
pub struct DemucsInfo {
    /// The model's name (`htdemucs`, ...) or the file's.
    pub name: String,
    /// The checkpoint files, one per model of the bag.
    pub files: Vec<PathBuf>,
    /// The stems, in output order.
    pub sources: Vec<String>,
    pub sample_rate: u32,
    pub channels: usize,
    /// The training segment in seconds.
    pub segment: f64,
    /// Models in the bag.
    pub models: usize,
    /// Per model, the weight of each of its stems in the average.
    pub weights: Vec<Vec<f32>>,
    /// Parameters over all models.
    pub params: usize,
    pub device: String,
    pub load_secs: f64,
}

/// The stems of a track.
#[derive(Clone, Debug)]
pub struct Stems {
    /// The stems' names, in order.
    pub sources: Vec<String>,
    pub sample_rate: u32,
    /// `[source][channel][sample]`, as long as [`Stems::mix`].
    pub stems: Vec<Vec<Vec<f32>>>,
    /// The mix as the model took it (`[channel][sample]`: its channel count, its rate).
    pub mix: Vec<Vec<f32>>,
}

impl Stems {
    /// The stem named `name`.
    pub fn get(&self, name: &str) -> Option<&[Vec<f32>]> {
        self.sources.iter().position(|s| s == name).map(|i| self.stems[i].as_slice())
    }

    /// The sum of every stem but `name` (the reference's `--two-stems`: `no_<name>`).
    pub fn without(&self, name: &str) -> Option<Vec<Vec<f32>>> {
        let skip = self.sources.iter().position(|s| s == name)?;
        let mut out = vec![vec![0f32; self.mix.first().map_or(0, |c| c.len())]; self.mix.len()];
        for (i, stem) in self.stems.iter().enumerate() {
            if i != skip {
                for (o, c) in out.iter_mut().zip(stem) {
                    for (a, &b) in o.iter_mut().zip(c) {
                        *a += b;
                    }
                }
            }
        }
        Some(out)
    }
}

/// A loaded Demucs model: one `HTDemucs`, or a bag of them.
pub struct Demucs {
    nets: Vec<Net>,
    weights: Vec<Vec<f32>>,
    info: DemucsInfo,
    cancel: Arc<AtomicBool>,
}

/// A bag of models as the reference's YAML files describe one.
#[derive(Clone, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct Bag {
    /// Signatures (or, in a local bag, file names without `.th`).
    pub models: Vec<String>,
    /// Per model, a weight per stem (all ones when absent).
    pub weights: Option<Vec<Vec<f32>>>,
    /// Overrides the models' training segment (seconds), where it is not longer.
    pub segment: Option<f64>,
}

/// Parses a bag description (`models: ['a', 'b']`, `weights: [[1., 0.], ...]`, `segment: 44`),
/// the flow-style subset of YAML the reference's files use.
pub fn parse_bag(text: &str) -> Result<Bag> {
    // Comments off, then `key: value` pairs, a value running until the next top-level key.
    let mut entries: Vec<(String, String)> = Vec::new();
    for line in text.lines() {
        let line = line.split('#').next().unwrap_or("");
        if line.trim().is_empty() {
            continue;
        }
        let top = !line.starts_with([' ', '\t', ']', '[']);
        match line.split_once(':') {
            Some((k, v)) if top && !k.contains(['[', ']', '\'', '"', ' ']) => entries.push((k.trim().to_string(), v.to_string())),
            _ => match entries.last_mut() {
                Some(e) => e.1.push_str(line),
                None => bail!("unexpected line {line:?}"),
            },
        }
    }
    let list = |v: &str| -> Result<Vec<String>> {
        let v = v.trim();
        let inner = v
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
            .with_context(|| format!("expected a [list], got {v:?}"))?;
        Ok(inner
            .split(',')
            .map(|s| s.trim().trim_matches(['\'', '"']).to_string())
            .filter(|s| !s.is_empty())
            .collect())
    };
    let mut bag = Bag::default();
    for (k, v) in &entries {
        match k.as_str() {
            "models" => bag.models = list(v)?,
            "weights" => {
                let v: String = v.chars().filter(|c| !c.is_whitespace()).collect();
                let inner = v
                    .strip_prefix("[[")
                    .and_then(|s| s.strip_suffix("]]").or_else(|| s.strip_suffix("],]")))
                    .with_context(|| format!("weights: expected a list of lists, got {v:?}"))?;
                let rows = inner
                    .split("],[")
                    .map(|r| {
                        r.split(',')
                            .filter(|s| !s.is_empty())
                            .map(|s| s.parse::<f32>().with_context(|| format!("weights: {s:?}")))
                            .collect::<Result<Vec<f32>>>()
                    })
                    .collect::<Result<Vec<_>>>()?;
                bag.weights = Some(rows);
            }
            "segment" => bag.segment = Some(v.trim().parse().with_context(|| format!("segment: {v:?}"))?),
            other => bail!("bag key {other:?} is not known (models, weights, segment)"),
        }
    }
    if bag.models.is_empty() {
        bail!("the bag names no models");
    }
    Ok(bag)
}

/// The released model named `name`: its bag.
pub fn named_bag(name: &str) -> Option<Bag> {
    let (_, sigs, per_stem) = MODELS.iter().find(|m| m.0 == name)?;
    Some(Bag {
        models: sigs.iter().map(|s| s.to_string()).collect(),
        weights: per_stem.then(|| {
            (0..sigs.len())
                .map(|i| (0..sigs.len()).map(|j| (i == j) as u8 as f32).collect())
                .collect()
        }),
        segment: None,
    })
}

/// Whether `spec` names a released model or one of their checkpoints' signatures.
pub fn is_model_name(spec: &str) -> bool {
    MODELS.iter().any(|m| m.0 == spec) || FILES.iter().any(|f| f.0 == spec)
}

/// The file name of the released checkpoint `sig`.
pub fn file_name(sig: &str) -> Option<String> {
    FILES.iter().find(|f| f.0 == sig).map(|(s, h)| format!("{s}-{h}.th"))
}

// The original releases, pinned by complete file digest. Cache listings
// need only stat each member. Loads also check the digest through the hub.
pub(crate) fn checkpoint(sig: &str) -> Option<(u64, &'static str)> {
    Some(match sig {
        "04573f0d" => (84_141_271, "f3cf25b222c4eed7cd49dd8b2c9597d50c18bd154090f7b919cfa5f93cf22c49"),
        "5c90dfd2" => (54_996_327, "34c22ccb381c6f9fdbf324f04e1e2fe21aaaf293f5ded163a162697ff9a02ddd"),
        "92cfc3b6" => (84_141_271, "ef3bcb9c8b40d14ae5d51b6db2587339cc12c6b77c0be151ce6d69002e087bf2"),
        "955717e8" => (84_141_911, "8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4"),
        "d12395a8" => (84_141_271, "e57c48e6b0e38af4f7118d7bd08c49f0a0c0edf7d09143bdd902ea0d237303e6"),
        "f7e0c4bc" => (84_141_271, "ba3fe64ae8ef66ac9a4857222ce48efbdc5eb3ad375cb79dd13debee5aaa4066"),
        _ => return None,
    })
}

pub(crate) fn cached_bytes(dir: &Path, spec: &str) -> Option<u64> {
    let check = |sig: &str| {
        let (size, _) = checkpoint(sig)?;
        let md = dir.join(file_name(sig)?).metadata().ok()?;
        (md.is_file() && md.len() == size).then_some(size)
    };
    if let Some((_, sigs, _)) = MODELS.iter().find(|m| m.0 == spec) {
        sigs.iter().map(|s| check(s)).sum()
    } else {
        check(spec)
    }
}

/// The released models whose checkpoints are all in `dir` (the cache's [`CACHE_FOLDER`]).
pub fn cached_models(dir: &Path) -> Vec<String> {
    MODELS
        .iter()
        .filter(|m| cached_bytes(dir, m.0).is_some())
        .map(|m| m.0.to_owned())
        .collect()
}

/// The released checkpoint `sig` in the cache. With the `hf` feature, fetch it
/// if needed and check its SHA-256.
pub fn fetch(sig: &str, cache_dir: Option<&Path>) -> Result<PathBuf> {
    let name = file_name(sig).with_context(|| format!("{sig}: not a released Hybrid Transformer Demucs checkpoint"))?;
    #[cfg(feature = "hf")]
    let dir = crate::hf::fetch_release(sig, cache_dir)?;
    #[cfg(not(feature = "hf"))]
    let dir = {
        let dir = crate::model_cache::root(cache_dir).join(CACHE_FOLDER);
        if cached_bytes(&dir, sig).is_none() {
            bail!(
                "{name}: missing or incomplete in {} (built without the `hf` feature)",
                dir.display()
            );
        }
        dir
    };
    Ok(dir.join(name))
}

/// The checkpoint files of `spec` and how they combine: a released model's name (`htdemucs`,
/// `htdemucs_ft`, `htdemucs_6s`) or one checkpoint's signature, fetched into the cache; a `.th`
/// file; or a `.yaml` bag whose models (`NAME.th` or `NAME-HASH.th`) are beside it.
pub fn resolve(spec: &str, cache_dir: Option<&Path>) -> Result<(String, Vec<PathBuf>, Bag)> {
    let p = Path::new(spec);
    if p.is_file() {
        let stem = p.file_stem().map_or_else(|| spec.to_string(), |s| s.to_string_lossy().into_owned());
        if p.extension().is_some_and(|e| e == "yaml" || e == "yml") {
            let text = String::from_utf8(crate::fsx::read(p)?).with_context(|| format!("{spec}: not UTF-8"))?;
            let bag = parse_bag(&text).with_context(|| spec.to_string())?;
            let dir = p.parent().unwrap_or(Path::new("."));
            let files = bag
                .models
                .iter()
                .map(|m| {
                    let exact = dir.join(format!("{m}.th"));
                    if exact.is_file() {
                        return Ok(exact);
                    }
                    if let Some(f) = file_name(m).map(|f| dir.join(f)).filter(|f| f.is_file()) {
                        return Ok(f);
                    }
                    bail!("{spec}: model {m} not found beside the bag ({m}.th)")
                })
                .collect::<Result<Vec<_>>>()?;
            return Ok((stem, files, bag));
        }
        let bag = Bag {
            models: vec![stem.clone()],
            ..Default::default()
        };
        return Ok((stem, vec![p.to_path_buf()], bag));
    }
    let bag = match named_bag(spec) {
        Some(b) => b,
        None if file_name(spec).is_some() => Bag {
            models: vec![spec.to_string()],
            ..Default::default()
        },
        None => bail!(
            "{spec}: not a checkpoint file, a bag (.yaml) or a known model ({})",
            MODELS.iter().map(|m| m.0).collect::<Vec<_>>().join(", ")
        ),
    };
    #[cfg(feature = "hf")]
    let files = {
        let dir = crate::hf::fetch_release(spec, cache_dir)?;
        bag.models.iter().map(|m| dir.join(file_name(m).unwrap())).collect()
    };
    #[cfg(not(feature = "hf"))]
    let files = bag.models.iter().map(|m| fetch(m, cache_dir)).collect::<Result<Vec<_>>>()?;
    Ok((spec.to_string(), files, bag))
}

/// The triangular window of a segment of `len` samples (`apply_model`'s `weight`): 1 up to the
/// middle and back down, over its maximum.
pub fn transition_window(len: usize) -> Vec<f32> {
    let half = len / 2;
    let max = (len - half).max(1) as f32;
    (1..=half).chain((1..=len - half).rev()).map(|i| i as f32 / max).collect()
}

impl Demucs {
    /// Loads `spec` (see [`resolve`]).
    pub fn load(spec: &str, opts: &DemucsOptions) -> Result<Self> {
        let (name, files, bag) = resolve(spec, opts.cache_dir.as_deref())?;
        Self::load_files(&name, &files, &bag, opts)
    }

    /// Loads one checkpoint file.
    pub fn load_file(path: &Path, opts: &DemucsOptions) -> Result<Self> {
        let name = path
            .file_stem()
            .map_or_else(|| "demucs".to_string(), |s| s.to_string_lossy().into_owned());
        let bag = Bag {
            models: vec![name.clone()],
            ..Default::default()
        };
        Self::load_files(&name, &[path.to_path_buf()], &bag, opts)
    }

    /// Loads the checkpoints of a bag (`files[i]` being `bag.models[i]`).
    pub fn load_files(name: &str, files: &[PathBuf], bag: &Bag, opts: &DemucsOptions) -> Result<Self> {
        let t0 = std::time::Instant::now();
        let mut nets = Vec::with_capacity(files.len());
        for f in files {
            let bytes = crate::fsx::read(f)?;
            nets.push(Net::from_bytes(&bytes).with_context(|| f.display().to_string())?);
        }
        let mut dm = Self::from_nets(name, nets, bag, opts)?;
        dm.info.files = files.to_vec();
        dm.info.load_secs = t0.elapsed().as_secs_f64();
        Ok(dm)
    }

    /// Loads checkpoints held in memory (the bytes of `.th` files; `checkpoints[i]` being
    /// `bag.models[i]`).
    pub fn load_bytes(name: &str, checkpoints: &[&[u8]], bag: &Bag, opts: &DemucsOptions) -> Result<Self> {
        let nets = checkpoints
            .iter()
            .enumerate()
            .map(|(i, b)| Net::from_bytes(b).with_context(|| format!("checkpoint {i}")))
            .collect::<Result<Vec<_>>>()?;
        Self::from_nets(name, nets, bag, opts)
    }

    fn from_nets(name: &str, mut nets: Vec<Net>, bag: &Bag, opts: &DemucsOptions) -> Result<Self> {
        let t0 = std::time::Instant::now();
        if nets.is_empty() {
            bail!("no checkpoints");
        }
        if let Some(n) = opts.threads {
            let mut o = crate::pool::options();
            o.threads = n;
            crate::pool::configure_with(o);
        }
        let gpu = crate::gpu::ensure(opts.device)?;
        let first = &nets[0].cfg;
        for n in &nets[1..] {
            if n.cfg.sources != first.sources || n.cfg.samplerate != first.samplerate || n.cfg.audio_channels != first.audio_channels {
                bail!("the models of the bag do not share their sources, sample rate and channels");
            }
        }
        let weights = match &bag.weights {
            Some(w) => {
                if w.len() != nets.len() || w.iter().any(|r| r.len() != first.sources.len()) {
                    bail!("the bag's weights are not one row of {} per model", first.sources.len());
                }
                for k in 0..first.sources.len() {
                    if w.iter().map(|r| r[k]).sum::<f32>() <= 0.0 {
                        bail!("the bag's weights for {} sum to zero", first.sources[k]);
                    }
                }
                w.clone()
            }
            None => vec![vec![1.0; first.sources.len()]; nets.len()],
        };
        if let Some(s) = bag.segment {
            // `BagOfModels`: the segment replaces each model's own where it is not longer.
            for n in &mut nets {
                if s.is_finite() && s > 0.0 && s <= n.cfg.segment {
                    n.cfg.segment = s;
                    n.cfg.train_len = (s * n.cfg.samplerate as f64) as usize;
                }
            }
        }
        let first = &nets[0].cfg;
        let info = DemucsInfo {
            name: name.to_string(),
            files: Vec::new(),
            sources: first.sources.clone(),
            sample_rate: first.samplerate,
            channels: first.audio_channels,
            segment: nets.iter().map(|n| n.cfg.segment).fold(f64::INFINITY, f64::min),
            models: nets.len(),
            weights: weights.clone(),
            params: nets.iter().map(|n| n.params).sum(),
            device: gpu.map_or("cpu".to_string(), |b| b.name().to_string()),
            load_secs: t0.elapsed().as_secs_f64(),
        };
        Ok(Self {
            nets,
            weights,
            info,
            cancel: Arc::new(AtomicBool::new(false)),
        })
    }

    pub fn info(&self) -> &DemucsInfo {
        &self.info
    }

    /// The configuration of model `i` of the bag.
    pub fn config(&self, i: usize) -> Option<&DemucsConfig> {
        self.nets.get(i).map(|n| &n.cfg)
    }

    /// The stems' names, in output order.
    pub fn sources(&self) -> &[String] {
        &self.info.sources
    }

    /// The model rate (44.1 kHz).
    pub fn sample_rate(&self) -> u32 {
        self.info.sample_rate
    }

    /// The model's channel count (2).
    pub fn channels(&self) -> usize {
        self.info.channels
    }

    /// A flag that stops a running [`Demucs::separate`] (it then fails with "cancelled").
    pub fn cancel_handle(&self) -> Arc<AtomicBool> {
        self.cancel.clone()
    }

    /// The mix as the model takes it: `channels` (`[channel][sample]` at `rate` Hz) brought to
    /// the model's channel count as the reference's `convert_audio_channels` does (a mono track
    /// on every channel, the first channels of a wider one, the mean for a mono model) and
    /// resampled to the model rate (torchaudio's `kaiser_best` filter; the reference uses
    /// julius' sinc resampler).
    pub fn prepare(&self, channels: &[Vec<f32>], rate: u32) -> Result<Vec<Vec<f32>>> {
        let want = self.channels();
        if channels.is_empty() || channels[0].is_empty() {
            bail!("the audio is empty: there is nothing to separate");
        }
        if channels.iter().any(|c| c.len() != channels[0].len()) {
            bail!("the channels have different lengths");
        }
        if channels.iter().flatten().any(|v| !v.is_finite()) {
            bail!("the audio contains NaN or infinite samples");
        }
        if rate == 0 {
            bail!("the sample rate is zero");
        }
        let conv: Vec<Vec<f32>> = if channels.len() == want {
            channels.to_vec()
        } else if want == 1 {
            let n = channels.len() as f32;
            vec![
                (0..channels[0].len())
                    .map(|i| channels.iter().map(|c| c[i]).sum::<f32>() / n)
                    .collect(),
            ]
        } else if channels.len() == 1 {
            vec![channels[0].clone(); want]
        } else if channels.len() > want {
            channels[..want].to_vec()
        } else {
            bail!("{} channels cannot become the model's {want}", channels.len());
        };
        let sr = self.sample_rate();
        Ok(if rate == sr {
            conv
        } else {
            conv.iter()
                .map(|c| crate::audio::resample_kaiser_best(c, rate as usize, sr as usize))
                .collect()
        })
    }

    /// Separates a track: `channels` (`[channel][sample]`) at `rate` Hz, any channel count (see
    /// [`Demucs::prepare`]). The stems come at the model rate, aligned with [`Stems::mix`].
    pub fn separate(&self, channels: &[Vec<f32>], rate: u32, o: &SeparateOptions) -> Result<Stems> {
        self.separate_with(channels, rate, o, &mut |_, _| {})
    }

    /// [`Demucs::separate`], `progress(done, total)` being called after each segment of each
    /// model and delay.
    pub fn separate_with(
        &self,
        channels: &[Vec<f32>],
        rate: u32,
        o: &SeparateOptions,
        progress: &mut dyn FnMut(usize, usize),
    ) -> Result<Stems> {
        self.separate_selected_with(channels, rate, o, &self.info.sources, progress)
    }

    /// Like [`Self::separate_with`], returning just the requested sources in
    /// the given order. Only run bag members that contribute to these stems.
    /// Use all sources for a complementary mix with [`Stems::without`].
    pub fn separate_selected_with(
        &self,
        channels: &[Vec<f32>],
        rate: u32,
        o: &SeparateOptions,
        sources: &[String],
        progress: &mut dyn FnMut(usize, usize),
    ) -> Result<Stems> {
        if sources.is_empty() {
            bail!("select at least one stem");
        }
        let mut selected = Vec::with_capacity(sources.len());
        for name in sources {
            let index = self
                .info
                .sources
                .iter()
                .position(|s| s == name)
                .with_context(|| format!("unknown stem {name:?}, choose from {}", self.info.sources.join(", ")))?;
            if selected.contains(&index) {
                bail!("duplicate stem {name:?}");
            }
            selected.push(index);
        }
        let mut plans = Vec::new();
        for (net, weights) in self.nets.iter().zip(&self.weights) {
            let mut plan = Plan::new(net, o)?;
            for (target, &source) in selected.iter().enumerate() {
                if weights[source] != 0.0 {
                    plan.outputs.push((target, source, weights[source]));
                }
            }
            if !plan.outputs.is_empty() {
                plans.push((net, plan));
            }
        }
        self.cancel.store(false, Ordering::Relaxed);
        // The segments' temporaries are reused from one to the next.
        let _scratch = ScratchScope::open();
        let mix = self.prepare(channels, rate)?;
        let length = mix[0].len();
        let ch = mix.len();
        // `Separator.separate_tensor`: normalized by the mono mix's mean and deviation.
        let mono: Vec<f32> = (0..length).map(|i| mix.iter().map(|c| c[i]).sum::<f32>() / ch as f32).collect();
        let (mean, std) = mean_std(&mono);
        let std = if std.is_finite() { std + 1e-8 } else { 1e-8 };
        let normed: Vec<Vec<f32>> = mix.iter().map(|c| c.iter().map(|v| (v - mean) / std).collect()).collect();

        let offsets = self.shift_offsets(o)?;
        let max_shift = (0.5 * self.sample_rate() as f64) as usize;
        let total: usize = plans
            .iter()
            .map(|(_, p)| match &offsets {
                Some(offs) => offs.iter().map(|off| p.segments(length + max_shift - off)).sum(),
                None => p.segments(length),
            })
            .sum();
        let mut done = 0;
        let ns = sources.len();
        // Move the first contributing model's channels straight into the
        // result. The released bags all have one contributor per stem.
        let mut out = vec![Vec::new(); ns * ch];
        let mut totals = vec![0f32; ns];
        for (net, plan) in &plans {
            let mut tick = || {
                done += 1;
                progress(done, total);
            };
            let res = match &offsets {
                None => self.apply(net, plan, &normed, 0, length, &mut tick)?,
                Some(offs) => {
                    // The track with half a second of silence on each side, separated from each
                    // delay on, the results aligned again and averaged.
                    let padded: Vec<Vec<f32>> = normed
                        .iter()
                        .map(|c| {
                            let mut v = vec![0f32; max_shift];
                            v.extend_from_slice(c);
                            v.resize(length + 2 * max_shift, 0.0);
                            v
                        })
                        .collect();
                    let mut acc = vec![vec![0f32; length]; plan.outputs.len() * ch];
                    for &off in offs {
                        let r = self.apply(net, plan, &padded, off, length + max_shift - off, &mut tick)?;
                        for (a, r) in acc.iter_mut().zip(&r) {
                            for (v, &x) in a.iter_mut().zip(&r[max_shift - off..]) {
                                *v += x;
                            }
                        }
                    }
                    let n = offs.len() as f32;
                    acc.iter_mut().flatten().for_each(|v| *v /= n);
                    acc
                }
            };
            let mut channels = res.into_iter();
            for &(k, _, weight) in &plan.outputs {
                totals[k] += weight;
                for dst in &mut out[k * ch..(k + 1) * ch] {
                    let mut src = channels.next().unwrap();
                    if dst.is_empty() {
                        if weight != 1.0 {
                            src.iter_mut().for_each(|x| *x *= weight);
                        }
                        *dst = src;
                    } else {
                        for (v, x) in dst.iter_mut().zip(src) {
                            *v += weight * x;
                        }
                    }
                }
            }
        }
        let mut it = out.into_iter();
        let stems = (0..ns)
            .map(|k| {
                (0..ch)
                    .map(|_| {
                        let mut v = it.next().unwrap();
                        v.iter_mut().for_each(|x| *x = *x / totals[k] * std + mean);
                        v
                    })
                    .collect()
            })
            .collect();
        Ok(Stems {
            sources: sources.to_vec(),
            sample_rate: self.sample_rate(),
            stems,
            mix,
        })
    }

    /// The delays of `o`, in samples; None without shifts.
    fn shift_offsets(&self, o: &SeparateOptions) -> Result<Option<Vec<usize>>> {
        let max_shift = (0.5 * self.sample_rate() as f64) as usize;
        match &o.shift_offsets {
            Some(v) if !v.is_empty() => {
                if v.iter().any(|&s| s > max_shift) {
                    bail!("shift_offsets: at most {max_shift} samples (half a second)");
                }
                Ok(Some(v.clone()))
            }
            _ if o.shifts > 0 => Ok(Some((0..o.shifts).map(|k| (2 * k + 1) * max_shift / (2 * o.shifts)).collect())),
            _ => Ok(None),
        }
    }

    /// `apply_model` of one model without shifts over `buf[..][start..start + length]`: cut into
    /// segments (each padded with its surroundings in `buf` to the segment length), the outputs
    /// weighted by the triangular window. `[source * channels + channel][length]`.
    fn apply(
        &self,
        net: &Net,
        plan: &Plan,
        buf: &[Vec<f32>],
        start: usize,
        length: usize,
        tick: &mut dyn FnMut(),
    ) -> Result<Vec<Vec<f32>>> {
        let ch = net.cfg.audio_channels;
        let n_out = plan.outputs.len() * ch;
        let total = buf[0].len();
        // A piece of `len` samples at `off` of the view, padded to `valid` around its middle
        // with what `buf` holds there (zeros beyond it), separated and trimmed again.
        let piece = |off: usize, len: usize, valid: usize| -> Result<Vec<Vec<f32>>> {
            if self.cancel.load(Ordering::Relaxed) {
                bail!("cancelled");
            }
            let delta = valid
                .checked_sub(len)
                .context("the track is longer than one segment (split is off)")?;
            let s = (start + off) as isize - (delta / 2) as isize;
            let e = s + valid as isize;
            let (cs, ce) = (s.max(0) as usize, (e.min(total as isize)) as usize);
            let padded: Vec<Vec<f32>> = buf
                .iter()
                .map(|c| {
                    let mut v = vec![0f32; (cs as isize - s) as usize];
                    v.extend_from_slice(&c[cs..ce]);
                    v.resize(valid, 0.0);
                    v
                })
                .collect();
            let mut y = net.forward(&padded, None)?;
            let mut piece = Vec::with_capacity(n_out);
            for &(_, source, _) in &plan.outputs {
                for c in &mut y[source * ch..(source + 1) * ch] {
                    piece.push(if delta == 0 {
                        std::mem::take(c)
                    } else {
                        c[delta / 2..delta / 2 + len].to_vec()
                    });
                }
            }
            Ok(piece)
        };
        if !plan.split {
            let valid = plan
                .valid
                .unwrap_or(if net.cfg.use_train_segment { net.cfg.train_len } else { length });
            let y = piece(0, length, valid)?;
            tick();
            return Ok(y);
        }
        let seg = plan.seg_len;
        let weight = transition_window(seg);
        let mut out = vec![vec![0f32; length]; n_out];
        let mut sum = vec![0f32; length];
        for off in (0..length).step_by(plan.stride) {
            let len = seg.min(length - off);
            let valid = plan
                .valid
                .unwrap_or(if net.cfg.use_train_segment { net.cfg.train_len } else { len });
            let y = piece(off, len, valid)?;
            for (o, y) in out.iter_mut().zip(&y) {
                for ((v, &x), &w) in o[off..off + len].iter_mut().zip(y).zip(&weight) {
                    *v += w * x;
                }
            }
            for (v, &w) in sum[off..off + len].iter_mut().zip(&weight) {
                *v += w;
            }
            tick();
        }
        for o in &mut out {
            for (v, &s) in o.iter_mut().zip(&sum) {
                *v /= s;
            }
        }
        Ok(out)
    }

    /// The tensors of one forward pass of model `model` of the bag over one segment (`mix`:
    /// `[channel][sample]` at the model rate, no longer than the training segment), in the
    /// reference's layouts, the last being the output (`out`: `[source * channels][sample]`).
    /// For checks against the reference.
    pub fn forward_stages(&self, model: usize, mix: &[Vec<f32>]) -> Result<Vec<Stage>> {
        let _scratch = ScratchScope::open();
        let net = self.nets.get(model).context("no such model in the bag")?;
        let mut stages = Vec::new();
        let y = net.forward(mix, Some(&mut stages))?;
        stages.push(Stage {
            name: "out".to_string(),
            shape: vec![y.len(), y[0].len()],
            data: y.concat(),
        });
        Ok(stages)
    }
}

/// How one model cuts a track for the given options.
struct Plan {
    /// (Index in the result, source channel group in this model, bag weight).
    outputs: Vec<(usize, usize, f32)>,
    split: bool,
    seg_len: usize,
    stride: usize,
    /// The length each piece is padded to when a segment length was asked for (the model then
    /// pads on to its training length itself).
    valid: Option<usize>,
}

impl Plan {
    fn new(net: &Net, o: &SeparateOptions) -> Result<Self> {
        let c = &net.cfg;
        if !o.overlap.is_finite() || !(0.0..1.0).contains(&o.overlap) {
            bail!("overlap must be in [0, 1), got {}", o.overlap);
        }
        let (seg_len, valid) = match o.segment {
            Some(s) => {
                if !s.is_finite() || s <= 0.0 {
                    bail!("segment must be positive, got {s}");
                }
                if s > c.segment {
                    bail!("segment {s} s is longer than the model was trained for ({} s)", c.segment);
                }
                let n = (c.samplerate as f64 * s) as usize;
                (n, Some(n))
            }
            None => (c.train_len, None),
        };
        let stride = ((1.0 - o.overlap) * seg_len as f64) as usize;
        if seg_len == 0 || stride == 0 {
            bail!("the segment is too short");
        }
        Ok(Self {
            outputs: Vec::new(),
            split: o.split,
            seg_len,
            stride,
            valid,
        })
    }

    /// Forward passes for a track of `length` samples.
    fn segments(&self, length: usize) -> usize {
        if self.split { length.div_ceil(self.stride) } else { 1 }
    }
}

/// The channels of an audio file at its own rate: WAV, or (with the `media` feature) any format
/// oxideav decodes.
pub fn load_audio(path: &Path) -> Result<(Vec<Vec<f32>>, u32)> {
    let bytes = crate::fsx::read(path)?;
    match crate::tts::read_wav_channels(&bytes) {
        Ok(a) => Ok(a),
        #[cfg(feature = "media")]
        Err(_) => crate::media::Media::new().decode_audio(path)?.to_channels(),
        #[cfg(not(feature = "media"))]
        Err(e) => Err(e.context(format!("{} (built without `media`: WAV only)", path.display()))),
    }
}

/// How samples beyond full scale are handled when a stem is written (the reference's
/// `prevent_clip`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum ClipMode {
    /// The whole stem scaled down when its peak is at or above full scale (the reference's
    /// default).
    #[default]
    Rescale,
    /// Samples clamped to +-0.99.
    Clamp,
    /// Written as they are.
    None,
}

impl ClipMode {
    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "rescale" => Self::Rescale,
            "clamp" => Self::Clamp,
            "none" => Self::None,
            _ => bail!("clip mode: rescale, clamp or none, got {s:?}"),
        })
    }
}

/// `channels` (`[channel][sample]`) interleaved, after `clip`.
pub fn interleave(channels: &[Vec<f32>], clip: ClipMode) -> Vec<f32> {
    let n = channels.first().map_or(0, |c| c.len());
    let scale = match clip {
        ClipMode::Rescale => {
            let peak = channels.iter().flatten().fold(0f32, |m, v| m.max(v.abs()));
            1.0 / (1.01 * peak).max(1.0)
        }
        _ => 1.0,
    };
    let mut out = Vec::with_capacity(n * channels.len());
    for i in 0..n {
        for c in channels {
            let v = c[i] * scale;
            out.push(if clip == ClipMode::Clamp { v.clamp(-0.99, 0.99) } else { v });
        }
    }
    out
}

/// A WAV file of `channels` (`[channel][sample]`): 32-bit float, or 16-bit PCM.
pub fn wav_bytes(channels: &[Vec<f32>], rate: u32, pcm16: bool, clip: ClipMode) -> Vec<u8> {
    let inter = interleave(channels, clip);
    if pcm16 {
        crate::tts::wav_bytes_channels(&inter, rate, channels.len() as u16)
    } else {
        crate::tts::wav_bytes_f32_channels(&inter, rate, channels.len() as u16)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A random `HTDemucs` of 30k parameters made by the reference package
    /// (`tools/ref_demucs.py tiny`: nfft 1024, depth 3, 4 channels, GroupNorm from the second
    /// layer on, two transformer layers of width 16), half-precision as the released files.
    #[cfg(has_test_data)]
    pub(crate) const TINY: &[u8] = include_bytes!("../tests/data/htdemucs_tiny.th");
    /// The reference's `apply_model` output for it on [`tiny_input`], every 1470th sample.
    #[cfg(has_test_data)]
    const TINY_REF: &str = include_str!("../tests/data/htdemucs_tiny.json");

    #[cfg(has_test_data)]
    pub(crate) fn tiny(bag: &Bag, n: usize) -> Demucs {
        let o = DemucsOptions {
            device: DevicePref::Cpu,
            ..Default::default()
        };
        Demucs::load_bytes("tiny", &vec![TINY; n], bag, &o).unwrap()
    }

    #[cfg(has_test_data)]
    fn single() -> Bag {
        Bag {
            models: vec!["tiny".into()],
            ..Default::default()
        }
    }

    /// The input of `tools/ref_demucs.py tiny`: two sines per channel, in f32 as torch makes them.
    #[cfg(has_test_data)]
    pub(crate) fn tiny_input(seconds: f64) -> Vec<Vec<f32>> {
        let n = (seconds * 44100.0) as usize;
        let w = |f: f64| (2.0 * std::f64::consts::PI * f) as f32;
        let t = |i: usize| i as f32 / 44100.0;
        vec![
            (0..n)
                .map(|i| 0.4 * (w(220.0) * t(i)).sin() + 0.2 * (w(1870.0) * t(i) + 1.0).sin())
                .collect(),
            (0..n)
                .map(|i| 0.3 * (w(331.0) * t(i) + 0.5).sin() + 0.1 * (w(5000.0) * t(i)).cos())
                .collect(),
        ]
    }

    #[cfg(has_test_data)]
    #[test]
    fn reads_the_checkpoint_without_running_it() {
        let obj = crate::torch::read_object(TINY).unwrap();
        assert!(matches!(obj.get("klass"), Some(PyValue::Global(g)) if g == "demucs.htdemucs.HTDemucs"));
        let kw = obj.get("kwargs").unwrap();
        // `Fraction(1, 2)` stays a call that is not evaluated (its arguments are the two integers
        // from Python 3.14 on, the string "1/2" before).
        assert!(matches!(kw.get("segment"), Some(PyValue::Call(g, a)) if g == "fractions.Fraction" && !a.is_empty()));
        assert_eq!(kw.get("nfft").and_then(|v| v.as_i64()), Some(1024));
        assert_eq!(kw.get("t_hidden_scale").and_then(|v| v.as_f64()), Some(2.0));
        let w = match obj.get("state").unwrap().get("encoder.0.conv.weight") {
            Some(PyValue::Tensor(t)) => t,
            other => panic!("{other:?}"),
        };
        assert_eq!((w.dtype, w.shape.as_slice()), ("F16", &[4usize, 4, 8, 1][..]));
        let cfg = DemucsConfig::from_kwargs(obj.get("args").unwrap(), kw).unwrap();
        assert_eq!(cfg.sources, ["drums", "bass", "other", "vocals"]);
        assert_eq!((cfg.depth, cfg.channels, cfg.bottom_channels, cfg.t_layers), (3, 4, 16, 2));
        assert_eq!((cfg.segment, cfg.train_len, cfg.samplerate), (0.5, 22050, 44100));
        let dm = tiny(&single(), 1);
        assert_eq!(dm.info().params, 29772);
        assert_eq!(dm.sources(), cfg.sources);
    }

    fn kwargs(extra: &[(&str, PyValue)]) -> PyValue {
        let mut d = vec![(
            PyValue::Str("sources".into()),
            PyValue::List(vec![PyValue::Str("a".into()), PyValue::Str("b".into())]),
        )];
        d.extend(extra.iter().map(|(k, v)| (PyValue::Str(k.to_string()), v.clone())));
        PyValue::Dict(d)
    }

    #[test]
    fn config_defaults_and_what_is_refused() {
        let none = PyValue::Tuple(Vec::new());
        let c = DemucsConfig::from_kwargs(&none, &kwargs(&[])).unwrap();
        assert_eq!((c.nfft, c.depth, c.channels, c.t_layers, c.t_heads), (4096, 4, 48, 5, 8));
        assert_eq!((c.train_len, c.segment), (441000, 10.0));
        let seg = |v| DemucsConfig::from_kwargs(&none, &kwargs(&[("segment", v)])).unwrap().train_len;
        assert_eq!(
            seg(PyValue::Call("fractions.Fraction".into(), vec![PyValue::Str("39/5".into())])),
            343980
        );
        assert_eq!(seg(PyValue::Float(7.8)), (7.8f64 * 44100.0) as usize);
        for (k, v, what) in [
            ("cac", PyValue::Bool(false), "cac=False"),
            ("t_emb", PyValue::Str("cape".into()), "t_emb"),
            ("t_sparse_self_attn", PyValue::Bool(true), "sparse"),
            ("multi_freqs", PyValue::List(vec![PyValue::Float(0.5)]), "multi_freqs"),
            ("depth", PyValue::Int(6), "merge"),
        ] {
            let e = DemucsConfig::from_kwargs(&none, &kwargs(&[(k, v)])).unwrap_err().to_string();
            assert!(e.contains(what), "{k}: {e}");
        }
        // Another class of the package is named in the error.
        let obj = PyValue::Dict(vec![(
            PyValue::Str("klass".into()),
            PyValue::Global("demucs.hdemucs.HDemucs".into()),
        )]);
        let e = Net::load(&[], &obj).err().unwrap().to_string();
        assert!(e.contains("demucs.hdemucs.HDemucs is not implemented"), "{e}");
        assert!(Net::from_bytes(b"not a checkpoint").is_err());
    }

    #[test]
    fn stft_known_values_and_round_trip() {
        let n = 64;
        let st = Stft::new(n);
        // A cosine on bin 5: a Hann window puts sqrt(n) / 4 on its bin and half of that beside it.
        let x: Vec<f32> = (0..1000)
            .map(|i| (2.0 * std::f64::consts::PI * 5.0 * i as f64 / n as f64).cos() as f32)
            .collect();
        let (re, im) = st.spec(&x);
        let frames = st.frames(x.len());
        assert_eq!((frames, re.len()), (63, 63 * 32));
        let mag = |t: usize, k: usize| re[t * 32 + k].hypot(im[t * 32 + k]);
        for t in [10, 30, 50] {
            assert!((mag(t, 5) - 2.0).abs() < 1e-4, "{}", mag(t, 5));
            assert!((mag(t, 4) - 1.0).abs() < 1e-4 && (mag(t, 6) - 1.0).abs() < 1e-4);
            assert!(mag(t, 9) < 1e-4);
        }
        // Frame t is centered on sample t * hop + hop / 2, so it starts 3 hops / 2 before
        // t * hop: the bin's phase is the cosine's at that sample.
        let ph = (im[10 * 32 + 5]).atan2(re[10 * 32 + 5]) as f64;
        let want = 2.0 * std::f64::consts::PI * 5.0 * (10.0 * 16.0 - 24.0) / 64.0;
        let d = (ph - want).rem_euclid(2.0 * std::f64::consts::PI);
        assert!(d.min(2.0 * std::f64::consts::PI - d) < 1e-3, "{ph} vs {want}");
        // The inverse gives the signal back (the top bin, dropped, holds nothing of it), for
        // lengths that are not multiples of the hop and shorter than the padding.
        for len in [1000usize, 1024, 37, 16] {
            let x: Vec<f32> = (0..len)
                .map(|i| (i as f32 * 0.3).sin() + 0.5 * (i as f32 * 1.1 + 1.0).cos())
                .collect();
            let (re, im) = st.spec(&x);
            let y = st.ispec(&re, &im, st.frames(len), len);
            assert_eq!(y.len(), len);
            // Away from the ends: the two frames `_spec` drops on each side are missing there.
            assert!(y.iter().all(|v| v.is_finite()));
            if len > 8 * 16 {
                // (also away from the frames that hold the reflection's kink, whose part on the
                // dropped top bin is lost)
                let err = (48..len - 64).fold(0f32, |m, i| m.max((x[i] - y[i]).abs()));
                assert!(err < 1e-4, "length {len}: {err}");
            }
        }
    }

    #[test]
    fn positional_embeddings() {
        let e = sin_embedding(5, 8, 0, 10000.0);
        assert_eq!(&e[..8], &[1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
        let near = |a: f32, b: f64| (a as f64 - b).abs() < 1e-6;
        // position 3: cos then sin of 3 / 10000^(a / 3)
        for a in 0..4 {
            let ph = 3.0 / 10000f64.powf(a as f64 / 3.0);
            assert!(near(e[3 * 8 + a], ph.cos()) && near(e[3 * 8 + 4 + a], ph.sin()));
        }
        assert!(near(sin_embedding(2, 8, 4, 10000.0)[8], 5f64.cos()));
        // 2-D, 16 channels: frame w in the first 8 (sin, cos pairs of w / 10000^(2i / 8)),
        // frequency h in the last 8; `[w][h][c]`.
        let (h, w) = (3, 4);
        let e = sin_embedding_2d(16, h, w, 10000.0);
        assert_eq!(e.len(), w * h * 16);
        for (wi, hi) in [(0, 0), (3, 2), (1, 2)] {
            let o = &e[(wi * h + hi) * 16..][..16];
            for i in 0..4 {
                let dv = 10000f64.powf(-(2.0 * i as f64) / 8.0);
                assert!(near(o[2 * i], (wi as f64 * dv).sin()) && near(o[2 * i + 1], (wi as f64 * dv).cos()));
                assert!(near(o[8 + 2 * i], (hi as f64 * dv).sin()) && near(o[8 + 2 * i + 1], (hi as f64 * dv).cos()));
            }
        }
    }

    #[test]
    fn transition_window_is_the_reference_triangle() {
        assert_eq!(transition_window(6), [1.0 / 3.0, 2.0 / 3.0, 1.0, 1.0, 2.0 / 3.0, 1.0 / 3.0]);
        assert_eq!(transition_window(5), [1.0 / 3.0, 2.0 / 3.0, 1.0, 2.0 / 3.0, 1.0 / 3.0]);
        let w = transition_window(343980);
        assert_eq!(
            (w.len(), w[0], w[171989], w[171990], w[343979]),
            (343980, 1.0 / 171990.0, 1.0, 1.0, 1.0 / 171990.0)
        );
        // Segments that advance by three quarters: the two windows over an overlap sum to the
        // same value everywhere in it (a linear crossfade).
        let stride = 257985;
        let s: Vec<f32> = (0..343980 - stride).map(|i| w[stride + i] + w[i]).collect();
        assert!(s.iter().all(|v| (v - s[0]).abs() < 1e-5));
    }

    #[test]
    fn bags_and_names() {
        let ft = "models: ['f7e0c4bc', 'd12395a8', '92cfc3b6', '04573f0d']\nweights: [\n  [1., 0., 0., 0.],\n  [0., 1., 0., 0.],\n  [0., 0., 1., 0.],\n  [0., 0., 0., 1.],\n]";
        assert_eq!(parse_bag(ft).unwrap(), named_bag("htdemucs_ft").unwrap());
        assert_eq!(parse_bag("models: ['955717e8']\n").unwrap(), named_bag("htdemucs").unwrap());
        let b = parse_bag("# a comment\nmodels: [a, \"b\"]\nsegment: 44\nweights: [[1, 2], [3, 4.5]]\n").unwrap();
        assert_eq!(
            (b.models, b.segment, b.weights),
            (
                vec!["a".to_string(), "b".into()],
                Some(44.0),
                Some(vec![vec![1.0, 2.0], vec![3.0, 4.5]])
            )
        );
        assert!(parse_bag("weights: [[1]]").is_err() && parse_bag("models: [a]\nother: 1").is_err());
        assert_eq!(file_name("955717e8").as_deref(), Some("955717e8-8726e21a.th"));
        assert!(is_model_name("htdemucs_6s") && is_model_name("5c90dfd2") && !is_model_name("mdx_extra"));
        assert!(named_bag("htdemucs_6s").unwrap().weights.is_none());
        // What is not a file, a bag or a released model says what is known.
        let e = resolve("hdemucs_mmi", None).unwrap_err().to_string();
        assert!(e.contains("htdemucs, htdemucs_ft, htdemucs_6s"), "{e}");
    }

    #[test]
    fn gelu_matches_the_exact_one() {
        let mut worst = 0f32;
        for i in -80000..80000 {
            let x = i as f32 * 1e-4;
            let (a, b) = (gelu(x), crate::sd::ops::gelu_erf(x));
            worst = worst.max((a - b).abs() / x.abs().max(1.0));
        }
        assert!(worst < 3e-7, "{worst}");
        assert_eq!((gelu(0.0), gelu(-40.0), gelu(40.0)), (0.0, 0.0, 40.0));
    }

    #[test]
    fn group_norm_per_sample_and_whole() {
        // 6 rows of 4 channels, 2 groups; `per` 3: rows 0 and 3, 1 and 4, 2 and 5 are samples.
        let x: Vec<f32> = (0..24).map(|i| ((i * 7) % 11) as f32 - 3.0).collect();
        let a = Affine {
            w: vec![1.0, 2.0, 0.5, 1.5],
            b: vec![0.0, 0.1, -0.2, 0.3],
        };
        for per in [1usize, 3] {
            let mut y = x.clone();
            group_norm(&mut y, 4, 2, per, &a);
            for key in 0..per {
                for g in 0..2 {
                    let idx: Vec<usize> = (0..6)
                        .filter(|r| r % per == key)
                        .flat_map(|r| (0..2).map(move |k| r * 4 + g * 2 + k))
                        .collect();
                    let n = idx.len() as f64;
                    let mean = idx.iter().map(|&i| x[i] as f64).sum::<f64>() / n;
                    let var = idx.iter().map(|&i| (x[i] as f64 - mean).powi(2)).sum::<f64>() / n;
                    for &i in &idx {
                        let want = (x[i] as f64 - mean) / (var + 1e-5).sqrt() * a.w[i % 4] as f64 + a.b[i % 4] as f64;
                        assert!((y[i] as f64 - want).abs() < 1e-5, "per {per}: {} vs {want}", y[i]);
                    }
                }
            }
        }
    }

    #[cfg(has_test_data)]
    #[test]
    fn tiny_model_matches_the_reference() {
        let r: serde_json::Value = serde_json::from_str(TINY_REF).unwrap();
        let x = tiny_input(r["seconds"].as_f64().unwrap());
        let dm = tiny(&single(), 1);
        // 0.8 s with a training segment of 0.5 s: three overlapping segments.
        let mut calls = Vec::new();
        let out = dm
            .separate_with(&x, 44100, &SeparateOptions::default(), &mut |d, t| calls.push((d, t)))
            .unwrap();
        assert_eq!(calls, [(1, 3), (2, 3), (3, 3)]);
        assert_eq!(
            (out.sample_rate, out.stems.len(), out.stems[0].len(), out.stems[0][0].len()),
            (44100, 4, 2, x[0].len())
        );
        assert_eq!(out.mix, x);
        let step = r["step"].as_u64().unwrap() as usize;
        let mut worst = 0f64;
        for (s, stem) in out.stems.iter().enumerate() {
            for (c, ch) in stem.iter().enumerate() {
                let want = r["samples"][s][c].as_array().unwrap();
                assert_eq!(want.len(), ch.len().div_ceil(step));
                for (v, w) in ch.iter().step_by(step).zip(want) {
                    worst = worst.max((*v as f64 - w.as_f64().unwrap()).abs());
                }
                let rms = (ch.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / ch.len() as f64).sqrt();
                let want = r["rms"][s][c].as_f64().unwrap();
                assert!(
                    (rms - want).abs() < 1e-5 * want.max(1e-3),
                    "stem {s} channel {c}: rms {rms} vs {want}"
                );
            }
        }
        // The reference's values are of the order of 0.03; f32 against f32.
        assert!(worst < 2e-5, "largest difference {worst}");
        assert_eq!(out.get("vocals").unwrap(), out.stems[3].as_slice());
        let rest = out.without("vocals").unwrap();
        let i = 12345;
        assert!((rest[1][i] - (out.stems[0][1][i] + out.stems[1][1][i] + out.stems[2][1][i])).abs() < 1e-6);
    }

    #[cfg(has_test_data)]
    #[test]
    fn bags_shifts_and_input_forms() {
        let x = tiny_input(0.6);
        let one = tiny(&single(), 1);
        let base = one.separate(&x, 44100, &SeparateOptions::default()).unwrap();
        // A bag of the same model twice, each giving half of the stems, is the model.
        let bag = Bag {
            models: vec!["a".into(), "b".into()],
            weights: Some(vec![vec![1.0, 0.0, 2.0, 0.0], vec![0.0, 1.0, 0.0, 0.5]]),
            segment: None,
        };
        let two = tiny(&bag, 2);
        assert_eq!((two.info().models, two.info().params), (2, 2 * one.info().params));
        let b = two.separate(&x, 44100, &SeparateOptions::default()).unwrap();
        let diff = |a: &Stems, b: &Stems| {
            a.stems
                .iter()
                .flatten()
                .flatten()
                .zip(b.stems.iter().flatten().flatten())
                .fold(0f32, |m, (x, y)| m.max((x - y).abs()))
        };
        assert!(diff(&base, &b) < 1e-6, "{}", diff(&base, &b));
        // Request both outputs of just the second network, in reverse order.
        // The shift passes and progress count should also omit the first one.
        let names = vec![b.sources[3].clone(), b.sources[1].clone()];
        for shifts in [0, 2] {
            let o = SeparateOptions {
                shifts,
                ..Default::default()
            };
            let mut all = 0;
            let mut some = 0;
            let full = two.separate_with(&x, 44100, &o, &mut |done, _| all = done).unwrap();
            let picked = two
                .separate_selected_with(&x, 44100, &o, &names, &mut |done, total| {
                    assert!(done <= total);
                    assert_eq!(2 * total, all);
                    some = done;
                })
                .unwrap();
            assert_eq!(some * 2, all);
            assert_eq!(picked.sources, names);
            assert_eq!(picked.stems, [full.stems[3].clone(), full.stems[1].clone()]);
        }
        for invalid in [vec![], vec!["unknown".into()], vec![names[0].clone(); 2]] {
            assert!(
                two.separate_selected_with(&x, 44100, &Default::default(), &invalid, &mut |_, _| panic!())
                    .is_err()
            );
        }
        // Shifts: deterministic, the delays spread over the half second; close to the plain run
        // but not it.
        let mut o = SeparateOptions {
            shifts: 2,
            ..Default::default()
        };
        let s1 = one.separate(&x, 44100, &o).unwrap();
        o.shift_offsets = Some(vec![5512, 16537]);
        let s2 = one.separate(&x, 44100, &o).unwrap();
        assert_eq!(diff(&s1, &s2), 0.0);
        let d = diff(&base, &s1);
        assert!(d > 1e-6 && d < 0.2, "{d}");
        assert!(s1.stems.iter().flatten().flatten().all(|v| v.is_finite()));
        // A mono track is put on both channels; the whole of a short one fits one segment.
        let mono = vec![x[0][..9000].to_vec()];
        let m = one.separate(&mono, 44100, &SeparateOptions::default()).unwrap();
        assert_eq!((m.mix.len(), m.mix[1].len(), m.stems[2][1].len()), (2, 9000, 9000));
        let whole = one
            .separate(
                &mono,
                44100,
                &SeparateOptions {
                    split: false,
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(diff(&m, &whole) < 1e-6);
        // Another rate is resampled to the model's.
        let half: Vec<Vec<f32>> = x.iter().map(|c| c.iter().step_by(2).copied().collect()).collect();
        let r = one.separate(&half, 22050, &SeparateOptions::default()).unwrap();
        assert!((r.mix[0].len() as isize - x[0].len() as isize).abs() <= 2);
        // What cannot run says so.
        let too_long = SeparateOptions {
            segment: Some(0.75),
            ..Default::default()
        };
        assert!(
            one.separate(&x, 44100, &too_long)
                .unwrap_err()
                .to_string()
                .contains("longer than the model was trained for")
        );
        let unsplit = SeparateOptions {
            split: false,
            ..Default::default()
        };
        assert!(one.separate(&x, 44100, &unsplit).is_err());
        assert!(one.separate(&[Vec::new(), Vec::new()], 44100, &SeparateOptions::default()).is_err());
        let o: SeparateOptions = serde_json::from_str(r#"{"shifts": 2, "overlap": 0.5, "segment": 0.25}"#).unwrap();
        assert_eq!((o.shifts, o.overlap, o.segment, o.split), (2, 0.5, Some(0.25), true));
        let quarter = one.separate(&x, 44100, &o).unwrap();
        assert!(diff(&base, &quarter) < 0.2);
    }

    #[test]
    fn writes_stems_as_the_reference_clips_them() {
        let ch = vec![vec![0.5f32, -2.0, 0.25], vec![1.0, 0.0, -0.5]];
        assert_eq!(interleave(&ch, ClipMode::None), [0.5, 1.0, -2.0, 0.0, 0.25, -0.5]);
        assert_eq!(interleave(&ch, ClipMode::Clamp), [0.5, 0.99, -0.99, 0.0, 0.25, -0.5]);
        let r = interleave(&ch, ClipMode::Rescale);
        assert!((r[2] + 1.0 / 1.01).abs() < 1e-6 && (r[0] - 0.5 / 2.02).abs() < 1e-6);
        // Below full scale nothing changes.
        let quiet = vec![vec![0.5f32, -0.9]];
        assert_eq!(interleave(&quiet, ClipMode::Rescale), [0.5, -0.9]);
        let (back, rate) = crate::tts::read_wav_channels(&wav_bytes(&ch, 44100, false, ClipMode::None)).unwrap();
        assert_eq!((back, rate), (ch.clone(), 44100));
        let (back, _) = crate::tts::read_wav_channels(&wav_bytes(&ch, 44100, true, ClipMode::Clamp)).unwrap();
        assert!((back[0][1] + 0.99).abs() < 1e-4 && (back[1][0] - 0.99).abs() < 1e-4 && back.len() == 2);
    }

    /// The C API over a checkpoint file: the same stems as the library, and the files.
    #[cfg(has_test_data)]
    #[test]
    #[cfg(all(feature = "capi", not(target_arch = "wasm32")))]
    fn c_api_separates_pcm_and_files() {
        use crate::capi::*;
        use std::ffi::{CStr, CString};
        let dir = crate::testdir::path("demucs-capi");
        std::fs::create_dir_all(&dir).unwrap();
        let ckpt = dir.join("tiny.th");
        std::fs::write(&ckpt, TINY).unwrap();
        let c = |s: &str| CString::new(s).unwrap();
        let x = tiny_input(0.3);
        let want = tiny(&single(), 1).separate(&x, 44100, &SeparateOptions::default()).unwrap();
        unsafe {
            assert!(oxi_separator_load(c("no-such-model").as_ptr(), std::ptr::null(), None, std::ptr::null_mut()).is_null());
            let s = oxi_separator_load(
                c(ckpt.to_str().unwrap()).as_ptr(),
                c("device=cpu").as_ptr(),
                None,
                std::ptr::null_mut(),
            );
            assert!(!s.is_null(), "{:?}", CStr::from_ptr(oxi_last_error()));
            let info = oxi_separator_info_json(s);
            let v: serde_json::Value = serde_json::from_str(CStr::from_ptr(info).to_str().unwrap()).unwrap();
            oxi_string_free(info);
            assert_eq!(v["sources"], serde_json::json!(["drums", "bass", "other", "vocals"]));
            assert_eq!(
                (v["sample_rate"].as_u64(), v["channels"].as_u64(), v["segment"].as_f64()),
                (Some(44100), Some(2), Some(0.5))
            );
            let inter = interleave(&x, ClipMode::None);
            let (mut out, mut n, mut frames, mut ch, mut rate) = (std::ptr::null_mut(), 0usize, 0usize, 0, 0);
            let rc = oxi_separate_pcm(
                s,
                inter.as_ptr(),
                x[0].len(),
                2,
                44100,
                std::ptr::null(),
                &mut out,
                &mut n,
                &mut frames,
                &mut ch,
                &mut rate,
            );
            assert_eq!((rc, frames, ch, rate, n), (0, x[0].len(), 2, 44100, 4 * 2 * x[0].len()));
            let got = std::slice::from_raw_parts(out, n);
            for (k, stem) in want.stems.iter().enumerate() {
                assert_eq!(&got[k * frames * 2..(k + 1) * frames * 2], interleave(stem, ClipMode::None));
            }
            oxi_audio_free(out, n);
            // Bad options are an error, not a default.
            let bad = c(r#"{"shift": 1}"#);
            assert_eq!(
                oxi_separate_pcm(
                    s,
                    inter.as_ptr(),
                    x[0].len(),
                    2,
                    44100,
                    bad.as_ptr(),
                    &mut out,
                    &mut n,
                    &mut frames,
                    &mut ch,
                    &mut rate
                ),
                -1
            );
            let wav = dir.join("in.wav");
            std::fs::write(&wav, wav_bytes(&x, 44100, false, ClipMode::None)).unwrap();
            let out_dir = dir.join("stems");
            let rc = oxi_separate_file(
                s,
                c(wav.to_str().unwrap()).as_ptr(),
                std::ptr::null(),
                c(out_dir.to_str().unwrap()).as_ptr(),
            );
            assert_eq!(rc, 0, "{:?}", CStr::from_ptr(oxi_last_error()));
            let (vocals, r) = crate::tts::read_wav_channels(&std::fs::read(out_dir.join("vocals.wav")).unwrap()).unwrap();
            assert_eq!((vocals, r), (want.stems[3].clone(), 44100));
            oxi_separator_cancel(s);
            oxi_separator_free(s);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The released `htdemucs`, when its checkpoint is in the cache (it is never downloaded
    /// here): `cargo test --release demucs -- --ignored`.
    #[test]
    #[ignore]
    #[cfg(feature = "hf")]
    fn released_htdemucs_separates_a_bass_line_from_a_hi_hat() {
        let path = crate::hf::cache_root().join(CACHE_FOLDER).join(file_name("955717e8").unwrap());
        if !path.is_file() {
            eprintln!("skipped: {} is not in the cache", path.display());
            return;
        }
        let o = DemucsOptions {
            device: DevicePref::Cpu,
            ..Default::default()
        };
        let dm = Demucs::load_file(&path, &o).unwrap();
        assert_eq!(dm.sources(), ["drums", "bass", "other", "vocals"]);
        assert_eq!((dm.info().params, dm.config(0).unwrap().train_len), (41_984_456, 343980));
        // 9 s: a bass line (55 Hz and harmonics) and noise bursts four times a second.
        let n = 9 * 44100;
        let mut s = 3u64;
        let (mut bass, mut hat) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for i in 0..n {
            let t = i as f64 / 44100.0;
            let f = 55.0 * (1.0 + (t * 2.0).floor() % 3.0 / 4.0);
            let env = (-(t * 2.0 % 1.0) * 3.0).exp();
            bass.push((0.4 * env * ((2.0 * std::f64::consts::PI * f * t).sin() + 0.3 * (4.0 * std::f64::consts::PI * f * t).sin())) as f32);
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let noise = (s >> 40) as f64 / (1u64 << 24) as f64 - 0.5;
            hat.push((0.5 * noise * (-(t * 4.0 % 1.0) * 40.0).exp()) as f32);
        }
        let mix: Vec<f32> = bass.iter().zip(&hat).map(|(a, b)| a + b).collect();
        let out = dm
            .separate(&[mix.clone(), mix.clone()], 44100, &SeparateOptions::default())
            .unwrap();
        let energy = |v: &[f32]| v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>();
        let err = |v: &[f32], want: &[f32]| v.iter().zip(want).map(|(a, b)| ((a - b) as f64).powi(2)).sum::<f64>();
        // Each part lands in its stem (within 10% of its energy), little is left elsewhere, and
        // the stems add up to the mix.
        let (b, d) = (out.get("bass").unwrap(), out.get("drums").unwrap());
        assert!(
            err(&b[0], &bass) < 0.1 * energy(&bass),
            "bass: {} of {}",
            err(&b[0], &bass),
            energy(&bass)
        );
        assert!(
            err(&d[0], &hat) < 0.1 * energy(&hat),
            "drums: {} of {}",
            err(&d[0], &hat),
            energy(&hat)
        );
        let sum: Vec<f32> = (0..n).map(|i| out.stems.iter().map(|s| s[0][i]).sum()).collect();
        assert!(
            err(&sum, &mix) < 0.02 * energy(&mix),
            "sum: {} of {}",
            err(&sum, &mix),
            energy(&mix)
        );
        assert!(energy(&out.get("vocals").unwrap()[0]) < 0.02 * energy(&mix));
    }
}
