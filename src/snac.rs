//! SNAC (Multi-Scale Neural Audio Codec, `hubertsiuzdak/snac_24khz`, `snac_32khz`, `snac_44khz`):
//! a waveform to codes of three or four codebooks at different rates (12, 23 and 47 Hz for the
//! 24 kHz model) and back. Orpheus TTS writes its audio tokens as 24 kHz codes (see
//! [`crate::tts`]) and reads reference clips (voice cloning) through the encoder.
//!
//! The decoder, as the `snac` Python package builds it (weight-normalized convolutions, folded
//! at load time):
//! - each codebook's entries are projected to the latent (`out_proj`, a 1x1 conv; precomputed
//!   per entry here) and repeated to the finest rate (`vq_strides`), the codebooks summed;
//! - a depthwise k7 conv and a 1x1 conv to `decoder_dim` channels;
//! - the 32 / 44 kHz models only: local windowed attention (`LocalAttention`);
//! - per decoder rate: Snake, a transposed conv (kernel 2 * stride) halving the channels, a
//!   noise block (`x + randn(t) * W x`) and three residual units (Snake, depthwise k7 conv with
//!   dilation 1 / 3 / 9, Snake, 1x1 conv);
//! - Snake, a k7 conv to one channel, tanh.
//!
//! The encoder ([`Snac::encode`]) mirrors it: a k7 conv from one channel to `encoder_dim`, per
//! encoder rate three residual units and a strided conv (kernel 2 * stride) doubling the
//! channels, local attention (32 / 44 kHz), a depthwise k7 conv; then residual vector
//! quantization: per codebook an average pool by its stride, a 1x1 projection to the 8-dim code
//! space, the nearest L2-normalized codebook entry (cosine), and the residual minus that entry's
//! `out_proj`. The input is right-padded with zeros to a multiple of the hop times
//! `lcm(vq_strides[0], attn_window_size)`, as the reference's `preprocess` does.
//!
//! Activations are `[time, channels]` row-major, so 1x1 convs and transposed convs are matmuls
//! through the shared driver (`model::linear`: SIMD kernels, GPU prefill backend where supported).
//! Weights are kept in f32 (exact) or bf16 ([`SnacOptions::f32_weights`]).
//!
//! The noise of the noise blocks is drawn per (seed, layer, absolute time step) rather than from
//! a running generator, so decoding overlapping windows (streaming) gives every sample the same
//! noise as a decode of the whole clip.

use crate::ggml::{GgmlType, GgufMatrix};
use crate::kernels::{ScratchScope, for_chunks, recycle, scratch};
use crate::model::{Lin, linear};
use crate::quant::PageVec;
use crate::safetensors::ModelFiles;
use anyhow::{Context, Result, bail};
use serde::Deserialize;
use std::ops::Range;
use std::path::Path;

fn d_true() -> bool {
    true
}

/// `f(row index, row)` over the `c`-wide rows of `y`, in parallel blocks of rows (one pool item
/// per row costs more than the work on short rows).
fn for_rows(y: &mut [f32], c: usize, f: impl Fn(usize, &mut [f32]) + Sync) {
    let rows = (16384 / c.max(1)).max(1);
    let par = y.len() > rows * c;
    for_chunks(y, rows * c, par, |b, block| {
        for (j, row) in block.chunks_mut(c).enumerate() {
            f(b * rows + j, row);
        }
    });
}

/// `config.json` of a SNAC checkpoint.
#[derive(Debug, Clone, Deserialize)]
#[non_exhaustive]
pub struct SnacConfig {
    pub sampling_rate: u32,
    pub encoder_dim: usize,
    pub encoder_rates: Vec<usize>,
    #[serde(default)]
    pub latent_dim: Option<usize>,
    pub decoder_dim: usize,
    pub decoder_rates: Vec<usize>,
    #[serde(default)]
    pub attn_window_size: Option<usize>,
    pub codebook_size: usize,
    pub codebook_dim: usize,
    pub vq_strides: Vec<usize>,
    #[serde(default = "d_true")]
    pub noise: bool,
    #[serde(default = "d_true")]
    pub depthwise: bool,
}

impl SnacConfig {
    pub fn load(dir: &Path) -> Result<Self> {
        let cfg: SnacConfig = crate::config::read_config_as(&dir.join("config.json")).context("parse SNAC config")?;
        if cfg.attn_window_size == Some(0) {
            bail!("SNAC config with attn_window_size 0");
        }
        if !cfg.depthwise {
            bail!("SNAC models without depthwise convolutions are not supported");
        }
        if cfg.codebook_size == 0 || cfg.codebook_dim == 0 {
            bail!("SNAC codebooks must have positive dimensions");
        }
        if cfg.vq_strides.is_empty() || cfg.decoder_rates.is_empty() {
            bail!("SNAC config without codebooks or decoder rates");
        }
        if cfg.encoder_rates.contains(&0) || cfg.decoder_rates.contains(&0) {
            bail!("SNAC encoder and decoder rates must be positive");
        }
        // (Each codebook's rate divides the frames: 4 2 1 at 24 kHz.)
        if cfg.vq_strides.contains(&0) {
            bail!("SNAC config with a vq stride of 0 ({:?})", cfg.vq_strides);
        }
        Ok(cfg)
    }
    pub fn latent_dim(&self) -> usize {
        self.latent_dim.unwrap_or(self.encoder_dim << self.encoder_rates.len())
    }
    /// Input samples per latent step (the product of the encoder rates: 512 at 24 kHz).
    pub fn hop(&self) -> usize {
        self.encoder_rates.iter().product()
    }
    /// What [`Snac::encode`] pads its input to a multiple of: the hop times
    /// `lcm(vq_strides[0], attn_window_size)`.
    pub fn pad_multiple(&self) -> usize {
        self.hop() * self.vq_strides[0] * self.frame_alignment()
    }

    /// Number of coarse frames in a whole number of local attention windows.
    fn frame_alignment(&self) -> usize {
        let a = self.vq_strides[0];
        let b = self.attn_window_size.unwrap_or(1);
        let gcd = |mut x: usize, mut y: usize| {
            while y != 0 {
                (x, y) = (y, x % y);
            }
            x
        };
        b / gcd(a, b)
    }

    /// Split only between both codebook and attention windows. Each pass
    /// sees enough of its neighbours for the same convolution inputs and
    /// rotary positions as a single pass. Keep equal lengths where possible
    /// so the large scratch buffers can be reused, including on the last pass.
    fn windows(&self, n: usize, spf: usize, context: usize, samples: usize) -> Option<impl Iterator<Item = Window>> {
        let s0 = self.vq_strides[0];
        let align = self.frame_alignment();
        let limit = samples / spf / align * align;
        let halo = context.max(crate::kernels::TN.div_ceil(s0)).next_multiple_of(align);
        if n <= limit || limit <= 2 * halo || self.vq_strides.iter().any(|&s| !s0.is_multiple_of(s)) {
            return None;
        }
        let count = (n - 2 * halo).div_ceil(limit - 2 * halo);
        let step = (n - 2 * halo).div_ceil(count).next_multiple_of(align);
        let width = step + 2 * halo;
        // Decode may end with a partial attention window. Keep it partial.
        let last = (n - width).next_multiple_of(align);
        Some((0..count).map(move |i| {
            let start = (i * step).min(last);
            let first = if i == 0 { 0 } else { i * step + halo };
            let end = if i + 1 == count { n } else { (i + 1) * step + halo };
            Window {
                read: start..(start + width).min(n),
                keep: first - start..end - start,
            }
        }))
    }
}

struct Window {
    /// Coarse frames in the clip, including the context on either side.
    read: Range<usize>,
    /// Coarse frames to keep, relative to `read`.
    keep: Range<usize>,
}

/// Whether `dir` holds a SNAC checkpoint (`config.json` with SNAC's fields).
pub fn is_snac(dir: &Path) -> bool {
    crate::fsx::read(&dir.join("config.json"))
        .ok()
        .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
        .is_some_and(|v| v.get("vq_strides").is_some() && v.get("decoder_rates").is_some())
}

/// How to load a SNAC decoder.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct SnacOptions {
    /// Keep the matmul weights in f32 (exact; default) rather than bf16 (faster, GPU-capable).
    pub f32_weights: bool,
}

impl Default for SnacOptions {
    fn default() -> Self {
        Self { f32_weights: true }
    }
}

/// The noise blocks' noise.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Noise {
    /// No noise (`x` unchanged), e.g. to compare against a reference with the noise disabled.
    Off,
    /// Gaussian noise keyed by this seed, the layer and the absolute time step.
    Seeded(u64),
}

/// A matrix of a 1x1 / transposed conv, with its bias.
struct Mat {
    w: Lin<'static>,
    b: Option<Vec<f32>>,
    n_out: usize,
    n_in: usize,
}

impl Mat {
    fn new(w: &[f32], n_out: usize, n_in: usize, b: Option<Vec<f32>>, f32w: bool) -> Result<Self> {
        debug_assert_eq!(w.len(), n_out * n_in);
        let w = if f32w {
            let bytes: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
            Lin::gguf(GgufMatrix::from_bytes(GgmlType::F32, &bytes, n_out, n_in)?)
        } else {
            let mut v = PageVec::<u16>::zeroed(w.len());
            for (o, &x) in v.iter_mut().zip(w) {
                *o = half::bf16::from_f32(x).to_bits();
            }
            Lin::bf16_owned(v)
        };
        Ok(Self { w, b, n_out, n_in })
    }

    fn project(&self, x: &[f32], t: usize) -> Vec<f32> {
        let mut y = scratch(t * self.n_out);
        linear(&self.w, self.n_out, self.n_in, x, t, &mut y);
        y
    }

    /// `x` `[t, n_in]` -> `[t, n_out]` (bias added).
    fn forward(&self, x: &[f32], t: usize) -> Vec<f32> {
        let mut y = self.project(x, t);
        if let Some(b) = &self.b {
            for_rows(&mut y, self.n_out, |_, r| {
                for (v, &bb) in r.iter_mut().zip(b) {
                    *v += bb;
                }
            });
        }
        y
    }
}

/// A depthwise k-tap conv (`groups == channels`, same padding), taps stored `[k][c]`.
struct Depthwise {
    w: Vec<f32>,
    b: Vec<f32>,
    c: usize,
    k: usize,
    dilation: usize,
}

/// The clip of row `ti` in a batch whose clips start at rows `off[..n]` (`off[n]`: the row count).
#[inline]
fn seg_of(off: &[usize], ti: usize) -> usize {
    if off.len() == 2 { 0 } else { off.partition_point(|&o| o <= ti) - 1 }
}

impl Depthwise {
    fn radius(&self) -> usize {
        self.k / 2 * self.dilation
    }

    fn forward(&self, x: &[f32], t: usize) -> Vec<f32> {
        self.forward_segs(x, &[0, t], None)
    }

    /// [`Depthwise::forward`] over clips laid end to end (rows `off[i]..off[i + 1]`), each
    /// padded on its own.
    fn forward_segs(&self, x: &[f32], off: &[usize], post: Option<&Snake>) -> Vec<f32> {
        let (c, k, d) = (self.c, self.k, self.dilation);
        let half = (k - 1) / 2 * d;
        let t = *off.last().unwrap();
        let mut y = scratch(t * c);
        for_rows(&mut y, c, |ti, out| {
            let s = seg_of(off, ti);
            depthwise_row(
                out,
                x,
                &self.w,
                &self.b,
                ti as isize - half as isize,
                d,
                off[s] as isize,
                off[s + 1] as isize,
            );
            if let Some(snake) = post {
                snake_rows(out, &snake.alpha, &snake.inv);
            }
        });
        y
    }
}

crate::kernels::wide_fn!(
    /// One output row of a depthwise conv: the bias, plus each tap's weights (`w` `[k][c]`) times
    /// the input row `first + j * d` where that row is inside the clip (`lo..hi`). At the CPU's
    /// vector width (16 channels a step with AVX-512, where the baseline build takes 4): the
    /// same products and sums, per channel in tap order.
    fn depthwise_row(out: &mut [f32], x: &[f32], w: &[f32], b: &[f32], first: isize, d: usize, lo: isize, hi: isize) = depthwise_row_body
);

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn depthwise_row_body(out: &mut [f32], x: &[f32], w: &[f32], b: &[f32], first: isize, d: usize, lo: isize, hi: isize) {
    let c = out.len();
    out.copy_from_slice(b);
    for (j, ws) in w.chunks(c).enumerate() {
        let src = first + (j * d) as isize;
        if src < lo || src >= hi {
            continue;
        }
        let xs = &x[src as usize * c..(src as usize + 1) * c];
        for ((o, &xv), &wv) in out.iter_mut().zip(xs).zip(ws) {
            *o += xv * wv;
        }
    }
}

/// Snake activation `x + sin(alpha x)^2 / (alpha + 1e-9)`, per channel.
struct Snake {
    alpha: Vec<f32>,
    inv: Vec<f32>,
}

impl Snake {
    fn new(alpha: Vec<f32>) -> Self {
        let inv = alpha.iter().map(|&a| 1.0 / (a + 1e-9)).collect();
        Self { alpha, inv }
    }
    /// Reuse the input when no residual needs it.
    fn inplace(&self, x: &mut [f32]) {
        let c = self.alpha.len();
        let par = x.len() > c;
        for_chunks(x, (8192 / c).max(1) * c, par, |_, block| snake_rows(block, &self.alpha, &self.inv));
    }

    /// `y = snake(x)`.
    fn apply(&self, x: &[f32]) -> Vec<f32> {
        let c = self.alpha.len();
        // (The copy is each task's own block: `x.to_vec()` copied a long clip's layer, hundreds
        // of megabytes, on the calling thread.)
        let mut y = scratch(x.len());
        let par = x.len() / c > 1;
        // Rows in groups, so small layers do not pay a pool round per row.
        let rows = (8192 / c).max(1);
        for_chunks(&mut y, rows * c, par, |i, block| {
            block.copy_from_slice(&x[i * rows * c..][..block.len()]);
            snake_rows(block, &self.alpha, &self.inv)
        });
        y
    }
}

crate::kernels::wide_fn!(
    /// Snake in place over rows of `alpha.len()` channels, at the CPU's vector width (the
    /// baseline x86-64 build has no vector rounding: [`sin_f32`] then costs a libm call per
    /// value).
    fn snake_rows(block: &mut [f32], alpha: &[f32], inv: &[f32]) = snake_rows_body
);

#[inline(always)]
fn snake_rows_body(block: &mut [f32], alpha: &[f32], inv: &[f32]) {
    for row in block.chunks_mut(alpha.len()) {
        for ((v, &a), &inv) in row.iter_mut().zip(alpha).zip(inv) {
            let s = sin_f32(a * *v);
            *v += inv * s * s;
        }
    }
}

/// `sin(x)` to within ~1 ulp of libm over the range Snake sees, branch-free so it vectorizes:
/// reduction by pi (three-part Cody-Waite) and an odd degree-11 polynomial on [-pi/2, pi/2].
#[inline(always)]
pub(crate) fn sin_f32(x: f32) -> f32 {
    const INV_PI: f32 = std::f32::consts::FRAC_1_PI;
    const P1: f32 = 3.140625;
    const P2: f32 = 9.670_257_6e-4;
    const P3: f32 = 6.277_115e-7;
    let k = (x * INV_PI).round();
    let r = ((x - k * P1) - k * P2) - k * P3;
    let r2 = r * r;
    let p = -2.505_210_8e-8f32;
    let p = p * r2 + 2.755_731_4e-6;
    let p = p * r2 - 1.984_127e-4;
    let p = p * r2 + 8.333_333e-3;
    let p = p * r2 - 1.666_666_7e-1;
    let s = r + r * r2 * p;
    // (-1)^k
    let odd = (k as i32) & 1;
    f32::from_bits(s.to_bits() ^ ((odd as u32) << 31))
}

struct ResUnit {
    snake1: Snake,
    conv: Depthwise,
    snake2: Snake,
    pw: Mat,
}

impl ResUnit {
    fn forward(&self, x: &mut [f32], t: usize) {
        self.forward_segs(x, &[0, t])
    }

    /// Over clips laid end to end (see [`Depthwise::forward_segs`]).
    fn forward_segs(&self, x: &mut [f32], off: &[usize]) {
        let a = self.snake1.apply(x);
        let b = self.conv.forward_segs(&a, off, Some(&self.snake2));
        recycle(a);
        let h = self.pw.project(&b, *off.last().unwrap());
        recycle(b);
        // Keep projection + bias in parentheses before the residual,
        // without writing and rereading the intermediate biased rows.
        let c = self.pw.n_out;
        if let Some(bias) = &self.pw.b {
            for_rows(x, c, |j, row| {
                for ((v, &y), &b) in row.iter_mut().zip(&h[j * c..]).zip(bias) {
                    *v += y + b;
                }
            });
        } else {
            crate::kernels::add_inplace(x, &h);
        }
        recycle(h);
    }
}

struct Block {
    snake: Snake,
    /// The transposed conv as a matmul: `[kernel * c_out, c_in]`, rows ordered (tap, out channel).
    up: Mat,
    up_bias: Vec<f32>,
    stride: usize,
    kernel: usize,
    pad: usize,
    out_pad: usize,
    c_out: usize,
    noise: Option<Mat>,
    res: Vec<ResUnit>,
}

impl Block {
    /// Clips laid end to end, `x` rows `off[i]..off[i + 1]` (`[t, c_in]`) for clip `i`, to
    /// `[t_out, c_out]` and the clips' output offsets; `t0[i]` is the absolute index of clip
    /// `i`'s first step at this block's input rate and `noise[i]` its noise.
    fn forward(&self, mut x: Vec<f32>, off: &[usize], t0: &[usize], layer: usize, noise: &[Noise]) -> (Vec<f32>, Vec<usize>) {
        let t = *off.last().unwrap();
        self.snake.inplace(&mut x);
        let taps = self.up.forward(&x, t); // [t, kernel * c_out]
        recycle(x);
        let (s, k, p, co) = (self.stride, self.kernel, self.pad, self.c_out);
        let mut out_off = Vec::with_capacity(off.len());
        out_off.push(0);
        for w in off.windows(2) {
            let n = w[1] - w[0];
            let n_out = if n == 0 { 0 } else { (n - 1) * s + k + self.out_pad - 2 * p };
            out_off.push(out_off.last().unwrap() + n_out);
        }
        let t_out = *out_off.last().unwrap();
        let mut y = scratch(t_out * co);
        // Gather: output step o takes tap (o + p - i * s) of every input step i it overlaps.
        for_rows(&mut y, co, |row, out| {
            let sg = seg_of(&out_off, row);
            let (o, base, n) = (row - out_off[sg], off[sg], off[sg + 1] - off[sg]);
            // A kernel of 2*stride has two taps for each phase. At a
            // clip boundary only the first or last input contributes.
            let q = o + p;
            let i = q / s;
            let hi = ((base + i) * k + q % s) * co;
            if i == 0 || i == n {
                let r = if i == 0 { hi } else { hi - s * co };
                for ((v, &b), &a) in out.iter_mut().zip(&self.up_bias).zip(&taps[r..]) {
                    *v = b + a;
                }
            } else {
                let lo = hi - s * co;
                for (((v, &b), &a), &d) in out.iter_mut().zip(&self.up_bias).zip(&taps[lo..]).zip(&taps[hi..]) {
                    *v = b + a + d;
                }
            }
        });
        recycle(taps);
        if let Some(nm) = &self.noise
            && noise.iter().any(|n| *n != Noise::Off)
        {
            let lin = nm.forward(&y, t_out);
            for_rows(&mut y, co, |row, out| {
                let sg = seg_of(&out_off, row);
                let Noise::Seeded(seed) = noise[sg] else { return };
                let n = gaussian(seed, layer as u64, (t0[sg] * s + row - out_off[sg]) as u64);
                for (v, &l) in out.iter_mut().zip(&lin[row * co..(row + 1) * co]) {
                    *v += n * l;
                }
            });
            recycle(lin);
        }
        for r in &self.res {
            r.forward_segs(&mut y, &out_off);
        }
        (y, out_off)
    }
}

/// A standard normal draw keyed by `(seed, layer, step)` (SplitMix64 hashing, Box-Muller).
fn gaussian(seed: u64, layer: u64, step: u64) -> f32 {
    let mix = |mut z: u64| {
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    };
    let h = mix(seed
        .wrapping_add(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(mix(layer.wrapping_mul(0x1000_0000_01b3) ^ step)));
    let u1 = ((h >> 40) as f64 + 0.5) / (1u64 << 24) as f64;
    let u2 = ((h & 0xff_ffff) as f64) / (1u64 << 24) as f64;
    ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
}

/// Local multi-head self-attention (`snac.attention.LocalMHA`), residual: LayerNorm, attention
/// within non-overlapping windows of `window` steps (64-dim heads, rotary positions restarting at
/// 0 in every window, no mask), output projection, plus the input. The reference needs the length
/// to be a multiple of the window; here a shorter last window attends within itself.
struct LocalAttention {
    norm_w: Vec<f32>,
    norm_b: Vec<f32>,
    qkv: Mat,
    out: Mat,
    /// Rotary inverse frequencies (`rel_pos.inv_freq`, half the head size).
    inv_freq: Vec<f32>,
    window: usize,
    c: usize,
}

const HEAD_DIM: usize = 64;

impl LocalAttention {
    fn load(files: &ModelFiles, p: &str, c: usize, window: usize, f32w: bool) -> Result<Self> {
        let get = |n: &str, len: usize| -> Result<Vec<f32>> {
            let v = files.f32(&format!("{p}.{n}"))?;
            if v.len() != len {
                bail!("{p}.{n}: {} values, expected {len}", v.len());
            }
            Ok(v)
        };
        if !c.is_multiple_of(HEAD_DIM) {
            bail!("{p}: {c} channels are not a multiple of the {HEAD_DIM}-dim heads");
        }
        let inv_freq = if files.has(&format!("{p}.rel_pos.inv_freq")) {
            get("rel_pos.inv_freq", HEAD_DIM / 2)?
        } else {
            (0..HEAD_DIM / 2)
                .map(|i| 1.0 / 10000f32.powf((2 * i) as f32 / HEAD_DIM as f32))
                .collect()
        };
        Ok(Self {
            norm_w: get("norm.weight", c)?,
            norm_b: get("norm.bias", c)?,
            qkv: Mat::new(&get("to_qkv.weight", 3 * c * c)?, 3 * c, c, None, f32w)?,
            out: Mat::new(&get("to_out.weight", c * c)?, c, c, None, f32w)?,
            inv_freq,
            window,
            c,
        })
    }

    /// `x` `[t, c]` in place.
    fn forward(&self, x: &mut [f32], t: usize) {
        let c = self.c;
        let mut h = x.to_vec();
        for_rows(&mut h, c, |_, r| {
            let mean = r.iter().map(|&v| v as f64).sum::<f64>() / c as f64;
            let var = r.iter().map(|&v| (v as f64 - mean) * (v as f64 - mean)).sum::<f64>() / c as f64;
            let inv = 1.0 / (var + 1e-5).sqrt();
            for ((v, &w), &b) in r.iter_mut().zip(&self.norm_w).zip(&self.norm_b) {
                *v = ((*v as f64 - mean) * inv) as f32 * w + b;
            }
        });
        let mut qkv = self.qkv.forward(&h, t); // [t, 3c]: q heads, k heads, v heads
        let w = self.window;
        let heads = c / HEAD_DIM;
        let half = HEAD_DIM / 2;
        // Rotary embedding of q and k by the position within the window (rotate_half layout).
        for_rows(&mut qkv, 3 * c, |ti, row| {
            let pos = (ti % w) as f32;
            for hd in 0..2 * heads {
                let v = &mut row[hd * HEAD_DIM..(hd + 1) * HEAD_DIM];
                for i in 0..half {
                    let (s, co) = (pos * self.inv_freq[i]).sin_cos();
                    let (a, b) = (v[i], v[i + half]);
                    v[i] = a * co - b * s;
                    v[i + half] = b * co + a * s;
                }
            }
        });
        // Per (window, head): `[w, 64]` outputs.
        let windows = t.div_ceil(w);
        let scale = 1.0 / (HEAD_DIM as f32).sqrt();
        let mut blocks = vec![0f32; windows * heads * w * HEAD_DIM];
        for_chunks(&mut blocks, w * HEAD_DIM, true, |job, out| {
            let (wi, hd) = (job / heads, job % heads);
            let (t0, t1) = (wi * w, ((wi + 1) * w).min(t));
            let col = |j: usize, part: usize| &qkv[j * 3 * c + part * c + hd * HEAD_DIM..j * 3 * c + part * c + (hd + 1) * HEAD_DIM];
            let mut s = vec![0f32; t1 - t0];
            for (i, o) in (t0..t1).zip(out.chunks_mut(HEAD_DIM)) {
                let q = col(i, 0);
                let mut mx = f32::NEG_INFINITY;
                for (j, sj) in (t0..t1).zip(s.iter_mut()) {
                    *sj = crate::kernels::dot(q, col(j, 1)) * scale;
                    mx = mx.max(*sj);
                }
                let mut sum = 0f32;
                for v in s.iter_mut() {
                    *v = (*v - mx).exp();
                    sum += *v;
                }
                for (j, &pj) in (t0..t1).zip(&s) {
                    for (a, &b) in o.iter_mut().zip(col(j, 2)) {
                        *a += pj * b;
                    }
                }
                let inv = 1.0 / sum;
                for a in o.iter_mut() {
                    *a *= inv;
                }
            }
        });
        let mut att = vec![0f32; t * c];
        for_rows(&mut att, c, |ti, row| {
            let (wi, i) = (ti / w, ti % w);
            for hd in 0..heads {
                let b = ((wi * heads + hd) * w + i) * HEAD_DIM;
                row[hd * HEAD_DIM..(hd + 1) * HEAD_DIM].copy_from_slice(&blocks[b..b + HEAD_DIM]);
            }
        });
        let y = self.out.forward(&att, t);
        crate::kernels::add_inplace(x, &y);
    }
}

/// A strided conv (`kernel = 2 * stride`, padding `ceil(stride / 2)`) as a matmul over gathered
/// input windows: weights `[c_out, kernel * c_in]`, columns ordered (tap, in channel).
struct StridedConv {
    w: Mat,
    stride: usize,
    kernel: usize,
    pad: usize,
    c_in: usize,
}

impl StridedConv {
    fn load(files: &ModelFiles, p: &str, stride: usize) -> Result<Self> {
        let (w, shape) = wn(files, p)?;
        let [co, ci, k] = shape[..] else {
            bail!("{p}: expected a conv kernel [out, in, k], got {shape:?}")
        };
        if k != 2 * stride {
            bail!("{p}: kernel {k} for stride {stride}");
        }
        let mut r = vec![0f32; w.len()];
        for o in 0..co {
            for i in 0..ci {
                for j in 0..k {
                    r[o * k * ci + j * ci + i] = w[(o * ci + i) * k + j];
                }
            }
        }
        Ok(Self {
            w: Mat::new(&r, co, k * ci, Some(bias(files, p, co)?), true)?,
            stride,
            kernel: k,
            pad: stride.div_ceil(2),
            c_in: ci,
        })
    }

    /// `x` `[t, c_in]` -> `[t_out, c_out]`.
    fn forward(&self, x: &[f32], t: usize) -> (Vec<f32>, usize) {
        let (s, k, p, ci) = (self.stride, self.kernel, self.pad, self.c_in);
        let t_out = (t + 2 * p - k) / s + 1;
        let mut cols = scratch(t_out * k * ci);
        for_rows(&mut cols, k * ci, |o, row| {
            // Valid taps form a contiguous run of channel rows.
            let left = p.saturating_sub(o * s);
            let start = (o * s).saturating_sub(p);
            let n = (k - left).min(t - start);
            row[..left * ci].fill(0.);
            row[left * ci..(left + n) * ci].copy_from_slice(&x[start * ci..(start + n) * ci]);
            row[(left + n) * ci..].fill(0.);
        });
        let y = self.w.forward(&cols, t_out);
        recycle(cols);
        (y, t_out)
    }
}

/// One encoder rate: three residual units, Snake, the strided conv.
struct EncBlock {
    res: Vec<ResUnit>,
    snake: Snake,
    down: StridedConv,
}

/// Unit vectors and their squared f32 lengths. Reuse the latter across
/// all frames. After rounding the lengths need not be exactly one.
struct Codebook {
    rows: Vec<f32>,
    squared: Vec<f32>,
}

impl Codebook {
    fn new(mut rows: Vec<f32>, d: usize) -> Self {
        let mut squared = Vec::with_capacity(rows.len() / d);
        for row in rows.chunks_exact_mut(d) {
            let n = row.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
            for v in row.iter_mut() {
                *v /= n;
            }
            squared.push(row.iter().map(|v| v * v).sum());
        }
        Self { rows, squared }
    }

    /// Minimize |e|² - 2 e.c + |c|² in reference order. A tie takes the first entry.
    fn nearest(&self, e: &mut [f32]) -> u32 {
        let norm = e.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
        for x in e.iter_mut() {
            *x /= norm;
        }
        let e2 = e.iter().map(|x| x * x).sum::<f32>();
        let (mut best, mut distance) = (0, f32::INFINITY);
        let mut visit = |k: usize, dot: f32| {
            let dist = e2 - 2.0 * dot + self.squared[k];
            if dist < distance {
                (best, distance) = (k as u32, dist);
            }
        };
        // All three published codecs use eight dimensions.
        if let Ok(v) = <&[f32; 8]>::try_from(&*e) {
            for (k, row) in self.rows.as_chunks::<8>().0.iter().enumerate() {
                visit(k, v.iter().zip(row).map(|(a, b)| a * b).sum());
            }
        } else {
            for (k, row) in self.rows.chunks_exact(e.len()).enumerate() {
                visit(k, e.iter().zip(row).map(|(a, b)| a * b).sum());
            }
        }
        best
    }
}

/// The encoder half of a SNAC checkpoint and the quantizers' input side (f32 weights).
struct Encoder {
    /// First conv, 1 -> `encoder_dim` channels, taps `[k][c]`.
    conv_in: Vec<f32>,
    conv_in_b: Vec<f32>,
    conv_in_k: usize,
    blocks: Vec<EncBlock>,
    attn: Option<LocalAttention>,
    conv_out: Depthwise,
    /// Per codebook: `in_proj` (latent -> code dim) and the L2-normalized codebook.
    in_proj: Vec<Mat>,
    codebooks: Vec<Codebook>,
}

impl Encoder {
    fn load(files: &ModelFiles, cfg: &SnacConfig) -> Result<Self> {
        let (w, shape) = wn(files, "encoder.block.0")?;
        let [c0, 1, k] = shape[..] else {
            bail!("encoder input conv: shape {shape:?}")
        };
        let mut conv_in = vec![0f32; k * c0];
        for ch in 0..c0 {
            for j in 0..k {
                conv_in[j * c0 + ch] = w[ch * k + j];
            }
        }
        let conv_in_b = bias(files, "encoder.block.0", c0)?;
        let mut c = c0;
        let mut blocks = Vec::new();
        for (bi, &s) in cfg.encoder_rates.iter().enumerate() {
            let p = format!("encoder.block.{}.block", bi + 1);
            let mut res = Vec::new();
            for (j, dil) in [1, 3, 9].into_iter().enumerate() {
                let rp = format!("{p}.{j}.block");
                res.push(ResUnit {
                    snake1: snake(files, &format!("{rp}.0"), c)?,
                    conv: depthwise(files, &format!("{rp}.1"), dil)?,
                    snake2: snake(files, &format!("{rp}.2"), c)?,
                    pw: pointwise(files, &format!("{rp}.3"), true, true)?,
                });
            }
            let snake = snake(files, &format!("{p}.3"), c)?;
            let down = StridedConv::load(files, &format!("{p}.4"), s)?;
            if down.c_in != c {
                bail!("{p}.4: {} input channels, expected {c}", down.c_in);
            }
            c = down.w.n_out;
            blocks.push(EncBlock { res, snake, down });
        }
        if c != cfg.latent_dim() {
            bail!("encoder: {c} output channels, latent_dim {}", cfg.latent_dim());
        }
        let mut next = cfg.encoder_rates.len() + 1;
        let attn = match cfg.attn_window_size {
            Some(w) => {
                next += 1;
                Some(LocalAttention::load(files, &format!("encoder.block.{}", next - 1), c, w, true)?)
            }
            None => None,
        };
        let conv_out = depthwise(files, &format!("encoder.block.{next}"), 1)?;
        let mut in_proj = Vec::new();
        let mut codebooks = Vec::new();
        for i in 0..cfg.vq_strides.len() {
            let p = format!("quantizer.quantizers.{i}");
            let projection = pointwise(files, &format!("{p}.in_proj"), true, true)?;
            if projection.n_in != cfg.latent_dim() || projection.n_out != cfg.codebook_dim {
                bail!("{p}: unexpected input projection shape");
            }
            in_proj.push(projection);
            let cb = files.f32(&format!("{p}.codebook.weight"))?;
            codebooks.push(Codebook::new(cb, cfg.codebook_dim));
        }
        Ok(Self {
            conv_in,
            conv_in_b,
            conv_in_k: k,
            blocks,
            attn,
            conv_out,
            in_proj,
            codebooks,
        })
    }

    /// Work back from a latent interval to its input, in samples.
    fn context(&self) -> usize {
        let mut r = self.conv_out.radius() + self.attn.as_ref().map_or(0, |a| a.window - 1);
        for b in self.blocks.iter().rev() {
            let d = &b.down;
            r = r * d.stride + d.pad.max(d.kernel - d.stride - d.pad);
            r += b.res.iter().map(|u| u.conv.radius()).sum::<usize>();
        }
        r + self.conv_in_k / 2
    }

    /// The latent `[t, latent]` of `audio` (its length a multiple of the hop).
    fn latent(&self, audio: &[f32]) -> (Vec<f32>, usize) {
        let (c, k) = (self.conv_in_b.len(), self.conv_in_k);
        let half = (k - 1) / 2;
        let mut t = audio.len();
        let mut x = scratch(t * c);
        for_rows(&mut x, c, |ti, out| {
            out.copy_from_slice(&self.conv_in_b);
            for j in 0..k {
                let src = ti as isize + j as isize - half as isize;
                if src < 0 || src >= t as isize {
                    continue;
                }
                let a = audio[src as usize];
                for (o, &w) in out.iter_mut().zip(&self.conv_in[j * c..(j + 1) * c]) {
                    *o += a * w;
                }
            }
        });
        for b in &self.blocks {
            for r in &b.res {
                r.forward(&mut x, t);
            }
            b.snake.inplace(&mut x);
            let (out, steps) = b.down.forward(&x, t);
            recycle(x);
            (x, t) = (out, steps);
        }
        if let Some(a) = &self.attn {
            a.forward(&mut x, t);
        }
        let z = self.conv_out.forward(&x, t);
        recycle(x);
        (z, t)
    }
}

/// A loaded SNAC codec (decoder, and the encoder when the checkpoint has it).
pub struct Snac {
    pub cfg: SnacConfig,
    /// Per codebook: `[codebook_size, latent]`, each entry through `out_proj` (bias included).
    tables: Vec<Vec<f32>>,
    conv_in: Depthwise,
    proj_in: Mat,
    attn: Option<LocalAttention>,
    blocks: Vec<Block>,
    snake_out: Snake,
    /// Final k7 conv to one channel, taps `[k][c]`.
    conv_out: Vec<f32>,
    conv_out_b: f32,
    conv_out_k: usize,
    encoder: Option<Encoder>,
}

/// Weight-norm parametrization: `g * v / ||v||`, the norm over every dim but the first.
pub(crate) fn wn(files: &ModelFiles, p: &str) -> Result<(Vec<f32>, Vec<usize>)> {
    let (gn, vn) = if files.has(&format!("{p}.parametrizations.weight.original0")) {
        (
            format!("{p}.parametrizations.weight.original0"),
            format!("{p}.parametrizations.weight.original1"),
        )
    } else if files.has(&format!("{p}.weight_g")) {
        (format!("{p}.weight_g"), format!("{p}.weight_v"))
    } else {
        // Already folded (a converted checkpoint).
        let n = format!("{p}.weight");
        let shape = files.info(&n).with_context(|| format!("missing tensor {n}"))?.shape.clone();
        return Ok((files.f32(&n)?, shape));
    };
    let shape = files.info(&vn).with_context(|| format!("missing tensor {vn}"))?.shape.clone();
    let g = files.f32(&gn)?;
    let mut v = files.f32(&vn)?;
    let rows = shape[0];
    if g.len() != rows || v.len() % rows != 0 {
        bail!("{p}: weight norm shapes {:?} / {} do not match", shape, g.len());
    }
    let n = v.len() / rows;
    for (r, row) in v.chunks_mut(n).enumerate() {
        let norm = row.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt() as f32;
        let s = g[r] / norm;
        for x in row {
            *x *= s;
        }
    }
    Ok((v, shape))
}

fn bias(files: &ModelFiles, p: &str, n: usize) -> Result<Vec<f32>> {
    let b = files.f32(&format!("{p}.bias"))?;
    if b.len() != n {
        bail!("{p}.bias: {} values, expected {n}", b.len());
    }
    Ok(b)
}

fn depthwise(files: &ModelFiles, p: &str, dilation: usize) -> Result<Depthwise> {
    let (w, shape) = wn(files, p)?;
    let [c, 1, k] = shape[..] else {
        bail!("{p}: expected a depthwise kernel [c, 1, k], got {shape:?}")
    };
    let mut wt = vec![0f32; k * c];
    for ch in 0..c {
        for j in 0..k {
            wt[j * c + ch] = w[ch * k + j];
        }
    }
    Ok(Depthwise {
        w: wt,
        b: bias(files, p, c)?,
        c,
        k,
        dilation,
    })
}

/// A 1x1 conv `[out, in, 1]`.
fn pointwise(files: &ModelFiles, p: &str, with_bias: bool, f32w: bool) -> Result<Mat> {
    let (w, shape) = wn(files, p)?;
    let [o, i, 1] = shape[..] else {
        bail!("{p}: expected a 1x1 kernel [out, in, 1], got {shape:?}")
    };
    let b = if with_bias { Some(bias(files, p, o)?) } else { None };
    Mat::new(&w, o, i, b, f32w)
}

fn snake(files: &ModelFiles, p: &str, c: usize) -> Result<Snake> {
    let a = files.f32(&format!("{p}.alpha"))?;
    if a.len() != c {
        bail!("{p}.alpha: {} values, expected {c}", a.len());
    }
    Ok(Snake::new(a))
}

impl Snac {
    /// Loads a SNAC checkpoint directory (`config.json` + `pytorch_model.bin` or safetensors).
    pub fn load(dir: &Path, opts: &SnacOptions) -> Result<Self> {
        let cfg = SnacConfig::load(dir)?;
        let files = ModelFiles::open(dir, true)?;
        let f32w = opts.f32_weights;
        let latent = cfg.latent_dim();
        let mut tables = Vec::with_capacity(cfg.vq_strides.len());
        for i in 0..cfg.vq_strides.len() {
            let p = format!("quantizer.quantizers.{i}");
            let cb = files.f32(&format!("{p}.codebook.weight"))?;
            let (w, shape) = wn(&files, &format!("{p}.out_proj"))?;
            if shape[..] != [latent, cfg.codebook_dim, 1] || cb.len() != cfg.codebook_size * cfg.codebook_dim {
                bail!("{p}: unexpected codebook / out_proj shapes {shape:?}");
            }
            let b = bias(&files, &format!("{p}.out_proj"), latent)?;
            let d = cfg.codebook_dim;
            let mut t = vec![0f32; cfg.codebook_size * latent];
            for (e, row) in t.chunks_mut(latent).enumerate() {
                let code = &cb[e * d..(e + 1) * d];
                for (o, v) in row.iter_mut().enumerate() {
                    *v = b[o] + w[o * d..(o + 1) * d].iter().zip(code).map(|(a, b)| a * b).sum::<f32>();
                }
            }
            tables.push(t);
        }
        let conv_in = depthwise(&files, "decoder.model.0", 1)?;
        let proj_in = pointwise(&files, "decoder.model.1", true, f32w)?;
        if proj_in.n_out != cfg.decoder_dim || proj_in.n_in != latent {
            bail!(
                "decoder.model.1: shape [{}, {}], expected [{}, {latent}]",
                proj_in.n_out,
                proj_in.n_in,
                cfg.decoder_dim
            );
        }
        // With local attention, it is layer 2 and the blocks follow.
        let first = if cfg.attn_window_size.is_some() { 3 } else { 2 };
        let attn = match cfg.attn_window_size {
            Some(w) => Some(LocalAttention::load(&files, "decoder.model.2", cfg.decoder_dim, w, f32w)?),
            None => None,
        };
        let mut blocks = Vec::new();
        let mut c = cfg.decoder_dim;
        for (bi, &s) in cfg.decoder_rates.iter().enumerate() {
            let p = format!("decoder.model.{}.block", bi + first);
            let co = c / 2;
            let (w, shape) = wn(&files, &format!("{p}.1"))?;
            let k = 2 * s;
            if shape[..] != [c, co, k] {
                bail!("{p}.1: transposed conv shape {shape:?}, expected [{c}, {co}, {k}]");
            }
            // PyTorch [in][out][tap] -> rows (tap, out) of `in` values.
            let mut r = vec![0f32; w.len()];
            for i in 0..c {
                for o in 0..co {
                    for j in 0..k {
                        r[(j * co + o) * c + i] = w[(i * co + o) * k + j];
                    }
                }
            }
            let up = Mat::new(&r, k * co, c, None, f32w)?;
            let mut next = 2;
            let noise = if cfg.noise {
                next = 3;
                Some(pointwise(&files, &format!("{p}.2.linear"), false, f32w)?)
            } else {
                None
            };
            let mut res = Vec::new();
            for (j, dil) in [1, 3, 9].into_iter().enumerate() {
                let rp = format!("{p}.{}.block", next + j);
                res.push(ResUnit {
                    snake1: snake(&files, &format!("{rp}.0"), co)?,
                    conv: depthwise(&files, &format!("{rp}.1"), dil)?,
                    snake2: snake(&files, &format!("{rp}.2"), co)?,
                    pw: pointwise(&files, &format!("{rp}.3"), true, f32w)?,
                });
            }
            blocks.push(Block {
                snake: snake(&files, &format!("{p}.0"), c)?,
                up,
                up_bias: bias(&files, &format!("{p}.1"), co)?,
                stride: s,
                kernel: k,
                pad: s.div_ceil(2),
                out_pad: s % 2,
                c_out: co,
                noise,
                res,
            });
            c = co;
        }
        let n = cfg.decoder_rates.len() + first;
        let snake_out = snake(&files, &format!("decoder.model.{n}"), c)?;
        let (w, shape) = wn(&files, &format!("decoder.model.{}", n + 1))?;
        let [1, ci, k] = shape[..] else {
            bail!("decoder output conv: shape {shape:?}")
        };
        if ci != c {
            bail!("decoder output conv: {ci} input channels, expected {c}");
        }
        let mut conv_out = vec![0f32; k * c];
        for ch in 0..c {
            for j in 0..k {
                conv_out[j * c + ch] = w[ch * k + j];
            }
        }
        let conv_out_b = bias(&files, &format!("decoder.model.{}", n + 1), 1)?[0];
        let encoder = if files.has("encoder.block.0.bias") {
            Some(Encoder::load(&files, &cfg).context("SNAC encoder")?)
        } else {
            None
        };
        Ok(Self {
            encoder,
            cfg,
            tables,
            conv_in,
            proj_in,
            attn,
            blocks,
            snake_out,
            conv_out,
            conv_out_b,
            conv_out_k: k,
        })
    }

    pub fn sample_rate(&self) -> u32 {
        self.cfg.sampling_rate
    }

    /// Output samples per latent step (the product of the decoder rates: 512 at 24 kHz).
    pub fn hop(&self) -> usize {
        self.cfg.decoder_rates.iter().product()
    }

    /// Output samples per code of the coarsest codebook (2048 at 24 kHz).
    pub fn samples_per_frame(&self) -> usize {
        self.hop() * self.cfg.vq_strides[0]
    }

    /// Number of codebooks.
    pub fn codebooks(&self) -> usize {
        self.cfg.vq_strides.len()
    }

    /// Whether the checkpoint has the encoder ([`Snac::encode`]).
    pub fn has_encoder(&self) -> bool {
        self.encoder.is_some()
    }

    /// The large Metal passes amortize a submission per projection. On
    /// CPU the smaller windows are faster at 24 kHz. Ask about memory only
    /// on long clips, never in the streaming decoder's short-window loop.
    fn sample_limit(&self, samples: usize) -> usize {
        if samples <= MIN_WINDOW {
            return BATCH_SAMPLES;
        }
        let room = crate::platform::free_memory()
            .into_iter()
            .chain(crate::platform::process_available_memory())
            .min();
        let Some(free) = room else { return BATCH_SAMPLES };
        if crate::platform::memory_pressure().is_some_and(|v| v >= 2) {
            return MIN_WINDOW;
        }
        let metal = crate::gpu::active().is_some_and(|g| g.name() == "metal");
        let channels = self.snake_out.alpha.len().max(self.cfg.encoder_dim);
        window_limit(channels, metal, free.saturating_sub(crate::platform::memory_reserve()))
    }

    /// Encodes mono samples at [`Snac::sample_rate`] (in [-1, 1]) to codes, as the reference's
    /// `SNAC.encode`: the input is right-padded with zeros to a multiple of
    /// [`SnacConfig::pad_multiple`], then codebook `i` holds `n * vq_strides[0] / vq_strides[i]`
    /// codes for `n` coarse frames (`n = padded / samples_per_frame()`). Empty input: no codes.
    pub fn encode(&self, samples: &[f32]) -> Result<Vec<Vec<u32>>> {
        let enc = self.encoder.as_ref().context("this SNAC checkpoint has no encoder weights")?;
        let cfg = &self.cfg;
        // (The layers' buffers reused through the pass, as in `decode_batch`.)
        let _scratch = ScratchScope::open();
        if samples.is_empty() {
            return Ok(vec![Vec::new(); cfg.vq_strides.len()]);
        }
        let len = samples.len().next_multiple_of(cfg.pad_multiple());
        // Only copy the window that needs the right-hand padding.
        let encode = |range: Range<usize>| {
            if range.end <= samples.len() {
                self.encode_chunk(enc, &samples[range])
            } else {
                let mut padded = Vec::with_capacity(range.len());
                padded.extend_from_slice(&samples[range.start..]);
                padded.resize(range.len(), 0.);
                self.encode_chunk(enc, &padded)
            }
        };
        let s0 = cfg.vq_strides[0];
        let spf = cfg.hop() * s0;
        let limit = self.sample_limit(len);
        if len > limit
            && !cfg.encoder_rates.contains(&1)
            && let Some(windows) = cfg.windows(len / spf, spf, enc.context().div_ceil(spf), limit)
        {
            let mut out = vec![Vec::new(); cfg.vq_strides.len()];
            for Window { read, keep } in windows {
                let part = encode(read.start * spf..read.end * spf);
                for ((dst, codes), &s) in out.iter_mut().zip(part).zip(&cfg.vq_strides) {
                    let rate = s0 / s;
                    dst.extend_from_slice(&codes[keep.start * rate..keep.end * rate]);
                }
            }
            return Ok(out);
        }
        Ok(encode(0..len))
    }

    fn encode_chunk(&self, enc: &Encoder, audio: &[f32]) -> Vec<Vec<u32>> {
        let cfg = &self.cfg;
        let (z, t) = enc.latent(audio);
        let latent = cfg.latent_dim();
        let d = cfg.codebook_dim;
        let mut residual = z;
        let mut codes = Vec::with_capacity(cfg.vq_strides.len());
        for (i, &s) in cfg.vq_strides.iter().enumerate() {
            let n = t / s;
            // Average pool by the stride.
            let mut pooled = vec![0f32; n * latent];
            for_rows(&mut pooled, latent, |j, row| {
                for k in 0..s {
                    for (v, &r) in row.iter_mut().zip(&residual[(j * s + k) * latent..(j * s + k + 1) * latent]) {
                        *v += r;
                    }
                }
                for v in row.iter_mut() {
                    *v /= s as f32;
                }
            });
            let mut e = enc.in_proj[i].forward(&pooled, n); // [n, d]
            let cb = &enc.codebooks[i];
            // A row here searches thousands of entries, so schedule each
            // independently. Reuse the dead projection for the index bits.
            for_chunks(&mut e, d, n > 1, |_, row| {
                row[0] = f32::from_bits(cb.nearest(row));
            });
            let idx: Vec<u32> = e.chunks_exact(d).map(|row| row[0].to_bits()).collect();
            recycle(e);
            // The residual minus the chosen entries (through `out_proj`), repeated by the stride.
            let table = &self.tables[i];
            for_rows(&mut residual, latent, |ti, row| {
                let e = idx[ti / s] as usize;
                for (v, &a) in row.iter_mut().zip(&table[e * latent..(e + 1) * latent]) {
                    *v -= a;
                }
            });
            codes.push(idx);
        }
        codes
    }

    /// Decodes `n` coarse frames: `codes[i]` holds `n * vq_strides[0] / vq_strides[i]` codes of
    /// codebook `i`. Returns `n * samples_per_frame()` samples in [-1, 1].
    pub fn decode(&self, codes: &[&[u32]], noise: Noise) -> Result<Vec<f32>> {
        self.decode_at(codes, 0, noise)
    }

    /// [`Snac::decode`] for a window whose first coarse frame is frame `frame0` of the clip
    /// (the noise depends on absolute positions, see [`Noise`]).
    pub fn decode_at(&self, codes: &[&[u32]], frame0: usize, noise: Noise) -> Result<Vec<f32>> {
        Ok(self.decode_batch(&[DecodeJob { codes, frame0, noise }])?.pop().unwrap())
    }

    /// Decodes several clips (or windows of clips) together: every layer runs once over all of
    /// them laid end to end, each clip padded and given its noise on its own, so each result
    /// equals its own [`Snac::decode_at`] (bit for bit on the CPU). Clips are taken in groups of
    /// about [`BATCH_SAMPLES`] output samples, in order (a clip of under 8 latent steps, one
    /// frame of the 24 kHz model, on its own).
    pub fn decode_batch(&self, jobs: &[DecodeJob<'_>]) -> Result<Vec<Vec<f32>>> {
        let cfg = &self.cfg;
        let s0 = cfg.vq_strides[0];
        for j in jobs {
            let codes = j.codes;
            if codes.len() != cfg.vq_strides.len() {
                bail!("SNAC: {} codebooks given, the model has {}", codes.len(), cfg.vq_strides.len());
            }
            let t = codes[0].len() * s0;
            for (i, (c, &s)) in codes.iter().zip(&cfg.vq_strides).enumerate() {
                if c.len() * s != t {
                    bail!("SNAC: codebook {i} has {} codes, expected {}", c.len(), t / s);
                }
                if let Some(&bad) = c.iter().find(|&&v| v as usize >= cfg.codebook_size) {
                    bail!("SNAC: code {bad} of codebook {i} is out of range (0..{})", cfg.codebook_size);
                }
            }
        }
        let spf = self.samples_per_frame();
        let total = jobs.iter().fold(0usize, |sum, job| sum.saturating_add(job.codes[0].len()));
        let limit = self.sample_limit(total.saturating_mul(spf));
        // A clip of fewer latent steps than a GEMM tile is a pass of its own: alone its first
        // matmuls take the few-row kernels, whose bits (bf16 weights) are not the GEMM's.
        let small = |j: &DecodeJob| j.codes[0].len() * s0 < crate::kernels::TN;
        let mut out = Vec::with_capacity(jobs.len());
        let mut i = 0;
        while i < jobs.len() {
            // Reuse scratch buffers between layers and overlapping windows
            // without holding on to the sizes of every preceding clip.
            let _scratch = ScratchScope::open();
            let mut samples = jobs[i].codes[0].len() * spf;
            if samples > limit
                && let Some(windows) = cfg.windows(jobs[i].codes[0].len(), spf, self.decode_context(), limit)
            {
                let job = jobs[i];
                let mut audio = Vec::with_capacity(samples);
                for Window { read, keep } in windows {
                    let codes = job
                        .codes
                        .iter()
                        .zip(&cfg.vq_strides)
                        .map(|(c, &s)| {
                            let rate = s0 / s;
                            &c[read.start * rate..read.end * rate]
                        })
                        .collect::<Vec<_>>();
                    let part = self.decode_group(&[DecodeJob {
                        codes: &codes,
                        frame0: job.frame0 + read.start,
                        noise: job.noise,
                    }]);
                    audio.extend_from_slice(&part[0][keep.start * spf..keep.end * spf]);
                }
                out.push(audio);
                i += 1;
                continue;
            }
            let mut j = i + 1;
            while j < jobs.len()
                && !small(&jobs[i])
                && !small(&jobs[j])
                && samples + jobs[j].codes[0].len() * spf <= limit.min(BATCH_SAMPLES)
            {
                samples += jobs[j].codes[0].len() * spf;
                j += 1;
            }
            out.extend(self.decode_group(&jobs[i..j]));
            i = j;
        }
        Ok(out)
    }

    /// Work back through the residual and transposed convolutions to the
    /// number of coarse frames needed beyond each end of the output.
    fn decode_context(&self) -> usize {
        let mut r = self.conv_out_k / 2;
        for b in self.blocks.iter().rev() {
            r += b.res.iter().map(|u| u.conv.radius()).sum::<usize>();
            r = (r + b.pad.max(b.kernel - 1 - b.pad)).div_ceil(b.stride);
        }
        r += self.attn.as_ref().map_or(0, |a| a.window - 1) + self.conv_in.radius();
        r.div_ceil(self.cfg.vq_strides[0])
    }

    /// The validated clips `jobs` in one pass.
    fn decode_group(&self, jobs: &[DecodeJob<'_>]) -> Vec<Vec<f32>> {
        let cfg = &self.cfg;
        let s0 = cfg.vq_strides[0];
        let mut off = Vec::with_capacity(jobs.len() + 1);
        off.push(0usize);
        for j in jobs {
            off.push(off.last().unwrap() + j.codes[0].len() * s0);
        }
        let t = *off.last().unwrap();
        if t == 0 {
            return vec![Vec::new(); jobs.len()];
        }
        let latent = cfg.latent_dim();
        let mut z = vec![0f32; t * latent];
        for_rows(&mut z, latent, |row, out| {
            let sg = seg_of(&off, row);
            let ti = row - off[sg];
            for ((c, &s), table) in jobs[sg].codes.iter().zip(&cfg.vq_strides).zip(&self.tables) {
                let e = c[ti / s] as usize;
                for (v, &a) in out.iter_mut().zip(&table[e * latent..(e + 1) * latent]) {
                    *v += a;
                }
            }
        });
        let h = self.conv_in.forward_segs(&z, &off, None);
        let mut x = self.proj_in.forward(&h, t);
        recycle(h);
        if let Some(a) = &self.attn {
            let c = self.proj_in.n_out;
            for w in off.windows(2).filter(|w| w[1] > w[0]) {
                a.forward(&mut x[w[0] * c..w[1] * c], w[1] - w[0]);
            }
        }
        let noise: Vec<Noise> = jobs.iter().map(|j| j.noise).collect();
        let mut t0: Vec<usize> = jobs.iter().map(|j| j.frame0 * s0).collect();
        for (l, b) in self.blocks.iter().enumerate() {
            (x, off) = b.forward(x, &off, &t0, l, &noise);
            for v in t0.iter_mut() {
                *v *= b.stride;
            }
        }
        let len = *off.last().unwrap();
        self.snake_out.inplace(&mut x);
        let (c, k) = (self.snake_out.alpha.len(), self.conv_out_k);
        let half = (k - 1) / 2;
        let mut out = vec![0f32; len];
        let rows = 4096;
        for_chunks(&mut out, rows, true, |ci, block| {
            for (j, o) in block.iter_mut().enumerate() {
                let ti = ci * rows + j;
                let sg = seg_of(&off, ti);
                let (lo, hi) = (off[sg] as isize, off[sg + 1] as isize);
                let mut acc = self.conv_out_b;
                for tap in 0..k {
                    let src = ti as isize + tap as isize - half as isize;
                    if src < lo || src >= hi {
                        continue;
                    }
                    let xs = &x[src as usize * c..(src as usize + 1) * c];
                    acc += xs
                        .iter()
                        .zip(&self.conv_out[tap * c..(tap + 1) * c])
                        .map(|(a, b)| a * b)
                        .sum::<f32>();
                }
                *o = acc.tanh();
            }
        });
        recycle(x);
        if jobs.len() == 1 {
            vec![out]
        } else {
            off.windows(2).map(|w| out[w[0]..w[1]].to_vec()).collect()
        }
    }
}

/// One clip of [`Snac::decode_batch`]: the codes of each codebook as [`Snac::decode`] takes
/// them, the clip's first coarse frame when it is a window of a longer clip (else 0), its noise.
#[derive(Clone, Copy, Debug)]
pub struct DecodeJob<'a> {
    pub codes: &'a [&'a [u32]],
    pub frame0: usize,
    pub noise: Noise,
}

/// Target samples per batch (about 22 s at 24 kHz). A single long clip
/// uses overlapping windows, up to four times larger on Metal with enough
/// memory. Low memory can reduce both the batch and window size.
pub const BATCH_SAMPLES: usize = 1 << 19;
const MIN_WINDOW: usize = BATCH_SAMPLES / 4;

// A 24 kHz pass peaks near 4 KiB per sample. Estimate 20 full-rate
// f32 activations (5 KiB with 64 channels). Use at most a quarter
// of the headroom for these, down to the minimum useful window size.
fn window_limit(channels: usize, metal: bool, headroom: u64) -> usize {
    let mut limit = if metal { 4 * BATCH_SAMPLES } else { BATCH_SAMPLES };
    let bytes = (channels as u64).saturating_mul(20 * size_of::<f32>() as u64);
    while limit > MIN_WINDOW && (limit as u64).saturating_mul(bytes) > headroom / 4 {
        limit /= 2;
    }
    limit
}

#[doc(hidden)]
#[path = "snac_tiny.rs"]
pub mod tiny;

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A random SNAC decoder ([`super::tiny::write`]) in a new temporary directory.
    pub(crate) fn tiny_snac(tag: &str) -> std::path::PathBuf {
        let dir = crate::testdir::path(&format!("tiny-snac-{tag}"));
        std::fs::create_dir_all(&dir).unwrap();
        super::tiny::write(&dir);
        dir
    }

    #[test]
    fn codebook_keeps_reference_distance_and_first_tie() {
        for d in [3, 8, 13] {
            let data = (0..d * 73).map(|i| ((i * 37 + i / 7) % 137) as f32 / 68. - 1.).collect();
            let cb = Codebook::new(data, d);
            for j in 0..50 {
                let mut query = (0..d).map(|i| ((i + 2) * j % 23) as f32 - 11.).collect::<Vec<_>>();
                let actual = cb.nearest(&mut query);
                let (mut expected, mut score) = (0, f32::INFINITY);
                let e2 = query.iter().map(|a| a * a).sum::<f32>();
                for (k, c) in cb.rows.chunks_exact(d).enumerate() {
                    let dot = query.iter().zip(c).map(|(a, b)| a * b).sum::<f32>();
                    let dist = e2 - 2. * dot + c.iter().map(|a| a * a).sum::<f32>();
                    if dist < score {
                        (expected, score) = (k as u32, dist);
                    }
                }
                assert_eq!(actual, expected);
            }
            let tied = Codebook::new(vec![1.; 3 * d], d);
            assert_eq!(tied.nearest(&mut vec![1.; d]), 0);
        }
    }

    /// Clips decoded together (different lengths, window offsets and noise, an empty one, more
    /// than one pass holds) equal their own decodes bit for bit, with f32 and bf16 weights.
    #[test]
    fn batch_decode_matches_alone() {
        crate::pool::init(3);
        let dir = tiny_snac("batch");
        for f32_weights in [true, false] {
            let snac = Snac::load(&dir, &SnacOptions { f32_weights }).unwrap();
            assert_eq!(snac.samples_per_frame(), 2048);
            let lens = [3usize, 1, 0, 9, 2, 140, 130, 5];
            let mut seed = 5u32;
            let mut code = || {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 16) % 4096
            };
            let clips: Vec<[Vec<u32>; 3]> = lens
                .iter()
                .map(|&n| {
                    [
                        (0..n).map(|_| code()).collect(),
                        (0..2 * n).map(|_| code()).collect(),
                        (0..4 * n).map(|_| code()).collect(),
                    ]
                })
                .collect();
            let refs: Vec<[&[u32]; 3]> = clips.iter().map(|c| [&c[0][..], &c[1][..], &c[2][..]]).collect();
            let jobs: Vec<DecodeJob> = refs
                .iter()
                .enumerate()
                .map(|(i, c)| DecodeJob {
                    codes: c,
                    frame0: [0, 7, 0, 2][i % 4],
                    noise: if i % 3 == 1 { Noise::Off } else { Noise::Seeded(i as u64 / 2) },
                })
                .collect();
            // 140 + 130 frames do not fit one pass.
            assert!((140 + 130) * snac.samples_per_frame() > BATCH_SAMPLES);
            let batch = snac.decode_batch(&jobs).unwrap();
            for (i, (j, b)) in jobs.iter().zip(&batch).enumerate() {
                let alone = snac.decode_at(j.codes, j.frame0, j.noise).unwrap();
                assert_eq!(alone.len(), lens[i] * 2048);
                let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(b), bits(&alone), "clip {i} (f32 weights: {f32_weights})");
            }
            assert!(batch[0].iter().any(|v| v.abs() > 1e-4));
            assert!(snac.decode_batch(&[]).unwrap().is_empty());
            let bad = [&[4096u32][..], &[0, 0][..], &[0, 0, 0, 0][..]];
            assert!(
                snac.decode_batch(&[DecodeJob {
                    codes: &bad,
                    frame0: 0,
                    noise: Noise::Off
                }])
                .is_err()
            );
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn window_size_tracks_device_and_headroom() {
        assert_eq!(window_limit(64, true, 64 << 30), BATCH_SAMPLES * 4);
        assert_eq!(window_limit(64, true, 24 << 30), BATCH_SAMPLES * 2);
        assert_eq!(window_limit(96, true, 24 << 30), BATCH_SAMPLES);
        assert_eq!(window_limit(64, false, 64 << 30), BATCH_SAMPLES);
        assert_eq!(window_limit(64, false, 6 << 30), BATCH_SAMPLES / 2);
        assert_eq!(window_limit(64, false, 0), MIN_WINDOW);
    }

    // The last local attention window is partial on decode. Noise must
    // keep its absolute position even when the clip itself is a window.
    #[test]
    fn windowed_codec_matches_full_pass() -> Result<()> {
        crate::pool::init(3);
        let dir = crate::testdir::TestDir::new("snac-windowed");
        tiny::write_model(&dir, true);
        let codec = Snac::load(&dir, &SnacOptions::default())?;
        let frames = BATCH_SAMPLES / codec.samples_per_frame() + 3;
        let mut pcm: Vec<_> = (0..frames * codec.samples_per_frame() - 17)
            .map(|i| ((i * 93 % 137) as f32 - 68.) / 68.)
            .collect();
        let codes = codec.encode(&pcm)?;
        pcm.resize(pcm.len().next_multiple_of(codec.cfg.pad_multiple()), 0.);
        let enc = codec.encoder.as_ref().unwrap();
        assert_eq!(codes, codec.encode_chunk(enc, &pcm));
        assert!(codes[0].windows(2).any(|a| a[0] != a[1]));
        let codes = codes.iter().enumerate().map(|(i, row)| &row[..frames << i]).collect::<Vec<_>>();
        let job = DecodeJob {
            codes: &codes,
            frame0: 7,
            noise: Noise::Seeded(17),
        };
        let expected = codec.decode_group(&[job]).pop().unwrap();
        let got = codec.decode_at(job.codes, job.frame0, job.noise)?;
        assert_eq!(got.len(), expected.len());
        let mismatch = got.iter().zip(expected).position(|(x, y)| x.to_bits() != y.to_bits());
        assert_eq!(mismatch, None);
        Ok(())
    }

    /// The rows compiled at the CPU's vector width give the bits of the plain loops.
    #[test]
    fn wide_rows_match_plain_loops() {
        let mut seed = 5u64;
        let mut rnd = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    ((seed >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0
                })
                .collect()
        };
        for c in [1usize, 7, 16, 37, 96] {
            let (t, k, d) = (23usize, 7usize, 3usize);
            let (x, w, b) = (rnd(t * c), rnd(k * c), rnd(c));
            let half = (k - 1) / 2 * d;
            for ti in 0..t {
                let mut got = vec![0f32; c];
                depthwise_row(&mut got, &x, &w, &b, ti as isize - half as isize, d, 0, t as isize);
                let mut want = b.clone();
                for j in 0..k {
                    let src = ti as isize + (j * d) as isize - half as isize;
                    if src < 0 || src >= t as isize {
                        continue;
                    }
                    for ch in 0..c {
                        want[ch] += x[src as usize * c + ch] * w[j * c + ch];
                    }
                }
                assert_eq!(got, want, "depthwise, {c} channels, step {ti}");
            }
            let alpha: Vec<f32> = rnd(c).iter().map(|a| a.abs() + 0.1).collect();
            let inv: Vec<f32> = alpha.iter().map(|&a| 1.0 / (a + 1e-9)).collect();
            let mut got = x.clone();
            snake_rows(&mut got, &alpha, &inv);
            for (i, (&g, &v)) in got.iter().zip(&x).enumerate() {
                let s = sin_f32(alpha[i % c] * v);
                assert_eq!(g, v + inv[i % c] * s * s, "snake, {c} channels, value {i}");
            }
        }
    }

    #[test]
    fn sin_matches_libm() {
        let mut worst = 0f32;
        let mut x = -300.0f32;
        while x < 300.0 {
            worst = worst.max((sin_f32(x) - x.sin()).abs());
            x += 0.000_731;
        }
        assert!(worst < 1e-6, "worst sin error {worst}");
    }

    #[test]
    fn pad_multiples() {
        let cfg24: SnacConfig = serde_json::from_str(
            r#"{"sampling_rate": 24000, "encoder_dim": 48, "encoder_rates": [2, 4, 8, 8], "decoder_dim": 1024,
                "decoder_rates": [8, 8, 4, 2], "attn_window_size": null, "codebook_size": 4096, "codebook_dim": 8,
                "vq_strides": [4, 2, 1]}"#,
        )
        .unwrap();
        assert_eq!((cfg24.hop(), cfg24.pad_multiple(), cfg24.latent_dim()), (512, 2048, 768));
        let cfg44: SnacConfig = serde_json::from_str(
            r#"{"sampling_rate": 44100, "encoder_dim": 64, "encoder_rates": [2, 3, 8, 8], "decoder_dim": 1536,
                "decoder_rates": [8, 8, 3, 2], "attn_window_size": 32, "codebook_size": 4096, "codebook_dim": 8,
                "vq_strides": [8, 4, 2, 1]}"#,
        )
        .unwrap();
        assert_eq!((cfg44.hop(), cfg44.pad_multiple()), (384, 384 * 32));
        for cfg in [cfg24, cfg44] {
            let s0 = cfg.vq_strides[0];
            let spf = cfg.hop() * s0;
            let align = cfg.frame_alignment();
            let limit = BATCH_SAMPLES / spf;
            let context = 7;
            for n in limit + 1..=4 * limit {
                let mut start = 0;
                for Window { read, keep } in cfg.windows(n, spf, context, BATCH_SAMPLES).unwrap() {
                    assert!(read.len() <= limit && read.end <= n);
                    assert!(read.start.is_multiple_of(align));
                    assert!(read.end == n || read.end.is_multiple_of(align));
                    assert!(read.start == 0 || keep.start >= context);
                    assert!(read.end == n || read.len() - keep.end >= context);
                    assert_eq!(read.start + keep.start, start);
                    start += keep.len();
                }
                assert_eq!(start, n);
            }
        }
    }

    #[test]
    fn gaussian_moments() {
        let n = 200_000;
        let v: Vec<f64> = (0..n).map(|i| gaussian(7, 2, i) as f64).collect();
        let mean = v.iter().sum::<f64>() / n as f64;
        let var = v.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / n as f64;
        assert!(mean.abs() < 0.01 && (var - 1.0).abs() < 0.02, "mean {mean} var {var}");
        assert_eq!(gaussian(7, 2, 5), gaussian(7, 2, 5));
        assert_ne!(gaussian(7, 2, 5), gaussian(7, 3, 5));
    }
}
