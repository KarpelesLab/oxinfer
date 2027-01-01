//! The Wan2.2 video VAE (`vae/Wan2.2_VAE.pth` in sand-ai/MAGI-2-preview, the VAE of
//! Wan2.2-TI2V-5B), ported from MAGI-2-preview's `inference/model/vae2_2.py` (Apache-2.0, Sand
//! AI; the decode follows upstream Wan2.2's `WanVAE_.decode`, which MAGI's copy leaves out).
//!
//! 48 latent channels, 16x in space (a 2x2 patchify of the RGB frames to 12 channels, then 8x)
//! and 4x in time (`1 + 4 n` frames to `1 + n` latent frames). Causal 3D convolutions with the
//! reference's chunked cache: the encoder takes the first frame, then four frames at a time; the
//! decoder one latent frame at a time; every causal convolution keeps the last two frames of its
//! input from one chunk to the next. Unlike Wan 2.1 ([`crate::longcat_avatar::vae`]) every down
//! and up block has a parameter-free shortcut (`AvgDown3D`: the block's input folded from space
//! and time into channels and averaged in groups; `DupUp3D`: channels repeated and unfolded back).
//!
//! [`WanVae::encode`] returns the posterior mean normalized as the reference's
//! `Wan2_2_VAE.encode` does (`(mu - mean) / std` per channel), which is what the MAGI-2
//! transformers take; [`WanVae::decode`] undoes it first. The weights are float32 (the pipeline
//! runs this VAE in float32) and the products are exact in float32 (bf16 pairs on the CPU).
//!
//! A causal convolution `[cout, cin, kt, k, k]` runs as one 2D convolution over the `kt` input
//! frames side by side in the channels (`[cout, kt * cin, k, k]`). Frames are channels-last
//! `[h * w, c]`. The layers are walked over an `Ops` (the host here; [`super::turbo_vaed`]
//! reuses the pieces).

use crate::kernels::for_chunks;
use crate::sd::ops::{Conv, Tensors, silu};
use anyhow::{Context, Result, bail};
use std::path::Path;

/// A frame, channels-last `[h * w, c]`.
pub type Frame = Vec<f32>;

/// Where decoded frames go one at a time: `(index, [h * w, 3] RGB, h, w)`; an error stops the
/// decode.
pub type FrameSink<'a> = dyn FnMut(usize, &[f32], usize, usize) -> Result<()> + 'a;

/// The latent means of `Wan2_2_VAE` (and `TurboVAED`): `(mu - MEAN) / STD` per channel.
pub const MEAN: [f32; 48] = [
    -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557, -0.1382, 0.0542, 0.2813, 0.0891, 0.1570, -0.0098, 0.0375, -0.1825,
    -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108, -0.2158, 0.2502, -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799,
    -0.1230, -0.0313, -0.1649, 0.0117, 0.0723, -0.2839, -0.2083, -0.0520, 0.3748, 0.0152, 0.1957, 0.1433, -0.2944, 0.3573, -0.0548,
    -0.1681, -0.0667,
];

/// The latent standard deviations of `Wan2_2_VAE` (and `TurboVAED`).
pub const STD: [f32; 48] = [
    0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013, 0.8158, 1.0344, 0.5894, 1.0901, 0.6885, 0.6165, 0.8454, 0.4978, 0.5759,
    0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659, 0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093, 0.5709, 0.6065,
    0.6415, 0.4944, 0.5726, 1.2042, 0.5458, 1.6887, 0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
];

/// Latents, channel-first `[c, t, h, w]`.
#[derive(Clone, Debug, PartialEq)]
pub struct Latents {
    pub c: usize,
    pub t: usize,
    pub h: usize,
    pub w: usize,
    pub data: Vec<f32>,
}

impl Latents {
    /// `data` as `[c, t, h, w]`; an error when the sizes do not match.
    pub fn new(c: usize, t: usize, h: usize, w: usize, data: Vec<f32>) -> Result<Self> {
        if data.len() != c * t * h * w || c * t * h * w == 0 {
            bail!("latents: {} values for {c} x {t} x {h} x {w}", data.len());
        }
        Ok(Self { c, t, h, w, data })
    }

    /// Latent frame `f` channels-last (`[h * w, c]`).
    pub fn frame(&self, f: usize) -> Frame {
        let (n, c) = (self.h * self.w, self.c);
        let mut fr = vec![0f32; n * c];
        for ch in 0..c {
            let src = &self.data[(ch * self.t + f) * n..(ch * self.t + f + 1) * n];
            for (p, &v) in src.iter().enumerate() {
                fr[p * c + ch] = v;
            }
        }
        fr
    }

    /// Latents from channels-last frames (`[h * w, c]` each).
    pub fn from_frames(frames: &[Frame], c: usize, h: usize, w: usize) -> Result<Self> {
        let (t, n) = (frames.len(), h * w);
        let mut data = vec![0f32; c * t * n];
        for (f, fr) in frames.iter().enumerate() {
            if fr.len() != n * c {
                bail!("latent frame {f}: {} values for {h} x {w} x {c}", fr.len());
            }
            for p in 0..n {
                for ch in 0..c {
                    data[(ch * t + f) * n + p] = fr[p * c + ch];
                }
            }
        }
        Self::new(c, t, h, w, data)
    }
}

/// A clip of RGB frames, `[t, h, w, 3]`, values in `[-1, 1]`.
#[derive(Clone, Debug, PartialEq)]
pub struct Clip {
    pub t: usize,
    pub h: usize,
    pub w: usize,
    pub data: Vec<f32>,
}

impl Clip {
    /// `data` as `[t, h, w, 3]`; an error when the sizes do not match.
    pub fn new(t: usize, h: usize, w: usize, data: Vec<f32>) -> Result<Self> {
        if data.len() != t * h * w * 3 || data.is_empty() {
            bail!("clip: {} values for {t} x {h} x {w} x 3", data.len());
        }
        Ok(Self { t, h, w, data })
    }

    /// Frame `f` (`[h * w, 3]`).
    pub fn frame(&self, f: usize) -> &[f32] {
        let n = self.h * self.w * 3;
        &self.data[f * n..(f + 1) * n]
    }

    /// 8-bit RGB as the reference's `decode_video` writes it: `(x / 2 + 1 / 2)` clamped to
    /// `[0, 1]`, times 255, truncated.
    pub fn to_u8(&self) -> Vec<u8> {
        self.data.iter().map(|&v| ((v * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8).collect()
    }
}

/// The activation after a norm.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Act {
    None,
    Silu,
    Relu,
}

/// A channel RMS norm: `x * g / max(sqrt(|x|^2 + eps2), 1e-12)` per pixel, then `act`. Wan's
/// `F.normalize(x) * sqrt(C) * gamma` is `eps2 = 0`, `g = sqrt(C) gamma`; diffusers'
/// `x * rsqrt(mean(x^2) + eps)` is `eps2 = C eps`, `g = sqrt(C)`.
pub(crate) struct Norm {
    pub(crate) g: Vec<f32>,
    pub(crate) eps2: f32,
    pub(crate) act: Act,
}

impl Norm {
    fn wan(t: &Tensors, name: &str, c: usize, act: Act) -> Result<Self> {
        let g = t.f32(&format!("{name}.gamma"))?;
        if g.len() != c {
            bail!("{name}.gamma has {} values, expected {c}", g.len());
        }
        let s = (c as f32).sqrt();
        Ok(Self {
            g: g.into_iter().map(|v| v * s).collect(),
            eps2: 0.0,
            act,
        })
    }

    /// `x * rsqrt(mean(x^2) + eps)` over `c` channels, no gain.
    pub(crate) fn mean_sq(c: usize, eps: f32, act: Act) -> Self {
        Self {
            g: vec![(c as f32).sqrt(); c],
            eps2: c as f32 * eps,
            act,
        }
    }

    pub(crate) fn host(&self, x: &[f32]) -> Frame {
        let c = self.g.len();
        let mut y = vec![0f32; x.len()];
        for_chunks(&mut y, c * 64, x.len() > c * 256, |i, r| {
            for (p, out) in r.chunks_mut(c).enumerate() {
                let src = &x[(i * 64 + p) * c..(i * 64 + p + 1) * c];
                let s = src.iter().map(|&v| v as f64 * v as f64).sum::<f64>() + self.eps2 as f64;
                let inv = (1.0 / s.sqrt().max(1e-12)) as f32;
                for ((o, &v), &g) in out.iter_mut().zip(src).zip(&self.g) {
                    let a = v * inv * g;
                    *o = match self.act {
                        Act::None => a,
                        Act::Silu => silu(a),
                        Act::Relu => a.max(0.0),
                    };
                }
            }
        });
        y
    }
}

/// Where the layers run: the frames' type and the operations on them.
pub(crate) trait Ops {
    type F: Clone;
    /// The convolution `c` of the frames `taps` side by side in the channels (`None`: a zero
    /// frame), each `h` x `w`, upsampled 2x (nearest) first with `up`; `add` is added to the
    /// output. Returns the output and its size.
    #[allow(clippy::too_many_arguments)]
    fn conv(
        &mut self,
        c: &Conv,
        taps: &[Option<&Self::F>],
        h: usize,
        w: usize,
        stride: usize,
        up: bool,
        add: Option<&Self::F>,
    ) -> Result<(Self::F, usize, usize)>;
    /// [`Self::conv`] (stride 1, no upsampling) whose output channels are two frames' (the first
    /// half the first frame's).
    fn conv_halves(&mut self, c: &Conv, taps: &[Option<&Self::F>], h: usize, w: usize) -> Result<[Self::F; 2]>;
    fn norm(&mut self, n: &Norm, x: &Self::F, npix: usize) -> Result<Self::F>;
    /// A frame of `c` channels on the host.
    fn host(&mut self, x: &Self::F, npix: usize, c: usize) -> Result<Frame>;
    /// A host frame of `c` channels where the ops run.
    fn put(&mut self, x: &[f32], c: usize) -> Result<Self::F>;
    /// `a + b` (`c` channels).
    fn add(&mut self, a: &Self::F, b: &Self::F, npix: usize, c: usize) -> Result<Self::F> {
        let mut x = self.host(a, npix, c)?;
        crate::kernels::add_inplace(&mut x, &self.host(b, npix, c)?);
        self.put(&x, c)
    }
    /// `AvgDown3D` (`down`) or `DupUp3D` of a chunk's frames, each `h` x `w` (`first`: the
    /// clip's first chunk).
    #[allow(clippy::too_many_arguments)]
    fn fold(&mut self, f: &Fold, x: &[Self::F], h: usize, w: usize, down: bool, first: bool) -> Result<Vec<Self::F>> {
        let hx = x.iter().map(|v| self.host(v, h * w, f.cin)).collect::<Result<Vec<_>>>()?;
        let y = if down { f.down(&hx, h, w) } else { f.up(&hx, h, w, first) };
        y.iter().map(|v| self.put(v, f.cout)).collect()
    }
    /// The middle block's attention over the pixels of frame `x` (`h` x `w`), plus `x`.
    fn attn(&mut self, a: &Attn, x: &Self::F, h: usize, w: usize) -> Result<Self::F> {
        let v = self.host(x, h * w, a.c)?;
        self.put(&a.host(&v, h, w), a.c)
    }
}

/// The host: frames are [`Frame`]s, the convolutions [`Conv::forward`] (which goes to the
/// accelerator per layer when one is active).
pub(crate) struct Host;

impl Ops for Host {
    type F = Frame;

    fn conv(
        &mut self,
        c: &Conv,
        taps: &[Option<&Frame>],
        h: usize,
        w: usize,
        stride: usize,
        up: bool,
        add: Option<&Frame>,
    ) -> Result<(Frame, usize, usize)> {
        let kt = taps.len();
        if kt == 0 || !c.cin.is_multiple_of(kt) {
            bail!("a convolution of {} channels over {kt} frames", c.cin);
        }
        let cin = c.cin / kt;
        let n = h * w;
        let cat;
        let x: &[f32] = match taps {
            [Some(f)] => f,
            _ => {
                let mut v = vec![0f32; n * c.cin];
                let width = c.cin;
                for_chunks(&mut v, width * 64, n > 256, |i, r| {
                    for (p, px) in r.chunks_mut(width).enumerate() {
                        let at = (i * 64 + p) * cin;
                        for (j, tap) in taps.iter().enumerate() {
                            if let Some(f) = tap {
                                px[j * cin..(j + 1) * cin].copy_from_slice(&f[at..at + cin]);
                            }
                        }
                    }
                });
                cat = v;
                &cat
            }
        };
        if x.len() != n * c.cin {
            bail!("a convolution input of {} values for {h} x {w} x {}", x.len(), c.cin);
        }
        let (mut y, oh, ow) = if up {
            let u = crate::sd::ops::upsample2x(x, h, w, c.cin);
            c.forward(&u, 2 * h, 2 * w, stride)
        } else {
            c.forward(x, h, w, stride)
        };
        if let Some(a) = add {
            crate::kernels::add_inplace(&mut y, a);
        }
        Ok((y, oh, ow))
    }

    fn conv_halves(&mut self, c: &Conv, taps: &[Option<&Frame>], h: usize, w: usize) -> Result<[Frame; 2]> {
        let (y, _, _) = self.conv(c, taps, h, w, 1, false, None)?;
        let half = c.cout / 2;
        let n = h * w;
        let mut out = [vec![0f32; n * half], vec![0f32; n * half]];
        for (i, o) in out.iter_mut().enumerate() {
            for_chunks(o, half, n > 4096, |p, r| {
                r.copy_from_slice(&y[p * 2 * half + i * half..p * 2 * half + (i + 1) * half])
            });
        }
        Ok(out)
    }

    fn norm(&mut self, n: &Norm, x: &Frame, _npix: usize) -> Result<Frame> {
        Ok(n.host(x))
    }

    fn host(&mut self, x: &Frame, _npix: usize, _c: usize) -> Result<Frame> {
        Ok(x.clone())
    }

    fn put(&mut self, x: &[f32], _c: usize) -> Result<Frame> {
        Ok(x.to_vec())
    }

    fn add(&mut self, a: &Frame, b: &Frame, _npix: usize, _c: usize) -> Result<Frame> {
        let mut x = a.clone();
        crate::kernels::add_inplace(&mut x, b);
        Ok(x)
    }

    fn fold(&mut self, f: &Fold, x: &[Frame], h: usize, w: usize, down: bool, first: bool) -> Result<Vec<Frame>> {
        Ok(if down { f.down(x, h, w) } else { f.up(x, h, w, first) })
    }

    fn attn(&mut self, a: &Attn, x: &Frame, h: usize, w: usize) -> Result<Frame> {
        Ok(a.host(x, h, w))
    }
}

/// A 3D kernel `[cout, cin, kt, k, k]` as a 2D one over `kt` frames side by side
/// (`[cout, kt * cin, k, k]`); `exact`: float32 products (else bfloat16 weights).
pub(crate) fn conv3d(t: &Tensors, name: &str, exact: bool, round_bias: bool) -> Result<(Conv, usize)> {
    let wn = format!("{name}.weight");
    let shape = t.shape(&wn)?;
    let [cout, cin, kt, kh, kw] = shape[..] else {
        bail!("{wn}: expected a 3D kernel, got {shape:?}");
    };
    if kh != kw || kh.is_multiple_of(2) {
        bail!("{wn}: kernel {kh}x{kw}");
    }
    let w = t.f32(&wn)?;
    let sl = kh * kw;
    let mut w2 = vec![0f32; cout * kt * cin * sl];
    for oc in 0..cout {
        for ic in 0..cin {
            for j in 0..kt {
                let src = ((oc * cin + ic) * kt + j) * sl;
                let dst = (oc * kt * cin + j * cin + ic) * sl;
                w2[dst..dst + sl].copy_from_slice(&w[src..src + sl]);
            }
        }
    }
    let bias = bias(t, name, cout, round_bias)?;
    Ok((
        Conv::from_kernel_exact(&w2, cout, kt * cin, kh, bias, exact).with_context(|| name.to_string())?,
        kt,
    ))
}

/// `{name}.bias` if present (`cout` values), rounded to bfloat16 with `round`.
pub(crate) fn bias(t: &Tensors, name: &str, cout: usize, round: bool) -> Result<Option<Vec<f32>>> {
    let bn = format!("{name}.bias");
    if !t.has(&bn) {
        return Ok(None);
    }
    let mut b = t.f32(&bn)?;
    if b.len() != cout {
        bail!("{bn}: {} values for {cout} outputs", b.len());
    }
    if round {
        for x in &mut b {
            *x = f32::from_bits((crate::sd::ops::f32_to_bf16(*x) as u32) << 16);
        }
    }
    Ok(Some(b))
}

/// A 2D kernel `[cout, cin, k, k]`.
pub(crate) fn conv2d(t: &Tensors, name: &str, exact: bool, round_bias: bool) -> Result<Conv> {
    let wn = format!("{name}.weight");
    let shape = t.shape(&wn)?;
    let [cout, cin, kh, kw] = shape[..] else {
        bail!("{wn}: expected a 2D kernel, got {shape:?}");
    };
    if kh != kw || kh.is_multiple_of(2) {
        bail!("{wn}: kernel {kh}x{kw}");
    }
    Conv::from_kernel_exact(&t.f32(&wn)?, cout, cin, kh, bias(t, name, cout, round_bias)?, exact).with_context(|| name.to_string())
}

/// What a causal convolution keeps of its previous input.
enum Cache<F> {
    None,
    /// The first chunk went through an upsampling layer without its time convolution.
    Rep,
    Frames(Vec<F>),
}

/// The caches of one pass over a clip, in the order the layers use them (`feat_cache`).
struct Caches<F> {
    v: Vec<Cache<F>>,
    at: usize,
    /// False on the clip's last chunk: no layer stores frames that nothing would read.
    keep: bool,
}

impl<F: Clone> Caches<F> {
    fn new() -> Self {
        Self {
            v: Vec::new(),
            at: 0,
            keep: true,
        }
    }

    /// Stores `f` as cache `i` (unless it is the last chunk).
    fn set(&mut self, i: usize, f: impl FnOnce() -> Vec<F>) {
        if self.keep {
            self.v[i] = Cache::Frames(f());
        }
    }

    fn next(&mut self) -> usize {
        if self.at == self.v.len() {
            self.v.push(Cache::None);
        }
        self.at += 1;
        self.at - 1
    }

    fn frames(&self, i: usize) -> Option<Vec<F>> {
        match &self.v[i] {
            Cache::Frames(f) => Some(f.clone()),
            _ => None,
        }
    }
}

/// The last two frames of `x`, with the last cached frame in front when `x` has only one.
fn tail2<F: Clone>(x: &[F], prev: Option<&[F]>) -> Vec<F> {
    let mut keep: Vec<F> = x[x.len().saturating_sub(2)..].to_vec();
    if keep.len() < 2
        && let Some(last) = prev.and_then(|p| p.last())
    {
        keep.insert(0, last.clone());
    }
    keep
}

/// `CausalConv3d`.
struct CConv {
    conv: Conv,
    kt: usize,
    cin: usize,
    /// Zero frames in front of the input (twice the layer's temporal padding).
    pad_t: usize,
    stride_t: usize,
}

impl CConv {
    fn load(t: &Tensors, name: &str, pad_t: usize, stride_t: usize) -> Result<Self> {
        let (conv, kt) = conv3d(t, name, true, false)?;
        Ok(Self {
            cin: conv.cin / kt,
            conv,
            kt,
            pad_t,
            stride_t,
        })
    }

    /// The taps of each output of `[zero frames] ++ cache ++ x`.
    fn taps<'a, F>(&self, x: &'a [F], cache: Option<&'a [F]>) -> Vec<Vec<Option<&'a F>>> {
        let cached = if self.pad_t > 0 { cache.unwrap_or(&[]) } else { &[] };
        let pad = self.pad_t.saturating_sub(cached.len());
        let seq: Vec<Option<&F>> = (0..pad)
            .map(|_| None)
            .chain(cached.iter().map(Some))
            .chain(x.iter().map(Some))
            .collect();
        let n_out = if seq.len() >= self.kt {
            (seq.len() - self.kt) / self.stride_t + 1
        } else {
            0
        };
        (0..n_out)
            .map(|o| seq[o * self.stride_t..o * self.stride_t + self.kt].to_vec())
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn forward<O: Ops>(
        &self,
        o: &mut O,
        x: &[O::F],
        cache: Option<&[O::F]>,
        h: usize,
        w: usize,
        add: Option<&[O::F]>,
    ) -> Result<Vec<O::F>> {
        self.taps(x, cache)
            .iter()
            .enumerate()
            .map(|(i, taps)| Ok(o.conv(&self.conv, taps, h, w, 1, false, add.map(|a| &a[i]))?.0))
            .collect()
    }

    /// [`Self::forward`] with the layer's cache: the last two frames of the input (one of them
    /// from the cache when the chunk has a single frame) replace it.
    #[allow(clippy::too_many_arguments)]
    fn cached<O: Ops>(&self, o: &mut O, x: &[O::F], st: &mut Caches<O::F>, h: usize, w: usize, add: Option<&[O::F]>) -> Result<Vec<O::F>> {
        let i = st.next();
        let prev = st.frames(i);
        let y = self.forward(o, x, prev.as_deref(), h, w, add)?;
        st.set(i, || tail2(x, prev.as_deref()));
        Ok(y)
    }
}

/// `ResidualBlock`.
struct Res {
    norm1: Norm,
    conv1: CConv,
    norm2: Norm,
    conv2: CConv,
    shortcut: Option<Conv>,
    cout: usize,
}

impl Res {
    fn load(t: &Tensors, p: &str) -> Result<Self> {
        let conv1 = CConv::load(t, &format!("{p}.residual.2"), 2, 1)?;
        let conv2 = CConv::load(t, &format!("{p}.residual.6"), 2, 1)?;
        let (cin, cout) = (conv1.cin, conv2.conv.cout);
        let shortcut = if t.has(&format!("{p}.shortcut.weight")) {
            let (c, kt) = conv3d(t, &format!("{p}.shortcut"), true, false)?;
            if kt != 1 || c.k != 1 || c.cin != cin || c.cout != cout {
                bail!("{p}.shortcut: not a 1x1x1 convolution of {cin} -> {cout} channels");
            }
            Some(c)
        } else if cin != cout {
            bail!("{p}: {cin} -> {cout} channels without a shortcut");
        } else {
            None
        };
        if conv1.conv.cout != conv2.cin {
            bail!("{p}: the convolutions do not chain");
        }
        Ok(Self {
            norm1: Norm::wan(t, &format!("{p}.residual.0"), cin, Act::Silu)?,
            norm2: Norm::wan(t, &format!("{p}.residual.3"), conv2.cin, Act::Silu)?,
            conv1,
            conv2,
            shortcut,
            cout,
        })
    }

    fn forward<O: Ops>(&self, o: &mut O, x: Vec<O::F>, st: &mut Caches<O::F>, h: usize, w: usize) -> Result<Vec<O::F>> {
        let sc = match &self.shortcut {
            Some(c) => Some(
                x.iter()
                    .map(|f| Ok(o.conv(c, &[Some(f)], h, w, 1, false, None)?.0))
                    .collect::<Result<Vec<_>>>()?,
            ),
            None => None,
        };
        let a = x.iter().map(|f| o.norm(&self.norm1, f, h * w)).collect::<Result<Vec<_>>>()?;
        let a = self.conv1.cached(o, &a, st, h, w, None)?;
        let a = a.iter().map(|f| o.norm(&self.norm2, f, h * w)).collect::<Result<Vec<_>>>()?;
        self.conv2.cached(o, &a, st, h, w, Some(sc.as_deref().unwrap_or(&x)))
    }
}

/// `AttentionBlock`: one head over the pixels of each frame.
pub(crate) struct Attn {
    pub(crate) norm: Norm,
    pub(crate) qkv: Conv,
    pub(crate) proj: Conv,
    pub(crate) c: usize,
}

impl Attn {
    fn load(t: &Tensors, p: &str, c: usize) -> Result<Self> {
        let qkv = conv2d(t, &format!("{p}.to_qkv"), true, false)?;
        let proj = conv2d(t, &format!("{p}.proj"), true, false)?;
        if qkv.k != 1 || qkv.cin != c || qkv.cout != 3 * c || proj.k != 1 || proj.cin != c || proj.cout != c {
            bail!("{p}: attention projections of another width than {c}");
        }
        Ok(Self {
            norm: Norm::wan(t, &format!("{p}.norm"), c, Act::None)?,
            qkv,
            proj,
            c,
        })
    }

    fn host(&self, x: &[f32], h: usize, w: usize) -> Frame {
        let (c, n) = (self.c, h * w);
        let xn = self.norm.host(x);
        let (qkv, _, _) = self.qkv.forward(&xn, h, w, 1);
        let (mut q, mut k, mut v) = (vec![0f32; n * c], vec![0f32; n * c], vec![0f32; n * c]);
        for (buf, off) in [(&mut q, 0), (&mut k, c), (&mut v, 2 * c)] {
            for_chunks(buf, c, n > 4096, |i, r| {
                r.copy_from_slice(&qkv[i * 3 * c + off..i * 3 * c + off + c])
            });
        }
        let a = crate::sd::ops::attention(&q, &k, &v, n, n, 1, c, false);
        let (mut y, _, _) = self.proj.forward(&a, h, w, 1);
        crate::kernels::add_inplace(&mut y, x);
        y
    }

    fn forward<O: Ops>(&self, o: &mut O, x: Vec<O::F>, h: usize, w: usize) -> Result<Vec<O::F>> {
        x.iter().map(|f| o.attn(self, f, h, w)).collect()
    }
}

enum Layer {
    Res(Box<Res>),
    /// `Resample` downsample2d / 3d: a stride-2 3x3 convolution after a right / bottom zero
    /// pad, then (3D) a stride-2 time convolution over the frames.
    Down(Conv, Option<CConv>),
    /// `Resample` upsample2d / 3d: (3D) a time convolution to twice the channels, its halves
    /// interleaved as frames; then nearest 2x upsampling and a 3x3 convolution.
    Up(Conv, Option<CConv>),
}

impl Layer {
    fn cout(&self) -> usize {
        match self {
            Layer::Res(r) => r.cout,
            Layer::Down(c, _) | Layer::Up(c, _) => c.cout,
        }
    }

    fn forward<O: Ops>(&self, o: &mut O, x: Vec<O::F>, st: &mut Caches<O::F>, h: usize, w: usize) -> Result<(Vec<O::F>, usize, usize)> {
        match self {
            Layer::Res(r) => Ok((r.forward(o, x, st, h, w)?, h, w)),
            Layer::Down(c, time) => {
                let (mut oh, mut ow) = (h, w);
                let mut y = Vec::with_capacity(x.len());
                for f in &x {
                    let (g, a, b) = o.conv(c, &[Some(f)], h, w, 2, false, None)?;
                    (oh, ow) = (a, b);
                    y.push(g);
                }
                let Some(tc) = time else { return Ok((y, oh, ow)) };
                let i = st.next();
                match st.frames(i) {
                    Some(prev) => {
                        let mut seq = vec![prev.last().unwrap().clone()];
                        seq.extend(y);
                        let out = tc.forward(o, &seq, None, oh, ow, None)?;
                        st.set(i, || vec![seq.last().unwrap().clone()]);
                        Ok((out, oh, ow))
                    }
                    None => {
                        st.set(i, || y.clone());
                        Ok((y, oh, ow))
                    }
                }
            }
            Layer::Up(c, time) => {
                let mut x = x;
                if let Some(tc) = time {
                    let i = st.next();
                    if matches!(st.v[i], Cache::None) {
                        st.v[i] = Cache::Rep;
                    } else {
                        let prev = st.frames(i);
                        let keep = if st.keep {
                            let mut keep = tail2(&x, prev.as_deref());
                            if keep.len() < 2 && prev.is_none() {
                                keep.insert(0, o.put(&vec![0f32; h * w * tc.cin], tc.cin)?);
                            }
                            Some(keep)
                        } else {
                            None
                        };
                        let mut out = Vec::with_capacity(2 * x.len());
                        for taps in tc.taps(&x, prev.as_deref()) {
                            out.extend(o.conv_halves(&tc.conv, &taps, h, w)?);
                        }
                        if let Some(keep) = keep {
                            st.v[i] = Cache::Frames(keep);
                        }
                        x = out;
                    }
                }
                let mut y = Vec::with_capacity(x.len());
                for f in &x {
                    y.push(o.conv(c, &[Some(f)], h, w, 1, true, None)?.0);
                }
                Ok((y, 2 * h, 2 * w))
            }
        }
    }
}

/// `AvgDown3D` / `DupUp3D`: the parameter-free shortcuts of the down / up blocks.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Fold {
    pub(crate) cin: usize,
    pub(crate) cout: usize,
    pub(crate) ft: usize,
    pub(crate) fs: usize,
}

impl Fold {
    fn check(self, what: &str) -> Result<Self> {
        let f = self.ft * self.fs * self.fs;
        if self.cin == 0 || self.cout == 0 || !(self.cin * f).is_multiple_of(self.cout) || !(self.cout * f).is_multiple_of(self.cin) {
            bail!("{what}: a shortcut of {} -> {} channels over {f} positions", self.cin, self.cout);
        }
        Ok(self)
    }

    /// `AvgDown3D` of a chunk's frames (`h` x `w`, `cin` channels): zero frames in front up to a
    /// multiple of `ft`, then the means of `cin ft fs^2 / cout` folded values.
    fn down(&self, x: &[Frame], h: usize, w: usize) -> Vec<Frame> {
        let Fold { cin, cout, ft, fs } = *self;
        let pad = (ft - x.len() % ft) % ft;
        let n_out = (x.len() + pad) / ft;
        let (oh, ow) = (h / fs, w / fs);
        let fold = ft * fs * fs;
        let g = cin * fold / cout;
        let inv = 1.0 / g as f32;
        (0..n_out)
            .map(|t| {
                let mut y = vec![0f32; oh * ow * cout];
                for_chunks(&mut y, ow * cout, oh * ow * cout > 65536, |oy, row| {
                    for ox in 0..ow {
                        for o in 0..cout {
                            let mut s = 0f32;
                            for k in 0..g {
                                let j = o * g + k;
                                let (c, r) = (j / fold, j % fold);
                                let (a, b, d) = (r / (fs * fs), (r / fs) % fs, r % fs);
                                // Frame `t ft + a` of the padded chunk.
                                let Some(f) = (t * ft + a).checked_sub(pad) else { continue };
                                s += x[f][((oy * fs + b) * w + ox * fs + d) * cin + c];
                            }
                            row[ox * cout + o] = s * inv;
                        }
                    }
                });
                y
            })
            .collect()
    }

    /// `DupUp3D` of a chunk's frames: every channel repeated `cout ft fs^2 / cin` times, unfolded
    /// to `ft` frames of `fs` x `fs` times the size; on the first chunk the first `ft - 1` frames
    /// are left out.
    fn up(&self, x: &[Frame], h: usize, w: usize, first: bool) -> Vec<Frame> {
        let Fold { cin, cout, ft, fs } = *self;
        let rep = cout * ft * fs * fs / cin;
        let (oh, ow) = (h * fs, w * fs);
        let mut out = Vec::with_capacity(x.len() * ft);
        for f in x {
            for a in 0..ft {
                let mut y = vec![0f32; oh * ow * cout];
                for_chunks(&mut y, ow * cout, oh * ow * cout > 65536, |yy, row| {
                    let (sy, b) = (yy / fs, yy % fs);
                    for xx in 0..ow {
                        let (sx, d) = (xx / fs, xx % fs);
                        let src = &f[(sy * w + sx) * cin..(sy * w + sx + 1) * cin];
                        for o in 0..cout {
                            row[xx * cout + o] = src[(((o * ft + a) * fs + b) * fs + d) / rep];
                        }
                    }
                });
                out.push(y);
            }
        }
        if first {
            out.drain(..ft - 1);
        }
        out
    }
}

struct Block {
    layers: Vec<Layer>,
    /// The shortcut: `AvgDown3D` in the encoder (always), `DupUp3D` in the decoder (blocks that
    /// upsample).
    fold: Option<Fold>,
    cin: usize,
}

impl Block {
    #[allow(clippy::too_many_arguments)]
    fn forward<O: Ops>(
        &self,
        o: &mut O,
        x: Vec<O::F>,
        st: &mut Caches<O::F>,
        h: usize,
        w: usize,
        down: bool,
        first: bool,
    ) -> Result<(Vec<O::F>, usize, usize)> {
        let sc = match &self.fold {
            Some(fold) => Some(o.fold(fold, &x, h, w, down, first)?),
            None => None,
        };
        let (mut x, mut h, mut w) = (x, h, w);
        for l in &self.layers {
            (x, h, w) = l.forward(o, x, st, h, w)?;
        }
        if let Some(sc) = sc {
            let c = self.layers.last().map_or(self.cin, |l| l.cout());
            if sc.len() != x.len() {
                bail!("a block's shortcut gives {} frames for {}", sc.len(), x.len());
            }
            x = x.iter().zip(&sc).map(|(a, b)| o.add(a, b, h * w, c)).collect::<Result<Vec<_>>>()?;
        }
        Ok((x, h, w))
    }
}

/// `Encoder3d` / `Decoder3d`.
struct Stack {
    conv1: CConv,
    /// The encoder's down blocks then middle, or the decoder's middle then up blocks.
    blocks: Vec<Block>,
    middle: (Res, Attn, Res),
    head_norm: Norm,
    head: CConv,
    encoder: bool,
}

impl Stack {
    fn forward<O: Ops>(
        &self,
        o: &mut O,
        x: &[O::F],
        st: &mut Caches<O::F>,
        h: usize,
        w: usize,
        first: bool,
    ) -> Result<(Vec<O::F>, usize, usize)> {
        st.at = 0;
        let (mut x, mut h, mut w) = (self.conv1.cached(o, x, st, h, w, None)?, h, w);
        let middle = |o: &mut O, x: Vec<O::F>, st: &mut Caches<O::F>, h: usize, w: usize| -> Result<Vec<O::F>> {
            let x = self.middle.0.forward(o, x, st, h, w)?;
            let x = self.middle.1.forward(o, x, h, w)?;
            self.middle.2.forward(o, x, st, h, w)
        };
        if !self.encoder {
            x = middle(o, x, st, h, w)?;
        }
        for b in &self.blocks {
            (x, h, w) = b.forward(o, x, st, h, w, self.encoder, first)?;
        }
        if self.encoder {
            x = middle(o, x, st, h, w)?;
        }
        let a = x.iter().map(|f| o.norm(&self.head_norm, f, h * w)).collect::<Result<Vec<_>>>()?;
        drop(x);
        Ok((self.head.cached(o, &a, st, h, w, None)?, h, w))
    }
}

/// `x` (`[2h * 2w, c]`) to `[h * w, 4 c]`: Wan's `patchify` (channel `c * 4 + dx * 2 + dy`).
pub(crate) fn patchify(x: &[f32], h: usize, w: usize, c: usize) -> Frame {
    let (ph, pw) = (h / 2, w / 2);
    let mut y = vec![0f32; ph * pw * 4 * c];
    for py in 0..ph {
        for px in 0..pw {
            let o = &mut y[(py * pw + px) * 4 * c..(py * pw + px + 1) * 4 * c];
            for ch in 0..c {
                for dx in 0..2 {
                    for dy in 0..2 {
                        o[ch * 4 + dx * 2 + dy] = x[((2 * py + dy) * w + 2 * px + dx) * c + ch];
                    }
                }
            }
        }
    }
    y
}

/// The inverse of [`patchify`]: `[h * w, 4 c]` to `[2h * 2w, c]` (also TurboVAED's
/// `_turbo_unpatchify`, which reads the channels in the same order).
pub(crate) fn unpatchify(x: &[f32], h: usize, w: usize, c: usize) -> Frame {
    let (oh, ow) = (2 * h, 2 * w);
    let mut y = vec![0f32; oh * ow * c];
    for_chunks(&mut y, ow * c, oh * ow * c > 65536, |yy, row| {
        let (py, dy) = (yy / 2, yy % 2);
        for xx in 0..ow {
            let (px, dx) = (xx / 2, xx % 2);
            let src = &x[(py * w + px) * 4 * c..(py * w + px + 1) * 4 * c];
            for ch in 0..c {
                row[xx * c + ch] = src[ch * 4 + dx * 2 + dy];
            }
        }
    });
    y
}

/// Latent pixels a side of a tile of the tiled decode (diffusers' `tile_sample_min_height` 256
/// over the 16x compression).
pub const TILE: usize = 16;
/// Latent pixels between the tiles' corners (`tile_sample_stride_height` 192 over 16).
pub const TILE_STRIDE: usize = 12;
/// [`Tiling::Auto`] tiles once a latent frame decodes to more output pixels than this (all its
/// frames: four after the first): a 1088x1920 image decodes untiled, the frames of a clip of it
/// in tiles.
pub const AUTO_PIXELS: usize = 1088 * 1920;

/// Whether [`WanVae::decode`] tiles the frames in space (an approximation: the tiles are
/// decoded alone, their overlaps blended; memory is a tile's activations and the clip's output).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Tiling {
    /// Above [`AUTO_PIXELS`] output pixels per latent frame.
    #[default]
    Auto,
    /// Never (the reference's decode).
    Off,
    /// Whenever the latents are larger than a tile.
    On,
}

impl Tiling {
    /// `OXINFER_MAGI2_WAN_TILING` (`on`, `off`; else [`Tiling::Auto`]): what [`WanVae::load`]
    /// sets.
    pub fn from_env() -> Self {
        match std::env::var("OXINFER_MAGI2_WAN_TILING").as_deref() {
            Ok("on" | "1") => Tiling::On,
            Ok("off" | "0") => Tiling::Off,
            _ => Tiling::Auto,
        }
    }
}

/// A decoded tile: patchified frames `[h * w, 12]`.
struct Tile {
    h: usize,
    w: usize,
    frames: Vec<Frame>,
}

impl Tile {
    /// Linear weights of row / column `y` of an overlap of `e` (`1 - y / e` for the other tile's,
    /// `y / e` for this one's, as PyTorch scales a float32 tensor by a Python float).
    fn ramp(y: usize, e: usize) -> (f32, f32) {
        let r = y as f64 / e as f64;
        ((1.0 - r) as f32, r as f32)
    }

    /// diffusers' `blend_v`: this tile's first `e` rows blended with the last `e` of `a`, the
    /// tile above.
    fn blend_v(&mut self, a: &Tile, e: usize) {
        let e = e.min(a.h).min(self.h);
        let n = self.w.min(a.w) * 12;
        for (fr, fa) in self.frames.iter_mut().zip(&a.frames) {
            for y in 0..e {
                let (wa, wb) = Self::ramp(y, e);
                let src = &fa[(a.h - e + y) * a.w * 12..][..n];
                for (b, &v) in fr[y * self.w * 12..][..n].iter_mut().zip(src) {
                    *b = v * wa + *b * wb;
                }
            }
        }
    }

    /// diffusers' `blend_h`: this tile's first `e` columns blended with the last `e` of `a`, the
    /// tile to the left.
    fn blend_h(&mut self, a: &Tile, e: usize) {
        let e = e.min(a.w).min(self.w);
        for (fr, fa) in self.frames.iter_mut().zip(&a.frames) {
            for y in 0..self.h.min(a.h) {
                for x in 0..e {
                    let (wa, wb) = Self::ramp(x, e);
                    let src = &fa[(y * a.w + a.w - e + x) * 12..][..12];
                    for (b, &v) in fr[(y * self.w + x) * 12..][..12].iter_mut().zip(src) {
                        *b = v * wa + *b * wb;
                    }
                }
            }
        }
    }
}

/// The Wan2.2 VAE.
pub struct WanVae {
    /// Latent channels (48).
    pub z_dim: usize,
    /// The per-channel normalization of the latents (the release's [`MEAN`] / [`STD`]).
    pub mean: Vec<f32>,
    pub std: Vec<f32>,
    enc: Option<Stack>,
    /// `conv1`: the encoder's output to the posterior's mean and log-variance.
    quant: Option<Conv>,
    dec: Stack,
    /// `conv2`: the latents into the decoder.
    post_quant: Conv,
    /// Whether the decode tiles the frames in space.
    pub tiling: Tiling,
    #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
    cuda: dev::EngineSlot,
}

/// The number of `{p}.{i}` prefixes present (`{p}.{i}.{probe}` exists).
fn count(t: &Tensors, p: &str, probe: &[&str]) -> usize {
    (0..)
        .take_while(|i| {
            t.names()
                .any(|n| n.starts_with(&format!("{p}.{i}.")) && probe.iter().any(|s| n.contains(s)))
        })
        .count()
}

impl WanVae {
    /// Loads `Wan2.2_VAE.pth` (a `torch.save` state dict; a safetensors file of the same
    /// names works too). `encoder` false skips the encoder.
    pub fn load(path: &Path, encoder: bool) -> Result<Self> {
        let t = Tensors::open(path).with_context(|| format!("open {}", path.display()))?;
        Self::from_tensors(&t, encoder)
    }

    fn from_tensors(t: &Tensors, encoder: bool) -> Result<Self> {
        let res_of = |p: &str| -> Vec<usize> {
            (0..)
                .take_while(|j| t.names().any(|n| n.starts_with(&format!("{p}.{j}."))))
                .filter(|j| t.has(&format!("{p}.{j}.residual.2.weight")))
                .collect()
        };
        let resample = |p: &str, time_pad: usize, time_stride: usize, down: bool| -> Result<Option<Layer>> {
            if !t.has(&format!("{p}.resample.1.weight")) {
                return Ok(None);
            }
            let mut conv = conv2d(t, &format!("{p}.resample.1"), true, false)?;
            if down {
                conv = conv.with_padding(0, 1);
            }
            let time = if t.has(&format!("{p}.time_conv.weight")) {
                Some(CConv::load(t, &format!("{p}.time_conv"), time_pad, time_stride)?)
            } else {
                None
            };
            Ok(Some(if down { Layer::Down(conv, time) } else { Layer::Up(conv, time) }))
        };
        let blocks_of = |side: &str, inner: &str, down: bool| -> Result<Vec<Block>> {
            let n = count(t, &format!("{side}.{inner}"), &["weight", "gamma"]);
            if n == 0 {
                bail!("{side}: no {inner} blocks");
            }
            let mut out = Vec::new();
            for i in 0..n {
                let p = format!("{side}.{inner}.{i}.{inner}");
                let res = res_of(&p);
                if res.is_empty() {
                    bail!("{p}: no residual blocks");
                }
                let mut layers = Vec::new();
                for &j in &res {
                    layers.push(Layer::Res(Box::new(Res::load(t, &format!("{p}.{j}"))?)));
                }
                let rs = format!("{p}.{}", res.len());
                let rs = if down {
                    resample(&rs, 0, 2, true)?
                } else {
                    resample(&rs, 2, 1, false)?
                };
                let (cin, cout) = match &layers[0] {
                    Layer::Res(r) => (r.conv1.cin, layers.last().unwrap().cout()),
                    _ => unreachable!(),
                };
                let temporal = matches!(rs, Some(Layer::Down(_, Some(_)) | Layer::Up(_, Some(_))));
                let fold = |fs| {
                    Fold {
                        cin,
                        cout,
                        ft: if temporal { 2 } else { 1 },
                        fs,
                    }
                    .check(&p)
                };
                let fold = match (&rs, down) {
                    (_, true) => Some(fold(if rs.is_some() { 2 } else { 1 })?),
                    (Some(_), false) => Some(fold(2)?),
                    (None, false) => None,
                };
                layers.extend(rs);
                out.push(Block { layers, fold, cin });
            }
            Ok(out)
        };
        let stack = |side: &str, inner: &str, down: bool| -> Result<Stack> {
            let blocks = blocks_of(side, inner, down)?;
            let conv1 = CConv::load(t, &format!("{side}.conv1"), 2, 1)?;
            let mid = Res::load(t, &format!("{side}.middle.0"))?;
            let c = mid.cout;
            let head = CConv::load(t, &format!("{side}.head.2"), 2, 1)?;
            Ok(Stack {
                head_norm: Norm::wan(t, &format!("{side}.head.0"), head.cin, Act::Silu)?,
                head,
                middle: (
                    mid,
                    Attn::load(t, &format!("{side}.middle.1"), c)?,
                    Res::load(t, &format!("{side}.middle.2"))?,
                ),
                conv1,
                blocks,
                encoder: down,
            })
        };
        let dec = stack("decoder", "upsamples", false)?;
        let (post_quant, _) = conv3d(t, "conv2", true, false)?;
        let z = post_quant.cout;
        let (enc, quant) = if encoder {
            let (q, _) = conv3d(t, "conv1", true, false)?;
            (Some(stack("encoder", "downsamples", true)?), Some(q))
        } else {
            (None, None)
        };
        let vae = Self {
            z_dim: z,
            mean: if z == 48 { MEAN.to_vec() } else { vec![0.0; z] },
            std: if z == 48 { STD.to_vec() } else { vec![1.0; z] },
            enc,
            quant,
            dec,
            post_quant,
            tiling: Tiling::from_env(),
            #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
            cuda: Default::default(),
        };
        vae.check()?;
        Ok(vae)
    }

    /// The layers' sizes against each other (they come from the weights).
    fn check(&self) -> Result<()> {
        let z = self.z_dim;
        let stack = |s: &Stack, what: &str, cin: usize| -> Result<usize> {
            if s.conv1.cin != cin || s.conv1.kt != 3 {
                bail!(
                    "wan vae {what}: the input convolution takes {} channels, expected {cin}",
                    s.conv1.cin
                );
            }
            let mut c = s.conv1.conv.cout;
            let chain = |c: &mut usize, b: &Block, i: usize| -> Result<()> {
                if b.cin != *c {
                    bail!("wan vae {what} block {i}: takes {} channels, gets {c}", b.cin);
                }
                for l in &b.layers {
                    let cin = match l {
                        Layer::Res(r) => r.conv1.cin,
                        Layer::Down(k, time) | Layer::Up(k, time) => {
                            if let Some(tc) = time
                                && (tc.cin != k.cin || tc.kt != 3 || tc.conv.k != 1)
                            {
                                bail!("wan vae {what} block {i}: a time convolution of another width");
                            }
                            if matches!(l, Layer::Up(_, Some(tc)) if tc.conv.cout != 2 * tc.cin)
                                || matches!(l, Layer::Down(_, Some(tc)) if tc.conv.cout != tc.cin)
                            {
                                bail!("wan vae {what} block {i}: a time convolution that does not fit its resampling");
                            }
                            k.cin
                        }
                    };
                    if cin != *c {
                        bail!("wan vae {what} block {i}: a layer takes {cin} channels, gets {c}");
                    }
                    *c = l.cout();
                }
                if let Some(f) = b.fold
                    && (f.cin != b.cin || f.cout != *c)
                {
                    bail!("wan vae {what} block {i}: a shortcut of another width");
                }
                Ok(())
            };
            let mid = |c: &mut usize| -> Result<()> {
                let (a, at, b) = &s.middle;
                if a.conv1.cin != *c || a.cout != *c || at.c != *c || b.conv1.cin != *c || b.cout != *c {
                    bail!("wan vae {what}: a middle block of another width than {c}");
                }
                Ok(())
            };
            if !s.encoder {
                mid(&mut c)?;
            }
            for (i, b) in s.blocks.iter().enumerate() {
                chain(&mut c, b, i)?;
            }
            if s.encoder {
                mid(&mut c)?;
            }
            if s.head.cin != c || s.head_norm.g.len() != c {
                bail!("wan vae {what}: the head takes {} channels, gets {c}", s.head.cin);
            }
            Ok(s.head.conv.cout)
        };
        if self.post_quant.cin != z || self.post_quant.k != 1 {
            bail!("wan vae: conv2 is not a 1x1x1 convolution of the latents");
        }
        let out = stack(&self.dec, "decoder", z)?;
        if out != 12 {
            bail!("wan vae: the decoder gives {out} channels, expected 12 (3 patchified 2x2)");
        }
        if let (Some(e), Some(q)) = (&self.enc, &self.quant) {
            let m = stack(e, "encoder", 12)?;
            if q.cin != m || q.cout != 2 * z || q.k != 1 {
                bail!(
                    "wan vae: the encoder gives {m} channels, conv1 maps {} -> {}, expected {} -> {}",
                    q.cin,
                    q.cout,
                    2 * z,
                    2 * z
                );
            }
        }
        Ok(())
    }

    /// Spatial compression (16: the patchify's 2 times the encoder's 8).
    pub fn scale(&self) -> usize {
        2 << self.dec.blocks.iter().filter(|b| b.fold.is_some()).count()
    }

    /// Temporal compression (4).
    pub fn scale_t(&self) -> usize {
        1 << self.dec.blocks.iter().filter(|b| b.fold.is_some_and(|f| f.ft == 2)).count()
    }

    /// Encodes a clip of `1 + 4 n` RGB frames in `[-1, 1]` (a single image is a clip of one
    /// frame), sides multiples of 16, to the normalized posterior mean `[48, 1 + n, h / 16,
    /// w / 16]` (`Wan2_2_VAE.encode`).
    pub fn encode(&self, clip: &Clip) -> Result<Latents> {
        #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
        if self.enc.is_some()
            && let Some(r) = dev::encode(self, clip)
        {
            return r;
        }
        self.encode_on(&mut Host, clip)
    }

    /// [`Self::encode`] over `o`.
    pub(crate) fn encode_on<O: Ops>(&self, o: &mut O, clip: &Clip) -> Result<Latents> {
        let (Some(enc), Some(quant)) = (&self.enc, &self.quant) else {
            bail!("the Wan2.2 VAE was loaded without its encoder");
        };
        let (st_t, s) = (self.scale_t(), self.scale());
        if !(clip.t - 1).is_multiple_of(st_t) || !clip.h.is_multiple_of(s) || !clip.w.is_multiple_of(s) {
            bail!(
                "the Wan2.2 VAE encodes 1 + {st_t} n frames with sides multiples of {s} (got {} frames of {}x{})",
                clip.t,
                clip.w,
                clip.h
            );
        }
        let (h, w) = (clip.h / 2, clip.w / 2);
        let z = self.z_dim;
        let mut st = Caches::new();
        let mut mus: Vec<Frame> = Vec::new();
        let (mut lh, mut lw) = (0, 0);
        let mut at = 0;
        while at < clip.t {
            let n = if at == 0 { 1 } else { st_t };
            st.keep = at + n < clip.t;
            let x = (at..at + n)
                .map(|f| o.put(&patchify(clip.frame(f), clip.h, clip.w, 3), 12))
                .collect::<Result<Vec<_>>>()?;
            let (y, a, b) = enc.forward(o, &x, &mut st, h, w, at == 0)?;
            drop(x);
            (lh, lw) = (a, b);
            for f in &y {
                let (m, _, _) = o.conv(quant, &[Some(f)], lh, lw, 1, false, None)?;
                let m = o.host(&m, lh * lw, 2 * z)?;
                mus.push(
                    m.chunks(2 * z)
                        .flat_map(|p| p[..z].iter().enumerate().map(|(c, &v)| (v - self.mean[c]) / self.std[c]))
                        .collect(),
                );
            }
            at += n;
        }
        Latents::from_frames(&mus, z, lh, lw)
    }

    /// Decodes normalized latents `[48, t, h, w]` to `1 + 4 (t - 1)` RGB frames of `16 h` x
    /// `16 w`, clamped to `[-1, 1]` (upstream Wan2.2's `decode`), all in memory;
    /// `progress(done, total)` after every latent frame. See [`Self::decode_with`] for long clips.
    pub fn decode(&self, z: &Latents, progress: &mut dyn FnMut(usize, usize)) -> Result<Clip> {
        let mut data = Vec::new();
        let (mut t, mut oh, mut ow) = (0, 0, 0);
        self.decode_with(z, progress, &mut |_, f, h, w| {
            data.extend_from_slice(f);
            (t, oh, ow) = (t + 1, h, w);
            Ok(())
        })?;
        Clip::new(t, oh, ow, data)
    }

    /// [`Self::decode`] handing every output frame (its index, `[h * w, 3]`, `h`, `w`) to `sink`
    /// as soon as its latent frame is decoded: memory is one latent frame's activations (four
    /// output frames) and the causal caches, whatever the length.
    pub fn decode_with(&self, z: &Latents, progress: &mut dyn FnMut(usize, usize), sink: &mut FrameSink) -> Result<()> {
        #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
        if let Some(r) = dev::decode(self, z, progress, sink) {
            return r;
        }
        self.decode_on(&mut Host, z, progress, sink)
    }

    /// [`Self::decode_with`] over `o`.
    pub(crate) fn decode_on<O: Ops>(
        &self,
        o: &mut O,
        z: &Latents,
        progress: &mut dyn FnMut(usize, usize),
        sink: &mut FrameSink,
    ) -> Result<()> {
        if z.c != self.z_dim {
            bail!("the Wan2.2 VAE decodes {} latent channels, got {}", self.z_dim, z.c);
        }
        if self.tiled(z) {
            return self.decode_tiled_on(o, z, progress, sink);
        }
        self.decode_patches_on(o, z, progress, &mut |t, g, a, b| {
            let px: Frame = unpatchify(&g, a, b, 3).into_iter().map(|v| v.clamp(-1.0, 1.0)).collect();
            sink(t, &px, 2 * a, 2 * b)
        })
    }

    /// Whether [`Self::decode`] tiles `z` (see [`Tiling`]).
    pub fn tiled(&self, z: &Latents) -> bool {
        match self.tiling {
            Tiling::Off => false,
            Tiling::On => z.h > TILE || z.w > TILE,
            Tiling::Auto => {
                let per = if z.t > 1 { self.scale_t() } else { 1 };
                let s = self.scale();
                (z.h > TILE || z.w > TILE) && per * s * z.h * s * z.w > AUTO_PIXELS
            }
        }
    }

    /// The decode of `z` in overlapping tiles of [`TILE`] latent pixels every [`TILE_STRIDE`]
    /// (diffusers' `AutoencoderKLWan.tiled_decode`): each tile decoded alone over the whole clip,
    /// blended into the tile above and the one to its left (in place, in raster order) over
    /// their overlap with linear ramps, its first `TILE_STRIDE` latent pixels' worth kept; the
    /// patchified output is then unpatchified and clamped. Holds the clip's output.
    fn decode_tiled_on<O: Ops>(&self, o: &mut O, z: &Latents, progress: &mut dyn FnMut(usize, usize), sink: &mut FrameSink) -> Result<()> {
        let s = self.scale() / 2;
        let (tp, sp) = (TILE * s, TILE_STRIDE * s);
        let (oh, ow) = (z.h * s, z.w * s);
        let nfr = (z.t - 1) * self.scale_t() + 1;
        let rows: Vec<usize> = (0..z.h).step_by(TILE_STRIDE).collect();
        let cols: Vec<usize> = (0..z.w).step_by(TILE_STRIDE).collect();
        let total = rows.len() * cols.len() * z.t;
        let mut out = vec![0f32; nfr * oh * ow * 12];
        let mut above: Vec<Tile> = Vec::new();
        let mut done = 0;
        for &i in &rows {
            let mut row: Vec<Tile> = Vec::with_capacity(cols.len());
            for (cj, &j) in cols.iter().enumerate() {
                let (th, tw) = (TILE.min(z.h - i), TILE.min(z.w - j));
                let mut data = vec![0f32; z.c * z.t * th * tw];
                for c in 0..z.c {
                    for f in 0..z.t {
                        for y in 0..th {
                            let src = ((c * z.t + f) * z.h + i + y) * z.w + j;
                            let dst = ((c * z.t + f) * th + y) * tw;
                            data[dst..dst + tw].copy_from_slice(&z.data[src..src + tw]);
                        }
                    }
                }
                let sub = Latents::new(z.c, z.t, th, tw, data)?;
                let mut tile = Tile {
                    h: th * s,
                    w: tw * s,
                    frames: Vec::with_capacity(nfr),
                };
                self.decode_patches_on(
                    o,
                    &sub,
                    &mut |_, _| {
                        done += 1;
                        progress(done, total);
                    },
                    &mut |_, g, _, _| {
                        tile.frames.push(g);
                        Ok(())
                    },
                )?;
                if tile.frames.len() != nfr {
                    bail!("a tile of the Wan2.2 decode gave {} frames, expected {nfr}", tile.frames.len());
                }
                if let Some(a) = above.get(cj) {
                    tile.blend_v(a, tp - sp);
                }
                if let Some(a) = row.last() {
                    tile.blend_h(a, tp - sp);
                }
                let (kh, kw) = (sp.min(tile.h).min(oh - i * s), sp.min(tile.w).min(ow - j * s));
                for (f, fr) in tile.frames.iter().enumerate() {
                    for y in 0..kh {
                        let dst = ((f * oh + i * s + y) * ow + j * s) * 12;
                        out[dst..dst + kw * 12].copy_from_slice(&fr[y * tile.w * 12..(y * tile.w + kw) * 12]);
                    }
                }
                row.push(tile);
            }
            above = row;
        }
        drop(above);
        for f in 0..nfr {
            let px: Frame = unpatchify(&out[f * oh * ow * 12..(f + 1) * oh * ow * 12], oh, ow, 3)
                .into_iter()
                .map(|v| v.clamp(-1.0, 1.0))
                .collect();
            sink(f, &px, 2 * oh, 2 * ow)?;
        }
        Ok(())
    }

    /// [`Self::decode_on`] untiled, before the unpatchify: `sink` gets the patchified frames
    /// (`[a * b, 12]`, `a`, `b`).
    fn decode_patches_on<O: Ops>(
        &self,
        o: &mut O,
        z: &Latents,
        progress: &mut dyn FnMut(usize, usize),
        sink: &mut dyn FnMut(usize, Frame, usize, usize) -> Result<()>,
    ) -> Result<()> {
        let (h, w) = (z.h, z.w);
        let mut st = Caches::new();
        let mut t = 0;
        for f in 0..z.t {
            let mut x = z.frame(f);
            for (i, v) in x.iter_mut().enumerate() {
                let c = i % z.c;
                *v = *v * self.std[c] + self.mean[c];
            }
            let x = o.put(&x, z.c)?;
            let (x, _, _) = o.conv(&self.post_quant, &[Some(&x)], h, w, 1, false, None)?;
            st.keep = f + 1 < z.t;
            let (y, a, b) = self.dec.forward(o, &[x], &mut st, h, w, f == 0)?;
            for g in y {
                sink(t, o.host(&g, a * b, 12)?, a, b)?;
                t += 1;
            }
            progress(f + 1, z.t);
        }
        Ok(())
    }
}

#[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
pub(crate) mod dev {
    //! The layers over [`crate::cuda_vae`]'s device frames: [`WanVae::encode_on`] /
    //! [`WanVae::decode_on`] (and [`super::super::turbo_vaed`]'s decode) as one pass on the card.
    use super::*;
    use crate::cuda_vae::{DFrame, Engine, Out, Pass};

    /// `OXINFER_MAGI2_VAE_GPU=0` keeps MAGI-2's video VAEs on the host.
    const OFF: &str = "OXINFER_MAGI2_VAE_GPU";

    /// The engine caches filters by address on integrated CUDA. Tie those addresses
    /// to one model's lifetime, including when a decoder is replaced in place.
    pub(crate) type EngineSlot = std::sync::OnceLock<Option<Box<Engine>>>;

    pub(crate) fn engine(slot: &EngineSlot) -> Option<&Engine> {
        // CPU and other backends leave the slot undecided.
        crate::gpu::active()?.as_any()?.downcast_ref::<crate::cuda::CudaBackend>()?;
        slot.get_or_init(|| Engine::new(OFF).map(Box::new)).as_deref()
    }

    pub(super) fn encode(v: &WanVae, clip: &Clip) -> Option<Result<Latents>> {
        let e = engine(&v.cuda)?;
        e.pass(|p| {
            p.split_rows();
            v.encode_on(&mut Dev(p), clip)
        })
        .map(Ok)
    }

    pub(super) fn decode(v: &WanVae, z: &Latents, progress: &mut dyn FnMut(usize, usize), sink: &mut FrameSink) -> Option<Result<()>> {
        let e = engine(&v.cuda)?;
        streamed(e, sink, "the Wan2.2 decode", |p, sink| {
            p.split_rows();
            v.decode_on(&mut Dev(p), z, progress, sink)
        })
    }

    /// A pass `f` handing frames to `sink`. A sink error is the caller's, not the device's: it
    /// ends the pass and is returned; so does a device failure once frames went out (the host
    /// would hand them over again). None: the pass declined before any frame (the host runs).
    pub(crate) fn streamed(
        e: &Engine,
        sink: &mut FrameSink,
        what: &str,
        f: impl FnOnce(&mut Pass, &mut FrameSink) -> Result<()>,
    ) -> Option<Result<()>> {
        let (mut failed, mut sent) = (None, 0);
        let r = e.pass(|p| {
            f(p, &mut |i, fr, h, w| {
                sent += 1;
                sink(i, fr, h, w).inspect_err(|e| failed = Some(format!("{e:#}")))
            })
        });
        match (r, failed) {
            (_, Some(e)) => Some(Err(anyhow::anyhow!(e))),
            (Some(()), None) => Some(Ok(())),
            (None, None) if sent > 0 => Some(Err(anyhow::anyhow!("{what}: the device pass failed after {sent} frames"))),
            (None, None) => None,
        }
    }

    pub(crate) struct Dev<'a, 'p, 's>(pub(crate) &'a mut Pass<'p, 's>);

    impl<'p> Ops for Dev<'_, 'p, '_> {
        type F = DFrame<'p>;

        fn conv(
            &mut self,
            c: &Conv,
            taps: &[Option<&DFrame<'p>>],
            h: usize,
            w: usize,
            stride: usize,
            up: bool,
            add: Option<&DFrame<'p>>,
        ) -> Result<(DFrame<'p>, usize, usize)> {
            self.0.conv(c, taps, h, w, stride, up, add, Out::Frame)
        }

        fn conv_halves(&mut self, c: &Conv, taps: &[Option<&DFrame<'p>>], h: usize, w: usize) -> Result<[DFrame<'p>; 2]> {
            let (y, _, _) = self.0.conv(c, taps, h, w, 1, false, None, Out::Halves)?;
            Ok([y.half(0), y.half(1)])
        }

        fn norm(&mut self, n: &Norm, x: &DFrame<'p>, npix: usize) -> Result<DFrame<'p>> {
            let act = match n.act {
                Act::None => 0,
                Act::Silu => 1,
                Act::Relu => 2,
            };
            self.0.rms_eps(&n.g, x, npix, n.eps2, act)
        }

        fn host(&mut self, x: &DFrame<'p>, npix: usize, c: usize) -> Result<Frame> {
            self.0.download(x, npix, c)
        }

        fn put(&mut self, x: &[f32], c: usize) -> Result<DFrame<'p>> {
            self.0.upload(x, c)
        }

        fn add(&mut self, a: &DFrame<'p>, b: &DFrame<'p>, npix: usize, _c: usize) -> Result<DFrame<'p>> {
            self.0.add(a, b, npix)
        }

        fn fold(&mut self, f: &Fold, x: &[DFrame<'p>], h: usize, w: usize, down: bool, first: bool) -> Result<Vec<DFrame<'p>>> {
            let Fold { cin, cout, ft, fs } = *f;
            if down {
                // (As `Fold::down`: zero frames in front up to a multiple of `ft`.)
                let pad = (ft - x.len() % ft) % ft;
                (0..(x.len() + pad) / ft)
                    .map(|t| {
                        let at = |a: usize| {
                            if a < ft {
                                (t * ft + a).checked_sub(pad).map(|i| &x[i])
                            } else {
                                None
                            }
                        };
                        self.0.fold_down([at(0), at(1)], h, w, cin, cout, ft, fs)
                    })
                    .collect()
            } else {
                let mut out = Vec::with_capacity(x.len() * ft);
                for (i, fr) in x.iter().enumerate() {
                    for a in 0..ft {
                        if first && i == 0 && a + 1 < ft {
                            continue;
                        }
                        out.push(self.0.fold_up(fr, h, w, cin, cout, ft, fs, a)?);
                    }
                }
                Ok(out)
            }
        }

        fn attn(&mut self, a: &Attn, x: &DFrame<'p>, h: usize, w: usize) -> Result<DFrame<'p>> {
            let n = h * w;
            let xn = self.norm(&a.norm, x, n)?;
            let (qkv, _, _) = self.0.conv(&a.qkv, &[Some(&xn)], h, w, 1, false, None, Out::Frame)?;
            drop(xn);
            let o = self.0.attention(&qkv, n, a.c)?;
            drop(qkv);
            Ok(self.0.conv(&a.proj, &[Some(&o)], h, w, 1, false, Some(x), Out::Frame)?.0)
        }
    }

    #[cfg(all(test, has_test_data))]
    mod tests {
        use super::super::tests::{clip_of, close, input, reference, tiny, wave};
        use super::*;
        use crate::cuda::CudaBackend;

        /// A float32 convolution (weights not float16 exactly: `vconv_h3`, weights and inputs as
        /// two halves each) of three frames, one of them zeros, against a float64 sum: about
        /// float32's own error.
        #[test]
        fn float32_weights_on_the_tensor_cores() {
            let Ok(be) = CudaBackend::new(0) else { return };
            let e = Engine::build(&be).unwrap();
            let (cin, cout, k, h, w) = (40, 70, 3, 9, 13);
            let mut rng = crate::sd::ops::Rng::new(3);
            let wt: Vec<f32> = rng.normals(cout * 3 * cin * k * k).iter().map(|v| v * 0.05).collect();
            let bias: Vec<f32> = rng.normals(cout).iter().map(|v| v * 0.1).collect();
            let conv = Conv::from_kernel_exact(&wt, cout, 3 * cin, k, Some(bias.clone()), true).unwrap();
            // The reference takes the rows the device does: the float32 ones when an accelerator
            // was active at load, else the sum of the bf16 pair (about 17 bits, not float16
            // exactly either), whatever another test left installed.
            let (rows, _) = conv.rows_f32_exact().unwrap();
            let x: Vec<Frame> = (0..2).map(|_| rng.normals(h * w * cin)).collect();
            let taps = [None, Some(&x[0]), Some(&x[1])];
            let mut want = vec![0f64; h * w * cout];
            for (p, o) in (0..h * w).flat_map(|p| (0..cout).map(move |o| (p, o))) {
                let (py, px) = (p / w, p % w);
                let mut acc = bias[o] as f64;
                for (j, tap) in taps.iter().enumerate() {
                    let Some(f) = tap else { continue };
                    for (ky, kx) in (0..k).flat_map(|a| (0..k).map(move |b| (a, b))) {
                        let (iy, ix) = (py as isize + ky as isize - 1, px as isize + kx as isize - 1);
                        if iy < 0 || ix < 0 || iy >= h as isize || ix >= w as isize {
                            continue;
                        }
                        for c in 0..cin {
                            let wv = rows[((o * k + ky) * k + kx) * 3 * cin + j * cin + c] as f64;
                            acc += wv * f[(iy as usize * w + ix as usize) * cin + c] as f64;
                        }
                    }
                }
                want[p * cout + o] = acc;
            }
            let err = |y: &[f32]| y.iter().zip(&want).map(|(&a, &b)| (a as f64 - b).abs()).fold(0f64, f64::max);
            let scale = want.iter().fold(0f64, |m, v| m.max(v.abs()));
            let (host, _, _) = Host.conv(&conv, &taps, h, w, 1, false, None).unwrap();
            let dev = e
                .pass(|p| {
                    p.split_rows();
                    let mut d = Dev(p);
                    let xs = x.iter().map(|f| d.put(f, cin)).collect::<Result<Vec<_>>>()?;
                    let (y, _, _) = d.conv(&conv, &[None, Some(&xs[0]), Some(&xs[1])], h, w, 1, false, None)?;
                    d.host(&y, h * w, cout)
                })
                .expect("the engine declined");
            let (eh, ed) = (err(&host) / scale, err(&dev) / scale);
            eprintln!("float32 convolution: device {ed:.2e}, host {eh:.2e} of the largest |value| {scale:.2e}");
            assert!(ed < 1e-6, "device {ed:.2e}");
        }

        /// The device pass against the host and the reference on the tiny VAE (skipped without
        /// an NVIDIA GPU): the 9- and 1-frame encodes, a 3-latent-frame decode.
        #[test]
        fn device_matches_host() {
            let Ok(be) = CudaBackend::new(0) else { return };
            let e = Engine::build(&be).unwrap();
            let vae = tiny();
            for t in [9, 1] {
                let clip = input(t, 32, 48);
                let host = vae.encode_on(&mut Host, &clip).unwrap();
                let dev = e
                    .pass(|p| {
                        p.split_rows();
                        vae.encode_on(&mut Dev(p), &clip)
                    })
                    .expect("the engine declined");
                close(&format!("device encode of {t} frames vs the host"), &dev.data, &host.data, 1e-5);
                let (want, _) = reference(if t == 9 { "wan_enc_video" } else { "wan_enc_image" });
                close(&format!("device encode of {t} frames"), &dev.data, &want, 1e-5);
            }
            let z = Latents::new(4, 3, 1, 2, wave(4 * 3 * 2, 5).iter().map(|v| v * 2.0).collect()).unwrap();
            let mut host = Vec::new();
            vae.decode_on(&mut Host, &z, &mut |_, _| {}, &mut |_, f, _, _| {
                host.extend_from_slice(f);
                Ok(())
            })
            .unwrap();
            let dev = e
                .pass(|p| {
                    p.split_rows();
                    let mut out = Vec::new();
                    vae.decode_on(&mut Dev(p), &z, &mut |_, _| {}, &mut |_, f, _, _| {
                        out.extend_from_slice(f);
                        Ok(())
                    })?;
                    Ok(out)
                })
                .expect("the engine declined");
            // (The host's own difference to the reference, 2.9e-5, is of the same order.)
            close("device decode of 3 latent frames vs the host", &dev, &host, 1e-4);
            let (want, shape) = reference("wan_dec");
            close("device decode of 3 latent frames", &dev, &clip_of(&want, &shape), 1e-4);
        }
    }
}

#[cfg(all(test, has_test_data))]
pub(crate) mod tests {
    use super::*;

    /// The tiny fixtures' inputs (`tools/magi2_vae_tiny.py`, `wave`).
    pub(crate) fn wave(n: usize, salt: usize) -> Vec<f32> {
        (0..n).map(|i| ((i * 7919 + salt) % 2001) as f32 / 1000.0 - 1.0).collect()
    }

    pub(crate) fn data() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/magi2_vae")
    }

    /// Reference output `name` of `ref.bin` and its shape.
    pub(crate) fn reference(name: &str) -> (Vec<f32>, Vec<usize>) {
        let idx: serde_json::Value = serde_json::from_slice(&std::fs::read(data().join("ref.json")).unwrap()).unwrap();
        let e = &idx[name];
        let at = e[0].as_u64().unwrap() as usize;
        let shape: Vec<usize> = e[1].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
        let n: usize = shape.iter().product();
        let bytes = std::fs::read(data().join("ref.bin")).unwrap();
        let v = bytes[at * 4..(at + n) * 4]
            .chunks(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        (v, shape)
    }

    /// Largest difference over the reference's largest magnitude.
    pub(crate) fn close(what: &str, got: &[f32], want: &[f32], tol: f32) {
        assert_eq!(got.len(), want.len(), "{what}: sizes");
        let scale = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
        let max = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        eprintln!("{what}: max |diff| {max:.3e} (largest |value| {scale:.3e})");
        assert!(max <= tol * scale, "{what}: max |diff| {max:.3e} over {scale:.3e}");
    }

    /// A reference clip `[3, t, h, w]` as `[t, h, w, 3]`.
    pub(crate) fn clip_of(v: &[f32], shape: &[usize]) -> Vec<f32> {
        let (t, h, w) = (shape[1], shape[2], shape[3]);
        let mut out = vec![0f32; v.len()];
        for c in 0..3 {
            for f in 0..t {
                for p in 0..h * w {
                    out[(f * h * w + p) * 3 + c] = v[((c * t + f) * h * w) + p];
                }
            }
        }
        out
    }

    pub(crate) fn tiny() -> WanVae {
        let mut vae = WanVae::load(&data().join("wan22_tiny.pth"), true).unwrap();
        vae.mean = MEAN[..4].to_vec();
        vae.std = STD[..4].to_vec();
        vae
    }

    /// `[3, t, h, w]` from the wave as a clip.
    pub(crate) fn input(t: usize, h: usize, w: usize) -> Clip {
        let v = wave(3 * t * h * w, 11);
        Clip::new(t, h, w, clip_of(&v, &[3, t, h, w])).unwrap()
    }

    #[test]
    fn patchify_round_trips() {
        let x = wave(6 * 4 * 3, 1);
        let p = patchify(&x, 6, 4, 3);
        // Channel 0 * 4 + dx 1 * 2 + dy 0 of patch (0, 0) is pixel (0, 1).
        assert_eq!(p[2], x[3]);
        assert_eq!(unpatchify(&p, 3, 2, 3), x);
    }

    #[test]
    fn tiny_matches_reference() {
        let vae = tiny();
        assert_eq!((vae.z_dim, vae.scale(), vae.scale_t()), (4, 16, 4));
        for (name, t) in [("wan_enc_video", 9), ("wan_enc_image", 1)] {
            let lat = vae.encode(&input(t, 32, 48)).unwrap();
            let (want, shape) = reference(name);
            assert_eq!([lat.c, lat.t, lat.h, lat.w], shape[..]);
            close(name, &lat.data, &want, 1e-5);
        }
        let z = Latents::new(4, 3, 1, 2, wave(4 * 3 * 2, 5).iter().map(|v| v * 2.0).collect()).unwrap();
        let mut seen = 0;
        let clip = vae.decode(&z, &mut |d, _| seen = d).unwrap();
        assert_eq!(seen, 3);
        let (want, shape) = reference("wan_dec");
        assert_eq!([3, clip.t, clip.h, clip.w], shape[..]);
        // (Spread over every frame, 1e-6 to 3e-5: the deeper decoder's float32 sums.)
        close("wan_dec", &clip.data, &clip_of(&want, &shape), 1e-4);
    }

    /// The tiled decode: latents within a tile decode as untiled; past the first tile's own
    /// region the tiles blend; the part only the first tile covers is that tile decoded alone.
    #[test]
    fn tiles_follow_diffusers() {
        let mut vae = tiny();
        let small = Latents::new(4, 2, 3, 5, wave(4 * 2 * 15, 7).iter().map(|v| v * 2.0).collect()).unwrap();
        let plain = vae.decode(&small, &mut |_, _| {}).unwrap();
        vae.tiling = Tiling::On;
        assert!(!vae.tiled(&small));
        assert_eq!(vae.decode(&small, &mut |_, _| {}).unwrap(), plain);
        let (t, h, w) = (2, 20, 14);
        let z = Latents::new(4, t, h, w, wave(4 * t * h * w, 3).iter().map(|v| v * 2.0).collect()).unwrap();
        assert!(vae.tiled(&z));
        let mut steps = 0;
        let tiled = vae.decode(&z, &mut |d, n| (steps, _) = (d, n)).unwrap();
        // Tiles at rows 0, 12 and columns 0, 12: four tiles of two latent frames.
        assert_eq!(steps, 8);
        assert_eq!((tiled.t, tiled.h, tiled.w), (5, 16 * h, 16 * w));
        vae.tiling = Tiling::Off;
        let whole = vae.decode(&z, &mut |_, _| {}).unwrap();
        let mut corner = vec![0f32; 4 * t * TILE * w];
        for c in 0..4 {
            for f in 0..t {
                for y in 0..TILE {
                    let src = ((c * t + f) * h + y) * w;
                    let dst = ((c * t + f) * TILE + y) * w;
                    corner[dst..dst + w].copy_from_slice(&z.data[src..src + w]);
                }
            }
        }
        let first = vae.decode(&Latents::new(4, t, TILE, w, corner).unwrap(), &mut |_, _| {}).unwrap();
        // Output pixels 0 .. 2 * 96 on either side are the first tile's alone.
        let k = 16 * TILE_STRIDE;
        let (mut diff, mut seam) = (0f32, 0f32);
        for f in 0..tiled.t {
            for y in 0..tiled.h {
                for x in 0..tiled.w {
                    for ch in 0..3 {
                        let at = ((f * tiled.h + y) * tiled.w + x) * 3 + ch;
                        if y < k && x < k {
                            assert_eq!(tiled.data[at], first.data[((f * first.h + y) * first.w + x) * 3 + ch]);
                        }
                        diff = diff.max((tiled.data[at] - whole.data[at]).abs());
                        if y >= k || x >= k {
                            seam = seam.max((tiled.data[at] - whole.data[at]).abs());
                        }
                    }
                }
            }
        }
        eprintln!("tiled vs untiled: max |diff| {diff:.3e}, {seam:.3e} past the first tile's own part");
        assert!(diff > 0.0 && diff <= 2.0);
    }

    #[test]
    fn rejects_bad_sizes() {
        let vae = tiny();
        assert!(vae.encode(&input(2, 32, 48)).is_err());
        assert!(vae.encode(&input(1, 24, 48)).is_err());
        let z = Latents::new(3, 1, 1, 1, vec![0.0; 3]).unwrap();
        assert!(vae.decode(&z, &mut |_, _| {}).is_err());
    }
}
