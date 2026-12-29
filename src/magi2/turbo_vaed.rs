//! TurboVAED: the fast decoder MAGI-2 decodes the Wan2.2 latents with, ported from
//! MAGI-2-preview's `inference/model/turbo_vaed.py` (Apache-2.0, Sand AI).
//!
//! Two releases of the same network load here: the preview's `turbo_vae/` (`TurboV3-Wan22-
//! TinyShallow_7_7.json` + `checkpoint.ckpt`, a training checkpoint whose `ema_state_dict`
//! holds `module.decoder.*`, the weights the reference loads) and sand-ai/MAGI-2-TurboVAED
//! (diffusers' `config.json` + `model.safetensors`, `decoder.*`). The released safetensors hold
//! exactly the preview checkpoint's EMA decoder weights (all 80 tensors equal bit for bit); the
//! preview's json only adds training keys (`aligned_feature_projection_*`, whose heads are in the
//! checkpoint but never used to decode).
//!
//! The decoder is not causal: every 3D convolution pads its input in time by repeating the first
//! and last frames, and the latents are decoded in overlapping windows (`first_chunk_size`, then
//! `step_size` latent frames, each with one latent frame of context on either side whose
//! `temporal_compression_ratio` output frames are dropped; the last latent frame repeated up to
//! a whole window). Inside a window the reference runs every layer over all its frames at once;
//! here the frames flow through the layers one at a time (a layer emits frame `t` once it has
//! seen frame `t + 1`), which is the same arithmetic with a few frames per layer in memory
//! instead of the whole window (36 frames of 64 channels at 1088x1920 would be 4.8 GB a tensor).
//!
//! The pipeline runs this decoder in bfloat16; the weights here are its bfloat16 roundings
//! (kernels and biases), the activations float32.

use super::wan_vae::{Act, Clip, Frame, FrameSink, Host, Latents, MEAN, Norm, Ops, STD, conv2d, conv3d, unpatchify};
use crate::sd::ops::{Conv, Tensors};
use anyhow::{Context, Result, bail};
use serde::Deserialize;
use std::collections::VecDeque;
use std::path::Path;

/// The decoder's config (`TurboVAED.__init__`'s arguments as the json files spell them).
#[derive(Clone, Debug, Deserialize)]
pub struct TurboConfig {
    #[serde(default = "d48")]
    pub latent_channels: usize,
    #[serde(default = "d3")]
    pub out_channels: usize,
    pub decoder_block_out_channels: Vec<usize>,
    pub decoder_layers_per_block: Vec<usize>,
    pub decoder_spatio_temporal_scaling: Vec<bool>,
    #[serde(default)]
    pub decoder_spatio_only: Vec<bool>,
    #[serde(default)]
    pub decoder_is_dw_conv: Vec<bool>,
    #[serde(default = "d2")]
    pub patch_size: usize,
    #[serde(default = "d1")]
    pub patch_size_t: usize,
    #[serde(default = "eps")]
    pub resnet_norm_eps: f32,
    #[serde(default)]
    pub decoder_causal: bool,
    #[serde(default = "d3")]
    pub first_chunk_size: usize,
    #[serde(default = "d5")]
    pub step_size: usize,
    #[serde(default = "d4")]
    pub temporal_compression_ratio: usize,
    #[serde(default = "d16")]
    pub spatial_compression_ratio: usize,
    #[serde(default)]
    pub use_unpatchify: bool,
}

fn d1() -> usize {
    1
}
fn d2() -> usize {
    2
}
fn d3() -> usize {
    3
}
fn d4() -> usize {
    4
}
fn d5() -> usize {
    5
}
fn d16() -> usize {
    16
}
fn d48() -> usize {
    48
}
fn eps() -> f32 {
    1e-6
}

/// `TurboVAEDCausalConv3d` (despite the name, not causal): `kt` frames, the first and last
/// repeated `(kt - 1) / 2` times at the ends.
struct TConv {
    conv: Conv,
    kt: usize,
}

impl TConv {
    fn load(t: &Tensors, name: &str) -> Result<Self> {
        let (conv, kt) = conv3d(t, &format!("{name}.conv"), false, true)?;
        if kt != 1 && kt != 3 {
            bail!("{name}: a time kernel of {kt} frames");
        }
        Ok(Self { conv, kt })
    }

    fn cin(&self) -> usize {
        self.conv.cin / self.kt
    }
}

/// `TurboVAEDResNetBlock3d`.
struct Res {
    norm1: Norm,
    conv1: TConv,
    norm2: Norm,
    conv2: TConv,
    /// `norm3` then `conv_shortcut` (1x1x1) when the block changes the channels.
    shortcut: Option<(Norm, Conv)>,
}

impl Res {
    fn load(t: &Tensors, p: &str, eps: f32, relu: bool) -> Result<Self> {
        let conv1 = TConv::load(t, &format!("{p}.conv1"))?;
        let conv2 = TConv::load(t, &format!("{p}.conv2"))?;
        let (cin, cout) = (conv1.cin(), conv2.conv.cout);
        if conv1.kt != 3 || conv2.kt != 3 || conv1.conv.cout != conv2.cin() {
            bail!("{p}: convolutions that do not chain over 3 frames");
        }
        let shortcut = if t.has(&format!("{p}.conv_shortcut.conv.weight")) {
            let s = TConv::load(t, &format!("{p}.conv_shortcut"))?;
            if s.kt != 1 || s.conv.k != 1 || s.conv.cin != cin || s.conv.cout != cout {
                bail!("{p}.conv_shortcut: not a 1x1x1 convolution of {cin} -> {cout} channels");
            }
            Some((Norm::mean_sq(cin, eps, Act::None), s.conv))
        } else if cin != cout {
            bail!("{p}: {cin} -> {cout} channels without a shortcut");
        } else {
            None
        };
        Ok(Self {
            norm1: Norm::mean_sq(cin, 1e-8, if relu { Act::Relu } else { Act::Silu }),
            conv1,
            norm2: Norm::mean_sq(conv2.cin(), 1e-8, Act::Silu),
            conv2,
            shortcut,
        })
    }

    fn cin(&self) -> usize {
        self.conv1.cin()
    }

    fn cout(&self) -> usize {
        self.conv2.conv.cout
    }
}

/// `WanResample` of an up block: (3D) a time convolution to two frames' channels (the first
/// chunk's very first frame left out), then nearest 2x and a 3x3 convolution.
struct Up {
    time: Option<TConv>,
    conv: Conv,
}

/// A decode window: `(first latent frame, end, first chunk, output frames dropped in front, at
/// the back)`.
type Window = (usize, usize, bool, usize, usize);

/// One step of the frame pipeline.
enum Stage<'a> {
    Conv(&'a TConv),
    Res(&'a Res),
    Up(&'a Up),
    /// The output norm (and SiLU) then `conv_out`.
    Head(&'a Norm, &'a TConv),
}

/// The last frames a convolution over 3 frames (ends repeated) still needs.
struct Win<F> {
    buf: VecDeque<F>,
    seen: usize,
}

impl<F> Win<F> {
    fn new() -> Self {
        Self {
            buf: VecDeque::new(),
            seen: 0,
        }
    }

    /// Takes frame `x` (`None`: the input ended); runs `f` on the taps of the output that can be
    /// made now.
    fn step<R>(&mut self, x: Option<F>, mut f: impl FnMut([&F; 3]) -> Result<R>) -> Result<Option<R>> {
        let b = &self.buf;
        let Some(x) = x else {
            return match b.len() {
                0 => Ok(None),
                1 => f([&b[0], &b[0], &b[0]]).map(Some),
                n => f([&b[n - 2], &b[n - 1], &b[n - 1]]).map(Some),
            };
        };
        self.buf.push_back(x);
        self.seen += 1;
        let b = &self.buf;
        let r = match self.seen {
            1 => return Ok(None),
            2 => f([&b[0], &b[0], &b[1]])?,
            _ => f([&b[0], &b[1], &b[2]])?,
        };
        if self.buf.len() > 2 {
            self.buf.pop_front();
        }
        Ok(Some(r))
    }
}

/// A stage's frames in flight.
enum State<F> {
    Conv(Win<F>),
    Res { a: Win<F>, b: Win<F>, sc: VecDeque<F> },
    Up { win: Win<F>, first: bool },
    Head(Win<F>),
}

/// The decoder.
pub struct TurboVaed {
    pub cfg: TurboConfig,
    /// The per-channel normalization of the latents ([`MEAN`] / [`STD`]).
    pub mean: Vec<f32>,
    pub std: Vec<f32>,
    conv_in: TConv,
    mid: Vec<Res>,
    /// Per up block: `conv_in` (when it changes the channels), the upsampler, the resnets.
    ups: Vec<(Option<Res>, Option<Up>, Vec<Res>)>,
    norm_out: Norm,
    conv_out: TConv,
}

/// The stored names to the loader's: the preview checkpoint's `ema_state_dict.module.` (or
/// `state_dict.`, `module.`) prefixes go, and a bare decoder's names get `decoder.`.
fn rename(names: &[String]) -> impl Fn(&str) -> Option<String> + 'static {
    let ema = names.iter().any(|n| n.starts_with("ema_state_dict."));
    let sd = !ema && names.iter().any(|n| n.starts_with("state_dict."));
    let bare = !names.iter().any(|n| n.contains("decoder.")) && names.iter().any(|n| n.ends_with("conv_in.conv.weight"));
    move |n: &str| {
        let n = if ema {
            n.strip_prefix("ema_state_dict.")?
        } else if sd {
            n.strip_prefix("state_dict.")?
        } else {
            n
        };
        let n = n.strip_prefix("module.").unwrap_or(n);
        Some(if bare { format!("decoder.{n}") } else { n.to_string() })
    }
}

impl TurboVaed {
    /// Loads a release folder: `config.json` + `model.safetensors` (sand-ai/MAGI-2-TurboVAED) or
    /// the preview's `turbo_vae/` (`TurboV3-Wan22-TinyShallow_7_7.json` + `checkpoint.ckpt`).
    pub fn load_dir(dir: &Path) -> Result<Self> {
        for (cfg, w) in [
            ("config.json", "model.safetensors"),
            ("TurboV3-Wan22-TinyShallow_7_7.json", "checkpoint.ckpt"),
        ] {
            if dir.join(cfg).is_file() && dir.join(w).is_file() {
                return Self::load(&dir.join(cfg), &dir.join(w));
            }
        }
        bail!(
            "{}: neither config.json + model.safetensors nor TurboV3-Wan22-TinyShallow_7_7.json + checkpoint.ckpt",
            dir.display()
        )
    }

    /// Loads a config json and its weights (safetensors, or a `torch.save` checkpoint).
    pub fn load(config: &Path, weights: &Path) -> Result<Self> {
        let cfg: TurboConfig = crate::config::read_config_as(config).with_context(|| config.display().to_string())?;
        let t = Tensors::open(weights).with_context(|| format!("open {}", weights.display()))?;
        let names: Vec<String> = t.names().cloned().collect();
        drop(t);
        let t = Tensors::open_renamed(weights, rename(&names))?;
        Self::from_tensors(cfg, &t)
    }

    fn from_tensors(cfg: TurboConfig, t: &Tensors) -> Result<Self> {
        let n = cfg.decoder_block_out_channels.len();
        if n == 0
            || cfg.decoder_layers_per_block.len() != n + 1
            || cfg.decoder_spatio_temporal_scaling.len() != n
            || (!cfg.decoder_spatio_only.is_empty() && cfg.decoder_spatio_only.len() != n)
        {
            bail!("turbo vae config: block lists of different lengths");
        }
        if cfg.decoder_is_dw_conv.iter().any(|&d| d) {
            bail!("turbo vae config: depthwise separable decoder blocks are not supported");
        }
        if cfg.decoder_causal || !cfg.use_unpatchify || cfg.patch_size != 2 || cfg.patch_size_t != 1 {
            bail!("turbo vae config: only the non-causal decoder with a 2x2 unpatchify (use_unpatchify) is supported");
        }
        if cfg.first_chunk_size == 0 || cfg.step_size == 0 {
            bail!("turbo vae config: empty decode windows");
        }
        let rev = |v: &[usize]| v.iter().rev().copied().collect::<Vec<_>>();
        let outs = rev(&cfg.decoder_block_out_channels);
        let layers = rev(&cfg.decoder_layers_per_block);
        let scale: Vec<bool> = cfg.decoder_spatio_temporal_scaling.iter().rev().copied().collect();
        let only: Vec<bool> = if cfg.decoder_spatio_only.is_empty() {
            vec![false; n]
        } else {
            cfg.decoder_spatio_only.iter().rev().copied().collect()
        };
        let eps = cfg.resnet_norm_eps;
        let conv_in = TConv::load(t, "decoder.conv_in")?;
        let mid = (0..layers[0])
            .map(|i| Res::load(t, &format!("decoder.mid_block.resnets.{i}"), eps, false))
            .collect::<Result<Vec<_>>>()?;
        let mut c = outs[0];
        if conv_in.cin() != cfg.latent_channels || conv_in.conv.cout != c || conv_in.kt != 3 {
            bail!(
                "turbo vae: conv_in is not a 3x3x3 convolution of {} -> {c} channels",
                cfg.latent_channels
            );
        }
        let mut ups = Vec::new();
        for i in 0..n {
            let p = format!("decoder.up_blocks.{i}");
            let out = outs[i];
            let conv_in = if c != out {
                Some(Res::load(t, &format!("{p}.conv_in"), eps, false)?)
            } else {
                None
            };
            let up = if scale[i] {
                let q = format!("{p}.upsamplers.0");
                let conv = conv2d(t, &format!("{q}.resample.1"), false, true)?;
                let time = if only[i] {
                    None
                } else {
                    let tc = TConv::load(t, &format!("{q}.time_conv"))?;
                    if tc.kt != 3 || tc.conv.k != 1 || tc.cin() != out || tc.conv.cout != 2 * out {
                        bail!("{q}.time_conv: not a 3x1x1 convolution of {out} -> {} channels", 2 * out);
                    }
                    Some(tc)
                };
                if conv.cin != out || conv.cout != out || conv.k != 3 {
                    bail!("{q}.resample.1: not a 3x3 convolution of {out} channels");
                }
                Some(Up { time, conv })
            } else {
                None
            };
            let resnets = (0..layers[i + 1])
                .map(|j| Res::load(t, &format!("{p}.resnets.{j}"), eps, scale[i]))
                .collect::<Result<Vec<_>>>()?;
            if let Some(r) = &conv_in
                && (r.cin() != c || r.cout() != out)
            {
                bail!("{p}.conv_in: {} -> {} channels, expected {c} -> {out}", r.cin(), r.cout());
            }
            if resnets.iter().any(|r| r.cin() != out || r.cout() != out) {
                bail!("{p}: resnets of another width than {out}");
            }
            c = out;
            ups.push((conv_in, up, resnets));
        }
        for r in &mid {
            if r.cin() != outs[0] || r.cout() != outs[0] {
                bail!("turbo vae: a mid block of another width than {}", outs[0]);
            }
        }
        let conv_out = TConv::load(t, "decoder.conv_out")?;
        let px = cfg.out_channels * cfg.patch_size * cfg.patch_size;
        if conv_out.cin() != c || conv_out.conv.cout != px || conv_out.kt != 3 {
            bail!("turbo vae: conv_out is not a 3x3x3 convolution of {c} -> {px} channels");
        }
        let z = cfg.latent_channels;
        Ok(Self {
            mean: if z == 48 { MEAN.to_vec() } else { vec![0.0; z] },
            std: if z == 48 { STD.to_vec() } else { vec![1.0; z] },
            norm_out: Norm::mean_sq(c, 1e-8, Act::Silu),
            conv_in,
            mid,
            ups,
            conv_out,
            cfg,
        })
    }

    /// Spatial compression (16).
    pub fn scale(&self) -> usize {
        self.cfg.patch_size << self.ups.iter().filter(|u| u.1.is_some()).count()
    }

    /// Temporal compression (4).
    pub fn scale_t(&self) -> usize {
        1 << self.ups.iter().filter(|u| u.1.as_ref().is_some_and(|u| u.time.is_some())).count()
    }

    fn stages(&self) -> Vec<Stage<'_>> {
        let mut s = vec![Stage::Conv(&self.conv_in)];
        s.extend(self.mid.iter().map(Stage::Res));
        for (ci, up, rs) in &self.ups {
            s.extend(ci.iter().map(Stage::Res));
            s.extend(up.iter().map(Stage::Up));
            s.extend(rs.iter().map(Stage::Res));
        }
        s.push(Stage::Head(&self.norm_out, &self.conv_out));
        s
    }

    /// The decode windows over `t` latent frames (`_sliding_window_decode`): `(first latent
    /// frame, end, first chunk, output frames dropped in front, at the back)`, and the latent
    /// frames of padding.
    fn windows(&self, t: usize) -> (Vec<Window>, usize) {
        let (fc, step, ov) = (self.cfg.first_chunk_size, self.cfg.step_size, self.cfg.temporal_compression_ratio);
        let pad = if t < fc {
            fc - t
        } else if !(t - fc).is_multiple_of(step) {
            step - (t - fc) % step
        } else {
            0
        };
        let n = t + pad;
        if n == fc {
            return (vec![(0, n, true, 0, 0)], pad);
        }
        let mut w = vec![(0, fc + 1, true, 0, ov)];
        let mut i = fc;
        while i < n {
            let last = i + step == n;
            w.push((
                i - 1,
                if last { i + step } else { i + step + 1 },
                false,
                ov,
                if last { 0 } else { ov },
            ));
            i += step;
        }
        (w, pad)
    }

    /// Decodes normalized latents `[48, t, h, w]` to `1 + 4 (t - 1)` RGB frames of `16 h` x
    /// `16 w` in `[-1, 1]` (not clamped, as the reference: [`Clip::to_u8`] clamps), all in
    /// memory; see [`Self::decode_with`] for long clips.
    pub fn decode(&self, z: &Latents) -> Result<Clip> {
        let mut data = Vec::new();
        let (mut t, mut oh, mut ow) = (0, 0, 0);
        self.decode_with(z, &mut |_, f, h, w| {
            data.extend_from_slice(f);
            (t, oh, ow) = (t + 1, h, w);
            Ok(())
        })?;
        Clip::new(t, oh, ow, data)
    }

    /// [`Self::decode`] handing every output frame (`[h * w, 3]`, its index, `h`, `w`) to `sink`
    /// in order as soon as it is made: memory is a few frames per layer, whatever the length.
    pub fn decode_with(&self, z: &Latents, sink: &mut FrameSink) -> Result<()> {
        #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
        if let Some(r) = dev::decode(self, z, sink) {
            return r;
        }
        self.decode_on(&mut Host, z, sink)
    }

    /// [`Self::decode_with`] over `o`.
    pub(crate) fn decode_on<O: Ops>(&self, o: &mut O, z: &Latents, sink: &mut FrameSink) -> Result<()> {
        let zc = self.cfg.latent_channels;
        if z.c != zc {
            bail!("TurboVAED decodes {zc} latent channels, got {}", z.c);
        }
        let (h, w) = (z.h, z.w);
        let lat: Vec<Frame> = (0..z.t)
            .map(|f| {
                let mut x = z.frame(f);
                for (i, v) in x.iter_mut().enumerate() {
                    let c = i % zc;
                    *v = *v * self.std[c] + self.mean[c];
                }
                x
            })
            .collect();
        let st = self.scale_t();
        let (windows, _) = self.windows(z.t);
        let total = (z.t - 1) * st + 1;
        let stages = self.stages();
        let mut done = 0;
        for (a, b, first, front, back) in windows {
            let n_out = if first { (b - a - 1) * st + 1 } else { (b - a) * st };
            let mut states: Vec<State<O::F>> = stages
                .iter()
                .map(|s| match s {
                    Stage::Conv(_) => State::Conv(Win::new()),
                    Stage::Res(_) => State::Res {
                        a: Win::new(),
                        b: Win::new(),
                        sc: VecDeque::new(),
                    },
                    Stage::Up(_) => State::Up { win: Win::new(), first },
                    Stage::Head(..) => State::Head(Win::new()),
                })
                .collect();
            let mut idx = 0;
            let mut out = |o: &mut O, f: O::F, fh: usize, fw: usize| -> Result<()> {
                let i = idx;
                idx += 1;
                if i < front || i >= n_out - back || done >= total {
                    return Ok(());
                }
                let px = o.host(&f, fh * fw, 12)?;
                sink(done, &unpatchify(&px, fh, fw, 3), 2 * fh, 2 * fw)?;
                done += 1;
                Ok(())
            };
            for f in a..b {
                let x = o.put(&lat[f.min(z.t - 1)], zc)?;
                feed(o, &stages, &mut states, 0, Some(x), h, w, &mut out)?;
            }
            feed(o, &stages, &mut states, 0, None, h, w, &mut out)?;
            if idx != n_out {
                bail!("TurboVAED: a window of {} latent frames gave {idx} frames, expected {n_out}", b - a);
            }
        }
        if done != total {
            bail!("TurboVAED: {done} frames decoded, expected {total}");
        }
        Ok(())
    }
}

/// Frame `x` (`None`: the window ended) through stage `i` (frames `h` x `w`) and on.
#[allow(clippy::too_many_arguments)]
fn feed<O: Ops>(
    o: &mut O,
    stages: &[Stage],
    states: &mut [State<O::F>],
    i: usize,
    x: Option<O::F>,
    h: usize,
    w: usize,
    out: &mut StageOut<O>,
) -> Result<()> {
    let end = x.is_none();
    let (ys, oh, ow) = step(o, &stages[i], &mut states[i], x, h, w)?;
    for y in ys {
        if i + 1 == stages.len() {
            out(o, y, oh, ow)?;
        } else {
            feed(o, stages, states, i + 1, Some(y), oh, ow, out)?;
        }
    }
    if end && i + 1 < stages.len() {
        feed(o, stages, states, i + 1, None, oh, ow, out)?;
    }
    Ok(())
}

/// Where the last stage's frames go: `(ops, frame, h, w)`.
type StageOut<'a, O> = dyn FnMut(&mut O, <O as Ops>::F, usize, usize) -> Result<()> + 'a;

/// A 3-frame convolution's taps.
fn taps3<F>(t: [&F; 3]) -> [Option<&F>; 3] {
    [Some(t[0]), Some(t[1]), Some(t[2])]
}

/// Frame `x` (`None`: the end) through one stage: the frames it gives and their size.
fn step<O: Ops>(o: &mut O, s: &Stage, st: &mut State<O::F>, x: Option<O::F>, h: usize, w: usize) -> Result<(Vec<O::F>, usize, usize)> {
    let mut ys = Vec::new();
    match (s, st) {
        (Stage::Conv(c), State::Conv(win)) => {
            ys.extend(win.step(x, |t| Ok(o.conv(&c.conv, &taps3(t), h, w, 1, false, None)?.0))?);
        }
        (Stage::Head(n, c), State::Head(win)) => {
            let x = x.map(|x| o.norm(n, &x, h * w)).transpose()?;
            ys.extend(win.step(x, |t| Ok(o.conv(&c.conv, &taps3(t), h, w, 1, false, None)?.0))?);
        }
        (Stage::Res(r), State::Res { a, b, sc }) => {
            let end = x.is_none();
            let x1 = match x {
                Some(x) => {
                    sc.push_back(match &r.shortcut {
                        Some((n, c)) => {
                            let xn = o.norm(n, &x, h * w)?;
                            o.conv(c, &[Some(&xn)], h, w, 1, false, None)?.0
                        }
                        None => x.clone(),
                    });
                    Some(o.norm(&r.norm1, &x, h * w)?)
                }
                None => None,
            };
            let mid = a.step(x1, |t| Ok(o.conv(&r.conv1.conv, &taps3(t), h, w, 1, false, None)?.0))?;
            let mut second = |b: &mut Win<O::F>, m: Option<O::F>, sc: &mut VecDeque<O::F>, ys: &mut Vec<O::F>| -> Result<()> {
                let m = m.map(|m| o.norm(&r.norm2, &m, h * w)).transpose()?;
                let y = b.step(m, |t| {
                    let s = sc.front().context("a residual without its shortcut")?;
                    Ok(o.conv(&r.conv2.conv, &taps3(t), h, w, 1, false, Some(s))?.0)
                })?;
                if let Some(y) = y {
                    sc.pop_front();
                    ys.push(y);
                }
                Ok(())
            };
            if mid.is_some() {
                second(b, mid, sc, &mut ys)?;
            }
            if end {
                second(b, None, sc, &mut ys)?;
            }
        }
        (Stage::Up(u), State::Up { win, first }) => {
            let frames: Vec<O::F> = match &u.time {
                None => x.into_iter().collect(),
                Some(tc) => match win.step(x, |t| o.conv_halves(&tc.conv, &taps3(t), h, w))? {
                    Some([p, q]) => {
                        if std::mem::take(first) {
                            vec![q]
                        } else {
                            vec![p, q]
                        }
                    }
                    None => Vec::new(),
                },
            };
            for f in &frames {
                ys.push(o.conv(&u.conv, &[Some(f)], h, w, 1, true, None)?.0);
            }
            return Ok((ys, 2 * h, 2 * w));
        }
        _ => bail!("a stage with another stage's state"),
    }
    Ok((ys, h, w))
}

#[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
mod dev {
    //! [`super::TurboVaed::decode_on`] over [`crate::cuda_vae`]'s device frames.
    use super::*;
    use crate::cuda_vae::{DFrame, Engine, Out, Pass};

    /// `OXINFER_MAGI2_VAE_GPU=0` keeps the decode on the host.
    const OFF: &str = "OXINFER_MAGI2_VAE_GPU";

    pub(super) fn decode(v: &TurboVaed, z: &Latents, sink: &mut FrameSink) -> Option<Result<()>> {
        static ENGINE: std::sync::OnceLock<Option<Engine>> = std::sync::OnceLock::new();
        // (Nothing active, or inside `gpu::on_cpu`: the host, without deciding the engine.)
        crate::gpu::active()?;
        let e = ENGINE.get_or_init(|| Engine::new(OFF)).as_ref()?;
        // A sink error is the caller's, not the device's: it ends the pass and is returned; so
        // does a device failure once frames went out (the host would hand them over again).
        let (mut failed, mut sent) = (None, 0);
        let r = e.pass(|p| {
            v.decode_on(&mut Dev(p), z, &mut |i, f, h, w| {
                sent += 1;
                sink(i, f, h, w).inspect_err(|e| failed = Some(format!("{e:#}")))
            })
        });
        match (r, failed) {
            (_, Some(e)) => Some(Err(anyhow::anyhow!(e))),
            (Some(()), None) => Some(Ok(())),
            (None, None) if sent > 0 => Some(Err(anyhow::anyhow!("TurboVAED: the device pass failed after {sent} frames"))),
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
    }

    #[cfg(test)]
    mod tests {
        use super::super::super::wan_vae::tests::{close, data, wave};
        use super::*;
        use crate::cuda::CudaBackend;

        /// The device decode against the host's on the tiny decoder (skipped without an NVIDIA
        /// GPU): two windows and a padded one.
        #[test]
        fn device_matches_host() {
            let Ok(be) = CudaBackend::new(0) else { return };
            let e = Engine::build(&be).unwrap();
            let mut v = TurboVaed::load(&data().join("turbo_tiny.json"), &data().join("turbo_tiny.safetensors")).unwrap();
            v.mean = MEAN[..4].to_vec();
            v.std = STD[..4].to_vec();
            for t in [5, 2] {
                let z = Latents::new(4, t, 2, 3, wave(4 * t * 6, t).iter().map(|v| v * 2.0).collect()).unwrap();
                let mut host = Vec::new();
                v.decode_on(&mut Host, &z, &mut |_, f, _, _| {
                    host.extend_from_slice(f);
                    Ok(())
                })
                .unwrap();
                let dev = e
                    .pass(|p| {
                        let mut out = Vec::new();
                        v.decode_on(&mut Dev(p), &z, &mut |_, f, _, _| {
                            out.extend_from_slice(f);
                            Ok(())
                        })?;
                        Ok(out)
                    })
                    .expect("the engine declined");
                close(&format!("device decode of {t} latent frames"), &dev, &host, 1e-4);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::wan_vae::tests::{clip_of, close, data, reference, wave};
    use super::*;

    fn tiny(weights: &str) -> TurboVaed {
        let mut v = TurboVaed::load(&data().join("turbo_tiny.json"), &data().join(weights)).unwrap();
        v.mean = MEAN[..4].to_vec();
        v.std = STD[..4].to_vec();
        v
    }

    #[test]
    fn windows_follow_the_reference() {
        let v = tiny("turbo_tiny.safetensors");
        // first 3, step 2: 5 frames are [0, 4) and [2, 5).
        assert_eq!(v.windows(5), (vec![(0, 4, true, 0, 4), (2, 5, false, 4, 0)], 0));
        assert_eq!(v.windows(2), (vec![(0, 3, true, 0, 0)], 1));
        assert_eq!(v.windows(6).1, 1);
        assert_eq!(v.windows(9).0.len(), 4);
    }

    #[test]
    fn tiny_matches_reference() {
        for weights in ["turbo_tiny.safetensors", "turbo_tiny.ckpt"] {
            let v = tiny(weights);
            assert_eq!((v.scale(), v.scale_t()), (16, 4));
            for (name, t) in [("turbo_dec5", 5), ("turbo_dec2", 2)] {
                let z = Latents::new(4, t, 1, 2, wave(4 * t * 2, 3 + t).iter().map(|v| v * 2.0).collect()).unwrap();
                let mut data = Vec::new();
                let (mut n, mut oh, mut ow) = (0, 0, 0);
                v.decode_on(&mut Host, &z, &mut |i, f, h, w| {
                    assert_eq!(i, n);
                    data.extend_from_slice(f);
                    (n, oh, ow) = (n + 1, h, w);
                    Ok(())
                })
                .unwrap();
                let clip = Clip::new(n, oh, ow, data).unwrap();
                let (want, shape) = reference(name);
                assert_eq!([3, clip.t, clip.h, clip.w], shape[..], "{weights} {name}");
                close(&format!("{weights} {name}"), &clip.data, &clip_of(&want, &shape), 1e-5);
            }
        }
    }

    #[test]
    fn rejects_other_latents() {
        let v = tiny("turbo_tiny.safetensors");
        let z = Latents::new(3, 1, 1, 1, vec![0.0; 3]).unwrap();
        assert!(v.decode(&z).is_err());
    }
}
