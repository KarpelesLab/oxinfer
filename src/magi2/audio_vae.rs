//! MAGI-2-preview's audio VAE: the Oobleck autoencoder of Stable Audio Open 1.0
//! (`stable-audio-open-1.0/model.safetensors`, the `pretransform.model.*` tensors of the whole
//! Stable Audio Open checkpoint; `model_config.json`'s `model.pretransform.config`). Ported from
//! `inference/model/sa_audio_vae.py` and `inference/pipeline/audio_decoder.py` of
//! sand-ai/MAGI-2-preview (Apache-2.0; itself extracted from Stability-AI/stable-audio-tools).
//!
//! Decoding (64 latent channels, one latent per 2048 samples, stereo 44.1 kHz):
//! 1. A convolution of 7 to `channels * c_mults[-1]` (2048).
//! 2. One block per stride, the deepest first (8, 8, 4, 4, 2): SnakeBeta, a transposed
//!    convolution of `2 * stride` (padding `stride / 2`) halving the channels, then three
//!    residual units `x + conv1(snake(conv7_dilated(snake(x))))` with dilations 1, 3 and 9.
//! 3. SnakeBeta, a convolution of 7 to the two channels without bias (no tanh in this release).
//!
//! Encoding mirrors it (a convolution of 7, per stride three residual units, SnakeBeta and a
//! strided convolution of `2 * stride` doubling the channels, then SnakeBeta and a convolution
//! of 3 to `2 * latent` channels); the VAE bottleneck splits them into the posterior's mean and
//! scale (`std = softplus(scale) + 1e-4`). [`SaoAudioVae::encode`] returns the mean (the
//! reference draws `mean + std * noise`; [`SaoAudioVae::encode_posterior`] gives both).
//!
//! SnakeBeta is `x + sin(exp(alpha) x)^2 / (exp(beta) + 1e-9)` per channel, without
//! anti-aliasing. Every convolution is weight-normalized (`weight_g` / `weight_v`, folded at
//! load). The same Oobleck networks are the εar-VAE's ([`super::ear_vae`]), which is why
//! [`Oobleck`] takes a tensor prefix.
//!
//! The preview's pipeline treats the latents as 25 per second (`audio_latent_fps`, 51.2 kHz
//! worth of samples) and shortens the decoded waveform by 441/512 with `scipy.signal.resample`
//! (an FFT resampling) to 44.1 kHz: [`SaoAudioVae::decode_preview`]. Its latent rescale
//! (`SA_RESCALE_MEAN = [0]`, `SA_RESCALE_STD = [1]`) is the identity and is left out.
//!
//! Activations are `[time, channels]`; the public functions take and return channel-major
//! `[channels, time]` buffers.

use crate::arktts::codec::{Conv, Snake, bufs, rows_par, weight};
use crate::minimax_h3::audio_vae::{Up, conv};
use crate::safetensors::ModelFiles;
use anyhow::{Context, Result, bail};
use serde_json::Value;
use std::path::Path;

/// The tensor prefix of the autoencoder in Stable Audio Open's checkpoint.
pub const SAO_PREFIX: &str = "pretransform.model.";

/// The preview pipeline's time stretch after decoding (`resample_audio_sinc(audio, 441 / 512)`).
pub const PREVIEW_STRETCH: (usize, usize) = (441, 512);

/// An Oobleck encoder / decoder pair's shape (`OobleckEncoder` / `OobleckDecoder` arguments).
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct OobleckConfig {
    /// Audio channels in (encoder) and out (decoder): 2.
    pub io_channels: usize,
    /// The base width (128).
    pub channels: usize,
    /// Width multipliers per stage (without the leading 1 the reference prepends).
    pub c_mults: Vec<usize>,
    /// Downsampling per stage, shallowest first.
    pub strides: Vec<usize>,
    /// Latent channels the decoder reads (64); the encoder writes twice that (mean and scale).
    pub latent_dim: usize,
    /// SnakeBeta activations (true in both releases) or ELU.
    pub use_snake: bool,
    /// tanh after the decoder's last convolution (false in both releases).
    pub final_tanh: bool,
    pub sample_rate: u32,
}

impl OobleckConfig {
    /// Samples per latent: the product of the strides.
    pub fn hop(&self) -> usize {
        self.strides.iter().product()
    }

    /// From the `decoder.config` / `encoder.config` objects of a Stable Audio Tools autoencoder
    /// configuration (the encoder's is only checked against the decoder's).
    pub fn from_json(decoder: &Value, encoder: Option<&Value>, sample_rate: u32) -> Result<Self> {
        let usizes = |v: &Value, k: &str| -> Result<Vec<usize>> {
            v.get(k)
                .and_then(|a| a.as_array())
                .with_context(|| format!("audio VAE config: no {k}"))?
                .iter()
                .map(|x| x.as_u64().map(|x| x as usize).with_context(|| format!("audio VAE config: bad {k}")))
                .collect()
        };
        let num = |v: &Value, k: &str, d: usize| v.get(k).and_then(|x| x.as_u64()).map_or(d, |x| x as usize);
        let flag = |v: &Value, k: &str, d: bool| v.get(k).and_then(|x| x.as_bool()).unwrap_or(d);
        if flag(decoder, "use_nearest_upsample", false) {
            bail!("audio VAE: the nearest-neighbour upsampling decoder is not supported");
        }
        if flag(decoder, "antialias_activation", false) {
            bail!("audio VAE: anti-aliased activations are not supported");
        }
        let cfg = Self {
            io_channels: num(decoder, "out_channels", 2),
            channels: num(decoder, "channels", 128),
            c_mults: usizes(decoder, "c_mults")?,
            strides: usizes(decoder, "strides")?,
            latent_dim: num(decoder, "latent_dim", 32),
            use_snake: flag(decoder, "use_snake", false),
            final_tanh: flag(decoder, "final_tanh", true),
            sample_rate,
        };
        if cfg.c_mults.is_empty() || cfg.c_mults.len() != cfg.strides.len() {
            bail!("audio VAE config: {} widths for {} strides", cfg.c_mults.len(), cfg.strides.len());
        }
        if let Some(e) = encoder {
            let same = usizes(e, "c_mults")? == cfg.c_mults
                && usizes(e, "strides")? == cfg.strides
                && num(e, "channels", 128) == cfg.channels
                && num(e, "in_channels", 2) == cfg.io_channels
                && num(e, "latent_dim", 32) == 2 * cfg.latent_dim
                && flag(e, "use_snake", false) == cfg.use_snake;
            if !same {
                bail!("audio VAE config: the encoder does not mirror the decoder");
            }
        }
        Ok(cfg)
    }

    /// Stable Audio Open's `model_config.json` (its `model.pretransform`).
    pub fn from_sao_json(c: &Value) -> Result<Self> {
        let p = c
            .pointer("/model/pretransform/config")
            .context("model_config.json: no model.pretransform.config")?;
        let dec = p.pointer("/decoder/config").context("model_config.json: no pretransform decoder")?;
        for part in ["encoder", "decoder"] {
            if let Some(t) = p.pointer(&format!("/{part}/type")).and_then(|t| t.as_str())
                && t != "oobleck"
            {
                bail!("model_config.json: the {part} is {t}, only oobleck is supported");
            }
        }
        if let Some(t) = p.pointer("/bottleneck/type").and_then(|t| t.as_str())
            && t != "vae"
        {
            bail!("model_config.json: the bottleneck is {t}, only vae is supported");
        }
        let rate = c.get("sample_rate").and_then(|v| v.as_u64()).unwrap_or(44100) as u32;
        let cfg = Self::from_json(dec, p.pointer("/encoder/config"), rate)?;
        if let Some(d) = p.get("downsampling_ratio").and_then(|v| v.as_u64())
            && d as usize != cfg.hop()
        {
            bail!("model_config.json: downsampling_ratio {d} but strides of {}", cfg.hop());
        }
        Ok(cfg)
    }
}

fn bias(f: &ModelFiles, p: &str, n: usize) -> Result<Vec<f32>> {
    let name = format!("{p}.bias");
    if !f.has(&name) {
        return Ok(vec![0.0; n]);
    }
    let b = f.f32(&name)?;
    if b.len() != n {
        bail!("{name}: {} values, expected {n}", b.len());
    }
    Ok(b)
}

/// `y += x` over rows of `c`.
fn add(y: &mut [f32], x: &[f32], c: usize) {
    rows_par(y, c, |r, row| {
        for (v, &o) in row.iter_mut().zip(&x[r * c..(r + 1) * c]) {
            *v += o;
        }
    });
}

/// SnakeBeta (log-scale `alpha` and `beta`) or ELU.
enum Act {
    Snake(Snake),
    Elu,
}

impl Act {
    fn load(f: &ModelFiles, p: &str, snake: bool, channels: usize) -> Result<Self> {
        if !snake {
            return Ok(Self::Elu);
        }
        let alpha = f.f32(&format!("{p}.alpha"))?;
        let beta = f.f32(&format!("{p}.beta"))?;
        if alpha.len() != channels || beta.len() != channels {
            bail!("{p}: SnakeBeta of {} / {} channels, expected {channels}", alpha.len(), beta.len());
        }
        let inv = beta.iter().map(|&b| 1.0 / (b.exp() + 1e-9)).collect();
        Ok(Self::Snake(Snake::new(alpha.iter().map(|a| a.exp()).collect(), inv)))
    }

    fn apply(&self, x: &mut [f32]) {
        match self {
            Self::Snake(s) => s.apply(x),
            Self::Elu => x.iter_mut().for_each(|v| {
                if *v < 0.0 {
                    *v = v.exp_m1();
                }
            }),
        }
    }

    /// A copy of `x` through the activation.
    fn of(&self, x: &[f32]) -> Vec<f32> {
        let mut a = bufs::take(x.len());
        a.copy_from_slice(x);
        self.apply(&mut a);
        a
    }
}

/// `x + conv1(act(conv7_dilated(act(x))))`.
struct ResUnit {
    a1: Act,
    c1: Conv,
    a2: Act,
    c2: Conv,
}

impl ResUnit {
    fn load(f: &ModelFiles, p: &str, c: usize, dilation: usize, snake: bool) -> Result<Self> {
        let c1 = conv(f, &format!("{p}.layers.1"), dilation)?;
        let c2 = conv(f, &format!("{p}.layers.3"), 1)?;
        if c1.c_in() != c || c1.c_out != c || c2.c_out != c {
            bail!("{p}: a residual unit that does not keep {c} channels");
        }
        // The εar-VAE's units run one activation module twice; its checkpoint stores it under
        // both names.
        let second = if f.has(&format!("{p}.layers.2.alpha")) || !snake { 2 } else { 0 };
        Ok(Self {
            a1: Act::load(f, &format!("{p}.layers.0"), snake, c)?,
            c1,
            a2: Act::load(f, &format!("{p}.layers.{second}"), snake, c)?,
            c2,
        })
    }

    fn forward(&self, x: &mut [f32], t: usize) {
        let a = self.a1.of(x);
        let (mut h, _) = self.c1.forward(&a, t);
        bufs::give(a);
        self.a2.apply(&mut h);
        let (o, _) = self.c2.forward(&h, t);
        bufs::give(h);
        add(x, &o, self.c2.c_out);
        bufs::give(o);
    }
}

struct DecBlock {
    act: Act,
    up: Up,
    res: [ResUnit; 3],
}

struct EncBlock {
    res: [ResUnit; 3],
    act: Act,
    down: Conv,
}

fn res3(f: &ModelFiles, p: &str, first: usize, c: usize, snake: bool) -> Result<[ResUnit; 3]> {
    Ok([
        ResUnit::load(f, &format!("{p}.layers.{first}"), c, 1, snake)?,
        ResUnit::load(f, &format!("{p}.layers.{}", first + 1), c, 3, snake)?,
        ResUnit::load(f, &format!("{p}.layers.{}", first + 2), c, 9, snake)?,
    ])
}

/// The Oobleck decoder: latents `[t, latent_dim]` to audio `[t * hop, io_channels]`.
pub struct OobleckDecoder {
    conv_in: Conv,
    blocks: Vec<DecBlock>,
    act_out: Act,
    conv_out: Conv,
    tanh: bool,
    latent: usize,
}

impl OobleckDecoder {
    /// The decoder's tensors under `{prefix}decoder.layers.*`.
    pub fn load(f: &ModelFiles, prefix: &str, cfg: &OobleckConfig) -> Result<Self> {
        let p = format!("{prefix}decoder.layers");
        let n = cfg.strides.len();
        let width = |i: usize| cfg.channels * if i == 0 { 1 } else { cfg.c_mults[i - 1] };
        let conv_in = conv(f, &format!("{p}.0"), 1)?;
        if conv_in.c_in() != cfg.latent_dim || conv_in.c_out != width(n) {
            bail!(
                "{p}.0: {} -> {} channels, expected {} -> {}",
                conv_in.c_in(),
                conv_in.c_out,
                cfg.latent_dim,
                width(n)
            );
        }
        let mut blocks = Vec::with_capacity(n);
        for (j, i) in (1..=n).rev().enumerate() {
            let b = format!("{p}.{}", j + 1);
            let (ci, co) = (width(i), width(i - 1));
            let up = Up::load(f, &format!("{b}.layers.1"), cfg.strides[i - 1])?;
            if up.channels() != (ci, co) {
                bail!("{b}.layers.1: {:?} channels, expected ({ci}, {co})", up.channels());
            }
            blocks.push(DecBlock {
                act: Act::load(f, &format!("{b}.layers.0"), cfg.use_snake, ci)?,
                up,
                res: res3(f, &b, 2, co, cfg.use_snake)?,
            });
        }
        let conv_out = conv(f, &format!("{p}.{}", n + 2), 1)?;
        if conv_out.c_in() != width(0) || conv_out.c_out != cfg.io_channels {
            bail!("{p}.{}: {} output channels, expected {}", n + 2, conv_out.c_out, cfg.io_channels);
        }
        Ok(Self {
            conv_in,
            blocks,
            act_out: Act::load(f, &format!("{p}.{}", n + 1), cfg.use_snake, width(0))?,
            conv_out,
            tanh: cfg.final_tanh,
            latent: cfg.latent_dim,
        })
    }

    /// Latent rows `[t, latent_dim]` to `[t * hop, io_channels]`.
    pub fn forward(&self, z: &[f32]) -> Result<Vec<f32>> {
        let c = self.latent;
        if z.is_empty() || !z.len().is_multiple_of(c) {
            bail!("audio VAE: {} values are not rows of {c} latents", z.len());
        }
        let (mut x, mut t) = self.conv_in.forward(z, z.len() / c);
        for b in &self.blocks {
            let a = b.act.of(&x);
            bufs::give(x);
            let (y, n) = b.up.forward(&a, t);
            bufs::give(a);
            (x, t) = (y, n);
            for r in &b.res {
                r.forward(&mut x, t);
            }
        }
        let a = self.act_out.of(&x);
        bufs::give(x);
        let (mut y, _) = self.conv_out.forward(&a, t);
        bufs::give(a);
        bufs::clear();
        if self.tanh {
            y.iter_mut().for_each(|v| *v = v.tanh());
        }
        Ok(y)
    }
}

/// The Oobleck encoder: audio `[n, io_channels]` (`n` a multiple of the hop) to the
/// bottleneck's input `[n / hop, 2 * latent_dim]` (mean, then scale).
pub struct OobleckEncoder {
    conv_in: Conv,
    blocks: Vec<EncBlock>,
    act_out: Act,
    conv_out: Conv,
    io: usize,
    hop: usize,
}

impl OobleckEncoder {
    /// The encoder's tensors under `{prefix}encoder.layers.*`.
    pub fn load(f: &ModelFiles, prefix: &str, cfg: &OobleckConfig) -> Result<Self> {
        let p = format!("{prefix}encoder.layers");
        let n = cfg.strides.len();
        let width = |i: usize| cfg.channels * if i == 0 { 1 } else { cfg.c_mults[i - 1] };
        let conv_in = conv(f, &format!("{p}.0"), 1)?;
        if conv_in.c_in() != cfg.io_channels || conv_in.c_out != width(0) {
            bail!("{p}.0: {} -> {} channels", conv_in.c_in(), conv_in.c_out);
        }
        let mut blocks = Vec::with_capacity(n);
        for i in 0..n {
            let b = format!("{p}.{}", i + 1);
            let s = cfg.strides[i];
            let name = format!("{b}.layers.4");
            let (w, shape) = weight(f, &name)?;
            let [co, ci, k] = shape[..] else {
                bail!("{name}: expected a kernel [out, in, k], got {shape:?}")
            };
            if ci != width(i) || co != width(i + 1) || k != 2 * s || !s.is_multiple_of(2) {
                bail!(
                    "{name}: kernel {shape:?} for stride {s} and {} -> {} channels",
                    width(i),
                    width(i + 1)
                );
            }
            blocks.push(EncBlock {
                res: res3(f, &b, 0, ci, cfg.use_snake)?,
                act: Act::load(f, &format!("{b}.layers.3"), cfg.use_snake, ci)?,
                down: Conv::padded(&w, [co, ci, k], bias(f, &name, co)?, s, s.div_ceil(2)),
            });
        }
        let conv_out = conv(f, &format!("{p}.{}", n + 2), 1)?;
        if conv_out.c_out != 2 * cfg.latent_dim {
            bail!("{p}.{}: {} channels, expected {}", n + 2, conv_out.c_out, 2 * cfg.latent_dim);
        }
        Ok(Self {
            conv_in,
            blocks,
            act_out: Act::load(f, &format!("{p}.{}", n + 1), cfg.use_snake, width(n))?,
            conv_out,
            io: cfg.io_channels,
            hop: cfg.hop(),
        })
    }

    /// Audio rows `[n, io_channels]` (`n` a multiple of the hop) to `[n / hop, 2 * latent_dim]`.
    pub fn forward(&self, wave: &[f32]) -> Result<Vec<f32>> {
        let n = wave.len() / self.io;
        if n == 0 || wave.len() != n * self.io || !n.is_multiple_of(self.hop) {
            bail!(
                "audio VAE: {} values are not rows of {} channels, a multiple of {} long",
                wave.len(),
                self.io,
                self.hop
            );
        }
        let (mut x, mut t) = self.conv_in.forward(wave, n);
        for b in &self.blocks {
            for r in &b.res {
                r.forward(&mut x, t);
            }
            let a = b.act.of(&x);
            bufs::give(x);
            let (y, m) = b.down.forward(&a, t);
            bufs::give(a);
            (x, t) = (y, m);
        }
        let a = self.act_out.of(&x);
        bufs::give(x);
        let (y, _) = self.conv_out.forward(&a, t);
        bufs::give(a);
        bufs::clear();
        Ok(y)
    }
}

/// `[rows, cols]` to `[cols, rows]`.
pub(crate) fn transpose(x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut y = vec![0f32; x.len()];
    for r in 0..rows {
        for c in 0..cols {
            y[c * rows + r] = x[r * cols + c];
        }
    }
    y
}

/// An Oobleck autoencoder: the decoder, and the encoder when loaded.
pub struct Oobleck {
    pub cfg: OobleckConfig,
    pub decoder: OobleckDecoder,
    pub encoder: Option<OobleckEncoder>,
}

impl Oobleck {
    pub fn load(f: &ModelFiles, prefix: &str, cfg: OobleckConfig, encoder: bool) -> Result<Self> {
        Ok(Self {
            decoder: OobleckDecoder::load(f, prefix, &cfg)?,
            encoder: if encoder {
                Some(OobleckEncoder::load(f, prefix, &cfg)?)
            } else {
                None
            },
            cfg,
        })
    }

    /// Latent rows `[t, latent_dim]` to channel-major audio `[io_channels, t * hop]`.
    pub fn decode_rows(&self, rows: &[f32]) -> Result<Vec<f32>> {
        let y = self.decoder.forward(rows)?;
        let io = self.cfg.io_channels;
        Ok(transpose(&y, y.len() / io, io))
    }

    /// Channel-major audio `[io_channels, n]` to the posterior's mean and standard deviation,
    /// each `[t, latent_dim]` rows with `t = ceil(n / hop)` (the audio zero-padded to whole
    /// latents). `std_of(scale)` is the bottleneck's deviation.
    pub fn encode_rows(&self, pcm: &[f32], std_of: impl Fn(f32) -> f32) -> Result<(Vec<f32>, Vec<f32>)> {
        let enc = self.encoder.as_ref().context("audio VAE: loaded without its encoder")?;
        let (io, hop, c) = (self.cfg.io_channels, self.cfg.hop(), self.cfg.latent_dim);
        let n = pcm.len() / io;
        if n == 0 || pcm.len() != n * io {
            bail!("audio VAE: {} values are not {io} channels of audio", pcm.len());
        }
        let padded = n.div_ceil(hop) * hop;
        let mut rows = vec![0f32; padded * io];
        for ch in 0..io {
            for (i, &v) in pcm[ch * n..(ch + 1) * n].iter().enumerate() {
                rows[i * io + ch] = v;
            }
        }
        let y = enc.forward(&rows)?;
        let t = y.len() / (2 * c);
        let mut mean = Vec::with_capacity(t * c);
        let mut std = Vec::with_capacity(t * c);
        for row in y.chunks(2 * c) {
            mean.extend_from_slice(&row[..c]);
            std.extend(row[c..].iter().map(|&s| std_of(s)));
        }
        Ok((mean, std))
    }
}

/// `log(1 + exp(x))` as PyTorch's `softplus` (linear above 20).
pub(crate) fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

/// Stable Audio Open 1.0's autoencoder, as MAGI-2-preview loads it.
pub struct SaoAudioVae {
    pub vae: Oobleck,
}

impl SaoAudioVae {
    /// Loads the decoder and the encoder from `dir` (`model_config.json` and `model.safetensors`,
    /// the whole Stable Audio Open checkpoint or only its `pretransform.model.*` tensors).
    pub fn load(dir: &Path) -> Result<Self> {
        Self::load_parts(dir, true)
    }

    /// Loads the decoder only (what the pipeline needs; half the memory).
    pub fn load_decoder(dir: &Path) -> Result<Self> {
        Self::load_parts(dir, false)
    }

    fn load_parts(dir: &Path, encoder: bool) -> Result<Self> {
        let c: Value = crate::config::read_config(&dir.join("model_config.json"))?;
        let cfg = OobleckConfig::from_sao_json(&c)?;
        let files = ModelFiles::open_file(&dir.join("model.safetensors"), false)?;
        Self::from_files(cfg, &files, encoder)
    }

    pub fn from_files(cfg: OobleckConfig, f: &ModelFiles, encoder: bool) -> Result<Self> {
        Ok(Self {
            vae: Oobleck::load(f, SAO_PREFIX, cfg, encoder)?,
        })
    }

    pub fn sample_rate(&self) -> u32 {
        self.vae.cfg.sample_rate
    }

    /// Latent channels (64).
    pub fn latent_channels(&self) -> usize {
        self.vae.cfg.latent_dim
    }

    /// Samples per latent (2048).
    pub fn hop(&self) -> usize {
        self.vae.cfg.hop()
    }

    /// Latents `[latent_channels, t]` (channel-major, as `vae.decode` takes them) to stereo audio
    /// `[2, t * hop]` at the sample rate.
    pub fn decode(&self, latents: &[f32]) -> Result<Vec<f32>> {
        let c = self.latent_channels();
        if latents.is_empty() || !latents.len().is_multiple_of(c) {
            bail!("audio VAE: {} values are not {c} latent channels", latents.len());
        }
        self.decode_rows(&transpose(latents, c, latents.len() / c))
    }

    /// Latent rows `[t, latent_channels]` (the DiT's audio tokens) to `[2, t * hop]`.
    pub fn decode_rows(&self, rows: &[f32]) -> Result<Vec<f32>> {
        self.vae.decode_rows(rows)
    }

    /// The preview's `decode_audio`: latent rows `[t, latent_channels]` decoded, then each
    /// channel resampled by FFT to `floor(t * hop * 441 / 512)` samples: `[2, that]` at 44.1 kHz.
    pub fn decode_preview(&self, rows: &[f32]) -> Result<Vec<f32>> {
        let y = self.decode_rows(rows)?;
        Ok(stretch(&y, self.vae.cfg.io_channels, PREVIEW_STRETCH))
    }

    /// Stereo audio `[2, n]` at the sample rate to the posterior mean `[latent_channels,
    /// ceil(n / hop)]` (the audio zero-padded to whole latents).
    pub fn encode(&self, pcm: &[f32]) -> Result<Vec<f32>> {
        Ok(self.encode_posterior(pcm)?.0)
    }

    /// The posterior's mean and standard deviation (`softplus(scale) + 1e-4`), each
    /// `[latent_channels, t]`: a sample is `mean + std * noise`.
    pub fn encode_posterior(&self, pcm: &[f32]) -> Result<(Vec<f32>, Vec<f32>)> {
        let (m, s) = self.vae.encode_rows(pcm, |s| softplus(s) + 1e-4)?;
        let c = self.latent_channels();
        let t = m.len() / c;
        Ok((transpose(&m, t, c), transpose(&s, t, c)))
    }
}

/// Every channel of channel-major `x` (`[channels, n]`) resampled by [`resample_fft`] to
/// `floor(n * num / den)` samples.
pub fn stretch(x: &[f32], channels: usize, (num, den): (usize, usize)) -> Vec<f32> {
    let n = x.len() / channels.max(1);
    let m = n * num / den;
    x.chunks(n.max(1)).flat_map(|ch| resample_fft(ch, m)).collect()
}

/// `scipy.signal.resample(x, num)` of a real signal: its spectrum truncated (or zero-padded) to
/// `num` samples, the Nyquist bin split or joined as scipy does, scaled by `num / len`.
pub fn resample_fft(x: &[f32], num: usize) -> Vec<f32> {
    use crate::whisper::mel::Fft;
    let nx = x.len();
    if nx == 0 || num == 0 {
        return vec![0.0; num];
    }
    let mut spec = vec![(0f64, 0f64); nx];
    let input: Vec<(f64, f64)> = x.iter().map(|&v| (v as f64, 0.0)).collect();
    Fft::new(nx).run(&input, &mut spec);
    // Y = rfft(x)[..n / 2 + 1] in a spectrum of num / 2 + 1 bins.
    let n = num.min(nx);
    let mut y = vec![(0f64, 0f64); num / 2 + 1];
    y[..n / 2 + 1].copy_from_slice(&spec[..n / 2 + 1]);
    if n.is_multiple_of(2) {
        let k = n / 2;
        let f = if num < nx {
            2.0
        } else if nx < num {
            0.5
        } else {
            1.0
        };
        y[k].0 *= f;
        y[k].1 *= f;
    }
    // irfft: the Hermitian spectrum of num bins (the imaginary parts of the DC and, for an even
    // length, the Nyquist bin dropped), inverted as conj(DFT(conj(Z))) / num.
    let mut z = vec![(0f64, 0f64); num];
    for k in 0..=num / 2 {
        let (re, im) = y[k];
        let im = if k == 0 || (num.is_multiple_of(2) && k == num / 2) {
            0.0
        } else {
            im
        };
        z[k] = (re, -im);
        if k != 0 && k != num - k {
            z[num - k] = (re, im);
        }
    }
    let mut out = vec![(0f64, 0f64); num];
    Fft::new(num).run(&z, &mut out);
    let scale = 1.0 / nx as f64;
    out.iter().map(|&(re, _)| (re * scale) as f32).collect()
}

#[cfg(all(test, has_test_data))]
pub(crate) mod tests {
    use super::*;

    /// A tensor of a fixture file.
    pub(crate) fn fixture(name: &str) -> ModelFiles {
        let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data").join(name);
        ModelFiles::open_file(&p, false).unwrap()
    }

    /// The largest absolute difference, after checking the lengths match.
    pub(crate) fn max_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
    }

    fn sao() -> (ModelFiles, Value) {
        let f = fixture("magi2_audio_sao_tiny.safetensors");
        let c = serde_json::from_str(f.metadata("config").unwrap()).unwrap();
        (f, c)
    }

    /// `tools/magi2_audio_tiny.py`: a tiny Stable Audio Open autoencoder (strides 2 and 4, 3
    /// latent channels) through MAGI-2-preview's `sa_audio_vae.py` in float32.
    #[test]
    fn sao_decode_matches_the_reference() {
        let (f, c) = sao();
        let vae = SaoAudioVae::from_files(OobleckConfig::from_sao_json(&c).unwrap(), &f, true).unwrap();
        assert_eq!((vae.hop(), vae.latent_channels(), vae.sample_rate()), (8, 3, 44100));
        let y = vae.decode(&f.f32("test.latents").unwrap()).unwrap();
        let want = f.f32("test.decoded").unwrap();
        let d = max_diff(&y, &want);
        let peak = want.iter().fold(0f32, |m, v| m.max(v.abs()));
        assert!(d <= 2e-5 * peak.max(1.0), "max diff {d} (peak {peak})");
    }

    #[test]
    fn sao_preview_stretch_matches_scipy() {
        let (f, c) = sao();
        let vae = SaoAudioVae::from_files(OobleckConfig::from_sao_json(&c).unwrap(), &f, false).unwrap();
        let lat = f.f32("test.latents").unwrap();
        let y = vae.decode_preview(&transpose(&lat, 3, lat.len() / 3)).unwrap();
        let want = f.f32("test.stretched").unwrap();
        assert_eq!(y.len(), 2 * 441);
        let d = max_diff(&y, &want);
        assert!(d < 1e-4, "max diff {d}");
        assert!(vae.encode(&[0.0; 16]).is_err(), "loaded without the encoder");
    }

    #[test]
    fn sao_encode_matches_the_reference() {
        let (f, c) = sao();
        let vae = SaoAudioVae::from_files(OobleckConfig::from_sao_json(&c).unwrap(), &f, true).unwrap();
        let (m, s) = vae.encode_posterior(&f.f32("test.wave").unwrap()).unwrap();
        assert!(max_diff(&m, &f.f32("test.enc_mean").unwrap()) < 1e-4);
        assert!(max_diff(&s, &f.f32("test.enc_std").unwrap()) < 1e-4);
        // A waveform that is not whole latents is zero-padded to them.
        let w = f.f32("test.wave").unwrap();
        let short: Vec<f32> = w.chunks(160).flat_map(|ch| ch[..155].to_vec()).collect();
        assert_eq!(vae.encode(&short).unwrap().len(), 3 * 20);
    }

    /// The same network with ELU activations and the final tanh.
    #[test]
    fn elu_variant_matches_the_reference() {
        let f = fixture("magi2_audio_sao_tiny.safetensors");
        let c: Value = serde_json::from_str(f.metadata("elu_config").unwrap()).unwrap();
        let cfg = OobleckConfig::from_sao_json(&c).unwrap();
        assert!(!cfg.use_snake && cfg.final_tanh);
        let vae = Oobleck::load(&f, &format!("elu.{SAO_PREFIX}"), cfg, true).unwrap();
        let lat = f.f32("test.latents").unwrap();
        let y = vae.decode_rows(&transpose(&lat, 3, lat.len() / 3)).unwrap();
        assert!(max_diff(&y, &f.f32("elu.test.decoded").unwrap()) < 2e-5);
        let (m, _) = vae.encode_rows(&f.f32("test.wave").unwrap(), |s| s).unwrap();
        assert!(max_diff(&transpose(&m, 20, 3), &f.f32("elu.test.enc_mean").unwrap()) < 1e-4);
    }

    /// `scipy.signal.resample` up and down, odd and even lengths, against a direct DFT.
    #[test]
    fn resample_fft_matches_a_direct_dft() {
        let x: Vec<f32> = (0..30).map(|i| ((i * 7 % 11) as f32 - 5.0) / 3.0).collect();
        for num in [12, 13, 30, 41, 60] {
            let nx = x.len();
            let n = num.min(nx);
            let dft = |k: usize| {
                let (mut re, mut im) = (0f64, 0f64);
                for (j, &v) in x.iter().enumerate() {
                    let a = -2.0 * std::f64::consts::PI * (j * k) as f64 / nx as f64;
                    re += v as f64 * a.cos();
                    im += v as f64 * a.sin();
                }
                (re, im)
            };
            let mut y = vec![(0f64, 0f64); num / 2 + 1];
            for (k, v) in y.iter_mut().enumerate().take(n / 2 + 1) {
                *v = dft(k);
            }
            if n % 2 == 0 && num != nx {
                let f = if num < nx { 2.0 } else { 0.5 };
                y[n / 2].0 *= f;
                y[n / 2].1 *= f;
            }
            let want: Vec<f32> = (0..num)
                .map(|j| {
                    let mut s = y[0].0;
                    for (k, &(re, im)) in y.iter().enumerate().skip(1) {
                        let a = 2.0 * std::f64::consts::PI * (j * k) as f64 / num as f64;
                        let w = if num % 2 == 0 && k == num / 2 { 1.0 } else { 2.0 };
                        let im = if w == 1.0 { 0.0 } else { im };
                        s += w * (re * a.cos() - im * a.sin());
                    }
                    (s / nx as f64) as f32
                })
                .collect();
            let got = resample_fft(&x, num);
            assert!(max_diff(&got, &want) < 1e-5, "num {num}");
        }
        // The same length is the signal itself.
        assert!(max_diff(&resample_fft(&x, 30), &x) < 1e-5);
    }
}
