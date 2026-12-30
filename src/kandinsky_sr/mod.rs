//! Kandinsky ImageSR 2.0 (`kandinskylab/Kandinsky-ImageSR-2.0`): image super-resolution at x2
//! and x4, and enhancement at the input's own size (x1), following the release's
//! `kandinsky_image_sr.KandinskyImageSRPipeline`:
//!
//! - the input is cut into tiles of `1024 / scale` pixels overlapping by a quarter (inputs
//!   smaller than a tile are padded by repeating their last row and column);
//! - each tile is scaled to 1024 x 1024 with PyTorch's bicubic filter and encoded by the FLUX.1
//!   VAE (the posterior's mean times `scaling_factor`, without the shift FLUX.1 applies);
//! - the transformer ([`transformer`]) predicts a flow velocity `v` for that latent at one fixed
//!   timestep `t`, and the corrected latent is `latent - t v`: one pass per tile, no noise, no
//!   text, no seed;
//! - the corrected latent is decoded, and the tiles are blended with Hann windows that stay at
//!   1 on the sides of a tile that are the image's border.
//!
//! `t` sets how much the model changes: a default per scale (`one_step_t_by_factor` of
//! `model_index.json`), or one of nine "creativity" levels per scale; it must be a timestep the
//! transformer has tables for.

#[doc(hidden)]
pub mod tiny;
pub mod transformer;

use crate::clock::Instant;
use crate::flux::vae::VaeEncoder;
use crate::model::Quant;
pub use crate::sd::Image;
use crate::sd::vae::VaeDecoder;
use crate::video::RgbImage;
use anyhow::{Context, Result, bail};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use transformer::SrTransformer;

/// The timesteps of creativity levels 0 to 8, per scale (the reference's
/// `CREATIVITY_TIMESTEPS`); level 4 is the scale's default.
pub const CREATIVITY_TIMESTEPS: [(usize, [f64; 9]); 3] = [
    (1, [0.005, 0.015, 0.025, 0.035, 0.05, 0.07, 0.086, 0.10, 0.118]),
    (2, [0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.30]),
    (4, [0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38]),
];

/// The x1 levels of an earlier bundle, recognised by an x1 default of 0.025 (the reference's
/// `LEGACY_X1_CREATIVITY_TIMESTEPS`; the released bundle's default is 0.05).
pub const LEGACY_X1_CREATIVITY_TIMESTEPS: [f64; 9] = [0.005, 0.01, 0.015, 0.02, 0.025, 0.035, 0.05, 0.07, 0.10];

/// Whether `dir` is a Kandinsky ImageSR diffusers folder (`model_index.json`'s `_class_name`,
/// or a `transformer/config.json` of the baked ImageSR transformer).
pub fn is_kandinsky_sr(dir: &Path) -> bool {
    let class = |p: &Path| {
        crate::fsx::read(p)
            .ok()
            .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
            .and_then(|v| v["_class_name"].as_str().map(str::to_string))
    };
    class(&dir.join("model_index.json")).is_some_and(|c| c == "KandinskyImageSRPipeline")
        || class(&dir.join("transformer").join("config.json")).is_some_and(|c| c == "KandinskyImageSRBakedTransformer3DModel")
}

/// How to load a [`Pipeline`].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Options {
    /// Precision of the transformer's block matrices.
    pub quant: Quant,
    pub device: crate::platform::DevicePref,
    pub cache_dir: Option<PathBuf>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            quant: Quant::Bf16,
            device: crate::platform::DevicePref::Auto,
            cache_dir: None,
        }
    }
}

impl Options {
    /// Keys of [`Options::set`].
    pub const KEYS: &'static [&'static str] = &["quant", "device", "cache_dir"];

    /// Sets an option by name (the server's `key=value` options).
    pub fn set(&mut self, key: &str, value: &str) -> Result<()> {
        match key {
            "quant" => self.quant = Quant::parse(value).with_context(|| format!("quant: unknown quantization {value:?} (bf16, q8, q4)"))?,
            "device" => {
                self.device = crate::platform::DevicePref::parse(value).with_context(|| format!("device: unknown device {value:?}"))?
            }
            "cache_dir" => self.cache_dir = Some(PathBuf::from(value)),
            _ => bail!("unknown Kandinsky ImageSR option {key:?} ({})", Self::KEYS.join(", ")),
        }
        Ok(())
    }
}

/// One call ([`Pipeline::params`] gives the defaults).
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Params {
    /// The output's size over the input's: one of the model's `upscale_factors` (1, 2, 4).
    pub scale: usize,
    /// A calibrated level 0 to 8 (4 is the scale's default timestep). Not with `one_step_t`.
    pub creativity: Option<usize>,
    /// The timestep itself, in `(0, 1)`: one the transformer has tables for.
    pub one_step_t: Option<f64>,
    /// The fraction of a tile the next one overlaps, in `[0, 1)` (None: the model's, 0.25).
    pub overlap: Option<f64>,
}

impl Params {
    /// Keys of [`Params::set`].
    pub const KEYS: &'static [&'static str] = &["scale", "creativity", "one_step_t", "overlap"];

    /// Sets a setting by name (an empty value clears an optional one).
    pub fn set(&mut self, key: &str, value: &str) -> Result<()> {
        let v = value.trim();
        let num = || -> Result<Option<f64>> {
            if v.is_empty() {
                return Ok(None);
            }
            v.parse()
                .map(Some)
                .with_context(|| format!("{key}: expected a number, got {value:?}"))
        };
        match key {
            "scale" | "upscale" | "upscale_factor" => {
                self.scale = v
                    .trim_start_matches(['x', 'X'])
                    .parse()
                    .with_context(|| format!("{key}: expected 1, 2 or 4, got {value:?}"))?
            }
            "creativity" => {
                self.creativity = if v.is_empty() {
                    None
                } else {
                    Some(
                        v.parse()
                            .with_context(|| format!("creativity: expected a level 0 to 8, got {value:?}"))?,
                    )
                }
            }
            "one_step_t" | "t" => self.one_step_t = num()?,
            "overlap" => self.overlap = num()?,
            _ => bail!("unknown Kandinsky ImageSR setting {key:?} ({})", Self::KEYS.join(", ")),
        }
        Ok(())
    }
}

/// Timings of one call, in seconds.
#[derive(Default, Debug, Clone)]
#[non_exhaustive]
pub struct Timings {
    /// Scaling the tiles and encoding them.
    pub encode: f64,
    pub transformer: f64,
    pub decode: f64,
    /// Tiles run (one transformer pass each).
    pub tiles: usize,
    /// Tokens of a pass.
    pub tokens: usize,
    /// The timestep used.
    pub t: f64,
}

/// The reference's `tile_positions`: where tiles of `tile` start along a side of `length` at
/// steps of `stride`, the last one moved back to end at the side's end.
pub fn tile_positions(length: usize, tile: usize, stride: usize) -> Vec<usize> {
    if length <= tile {
        return vec![0];
    }
    let mut p: Vec<usize> = (0..length - tile).step_by(stride.max(1)).collect();
    if p[p.len() - 1] + tile < length {
        p.push(length - tile);
    }
    p
}

/// The reference's `boundary_aware_window` along one side: a periodic Hann window
/// (`0.5 - 0.5 cos(2 pi i / n)`, in float32 as PyTorch computes it), at 1 over the first half
/// when `first` (the tile touches the image's border there) and over the second when `last`.
pub fn window(n: usize, first: bool, last: bool) -> Vec<f32> {
    let mut w: Vec<f32> = (0..n)
        .map(|i| 0.5 - 0.5 * ((2.0 * std::f64::consts::PI) as f32 * i as f32 / n as f32).cos())
        .collect();
    if first {
        w[..n / 2].fill(1.0);
    }
    if last {
        w[n / 2..].fill(1.0);
    }
    w
}

/// PyTorch's cubic convolution coefficients (`A = -0.75`) for the four taps around a sample
/// `t` past the second.
fn cubic_coefficients(t: f32) -> [f32; 4] {
    const A: f32 = -0.75;
    let c1 = |x: f32| ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
    let c2 = |x: f32| ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A;
    [c2(t + 1.0), c1(t), c1(1.0 - t), c2(2.0 - t)]
}

/// The taps of one output axis: `(first source index - 1, coefficients)`.
fn cubic_taps(scale: f32, dst: usize) -> Vec<(isize, [f32; 4])> {
    (0..dst)
        .map(|i| {
            let real = scale * (i as f32 + 0.5) - 0.5;
            let fl = real.floor();
            (fl as isize - 1, cubic_coefficients(real - fl))
        })
        .collect()
}

/// `F.interpolate(x, size=(th, tw), mode="bicubic", align_corners=False)` of a channels-last
/// image `[h * w, c]`: no antialiasing, source indices clamped to the image, rows interpolated
/// along x first and then along y, in float32. Values can leave the input's range.
pub fn resize_bicubic(x: &[f32], h: usize, w: usize, c: usize, th: usize, tw: usize) -> Vec<f32> {
    resize_bicubic_scaled(x, h, w, c, th, tw, (h as f32 / th as f32, w as f32 / tw as f32))
}

/// Explicit inverse scale factors for PyTorch's `scale_factor` path. These can differ
/// from input/output sizes when the latter were rounded, e.g. DINOv2 positions.
pub(crate) fn resize_bicubic_scaled(x: &[f32], h: usize, w: usize, c: usize, th: usize, tw: usize, inv: (f32, f32)) -> Vec<f32> {
    assert_eq!(x.len(), h * w * c, "image size");
    let (tx, ty) = (cubic_taps(inv.1, tw), cubic_taps(inv.0, th));
    let at = |i: isize, n: usize| i.clamp(0, n as isize - 1) as usize;
    let mut rows = vec![0f32; h * tw * c];
    crate::kernels::for_chunks(&mut rows, tw * c, h * tw > 4096, |y, out| {
        let src = &x[y * w * c..(y + 1) * w * c];
        for (o, (x0, k)) in out.chunks_mut(c).zip(&tx) {
            let p: [usize; 4] = std::array::from_fn(|j| at(x0 + j as isize, w) * c);
            for (ch, v) in o.iter_mut().enumerate() {
                *v = k[0] * src[p[0] + ch] + k[1] * src[p[1] + ch] + k[2] * src[p[2] + ch] + k[3] * src[p[3] + ch];
            }
        }
    });
    let mut y = vec![0f32; th * tw * c];
    let rw = tw * c;
    crate::kernels::for_chunks(&mut y, rw, th * tw > 4096, |oy, out| {
        let (y0, k) = &ty[oy];
        let r: [&[f32]; 4] = std::array::from_fn(|j| &rows[at(y0 + j as isize, h) * rw..][..rw]);
        for (i, v) in out.iter_mut().enumerate() {
            *v = k[0] * r[0][i] + k[1] * r[1][i] + k[2] * r[2][i] + k[3] * r[3][i];
        }
    });
    y
}

/// A Kandinsky ImageSR pipeline (see the module docs).
pub struct Pipeline {
    pub dir: PathBuf,
    pub opts: Options,
    /// The scales the bundle lists (`upscale_factors`).
    pub scales: Vec<usize>,
    /// The default timestep of each scale (`one_step_t_by_factor`).
    pub default_t: Vec<(usize, f64)>,
    /// The side of an output tile in pixels (1024).
    pub tile: usize,
    /// The default overlap of the input tiles (0.25).
    pub overlap: f64,
    /// The rotary scale of `[t, y, x]` (`scale_factor`).
    pub rope_scale: [f32; 3],
    tr: SrTransformer,
    encoder: VaeEncoder,
    decoder: VaeDecoder,
    cancel: Arc<AtomicBool>,
    pub load_secs: f64,
}

/// Dumps for reference checks: `OXINFER_KANDINSKY_SR_DUMP=DIR` writes, for the first tile, its
/// pixels as the VAE sees them (`our_pixels.bin`, `[3, T, T]` in [0, 1]), the encoded latent
/// (`our_lq.bin`, `[16, T/8, T/8]`), the tokens after the first and the last block
/// (`our_block0.bin`, `our_blocks.bin`, `[tokens, width]`), the prediction (`our_v.bin`) and
/// the decoded tile (`our_tile.bin`, `[3, T, T]` in [0, 1]), and the blended image before its
/// conversion to 8 bits (`our_image.bin`, `[3, H, W]`); all f32 LE. It reads from the folder,
/// when present, `lq_in.bin` (the first tile's latent instead of the encoder's) and
/// `latent_in.bin` (the first tile's corrected latent: the transformer is skipped).
fn dump_dir() -> Option<PathBuf> {
    std::env::var_os("OXINFER_KANDINSKY_SR_DUMP").map(PathBuf::from)
}

fn dump(name: &str, v: &[f32]) {
    if let Some(d) = dump_dir() {
        let _ = std::fs::write(d.join(name), v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
    }
}

fn dumped(name: &str, len: usize) -> Result<Option<Vec<f32>>> {
    match dump_dir().map(|d| d.join(name)).filter(|f| f.exists()) {
        Some(f) => {
            let b = std::fs::read(&f).with_context(|| format!("read {}", f.display()))?;
            if b.len() != len * 4 {
                bail!("{}: {} values, expected {len}", f.display(), b.len() / 4);
            }
            Ok(Some(b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()))
        }
        None => Ok(None),
    }
}

impl Pipeline {
    /// Loads a pipeline: `model` is a Kandinsky ImageSR diffusers folder or repo id.
    pub fn load(model: &str, opts: Options) -> Result<Self> {
        let t0 = Instant::now();
        let dir = {
            let p = Path::new(model);
            if p.exists() {
                p.to_path_buf()
            } else {
                #[cfg(feature = "hf")]
                {
                    crate::hf::resolve_diffusers(model, &[], opts.cache_dir.as_deref())?
                }
                #[cfg(not(feature = "hf"))]
                {
                    bail!("{model}: not a local folder (built without the `hf` feature)")
                }
            }
        };
        if !is_kandinsky_sr(&dir) {
            bail!("{}: not a Kandinsky ImageSR diffusers folder", dir.display());
        }
        let index: serde_json::Value = match crate::fsx::read(&dir.join("model_index.json")) {
            Ok(b) => serde_json::from_slice(&b)?,
            Err(_) => serde_json::Value::Null,
        };
        crate::gpu::ensure(opts.device)?;
        let tr_dir = dir.join("transformer");
        let tr = SrTransformer::load(&tr_dir, opts.quant).with_context(|| format!("transformer {}", tr_dir.display()))?;
        // The reference's defaults for what `model_index.json` leaves out.
        let scales: Vec<usize> = match index["upscale_factors"].as_array() {
            Some(a) => a.iter().filter_map(|v| v.as_u64().map(|x| x as usize)).collect(),
            None => vec![1, 2, 4],
        };
        let mut default_t: Vec<(usize, f64)> = match index["one_step_t_by_factor"].as_object() {
            Some(m) => m.iter().filter_map(|(k, v)| Some((k.parse().ok()?, v.as_f64()?))).collect(),
            None => CREATIVITY_TIMESTEPS.iter().map(|(f, v)| (*f, v[4])).collect(),
        };
        if scales.contains(&1) && !default_t.iter().any(|(f, _)| *f == 1) {
            default_t.push((1, CREATIVITY_TIMESTEPS[0].1[4]));
        }
        let tile = index["tile_size"].as_u64().map_or(1024, |v| v as usize);
        if tile != tr.cfg.latent_size * 8 {
            bail!(
                "tile_size {tile} does not match the transformer's {0}x{0} latent tile ({1} pixels)",
                tr.cfg.latent_size,
                tr.cfg.latent_size * 8
            );
        }
        let overlap = index["overlap"].as_f64().unwrap_or(0.25);
        let mut rope_scale = [1f32; 3];
        if let Some(a) = index["scale_factor"].as_array() {
            for (s, v) in rope_scale.iter_mut().zip(a) {
                *s = v.as_f64().unwrap_or(1.0) as f32;
            }
        }
        let vae_dir = dir.join("vae");
        let (encoder, decoder) = Self::load_vae(&vae_dir).with_context(|| format!("VAE {}", vae_dir.display()))?;
        if encoder.latent_channels != tr.cfg.in_dim || decoder.latent_channels != tr.cfg.out_dim {
            bail!(
                "the VAE's {} latent channels do not match the transformer's {} in / {} out",
                encoder.latent_channels,
                tr.cfg.in_dim,
                tr.cfg.out_dim
            );
        }
        Ok(Self {
            dir,
            opts,
            scales,
            default_t,
            tile,
            overlap,
            rope_scale,
            tr,
            encoder,
            decoder,
            cancel: Default::default(),
            load_secs: t0.elapsed().as_secs_f64(),
        })
    }

    /// The VAE's two halves. The pipeline scales latents by `scaling_factor` alone (the
    /// reference does not apply FLUX.1's `shift_factor`), so the decoder is given a shift of 0.
    fn load_vae(dir: &Path) -> Result<(VaeEncoder, VaeDecoder)> {
        let wp = ["diffusion_pytorch_model.safetensors", "diffusion_pytorch_model.fp16.safetensors"]
            .iter()
            .map(|n| dir.join(n))
            .find(|p| crate::fsx::exists(p))
            .context("no VAE weights")?;
        let cfg: serde_json::Value = crate::config::read_config(&dir.join("config.json"))?;
        let levels = cfg["block_out_channels"].as_array().map_or(4, |a| a.len());
        if levels != 4 {
            bail!("a VAE of {levels} levels is not supported (4: 8 pixels a latent pixel)");
        }
        let scaling = cfg["scaling_factor"].as_f64().unwrap_or(0.3611) as f32;
        let mut t = crate::sd::ops::Tensors::open(&wp)?;
        // Weights stored as float32 stay exact (a bf16 pair each) in both halves; the release's
        // are bf16 and run as stored.
        t.set_split_f32(true);
        let decoder = VaeDecoder::from_tensors(&t, scaling, 0.0)?;
        Ok((VaeEncoder::load(&t)?, decoder))
    }

    /// The transformer.
    pub fn transformer(&self) -> &SrTransformer {
        &self.tr
    }

    /// A flag that stops the running (or next) call between tiles (any thread).
    pub fn cancel_handle(&self) -> Arc<AtomicBool> {
        self.cancel.clone()
    }

    /// The default settings: x4 (the reference's default; the largest scale the bundle has
    /// when it has no x4) at the scale's default timestep and the model's overlap.
    pub fn params(&self) -> Params {
        Params {
            scale: if self.scales.contains(&4) {
                4
            } else {
                self.scales.iter().copied().max().unwrap_or(4)
            },
            creativity: None,
            one_step_t: None,
            overlap: None,
        }
    }

    /// The timestep of a call (the reference's `_resolve_timestep`): the creativity level's,
    /// the given one, or the scale's default; refused unless the transformer has its tables.
    pub fn timestep(&self, p: &Params) -> Result<f64> {
        if !self.scales.contains(&p.scale) {
            bail!("this model upscales by {:?}, not by {}", self.scales, p.scale);
        }
        let default = self.default_t.iter().find(|(f, _)| *f == p.scale).map(|(_, t)| *t);
        let t = match (p.creativity, p.one_step_t) {
            (Some(_), Some(_)) => bail!("one_step_t and creativity are mutually exclusive"),
            (Some(level), None) => {
                if level > 8 {
                    bail!("creativity must be a level from 0 to 8, got {level}");
                }
                let table = CREATIVITY_TIMESTEPS
                    .iter()
                    .find(|(f, _)| *f == p.scale)
                    .map(|(_, v)| v)
                    .context("creativity levels exist for x1, x2 and x4 only")?;
                // A bundle whose x1 default is the earlier table's keeps that table.
                let legacy = p.scale == 1
                    && self
                        .default_t
                        .iter()
                        .any(|&(f, t)| f == 1 && t == LEGACY_X1_CREATIVITY_TIMESTEPS[4]);
                if legacy {
                    LEGACY_X1_CREATIVITY_TIMESTEPS[level]
                } else {
                    table[level]
                }
            }
            (None, Some(t)) => t,
            (None, None) => default.with_context(|| format!("no default timestep configured for x{}", p.scale))?,
        };
        if !(t > 0.0 && t < 1.0) {
            bail!("one_step_t must lie in (0, 1), got {t}");
        }
        self.tr.timestep_index(t)?;
        Ok(t)
    }

    fn check_cancel(&self) -> Result<()> {
        if self.cancel.swap(false, Ordering::Relaxed) {
            bail!("cancelled");
        }
        Ok(())
    }

    /// One tile: `pixels` (`[tile * tile, 3]` in [0, 1]) enhanced, in [0, 1].
    fn tile_pass(
        &self,
        pixels: &[f32],
        t: f64,
        ti: usize,
        rope: &crate::flux::rope::Rope,
        first: bool,
        tm: &mut Timings,
    ) -> Result<Vec<f32>> {
        let (tile, l, c) = (self.tile, self.tile / 8, self.tr.cfg.in_dim);
        let t0 = Instant::now();
        let x: Vec<f32> = pixels.iter().map(|&v| v * 2.0 - 1.0).collect();
        let (m, lh, lw) = self.encoder.moments(&x, tile, tile);
        if (lh, lw) != (l, l) {
            bail!("the VAE encoded a {tile}-pixel tile to {lh}x{lw} latents, expected {l}x{l}");
        }
        let scaling = self.decoder.scaling_factor;
        // The posterior's mean (`latent_dist.mode()`), scaled.
        let mut lq: Vec<f32> = m.chunks_exact(2 * c).flat_map(|r| r[..c].iter().map(|&v| v * scaling)).collect();
        tm.encode += t0.elapsed().as_secs_f64();
        if first {
            dump("our_lq.bin", &crate::flux::vae::hwc_to_chw(&lq, c, l, l));
            if let Some(v) = dumped("lq_in.bin", c * l * l)? {
                lq = crate::flux::vae::chw_to_hwc(&v, c, l, l);
            }
        }
        let given = if first { dumped("latent_in.bin", c * l * l)? } else { None };
        let corrected = match given {
            Some(v) => crate::flux::vae::chw_to_hwc(&v, c, l, l),
            None => {
                let t0 = Instant::now();
                let last = self.tr.cfg.blocks - 1;
                let v = self.tr.forward_with(&lq, l, l, ti, rope, &mut |i, x| {
                    if first && i == 0 {
                        dump("our_block0.bin", x);
                    }
                    if first && i == last {
                        dump("our_blocks.bin", x);
                    }
                });
                tm.transformer += t0.elapsed().as_secs_f64();
                if first {
                    dump("our_v.bin", &crate::flux::vae::hwc_to_chw(&v, c, l, l));
                }
                let tf = t as f32;
                lq.iter().zip(&v).map(|(&a, &b)| a - tf * b).collect()
            }
        };
        let t0 = Instant::now();
        let (mut img, dh, dw) = self.decoder.decode(&corrected, l, l);
        if (dh, dw) != (tile, tile) {
            bail!("the VAE decoded to {dw}x{dh}, expected {tile}x{tile}");
        }
        for v in &mut img {
            *v = (v.clamp(-1.0, 1.0) + 1.0) * 0.5;
        }
        tm.decode += t0.elapsed().as_secs_f64();
        if first {
            dump("our_tile.bin", &crate::flux::vae::hwc_to_chw(&img, 3, tile, tile));
        }
        Ok(img)
    }

    /// Upscales (or, at x1, enhances) `image`; `progress(tile, tiles)` after each tile (false
    /// stops the call). The output is `scale` times the input's size.
    pub fn upscale(&mut self, image: &RgbImage, p: &Params, progress: &mut dyn FnMut(usize, usize) -> bool) -> Result<(Image, Timings)> {
        self.cancel.store(false, Ordering::Relaxed);
        let (w, h) = (image.width, image.height);
        if w == 0 || h == 0 || image.data.len() != w * h * 3 {
            bail!("input image: {} bytes for {w}x{h} RGB", image.data.len());
        }
        let t = self.timestep(p)?;
        let ti = self.tr.timestep_index(t)?;
        let (scale, tile) = (p.scale, self.tile);
        if !tile.is_multiple_of(scale) {
            bail!("the {tile}-pixel tile is not a multiple of the scale {scale}");
        }
        let overlap = p.overlap.unwrap_or(self.overlap);
        if !(0.0..1.0).contains(&overlap) {
            bail!("overlap must lie in [0, 1), got {overlap}");
        }
        let lq_tile = tile / scale;
        let stride = ((lq_tile as f64 * (1.0 - overlap)) as usize).max(1);
        // Inputs smaller than a tile are padded by repeating their last row and column.
        let (ph, pw) = (h.max(lq_tile), w.max(lq_tile));
        let (tops, lefts) = (tile_positions(ph, lq_tile, stride), tile_positions(pw, lq_tile, stride));
        let tiles = tops.len() * lefts.len();
        let (ow, oh) = (w * scale, h * scale);
        let mut tm = Timings {
            tiles,
            tokens: (tile / 16) * (tile / 16),
            t,
            ..Default::default()
        };
        let rope = self.tr.rope(tile / 16, tile / 16, self.rope_scale);
        // Only the output's own pixels are kept (the padding's are cut off at the end).
        let mut acc = vec![0f32; oh * ow * 3];
        let mut weights = vec![0f32; oh * ow];
        let mut done = 0;
        for (row, &top) in tops.iter().enumerate() {
            for (col, &left) in lefts.iter().enumerate() {
                self.check_cancel()?;
                let t0 = Instant::now();
                let mut lq = vec![0f32; lq_tile * lq_tile * 3];
                for y in 0..lq_tile {
                    let sy = (top + y).min(h - 1);
                    for x in 0..lq_tile {
                        let s = (sy * w + (left + x).min(w - 1)) * 3;
                        for ch in 0..3 {
                            lq[(y * lq_tile + x) * 3 + ch] = image.data[s + ch] as f32 / 255.0;
                        }
                    }
                }
                let mut pixels = if scale == 1 {
                    lq
                } else {
                    resize_bicubic(&lq, lq_tile, lq_tile, 3, tile, tile)
                };
                for v in &mut pixels {
                    *v = v.clamp(0.0, 1.0);
                }
                tm.encode += t0.elapsed().as_secs_f64();
                if done == 0 {
                    dump("our_pixels.bin", &crate::flux::vae::hwc_to_chw(&pixels, 3, tile, tile));
                }
                let out = self.tile_pass(&pixels, t, ti, &rope, done == 0, &mut tm)?;
                let wy = window(tile, row == 0, row + 1 == tops.len());
                let wx = window(tile, col == 0, col + 1 == lefts.len());
                let (top_hr, left_hr) = (top * scale, left * scale);
                for y in 0..tile.min(oh.saturating_sub(top_hr)) {
                    let o = (top_hr + y) * ow + left_hr;
                    for x in 0..tile.min(ow.saturating_sub(left_hr)) {
                        let wv = wy[y] * wx[x];
                        let src = &out[(y * tile + x) * 3..][..3];
                        for ch in 0..3 {
                            acc[(o + x) * 3 + ch] += src[ch] * wv;
                        }
                        weights[o + x] += wv;
                    }
                }
                done += 1;
                if !progress(done, tiles) {
                    bail!("cancelled");
                }
            }
        }
        for (px, &wv) in acc.as_chunks_mut::<3>().0.iter_mut().zip(&weights) {
            let wv = wv.max(1e-6);
            for v in px {
                *v /= wv;
            }
        }
        if dump_dir().is_some() {
            dump("our_image.bin", &crate::flux::vae::hwc_to_chw(&acc, 3, oh, ow));
        }
        // As the reference's `tensor_to_pil`: truncated, not rounded.
        let rgb = acc.iter().map(|&v| (v * 255.0).clamp(0.0, 255.0) as u8).collect();
        Ok((
            Image {
                width: ow,
                height: oh,
                rgb,
            },
            tm,
        ))
    }
}

#[cfg(test)]
mod tests;
