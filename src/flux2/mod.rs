//! FLUX.2 text to image and reference-image editing (Black Forest Labs' FLUX.2 \[klein\]:
//! `black-forest-labs/FLUX.2-klein-4B` and its siblings), following diffusers'
//! `Flux2KleinPipeline`:
//!
//! - the prompt as a user turn of Qwen3's chat template with thinking off
//!   (`<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`),
//!   padded to 512 tokens, through the Qwen3 text encoder (`text_encoder/`, a
//!   `Qwen3ForCausalLM`) with the padding masked; the residual streams after layers 9, 18 and 27
//!   side by side are the conditioning (`[512, 3 hidden]`, padding rows included: the
//!   transformer attends to all of them);
//! - the transformer ([`transformer`]) predicts the flow velocity on 128-channel latent tokens
//!   at 1/16 of the image size (the FLUX.2 VAE's 32 channels in 2 x 2 patches), text tokens at
//!   rotary position `[0, 0, 0, i]`, latent tokens at `[0, y, x, 0]`;
//! - editing: each reference image (`Params::references`; at most 1024^2 pixels, cropped to
//!   multiples of 16) is encoded by the VAE (the posterior's mean), patchified, normalized with
//!   the VAE's batch-norm statistics and appended to the latent tokens at `[10 k, y, x, 0]` for
//!   reference `k` (1-based); the velocity of the output's tokens is kept;
//! - Euler steps on `linspace(1, 1 / steps, steps)` shifted by `mu` (an empirical function of
//!   the number of latent tokens and of the step count, [`empirical_mu`]);
//! - the step-distilled models (`is_distilled` in `model_index.json`) run one pass per step, 4
//!   steps by default; the base models classifier-free guidance against the negative prompt
//!   (`uncond + g (cond - uncond)`, 50 steps and `g = 4` by default);
//! - the latents de-normalized with the batch-norm statistics, unpatchified and decoded by the
//!   FLUX.2 VAE ([`crate::moss_image::Vae`], the decoder MOSS-Image uses too).
//!
//! The transformer also loads from a single safetensors file or a GGUF file
//! ([`Options::transformer`], or given as the model with the rest from [`Options::base`]).
//! FLUX.2 \[dev\] (a Mistral text encoder, a guidance embedding) is not run: its transformer
//! loads through [`transformer::Flux2Transformer`], its text encoder is not implemented.

#[doc(hidden)]
pub mod tiny;
pub mod transformer;

use crate::clock::Instant;
use crate::flux::sched::{FlowMatchEuler, flux_sigmas};
use crate::flux::vae::VaeEncoder;
use crate::model::Quant;
pub use crate::moss_image::sched::Noise;
use crate::safetensors::ModelFiles;
pub use crate::sd::Image;
use crate::video::RgbImage;
use anyhow::{Context, Result, bail};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use transformer::Flux2Transformer;
pub use transformer::is_flux2_file;

/// The pipeline a transformer file given alone takes its text encoder, tokenizer, VAE and
/// scheduler from (the ungated Klein 4B; a 9B transformer needs the 9B repository's encoder).
pub const DEFAULT_BASE: &str = "black-forest-labs/FLUX.2-klein-4B";

/// The text encoder's hidden states the conditioning is made of (transformers'
/// `hidden_states[k]`: the residual stream after `k` layers).
pub const TEXT_LAYERS: [usize; 3] = [9, 18, 27];

/// Tokens of the padded prompt.
pub const TEXT_TOKENS: usize = 512;

/// The largest reference image, in pixels (larger ones are scaled down to it).
pub const MAX_REFERENCE_AREA: usize = 1024 * 1024;

/// Whether `dir` is a FLUX.2 diffusers folder (`model_index.json`'s `_class_name`, or a
/// `transformer/config.json` of class `Flux2Transformer2DModel`).
pub fn is_flux2(dir: &Path) -> bool {
    let class = |p: &Path| {
        crate::fsx::read(p)
            .ok()
            .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
            .and_then(|v| v["_class_name"].as_str().map(str::to_string))
    };
    class(&dir.join("model_index.json")).is_some_and(|c| c.starts_with("Flux2"))
        || class(&dir.join("transformer").join("config.json")).is_some_and(|c| c == "Flux2Transformer2DModel")
}

/// How to load a [`Pipeline`].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Options {
    /// Precision of the transformer's block weights (a GGUF transformer keeps its own).
    pub quant: Quant,
    /// Precision of the Qwen3 text encoder.
    pub text_quant: Quant,
    /// The transformer from elsewhere: a diffusers folder, a single safetensors file, a GGUF
    /// file (local, `org/name/file`, `org/name:QUANT`).
    pub transformer: Option<String>,
    /// The text encoder from elsewhere (a transformers folder or repo id of the same Qwen3).
    pub text_encoder: Option<String>,
    /// The VAE from elsewhere: a diffusers `vae/` folder or a single file (BFL layout too).
    pub vae: Option<String>,
    /// With a transformer file as the model: the pipeline the other parts come from.
    pub base: Option<String>,
    /// Overrides `model_index.json`'s `is_distilled` (a base model's transformer file run with
    /// a distilled pipeline's other parts: false).
    pub distilled: Option<bool>,
    /// Keep the text encoder loaded between calls (otherwise mapped and dropped after encoding).
    pub keep_text_encoder: bool,
    pub device: crate::platform::DevicePref,
    pub cache_dir: Option<PathBuf>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            quant: Quant::Bf16,
            text_quant: Quant::Bf16,
            transformer: None,
            text_encoder: None,
            vae: None,
            base: None,
            distilled: None,
            keep_text_encoder: false,
            device: crate::platform::DevicePref::Auto,
            cache_dir: None,
        }
    }
}

fn flag(key: &str, value: &str) -> Result<bool> {
    match value.to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        _ => bail!("{key}: expected a boolean, got {value:?}"),
    }
}

impl Options {
    /// Keys of [`Options::set`].
    pub const KEYS: &'static [&'static str] = &[
        "quant",
        "text_quant",
        "transformer",
        "text_encoder",
        "vae",
        "base",
        "distilled",
        "keep_text_encoder",
        "device",
        "cache_dir",
    ];

    /// Sets an option by name (the server's `key=value` options).
    pub fn set(&mut self, key: &str, value: &str) -> Result<()> {
        let quant = || Quant::parse(value).with_context(|| format!("{key}: unknown quantization {value:?} (bf16, q8, q4)"));
        let some = || (!value.is_empty()).then(|| value.to_string());
        match key {
            "quant" => self.quant = quant()?,
            "text_quant" => self.text_quant = quant()?,
            "transformer" => self.transformer = some(),
            "text_encoder" => self.text_encoder = some(),
            "vae" => self.vae = some(),
            "base" => self.base = some(),
            "distilled" => self.distilled = Some(flag(key, value)?),
            "keep_text_encoder" => self.keep_text_encoder = flag(key, value)?,
            "device" => {
                self.device = crate::platform::DevicePref::parse(value).with_context(|| format!("device: unknown device {value:?}"))?
            }
            "cache_dir" => self.cache_dir = Some(PathBuf::from(value)),
            _ => bail!("unknown FLUX.2 option {key:?} ({})", Self::KEYS.join(", ")),
        }
        Ok(())
    }
}

/// One generation ([`Pipeline::params`] gives the model's defaults).
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Params {
    pub prompt: String,
    /// The negative prompt of classifier-free guidance (base models; diffusers' pipeline always
    /// uses the empty one).
    pub negative: String,
    /// The output size, floored to multiples of 16; 0: the first reference's, else 1024.
    pub width: usize,
    pub height: usize,
    pub steps: usize,
    /// Base models: the classifier-free guidance scale (1 or less: one pass per step).
    /// Distilled models ignore it. A model with a guidance embedding takes it as that input.
    pub guidance: f32,
    pub seed: u64,
    /// The noise generator: oxinfer's, or PyTorch's CPU stream (the latents diffusers draws for
    /// `torch.Generator("cpu").manual_seed(seed)`).
    pub noise: Noise,
    /// Images the prompt refers to (editing): appended to the latent tokens.
    pub references: Vec<RgbImage>,
}

impl Params {
    /// Keys of [`Params::set`].
    pub const KEYS: &'static [&'static str] = &["negative", "steps", "guidance", "seed", "width", "height", "size", "noise"];

    /// Sets a generation setting by name.
    pub fn set(&mut self, key: &str, value: &str) -> Result<()> {
        let int = |v: &str| -> Result<usize> { v.trim().parse().with_context(|| format!("{key}: expected an integer, got {v:?}")) };
        match key {
            "negative" | "negative_prompt" => self.negative = value.to_string(),
            "steps" => self.steps = int(value)?,
            "guidance" | "cfg" | "guidance_scale" => {
                self.guidance = value
                    .trim()
                    .parse()
                    .with_context(|| format!("{key}: expected a number, got {value:?}"))?
            }
            "seed" => self.seed = value.trim().parse().with_context(|| format!("seed: {value:?}"))?,
            "width" => self.width = int(value)?,
            "height" => self.height = int(value)?,
            "size" => {
                let (w, h) = value
                    .split_once(['x', 'X'])
                    .with_context(|| format!("size {value:?}: expected WIDTHxHEIGHT"))?;
                (self.width, self.height) = (int(w)?, int(h)?);
            }
            "noise" => self.noise = Noise::parse(value).with_context(|| format!("noise: {value:?} (oxinfer, torch)"))?,
            _ => bail!("unknown FLUX.2 setting {key:?} ({})", Self::KEYS.join(", ")),
        }
        Ok(())
    }
}

/// Timings of one call, in seconds.
#[derive(Default, Debug, Clone)]
#[non_exhaustive]
pub struct Timings {
    pub load_text: f64,
    pub text: f64,
    /// Encoding the reference images.
    pub encode: f64,
    pub denoise: f64,
    pub decode: f64,
    /// Transformer passes (two per step with classifier-free guidance).
    pub transformer_calls: usize,
    /// Tokens of a pass: text, the output's latent, the references'.
    pub tokens: [usize; 3],
}

/// The loaded text encoder.
struct TextEncoder {
    // Drop order: the model (borrowing `_files`) first.
    model: crate::qwen::QwenModel<'static>,
    _files: Box<ModelFiles>,
}

/// diffusers' `compute_empirical_mu`: the schedule's shift for `image_seq_len` latent tokens
/// and `num_steps` steps (lines fitted at 10 and 200 steps, interpolated; above 4300 tokens
/// the 200-step line whatever the step count).
pub fn empirical_mu(image_seq_len: usize, num_steps: usize) -> f64 {
    let (a1, b1) = (8.73809524e-05, 1.89833333);
    let (a2, b2) = (0.00016927, 0.45666666);
    let n = image_seq_len as f64;
    if image_seq_len > 4300 {
        return a2 * n + b2;
    }
    let (m_200, m_10) = (a2 * n + b2, a1 * n + b1);
    let a = (m_200 - m_10) / 190.0;
    let b = m_200 - 200.0 * a;
    a * num_steps as f64 + b
}

/// A reference image as the pipeline takes it (diffusers' `Flux2ImageProcessor`): scaled down
/// to [`MAX_REFERENCE_AREA`] pixels when larger (Pillow's Lanczos), then center-cropped to
/// multiples of 16. Refused under 64 pixels a side or beyond an aspect ratio of 8.
pub fn reference_pixels(img: &RgbImage) -> Result<RgbImage> {
    let (mut w, mut h) = (img.width, img.height);
    if img.data.len() != w * h * 3 {
        bail!("reference image: {} bytes for {w}x{h} RGB", img.data.len());
    }
    if w < 64 || h < 64 {
        bail!("reference image too small: {w}x{h} (both sides must be at least 64 pixels)");
    }
    if w.max(h) > 8 * w.min(h) {
        bail!("reference image {w}x{h}: aspect ratio beyond 8:1");
    }
    let mut data = std::borrow::Cow::Borrowed(&img.data[..]);
    if w * h > MAX_REFERENCE_AREA {
        let scale = (MAX_REFERENCE_AREA as f64 / (w * h) as f64).sqrt();
        let (tw, th) = ((w as f64 * scale) as usize, (h as f64 * scale) as usize);
        data = std::borrow::Cow::Owned(crate::resample::resize_lanczos_rgb8(&data, w, h, tw, th));
        (w, h) = (tw, th);
    }
    let (cw, ch) = (w / 16 * 16, h / 16 * 16);
    let (left, top) = ((w - cw) / 2, (h - ch) / 2);
    let mut out = Vec::with_capacity(cw * ch * 3);
    for y in 0..ch {
        let o = ((top + y) * w + left) * 3;
        out.extend_from_slice(&data[o..o + cw * 3]);
    }
    Ok(RgbImage {
        width: cw,
        height: ch,
        data: out,
    })
}

/// A FLUX.2 pipeline (see the module docs).
pub struct Pipeline {
    pub dir: PathBuf,
    pub opts: Options,
    /// `model_index.json`'s `_class_name`.
    pub class: String,
    /// Step-distilled: no classifier-free guidance, 4 steps by default.
    pub distilled: bool,
    text_dir: PathBuf,
    tok: crate::tokenizer::Tokenizer,
    pad_id: u32,
    text: Option<TextEncoder>,
    tr: Flux2Transformer,
    vae: crate::moss_image::Vae,
    vae_path: PathBuf,
    /// The VAE's encoder, loaded with the first reference image.
    encoder: Option<VaeEncoder>,
    sched: FlowMatchEuler,
    cancel: Arc<AtomicBool>,
    pub load_secs: f64,
}

/// Dumps for reference checks: `OXINFER_FLUX2_DUMP=DIR` writes the conditioning
/// (`our_cond_text.bin`), the reference tokens (`our_ref_tokens.bin`), the first velocity
/// (`our_v0.bin`), the final latents as diffusers returns them (`our_latent.bin`, `[32, 2 lh,
/// 2 lw]` de-normalized) and the decoded image (`our_image.bin`, `[3, H, W]` in [-1, 1]), all
/// f32 LE; and reads from it, when present, `cond_text_in.bin` (the text encoder's output),
/// `noise_in.bin` (the initial noise, `[128, lh, lw]`) and `latent_in.bin` (final latents as
/// diffusers returns them, `[32, 2 lh, 2 lw]`: the denoising is skipped, they are decoded).
fn dump_dir() -> Option<PathBuf> {
    std::env::var_os("OXINFER_FLUX2_DUMP").map(PathBuf::from)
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

fn resolve_dir(spec: &str, skip: &[&str], cache_dir: Option<&Path>) -> Result<PathBuf> {
    let p = Path::new(spec);
    if p.exists() {
        return Ok(p.to_path_buf());
    }
    #[cfg(feature = "hf")]
    {
        crate::hf::resolve_diffusers(spec, skip, cache_dir)
    }
    #[cfg(not(feature = "hf"))]
    {
        let _ = (skip, cache_dir);
        bail!("{spec}: not a local folder (built without the `hf` feature)")
    }
}

fn resolve_any(spec: &str, cache_dir: Option<&Path>) -> Result<PathBuf> {
    let p = Path::new(spec);
    if p.exists() {
        return Ok(p.to_path_buf());
    }
    if spec.ends_with(".safetensors") || spec.ends_with(".gguf") {
        return crate::engine::resolve_file(spec, cache_dir);
    }
    crate::engine::resolve_model(spec, cache_dir)
}

/// The weights of a VAE given as a diffusers folder or a single file.
fn vae_weights(path: &Path) -> Result<PathBuf> {
    if path.is_file() {
        return Ok(path.to_path_buf());
    }
    ["diffusion_pytorch_model.safetensors", "diffusion_pytorch_model.fp16.safetensors"]
        .iter()
        .map(|n| path.join(n))
        .find(|p| crate::fsx::exists(p))
        .with_context(|| format!("no VAE weights in {}", path.display()))
}

impl Pipeline {
    /// Loads a pipeline: `model` is a FLUX.2 diffusers folder or repo id, or a transformer file
    /// (safetensors or GGUF, local or `org/name/file`) whose other parts come from
    /// [`Options::base`]. The transformer and the VAE's decoder load now, the text encoder on
    /// first use, the VAE's encoder with the first reference image.
    pub fn load(model: &str, mut opts: Options) -> Result<Self> {
        let t0 = Instant::now();
        let cache = opts.cache_dir.clone();
        let cache = cache.as_deref();
        let mut model = model.to_string();
        // A transformer file as the model: the rest from the base pipeline.
        let file = Path::new(&model);
        let remote_file = model.contains(':') || model.ends_with(".safetensors") || model.ends_with(".gguf");
        if is_flux2_file(file) || (!file.exists() && remote_file) {
            opts.transformer = Some(model.clone());
            model = opts.base.clone().unwrap_or_else(|| DEFAULT_BASE.to_string());
        }
        let mut skip: Vec<&str> = Vec::new();
        for (given, comp) in [
            (opts.transformer.is_some(), "transformer"),
            (opts.text_encoder.is_some(), "text_encoder"),
            (opts.vae.is_some(), "vae"),
        ] {
            if given {
                skip.push(comp);
            }
        }
        let dir = resolve_dir(&model, &skip, cache)?;
        if !is_flux2(&dir) {
            bail!("{}: not a FLUX.2 diffusers folder", dir.display());
        }
        let index: serde_json::Value = match crate::fsx::read(&dir.join("model_index.json")) {
            Ok(b) => serde_json::from_slice(&b)?,
            Err(_) => serde_json::Value::Null,
        };
        let class = index["_class_name"].as_str().unwrap_or("").to_string();
        let text_class = index["text_encoder"][1].as_str().unwrap_or("Qwen3ForCausalLM");
        if !text_class.starts_with("Qwen3") {
            bail!(
                "{}: {class} conditions on a {text_class} text encoder, which this pipeline does not run \
                 (FLUX.2 [dev]'s Mistral encoder is not supported; the FLUX.2 [klein] models are)",
                dir.display()
            );
        }
        let distilled = opts.distilled.unwrap_or_else(|| index["is_distilled"].as_bool().unwrap_or(false));
        crate::gpu::ensure(opts.device)?;
        let text_dir = match &opts.text_encoder {
            Some(s) => resolve_any(s, cache)?,
            None => dir.join("text_encoder"),
        };
        let tok_path = [dir.join("tokenizer").join("tokenizer.json"), text_dir.join("tokenizer.json")]
            .into_iter()
            .find(|p| crate::fsx::exists(p))
            .context("no tokenizer.json (tokenizer/ or the text encoder's folder)")?;
        let tok = crate::tokenizer::Tokenizer::from_bytes(crate::fsx::read(&tok_path)?).map_err(|e| anyhow::anyhow!("tokenizer: {e}"))?;
        let pad_id = tok
            .token_to_id("<|endoftext|>")
            .context("tokenizer: no <|endoftext|> token to pad with")?;
        let tr_path = match &opts.transformer {
            Some(s) => resolve_any(s, cache)?,
            None => dir.join("transformer"),
        };
        let tr = Flux2Transformer::load(&tr_path, opts.quant).with_context(|| format!("transformer {}", tr_path.display()))?;
        let vae_path = match &opts.vae {
            Some(s) => resolve_any(s, cache)?,
            None => dir.join("vae"),
        };
        let vae = crate::moss_image::Vae::load(&vae_path).with_context(|| format!("VAE {}", vae_path.display()))?;
        if vae.mean.len() != tr.cfg.in_channels || tr.cfg.out_channels != tr.cfg.in_channels {
            bail!(
                "VAE latent statistics ({}) do not match the transformer's {} input / {} output channels",
                vae.mean.len(),
                tr.cfg.in_channels,
                tr.cfg.out_channels
            );
        }
        let sched_path = dir.join("scheduler").join("scheduler_config.json");
        let sched = if crate::fsx::exists(&sched_path) {
            FlowMatchEuler::load(&sched_path)?
        } else {
            FlowMatchEuler {
                use_dynamic_shifting: true,
                shift: 3.0,
                ..Default::default()
            }
        };
        Ok(Self {
            dir,
            opts,
            class,
            distilled,
            text_dir,
            tok,
            pad_id,
            text: None,
            tr,
            vae,
            vae_path,
            encoder: None,
            sched,
            cancel: Default::default(),
            load_secs: t0.elapsed().as_secs_f64(),
        })
    }

    /// The transformer.
    pub fn transformer(&self) -> &Flux2Transformer {
        &self.tr
    }

    /// Where the text encoder loads from.
    pub fn text_encoder_dir(&self) -> &Path {
        &self.text_dir
    }

    /// A flag that stops the running (or next) call between denoising steps (any thread).
    pub fn cancel_handle(&self) -> Arc<AtomicBool> {
        self.cancel.clone()
    }

    /// The default settings for `prompt`: 1024 x 1024 (or the first reference's size), seed 42;
    /// 4 steps for a distilled model, else 50 steps at guidance 4 (diffusers' defaults and the
    /// model cards').
    pub fn params(&self, prompt: &str) -> Params {
        Params {
            prompt: prompt.to_string(),
            negative: String::new(),
            width: 0,
            height: 0,
            steps: if self.distilled { 4 } else { 50 },
            guidance: if self.distilled { 1.0 } else { 4.0 },
            seed: 42,
            noise: Noise::Oxinfer,
            references: Vec::new(),
        }
    }

    /// Loads the text encoder (if not loaded); returns the seconds taken.
    pub fn load_text_encoder(&mut self) -> Result<f64> {
        if self.text.is_some() {
            return Ok(0.0);
        }
        let t0 = Instant::now();
        let files = Box::new(ModelFiles::open(&self.text_dir, false).with_context(|| format!("text encoder {}", self.text_dir.display()))?);
        let cfg = crate::config::QwenConfig::load(&self.text_dir)?;
        let last = TEXT_LAYERS[TEXT_LAYERS.len() - 1];
        if cfg.hidden_size * TEXT_LAYERS.len() != self.tr.cfg.joint_dim || cfg.num_hidden_layers < last {
            bail!(
                "text encoder ({} wide, {} layers) does not match the transformer: {} layers of it must make {} values a token",
                cfg.hidden_size,
                cfg.num_hidden_layers,
                TEXT_LAYERS.len(),
                self.tr.cfg.joint_dim
            );
        }
        // SAFETY: the box's heap block does not move; `TextEncoder` drops the model first.
        let fs: &'static ModelFiles = unsafe { &*(files.as_ref() as *const ModelFiles) };
        let mut model = crate::qwen::QwenModel::load(cfg, fs, self.opts.text_quant)?;
        // The rotary frequencies as transformers computes them, in float32 (`1 / theta ** (2i /
        // dim)`): the model's own are rounded from float64, one ulp away for a third of them,
        // which at a padding token's position (up to 511) turns the rotation by up to 6e-5 rad.
        let (rot, theta) = (model.cfg.rotary_dim(), model.cfg.rope_theta() as f32);
        if model.inv_freq.len() == rot / 2 && model.cfg.llama3_rope().is_none() {
            model.inv_freq = (0..rot / 2).map(|i| 1.0 / theta.powf((2 * i) as f32 / rot as f32)).collect();
        }
        // Nothing past the last layer read is needed (its output is taken before the final norm).
        model.layers.truncate(last);
        model.cfg.num_hidden_layers = last;
        self.text = Some(TextEncoder { model, _files: files });
        Ok(t0.elapsed().as_secs_f64())
    }

    /// Drops the text encoder.
    pub fn unload_text_encoder(&mut self) {
        self.text = None;
    }

    /// The token ids of `prompt` in the chat template, truncated and padded to
    /// [`TEXT_TOKENS`], and how many of them are the prompt's.
    pub fn prompt_ids(&self, prompt: &str) -> Result<(Vec<u32>, usize)> {
        let text = format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
        let mut ids = self
            .tok
            .encode(text.as_str(), false)
            .map_err(|e| anyhow::anyhow!("tokenizer: {e}"))?
            .ids
            .clone();
        ids.truncate(TEXT_TOKENS);
        let real = ids.len();
        ids.resize(TEXT_TOKENS, self.pad_id);
        Ok((ids, real))
    }

    /// The conditioning of `prompt`: `[512, 3 hidden]`, each row the text encoder's residual
    /// stream after layers 9, 18 and 27 (the text encoder must be loaded). Padding tokens attend
    /// to the prompt's tokens only, as transformers runs a right-padded batch with its
    /// attention mask.
    pub fn encode_prompt(&self, prompt: &str) -> Result<Vec<f32>> {
        let te = self.text.as_ref().context("text encoder not loaded")?;
        let (ids, real) = self.prompt_ids(prompt)?;
        crate::tokenizer::check_ids(&ids, te.model.cfg.vocab_size, "the text encoder")?;
        let t = ids.len();
        let mut sess = te.model.new_session();
        sess.capture = TEXT_LAYERS.iter().map(|k| k - 1).collect();
        if real < t {
            let keys: Vec<u32> = (0..real as u32).collect();
            let lists = (0..t).map(|i| (i >= real).then(|| keys.clone())).collect();
            sess.attend = Some(Box::new(crate::qwen::Attend(lists)));
        }
        te.model.forward_hidden_mm(&mut sess, &ids, &[]);
        let h = te.model.cfg.hidden_size;
        let n = TEXT_LAYERS.len();
        let mut out = vec![0f32; t * n * h];
        for (k, layer) in TEXT_LAYERS.iter().enumerate() {
            let rows = sess
                .captured
                .iter()
                .find(|(l, rows)| *l == layer - 1 && rows.len() == t * h)
                .map(|(_, rows)| rows)
                .with_context(|| format!("text encoder: no output recorded for layer {layer}"))?;
            for i in 0..t {
                out[(i * n + k) * h..(i * n + k + 1) * h].copy_from_slice(&rows[i * h..(i + 1) * h]);
            }
        }
        Ok(out)
    }

    /// The tokens of a reference image (already through [`reference_pixels`]): its latent grid
    /// `(h, w)` and `[h * w, 128]` normalized patchified latents.
    fn encode_reference(&mut self, img: &RgbImage) -> Result<(usize, usize, Vec<f32>)> {
        if self.encoder.is_none() {
            let wp = vae_weights(&self.vae_path)?;
            let st = crate::safetensors::SafeTensors::open(&wp, false)?;
            let bfl = st.names().any(|n| n.starts_with("encoder.down.") && n.contains(".block."));
            let mut t = if bfl {
                crate::flux::vae::open_bfl(&wp)?.0
            } else {
                crate::sd::ops::Tensors::open(&wp)?
            };
            // Float32 weights stay exact, as the reference encodes in float32.
            t.set_split_f32(true);
            self.encoder = Some(VaeEncoder::load(&t).with_context(|| format!("VAE encoder {}", wp.display()))?);
        }
        let enc = self.encoder.as_ref().unwrap();
        let x = crate::flux::vae::rgb8_to_unit(&img.data);
        let (m, h8, w8) = enc.moments(&x, img.height, img.width);
        let c = enc.latent_channels;
        if 4 * c != self.vae.mean.len() || h8 % 2 != 0 || w8 % 2 != 0 {
            bail!(
                "VAE encoder: {c} channels at {h8}x{w8} do not patchify to {} channels",
                self.vae.mean.len()
            );
        }
        // The posterior's mean (diffusers' `sample_mode="argmax"`), channels last.
        let mean: Vec<f32> = m.chunks_exact(2 * c).flat_map(|r| r[..c].iter().copied()).collect();
        let mut tokens = crate::flux::vae::pack(&mean, h8, w8, c);
        for row in tokens.chunks_mut(4 * c) {
            for ((v, &s), &mu) in row.iter_mut().zip(&self.vae.std).zip(&self.vae.mean) {
                *v = (*v - mu) / s;
            }
        }
        Ok((h8 / 2, w8 / 2, tokens))
    }

    fn check_cancel(&self) -> Result<()> {
        if self.cancel.swap(false, Ordering::Relaxed) {
            bail!("cancelled");
        }
        Ok(())
    }

    /// Text to image, or an edit of `p.references`; `progress(step, steps)` after each step
    /// (false stops the call).
    pub fn generate(&mut self, p: &Params, progress: &mut dyn FnMut(usize, usize) -> bool) -> Result<(Image, Timings)> {
        self.cancel.store(false, Ordering::Relaxed);
        if p.steps == 0 {
            bail!("steps must be at least 1");
        }
        let mut tm = Timings::default();
        let c = self.tr.cfg.in_channels;
        let joint = self.tr.cfg.joint_dim;
        // The references first: the output's default size is the first one's.
        let refs: Vec<RgbImage> = p.references.iter().map(reference_pixels).collect::<Result<_>>()?;
        let (mut width, mut height) = (p.width, p.height);
        if width == 0 || height == 0 {
            (width, height) = refs.first().map_or((1024, 1024), |r| (r.width, r.height));
        }
        let (lh, lw) = (height / 16, width / 16);
        if lh == 0 || lw == 0 {
            bail!("size {width}x{height}: both sides must be at least 16 pixels");
        }
        let (width, height) = (lw * 16, lh * 16);
        let n_out = lh * lw;
        let cfg_on = !self.distilled && p.guidance > 1.0;
        // Conditioning (or the reference's, from the dump folder).
        let mut cond = dumped("cond_text_in.bin", TEXT_TOKENS * joint)?;
        let mut unc = None;
        if cond.is_none() || cfg_on {
            tm.load_text = self.load_text_encoder()?;
            let t0 = Instant::now();
            if cond.is_none() {
                cond = Some(self.encode_prompt(&p.prompt)?);
            }
            if cfg_on {
                unc = Some(self.encode_prompt(&p.negative)?);
            }
            tm.text = t0.elapsed().as_secs_f64();
            if !self.opts.keep_text_encoder {
                self.unload_text_encoder();
            }
        }
        let cond = cond.unwrap();
        dump("our_cond_text.bin", &cond);
        let n_txt = cond.len() / joint;
        let cond = self.tr.embed_text(&cond)?;
        let unc = unc.map(|u| self.tr.embed_text(&u)).transpose()?;
        self.check_cancel()?;
        // Reference tokens, each grid at its own time coordinate.
        let t0 = Instant::now();
        let mut grids = vec![(0usize, lh, lw)];
        let mut ref_tokens: Vec<f32> = Vec::new();
        for (k, r) in refs.iter().enumerate() {
            let (h, w, tokens) = self.encode_reference(r)?;
            grids.push((10 * (k + 1), h, w));
            ref_tokens.extend(tokens);
        }
        if !refs.is_empty() {
            tm.encode = t0.elapsed().as_secs_f64();
            dump("our_ref_tokens.bin", &ref_tokens);
        }
        let n_img = n_out + ref_tokens.len() / c;
        tm.tokens = [n_txt, n_out, n_img - n_out];
        let rope = self.tr.rope(n_txt, &grids);
        let t0 = Instant::now();
        let given = dumped("latent_in.bin", c * n_out)?;
        let img = match given {
            Some(l) => {
                let lat = crate::flux::vae::chw_to_hwc(&l, c / 4, 2 * lh, 2 * lw);
                let t0 = Instant::now();
                let img = self.vae.decoder.decode(&lat, 2 * lh, 2 * lw).0;
                tm.decode = t0.elapsed().as_secs_f64();
                img
            }
            None => {
                // [c, lh, lw] (the reference's layout) to tokens [lh * lw, c].
                let noise = match dumped("noise_in.bin", c * n_out)? {
                    Some(n) => n,
                    None if p.noise == Noise::Torch => crate::torch_rng::TorchGenerator::new(p.seed).randn(c * n_out),
                    None => crate::sd::ops::Rng::new(p.seed).normals(c * n_out),
                };
                let mut x = crate::flux::vae::chw_to_hwc(&noise, c, lh, lw);
                let plan = self.sched.plan(&flux_sigmas(p.steps), Some(empirical_mu(n_out, p.steps)))?;
                // A model with a guidance embedding takes the scale as an input.
                let guidance = self.tr.cfg.guidance_embeds.then_some(p.guidance);
                let steps = p.steps;
                let mut input = vec![0f32; n_img * c];
                input[n_out * c..].copy_from_slice(&ref_tokens);
                for i in 0..steps {
                    self.check_cancel()?;
                    let t = plan.timesteps[i];
                    input[..n_out * c].copy_from_slice(&x);
                    let mut v = self.tr.forward(&input, n_img, &cond, n_txt, t, guidance, &rope);
                    v.truncate(n_out * c);
                    tm.transformer_calls += 1;
                    if i == 0 {
                        dump("our_v0.bin", &v);
                    }
                    if let Some(u) = &unc {
                        let mut vu = self.tr.forward(&input, n_img, u, n_txt, t, guidance, &rope);
                        vu.truncate(n_out * c);
                        tm.transformer_calls += 1;
                        for (a, &b) in v.iter_mut().zip(&vu) {
                            *a = b + p.guidance * (*a - b);
                        }
                    }
                    FlowMatchEuler::step(&plan, i, &mut x, &v);
                    if !progress(i + 1, steps) {
                        bail!("cancelled");
                    }
                }
                tm.denoise = t0.elapsed().as_secs_f64();
                if dump_dir().is_some() {
                    // As diffusers returns `output_type="latent"`: de-normalized, unpatchified.
                    let mut z = x.clone();
                    for row in z.chunks_mut(c) {
                        for ((v, &s), &m) in row.iter_mut().zip(&self.vae.std).zip(&self.vae.mean) {
                            *v = *v * s + m;
                        }
                    }
                    let lat = crate::flux::vae::unpack(&z, 2 * lh, 2 * lw, c / 4);
                    dump("our_latent.bin", &crate::flux::vae::hwc_to_chw(&lat, c / 4, 2 * lh, 2 * lw));
                }
                let t0 = Instant::now();
                let img = self.vae.decode(&x, lh, lw);
                tm.decode = t0.elapsed().as_secs_f64();
                img
            }
        };
        if dump_dir().is_some() {
            dump("our_image.bin", &crate::flux::vae::hwc_to_chw(&img, 3, height, width));
        }
        let rgb = crate::flux::vae::unit_to_rgb8(&img);
        Ok((Image { width, height, rgb }, tm))
    }
}

#[cfg(test)]
mod tests;
