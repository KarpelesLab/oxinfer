//! Text-to-image with Stable Diffusion 1.x / 2.x, SD-Turbo and Stable Diffusion XL (base and
//! SDXL-Turbo; what XL adds is in `xl.rs`) from a diffusers folder (`model_index.json`,
//! `text_encoder/`, `tokenizer/`, `unet/`, `vae/`, `scheduler/`; `text_encoder_2/` and
//! `tokenizer_2/` for XL), and image editing: image-to-image, inpainting (dedicated 9-channel
//! inpainting UNets, or mask blending with a text-to-image one) and InstructPix2Pix instruction
//! edits ([`Pipeline::generate_from`]).
//!
//! Convolutions use direct CPU tiles, the shared matrix multiplication kernels or an
//! accelerator backend (Metal, CUDA, WebGPU) according to the device and layer shape.

pub mod adapters;
pub mod clip;
pub mod compel;
mod hires;
pub use hires::HiresFix;
pub mod lora;
#[cfg(any(
    feature = "capi",
    all(feature = "server", not(target_arch = "wasm32")),
    all(feature = "web", target_arch = "wasm32", target_os = "unknown")
))]
pub(crate) mod named;
pub mod ops;
pub mod sched;
#[doc(hidden)]
pub mod tiny;
pub mod unet;
pub mod vae;
pub mod xl;

use crate::clock::Instant;
use crate::video::RgbImage;
use anyhow::{Context, Result, bail};
use ops::{Rng, concat_channels};
use sched::{Sampler, Schedule};
use std::path::{Path, PathBuf};

pub struct Pipeline {
    pub tokenizer: clip::ClipTokenizer,
    pub text: clip::ClipText,
    pub unet: unet::Unet,
    pub vae: vae::VaeDecoder,
    /// The VAE encoder, loaded on the first edit.
    encoder: std::sync::OnceLock<vae::VaeEncoder>,
    vae_weights: PathBuf,
    cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
    pub schedule: Schedule,
    /// Distilled single-step models (SD-Turbo) default to 1 step and no guidance.
    pub turbo: bool,
    /// Stable Diffusion XL: the second text encoder (None for SD 1.x / 2.x).
    pub xl: Option<xl::TextXl>,
    /// Default SDXL size hints for pairs left unset in [`Params`].
    /// `None` uses the output size and no crop, as in [`xl::SizeCond::for_image`].
    pub size_cond: Option<xl::SizeCond>,
}

#[derive(Clone)]
#[non_exhaustive]
pub struct Params {
    pub prompt: String,
    pub negative: String,
    pub steps: usize,
    /// Classifier-free guidance scale; at or below 1 the unconditional pass is skipped.
    pub guidance: f32,
    pub seed: u64,
    pub width: usize,
    pub height: usize,
    pub sampler: Sampler,
    /// SD 1.x CLIP output layer, counting from the end. 1 is the final layer.
    pub clip_skip: usize,
    /// Optional SD 1.x upscale and image-to-image refinement.
    pub hires_fix: Option<HiresFix>,
    /// How `prompt` and `negative` are read: as is, or with compel's weighting syntax.
    pub prompt_syntax: compel::PromptSyntax,
    /// SDXL's source picture (height, width) in pixels. These hints override
    /// [`Pipeline::size_cond`] for one request without resizing the image.
    pub original_size: Option<(usize, usize)>,
    /// SDXL's training crop offset (top, left) in pixels.
    pub crops_coords_top_left: Option<(usize, usize)>,
    /// SDXL's target picture (height, width) in pixels.
    pub target_size: Option<(usize, usize)>,
    /// Original size on the negative branch of guidance, defaulting to
    /// the resolved [`Self::original_size`].
    pub negative_original_size: Option<(usize, usize)>,
    /// Crop offset on the negative branch, defaulting to [`Self::crops_coords_top_left`].
    pub negative_crops_coords_top_left: Option<(usize, usize)>,
    /// Target size on the negative branch, defaulting to [`Self::target_size`].
    pub negative_target_size: Option<(usize, usize)>,
}

/// A generated image: tightly packed RGB8.
#[derive(Clone)]
pub struct Image {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

#[cfg(feature = "oxideav")]
impl Image {
    /// The image as an oxideav `Rgb24` frame (`pts` 0) and its `rawvideo` parameters (`width`,
    /// `height`, `pixel_format`; see [`crate::av::rgb_frame`]), e.g. for an oxideav encoder or filter graph.
    pub fn to_video_frame(&self) -> (oxideav_core::VideoFrame, oxideav_core::CodecParameters) {
        crate::av::rgb_frame(self.width, self.height, self.rgb.clone())
    }

    /// [`Image::to_video_frame`] without copying the pixels.
    pub fn into_video_frame(self) -> (oxideav_core::VideoFrame, oxideav_core::CodecParameters) {
        crate::av::rgb_frame(self.width, self.height, self.rgb)
    }
}

/// Timings of one generation, in seconds.
#[derive(Default, Debug, Clone)]
#[non_exhaustive]
pub struct Timings {
    pub text: f64,
    /// Encoding the input image (and masked image) to latents; 0 for text to image.
    pub encode: f64,
    pub denoise: f64,
    pub decode: f64,
    pub unet_calls: usize,
}

/// True for a diffusers pipeline folder.
pub fn is_diffusers(dir: &Path) -> bool {
    crate::fsx::exists(&dir.join("model_index.json"))
}

/// The weight file of a component: prefers safetensors (full precision, then the fp16 variant),
/// then PyTorch `.bin` files (older exports such as the MagicBrush checkpoints only have those).
fn weights(dir: &Path, base: &str) -> Result<PathBuf> {
    let bin = if base == "model" { "pytorch_model" } else { base };
    for name in [
        format!("{base}.safetensors"),
        format!("{base}.fp16.safetensors"),
        format!("{bin}.bin"),
        format!("{bin}.fp16.bin"),
    ] {
        let p = dir.join(&name);
        if crate::fsx::exists(&p) {
            return Ok(p);
        }
    }
    bail!("no {base}.safetensors, {base}.fp16.safetensors or {bin}.bin in {}", dir.display())
}

fn dump_dir() -> Option<PathBuf> {
    std::env::var_os("OXINFER_SD_DUMP").map(PathBuf::from)
}

/// Writes `[h*w, c]` channels-last data as `[c, h, w]` f32 (PyTorch's layout) for comparisons.
fn dump_chw(name: &str, x: &[f32], h: usize, w: usize, c: usize) {
    if let Some(d) = dump_dir() {
        let mut out = Vec::with_capacity(x.len() * 4);
        for ch in 0..c {
            for p in 0..h * w {
                out.extend_from_slice(&x[p * c + ch].to_le_bytes());
            }
        }
        let _ = std::fs::write(d.join(name), out);
    }
}

fn dump_raw(name: &str, x: &[f32]) {
    if let Some(d) = dump_dir() {
        let _ = std::fs::write(d.join(name), x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
    }
}

impl Pipeline {
    pub fn load(dir: &Path) -> Result<Self> {
        Self::load_with_loras(dir, &[], &mut |_| {})
    }

    /// Loads the pipeline with LoRA files merged into the UNet and text-encoder weights;
    /// `report` receives one summary line per LoRA file.
    pub fn load_with_loras(dir: &Path, loras: &[lora::LoraSpec], report: &mut dyn FnMut(&str)) -> Result<Self> {
        Self::load_inner(dir, loras, report, None)
    }

    fn load_inner(
        dir: &Path,
        loras: &[lora::LoraSpec],
        report: &mut dyn FnMut(&str),
        mut sources: Option<&mut Vec<adapters::Source>>,
    ) -> Result<Self> {
        if !is_diffusers(dir) {
            bail!("{} is not a diffusers pipeline (no model_index.json)", dir.display());
        }
        let index: serde_json::Value = serde_json::from_slice(&crate::fsx::read(&dir.join("model_index.json"))?)?;
        let class = index["_class_name"].as_str().unwrap_or("");
        if class.contains("StableDiffusion3") || class.contains("Flux") {
            bail!("{class} is not supported here (Stable Diffusion 1.x / 2.x, SD-Turbo and SDXL are)");
        }
        let is_xl = class.contains("XL");
        if is_xl && (!index["text_encoder"].is_array() || !index["text_encoder_2"].is_array()) {
            bail!("{class} without both text encoders (the SDXL refiner) is not supported: use the SDXL base model");
        }
        let te = dir.join("text_encoder");
        let un = dir.join("unet");
        let va = dir.join("vae");
        let mut te_t = ops::Tensors::open(&weights(&te, "model")?)?;
        let mut un_t = ops::Tensors::open(&weights(&un, "diffusion_pytorch_model")?)?;
        let set = std::sync::Arc::new(lora::Loras::open(loras)?);
        if !set.is_empty() {
            te_t.set_lora(set.resolve(lora::Part::Text, &te_t)?);
            un_t.set_lora(set.resolve(lora::Part::Unet, &un_t)?);
        }
        let mut prepare = |part, path: &Path, t| adapters::Source::prepare(sources.as_deref_mut(), part, path, t);
        let te_t = prepare(lora::Part::Text, &te, te_t)?;
        let text = clip::ClipText::load(&te, te_t)?;
        let xl = if is_xl {
            let mut t2 = ops::Tensors::open(&weights(&dir.join("text_encoder_2"), "model")?)?;
            if !set.is_empty() {
                t2.set_lora(set.resolve(lora::Part::Text2, &t2)?);
            }
            let t2 = prepare(lora::Part::Text2, &dir.join("text_encoder_2"), t2)?;
            Some(xl::TextXl::load(dir, &index, t2)?)
        } else {
            None
        };
        let un_t = prepare(lora::Part::Unet, &un, un_t)?;
        let unet = unet::Unet::load(&un, un_t)?;
        if !set.is_empty() {
            for line in set.report()? {
                report(&line);
            }
        }
        let text_dim = xl.as_ref().map_or(text.hidden, |x| x.cross_dim(&text));
        if unet.cross_dim != text_dim {
            bail!(
                "text encoder width {text_dim} does not match the UNet's cross-attention width {}",
                unet.cross_dim
            );
        }
        match (&unet.add, &xl) {
            (Some(a), Some(x)) if a.pooled_dim(6) != Some(x.pooled_dim()) => bail!(
                "this UNet's added conditioning does not take a {}-wide pooled embedding and 6 size ids (the SDXL refiner is not supported)",
                x.pooled_dim()
            ),
            (Some(_), None) => bail!("this UNet takes SDXL's added conditioning, but the pipeline has no second text encoder"),
            (None, Some(_)) => bail!("an SDXL pipeline whose UNet has no added conditioning (addition_embed_type) is not supported"),
            _ => {}
        }
        let vae_weights = weights(&va, "diffusion_pytorch_model")?;
        let vae = vae::VaeDecoder::load(&va, &vae_weights)?;
        if is_xl && unet.in_channels == 2 * vae.latent_channels {
            bail!("SDXL InstructPix2Pix models are not supported");
        }
        // Distilled single-step models are named as such (folder, or the name recorded at export).
        let name = format!("{} {}", dir.to_string_lossy(), index["_name_or_path"].as_str().unwrap_or("")).to_lowercase();
        let tokenizer = clip::ClipTokenizer::load(&dir.join("tokenizer"))?;
        text.check_tokenizer(&tokenizer)?;
        Ok(Self {
            tokenizer,
            text,
            unet,
            vae,
            encoder: std::sync::OnceLock::new(),
            vae_weights,
            cancel: Default::default(),
            schedule: Schedule::load(&dir.join("scheduler").join("scheduler_config.json"))?,
            turbo: name.contains("turbo"),
            xl,
            size_cond: None,
        })
    }

    /// The sampler used when none is asked for: Euler ancestral, or for SDXL the one its
    /// scheduler config names (Euler for the base model, Euler ancestral for SDXL-Turbo).
    pub fn default_sampler(&self) -> Sampler {
        if self.is_xl() && !self.schedule.ancestral {
            Sampler::Euler
        } else {
            Sampler::EulerAncestral
        }
    }

    /// The guidance scale used when none is asked for (diffusers' defaults): 0 for turbo models,
    /// 5 for SDXL, 7.5 otherwise.
    pub fn default_guidance(&self) -> f32 {
        match (self.turbo, self.is_xl()) {
            (true, _) => 0.0,
            (false, true) => 5.0,
            (false, false) => 7.5,
        }
    }

    /// True for a Stable Diffusion XL pipeline.
    pub fn is_xl(&self) -> bool {
        self.xl.is_some()
    }

    /// The text conditioning of a request: the prompt's and, when `negative` is given (even
    /// empty: the unconditional branch of guidance), the negative prompt's, both `[tokens,
    /// cross_dim]` with the same token count, and for SDXL their pooled embeddings. With
    /// [`compel::PromptSyntax::Plain`] both are diffusers' 77-token encodings; with compel's
    /// syntax they are what `CompelForSD` / `CompelForSDXL` give for the pair (see
    /// [`compel`]). An empty SDXL negative prompt is all zeros when the pipeline says so
    /// (`force_zeros_for_empty_prompt`), as diffusers does when no negative embeddings are given.
    pub fn text_conditioning(
        &self,
        prompt: &str,
        negative: Option<&str>,
        syntax: compel::PromptSyntax,
    ) -> Result<(compel::Conditioning, Option<compel::Conditioning>)> {
        self.text_conditioning_skip(prompt, negative, syntax, 1)
    }

    /// Maximum CLIP skip for SD 1.x. SD 2.x and XL use their standard layers.
    pub fn clip_skip_max(&self) -> Option<usize> {
        (!self.is_xl() && self.text.hidden < 1024).then_some(self.text.depth())
    }

    fn text_conditioning_skip(
        &self,
        prompt: &str,
        negative: Option<&str>,
        syntax: compel::PromptSyntax,
        clip_skip: usize,
    ) -> Result<(compel::Conditioning, Option<compel::Conditioning>)> {
        if clip_skip != 1 && !(2..=self.clip_skip_max().unwrap_or(1)).contains(&clip_skip) {
            bail!(
                "clip_skip must be 1..={} (only SD 1.x supports skipping layers)",
                self.clip_skip_max().unwrap_or(1)
            );
        }
        let plain = |text: &str, neg: bool| match &self.xl {
            None => compel::Conditioning {
                ctx: self.encode_prompt_skip(text, clip_skip),
                tokens: self.tokenizer.max_len,
                pooled: None,
            },
            Some(x) => {
                let c = x.encode(&self.tokenizer, &self.text, text, neg);
                compel::Conditioning {
                    tokens: c.ctx.len() / x.cross_dim(&self.text),
                    ctx: c.ctx,
                    pooled: c.pooled,
                }
            }
        };
        if !syntax.is_compel() {
            return Ok((plain(prompt, false), negative.map(|n| plain(n, true))));
        }
        let truncate = syntax == compel::PromptSyntax::CompelTruncate;
        let enc = match &self.xl {
            Some(x) => compel::Encoders::xl(&self.tokenizer, &self.text, &x.tokenizer, &x.text, truncate),
            None => compel::Encoders::single(&self.tokenizer, &self.text, truncate).with_clip_skip(clip_skip),
        };
        enc.encode_pair(prompt, negative, self.xl.as_ref().is_some_and(|x| x.force_zeros))
    }

    /// [`Pipeline::text_conditioning`] as the UNet takes it: SDXL's pooled embeddings go into the
    /// added conditioning (with the size ids of a `width` x `height` image).
    fn conditions(&self, p: &Params, guided: bool, width: usize, height: usize) -> Result<(Cond, Option<Cond>)> {
        let sizes = self.size_conditions(p, width, height)?;
        let (pos, neg) = self.text_conditioning_skip(&p.prompt, guided.then_some(p.negative.as_str()), p.prompt_syntax, p.clip_skip)?;
        let cond = |c: compel::Conditioning, negative: bool| -> Result<Cond> {
            let added = match sizes {
                None => None,
                Some((pos, neg)) => {
                    let ids = if negative { neg } else { pos }.ids();
                    let add = self.unet.add.as_ref().context("SDXL UNet without added conditioning")?;
                    Some(add.forward(c.pooled.as_deref().unwrap_or(&[]), &ids)?)
                }
            };
            Ok(Cond { ctx: c.ctx, added })
        };
        dump_raw("text_pooled.bin", pos.pooled.as_deref().unwrap_or(&[]));
        if let Some(n) = &neg {
            dump_raw("text_uncond.bin", &n.ctx);
            dump_raw("text_uncond_pooled.bin", n.pooled.as_deref().unwrap_or(&[]));
        }
        Ok((cond(pos, false)?, neg.map(|n| cond(n, true)).transpose()?))
    }

    /// Step count and guidance for a selected sampler when the caller
    /// omits them. An LCM-LoRA uses four steps without classifier-free
    /// guidance. Very low edit strengths may require extra steps.
    pub fn sampling_defaults(&self, sampler: Sampler, kind: Option<EditKind>, strength: f32) -> (usize, f32) {
        if sampler == Sampler::Lcm {
            (default_steps(true, kind, strength).max(4).min(self.schedule.lcm_steps()), 1.)
        } else {
            (default_steps(self.turbo, kind, strength), self.default_guidance())
        }
    }

    /// Default image side: the UNet's training sample size times the VAE factor of 8.
    pub fn default_size(&self) -> usize {
        self.unet.sample_size * 8
    }

    /// A text-to-image request for `prompt` with this model's defaults: no negative prompt,
    /// [`default_steps`], [`Self::default_guidance`], seed 0, a square of
    /// [`Self::default_size`] and [`Self::default_sampler`].
    pub fn params(&self, prompt: &str) -> Params {
        Params {
            prompt: prompt.to_string(),
            negative: String::new(),
            steps: default_steps(self.turbo, None, DEFAULT_STRENGTH),
            guidance: self.default_guidance(),
            seed: 0,
            width: self.default_size(),
            height: self.default_size(),
            sampler: self.default_sampler(),
            clip_skip: 1,
            hires_fix: None,
            prompt_syntax: compel::PromptSyntax::Plain,
            original_size: None,
            crops_coords_top_left: None,
            target_size: None,
            negative_original_size: None,
            negative_crops_coords_top_left: None,
            negative_target_size: None,
        }
    }

    /// Retain up to `entries` unmasked token sequences and their CLIP
    /// embeddings per encoder in memory. A new pipeline only remembers
    /// the empty conditioning. Zero disables caching and clears entries.
    pub fn set_clip_cache(&mut self, entries: usize) {
        self.text.set_cache(Some(entries));
        if let Some(xl) = &mut self.xl {
            xl.text.set_cache(Some(entries));
        }
    }

    pub fn encode_prompt(&self, text: &str) -> Vec<f32> {
        self.encode_prompt_skip(text, 1)
    }

    fn encode_prompt_skip(&self, text: &str, clip_skip: usize) -> Vec<f32> {
        let ids = self.tokenizer.encode(text);
        if dump_dir().is_some() && !text.is_empty() {
            eprintln!("[ids {:?}]", &ids[..24.min(ids.len())]);
        }
        self.text.forward_prompt(&ids, text.is_empty(), clip_skip)
    }

    /// What an edit with this pipeline does, from the UNet's input channels: 4 (a text-to-image
    /// UNet) gives image-to-image, or inpainting by mask blending when there is a mask; 9 (an
    /// inpainting UNet: latents + mask + masked-image latents) needs a mask; 8 (InstructPix2Pix:
    /// latents + image latents) follows an instruction.
    pub fn edit_kind(&self, with_mask: bool) -> Result<EditKind> {
        let lc = self.vae.latent_channels;
        let c = self.unet.in_channels;
        Ok(match (c, with_mask) {
            _ if c == lc => {
                if with_mask {
                    EditKind::InpaintBlend
                } else {
                    EditKind::Img2Img
                }
            }
            _ if c == 2 * lc + 1 => {
                if !with_mask {
                    bail!("this is an inpainting model ({c}-channel UNet): it needs a mask (white = repaint)");
                }
                EditKind::Inpaint
            }
            _ if c == 2 * lc => {
                if with_mask {
                    bail!("this is an InstructPix2Pix model: it takes an image and an instruction, not a mask");
                }
                EditKind::Instruct
            }
            _ => bail!("a UNet with {c} input channels is not supported (VAE latents have {lc})"),
        })
    }

    /// Whether this pipeline only edits images (inpainting and InstructPix2Pix UNets).
    pub fn needs_image(&self) -> bool {
        self.unet.in_channels != self.vae.latent_channels
    }

    /// The size an edit of a `w` x `h` image runs at when the parameters give none: the model's
    /// default area with the image's aspect ratio, each side a multiple of 64.
    pub fn edit_size(&self, w: usize, h: usize) -> (usize, usize) {
        let side = self.default_size() as f64;
        let aspect = w.max(1) as f64 / h.max(1) as f64;
        let tw = side * aspect.sqrt();
        let th = side / aspect.sqrt();
        let r = |v: f64| ((v / 64.0).round() as usize).max(1) * 64;
        (r(tw), r(th))
    }

    /// Generates one image from text. `progress(step, steps)` is called after each denoising
    /// step. Inpainting and InstructPix2Pix models need an image: see [`Pipeline::generate_from`].
    pub fn generate(&self, p: &Params, progress: &mut dyn FnMut(usize, usize)) -> Result<(Image, Timings)> {
        self.run(p, None, progress)
    }

    /// Image-to-image: `image` noised to `strength` (0..=1: the fraction of the `p.steps`
    /// schedule that is run) and denoised towards the prompt.
    pub fn img2img(&self, p: &Params, image: &RgbImage, strength: f32, progress: &mut dyn FnMut(usize, usize)) -> Result<(Image, Timings)> {
        self.generate_from(p, &EditInput::new(image.clone()).with_strength(strength), progress)
    }

    /// Inpainting: repaints where `mask` is white (luma >= 128), keeps the rest. With an
    /// inpainting UNet the model sees the mask and the masked image; with a text-to-image UNet
    /// the kept area is blended back in after each step. `strength` 1 starts from pure noise.
    pub fn inpaint(
        &self,
        p: &Params,
        image: &RgbImage,
        mask: &RgbImage,
        strength: f32,
        progress: &mut dyn FnMut(usize, usize),
    ) -> Result<(Image, Timings)> {
        self.generate_from(
            p,
            &EditInput::new(image.clone()).with_mask(mask.clone()).with_strength(strength),
            progress,
        )
    }

    /// An instruction edit with InstructPix2Pix: `p.prompt` says what to change ("make it
    /// snowy"); `image_guidance` (default 1.5) is how closely the result follows the input
    /// image, `p.guidance` how strongly it follows the instruction.
    pub fn edit(
        &self,
        p: &Params,
        image: &RgbImage,
        image_guidance: f32,
        progress: &mut dyn FnMut(usize, usize),
    ) -> Result<(Image, Timings)> {
        if self.edit_kind(false)? != EditKind::Instruct {
            bail!(
                "instruction edits need an InstructPix2Pix model (e.g. timbrooks/instruct-pix2pix); use img2img or inpaint with this one"
            );
        }
        self.generate_from(p, &EditInput::new(image.clone()).with_image_guidance(image_guidance), progress)
    }

    /// Any edit: what it does follows from the model and the input ([`Pipeline::edit_kind`]).
    /// `p.width` / `p.height` 0 pick [`Pipeline::edit_size`]; the image (and mask) are scaled to
    /// cover that size and centre-cropped.
    pub fn generate_from(&self, p: &Params, e: &EditInput, progress: &mut dyn FnMut(usize, usize)) -> Result<(Image, Timings)> {
        self.run(p, Some(e), progress)
    }

    /// Runs every UNet pass of a step (its guidance branches in one batch) as one device plan
    /// when the accelerator has one (Metal uses half-precision GEMM inputs and f32
    /// accumulation), default on; off keeps the per-op path (`OXINFER_SD_GPU_PASS=0` sets the
    /// default off). The C API's and the server's load option `gpu_pass=0|1`. It covers the CLIP
    /// text encoders' whole passes too (`OXINFER_CLIP_DEVICE_PASS=0` turns only those off).
    pub fn set_gpu_pass(&self, on: bool) {
        self.unet.set_gpu_pass(on);
        self.vae.set_gpu_pass(on);
        self.text.set_device_passes(on && crate::sd::clip::device_passes_default());
        if let Some(x) = &self.xl {
            x.text.set_device_passes(on && crate::sd::clip::device_passes_default());
        }
    }

    /// A flag that stops the running generation (from any thread) when set: it then fails with
    /// "cancelled" after the current denoising step. Each generation clears it when it starts.
    pub fn cancel_flag(&self) -> std::sync::Arc<std::sync::atomic::AtomicBool> {
        self.cancel.clone()
    }

    fn encoder(&self) -> Result<&vae::VaeEncoder> {
        if let Some(e) = self.encoder.get() {
            return Ok(e);
        }
        let e = vae::VaeEncoder::load(&self.vae_weights)?.context("this VAE has no encoder weights (decoder-only export)")?;
        Ok(self.encoder.get_or_init(|| e))
    }

    fn run(&self, p: &Params, e: Option<&EditInput>, progress: &mut dyn FnMut(usize, usize)) -> Result<(Image, Timings)> {
        Ok(self
            .generate_batch(p, e, 1, &mut |_, k, n| {
                progress(k, n);
                true
            })?
            .pop()
            .unwrap())
    }

    /// Generate `count` images, optionally editing the same source. Each uses the parameters
    /// of a separate call with seed `p.seed.wrapping_add(index)`. Compute prompt conditioning
    /// and the edit's latent distributions once. The first image's timings include that work.
    /// `progress(index, step, total)` gets a zero-based image index and one-based step.
    /// Return false to cancel the batch.
    pub fn generate_batch(
        &self,
        p: &Params,
        e: Option<&EditInput>,
        count: usize,
        progress: &mut dyn FnMut(usize, usize, usize) -> bool,
    ) -> Result<Vec<(Image, Timings)>> {
        if count == 0 {
            bail!("a batch needs at least one image");
        }
        self.cancel.store(false, std::sync::atomic::Ordering::Relaxed);
        if let Some(h) = p.hires_fix {
            if e.is_some() {
                bail!("hires_fix requires text-to-image without a starting image");
            }
            return self.generate_hires(p, h, count, progress);
        }
        self.generate_pass(p, e, count, None, progress)
    }

    fn generate_pass(
        &self,
        p: &Params,
        e: Option<&EditInput>,
        count: usize,
        reuse: Option<&(Cond, Option<Cond>)>,
        progress: &mut dyn FnMut(usize, usize, usize) -> bool,
    ) -> Result<Vec<(Image, Timings)>> {
        if e.is_none() && self.needs_image() {
            bail!(
                "this {}-channel UNet edits images: give it an image (and a mask for inpainting)",
                self.unet.in_channels
            );
        }
        let kind = match e {
            Some(e) => Some(self.edit_kind(e.mask.is_some())?),
            None => None,
        };
        let (width, height) = match e {
            Some(e) if p.width == 0 || p.height == 0 => self.edit_size(e.image.width, e.image.height),
            _ => (p.width, p.height),
        };
        if !width.is_multiple_of(8) || !height.is_multiple_of(8) || width < 64 || height < 64 {
            bail!("image size must be a multiple of 8 and at least 64 (got {width}x{height})");
        }
        // The 2x downsamplings in the UNet (three; two for SDXL): the latent side must divide by them.
        let (lh, lw) = (height / 8, width / 8);
        let df = self.unet.down_factor();
        if !lh.is_multiple_of(df) || !lw.is_multiple_of(df) {
            bail!("image size must be a multiple of {} for this UNet (got {width}x{height})", 8 * df);
        }
        let n = lh * lw;
        let lc = self.vae.latent_channels;
        let sf = self.vae.scaling_factor;
        let steps = p.steps.max(1);
        if p.sampler == Sampler::Lcm && steps > self.schedule.lcm_steps() {
            bail!("LCM accepts at most {} steps", self.schedule.lcm_steps());
        }
        let strength = match kind {
            Some(EditKind::Img2Img) => e.and_then(|e| e.strength).unwrap_or(DEFAULT_STRENGTH),
            Some(EditKind::Inpaint | EditKind::InpaintBlend) => e.and_then(|e| e.strength).unwrap_or(1.0),
            _ => 1.0,
        };
        if !(strength > 0.0 && strength <= 1.0) {
            bail!("strength must be in (0, 1] (got {strength})");
        }
        let image_guidance = e.and_then(|e| e.image_guidance).unwrap_or(DEFAULT_IMAGE_GUIDANCE);
        // diffusers' get_timesteps: the last int(steps * strength) steps of the schedule run.
        let run_steps = hires::edit_steps(steps, strength);
        if run_steps == 0 {
            bail!(
                "strength {strength} of {steps} steps leaves no step to run: use at least {} steps",
                (1.0 / strength as f64).ceil() as usize
            );
        }
        let start = steps - run_steps;

        use std::sync::atomic::Ordering::Relaxed;
        if self.cancel.load(Relaxed) {
            bail!("cancelled");
        }
        let t0 = Instant::now();
        let guided = match kind {
            Some(EditKind::Instruct) => p.guidance > 1.0 && image_guidance >= 1.0,
            _ => p.guidance > 1.0,
        };
        let computed;
        let (cond, uncond) = match reuse {
            Some(pair) => pair,
            None => {
                computed = self.conditions(p, guided, width, height)?;
                &computed
            }
        };
        let m = cond.ctx.len() / self.unet.cross_dim;
        dump_raw("text_cond.bin", &cond.ctx);
        let text = t0.elapsed().as_secs_f64();

        let (timesteps, sigmas, init) = self.schedule.plan_for(steps, p.sampler);

        // Resizing, mask preparation and encoding are deterministic. Retain only the
        // distributions and low-resolution mask between images, never the full RGB copies.
        let te = Instant::now();
        let (source, mask, masked) = if let Some(edit) = e {
            let pixels = if (edit.image.width, edit.image.height) == (width, height) {
                to_unit_range(&edit.image)
            } else {
                to_unit_range(&fit(&edit.image, width, height))
            };
            let encoder = self.encoder()?;
            let source = if kind == Some(EditKind::Inpaint) && strength == 1. {
                None
            } else {
                Some(encoder.encode(&pixels, height, width))
            };
            let (mask, masked) = if let Some(input) = &edit.mask {
                let mpx = binary_mask(&fit(input, width, height));
                // Nearest-neighbour downsampling: take pixel (8y, 8x).
                let ml: Vec<f32> = (0..n).map(|i| mpx[(i / lw) * 8 * width + (i % lw) * 8]).collect();
                let masked = if kind == Some(EditKind::Inpaint) {
                    let mut pixels = pixels;
                    for (pixel, m) in pixels.as_chunks_mut::<3>().0.iter_mut().zip(mpx) {
                        if m >= 0.5 {
                            pixel.fill(0.);
                        }
                    }
                    Some(encoder.encode(&pixels, height, width))
                } else {
                    None
                };
                (Some(ml), masked)
            } else {
                (None, None)
            };
            if let Some(d) = source.as_ref().or(masked.as_ref()) {
                dump_chw("enc_mean.bin", &d.mean, lh, lw, lc);
            }
            (source, mask, masked)
        } else {
            (None, None, None)
        };
        let encode = te.elapsed().as_secs_f64();
        let blend_mask = mask.as_ref().filter(|_| kind == Some(EditKind::InpaintBlend));
        let zeros = if uncond.is_some() && kind == Some(EditKind::Instruct) {
            vec![0f32; n * lc]
        } else {
            Vec::new()
        };
        // The UNet keeps the text's cross-attention keys and values for the steps (per-op path;
        // the device plan keeps its own); dropped when the batch ends, however it ends.
        struct ClearText<'a>(&'a unet::Unet);
        impl Drop for ClearText<'_> {
            fn drop(&mut self) {
                self.0.clear_text_cache();
            }
        }
        let _clear = ClearText(&self.unet);

        let mut results = Vec::new();
        for index in 0..count {
            if self.cancel.load(Relaxed) {
                bail!("cancelled");
            }
            let mut tm = Timings::default();
            let te = Instant::now();
            if index == 0 {
                tm.text = text;
                tm.encode = encode;
            }
            let mut rng = Rng::new(p.seed.wrapping_add(index as u64));
            // Preserve diffusers' draw order: source sample, latent noise, masked sample.
            let sample = |d: &vae::LatentDist, role: &str, rng: &mut Rng| -> Result<Vec<f32>> {
                let noise = draw_noise(role, n, lc, lh, lw, rng)?;
                let mut z = d.sample_with(&noise);
                for x in &mut z {
                    *x *= sf;
                }
                Ok(z)
            };
            let image_latents = match (&source, kind) {
                (Some(_), Some(EditKind::Instruct)) => None,
                (Some(d), _) => Some(sample(d, "enc_image", &mut rng)?),
                _ => None,
            };
            let noise = draw_noise("latents_in", n, lc, lh, lw, &mut rng)?;
            let mut extra = None;
            if let (Some(ml), Some(d)) = (&mask, &masked) {
                let ml_lat = sample(d, "enc_masked", &mut rng)?;
                let mut x = Vec::with_capacity(n * (lc + 1));
                for i in 0..n {
                    x.push(ml[i]);
                    x.extend_from_slice(&ml_lat[i * lc..(i + 1) * lc]);
                }
                extra = Some(x);
            }
            let extra = match (&source, kind) {
                // InstructPix2Pix uses the unscaled mode.
                (Some(d), Some(EditKind::Instruct)) => Some((&d.mean, lc)),
                _ => extra.as_ref().map(|x| (x, lc + 1)),
            };
            tm.encode += te.elapsed().as_secs_f64();
            let t1 = Instant::now();
            let mut x: Vec<f32> = match (&image_latents, kind) {
                (Some(z), Some(EditKind::Img2Img)) => z.iter().zip(&noise).map(|(&z, &e)| z + e * sigmas[start] as f32).collect(),
                (Some(z), Some(EditKind::Inpaint | EditKind::InpaintBlend)) if strength < 1.0 => {
                    z.iter().zip(&noise).map(|(&z, &e)| z + e * sigmas[start] as f32).collect()
                }
                _ => noise.iter().map(|&v| v * init as f32).collect(),
            };
            let mut solver = self.schedule.solver(p.sampler, &timesteps, &sigmas);
            for i in start..steps {
                let mut first = i == start;
                solver.advance(&mut x, i, &mut rng, &mut |raw, t, sigma| {
                    if self.cancel.load(Relaxed) {
                        bail!("cancelled");
                    }
                    let s = Schedule::scale_input(sigma);
                    let xs: Vec<f32> = raw.iter().map(|&v| v * s).collect();
                    let combined = extra.map(|(ex, ce)| concat_channels(&xs, lc, ex, ce, n));
                    let xin = combined.as_deref().unwrap_or(&xs);
                    fn item<'a>(x: &'a [f32], c: &'a Cond) -> unet::BatchItem<'a> {
                        unet::BatchItem {
                            latent: x,
                            ctx: &c.ctx,
                            added: c.added.as_deref(),
                        }
                    }
                    // The guidance branches of the step, in one batch where the device runs whole passes.
                    let xin0 = match (uncond, kind) {
                        (Some(_), Some(EditKind::Instruct)) => Some(concat_channels(&xs, lc, &zeros, lc, n)),
                        _ => None,
                    };
                    let mut items = vec![item(xin, cond)];
                    if let Some(u) = uncond {
                        items.push(item(xin, u));
                        if let Some(x0) = &xin0 {
                            // Three passes: text + image, image only, neither (image latents zeroed).
                            items.push(item(x0, u));
                        }
                    }
                    let outs = self.unet.forward_batch(&items, lh, lw, t as f32, m);
                    tm.unet_calls += items.len();
                    let mut outs = outs.into_iter();
                    let mut out = outs.next().unwrap();
                    if uncond.is_some() {
                        let un = outs.next().unwrap();
                        if let Some(un0) = outs.next() {
                            let img = un;
                            for ((o, &im), &un) in out.iter_mut().zip(&img).zip(&un0) {
                                *o = un + p.guidance * (*o - im) + image_guidance * (im - un);
                            }
                        } else {
                            for (o, &n) in out.iter_mut().zip(&un) {
                                *o = n + p.guidance * (*o - n);
                            }
                        }
                    }
                    if first {
                        first = false;
                        dump_chw("unet_out0.bin", &out, lh, lw, lc);
                    }
                    Ok(out)
                })?;
                if let (Some(bm), Some(z)) = (blend_mask, &image_latents) {
                    // Keep the unmasked area: the input's latents noised to the next level.
                    let nsig = if i + 1 < steps { sigmas[i + 1] as f32 } else { 0.0 };
                    for (j, xv) in x.iter_mut().enumerate() {
                        let mk = bm[j / lc];
                        let keep = z[j] + noise[j] * nsig;
                        *xv = (1.0 - mk) * keep + mk * *xv;
                    }
                }
                if !progress(index, i + 1 - start, steps - start) || self.cancel.load(Relaxed) {
                    bail!("cancelled");
                }
            }
            dump_chw("latents_out.bin", &x, lh, lw, lc);
            tm.denoise = t1.elapsed().as_secs_f64();

            let t2 = Instant::now();
            let (px, h, w) = self.vae.decode(&x, lh, lw);
            dump_chw("image.bin", &px, h, w, 3);
            let rgb = px
                .iter()
                .map(|&v| (((v + 1.0) * 0.5).clamp(0.0, 1.0) * 255.0).round() as u8)
                .collect();
            tm.decode = t2.elapsed().as_secs_f64();
            results.push((Image { width: w, height: h, rgb }, tm));
        }
        Ok(results)
    }
}

/// The conditioning of one prompt for the UNet.
struct Cond {
    /// `[tokens, cross_dim]`.
    ctx: Vec<f32>,
    /// SDXL's added embedding (pooled text + size ids).
    added: Option<Vec<f32>>,
}

/// A boolean option value (`1` / `true` / `yes` / `on`, `0` / `false` / `no` / `off`).
pub fn parse_flag(key: &str, v: &str) -> Result<bool> {
    match v.to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        _ => bail!("{key}: expected a boolean, got {v:?}"),
    }
}

/// img2img's default strength (diffusers' `StableDiffusionImg2ImgPipeline`).
pub const DEFAULT_STRENGTH: f32 = 0.8;
/// InstructPix2Pix's default image guidance (diffusers').
pub const DEFAULT_IMAGE_GUIDANCE: f32 = 1.5;

/// Default step count: 25 (20 for instruction edits); distilled (turbo) models 1 for text to
/// image, and for edits enough that `steps * strength` reaches one step (at least 2).
pub fn default_steps(turbo: bool, kind: Option<EditKind>, strength: f32) -> usize {
    match kind {
        _ if turbo => ((1.0 / strength.max(0.01) as f64 - 1e-4).ceil() as usize).max(if kind.is_some() { 2 } else { 1 }),
        Some(EditKind::Instruct) => 20,
        _ => 25,
    }
}

/// What [`Pipeline::generate_from`] does with an input image (see [`Pipeline::edit_kind`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum EditKind {
    /// Noise the image's latents to `strength`, then denoise towards the prompt.
    Img2Img,
    /// A 9-channel inpainting UNet: the mask and masked image are part of its input.
    Inpaint,
    /// A text-to-image UNet with a mask: the unmasked area is reset after every step.
    InpaintBlend,
    /// InstructPix2Pix: the image latents are part of the UNet input; the prompt is an instruction.
    Instruct,
}

/// The image (and mask) an edit starts from.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct EditInput {
    pub image: RgbImage,
    /// White (luma >= 128) = repaint, black = keep; any size (scaled like the image).
    pub mask: Option<RgbImage>,
    /// img2img and inpainting: how much of the schedule is re-run, in (0, 1]; default
    /// [`DEFAULT_STRENGTH`] for img2img, 1 (start from pure noise) for inpainting.
    pub strength: Option<f32>,
    /// InstructPix2Pix: how closely to follow the input image (default [`DEFAULT_IMAGE_GUIDANCE`];
    /// below 1 turns all guidance off).
    pub image_guidance: Option<f32>,
}

impl EditInput {
    pub fn new(image: RgbImage) -> Self {
        Self {
            image,
            mask: None,
            strength: None,
            image_guidance: None,
        }
    }

    pub fn with_mask(mut self, mask: RgbImage) -> Self {
        self.mask = Some(mask);
        self
    }

    pub fn with_strength(mut self, strength: f32) -> Self {
        self.strength = Some(strength);
        self
    }

    pub fn with_image_guidance(mut self, g: f32) -> Self {
        self.image_guidance = Some(g);
        self
    }
}

#[cfg(feature = "oxideav")]
impl EditInput {
    /// An edit of an oxideav picture (any pixel format [`crate::av::Picture::to_rgb`] converts).
    pub fn from_picture(image: &crate::av::Picture) -> Result<Self> {
        Ok(Self::new(image.to_rgb()?))
    }

    /// Adds a mask given as an oxideav picture (white = repaint).
    pub fn with_mask_picture(self, mask: &crate::av::Picture) -> Result<Self> {
        Ok(self.with_mask(mask.to_rgb()?))
    }
}

/// `img` scaled to cover `w` x `h` (Pillow-style bicubic, keeping its aspect ratio) and
/// centre-cropped; unchanged when it already has that size.
pub fn fit(img: &RgbImage, w: usize, h: usize) -> RgbImage {
    if img.width == w && img.height == h {
        return img.clone();
    }
    let s = (w as f64 / img.width as f64).max(h as f64 / img.height as f64);
    let sw = ((img.width as f64 * s).round() as usize).max(w);
    let sh = ((img.height as f64 * s).round() as usize).max(h);
    let big = crate::resample::resize_bicubic_rgb8(&img.data, img.width, img.height, sw, sh);
    let (x0, y0) = ((sw - w) / 2, (sh - h) / 2);
    let mut data = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        let r = ((y0 + y) * sw + x0) * 3;
        data.extend_from_slice(&big[r..r + w * 3]);
    }
    RgbImage { width: w, height: h, data }
}

/// RGB8 to `[h*w, 3]` in [-1, 1] (diffusers' `VaeImageProcessor`: x / 255 * 2 - 1).
fn to_unit_range(img: &RgbImage) -> Vec<f32> {
    img.data.iter().map(|&v| 2.0 * (v as f32 / 255.0) - 1.0).collect()
}

/// Per pixel 1 (repaint) or 0 (keep): Pillow's luma (`convert("L")`) binarized at 0.5.
fn binary_mask(img: &RgbImage) -> Vec<f32> {
    img.data
        .as_chunks::<3>()
        .0
        .iter()
        .map(|c| {
            let l = (c[0] as u32 * 19595 + c[1] as u32 * 38470 + c[2] as u32 * 7471 + 0x8000) >> 16;
            if l as f32 / 255.0 < 0.5 { 0.0 } else { 1.0 }
        })
        .collect()
}

/// `n * c` standard normals, channels-last; for validation, `OXINFER_SD_DUMP/<role>.bin`
/// (`[c, h, w]` f32, as tools/ref_sd.py writes the reference's draws) when it exists.
fn draw_noise(role: &str, n: usize, c: usize, h: usize, w: usize, rng: &mut Rng) -> Result<Vec<f32>> {
    if let Some(f) = dump_dir().map(|d| d.join(format!("{role}.bin"))).filter(|f| f.exists()) {
        let b = std::fs::read(&f).with_context(|| format!("read {}", f.display()))?;
        let v: Vec<f32> = b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
        if v.len() != c * h * w {
            bail!("{} has {} values, expected {}", f.display(), v.len(), c * h * w);
        }
        let mut hwc = vec![0f32; v.len()];
        for ch in 0..c {
            for px in 0..h * w {
                hwc[px * c + ch] = v[ch * h * w + px];
            }
        }
        return Ok(hwc);
    }
    Ok(rng.normals(n * c))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mask_is_binarized_luma() {
        let img = RgbImage {
            width: 4,
            height: 1,
            data: vec![0, 0, 0, 255, 255, 255, 128, 128, 128, 127, 127, 127],
        };
        assert_eq!(binary_mask(&img), vec![0.0, 1.0, 1.0, 0.0]);
    }

    #[test]
    fn fit_keeps_same_size_and_crops_to_cover() {
        let data: Vec<u8> = (0..8 * 4 * 3).map(|i| i as u8).collect();
        let img = RgbImage { width: 8, height: 4, data };
        assert_eq!(fit(&img, 8, 4).data, img.data);
        let sq = fit(&img, 4, 4);
        assert_eq!((sq.width, sq.height, sq.data.len()), (4, 4, 48));
        // A 2:1 image into a square: the centre half of each row (no scaling needed).
        assert_eq!(&sq.data[..12], &img.data[6..18]);
    }

    #[test]
    fn unit_range() {
        let img = RgbImage {
            width: 1,
            height: 1,
            data: vec![0, 255, 51],
        };
        let v = to_unit_range(&img);
        assert_eq!(v[0], -1.0);
        assert_eq!(v[1], 1.0);
        assert!((v[2] - (-0.6)).abs() < 1e-6);
    }
}
