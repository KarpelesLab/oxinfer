//! `oxinfer --model Lightricks/LTX-2.5 -p "..." -o clip.mp4`: LTX-2.5 (or LTX-2.3:
//! `Lightricks/LTX-2.3`) text (and image) to video with its soundtrack (`oxinfer::ltx`;
//! docs/ltx.md).
//!
//! ```text
//! oxinfer --model Lightricks/LTX-2.5 -p "A red fox trots across a snowy clearing" \
//!     --size 768x512 --frames 121 -o fox.mp4
//! oxinfer --model Lightricks/LTX-2.5 --init-image first.png -p "..." -o clip.mp4
//! ```
//!
//! LTX-2.5 is gated; its files come from the public mirror `comfyicu/LTX-2.5` (only the parts a
//! run reads). LTX-2.3 is public: its checkpoint, upsamplers and LoRA from `Lightricks/LTX-2.3`
//! (`-fp8`, `-nvfp4`), its Gemma 3 text encoder from
//! `Lightricks/gemma-3-12b-it-qat-q4_0-unquantized`. `--model` may also be a local folder in a
//! release's layout or one of its transformer files (the other parts are then taken from the
//! folder above it for LTX-2.5, from the checkpoint and its folder for LTX-2.3).

use crate::Args;
use anyhow::{Context, Result, bail};
use oxinfer::clock::Instant;
use oxinfer::ltx::{self, FetchOptions, ImageCond, Noise, Params, Pipeline, Variant, VideoVae};
use std::path::{Path, PathBuf};

/// The LTX flags (both releases).
#[derive(Default, Clone)]
pub struct LtxArgs {
    /// `--fps F` (default 24).
    pub fps: Option<f32>,
    /// `--one-stage`: the distilled schedule at the full size, no spatial upsampler.
    pub one_stage: bool,
    /// `--temporal-upscale`: twice the frames and rate after the last stage.
    pub temporal_upscale: usize,
    /// `--no-audio`: no soundtrack decoded.
    pub no_audio: bool,
    /// `--image FILE[@FRAME[:STRENGTH]]` (repeatable).
    pub images: Vec<String>,
    /// `--eta F`: the ancestral sampler's noise (1: the release's, 0: plain Euler).
    pub eta: Option<f32>,
    /// `--sigmas a,b,..` / `--stage2-sigmas a,b,..`: replace the distilled schedules.
    pub sigmas: Option<Vec<f32>>,
    pub stage2_sigmas: Option<Vec<f32>>,
    /// `--text-bf16`: the bf16 text encoder (when downloading).
    pub text_bf16: bool,
    /// `--upsampler FILE`, `--temporal-upsampler FILE`, `--duration-head FILE`
    /// (`--upsampler x2|x1.5` picks LTX-2.3's spatial upsampler).
    pub upsampler: Option<PathBuf>,
    pub spatial: ltx::v23::Spatial,
    /// `--distilled-lora-version 1.0|1.1`: LTX-2.3's distilled LoRA (default 1.1).
    pub distilled_lora_10: bool,
    pub temporal_upsampler: Option<PathBuf>,
    pub duration_head: Option<PathBuf>,
    /// `--distilled-lora`: the release's distilled LoRA on the dev transformer.
    pub distilled_lora: bool,
    /// `--exact-attention`: the GPU's video attention on float32 operands.
    pub exact_attention: bool,
    /// `--guidance-mode auto|on|off` (`--no-guidance`: off).
    pub guidance: Option<String>,
    /// Guidance settings from `--audio-cfg`, `--stg`, `--stg-blocks`, ... (as
    /// `ltx::api::guidance_option` names them).
    pub guidance_opts: Vec<(&'static str, String)>,
    /// `--refine-audio`: denoise the soundtrack again in the guided pipeline's second stage.
    pub refine_audio: bool,
    /// `--image-crf N`: the H.264 CRF conditioning images are re-compressed at (0: not).
    pub image_crf: Option<u32>,
    /// `--enhance-prompt` (the reference's enhancer) / `--prompt-enhancer MODEL`.
    pub enhance_prompt: Option<String>,
    /// `--audio-start S`, `--audio-max-duration S`: the window of `--audio` (audio to video).
    pub audio_start: f64,
    pub audio_max_duration: Option<f64>,
    /// `--retake START:END` (seconds) of `--video`; `--keep-audio` / `--keep-video`: that stream
    /// kept whole.
    pub retake: Option<(f32, f32)>,
    pub keep_audio: bool,
    pub keep_video: bool,
    /// `--audio-only`: text to audio.
    pub audio_only: bool,
    /// `--hq`: `ti2vid_two_stages_hq` (the res2s sampler and its settings).
    pub hq: bool,
    /// `--distilled-lora-strengths A,B`: the distilled LoRA's strength per stage.
    pub lora_strengths: Option<(f32, f32)>,
    /// `--video-conditioning FILE[:STRENGTH]` (repeatable): IC-LoRA reference videos (the
    /// IC-LoRA itself by `--lora`); `--stage-2-ic-lora`: in the second stage too.
    pub video_conditioning: Vec<String>,
    pub stage2_ic_lora: bool,
    /// `--conditioning-attention-strength S`, `--conditioning-attention-mask FILE[:S]`: the
    /// references' attention with the clip (IC-LoRA); `--no-refine-audio`: IC-LoRA's later
    /// stages keep the first stage's audio.
    pub ic_attention_strength: Option<f32>,
    pub ic_attention_mask: Option<String>,
    pub no_refine_audio: bool,
    /// `--tile` (`--tile-height N`, `--tile-width N`): IC-LoRA's transformer per spatial window.
    pub tile: bool,
    pub tile_height: Option<usize>,
    pub tile_width: Option<usize>,
    /// `--dubit FILE[:STRENGTH]`: DubIt, the video (with its soundtrack) to dub.
    pub dubit: Option<String>,
}

fn floats(v: &str) -> Result<Vec<f32>> {
    v.split(',')
        .map(|x| x.trim().parse::<f32>().with_context(|| format!("not a number: {x}")))
        .collect()
}

impl LtxArgs {
    /// Takes `flag` (with its value from `val`) if it is an LTX flag.
    pub fn parse(&mut self, flag: &str, val: &mut dyn FnMut() -> Result<String>) -> Result<bool> {
        match flag {
            "--fps" => self.fps = Some(val()?.parse()?),
            "--one-stage" => self.one_stage = true,
            "--temporal-upscale" => self.temporal_upscale = self.temporal_upscale.max(1),
            "--temporal-rounds" => {
                self.temporal_upscale = val()?.parse()?;
                if self.temporal_upscale > ltx::dfr::MAX_ROUNDS {
                    bail!("--temporal-rounds: at most {}", ltx::dfr::MAX_ROUNDS);
                }
            }
            "--no-audio" => self.no_audio = true,
            "--image" => self.images.push(val()?),
            "--eta" => self.eta = Some(val()?.parse()?),
            "--sigmas" => self.sigmas = Some(floats(&val()?)?),
            "--stage2-sigmas" => self.stage2_sigmas = Some(floats(&val()?)?),
            "--text-bf16" => self.text_bf16 = true,
            "--upsampler" => {
                let v = val()?;
                match ltx::v23::Spatial::parse(&v) {
                    Some(s) => self.spatial = s,
                    None => self.upsampler = Some(PathBuf::from(v)),
                }
            }
            "--distilled-lora-version" => {
                self.distilled_lora = true;
                self.distilled_lora_10 = match val()?.as_str() {
                    "1.0" | "1" | "10" => true,
                    "1.1" | "11" => false,
                    v => bail!("--distilled-lora-version {v:?}: 1.0 or 1.1"),
                };
            }
            "--temporal-upsampler" => self.temporal_upsampler = Some(PathBuf::from(val()?)),
            "--duration-head" => self.duration_head = Some(PathBuf::from(val()?)),
            "--distilled-lora" => self.distilled_lora = true,
            "--exact-attention" => self.exact_attention = true,
            "--guidance-mode" => self.guidance = Some(val()?),
            "--no-guidance" => self.guidance = Some("off".into()),
            "--refine-audio" => self.refine_audio = true,
            "--image-crf" => self.image_crf = Some(val()?.parse()?),
            "--video-conditioning" => self.video_conditioning.push(val()?),
            "--stage-2-ic-lora" => self.stage2_ic_lora = true,
            "--conditioning-attention-strength" => self.ic_attention_strength = Some(val()?.parse()?),
            "--conditioning-attention-mask" => self.ic_attention_mask = Some(val()?),
            "--no-refine-audio" => self.no_refine_audio = true,
            "--tile" => self.tile = true,
            "--dubit" => self.dubit = Some(val()?),
            "--tile-height" => self.tile_height = Some(val()?.parse()?),
            "--tile-width" => self.tile_width = Some(val()?.parse()?),
            // (The release's own enhancer: [`ltx::enhance::DEFAULT_ENHANCER`] for LTX-2.5, the text
            // encoder itself for LTX-2.3.)
            "--enhance-prompt" => self.enhance_prompt = Some(String::new()),
            "--prompt-enhancer" => self.enhance_prompt = Some(val()?),
            "--audio-start" => self.audio_start = val()?.parse()?,
            "--audio-max-duration" => self.audio_max_duration = Some(val()?.parse()?),
            "--retake" => {
                let v = val()?;
                let (a, b) = v.split_once(':').with_context(|| format!("--retake {v:?}: START:END in seconds"))?;
                self.retake = Some((a.trim().parse()?, b.trim().parse()?));
            }
            "--keep-audio" => self.keep_audio = true,
            "--keep-video" => self.keep_video = true,
            "--audio-only" => self.audio_only = true,
            "--hq" => self.hq = true,
            "--distilled-lora-strengths" => {
                let f = floats(&val()?)?;
                let [a, b] = f[..] else {
                    bail!("--distilled-lora-strengths: two values, A,B")
                };
                self.lora_strengths = Some((a, b));
            }
            "--audio-cfg"
            | "--stg"
            | "--audio-stg"
            | "--stg-blocks"
            | "--audio-stg-blocks"
            | "--rescale"
            | "--audio-rescale"
            | "--modality-scale"
            | "--audio-modality-scale"
            | "--skip-step"
            | "--audio-skip-step" => {
                let key = match flag {
                    "--modality-scale" => "modality",
                    "--audio-modality-scale" => "audio_modality",
                    f => ltx::api::GUIDANCE_KEYS
                        .into_iter()
                        .find(|k| k.replace('_', "-") == f[2..])
                        .context("guidance flag")?,
                };
                self.guidance_opts.push((key, val()?));
            }
            _ => return Ok(false),
        }
        Ok(true)
    }
}

/// Whether the command line runs LTX: a release's repository id (LTX-2.5's or its mirror's,
/// LTX-2.3's), or a folder / transformer file of one.
pub fn wants(args: &Args) -> bool {
    ltx::is_repo(&args.model.to_string_lossy()) || ltx::is_ltx(&args.model)
}

fn load_image(path: &Path) -> Result<oxinfer::sd::Image> {
    #[cfg(feature = "media")]
    {
        oxinfer::minimax_h3::encode::load_image(path)
    }
    #[cfg(not(feature = "media"))]
    bail!("built without the `media` feature: {} cannot be decoded", path.display())
}

/// A part named on the command line: a local path or `org/name/path/in/repo.safetensors`.
fn part(p: &Path, args: &Args) -> Result<PathBuf> {
    if p.exists() {
        return Ok(p.to_path_buf());
    }
    oxinfer::engine::resolve_file(&p.to_string_lossy(), args.cache_dir.as_deref())
}

pub fn run(args: &Args) -> Result<()> {
    let t0 = Instant::now();
    let a = &args.ltx;
    let spec = args.model.to_string_lossy().to_string();
    // `--transformer int8|bf16|nvfp4|dev|dev-bf16` (LTX-2.3: `distilled`, `distilled-1.0`,
    // `fp8`, `dev`, `dev-fp8`, `dev-nvfp4`) picks a release file; a path names one.
    let variant = args.transformer.as_ref().and_then(|t| Variant::parse(&t.to_string_lossy()));
    // `--vae conv|diff` picks the release's decoder; a path names a file.
    let vae_kind = args.flux.vae.as_deref().and_then(VideoVae::parse);
    let o = {
        let mut v = FetchOptions::default();
        v.text_bf16 = a.text_bf16;
        v.temporal_upsampler = a.temporal_upscale > 0;
        v.distilled_lora = a.distilled_lora;
        v.distilled_lora_10 = a.distilled_lora_10;
        v.vae = vae_kind.unwrap_or_default();
        v.spatial = a.spatial;
        v.own_text_encoder = args.flux.text_encoder.is_some();
        v
    };
    // An LTX-2.3 checkpoint named as the transformer holds the other parts: it is the source.
    let mut spec = spec;
    let mut own_transformer = args.transformer.as_ref().filter(|_| variant.is_none()).cloned();
    if ltx::v23::is_repo(&spec)
        && let Some(t) = own_transformer.take()
    {
        spec = part(&t, args)?.to_string_lossy().to_string();
    }
    let mut paths = ltx::locate(&spec, variant, &o, args.cache_dir.as_deref())?;
    if args.download_only {
        eprintln!("[LTX parts: {}]", paths.transformer.display());
        return Ok(());
    }
    if let Some(t) = &own_transformer {
        paths.transformer = part(t, args)?;
    }
    if let Some(t) = &args.flux.text_encoder {
        paths.text_encoder = Some(part(Path::new(t), args)?);
    }
    if let Some(v) = args.flux.vae.as_ref().filter(|_| vae_kind.is_none()) {
        paths.video_vae = Some(part(Path::new(v), args)?);
    }
    if let Some(v) = &args.audio_vae {
        paths.audio_vae = Some(part(Path::new(v), args)?);
    }
    for (slot, flag) in [
        (&mut paths.spatial_upsampler, &a.upsampler),
        (&mut paths.temporal_upsampler, &a.temporal_upsampler),
        (&mut paths.duration_head, &a.duration_head),
    ] {
        if let Some(f) = flag {
            *slot = Some(part(f, args)?);
        }
    }
    for l in &args.loras {
        paths.loras.push((l.path.clone(), l.scale));
    }
    let prompt = args.prompt.clone().context("--prompt is required")?;
    let mut p = Params::new(&prompt);
    if a.hq {
        p = p.hq();
    }
    if let Some((w, h)) = args.size {
        p.width = w;
        p.height = h;
    }
    p.frames = args.frames;
    if let Some(f) = a.fps {
        p.fps = f;
    }
    p.seed = args.seed;
    p.two_stage = !a.one_stage;
    p.temporal_upscale = a.temporal_upscale;
    p.audio = !a.no_audio;
    p.eta = a.eta;
    p.stage1_sigmas = a.sigmas.clone();
    // Guidance: the shared `--cfg`, `--steps`, `--negative` and the LTX flags.
    let mut gopts = a.guidance_opts.clone();
    if let Some(c) = args.guidance {
        gopts.push(("cfg", c.to_string()));
    }
    if let Some(s) = args.steps {
        gopts.push(("steps", s.to_string()));
    }
    if !args.negative.is_empty() {
        gopts.push(("negative_prompt", args.negative.clone()));
    }
    let base = p.guidance.clone();
    (p.guidance_mode, p.guidance) = ltx::api::guidance_from_base(base, a.guidance.as_deref(), &gopts)?;
    if let Some(s) = &args.sampler {
        p.sampler = ltx::Sampler::parse(s).with_context(|| format!("--sampler {s:?}: euler or res2s"))?;
    }
    if a.lora_strengths.is_some() {
        p.distilled_lora_strengths = a.lora_strengths;
    }
    p.audio_only = a.audio_only;
    if let Some(f) = args.audios.first() {
        p.audio_input = Some(ltx::AudioInput::load(f)?.window(a.audio_start, a.audio_max_duration));
    }
    if let Some((start, end)) = a.retake {
        let f = args.videos.first().context("--retake needs the source --video FILE")?;
        p.retake = Some({
            let mut v = ltx::Retake::new(ltx::VideoInput::load(f)?, start, end);
            v.video = !a.keep_video;
            v.audio = !a.keep_audio;
            v
        });
    }
    p.refine_audio = a.refine_audio;
    for v in &a.video_conditioning {
        // FILE[:STRENGTH] (a file name with a colon keeps it when the rest is no number).
        let (f, strength) = match v.rsplit_once(':') {
            Some((f, s)) if s.parse::<f32>().is_ok() => (f, s.parse::<f32>()?),
            _ => (v.as_str(), 1.0),
        };
        if !(0.0..=1.0).contains(&strength) {
            bail!("--video-conditioning {v:?}: the strength must be in [0, 1]");
        }
        p.references
            .push(ltx::ic_lora::Reference::new(ltx::VideoInput::load(Path::new(f))?, strength));
    }
    p.stage2_ic_lora = a.stage2_ic_lora;
    if let Some(m) = &a.ic_attention_mask {
        // FILE[:STRENGTH] (the reference's MASK_PATH STRENGTH; the strength times the mask).
        let (f, strength) = match m.rsplit_once(':') {
            Some((f, s)) if s.parse::<f32>().is_ok() => (f, s.parse::<f32>()?),
            _ => (m.as_str(), 1.0),
        };
        p.ic_attention_mask = Some(ltx::VideoInput::load(Path::new(f))?);
        p.ic_attention_strength = strength;
    }
    if let Some(s) = a.ic_attention_strength {
        p.ic_attention_strength = s;
    }
    if !(0.0..=1.0).contains(&p.ic_attention_strength) {
        bail!("the conditioning attention strength must be in [0, 1]");
    }
    p.ic_keep_audio = a.no_refine_audio;
    if let Some(v) = &a.dubit {
        let (f, strength) = match v.rsplit_once(':') {
            Some((f, s)) if s.parse::<f32>().is_ok() => (f, s.parse::<f32>()?),
            _ => (v.as_str(), 1.0),
        };
        if !(0.0..=1.0).contains(&strength) {
            bail!("--dubit {v:?}: the strength must be in [0, 1]");
        }
        p.dubit = Some(ltx::ic_lora::DubIt::new(ltx::VideoInput::load(Path::new(f))?, strength));
    }
    if a.tile {
        let d = ltx::ic_lora::Tiling::DEFAULT;
        p.ic_tiling = Some(ltx::ic_lora::Tiling {
            height: a.tile_height.unwrap_or(d.height),
            width: a.tile_width.unwrap_or(d.width),
        });
    } else if a.tile_height.is_some() || a.tile_width.is_some() {
        bail!("--tile-height and --tile-width need --tile");
    }
    p.image_crf = a.image_crf;
    p.enhance_prompt = a.enhance_prompt.clone();
    if let Some(s) = &a.stage2_sigmas {
        p.stage2_sigmas = s.clone();
    }
    p.noise = Noise::parse(args.moss.noise.as_deref().unwrap_or(""))?;
    if let Some(f) = args.init_images.first() {
        p.images.push(ImageCond::new(load_image(f)?, 0, args.strength.unwrap_or(1.0)));
    }
    for s in &a.images {
        let (f, frame, strength) = ltx::api::parse_image(s)?;
        p.images.push(ImageCond::new(load_image(&f)?, frame, strength));
    }
    if let Some(f) = &args.last_image {
        // The clip's last frame: of --frames (or the default 121).
        p.images.push(ImageCond::new(
            load_image(f)?,
            ltx::snap_frames(p.frames.unwrap_or(ltx::DEFAULT_FRAMES)) - 1,
            1.0,
        ));
    }
    for s in p.stage1_sigmas.iter().chain([&p.stage2_sigmas]) {
        if s.len() < 2 || s.last() != Some(&0.0) {
            bail!("a sigma schedule needs at least two values and ends at 0");
        }
    }
    let t1 = Instant::now();
    let mut pipe = Pipeline::load(paths)?;
    pipe.dit.exact_attention = a.exact_attention;
    eprintln!(
        "[{}: {} ({} blocks), loaded in {:.1}s]",
        pipe.name(),
        pipe.paths.transformer.display(),
        pipe.dit.cfg.layers,
        t1.elapsed().as_secs_f64()
    );
    if args.profile {
        // Each part's device and time; the device's whole passes time their stages (each then
        // waits for the device).
        ltx::prof::set(true);
        oxinfer::gpu::set_profiling(true);
    }
    let tp = Instant::now();
    let mut progress = |stage: &str, i: usize, n: usize| eprint!("\r[{stage}: {i}/{n}, {:.1}s]   ", tp.elapsed().as_secs_f64());
    let video = pipe.generate(&p, &mut progress)?;
    let profile = || {
        if args.profile {
            eprint!("[LTX parts]\n{}", ltx::prof::report());
            eprint!("[time by operation]\n{}", oxinfer::sd::ops::timing::report());
            if let Some(s) = oxinfer::gpu::active().and_then(|b| b.stats()) {
                eprintln!("  gpu: {s}");
            }
        }
    };
    eprintln!();
    if p.audio_only {
        // Text to audio: a WAV file (whatever the name's extension).
        let out = args.output.clone().unwrap_or_else(|| PathBuf::from("audio.wav"));
        let a = video
            .audio
            .as_ref()
            .context("no soundtrack was decoded (the audio VAE is missing)")?;
        std::fs::write(&out, a.to_wav()).with_context(|| format!("write {}", out.display()))?;
        eprintln!(
            "[{:.2} s of audio ({} Hz, {} channels) | {:.1}s | wrote {}]",
            a.channels.first().map_or(0, |c| c.len()) as f64 / a.sample_rate as f64,
            a.sample_rate,
            a.channels.len(),
            t0.elapsed().as_secs_f64(),
            out.display()
        );
        profile();
        return Ok(());
    }
    let default = if cfg!(feature = "media") { "video.mp4" } else { "video.png" };
    let out = args.output.clone().unwrap_or_else(|| PathBuf::from(default));
    let what = crate::minimax_h3_video_cli::write_video(&video, &out)?;
    eprintln!(
        "[{}x{}, {} frames | {:.1}s | wrote {what}{}]",
        video.width,
        video.height,
        video.frames.len(),
        t0.elapsed().as_secs_f64(),
        if video.audio.is_some() { "" } else { "; no audio track" }
    );
    profile();
    Ok(())
}
