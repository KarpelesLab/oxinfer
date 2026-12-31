//! Image, video and audio attachments: decoding (files through oxideav with the `media` feature,
//! decoded oxideav frames with the `oxideav` feature), encoding with the vision / audio towers
//! into soft tokens, and mapping them onto the placeholder tokens of the prompt. Gemma 4 takes
//! images, videos (frames as images with `mm:ss` timestamps) and audio; Qwen3.5 / 3.6 / 3.8 take
//! images and videos (temporal patches of two frames with `<t seconds>` timestamps, placed with
//! M-RoPE). MiniCPM-o accepts stills with optional detail crops, sampled video frames and audio.

use crate::clock::Instant;
use crate::safetensors::ModelFiles;
use crate::video::{self, Clip, RgbImage, Sampler, VideoOptions};
use crate::{audio, mm_config, qwen_vision, vision};
use anyhow::{Context, Result, bail};
use std::path::{Path, PathBuf};

/// Attachments for one prompt.
#[non_exhaustive]
pub struct MmRequest<'a> {
    /// The model directory (for `config.json` / processor configs).
    pub model: &'a Path,
    pub images: &'a [PathBuf],
    pub audios: &'a [PathBuf],
    /// Video files, or directories of frames.
    pub videos: &'a [PathBuf],
    /// Video frame sampling.
    pub video: VideoOptions,
    /// Image token budget (0: the model's default). Gemma 4: soft tokens per image (70, 140,
    /// 280, 560 or 1120); Qwen: merged tokens per image (each covers 32x32 pixels).
    pub max_soft_tokens: usize,
    /// Write the first image's / clip's inputs and soft tokens as f32 files with this prefix.
    pub dump_mm: Option<&'a Path>,
    /// Mistral Large 4 / Qwen3.5-family: where the vision tower comes from (default: the
    /// checkpoint, or the `mmproj` file beside a GGUF model).
    pub mmproj: crate::pixtral::Mmproj,
    /// Gemma 3: pan-and-scan (the release's processor's `do_pan_and_scan`, off by default
    /// there): an elongated image goes in with up to 4 crops of it besides
    /// ([`crate::gemma3_vision::pan_and_scan_crops`]). MiniCPM-o: include detail slices on large still images.
    pub pan_and_scan: bool,
}

impl<'a> MmRequest<'a> {
    /// A request for `model` with the given images and audio clips and default settings.
    pub fn new(model: &'a Path, images: &'a [PathBuf], audios: &'a [PathBuf]) -> Self {
        Self {
            model,
            images,
            audios,
            videos: &[],
            video: VideoOptions::default(),
            max_soft_tokens: 0,
            dump_mm: None,
            mmproj: Default::default(),
            pan_and_scan: false,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.images.is_empty() && self.audios.is_empty() && self.videos.is_empty()
    }
}

/// Decoded attachments (the `oxideav` feature) for [`prepare_frames`]: each kind goes after the
/// files of the same kind in [`MmRequest`].
#[cfg(feature = "oxideav")]
#[derive(Clone, Copy, Debug, Default)]
#[non_exhaustive]
pub struct MmFrames<'a> {
    pub images: &'a [crate::av::Picture],
    /// Audio clips for Gemma 4 or MiniCPM-o.
    pub audios: &'a [crate::av::AudioClip],
    pub videos: &'a [crate::av::VideoClip],
}

#[cfg(feature = "oxideav")]
impl MmFrames<'_> {
    pub fn is_empty(&self) -> bool {
        self.images.is_empty() && self.audios.is_empty() && self.videos.is_empty()
    }
}

/// Soft tokens for one attachment: placeholder token id and `[n, hidden]` embeddings.
#[derive(Clone)]
pub struct MmFeature {
    /// The placeholder token the embeddings replace.
    pub token_id: u32,
    /// `[n, hidden]` soft-token embeddings.
    pub emb: Vec<f32>,
    pub n: usize,
    /// Qwen (M-RoPE): the `(rows, cols)` token grid of each run of placeholders, in order (one
    /// per image, one per temporal patch of a video). Empty for Gemma.
    pub grids: Vec<(usize, usize)>,
}

/// The attachments of a request in prompt order (files first, then decoded frames), decoded on
/// demand. The oxideav registries are built only when a file is read.
struct Sources<'a> {
    req: &'a MmRequest<'a>,
    #[cfg(feature = "oxideav")]
    frames: MmFrames<'a>,
    #[cfg(feature = "media")]
    media: std::cell::OnceCell<crate::media::Media>,
}

impl<'a> Sources<'a> {
    fn new(req: &'a MmRequest<'a>) -> Self {
        Self {
            req,
            #[cfg(feature = "oxideav")]
            frames: MmFrames::default(),
            #[cfg(feature = "media")]
            media: std::cell::OnceCell::new(),
        }
    }

    #[cfg(feature = "media")]
    fn media(&self) -> &crate::media::Media {
        self.media.get_or_init(crate::media::Media::new)
    }

    fn n_images(&self) -> usize {
        #[cfg(feature = "oxideav")]
        let n = self.frames.images.len();
        #[cfg(not(feature = "oxideav"))]
        let n = 0;
        self.req.images.len() + n
    }

    fn n_videos(&self) -> usize {
        #[cfg(feature = "oxideav")]
        let n = self.frames.videos.len();
        #[cfg(not(feature = "oxideav"))]
        let n = 0;
        self.req.videos.len() + n
    }

    fn n_audios(&self) -> usize {
        #[cfg(feature = "oxideav")]
        let n = self.frames.audios.len();
        #[cfg(not(feature = "oxideav"))]
        let n = 0;
        self.req.audios.len() + n
    }

    /// Image `i`: a label for the logs and its pixels.
    fn image(&self, i: usize) -> Result<(String, RgbImage)> {
        let Some(path) = self.req.images.get(i) else {
            return self.frame_image(i - self.req.images.len());
        };
        Ok((path.display().to_string(), self.load_image(path)?))
    }

    /// [`Sources::image`] with a file's transparency composited onto the color `bg` (decoded
    /// frames have none).
    fn image_over(&self, i: usize, bg: [u8; 3]) -> Result<(String, RgbImage)> {
        #[cfg(feature = "media")]
        if let Some(path) = self.req.images.get(i) {
            return Ok((path.display().to_string(), self.media().load_image_over(path, bg)?));
        }
        let _ = bg;
        self.image(i)
    }

    /// Video `i`: a label and the frames `select` picks.
    fn video(&self, i: usize, select: Sampler) -> Result<(String, Clip)> {
        let Some(path) = self.req.videos.get(i) else {
            return self.frame_video(i - self.req.videos.len(), select);
        };
        Ok((path.display().to_string(), self.load_clip(path, select)?))
    }

    /// Audio clip `i`: a label and its mono samples at `rate`.
    fn audio(&self, i: usize, rate: usize) -> Result<(String, Vec<f32>)> {
        let Some(path) = self.req.audios.get(i) else {
            return self.frame_audio(i - self.req.audios.len(), rate);
        };
        Ok((path.display().to_string(), self.load_audio(path, rate)?))
    }

    #[cfg(feature = "media")]
    fn load_image(&self, path: &Path) -> Result<RgbImage> {
        self.media().load_image(path)
    }

    #[cfg(feature = "media")]
    fn load_clip(&self, path: &Path, select: Sampler) -> Result<Clip> {
        video::load_clip(self.media(), path, select, self.req.video.frames_fps)
    }

    #[cfg(feature = "media")]
    fn load_audio(&self, path: &Path, rate: usize) -> Result<Vec<f32>> {
        self.media().load_audio(path, rate)
    }

    #[cfg(not(feature = "media"))]
    fn load_image(&self, path: &Path) -> Result<RgbImage> {
        bail!(
            "{}: built without the `media` feature, so image files cannot be decoded",
            path.display()
        )
    }

    #[cfg(not(feature = "media"))]
    fn load_clip(&self, path: &Path, _select: Sampler) -> Result<Clip> {
        bail!(
            "{}: built without the `media` feature, so video files cannot be decoded",
            path.display()
        )
    }

    #[cfg(not(feature = "media"))]
    fn load_audio(&self, path: &Path, _rate: usize) -> Result<Vec<f32>> {
        bail!(
            "{}: built without the `media` feature, so audio files cannot be decoded",
            path.display()
        )
    }

    #[cfg(feature = "oxideav")]
    fn frame_image(&self, k: usize) -> Result<(String, RgbImage)> {
        let img = self.frames.images[k].to_rgb().with_context(|| format!("image frame {}", k + 1))?;
        Ok((format!("frame {}", k + 1), img))
    }

    #[cfg(feature = "oxideav")]
    fn frame_video(&self, k: usize, select: Sampler) -> Result<(String, Clip)> {
        let clip = self.frames.videos[k]
            .sample(select)
            .with_context(|| format!("video clip {}", k + 1))?;
        Ok((format!("clip {}", k + 1), clip))
    }

    #[cfg(feature = "oxideav")]
    fn frame_audio(&self, k: usize, rate: usize) -> Result<(String, Vec<f32>)> {
        let pcm = self.frames.audios[k]
            .to_mono(rate)
            .with_context(|| format!("audio clip {}", k + 1))?;
        Ok((format!("audio frames {}", k + 1), pcm))
    }

    #[cfg(not(feature = "oxideav"))]
    fn frame_image(&self, k: usize) -> Result<(String, RgbImage)> {
        bail!("no image {k}")
    }

    #[cfg(not(feature = "oxideav"))]
    fn frame_video(&self, k: usize, _select: Sampler) -> Result<(String, Clip)> {
        bail!("no video {k}")
    }

    #[cfg(not(feature = "oxideav"))]
    fn frame_audio(&self, k: usize, _rate: usize) -> Result<(String, Vec<f32>)> {
        bail!("no audio clip {k}")
    }
}

/// Decodes and encodes all attachments. Returns the placeholder text to prepend to the user
/// message and the features in the same order. Files need the `media` feature.
pub fn prepare(args: &MmRequest, files: &ModelFiles, text_hidden: usize) -> Result<(String, Vec<MmFeature>)> {
    prepare_sources(&Sources::new(args), files, text_hidden)
}

/// [`prepare`] with decoded frames too, each kind after the files of `args` (the `oxideav`
/// feature; the files still need `media`).
#[cfg(feature = "oxideav")]
pub fn prepare_frames(args: &MmRequest, frames: MmFrames, files: &ModelFiles, text_hidden: usize) -> Result<(String, Vec<MmFeature>)> {
    let mut src = Sources::new(args);
    src.frames = frames;
    prepare_sources(&src, files, text_hidden)
}

/// MiniCPM-o uses the same <unk> placeholder for both towers. Keep the
/// prompt and feature order identical, including frames extracted from clips.
/// With no hidden size, render only the prompt. No encoder is opened.
fn prepare_minicpmo(src: &Sources, hidden: Option<usize>) -> Result<(String, Vec<MmFeature>)> {
    use crate::minicpmo::{self, PLACEHOLDER};
    let req = src.req;
    let mut text = String::new();
    let mut feats = Vec::new();
    if src.n_images() + src.n_videos() > 0 {
        let path = minicpmo::vision_path(req.model, &req.mmproj).with_context(|| {
            format!(
                "MiniCPM-o image input requires {} beside the model, or --mmproj FILE",
                minicpmo::VISION
            )
        })?;
        let tower = if let Some(hidden) = hidden {
            let tower = crate::minicpmo_vision::load(&path)?;
            anyhow::ensure!(tower.output_dim() == hidden, "MiniCPM-o vision output width mismatch");
            Some(tower)
        } else {
            None
        };
        let mut index = 0;
        let mut add = |pixels: &[u8], w: usize, h: usize, slice: bool| -> Result<()> {
            let pic = match &tower {
                Some(tower) => tower.picture(pixels, w, h, slice, req.max_soft_tokens)?,
                None => crate::minicpmo_vision::Picture::plan(w, h, slice, req.max_soft_tokens)?,
            };
            text.push_str(&pic.placeholder(index));
            index += 1;
            let Some(tower) = &tower else { return Ok(()) };
            let n: usize = pic.grids.iter().map(|(h, w)| h * w).sum();
            anyhow::ensure!(
                n > 0 && pic.emb.len() == n * tower.output_dim(),
                "MiniCPM-o vision output shape mismatch"
            );
            if let (Some(prefix), true) = (req.dump_mm, feats.is_empty()) {
                dump(&format!("{}_image.bin", prefix.display()), &pic.emb)?;
            }
            feats.push(MmFeature {
                token_id: PLACEHOLDER,
                emb: pic.emb,
                n,
                grids: pic.grids,
            });
            Ok(())
        };
        for i in 0..src.n_images() {
            let (_, img) = src.image(i)?;
            add(&img.data, img.width, img.height, req.pan_and_scan)?;
        }
        for i in 0..src.n_videos() {
            let wanted = req.video.fps.unwrap_or(1.0);
            let limit = req.video.max_frames.unwrap_or(16);
            anyhow::ensure!(
                wanted.is_finite() && wanted > 0. && limit > 0,
                "MiniCPM-o video needs positive fps and max frames"
            );
            let (_, clip) = src.video(i, &|n, fps| video::sample_qwen(n, fps, wanted, 1, limit))?;
            anyhow::ensure!(!clip.frames.is_empty(), "video contains no frames");
            for rgb in &clip.frames {
                add(rgb, clip.width, clip.height, false)?;
            }
        }
    }
    if src.n_audios() > 0 {
        let path = minicpmo::audio_path(req.model)
            .with_context(|| format!("MiniCPM-o audio input requires {} beside the model", minicpmo::AUDIO))?;
        let tower = if let Some(hidden) = hidden {
            let tower = crate::minicpmo_audio::load(&path)?;
            anyhow::ensure!(tower.output_dim() == hidden, "MiniCPM-o audio output width mismatch");
            Some(tower)
        } else {
            None
        };
        for i in 0..src.n_audios() {
            let (_, pcm) = src.audio(i, 16000)?;
            let n = crate::minicpmo_audio::token_count(pcm.len());
            anyhow::ensure!(n > 0, "audio is too short for one MiniCPM-o embedding");
            text.push_str("<|audio_start|>");
            text.push_str(&"<unk>".repeat(n));
            text.push_str("<|audio_end|>\n");
            let Some(tower) = &tower else { continue };
            let emb = tower.encode(&pcm)?;
            anyhow::ensure!(emb.len() == n * tower.output_dim(), "MiniCPM-o audio output shape mismatch");
            if let (Some(prefix), 0) = (req.dump_mm, i) {
                dump(&format!("{}_audio.bin", prefix.display()), &emb)?;
            }
            feats.push(MmFeature {
                token_id: PLACEHOLDER,
                emb,
                n,
                grids: vec![],
            });
        }
    }
    Ok((text, feats))
}

pub(crate) fn minicpmo_placeholders(req: &MmRequest, #[cfg(feature = "oxideav")] frames: MmFrames<'_>) -> Result<String> {
    anyhow::ensure!(req.mmproj != crate::pixtral::Mmproj::None, "media input is disabled (mmproj none)");
    let src = Sources::new(req);
    #[cfg(feature = "oxideav")]
    let src = Sources { frames, ..src };
    Ok(prepare_minicpmo(&src, None)?.0)
}

fn prepare_sources(src: &Sources, files: &ModelFiles, text_hidden: usize) -> Result<(String, Vec<MmFeature>)> {
    let args = src.req;
    if args.mmproj == crate::pixtral::Mmproj::None && src.n_images() + src.n_videos() + src.n_audios() > 0 {
        bail!("image input is disabled (mmproj none)");
    }
    if crate::minicpmo::is_model(args.model) {
        return prepare_minicpmo(src, Some(text_hidden));
    }
    if let Some(pc) = crate::pixtral::PixtralConfig::load_with(args.model, &args.mmproj)? {
        return prepare_pixtral(src, files, text_hidden, pc);
    }
    if let Some((ic, side)) = crate::inkling_vision::Inkling2VisionConfig::load_with(args.model, &args.mmproj)? {
        return prepare_inkling(src, files, text_hidden, ic, side);
    }
    if let Some((gc, side)) = crate::glimmer_vision::GlimmerVisionConfig::load_with(args.model, &args.mmproj)? {
        return prepare_glimmer(src, files, text_hidden, gc, side);
    }
    if let Some((gc, side)) = crate::gemma3_vision::Gemma3VisionConfig::load_with(args.model, &args.mmproj)? {
        return prepare_gemma3(src, files, text_hidden, gc, side);
    }
    if args.pan_and_scan && src.n_images() > 0 {
        bail!("pan-and-scan requires Gemma 3 or MiniCPM-o");
    }
    if crate::gguf::is_gguf(args.model) && crate::config::model_type(args.model).is_ok_and(|m| m == "gemma3_text") {
        bail!("no gemma3 mmproj file beside the GGUF model (give one with --mmproj)");
    }
    if let Some((vc, token_id, side)) = crate::deepseek41_vision::load_with(args.model, &args.mmproj)? {
        return prepare_deepseek41(src, files, text_hidden, vc, token_id, side);
    }
    if crate::lfm3_omni::is_omni(args.model) {
        return prepare_lfm3_omni(src, files, text_hidden);
    }
    // (Before Qwen's: GLM-5.4's `vision_config` has Qwen's fields, with a SiLU its loader refuses.)
    if let Some(gc) = crate::glm_loop_vision::GlmVisionConfig::load(args.model)? {
        return prepare_glm_loop(src, files, text_hidden, gc);
    }
    if let Some(qc) = qwen_vision::QwenMmConfig::load_with(args.model, &args.mmproj)? {
        return prepare_qwen(src, files, text_hidden, qc);
    }
    if let Some(vc) = crate::minimax_vl01::Vl01Config::load(args.model)? {
        return prepare_vl01(src, files, text_hidden, vc);
    }
    if crate::config::model_type(args.model).is_ok_and(|m| crate::unlimited_ocr::is_model_type(&m)) {
        return prepare_unlimited_ocr(src, files, text_hidden);
    }
    if crate::config::model_type(args.model).is_ok_and(|m| crate::unlimited_svg::is_model_type(&m)) {
        return prepare_unlimited_svg(src, files, text_hidden);
    }
    // The remaining loader reads a checkpoint folder. A GGUF with no matching
    // projector would otherwise report an error opening model.gguf/config.json.
    if crate::gguf::is_gguf(args.model) && (src.n_images() > 0 || src.n_videos() > 0) {
        bail!(
            "this GGUF has no vision tower. If the model supports images, place its matching mmproj*.gguf \
             beside the model or pass --mmproj FILE"
        );
    }
    let mmc = mm_config::MmConfig::load(args.model)?;
    let mut text = String::new();
    let mut feats = Vec::new();
    if src.n_images() > 0 || src.n_videos() > 0 {
        let vcfg = mmc.vision.clone().context("checkpoint has no vision tower")?;
        let t = Instant::now();
        let tower = vision::VisionTower::load(vcfg, files, text_hidden)?;
        let budget = if args.max_soft_tokens > 0 {
            args.max_soft_tokens
        } else {
            mmc.vision_soft_tokens_per_image
        };
        if !vision::SUPPORTED_SOFT_TOKENS.contains(&budget) {
            bail!("--max-soft-tokens must be one of {:?}", vision::SUPPORTED_SOFT_TOKENS);
        }
        for i in 0..src.n_images() {
            let (what, img) = src.image(i)?;
            let patches = vision::preprocess(&img.data, img.width, img.height, &tower.cfg, budget)?;
            let emb = tower.encode(&patches);
            let n = emb.len() / text_hidden;
            eprintln!(
                "[image {what}: {}x{} -> {}x{} patches -> {} soft tokens, {:.2}s]",
                img.width,
                img.height,
                patches.pw,
                patches.ph,
                n,
                t.elapsed().as_secs_f64()
            );
            if let (Some(prefix), 0) = (args.dump_mm, i) {
                dump(&format!("{}_pixels.bin", prefix.display()), &patches.patches)?;
                dump(&format!("{}_image.bin", prefix.display()), &emb)?;
            }
            text.push_str("<|image>");
            for _ in 0..n {
                text.push_str("<|image|>");
            }
            text.push_str("<image|>");
            feats.push(MmFeature {
                token_id: mmc.image_token_id,
                emb,
                n,
                grids: Vec::new(),
            });
        }
        // Videos: sampled frames through the image tower at the video processor's budget, each
        // as `mm:ss <|image>...<image|>`, separated by spaces.
        let vp = GemmaVideoConfig::load(args.model);
        for i in 0..src.n_videos() {
            let t = Instant::now();
            let num_frames = args.video.max_frames.unwrap_or(vp.num_frames);
            let select = |total: usize, fps: f64| video::sample_uniform(total, fps, args.video.fps, num_frames);
            let (what, clip) = src.video(i, &select)?;
            let frames = clip
                .frames
                .iter()
                .map(|f| vision::preprocess(f, clip.width, clip.height, &tower.cfg, vp.max_soft_tokens))
                .collect::<Result<Vec<_>>>()?;
            if let (Some(prefix), 0) = (args.dump_mm, i) {
                dump(&format!("{}_vpixels.bin", prefix.display()), &frames[0].patches)?;
            }
            // Frames go through the tower in batches of up to ~16k patches.
            let per = frames[0].n.max(1);
            let mut embs = Vec::with_capacity(frames.len());
            for batch in frames.chunks((16384 / per).max(1)) {
                let refs: Vec<&vision::ImagePatches> = batch.iter().collect();
                embs.extend(tower.encode_many(&refs));
            }
            let mut emb = Vec::new();
            let mut parts = Vec::with_capacity(frames.len());
            for (e, secs) in embs.iter().zip(clip.times()) {
                let n = e.len() / text_hidden;
                emb.extend_from_slice(e);
                let s = secs as u64;
                parts.push(format!("{:02}:{:02} <|image>{}<image|>", s / 60, s % 60, "<|video|>".repeat(n)));
            }
            let n = emb.len() / text_hidden;
            eprintln!(
                "[video {what}: {} of {} frames ({}x{}, {:.2} fps) -> {} soft tokens, {:.2}s]",
                clip.frames.len(),
                clip.total,
                clip.width,
                clip.height,
                clip.fps,
                n,
                t.elapsed().as_secs_f64()
            );
            if let (Some(prefix), 0) = (args.dump_mm, i) {
                dump(&format!("{}_video.bin", prefix.display()), &emb)?;
            }
            text.push_str(&parts.join(" "));
            feats.push(MmFeature {
                token_id: mmc.video_token_id,
                emb,
                n,
                grids: Vec::new(),
            });
        }
    }
    if src.n_audios() > 0 {
        let acfg = mmc.audio.clone().context("checkpoint has no audio tower")?;
        let t = Instant::now();
        let tower = audio::AudioTower::load(acfg, files, text_hidden)?;
        for i in 0..src.n_audios() {
            let (what, mut pcm) = src.audio(i, audio::SAMPLE_RATE)?;
            // The reference feature extractor pads the waveform to a multiple of 128 samples.
            let padded = pcm.len().div_ceil(128) * 128;
            pcm.resize(padded, 0.0);
            let frames = audio::num_mel_frames(pcm.len());
            if frames == 0 {
                bail!("{what}: audio too short");
            }
            let mel = audio::mel_features(&pcm);
            let emb = tower.encode(&mel, frames);
            let n = emb.len() / text_hidden;
            eprintln!(
                "[audio {what}: {:.2}s -> {} mel frames -> {} soft tokens, {:.2}s]",
                pcm.len() as f64 / audio::SAMPLE_RATE as f64,
                frames,
                n,
                t.elapsed().as_secs_f64()
            );
            if let (Some(prefix), 0) = (args.dump_mm, i) {
                dump(&format!("{}_mel.bin", prefix.display()), &mel)?;
                dump(&format!("{}_audio.bin", prefix.display()), &emb)?;
            }
            text.push_str("<|audio>");
            for _ in 0..n {
                text.push_str("<|audio|>");
            }
            text.push_str("<audio|>");
            feats.push(MmFeature {
                token_id: mmc.audio_token_id,
                emb,
                n,
                grids: Vec::new(),
            });
        }
    }
    Ok((text, feats))
}

/// Mistral Large 4 (Pixtral) images: each as rows of `[IMG]` placeholders closed by
/// `[IMG_BREAK]` / `[IMG_END]`, the tower's tokens replacing the `[IMG]` ones. A GGUF model reads
/// the tower from the `mmproj` file beside it (or the one `MmRequest::mmproj` names).
fn prepare_pixtral(
    src: &Sources,
    files: &ModelFiles,
    text_hidden: usize,
    pc: crate::pixtral::PixtralConfig,
) -> Result<(String, Vec<MmFeature>)> {
    let args = src.req;
    if src.n_videos() > 0 || src.n_audios() > 0 {
        bail!("this model takes images only (no video or audio)");
    }
    let side = match args.mmproj.file_for(args.model) {
        Some(p) => Some(ModelFiles::open(&p, true)?),
        None if crate::gguf::is_gguf(args.model) => bail!("no mmproj file beside the GGUF model (give one with --mmproj)"),
        None => None,
    };
    let t = Instant::now();
    let tower = crate::pixtral::PixtralTower::load(pc, side.as_ref().unwrap_or(files), text_hidden)?;
    let (mut text, mut feats) = (String::new(), Vec::new());
    for i in 0..src.n_images() {
        // (mistral-common puts a transparent image on white.)
        let (what, img) = match tower.cfg.area_resize {
            true => src.image_over(i, [255; 3])?,
            false => src.image(i)?,
        };
        let px = tower.preprocess(&img.data, img.width, img.height);
        // (Mistral 5's tower, the one with the area filter: its products on a device as the
        // model's own are, `mistral5::with_gpu_exact`.)
        let emb = match tower.cfg.area_resize {
            true => crate::mistral5::with_gpu_exact(|| tower.encode(&px)),
            false => tower.encode(&px),
        };
        let n = emb.len() / text_hidden;
        eprintln!(
            "[image {what}: {}x{} -> {}x{} patches -> {} soft tokens, {:.2}s]",
            img.width,
            img.height,
            px.pw,
            px.ph,
            n,
            t.elapsed().as_secs_f64()
        );
        if let (Some(prefix), 0) = (args.dump_mm, i) {
            dump(&format!("{}_pixels.bin", prefix.display()), &px.patches)?;
            dump(&format!("{}_image.bin", prefix.display()), &emb)?;
        }
        text.push_str(&tower.placeholder(&px));
        feats.push(MmFeature {
            token_id: tower.cfg.image_token_id,
            emb,
            n,
            grids: Vec::new(),
        });
    }
    Ok((text, feats))
}

/// Inkling-2 images: each a user message of placeholders, one per tile of 40 x 40 pixels (the
/// image is not resized), in front of the text.
fn prepare_inkling(
    src: &Sources,
    files: &ModelFiles,
    text_hidden: usize,
    ic: crate::inkling_vision::Inkling2VisionConfig,
    side: Option<std::path::PathBuf>,
) -> Result<(String, Vec<MmFeature>)> {
    let args = src.req;
    if src.n_videos() > 0 || src.n_audios() > 0 {
        bail!("this model takes images only (no video or audio)");
    }
    if side.is_none() && crate::gguf::is_gguf(args.model) {
        bail!("no mmproj file beside the GGUF model (give one with --mmproj)");
    }
    let t = Instant::now();
    // A GGUF model's tower: the mmproj file, under the checkpoint's names.
    let side = match side {
        Some(p) => {
            let mut f = ModelFiles::open(&p, true)?;
            f.rename(crate::inkling_vision::mmproj_name);
            Some(f)
        }
        None => None,
    };
    let tower = crate::inkling_vision::Inkling2Vision::load(ic, side.as_ref().unwrap_or(files), text_hidden)?;
    let (mut text, mut feats) = (String::new(), Vec::new());
    for i in 0..src.n_images() {
        let (what, img) = src.image(i)?;
        let px = tower.preprocess(&img.data, img.width, img.height)?;
        if args.max_soft_tokens > 0 && px.rows * px.cols > args.max_soft_tokens {
            bail!(
                "image {what}: {} tokens ({}x{} pixels in tiles of {}) is over --max-soft-tokens {} (images are not resized)",
                px.rows * px.cols,
                img.width,
                img.height,
                tower.cfg.tile(),
                args.max_soft_tokens
            );
        }
        let emb = tower.encode(&px);
        let n = emb.len() / text_hidden;
        eprintln!(
            "[image {what}: {}x{} -> {}x{} tiles -> {} soft tokens, {:.2}s]",
            img.width,
            img.height,
            px.cols,
            px.rows,
            n,
            t.elapsed().as_secs_f64()
        );
        if let (Some(prefix), 0) = (args.dump_mm, i) {
            dump(&format!("{}_pixels.bin", prefix.display()), &px.patches)?;
            dump(&format!("{}_image.bin", prefix.display()), &emb)?;
        }
        // One user message holding a placeholder per tile.
        text.push_str(crate::chat::InklingChat::IMAGE);
        text.push_str(&crate::chat::InklingChat::IMAGE_TOKEN.repeat(n));
        text.push_str("<|end_message|>");
        feats.push(MmFeature {
            token_id: tower.cfg.image_token_id,
            emb,
            n,
            grids: Vec::new(),
        });
    }
    Ok((text, feats))
}

/// Muse Glimmer images: each `<|image_start|>`, a placeholder per token of its grid and
/// `<|image_end|>`, in front of the message's text. The image is resized to its grid of at
/// most `--max-soft-tokens` tokens (the model's 4096 by default).
fn prepare_glimmer(
    src: &Sources,
    files: &ModelFiles,
    text_hidden: usize,
    gc: crate::glimmer_vision::GlimmerVisionConfig,
    side: Option<std::path::PathBuf>,
) -> Result<(String, Vec<MmFeature>)> {
    use crate::chat::GlimmerChat;
    let args = src.req;
    if src.n_videos() > 0 || src.n_audios() > 0 {
        bail!("this model takes images only here (its video input is not implemented; no audio)");
    }
    if side.is_none() && crate::gguf::is_gguf(args.model) {
        bail!("no mmproj file beside the GGUF model (give one with --mmproj)");
    }
    let t = Instant::now();
    // A GGUF model's tower: the mmproj file, under the checkpoint's names.
    let side = side.map(|p| crate::glimmer_vision::open_mmproj(&p)).transpose()?;
    let tower = crate::glimmer_vision::GlimmerVision::load(gc, side.as_ref().unwrap_or(files), text_hidden)?;
    let loaded = t.elapsed().as_secs_f64();
    if loaded > 0.5 {
        eprintln!("[vision tower read in {loaded:.2}s]");
    }
    let (mut text, mut feats) = (String::new(), Vec::new());
    for i in 0..src.n_images() {
        let t = Instant::now();
        let (what, img) = src.image(i)?;
        let px = tower.preprocess(&img.data, img.width, img.height, args.max_soft_tokens)?;
        let emb = tower.encode(&px);
        let n = emb.len() / text_hidden;
        eprintln!(
            "[image {what}: {}x{} -> {}x{} patches -> {} soft tokens, {:.2}s]",
            img.width,
            img.height,
            px.cols,
            px.rows,
            n,
            t.elapsed().as_secs_f64()
        );
        if let (Some(prefix), 0) = (args.dump_mm, i) {
            dump(&format!("{}_pixels.bin", prefix.display()), &px.patches)?;
            dump(&format!("{}_image.bin", prefix.display()), &emb)?;
        }
        text.push_str(GlimmerChat::IMAGE_START);
        text.push_str(&GlimmerChat::IMAGE_TOKEN.repeat(n));
        text.push_str(GlimmerChat::IMAGE_END);
        feats.push(MmFeature {
            token_id: tower.cfg.image_token_id,
            emb,
            n,
            grids: Vec::new(),
        });
    }
    Ok((text, feats))
}

/// Gemma 3 images: each `<start_of_image>`, its 256 placeholders and `<end_of_image>` in front
/// of the message's text (the chat format puts the blank lines around them,
/// [`crate::chat::Gemma3Chat`]). Every image is resized to the tower's square. With
/// pan-and-scan an elongated image is followed by its crops, each resized so too, in the
/// processor's words ([`crate::gemma3_vision::Gemma3VisionConfig::placeholder_with_crops`]):
/// one feature for the image and its crops.
fn prepare_gemma3(
    src: &Sources,
    files: &ModelFiles,
    text_hidden: usize,
    gc: crate::gemma3_vision::Gemma3VisionConfig,
    side: Option<PathBuf>,
) -> Result<(String, Vec<MmFeature>)> {
    let args = src.req;
    if src.n_videos() > 0 || src.n_audios() > 0 {
        bail!("this model takes images only (no video or audio)");
    }
    if side.is_none() && crate::gguf::is_gguf(args.model) {
        bail!("no mmproj file beside the GGUF model (give one with --mmproj)");
    }
    if args.max_soft_tokens > 0 && args.max_soft_tokens != gc.mm_tokens_per_image {
        bail!(
            "--max-soft-tokens: this model's images are {} tokens each (and as many for each pan-and-scan crop, --pan-and-scan)",
            gc.mm_tokens_per_image
        );
    }
    let t = Instant::now();
    // A GGUF model's tower: the mmproj file, under the checkpoint's names.
    let side = side.map(|p| crate::gemma3_vision::open_mmproj(&p)).transpose()?;
    let tower = crate::gemma3_vision::Gemma3Vision::load(gc, side.as_ref().unwrap_or(files), text_hidden)?;
    let loaded = t.elapsed().as_secs_f64();
    if loaded > 0.5 {
        eprintln!("[vision tower read in {loaded:.2}s]");
    }
    // Every image (and its crops) preprocessed, then through the tower together
    // (`Gemma3Vision::encode_many`).
    let t = Instant::now();
    let mut imgs = Vec::with_capacity(src.n_images());
    let mut pxs = Vec::new();
    for i in 0..src.n_images() {
        let (what, img) = src.image(i)?;
        let crops = match args.pan_and_scan {
            true => crate::gemma3_vision::pan_and_scan_crops(img.width, img.height),
            false => Vec::new(),
        };
        pxs.push(tower.preprocess(&img.data, img.width, img.height)?);
        for &c in &crops {
            pxs.push(tower.preprocess(&crate::gemma3_vision::crop_rgb(&img.data, img.width, c), c.2, c.3)?);
        }
        imgs.push((what, img.width, img.height, crops.len()));
    }
    let mut embs = tower.encode_many(&pxs.iter().collect::<Vec<_>>()).into_iter();
    let secs = t.elapsed().as_secs_f64();
    let total = pxs.len();
    let mut pxs = pxs.into_iter();
    let (mut text, mut feats) = (String::new(), Vec::new());
    for (i, (what, w, h, crops)) in imgs.into_iter().enumerate() {
        let emb: Vec<f32> = embs.by_ref().take(1 + crops).flatten().collect();
        let px: Vec<f32> = pxs.by_ref().take(1 + crops).flat_map(|p| p.patches).collect();
        let n = emb.len() / text_hidden;
        let s = tower.cfg.image_size;
        if i == 0 && total > 1 {
            eprintln!("[{total} images through the tower together, {secs:.2}s]");
        }
        eprintln!(
            "[image {what}: {w}x{h} -> {s}x{s}{} -> {n} soft tokens{}]",
            if crops > 0 {
                format!(" and {crops} pan-and-scan crops")
            } else {
                String::new()
            },
            if total > 1 { String::new() } else { format!(", {secs:.2}s") }
        );
        if let (Some(prefix), 0) = (args.dump_mm, i) {
            dump(&format!("{}_pixels.bin", prefix.display()), &px)?;
            dump(&format!("{}_image.bin", prefix.display()), &emb)?;
        }
        text.push_str(&tower.cfg.placeholder_with_crops(crops));
        feats.push(MmFeature {
            token_id: tower.cfg.image_token_id,
            emb,
            n,
            grids: Vec::new(),
        });
    }
    Ok((text, feats))
}

/// DeepSeek V4.1 images: each a run of placeholders, one per position of its span (start, the
/// rows of the grid each closed by a newline, end: the tower gives the embeddings of them all),
/// followed by a blank line as the reference encoder joins content blocks, in front of the text.
fn prepare_deepseek41(
    src: &Sources,
    files: &ModelFiles,
    text_hidden: usize,
    vc: crate::config::Ds41VisionConfig,
    token_id: u32,
    side: Option<PathBuf>,
) -> Result<(String, Vec<MmFeature>)> {
    use crate::deepseek41_vision as dv;
    let args = src.req;
    if src.n_videos() > 0 || src.n_audios() > 0 {
        bail!("this model takes images only (no video or audio)");
    }
    let t = Instant::now();
    // A GGUF model's tower: the mmproj file, under the checkpoint's names.
    let side = match side {
        Some(p) => Some(dv::open_mmproj(&p)?),
        None => None,
    };
    let tower = dv::DeepSeek41Vision::load(vc, side.as_ref().unwrap_or(files), text_hidden)?;
    let (mut text, mut feats) = (String::new(), Vec::new());
    for i in 0..src.n_images() {
        let (what, img) = src.image(i)?;
        let px = tower.preprocess(&img.data, img.width, img.height, args.max_soft_tokens)?;
        let emb = tower.encode(&px);
        let n = emb.len() / text_hidden;
        eprintln!(
            "[image {what}: {}x{} -> {}x{} pixels, {}x{} patches -> {}x{} cells, {} positions, {:.2}s]",
            img.width,
            img.height,
            px.plan.width,
            px.plan.height,
            px.n_vit_w,
            px.n_vit_h,
            px.plan.n_llm_w,
            px.plan.n_llm_h,
            n,
            t.elapsed().as_secs_f64()
        );
        if let (Some(prefix), 0) = (args.dump_mm, i) {
            dump(&format!("{}_pixels.bin", prefix.display()), &px.patches)?;
            dump(&format!("{}_image.bin", prefix.display()), &emb)?;
        }
        text.push_str(&dv::IMAGE_PLACEHOLDER.repeat(n));
        text.push_str("\n\n");
        feats.push(MmFeature {
            token_id,
            emb,
            n,
            grids: Vec::new(),
        });
    }
    Ok((text, feats))
}

/// GLM-5.4: each image through the tower, as `<|begin_of_image|>`, one `<|image|>` per merged
/// token, `<|end_of_image|>` (what the chat template and the processor write), placed with
/// MRoPE (`grids`).
fn prepare_glm_loop(
    src: &Sources,
    files: &ModelFiles,
    text_hidden: usize,
    vc: crate::glm_loop_vision::GlmVisionConfig,
) -> Result<(String, Vec<MmFeature>)> {
    use crate::glm_loop_vision as gv;
    let args = src.req;
    if src.n_audios() > 0 {
        bail!("GLM-5.4 takes images and videos (no audio)");
    }
    if vc.out_hidden_size != text_hidden {
        bail!(
            "GLM-5.4: the vision tower's width {} is not the text model's {text_hidden}",
            vc.out_hidden_size
        );
    }
    let t = Instant::now();
    let tower = gv::GlmVisionTower::load(vc.clone(), files)?;
    let (mut text, mut feats) = (String::new(), Vec::new());
    for i in 0..src.n_images() {
        let (what, img) = src.image(i)?;
        let px = gv::preprocess_image(&img.data, img.width, img.height, &vc, args.max_soft_tokens)?;
        let emb = tower.encode(&px);
        let n = emb.len() / text_hidden;
        let m = vc.spatial_merge_size;
        let (gh, gw) = (px.grid.1 / m, px.grid.2 / m);
        eprintln!(
            "[image {what}: {}x{} -> {}x{} patches -> {} tokens, {:.2}s]",
            img.width,
            img.height,
            px.grid.2,
            px.grid.1,
            n,
            t.elapsed().as_secs_f64()
        );
        if let (Some(prefix), 0) = (args.dump_mm, i) {
            dump(&format!("{}_pixels.bin", prefix.display()), &px.data)?;
            dump(&format!("{}_image.bin", prefix.display()), &emb)?;
        }
        text.push_str(vc.image_start);
        text.push_str(&"<|image|>".repeat(n));
        text.push_str(vc.image_end);
        feats.push(MmFeature {
            token_id: vc.image_token_id,
            emb,
            n,
            grids: vec![(gh, gw)],
        });
    }
    // Videos: frames sampled at the processor's rate (2 a second), pairs of frames through the
    // tower; each pair written as an image followed by its first frame's time
    // (`Glm5NextProcessor.replace_video_token`), the whole between `<|begin_of_video|>` and
    // `<|end_of_video|>` (the template's).
    for i in 0..src.n_videos() {
        let t = Instant::now();
        let target = args.video.fps.unwrap_or(vc.video_fps);
        let max_frames = args.video.max_frames.unwrap_or(vc.video_max_frames);
        let select = |total: usize, fps: f64| gv::sample_frames(total, fps, target, max_frames);
        let (what, clip) = src.video(i, &select)?;
        let refs: Vec<&[u8]> = clip.frames.iter().map(|f| f.as_slice()).collect();
        let px = gv::preprocess_video(&refs, clip.width, clip.height, &vc, args.max_soft_tokens)?;
        let emb = tower.encode(&px);
        let n = emb.len() / text_hidden;
        let m = vc.spatial_merge_size;
        let (gt, gh, gw) = (px.grid.0, px.grid.1 / m, px.grid.2 / m);
        let times = clip.times();
        text.push_str("<|begin_of_video|>");
        for g in 0..gt {
            let secs = times.get(2 * g).or(times.last()).copied().unwrap_or(0.0);
            text.push_str(vc.image_start);
            text.push_str(&"<|image|>".repeat(gh * gw));
            text.push_str(vc.image_end);
            text.push_str(&format!("{secs:.1} seconds"));
        }
        text.push_str("<|end_of_video|>");
        eprintln!(
            "[video {what}: {} of {} frames ({}x{}, {:.2} fps) -> {gt} x {gh}x{gw} tokens, {:.2}s]",
            clip.frames.len(),
            clip.total,
            clip.width,
            clip.height,
            clip.fps,
            t.elapsed().as_secs_f64()
        );
        feats.push(MmFeature {
            token_id: vc.image_token_id,
            emb,
            n,
            grids: vec![(gh, gw); gt],
        });
    }
    Ok((text, feats))
}

/// The placeholders [`prepare`] writes for the images of a DeepSeek V4.1 request, without
/// running the tower: the positions of an image's span follow from its size alone
/// ([`crate::deepseek41_vision::plan`]: the patch size, the merge ratio and the budget of the
/// model's vision config, or `max_soft_tokens`), so each file is decoded for its size and
/// nothing more. None for another model (or a V4.1 checkpoint without a tower).
pub fn deepseek41_placeholders(req: &MmRequest) -> Result<Option<String>> {
    use crate::deepseek41_vision as dv;
    let Some((vc, _, _)) = dv::load_with(req.model, &req.mmproj)? else {
        return Ok(None);
    };
    if !req.videos.is_empty() || !req.audios.is_empty() {
        bail!("this model takes images only (no video or audio)");
    }
    let src = Sources::new(req);
    let mut text = String::new();
    for i in 0..src.n_images() {
        let (_, img) = src.image(i)?;
        let n = dv::plan(&vc, img.width, img.height, req.max_soft_tokens)?.tokens();
        text.push_str(&dv::IMAGE_PLACEHOLDER.repeat(n));
        text.push_str("\n\n");
    }
    Ok(Some(text))
}

fn dump(path: &str, v: &[f32]) -> Result<()> {
    let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    std::fs::write(path, b).with_context(|| format!("write {path}"))
}

/// LFM3-Omni: images through the LFM3 vision tower, audio through the audio encoder, each as a
/// run of placeholders between `<|vision_start|>` and `<|vision_end|>` (see `crate::lfm3_omni`).
fn prepare_lfm3_omni(src: &Sources, files: &ModelFiles, text_hidden: usize) -> Result<(String, Vec<MmFeature>)> {
    use crate::lfm3_omni as omni;
    let args = src.req;
    if src.n_videos() > 0 {
        bail!("video input is not supported for LFM3-Omni yet (images and audio are)");
    }
    let (mut text, mut feats) = (String::new(), Vec::new());
    if src.n_images() == 0 && src.n_audios() == 0 {
        return Ok((text, feats));
    }
    let cfg = omni::OmniConfig::load(args.model)?;
    if src.n_images() > 0 {
        let t = Instant::now();
        let tower = omni::vision::VisionTower::load(omni::vision::VisionConfig::from_json(&cfg.raw)?, files, text_hidden)?;
        let pc = qwen_vision::ProcessorConfig::load(args.model, false);
        let unit = pc.patch_size * pc.merge_size;
        for i in 0..src.n_images() {
            let (what, img) = src.image(i)?;
            let px = qwen_vision::preprocess_image(&img.data, img.width, img.height, &pc, args.max_soft_tokens * unit * unit)?;
            let emb = tower.encode(&px);
            let n = emb.len() / text_hidden;
            eprintln!(
                "[image {what}: {}x{} -> {}x{} patches -> {n} tokens, {:.2}s]",
                img.width,
                img.height,
                px.grid.2,
                px.grid.1,
                t.elapsed().as_secs_f64()
            );
            if let (Some(prefix), 0) = (args.dump_mm, i) {
                dump(&format!("{}_pixels.bin", prefix.display()), &px.data)?;
                dump(&format!("{}_features.bin", prefix.display()), &tower.features(&px))?;
                dump(&format!("{}_image.bin", prefix.display()), &emb)?;
            }
            text.push_str(&omni::image_placeholder(n));
            feats.push(MmFeature {
                token_id: cfg.image_token_id,
                emb,
                n,
                grids: Vec::new(),
            });
        }
    }
    if src.n_audios() > 0 {
        let t = Instant::now();
        let fc = omni::audio::FeatureConfig::load(args.model)?;
        let ec = omni::audio::EncoderConfig::from_json(&cfg.raw["audio_encoder_config"])?;
        let enc = omni::audio::AudioEncoder::load(ec, files, text_hidden)?;
        for i in 0..src.n_audios() {
            let (what, pcm) = src.audio(i, omni::audio::SAMPLE_RATE)?;
            let mel = omni::audio::log_mel(&pcm, &fc);
            let frames = mel.len() / fc.n_mels;
            let emb = enc.encode(&mel, frames);
            let n = emb.len() / text_hidden;
            eprintln!(
                "[audio {what}: {:.2}s -> {frames} frames -> {n} tokens, {:.2}s]",
                pcm.len() as f64 / omni::audio::SAMPLE_RATE as f64,
                t.elapsed().as_secs_f64()
            );
            if let (Some(prefix), 0) = (args.dump_mm, i) {
                dump(&format!("{}_mel.bin", prefix.display()), &mel)?;
                dump(
                    &format!("{}_audio_features.bin", prefix.display()),
                    &enc.encode_features(&mel, frames).0,
                )?;
                dump(&format!("{}_audio.bin", prefix.display()), &emb)?;
            }
            text.push_str(&omni::audio_placeholder(n));
            feats.push(MmFeature {
                token_id: cfg.audio_token_id,
                emb,
                n,
                grids: Vec::new(),
            });
        }
    }
    Ok((text, feats))
}

/// Gemma 4's video processor settings (`processor_config.json`'s `video_processor`).
struct GemmaVideoConfig {
    num_frames: usize,
    max_soft_tokens: usize,
}

impl GemmaVideoConfig {
    fn load(dir: &Path) -> Self {
        let v: Option<serde_json::Value> = crate::fsx::read(&dir.join("processor_config.json"))
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok());
        let vp = v.as_ref().and_then(|v| v.get("video_processor"));
        let int = |k: &str, d: usize| vp.and_then(|v| v.get(k)).and_then(|x| x.as_u64()).map_or(d, |x| x as usize);
        Self {
            num_frames: int("num_frames", 32),
            max_soft_tokens: int("max_soft_tokens", 70),
        }
    }
}

/// MiniMax-VL-01 attachments: `<image>` per packed feature (see `crate::minimax_vl01`).
fn prepare_vl01(
    src: &Sources,
    files: &ModelFiles,
    text_hidden: usize,
    vc: crate::minimax_vl01::Vl01Config,
) -> Result<(String, Vec<MmFeature>)> {
    if src.n_audios() > 0 || src.n_videos() > 0 {
        bail!("MiniMax-VL-01 takes images only");
    }
    let (mut text, mut feats) = (String::new(), Vec::new());
    if src.n_images() == 0 {
        return Ok((text, feats));
    }
    if vc.text_hidden != text_hidden {
        bail!(
            "vision projector output {} does not match the text model's {text_hidden}",
            vc.text_hidden
        );
    }
    let t = Instant::now();
    let tower = crate::minimax_vl01::Vl01Tower::load(vc.clone(), files)?;
    for i in 0..src.n_images() {
        let (what, img) = src.image(i)?;
        let (views, tiles) = crate::minimax_vl01::preprocess(&vc, &img.data, img.width, img.height);
        let emb = tower.encode(&views, tiles, img.width, img.height);
        let n = emb.len() / text_hidden;
        debug_assert_eq!(n, vc.tokens(img.width, img.height));
        eprintln!(
            "[image {what}: {}x{} -> {} views ({}x{} tiles) -> {n} tokens, {:.2}s]",
            img.width,
            img.height,
            views.len(),
            tiles.0,
            tiles.1,
            t.elapsed().as_secs_f64()
        );
        if let (Some(prefix), 0) = (src.req.dump_mm, i) {
            let px: Vec<f32> = views.concat();
            dump(&format!("{}_pixels.bin", prefix.display()), &px)?;
            dump(&format!("{}_image.bin", prefix.display()), &emb)?;
        }
        text.push_str(&"<image>".repeat(n));
        feats.push(MmFeature {
            token_id: vc.image_token_id,
            emb,
            n,
            grids: Vec::new(),
        });
    }
    Ok((text, feats))
}

/// Unlimited-OCR-2 pages: `<PAGE>` and an `<image>` per packed feature for every image (see
/// `crate::unlimited_ocr`). One page alone is also cut into tiles, several are global views only
/// (`infer()`'s automatic mode); an image token budget below a page's tokens with tiles
/// (`max_soft_tokens`) keeps the global view only.
fn prepare_unlimited_ocr(src: &Sources, files: &ModelFiles, text_hidden: usize) -> Result<(String, Vec<MmFeature>)> {
    use crate::unlimited_ocr as uo;
    if src.n_audios() > 0 || src.n_videos() > 0 {
        bail!("Unlimited-OCR takes images only");
    }
    let (mut text, mut feats) = (String::new(), Vec::new());
    if src.n_images() == 0 {
        return Ok((text, feats));
    }
    let cfg = uo::OcrConfig::load(src.req.model)?;
    let tower = uo::OcrTower::load(files, text_hidden)?;
    let budget = src.req.max_soft_tokens;
    for i in 0..src.n_images() {
        let t = Instant::now();
        let (what, img) = src.image(i)?;
        let mut page = uo::preprocess(&img.data, img.width, img.height, src.n_images() == 1)?;
        if budget > 0 && page.tokens() > budget {
            page = uo::preprocess(&img.data, img.width, img.height, false)?;
        }
        let mut global = Vec::new();
        let emb = tower.encode(&page, Some(&mut global));
        let n = page.tokens();
        eprintln!(
            "[image {what}: {}x{} -> a 1024x1024 view and {}x{} tiles of 640 -> {n} tokens, {:.2}s]",
            img.width,
            img.height,
            if page.tiles.is_empty() { 0 } else { page.grid.0 },
            if page.tiles.is_empty() { 0 } else { page.grid.1 },
            t.elapsed().as_secs_f64()
        );
        if let (Some(prefix), 0) = (src.req.dump_mm, i) {
            let mut px = page.global.clone();
            page.tiles.iter().for_each(|t| px.extend_from_slice(t));
            dump(&format!("{}_pixels.bin", prefix.display()), &px)?;
            dump(&format!("{}_features.bin", prefix.display()), &global)?;
            dump(&format!("{}_image.bin", prefix.display()), &emb)?;
        }
        text.push_str(uo::PAGE);
        text.push_str(&uo::IMAGE.repeat(n));
        feats.push(MmFeature {
            token_id: cfg.image_token_id,
            emb,
            n,
            grids: Vec::new(),
        });
    }
    Ok((text, feats))
}

/// Unlimited-SVG's image: an `<image>` per packed feature of its 2048x2048 view (see
/// `crate::unlimited_svg`).
fn prepare_unlimited_svg(src: &Sources, files: &ModelFiles, text_hidden: usize) -> Result<(String, Vec<MmFeature>)> {
    use crate::{unlimited_ocr as uo, unlimited_svg as us};
    if src.n_audios() > 0 || src.n_videos() > 0 {
        bail!("Unlimited-SVG takes an image only");
    }
    match src.n_images() {
        0 => return Ok(Default::default()),
        1 => {}
        n => bail!("Unlimited-SVG takes one image per request ({n} given)"),
    }
    let cfg = uo::OcrConfig::load(src.req.model)?;
    let tower = uo::OcrTower::load(files, text_hidden)?;
    let t = Instant::now();
    // Transparent pixels onto white, as the model card does (they would be black otherwise).
    let (what, img) = src.image_over(0, [255; 3])?;
    let page = us::preprocess(&img.data, img.width, img.height)?;
    let mut global = Vec::new();
    let emb = tower.encode(&page, Some(&mut global));
    let n = page.tokens();
    eprintln!(
        "[image {what}: {}x{} -> a {side}x{side} view -> {n} tokens, {:.2}s]",
        img.width,
        img.height,
        t.elapsed().as_secs_f64(),
        side = page.side
    );
    if let Some(prefix) = src.req.dump_mm {
        dump(&format!("{}_pixels.bin", prefix.display()), &page.global)?;
        dump(&format!("{}_features.bin", prefix.display()), &global)?;
        dump(&format!("{}_image.bin", prefix.display()), &emb)?;
    }
    let feat = MmFeature {
        token_id: cfg.image_token_id,
        emb,
        n,
        grids: Vec::new(),
    };
    Ok((uo::IMAGE.repeat(n), vec![feat]))
}

/// Qwen3.5-family attachments: `<|vision_start|><|image_pad|>...<|vision_end|>` per image, and per
/// video `<|vision_start|>` + `<t seconds><|vision_start|><|video_pad|>...<|vision_end|>` per
/// temporal patch + `<|vision_end|>` (the chat template's placeholder expanded by
/// `Qwen3VLProcessor`).
fn prepare_qwen(src: &Sources, files: &ModelFiles, text_hidden: usize, qc: qwen_vision::QwenMmConfig) -> Result<(String, Vec<MmFeature>)> {
    let args = src.req;
    if src.n_audios() > 0 {
        bail!("this model takes no audio input");
    }
    let mut text = String::new();
    let mut feats = Vec::new();
    if src.n_images() == 0 && src.n_videos() == 0 {
        return Ok((text, feats));
    }
    if qc.vision.out_hidden_size != text_hidden {
        bail!(
            "vision tower output {} does not match the text model's {text_hidden}",
            qc.vision.out_hidden_size
        );
    }
    let t = Instant::now();
    let side = qc.open_mmproj()?;
    let tower = qwen_vision::QwenVisionTower::load(qc.vision.clone(), side.as_ref().unwrap_or(files))?;
    let m = qc.vision.spatial_merge_size;
    let unit = qc.image.patch_size * m;
    let mut max_pixels = args.max_soft_tokens * unit * unit;
    if qc.vision.minimax_m3 {
        // MiniMax M3 was trained on images of at most its processor's budget.
        max_pixels = max_pixels.min(qc.image.max_pixels);
    }
    for i in 0..src.n_images() {
        let (what, img) = src.image(i)?;
        let (px, ph, feat) = qwen_image(&tower, &qc, text_hidden, &img, max_pixels, &what, t)?;
        if let (Some(prefix), 0) = (args.dump_mm, i) {
            dump(&format!("{}_pixels.bin", prefix.display()), &px.data)?;
            dump(&format!("{}_image.bin", prefix.display()), &feat.emb)?;
        }
        text.push_str(&ph);
        feats.push(feat);
    }
    let vp = &qc.video;
    if src.n_videos() > 0 && qc.vision.minimax_m3 {
        bail!("video input is not supported for MiniMax M3 yet (images are)");
    }
    if src.n_videos() > 0 && qc.vision.is_qwen25() {
        bail!("video input is not supported for Qwen2-VL / Qwen2.5-VL checkpoints yet (images are)");
    }
    for i in 0..src.n_videos() {
        let t1 = Instant::now();
        let fps = args.video.fps.unwrap_or(vp.fps);
        let max_frames = args.video.max_frames.unwrap_or(vp.max_frames);
        let select = |total: usize, vfps: f64| video::sample_qwen(total, vfps, fps, vp.min_frames.min(max_frames), max_frames);
        let (what, clip) = src.video(i, &select)?;
        let refs: Vec<&[u8]> = clip.frames.iter().map(|f| f.as_slice()).collect();
        let px = qwen_vision::preprocess_video(&refs, clip.width, clip.height, vp)?;
        let emb = tower.encode(&px);
        let (gt, gh, gw) = px.grid;
        let n = emb.len() / text_hidden;
        let per = (gh / m) * (gw / m);
        let times = qwen_vision::temporal_patch_times_of(&clip.times(), vp.temporal_patch_size);
        eprintln!(
            "[video {what}: {} of {} frames ({}x{}, {:.2} fps) -> {gt}x{gw}x{gh} patches -> {n} tokens, {:.2}s]",
            clip.frames.len(),
            clip.total,
            clip.width,
            clip.height,
            clip.fps,
            t1.elapsed().as_secs_f64()
        );
        if let (Some(prefix), 0) = (args.dump_mm, i) {
            dump(&format!("{}_vpixels.bin", prefix.display()), &px.data)?;
            dump(&format!("{}_video.bin", prefix.display()), &emb)?;
        }
        text.push_str("<|vision_start|>");
        for &secs in &times {
            text.push_str(&format!("<{secs:.1} seconds><|vision_start|>"));
            text.push_str(&"<|video_pad|>".repeat(per));
            text.push_str("<|vision_end|>");
        }
        text.push_str("<|vision_end|>");
        feats.push(MmFeature {
            token_id: qc.video_token_id,
            emb,
            n,
            grids: vec![(gh / m, gw / m); gt],
        });
    }
    Ok((text, feats))
}

/// One Qwen image through the tower: its pixels, its placeholder text
/// (`<|vision_start|><|image_pad|>...<|vision_end|>`) and its feature.
fn qwen_image(
    tower: &qwen_vision::QwenVisionTower,
    qc: &qwen_vision::QwenMmConfig,
    text_hidden: usize,
    img: &RgbImage,
    max_pixels: usize,
    what: &str,
    t: Instant,
) -> Result<(qwen_vision::Pixels, String, MmFeature)> {
    let m = qc.vision.spatial_merge_size;
    let px = qwen_vision::preprocess_image(&img.data, img.width, img.height, &qc.image, max_pixels)?;
    let t1 = Instant::now();
    let emb = tower.encode(&px);
    let (_, gh, gw) = px.grid;
    let n = emb.len() / text_hidden;
    eprintln!(
        "[image {what}: {}x{} -> {}x{} patches -> {} tokens, tower {:.2}s, {:.2}s]",
        img.width,
        img.height,
        gw,
        gh,
        n,
        t1.elapsed().as_secs_f64(),
        t.elapsed().as_secs_f64()
    );
    let [start, pad, end] = qc.markers;
    let text = format!("{start}{}{end}", pad.repeat(n));
    let feat = MmFeature {
        token_id: qc.image_token_id,
        emb,
        n,
        grids: vec![(gh / m, gw / m)],
    };
    Ok((px, text, feat))
}

/// Images for a Qwen3.5-family vision checkpoint in `model` (or a GGUF model with the mmproj file
/// beside it): per image, its placeholder text
/// (`<|vision_start|><|image_pad|>...<|vision_end|>`, to place anywhere in a prompt) and its
/// feature. `max_soft_tokens` as in [`MmRequest`]. For prompts that are not chat turns (typed
/// decisions).
pub fn encode_rgb_images(
    model: &Path,
    files: &ModelFiles,
    text_hidden: usize,
    images: &[RgbImage],
    max_soft_tokens: usize,
) -> Result<Vec<(String, MmFeature)>> {
    let Some(qc) = qwen_vision::QwenMmConfig::load_with(model, &crate::pixtral::Mmproj::Auto)? else {
        return encode_rgb_images_gemma(model, files, text_hidden, images, max_soft_tokens);
    };
    if qc.vision.out_hidden_size != text_hidden {
        bail!(
            "vision tower output {} does not match the text model's {text_hidden}",
            qc.vision.out_hidden_size
        );
    }
    let t = Instant::now();
    let side = qc.open_mmproj()?;
    let tower = qwen_vision::QwenVisionTower::load(qc.vision.clone(), side.as_ref().unwrap_or(files)).context("load the vision tower")?;
    let unit = qc.image.patch_size * qc.vision.spatial_merge_size;
    let mut out = Vec::with_capacity(images.len());
    for (i, img) in images.iter().enumerate() {
        let (_, text, feat) = qwen_image(
            &tower,
            &qc,
            text_hidden,
            img,
            max_soft_tokens * unit * unit,
            &(i + 1).to_string(),
            t,
        )?;
        out.push((text, feat));
    }
    Ok(out)
}

/// Whether `model` is a Gemma 4 checkpoint folder with its vision tower.
pub fn has_gemma_vision(model: &Path) -> bool {
    model.is_dir() && mm_config::MmConfig::load(model).is_ok_and(|m| m.vision.is_some())
}

/// [`encode_rgb_images`] for Gemma 4: each image as `<|image>`, one `<|image|>` per soft token
/// (budget `max_soft_tokens`, 0 for the processor's default), `<image|>`.
fn encode_rgb_images_gemma(
    model: &Path,
    files: &ModelFiles,
    text_hidden: usize,
    images: &[RgbImage],
    max_soft_tokens: usize,
) -> Result<Vec<(String, MmFeature)>> {
    let mmc = mm_config::MmConfig::load(model)?;
    let vcfg = mmc
        .vision
        .clone()
        .with_context(|| format!("{}: no vision tower (config.json has no vision_config)", model.display()))?;
    let tower = vision::VisionTower::load(vcfg, files, text_hidden).context("load the vision tower")?;
    let budget = if max_soft_tokens > 0 {
        max_soft_tokens
    } else {
        mmc.vision_soft_tokens_per_image
    };
    if !vision::SUPPORTED_SOFT_TOKENS.contains(&budget) {
        bail!("max_soft_tokens must be one of {:?}", vision::SUPPORTED_SOFT_TOKENS);
    }
    let mut out = Vec::with_capacity(images.len());
    for img in images {
        let patches = vision::preprocess(&img.data, img.width, img.height, &tower.cfg, budget)?;
        let emb = tower.encode(&patches);
        let n = emb.len() / text_hidden;
        let text = format!("<|image>{}<image|>", "<|image|>".repeat(n));
        out.push((
            text,
            MmFeature {
                token_id: mmc.image_token_id,
                emb,
                n,
                grids: Vec::new(),
            },
        ));
    }
    Ok(out)
}

/// [`encode_rgb_images`] for encoded images (PNG, JPEG, WebP, GIF, BMP bytes; `media` feature).
pub fn encode_images(
    model: &Path,
    files: &ModelFiles,
    text_hidden: usize,
    images: &[Vec<u8>],
    max_soft_tokens: usize,
) -> Result<Vec<(String, MmFeature)>> {
    let rgb = decode_images(images)?;
    encode_rgb_images(model, files, text_hidden, &rgb, max_soft_tokens)
}

/// Decodes encoded images (PNG, JPEG, WebP, GIF, BMP; the `media` feature).
pub fn decode_images(images: &[Vec<u8>]) -> Result<Vec<RgbImage>> {
    decode_image_bytes(images)
}

/// Shared by owned inputs and multipart uploads borrowed from the HTTP body.
pub(crate) fn decode_image_bytes(images: &[impl AsRef<[u8]>]) -> Result<Vec<RgbImage>> {
    #[cfg(feature = "media")]
    {
        let media = crate::media::Media::new();
        images
            .iter()
            .enumerate()
            .map(|(i, b)| media.decode_image(b.as_ref()).with_context(|| format!("image {}", i + 1)))
            .collect()
    }
    #[cfg(not(feature = "media"))]
    {
        if images.is_empty() {
            return Ok(Vec::new());
        }
        bail!("built without the `media` feature: encoded images cannot be decoded")
    }
}

/// Maps placeholder token positions in `ids` to soft-token embeddings, in attachment order.
pub fn overrides(ids: &[u32], feats: &[MmFeature], hidden: usize) -> Result<Vec<(usize, Vec<f32>)>> {
    let mut out = Vec::new();
    let mut cursor = 0usize;
    for f in feats {
        let mut k = 0;
        while k < f.n {
            let pos = ids[cursor..]
                .iter()
                .position(|&t| t == f.token_id)
                .context("fewer placeholder tokens than soft tokens")?
                + cursor;
            out.push((pos, f.emb[k * hidden..(k + 1) * hidden].to_vec()));
            cursor = pos + 1;
            k += 1;
        }
    }
    Ok(out)
}

/// The identity of each soft token of `feats` at its position in `ids`, as [`overrides`] places
/// them: a hash of its attachment's embeddings and its row in them (see
/// [`crate::snapshot::MediaMarks`]).
pub fn soft_token_marks(ids: &[u32], feats: &[MmFeature]) -> Result<crate::snapshot::MediaMarks> {
    let mut out = Vec::new();
    let mut cursor = 0usize;
    for f in feats {
        // SAFETY: f32 has no padding and every bit pattern is a valid byte.
        let bytes = unsafe { std::slice::from_raw_parts(f.emb.as_ptr() as *const u8, f.emb.len() * 4) };
        let h = crate::snapshot::hash_fast(bytes) ^ (u64::from(f.token_id) << 32) ^ f.n as u64;
        for k in 0..f.n {
            let pos = ids[cursor..]
                .iter()
                .position(|&t| t == f.token_id)
                .context("fewer placeholder tokens than soft tokens")?
                + cursor;
            out.push((pos, (h ^ k as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(23)));
            cursor = pos + 1;
        }
    }
    Ok(out)
}

/// Qwen M-RoPE: `(position in ids, rows, cols)` of each run of placeholder tokens (see
/// `MmFeature::grids`), to declare with `QwenSession::add_vision_span` before the prefill.
pub fn vision_spans(ids: &[u32], feats: &[MmFeature]) -> Result<Vec<(usize, usize, usize)>> {
    let mut out = Vec::new();
    let mut cursor = 0usize;
    for f in feats {
        // MiniCPM-o may have audio placeholders before a later image in
        // the same conversation. They share an id but only images use M-RoPE.
        if f.grids.is_empty() && f.token_id == crate::minicpmo::PLACEHOLDER {
            for _ in 0..f.n {
                cursor += ids[cursor..]
                    .iter()
                    .position(|&t| t == f.token_id)
                    .context("missing audio placeholder")?
                    + 1;
            }
        }
        for &(gh, gw) in &f.grids {
            let pos = ids[cursor..]
                .iter()
                .position(|&t| t == f.token_id)
                .context("fewer placeholder tokens than vision tokens")?
                + cursor;
            let run = gh * gw;
            if pos + run > ids.len() || ids[pos..pos + run].iter().any(|&t| t != f.token_id) {
                bail!("vision placeholder run at {pos} is shorter than {run} tokens");
            }
            out.push((pos, gh, gw));
            cursor = pos + run;
        }
    }
    Ok(out)
}

/// Prepares a prompt's attachments for a prefill at the session's current position: declares
/// the vision spans (Qwen M-RoPE) on `sess` and returns the embedding overrides for
/// `generate::prefill`.
pub fn bind<M: crate::generate::TextLm + ?Sized>(
    model: &M,
    sess: &mut M::Sess,
    ids: &[u32],
    feats: &[MmFeature],
) -> Result<Vec<(usize, Vec<f32>)>> {
    if feats.is_empty() {
        return Ok(Vec::new());
    }
    let base = model.session_len(sess);
    for (p, gh, gw) in vision_spans(ids, feats)? {
        model.add_vision_span(sess, base + p, gh, gw);
    }
    overrides(ids, feats, model.hidden_size())
}
