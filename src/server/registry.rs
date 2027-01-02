//! The whitelist's models: kind detection, lazy loading, one request at a time per model, and
//! least-recently-used unloading under the memory budget.

use super::activity;
use super::capabilities::Tasks;
use super::{ApiError, ApiResult, ModelSpec};
use crate::engine::{Engine, EngineOptions, EnginePool, Message, PoolGuard};
use crate::gigaam::config::cdn_name;
use crate::hunyuan_world::{self, Mode as WorldMode};
use crate::model::Quant;
use anyhow::{Context, Result, bail};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

fn external_runtime(source: &str) -> bool {
    [crate::neutrino::REPO, crate::joi::REPO, crate::skycua::REPO]
        .iter()
        .any(|repo| source.eq_ignore_ascii_case(repo))
}

/// What a model does (which endpoints take it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Kind {
    /// Text generation: `/v1/chat/completions`, `/v1/completions`.
    Chat,
    /// Document scoring: `/v1/rerank`.
    Rerank,
    /// `/v1/embeddings`.
    Embedding,
    /// `/v1/images/generations`, `/v1/images/edits`.
    Image,
    /// Speech to text: `/v1/audio/transcriptions`, `/v1/audio/translations`.
    Transcription,
    /// Text to speech: `/v1/audio/speech` (and Haru's speech to speech: `/v1/chat/completions`
    /// with `modalities: ["text", "audio"]`).
    Speech,
    /// Video generation (MiniMax-H3): `/v1/videos`, an asynchronous job.
    Video,
    /// Voice isolation (Inworld Voice Isolator): `/v1/audio/isolations`.
    Isolation,
    /// Monocular depth (Depth Pro 2): `/v1/images/depth`.
    Depth,
    /// Text-guided instance masks from a still image.
    Segmentation,
    /// OCR (OCRia-nano-1): `/v1/ocr`.
    Ocr,
    /// Screenshot and task to a proposed action plan: `/v1/cua/act`.
    ComputerUse,
    /// Instrument and voice stems: `/v1/audio/separations`.
    Separation,
    /// Voice activity detection at `/v1/audio/segments`.
    Vad,
}

impl Kind {
    pub fn parse(s: &str) -> Option<Kind> {
        Some(match s {
            "chat" | "text" | "llm" => Kind::Chat,
            "rerank" => Kind::Rerank,
            "embedding" | "embeddings" | "embed" => Kind::Embedding,
            "image" | "images" => Kind::Image,
            "transcription" | "asr" | "whisper" | "stt" => Kind::Transcription,
            "speech" | "tts" => Kind::Speech,
            "video" | "videos" => Kind::Video,
            "isolation" | "voice-isolation" | "denoise" | "denoising" => Kind::Isolation,
            "vad" | "voice-activity-detection" => Kind::Vad,
            "separation" | "source-separation" | "demucs" => Kind::Separation,
            "depth" | "depth-estimation" => Kind::Depth,
            "segmentation" | "segment" => Kind::Segmentation,
            "ocr" => Kind::Ocr,
            "computer-use" => Kind::ComputerUse,
            _ => return None,
        })
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Kind::Chat => "chat",
            Kind::Rerank => "rerank",
            Kind::Embedding => "embedding",
            Kind::Image => "image",
            Kind::Transcription => "transcription",
            Kind::Speech => "speech",
            Kind::Video => "video",
            Kind::Isolation => "isolation",
            Kind::Separation => "separation",
            Kind::Vad => "vad",
            Kind::Depth => "depth",
            Kind::Segmentation => "segmentation",
            Kind::Ocr => "ocr",
            Kind::ComputerUse => "computer-use",
        }
    }
}

/// The image pipelines.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ImageKind {
    /// The SD loader also handles XL, with an extra input to guide framing.
    Sd(Option<SdKind>),
    Flux,
    HunyuanWorld,
    QwenImage(crate::qwen_image::Kind),
    OmniGen2,
    Step1x,
    Bagel,
    Janus,
    Moss,
    /// FLUX.2 (a diffusers folder, or a transformer file).
    Flux2,
    /// Nemotron-Labs-Image (a folder or a GGUF file).
    NemotronImage,
    /// Stable Diffusion 3 / 3.5 (a diffusers folder or an SD 3 GGUF transformer).
    Sd3,
    /// MiniMax-H3-Image.
    H3Image,
    /// Kandinsky ImageSR (super-resolution of an uploaded image).
    KandinskySr,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SdKind {
    edit: crate::sd::EditKind,
    xl: bool,
    clip: Option<usize>,
    side: usize,
    multiple: usize,
}

impl SdKind {
    pub(super) fn catalog(m: &crate::advisor::Model) -> Option<Self> {
        use crate::advisor::Cap::{ClipSkip, ImageEdit, SizeConditioning, TextToImage};
        use crate::sd::EditKind::*;
        let xl = m.can(SizeConditioning);
        let clip = m.can(ClipSkip).then_some(12);
        if !xl && clip.is_none() && m.repo != "stabilityai/sd-turbo" {
            return None;
        }
        let edit = if m.can(TextToImage) {
            Img2Img
        } else if m.can(ImageEdit) {
            Instruct
        } else {
            Inpaint
        };
        let side = if xl && m.repo != "stabilityai/sdxl-turbo" { 1024 } else { 512 };
        Some(Self {
            edit,
            xl,
            clip,
            side,
            multiple: if xl { 32 } else { 64 },
        })
    }

    fn loaded(pipe: &crate::sd::Pipeline) -> Option<Self> {
        Some(Self {
            edit: pipe.edit_kind(false).or_else(|_| pipe.edit_kind(true)).ok()?,
            xl: pipe.is_xl(),
            clip: pipe.clip_skip_max(),
            side: pipe.default_size(),
            multiple: pipe.size_multiple(),
        })
    }

    pub(super) fn describe(self) -> serde_json::Value {
        use serde_json::json;
        let mut v = json!({
            "family": if self.xl {"sdxl"} else if self.clip.is_some() {"sd1"} else {"sd2"},
            "hires_fix":self.clip.is_some() && self.edit == crate::sd::EditKind::Img2Img,
            "size_multiple":self.multiple, "default_size":self.side,
            "samplers":crate::sd::sched::Sampler::ALL.iter().map(|s|s.name()).collect::<Vec<_>>()
        });
        if let Some(n) = self.clip {
            v["clip_skip_max"] = json!(n);
        }
        v
    }
}

impl ImageKind {
    /// Pipeline defaults for on-disk checkpoints. A listing can restrict the defaults.
    pub(super) fn capabilities(self, spec: Option<&ModelSpec>) -> Option<&'static [crate::advisor::Cap]> {
        use crate::advisor::Cap::*;
        use crate::sd::EditKind;
        use ImageKind::*;
        Some(match self {
            HunyuanWorld => match world_mode(spec.and_then(|s| s.option("world_mode")).unwrap_or("text")).ok()? {
                WorldMode::Text => &[TextToImage],
                WorldMode::Image => &[ImageToImage, Inpainting],
                WorldMode::Scene | WorldMode::Sky => &[Inpainting],
            },
            Janus => &[Text, ImageInput, TextToImage],
            Bagel => &[Text, ImageInput, TextToImage, ImageEdit, Thinking],
            Moss | H3Image => &[TextToImage],
            KandinskySr => &[Upscaling],
            QwenImage(crate::qwen_image::Kind::Layered) => &[LayerDecomposition],
            QwenImage(crate::qwen_image::Kind::TextToImage) if spec.and_then(|s| s.option("controlnet")).is_some_and(|s| !s.is_empty()) => {
                &[TextToImage, ImageToImage, Inpainting, Control]
            }
            QwenImage(crate::qwen_image::Kind::TextToImage) => &[TextToImage, ImageToImage, Inpainting],
            Sd(Some(sd)) if sd.clip.is_some() => match sd.edit {
                EditKind::Img2Img | EditKind::InpaintBlend => crate::advisor::SD15,
                EditKind::Inpaint => &[Inpainting, ClipSkip],
                EditKind::Instruct => &[ImageEdit, ClipSkip],
            },
            Sd(Some(sd)) => match (sd.edit, sd.xl) {
                (EditKind::Img2Img | EditKind::InpaintBlend, true) => &[TextToImage, ImageToImage, Inpainting, SizeConditioning],
                (EditKind::Img2Img | EditKind::InpaintBlend, false) => &[TextToImage, ImageToImage, Inpainting],
                (EditKind::Inpaint, true) => &[Inpainting, SizeConditioning],
                (EditKind::Inpaint, false) => &[Inpainting],
                (EditKind::Instruct, _) => &[ImageEdit],
            },
            Sd(None) => &[],
            QwenImage(crate::qwen_image::Kind::V21) => &[TextToImage, ImageEdit],
            QwenImage(_) => &[TextToImage, ImageEdit, Inpainting],
            Flux if matches!(spec.and_then(|s| s.option("vae_encoder")), Some("0" | "false" | "no")) => &[TextToImage],
            Flux | Flux2 | OmniGen2 | Step1x | NemotronImage => &[TextToImage, ImageEdit],
            Sd3 => &[TextToImage, ImageToImage],
        })
    }
}

/// An embedding model with the checkpoint it borrows.
pub(crate) struct EmbedModel {
    /// Declared first: dropped before the files it points into.
    pub emb: crate::embed::Embedder<'static>,
    _files: Box<crate::safetensors::ModelFiles>,
}

// Boxed as a whole in `Loaded::Image`.
#[allow(clippy::large_enum_variant)]
pub(crate) enum ImageModel {
    Sd(super::media::SdModel),
    Flux(crate::flux::Pipeline),
    HunyuanWorld(crate::flux::Pipeline, WorldMode),
    QwenImage(crate::qwen_image::Pipeline),
    OmniGen2(crate::omnigen2::Pipeline),
    Step1x(crate::step1x::Pipeline),
    Bagel(crate::bagel::Bagel),
    Janus(crate::janus::Janus),
    Moss(crate::moss_image::Pipeline),
    Flux2(crate::flux2::Pipeline),
    NemotronImage(crate::nemotron_image::NemotronImage),
    Sd3(crate::sd3::Pipeline),
    H3Image(crate::minimax_h3::Pipeline),
    KandinskySr(crate::kandinsky_sr::Pipeline),
}

/// Exactly one video pipeline and its defaults.
pub(crate) enum VideoModel {
    H3 {
        pipe: Box<crate::minimax_h3::video::VideoPipeline>,
        steps: Option<usize>,
    },
    Ltx(Box<crate::ltx::Pipeline>),
    #[cfg(feature = "media")]
    Avatar(Box<super::video::avatar::Model>),
    #[cfg(feature = "media")]
    Magi(super::video::magi::Model),
}
/// A loaded model.
pub(crate) enum Loaded {
    /// The model's sessions (`parallel` of them, see [`crate::engine::EnginePool`]).
    Language(Kind, Arc<EnginePool>),
    Embedding(Box<EmbedModel>),
    Image(Box<ImageModel>),
    Transcription(Box<crate::whisper::Transcriber>),
    Speech(Box<crate::tts::Speaker>),
    /// ZONOS3 (also `/v1/audio/speech`).
    Zonos(Box<crate::zonos::Zonos>),
    /// One CPU model shared by speech, transcription, translation and audio chat.
    ZonosSmall(Box<crate::zonos::small::Small>),
    /// Fish Audio Drama 3 (also `/v1/audio/speech`).
    Drama(Box<crate::fish::Drama>),
    /// Audio8 TTS (also `/v1/audio/speech`).
    Arktts(Box<crate::arktts::Arktts>),
    /// Haru (speech to speech: `/v1/chat/completions` with audio in and out).
    Haru(Box<crate::haru::Haru>),
    Video(VideoModel),
    Isolation(Box<crate::voice_isolator::VoiceIsolator>),
    Separation(Box<crate::demucs::Demucs>),
    Vad(Box<crate::gigaam::vad::Vad>),
    Depth(Box<crate::depth_pro::DepthPro>),
    Segmentation(Box<crate::sam3::Sam3>),
    Ocr(Box<crate::ocria::Ocria>),
}

impl Loaded {
    /// Stops what the model is running from another thread (the models with a stop flag).
    fn cancel_hook(&self) -> Option<Box<dyn Fn() + Send + Sync>> {
        let h = match self {
            // (Per session: [`ChatLease::engine`].)
            Loaded::Language(..) => return None,
            Loaded::Image(m) => {
                if let ImageModel::Sd(sd) = m.as_ref() {
                    let h = sd.base().cancel_flag();
                    return Some(Box::new(move || h.store(true, Ordering::Relaxed)));
                }
                if let ImageModel::Bagel(b) = m.as_ref() {
                    let h = b.cancel_handle();
                    return Some(Box::new(move || h.cancel()));
                }
                let ImageModel::Janus(j) = m.as_ref() else { return None };
                let h = j.cancel_handle();
                return Some(Box::new(move || h.cancel()));
            }
            Loaded::Speech(s) => s.cancel_handle(),
            Loaded::Zonos(z) => z.cancel_handle(),
            Loaded::ZonosSmall(z) => z.cancel_handle(),
            Loaded::Arktts(a) => a.cancel_handle(),
            Loaded::Separation(m) => {
                let h = m.cancel_handle();
                return Some(Box::new(move || h.store(true, Ordering::Relaxed)));
            }
            Loaded::Isolation(i) => {
                let h = i.cancel_handle();
                return Some(Box::new(move || h.store(true, Ordering::Relaxed)));
            }
            _ => return None,
        };
        Some(Box::new(move || h.cancel()))
    }

    /// What the status page shows of a loaded model.
    fn details(&self, load_secs: f64) -> Details {
        let mut d = Details {
            device: None,
            device_check: None,
            model_type: None,
            quant: None,
            format: None,
            checkpoint_bytes: None,
            prompt_usage: None,
            loaded_at: super::now(),
            load_secs,
            group: None,
            sessions: 0,
            streamer: None,
            cold: None,
            prompt_cache: None,
            plan_rooms: Vec::new(),
            separation: None,
            isolation: None,
        };
        if let Loaded::ZonosSmall(z) = self {
            d.device = Some("cpu".into());
            d.model_type = Some("zonos3_small".into());
            d.format = Some("gguf");
            d.checkpoint_bytes = Some(z.weight_bytes() as u64);
        }
        if let Loaded::Isolation(iso) = self {
            let info = iso.info();
            d.device = Some(info.device.clone());
            d.model_type = Some(info.name.clone());
            d.checkpoint_bytes = info.path.metadata().ok().map(|m| m.len());
            d.isolation = Some(serde_json::json!({
                "mode":info.mode, "sample_rate":info.sample_rate, "lookahead_choices":info.lookahead_choices,
                "default_lookahead":info.default_lookahead, "attention_window_frames":info.attention_window_frames,
                "f32_weights":info.f32_weights
            }));
        }
        if let Loaded::Vad(_) = self {
            d.device = Some("cpu".into());
            d.model_type = Some("gigaam_vad".into());
            d.format = Some("gigaam-vad");
        }
        if let Loaded::Separation(m) = self {
            let info = m.info();
            d.device = Some(info.device.clone());
            d.model_type = Some("htdemucs".into());
            d.format = Some("demucs-fp16");
            d.checkpoint_bytes = info.files.iter().map(|p| p.metadata().ok().map(|m| m.len())).sum();
            d.separation = Some((info.sources.clone(), info.sample_rate, info.segment));
        }
        if let Loaded::Segmentation(_) = self {
            d.device = Some("cpu".into());
            d.model_type = Some("sam3".into());
        }
        if let Loaded::Language(_, pool) = self {
            let e = pool.slot(0);
            let i = e.info();
            d.device = Some(i.device.clone());
            d.device_check = i.device_check.clone();
            d.model_type = Some(i.model_type.clone());
            d.quant = Some(i.quant.as_str().to_string());
            d.format = Some(i.format);
            d.checkpoint_bytes = Some(i.checkpoint_bytes);
            if matches!(self, Loaded::Language(Kind::Chat, _)) {
                d.prompt_usage = Some(PromptUsage::default());
            }
            d.group = Some(Arc::downgrade(pool.group()));
            d.sessions = pool.len();
            d.streamer = e.streamer().map(std::sync::Arc::downgrade);
            d.cold = e.files().lamq().and_then(crate::lamq::Pack::cold_handle);
            d.prompt_cache = e.prompt_cache_info().map(|(dir, _, _)| dir);
            d.plan_rooms = e.plan_rooms();
        }
        d
    }

    fn kind(&self) -> Kind {
        match self {
            Loaded::Language(kind, _) => *kind,
            Loaded::Embedding(_) => Kind::Embedding,
            Loaded::Image(_) => Kind::Image,
            Loaded::Transcription(_) => Kind::Transcription,
            Loaded::Speech(_) | Loaded::Zonos(_) | Loaded::ZonosSmall(_) | Loaded::Drama(_) | Loaded::Arktts(_) | Loaded::Haru(_) => {
                Kind::Speech
            }
            Loaded::Video(_) => Kind::Video,
            Loaded::Isolation(_) => Kind::Isolation,
            Loaded::Separation(_) => Kind::Separation,
            Loaded::Vad(_) => Kind::Vad,
            Loaded::Depth(_) => Kind::Depth,
            Loaded::Segmentation(_) => Kind::Segmentation,
            Loaded::Ocr(_) => Kind::Ocr,
        }
    }
}

/// Local chat and completion inputs on one load. Count the first choice
/// per prompt, like the API's usage totals, including a partially reused input.
#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub(super) struct PromptUsage {
    pub inputs: u64,
    pub reused_inputs: u64,
    pub tokens: u64,
    pub cached_tokens: u64,
    /// Subset restored from a shared prompt or an on-disk snapshot.
    pub restored_tokens: u64,
    pub restore_secs: f64,
}

/// What is known of a loaded model beyond its spec (chat models: from the engine).
#[derive(Clone, Debug)]
pub(crate) struct Details {
    /// Public recording controls, without the local checkpoint path.
    isolation: Option<serde_json::Value>,
    /// Loaded stem names, output rate and maximum segment length (local bags may differ).
    separation: Option<(Vec<String>, u32, f64)>,
    /// `cpu` or the GPU backend's name (chat models).
    pub device: Option<String>,
    /// Why the load's device self-check compared nothing (None: it compared, or no device).
    pub device_check: Option<String>,
    pub model_type: Option<String>,
    pub quant: Option<String>,
    pub format: Option<&'static str>,
    /// The engine's checkpoint size, separate from the server's memory estimate.
    pub checkpoint_bytes: Option<u64>,
    pub(super) prompt_usage: Option<PromptUsage>,
    /// When it was loaded (Unix time) and how long that took.
    pub loaded_at: u64,
    pub load_secs: f64,
    /// The scheduler, accessible without reserving a session or delaying unload.
    pub group: Option<std::sync::Weak<crate::batch::Group>>,
    /// Capacity of the loaded pool. The scheduler's active member count varies.
    pub sessions: usize,
    /// The weight streamer of a model streamed from disk (not kept alive by this).
    pub streamer: Option<std::sync::Weak<crate::stream::Streamer>>,
    /// A split LookAtMyQuant pack shares one cold store across its sessions.
    pub cold: Option<std::sync::Weak<crate::lamq::ColdStore>>,
    /// The prompt cache's directory.
    pub prompt_cache: Option<PathBuf>,
    /// Whether the model's decode plans have room on its device (chat models on a GPU).
    pub plan_rooms: Vec<std::sync::Arc<crate::gpu::decode::PlanRoom>>,
}

impl Details {
    /// Why the model's steps run on the host, or its requests wait, for want of room on its
    /// device just now (None: they do not).
    pub(crate) fn decode_note(&self) -> Option<String> {
        crate::gpu::decode::room_note(&self.plan_rooms)
    }
}

/// One model of the whitelist.
pub(crate) struct Entry {
    pub spec: ModelSpec,
    /// Exact source match for discovery while awaiting the first probe. A
    /// catalog entry never bypasses file detection or authorizes a request.
    pub(super) catalog: Option<&'static crate::advisor::Model>,
    /// Held for the whole of a request (but chat requests, see `inuse`): requests to one model
    /// wait their turn.
    slot: Mutex<Option<Loaded>>,
    /// Chat requests using the model ([`ChatLease`]: they hold the slot only while it loads,
    /// their sessions are the pool's).
    inuse: std::sync::atomic::AtomicUsize,
    /// The kind and the local path, once known.
    detected: Mutex<Option<(Kind, Option<ImageKind>)>>,
    /// Non-generative tasks found during registration or the last load.
    tasks: Mutex<Option<Tasks>>,
    /// Registry clock of the last use.
    last_used: AtomicU64,
    /// Memory counted for the model while loaded (0: not loaded).
    bytes: AtomicU64,
    /// Portion of `bytes` held in idle selectable SD matrices, updated under the slot lock.
    blend_bytes: AtomicU64,
    /// Replaced by a later entry with the same id ([`Registry::add`]): no longer found by id.
    retired: AtomicBool,
    /// When the model was last used ([`now_ms`]): at the start and the end of each request.
    used_at: AtomicU64,
    /// Device memory the model took when it was loaded (0: none, or no discrete GPU).
    vram: AtomicU64,
    /// A request used the model since it was loaded: what a model puts on its device at its
    /// first request (the weights, when the load's check did not run) is there.
    served: AtomicBool,
    /// While loaded: what the status page shows of it.
    details: Mutex<Option<Details>>,
    /// The prompt-cache fingerprint of the chat model, once loaded (kept after an unload, so
    /// that its snapshots can still be told apart).
    fingerprint: Mutex<Option<String>>,
    /// Why it takes no images ([`crate::engine::Engine::image_input_error`]), once loaded.
    no_images: Mutex<Option<String>>,
    /// What the chat model can do, from its last load (kept after an unload).
    caps: Mutex<Option<crate::engine::Capabilities>>,
    /// Set by the cluster for a model that does not fit this machine: the name of the link to
    /// the member that runs its last layers (`split=cluster:NAME`), and the bytes this side
    /// holds.
    split: Mutex<Option<(String, u64)>>,
}

fn spec_tasks(spec: &ModelSpec, kind: Option<Kind>, path: Option<&Path>) -> Option<Tasks> {
    use crate::decide::jeff;
    if kind.is_none_or(|k| k == Kind::Chat)
        && let Some(adapter) = spec.option("decision_from")
    {
        if adapter == jeff::REPO {
            return Some(Tasks::choice(Some(jeff::ROUTER_LIMIT)));
        }
        let name = adapter
            .strip_prefix(jeff::REPO)
            .and_then(|s| s.strip_prefix('/'))
            .unwrap_or(adapter);
        match name {
            jeff::THINK => return Some(Tasks::choice(Some(jeff::THINK_LIMIT))),
            jeff::ROUTER => return Some(Tasks::choice(Some(jeff::ROUTER_LIMIT))),
            _ if jeff::has_assets(Path::new(adapter)) => return Some(Tasks::choice(jeff::local_limit(Path::new(adapter)))),
            _ => {}
        }
    }
    Tasks::detect(kind, &spec.source, path, &spec_mmproj(spec))
}

impl Entry {
    fn new(spec: &ModelSpec, cache_dir: Option<&Path>) -> Self {
        // Models on disk already: their kind for the listing, without fetching anything.
        let path = local_path(&spec.source, cache_dir);
        let given = spec.option("kind").and_then(Kind::parse);
        let catalog = crate::advisor::lookup(&spec.source);
        let detected = path
            .as_deref()
            .map(|p| detect_path(p, &spec.source))
            .or_else(|| {
                let m = catalog?;
                match m.kind {
                    crate::advisor::Kind::Embedding => Some((Kind::Embedding, None)),
                    crate::advisor::Kind::Image if m.repo == "ByteDance-Seed/BAGEL-7B-MoT" => Some((Kind::Image, Some(ImageKind::Bagel))),
                    crate::advisor::Kind::Image if m.repo.starts_with("deepseek-ai/Janus") => Some((Kind::Image, Some(ImageKind::Janus))),
                    crate::advisor::Kind::Image if m.can(crate::advisor::Cap::SizeConditioning) => {
                        SdKind::catalog(m).map(|kind| (Kind::Image, Some(ImageKind::Sd(Some(kind)))))
                    }
                    #[cfg(feature = "media")]
                    crate::advisor::Kind::Video if m.repo == crate::magi2::PREVIEW_REPO => Some((Kind::Video, None)),
                    crate::advisor::Kind::Video if !crate::magi2::is_repo(m.repo) => Some((Kind::Video, None)),
                    crate::advisor::Kind::Chat if m.repo == crate::neutrino::REPO => Some((Kind::Chat, None)),
                    crate::advisor::Kind::Segmentation => Some((Kind::Segmentation, None)),
                    crate::advisor::Kind::ComputerUse => Some((Kind::ComputerUse, None)),
                    crate::advisor::Kind::Chat if m.can(crate::advisor::Cap::Rerank) => Some((Kind::Rerank, None)),
                    _ => None,
                }
            })
            // Told apart by their names (no config file to probe), as `detect` does.
            .or_else(|| {
                let p = Path::new(&spec.source);
                (crate::zonos::small::is_small(p) || crate::zonos::is_zonos(p) || crate::fish::is_drama(p))
                    .then_some((Kind::Speech, None))
                    .or_else(|| (spec.source == crate::gigaam::vad::CDN_ID).then_some((Kind::Vad, None)))
                    .or_else(|| crate::demucs::is_model_name(&spec.source).then_some((Kind::Separation, None)))
                    .or_else(|| crate::voice_isolator::is_repo_id(&spec.source).then_some((Kind::Isolation, None)))
                    .or_else(|| crate::ocria::is_repo_id(&spec.source).then_some((Kind::Ocr, None)))
                    .or_else(|| hunyuan_world::is_world(p).then_some((Kind::Image, Some(ImageKind::HunyuanWorld))))
                    .or_else(|| {
                        crate::model_cache::qwen21_pipeline(&spec.source)
                            .is_some()
                            .then_some((Kind::Image, Some(ImageKind::QwenImage(crate::qwen_image::Kind::V21))))
                    })
            })
            .and_then(|d| match given {
                Some(k) if k != d.0 => None,
                _ => Some(d),
            });
        let tasks = spec_tasks(spec, detected.map(|d| d.0).or(given), path.as_deref());
        Entry {
            spec: spec.clone(),
            catalog,
            slot: Mutex::new(None),
            inuse: std::sync::atomic::AtomicUsize::new(0),
            detected: Mutex::new(detected),
            tasks: Mutex::new(tasks),
            last_used: AtomicU64::new(0),
            bytes: AtomicU64::new(0),
            blend_bytes: AtomicU64::new(0),
            retired: AtomicBool::new(false),
            used_at: AtomicU64::new(now_ms()),
            vram: AtomicU64::new(0),
            served: AtomicBool::new(false),
            details: Mutex::new(None),
            fingerprint: Mutex::new(None),
            no_images: Mutex::new(None),
            caps: Mutex::new(None),
            split: Mutex::new(None),
        }
    }

    /// Forgets the loaded model's figures (it was just unloaded); returns the bytes it counted.
    fn unloaded(&self) -> u64 {
        self.blend_bytes.store(0, Ordering::Relaxed);
        self.vram.store(0, Ordering::Relaxed);
        self.served.store(false, Ordering::Relaxed);
        *lock(&self.details) = None;
        self.bytes.swap(0, Ordering::Relaxed)
    }

    fn kind(&self) -> Option<Kind> {
        lock(&self.detected)
            .map(|d| d.0)
            .or_else(|| self.spec.option("kind").and_then(Kind::parse))
            .or_else(|| self.tasks().map(|t| t.kind))
    }

    // A catalog image pipeline still needs probing to select its loader.
    // Keep this fallback out of kind(), detect() and the inference paths.
    fn listed_kind(&self) -> Option<Kind> {
        self.kind()
            .or_else(|| self.catalog.and_then(super::web::catalog_kind).and_then(Kind::parse))
    }

    pub(super) fn isolation(&self) -> Option<serde_json::Value> {
        if let Some(info) = lock(&self.details).as_ref().and_then(|d| d.isolation.clone()) {
            return Some(info);
        }
        // A local file can carry either model, regardless of the selected
        // repository default. Only a named repository has a known mode.
        if !crate::voice_isolator::is_repo_id(&self.spec.source) {
            return None;
        }
        let mode = crate::voice_isolator::Mode::parse(self.spec.option("mode").unwrap_or("offline")).ok()?;
        Some(serde_json::json!({"mode":mode,"sample_rate":crate::voice_isolator::SAMPLE_RATE}))
    }

    pub(super) fn separation(&self) -> Option<(Vec<String>, u32, f64)> {
        if let Some(info) = lock(&self.details).as_ref().and_then(|d| d.separation.clone()) {
            return Some(info);
        }
        let source = self.spec.source.as_str();
        if !crate::demucs::is_model_name(source) {
            return None;
        }
        let mut names = vec!["drums", "bass", "other", "vocals"];
        if matches!(source, "htdemucs_6s" | "5c90dfd2") {
            names.extend(["guitar", "piano"]);
        }
        Some((names.into_iter().map(String::from).collect(), 44100, 7.8))
    }

    pub(super) fn tasks(&self) -> Option<Tasks> {
        let tasks = *lock(&self.tasks);
        if tasks.is_none() && self.spec.option("decision_from").is_some_and(|s| !s.is_empty() && s != "none") {
            return Some(Tasks::decisions(None));
        }
        tasks
    }

    fn busy(&self) -> bool {
        self.inuse.load(Ordering::SeqCst) > 0 || matches!(self.slot.try_lock(), Err(std::sync::TryLockError::WouldBlock))
    }

    // Called with the slot locked. Add only the changed weights to the base
    // estimate. Discarded blends no longer count against the server budget.
    fn account_blends(&self, bytes: u64) {
        let prev = self.blend_bytes.swap(bytes, Ordering::Relaxed);
        if prev != bytes {
            let base = self.bytes.load(Ordering::Relaxed).saturating_sub(prev);
            self.bytes.store(base.saturating_add(bytes), Ordering::Relaxed);
        }
    }

    fn discard_blends(&self) -> bool {
        if self.blend_bytes.load(Ordering::Relaxed) == 0 {
            return false;
        }
        let Some(mut slot) = self.try_idle() else { return false };
        let Some(Loaded::Image(image)) = slot.as_mut() else { return false };
        let ImageModel::Sd(super::media::SdModel::Selectable { pipe, .. }) = image.as_mut() else {
            return false;
        };
        let held = pipe.cached_blends() != 0;
        pipe.clear();
        self.account_blends(0);
        held
    }

    fn may_hold_device_weights(&self) -> bool {
        // SD and FLUX upload weights lazily. After the first request it can hold
        // most of a card even when the allocation delta at load was zero.
        self.vram.load(Ordering::Relaxed) > 0
            || (self.served.load(Ordering::Relaxed)
                && self.spec.option("device").is_none_or(|d| !d.eq_ignore_ascii_case("cpu"))
                && matches!(
                    *lock(&self.detected),
                    Some((_, Some(ImageKind::HunyuanWorld | ImageKind::Sd(_) | ImageKind::Flux)))
                ))
    }

    /// The slot when no request uses the model (never waits).
    fn try_idle(&self) -> Option<MutexGuard<'_, Option<Loaded>>> {
        let g = match self.slot.try_lock() {
            Ok(g) => g,
            Err(std::sync::TryLockError::Poisoned(p)) => p.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return None,
        };
        // (A chat lease counts itself in before it lets go of the slot.)
        (self.inuse.load(Ordering::SeqCst) == 0).then_some(g)
    }
}

/// A model of the registry as [`Registry::status`] reports it.
#[derive(Clone, Debug)]
pub(crate) struct EntryStatus {
    pub spec: ModelSpec,
    pub kind: Option<Kind>,
    pub loaded: bool,
    /// A request (or a load) holds it.
    pub busy: bool,
    /// Memory counted for it while loaded.
    pub bytes: u64,
    /// Device memory it took at its load (discrete GPUs).
    pub vram: u64,
    pub details: Option<Details>,
    /// Seconds since its last use.
    pub idle_secs: f64,
    pub fingerprint: Option<String>,
    /// What the chat model could do when it was last loaded.
    pub caps: Option<crate::engine::Capabilities>,
    /// The cluster link to the member that runs its last layers (an automatic split).
    pub split: Option<String>,
}

struct Entries {
    /// Boxed, and never removed or replaced while the registry lives (a replaced model is only
    /// marked `retired`), so references to entries stay valid for as long as `&self`.
    #[allow(clippy::vec_box)] // the boxes are what keeps the entries' addresses stable
    all: Vec<Box<Entry>>,
    /// Live entries only. Indices are stable even when the vector grows.
    by_id: std::collections::HashMap<String, usize>,
}

impl Entries {
    fn push(&mut self, entry: Box<Entry>) {
        self.by_id.insert(entry.spec.id.clone(), self.all.len());
        self.all.push(entry);
    }

    fn get(&self, id: &str) -> Option<&Entry> {
        self.by_id.get(id).map(|&i| self.all[i].as_ref())
    }
}

pub(crate) struct Registry {
    entries: Mutex<Entries>,
    budget: Option<u64>,
    cache_dir: Option<PathBuf>,
    /// The server-wide prompt cache of chat models (a model's own `prompt_cache` overrides it).
    pub prompt_cache: Option<PathBuf>,
    pub prompt_cache_gb: Option<f64>,
    /// [`super::ServerOptions::prompt_clock`].
    pub prompt_clock: crate::clock::PromptClock,
    /// Sessions of each chat model, the conversations it runs at once (a model's own `parallel`
    /// option overrides it; see [`super::ServerOptions::parallel`]).
    pub parallel: usize,
    /// The memory the chat models' sessions' caches may hold together (None: no limit; see
    /// [`super::ServerOptions::session_cache`]).
    pub session_cache: Option<u64>,
    clock: AtomicU64,
    /// Serializes loads (and the memory accounting around them).
    loading: Mutex<()>,
    /// The memory the load under way will take (0: none): not in its entry's count before it
    /// ends, and not something a second load may take for itself.
    loading_bytes: AtomicU64,
    /// The memory this machine holds beside the listed models, which it cannot unload by
    /// itself: the last layers of other members' split models ([`Registry::set_outside`]).
    outside: std::sync::OnceLock<Box<dyn Fn() -> u64 + Send + Sync>>,
    /// The most the models may hold when some of it cannot be unloaded ([`Registry::can_hold`]):
    /// the budget when it was given (`--memory-gb`), else the machine's memory less its
    /// reserve. None: not known.
    pub limit: Option<u64>,
    log: bool,
    /// The server is about to restart ([`Registry::refuse_loads`]): no model is loaded.
    refusing: AtomicBool,
}

/// A load refused because the memory it needs is held by what cannot be unloaded now.
#[derive(Debug)]
struct NoRoom(String);

impl std::fmt::Display for NoRoom {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for NoRoom {}

fn no_room(e: &anyhow::Error) -> Option<ApiError> {
    e.downcast_ref::<NoRoom>()
        .map(|n| ApiError::new(507, n.0.clone()).param("model").code("insufficient_memory"))
}

/// What a request is waiting for before its first token ([`Registry::acquire_with`], and the
/// prompt pass of the generation that follows).
#[derive(Clone, Copy, Debug)]
pub(crate) enum Stage<'a> {
    /// Another request is using the model.
    Waiting,
    /// A file of the model is being fetched (`index` of `count` large files; 0 for metadata).
    #[cfg_attr(not(feature = "hf"), allow(dead_code))] // only downloads report it
    Downloading {
        file: &'a str,
        index: usize,
        count: usize,
        done: u64,
        total: Option<u64>,
    },
    /// The model is being read into memory.
    Loading,
    /// The prompt is being read by the model: tokens done of its total.
    Prompt { done: usize, total: usize },
}

/// Receives the [`Stage`]s of a request; false when the client is gone (a download is then
/// cancelled, a wait given up).
pub(crate) type OnStage<'a, 'f> = &'a mut (dyn FnMut(&Stage) -> bool + 'f);

/// A model in use: the lock on its slot, held until dropped.
pub(crate) struct Lease<'a> {
    pub entry: &'a Entry,
    guard: MutexGuard<'a, Option<Loaded>>,
}

impl Lease<'_> {
    pub fn model(&mut self) -> &mut Loaded {
        self.guard.as_mut().expect("a lease holds a loaded model")
    }
    pub fn spec(&self) -> &ModelSpec {
        &self.entry.spec
    }
}

impl Drop for Lease<'_> {
    fn drop(&mut self) {
        if let Some(Loaded::Image(image)) = self.guard.as_ref()
            && let ImageModel::Sd(super::media::SdModel::Selectable { pipe, .. }) = image.as_ref()
        {
            self.entry.account_blends(pipe.cached_weight_bytes());
        }
        // The idle time counts from the end of the request.
        self.entry.used_at.store(now_ms(), Ordering::Relaxed);
    }
}

/// A chat model in use by a request ([`Registry::acquire_chat`]): the model stays loaded while
/// it lives; [`ChatLease::engine`] takes one of its sessions.
pub(crate) struct ChatLease<'a> {
    pub entry: &'a Entry,
    pub pool: Arc<EnginePool>,
}

impl ChatLease<'_> {
    /// The lease pins this load. Update all counters under the same short
    /// lock as a status read, once per input, without keeping any prompt data.
    pub fn record_prompt(&self, stats: &crate::engine::Stats) {
        if let Some(usage) = lock(&self.entry.details).as_mut().and_then(|d| d.prompt_usage.as_mut()) {
            usage.inputs += 1;
            usage.reused_inputs += u64::from(stats.cached_tokens != 0);
            usage.tokens += stats.prompt_tokens as u64 + stats.cached_tokens as u64;
            usage.cached_tokens += stats.cached_tokens as u64;
            usage.restored_tokens += stats.restored_tokens as u64;
            usage.restore_secs += stats.restore_secs;
        }
    }

    pub fn context(&self) -> Option<usize> {
        lock(&self.entry.caps).as_ref().and_then(|c| c.context)
    }

    pub fn spec(&self) -> &ModelSpec {
        &self.entry.spec
    }

    /// Why the model takes no images (None: it takes them).
    pub fn no_images(&self) -> Option<String> {
        lock(&self.entry.no_images).clone()
    }

    /// The idle session best for `messages` ([`EnginePool::acquire`]), waiting for one while
    /// all are busy (reported to `on` every two seconds, as [`Registry::acquire_with`] does).
    ///
    /// `adapter`: the adapter of the pool the request runs with
    /// ([`EnginePool::acquire_with`]: requests with another one, or none, end first).
    pub fn engine(&self, messages: &[Message], adapter: Option<&str>, on: Option<OnStage<'_, '_>>) -> ApiResult<PoolGuard<'_>> {
        self.engine_for(messages, adapter, None, on)
    }

    /// [`ChatLease::engine`] for a request whose reply may take `room` tokens
    /// ([`EnginePool::acquire_for`]).
    pub fn engine_for(
        &self,
        messages: &[Message],
        adapter: Option<&str>,
        room: Option<usize>,
        mut on: Option<OnStage<'_, '_>>,
    ) -> ApiResult<PoolGuard<'_>> {
        let mut gone = false;
        let mut first = true;
        let mut wait = || {
            if activity::cancelled() {
                return false;
            }
            if first {
                activity::set_stage(activity::Stage::Queued);
                activity::note("waiting for a free session of the model");
                first = false;
            }
            if let Some(on) = on.as_mut()
                && !on(&Stage::Waiting)
            {
                gone = true;
                return false;
            }
            true
        };
        let Some(engine) = self
            .pool
            .acquire_for(messages, adapter, room, std::time::Duration::from_secs(2), &mut wait)
        else {
            return Err(if gone {
                ApiError::new(499, "the client closed the request")
            } else {
                activity::cancelled_error()
            });
        };
        if let Some(t) = activity::current() {
            let h = engine.cancel_handle();
            t.on_cancel(Box::new(move || h.cancel()));
            activity::set_stage(activity::Stage::Generating);
            activity::note("in the model's engine");
        }
        Ok(engine)
    }
}

impl Drop for ChatLease<'_> {
    fn drop(&mut self) {
        self.entry.used_at.store(now_ms(), Ordering::Relaxed);
        self.entry.inuse.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Milliseconds since the first call (the clock of [`Entry::used_at`]).
fn now_ms() -> u64 {
    static T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    T0.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

/// `(free, total)` device memory of the GPU backend, when one is running and has its own.
fn device_memory() -> Option<(u64, u64)> {
    crate::gpu::active().and_then(|b| b.device_memory())
}

/// Device memory kept free beside a model being loaded (its activations, caches).
const VRAM_SPARE: u64 = 1 << 30;

/// Server-side model keys (not passed to the loaders).
fn server_key(k: &str) -> bool {
    ModelSpec::KEYS.contains(&k)
}

impl Registry {
    pub fn new(specs: &[ModelSpec], budget: Option<u64>, cache_dir: Option<PathBuf>, log: bool) -> Self {
        let mut entries = Entries {
            all: Vec::with_capacity(specs.len()),
            by_id: std::collections::HashMap::with_capacity(specs.len()),
        };
        for spec in specs {
            entries.push(Box::new(Entry::new(spec, cache_dir.as_deref())));
        }
        Self {
            entries: Mutex::new(entries),
            budget,
            cache_dir,
            prompt_cache: None,
            prompt_cache_gb: None,
            prompt_clock: Default::default(),
            parallel: super::DEFAULT_PARALLEL,
            session_cache: None,
            clock: AtomicU64::new(1),
            loading: Mutex::new(()),
            loading_bytes: AtomicU64::new(0),
            outside: std::sync::OnceLock::new(),
            limit: budget,
            log,
            refusing: AtomicBool::new(false),
        }
    }

    /// While `on`, a model that is not loaded is not loaded (503): the server restarts once
    /// the requests running end (`web::restart_asked`). The models loaded already serve on.
    pub(crate) fn refuse_loads(&self, on: bool) {
        self.refusing.store(on, Ordering::SeqCst);
    }

    /// Sets what tells the memory held here beside the listed models (once): the cluster's
    /// last layers of other members' split models.
    pub fn set_outside(&self, f: Box<dyn Fn() -> u64 + Send + Sync>) {
        let _ = self.outside.set(f);
    }

    fn outside(&self) -> u64 {
        self.outside.get().map_or(0, |f| f())
    }

    /// The memory this machine holds and cannot unload now: the models a request uses, the
    /// load under way, and what is held beside the list ([`Registry::set_outside`]).
    pub fn held(&self) -> u64 {
        let used: u64 = self
            .all()
            .into_iter()
            .filter(|e| e.busy())
            .map(|e| e.bytes.load(Ordering::Relaxed))
            .sum();
        used + self.outside() + self.loading_bytes.load(Ordering::Relaxed)
    }

    /// Whether `need` more bytes can be loaded now, were every idle model unloaded for them.
    /// What cannot be unloaded ([`Registry::held`]) and `need` must fit [`Registry::limit`]
    /// together: a model is not loaded beside memory that stays, beyond what the machine has.
    /// (A model that is alone larger than the limit is not refused by this: nothing else is
    /// held, and its load is the operator's to judge, as before.)
    pub fn can_hold(&self, need: u64) -> bool {
        let held = self.held();
        held == 0 || self.limit.is_none_or(|l| held.saturating_add(need) <= l)
    }

    /// Why [`Registry::can_hold`] says no, for the error.
    fn held_text(&self, what: &str, need: u64) -> String {
        let gb = |b: u64| b as f64 / 1e9;
        let busy: Vec<String> = self
            .all()
            .into_iter()
            .filter(|e| e.busy() && e.bytes.load(Ordering::Relaxed) > 0)
            .map(|e| format!("{} ({:.1} GB, in use)", e.spec.id, gb(e.bytes.load(Ordering::Relaxed))))
            .collect();
        let mut parts = busy;
        if self.outside() > 0 {
            parts.push(format!(
                "the last layers of a model split with another member ({:.1} GB)",
                gb(self.outside())
            ));
        }
        if self.loading_bytes.load(Ordering::Relaxed) > 0 {
            parts.push(format!(
                "a load under way ({:.1} GB)",
                gb(self.loading_bytes.load(Ordering::Relaxed))
            ));
        }
        format!(
            "{what} takes about {:.1} GB, and this machine holds {:.1} GB that it cannot unload now ({}); together they may take {:.1} GB",
            gb(need),
            gb(self.held()),
            parts.join(", "),
            gb(self.limit.unwrap_or(0))
        )
    }

    /// Makes room for `bytes` that are loaded beside the listed models (a split model's last
    /// layers, for another member): idle models are unloaded as for any load, and the load is
    /// refused when what cannot be unloaded leaves no room ([`Registry::can_hold`]). The guard
    /// is held while those bytes are loaded: one load at a time.
    pub fn admit_outside(&self, bytes: u64, what: &str) -> ApiResult<MutexGuard<'_, ()>> {
        let l = lock(&self.loading);
        self.make_room(None, bytes.min(self.budget.unwrap_or(u64::MAX)));
        if !self.can_hold(bytes) {
            return Err(ApiError::new(507, self.held_text(what, bytes)).code("insufficient_memory"));
        }
        Ok(l)
    }

    /// Every entry, retired ones included.
    fn all(&self) -> Vec<&Entry> {
        let g = lock(&self.entries);
        // SAFETY: each entry is boxed (its address does not move when the vector grows) and is
        // never removed or replaced before the registry is dropped, which `&self` outlives.
        g.all.iter().map(|b| unsafe { &*(&**b as *const Entry) }).collect()
    }

    /// The entries clients can use.
    fn active(&self) -> Vec<&Entry> {
        self.all().into_iter().filter(|e| !e.retired.load(Ordering::Relaxed)).collect()
    }

    /// Resolve an ID without walking every model or building an error for a
    /// normal miss (for example, a model served only by another cluster node).
    pub fn lookup(&self, id: &str) -> Option<&Entry> {
        let entries = lock(&self.entries);
        let e = entries.get(id)?;
        // SAFETY: as in all(), the box stays in entries.all for the lifetime
        // of the registry. Replacement changes only the index and retired flag.
        Some(unsafe { &*(e as *const Entry) })
    }

    pub fn find(&self, id: &str) -> ApiResult<&Entry> {
        self.lookup(id).ok_or_else(|| {
            let known: Vec<&str> = self.active().into_iter().map(|e| e.spec.id.as_str()).collect();
            ApiError::new(404, format!("the model {id:?} does not exist (available: {})", known.join(", ")))
                .param("model")
                .code("model_not_found")
        })
    }

    /// Adds a model to the whitelist (the web GUI's models). An entry with the same id and the
    /// same source and options is kept as it is (returns false); one that differs is replaced
    /// once it is idle (it is unloaded first; a 409 while a request uses it).
    pub fn add(&self, spec: ModelSpec) -> ApiResult<bool> {
        ModelSpec::check_source(&spec.source).map_err(|e| ApiError::bad(e.to_string()).param("model"))?;
        super::media::check_registrations(&spec).map_err(|e| ApiError::bad(e.to_string()).param("options"))?;
        // Entry::new reads the model's configuration when it is on disk: before the lock.
        let fresh = Box::new(Entry::new(&spec, self.cache_dir.as_deref()));
        let mut entries = lock(&self.entries);
        if let Some(old) = entries.get(&spec.id) {
            if old.spec == spec {
                return Ok(false);
            }
            // (try_lock: never waits for a slot while holding the list.)
            let mut g = old
                .try_idle()
                .ok_or_else(|| ApiError::new(409, format!("{} is in use; try again once its request is done", spec.id)))?;
            *g = None;
            old.unloaded();
            old.retired.store(true, Ordering::Relaxed);
        }
        entries.push(fresh);
        Ok(true)
    }

    /// Lists model `id` when a request names it without it being listed
    /// ([`super::ServerOptions::auto_models`]): a repo id (`org/name`, `org/name:QUANT`) or a
    /// preset of the catalog, not a local path. When its files are not all on disk, they must fit
    /// on the cache's disk (with a margin) and the model in the memory budget; the download and
    /// the load are then those of the request's [`Registry::acquire_with`]. Ok without listing
    /// anything when `id` is not such a name (the request then fails as for any unknown model).
    pub fn admit(&self, id: &str) -> ApiResult<()> {
        if self.lookup(id).is_some() || !auto_name(id) {
            return Ok(());
        }
        let spec = ModelSpec::new(id).map_err(|e| ApiError::bad(format!("{e:#}")).param("model"))?;
        let cache = self.cache_dir.as_deref();
        let gb = |b: u64| b as f64 / 1e9;
        let estimate = estimate(&spec, cache);
        let mem = if local_path(&spec.source, cache).is_none() {
            // The standalone detector has its own pinned download plan.
            // Other direct CDN IDs can only be admitted from the local cache.
            if cdn_name(&spec.source).is_some() && spec.source != crate::gigaam::vad::CDN_ID {
                return Ok(());
            }
            #[cfg(not(feature = "hf"))]
            return Ok(());
            #[cfg(feature = "hf")]
            {
                let p = crate::hf::plan(&spec.source, cache).map_err(|e| {
                    // No hub answered: not the name's fault, and worth trying again.
                    if crate::hf::hub_unreachable(&e) {
                        return ApiError::new(503, format!("the model {id:?} is not listed, and cannot be fetched now: {e:#}"))
                            .param("model")
                            .code("hub_unreachable");
                    }
                    ApiError::new(404, format!("the model {id:?} is not listed, and cannot be fetched: {e:#}"))
                        .param("model")
                        .code("model_not_found")
                })?;
                if let Some((free, total)) = crate::model_cache::disk_space(cache) {
                    let margin = (total / 100).max(1 << 30);
                    if p.missing().saturating_add(margin) > free {
                        return Err(ApiError::new(
                            507,
                            format!(
                                "{id}: {:.1} GB to download, {:.1} GB free on the model cache's disk (keeping {:.1} GB)",
                                gb(p.missing()),
                                gb(free),
                                gb(margin)
                            ),
                        )
                        .param("model")
                        .code("insufficient_storage"));
                    }
                }
                estimate.max(p.total())
            }
        } else {
            estimate
        };
        if let Some(budget) = self.budget
            && mem > budget
        {
            return Err(ApiError::new(
                507,
                format!(
                    "{id} takes about {:.1} GB of memory; the loaded models may take {:.1} GB together (--memory-gb)",
                    gb(mem),
                    gb(budget)
                ),
            )
            .param("model")
            .code("insufficient_memory"));
        }
        if !self.can_hold(mem) {
            return Err(ApiError::new(507, self.held_text(id, mem))
                .param("model")
                .code("insufficient_memory"));
        }
        if self.add(spec)? && self.log {
            eprintln!("[listed {id} on request (~{:.1} GB)]", gb(mem));
        }
        Ok(())
    }

    /// The memory a model a request names would take, from its files on this machine's disk (0:
    /// not known).
    pub fn estimate_id(&self, id: &str) -> u64 {
        ModelSpec::new(id).map_or(0, |s| estimate(&s, self.cache_dir.as_deref()))
    }

    /// The bytes of the model's files on this machine's disk (None: not here). Every file of a
    /// GGUF model in several files is counted (the load's own estimate reads the first).
    pub fn size_on_disk(&self, spec: &ModelSpec) -> Option<u64> {
        if external_runtime(&spec.source) {
            return None;
        }
        let path = local_path(&spec.source, self.cache_dir.as_deref())?;
        if crate::demucs::is_model_name(&spec.source) {
            return crate::demucs::cached_bytes(&path, &spec.source);
        }
        if spec.source.eq_ignore_ascii_case(crate::glimmer::ora::REPO) || ora_glimmer(&path) {
            return Some(disk_bytes(&path, 0));
        }
        let est = estimate(spec, self.cache_dir.as_deref());
        Some(if crate::gguf::is_gguf(&path) {
            est.max(crate::safetensors::checkpoint_bytes(&path))
        } else {
            est
        })
    }

    /// Whether the model's files are on this machine's disk, as far as can be told without
    /// reading them: a path, a repository in the cache with its configuration (or its GGUF
    /// file), or the cache folder of a repository that has no such file (ZONOS). What a user
    /// key may load; a folder that turns out to lack a file fails its load, which fetches
    /// nothing for such a key ([`super::keys::no_fetch`]).
    pub fn downloaded(&self, spec: &ModelSpec) -> bool {
        #[cfg(feature = "media")]
        if super::video::avatar::is_source(&spec.source) {
            return super::video::avatar::cached(spec, self.cache_dir.as_deref()).is_some();
        }
        #[cfg(feature = "media")]
        if super::video::magi::is_source(&spec.source) {
            return super::video::magi::cached(&spec.source, self.cache_dir.as_deref()).is_some();
        }
        if crate::neutrino::is_repo(&spec.source) || crate::joi::is_repo(&spec.source) || crate::skycua::is_repo(&spec.source) {
            return false;
        }
        let cache = self.cache_dir.as_deref();
        local_path(&spec.source, cache).is_some()
            || (!crate::demucs::is_model_name(&spec.source)
                && crate::model_cache::bundle(&spec.source).is_none()
                && !spec.source.contains(':')
                && !crate::zonos::small::bundle::is_repo(&spec.source)
                && !crate::model_cache::mixed_repo(&spec.source)
                && crate::model_cache::folder_of(&spec.source, cache).is_some_and(|f| f.is_dir()))
    }

    /// For user-key routing, distinguish an unlisted model from a listed
    /// one with missing files. Only the former can use automatic admission.
    pub fn locally_available(&self, id: &str) -> Option<bool> {
        let entry = self.lookup(id)?;
        Some(entry.bytes.load(Ordering::Relaxed) > 0 || self.downloaded(&entry.spec))
    }

    /// Where the model's files are on this machine's disk.
    pub fn path_of(&self, spec: &ModelSpec) -> Option<PathBuf> {
        local_path(&spec.source, self.cache_dir.as_deref())
    }

    /// The memory the model takes on this machine: its `memory_gb`, its side of a split, else
    /// its files' size.
    pub fn need_of(&self, spec: &ModelSpec) -> u64 {
        self.need_with_size(spec, || self.size_on_disk(spec).unwrap_or(0))
    }

    /// The node advert has already measured the files.
    pub(super) fn need_with_size(&self, spec: &ModelSpec, size: impl FnOnce() -> u64) -> u64 {
        if let Some(g) = spec.option("memory_gb").and_then(|g| g.parse::<f64>().ok()) {
            return (g * 1e9) as u64;
        }
        if let Ok(e) = self.find(&spec.id)
            && let Some((_, bytes)) = lock(&e.split).as_ref()
        {
            return *bytes;
        }
        if crate::demucs::is_model_name(&spec.source) {
            return estimate(spec, self.cache_dir.as_deref());
        }
        size()
    }

    /// Makes the next load of chat model `id` a split one over cluster link `name`, this side
    /// holding `bytes` (None: a whole load again). False when the model is not listed.
    pub fn set_split(&self, id: &str, split: Option<(String, u64)>) -> bool {
        match self.find(id) {
            Ok(e) => {
                *lock(&e.split) = split;
                true
            }
            Err(_) => false,
        }
    }

    /// Unloads model `id` now: false when it was not loaded, a 409 while a request uses it.
    pub fn unload(&self, id: &str) -> ApiResult<bool> {
        let e = self.find(id)?;
        let mut g = e
            .try_idle()
            .ok_or_else(|| ApiError::new(409, format!("{id} is in use; try again once its request is done")))?;
        let was = g.take().is_some();
        e.unloaded();
        if was && self.log {
            eprintln!("[unloaded {id}]");
        }
        Ok(was)
    }

    /// Loads model `id` now if it is not loaded (fetching it first when needed), reporting to
    /// `on` as [`Registry::acquire_with`] does; returns its kind.
    pub fn load_now(&self, id: &str, on: OnStage<'_, '_>) -> ApiResult<Kind> {
        let e = self.find(id)?;
        let kind = match e.kind() {
            Some(k) => k,
            None => self.detect(e).map_err(|err| detect_error(id, &err))?.0,
        };
        drop(self.acquire_with(id, kind, Some(on))?);
        Ok(kind)
    }

    /// The whitelist's models with their state.
    pub fn status(&self) -> Vec<EntryStatus> {
        self.active()
            .into_iter()
            .map(|e| EntryStatus {
                spec: e.spec.clone(),
                kind: e.listed_kind(),
                loaded: e.bytes.load(Ordering::Relaxed) > 0,
                busy: e.busy(),
                bytes: e.bytes.load(Ordering::Relaxed),
                vram: e.vram.load(Ordering::Relaxed),
                details: lock(&e.details).clone(),
                idle_secs: now_ms().saturating_sub(e.used_at.load(Ordering::Relaxed)) as f64 / 1e3,
                fingerprint: lock(&e.fingerprint).clone(),
                caps: *lock(&e.caps),
                split: lock(&e.split).as_ref().map(|s| s.0.clone()),
            })
            .collect()
    }

    /// Unloads model `id`, waiting up to `wait` for the request using it to end (after
    /// cancelling it, say). False when it was not loaded; a 409 when it is still in use.
    pub fn unload_waiting(&self, id: &str, wait: std::time::Duration) -> ApiResult<bool> {
        let t0 = std::time::Instant::now();
        loop {
            match self.unload(id) {
                Err(e) if e.status == 409 && t0.elapsed() < wait => std::thread::sleep(std::time::Duration::from_millis(25)),
                r => return r,
            }
        }
    }

    /// `f` on every loaded chat engine that is idle (never waits): `(id, f's result)`.
    pub fn each_idle_engine<R>(&self, mut f: impl FnMut(&mut Engine) -> R) -> Vec<(String, R)> {
        let mut out = Vec::new();
        for e in self.active() {
            let pool = match e.slot.try_lock().ok().as_deref() {
                Some(Some(Loaded::Language(_, pool))) => pool.clone(),
                _ => continue,
            };
            for r in pool.each_idle(&mut f) {
                out.push((e.spec.id.clone(), r));
            }
        }
        out
    }

    /// Whether a model whose files are under `folder` is loaded or in use.
    pub fn uses_folder(&self, folder: &Path) -> bool {
        let real = std::fs::canonicalize(folder).unwrap_or_else(|_| folder.to_path_buf());
        self.all().into_iter().any(|e| {
            (e.bytes.load(Ordering::Relaxed) > 0 || e.busy())
                && crate::model_cache::folder_of(&e.spec.source, self.cache_dir.as_deref())
                    .and_then(|f| std::fs::canonicalize(f).ok())
                    .is_some_and(|f| f == real)
        })
    }

    /// The memory the loaded models may take together, in bytes (None: unlimited).
    pub fn budget(&self) -> Option<u64> {
        self.budget
    }

    /// The model's kind, detected now when it is not known yet (a repo id not fetched has its
    /// small files fetched for this).
    pub fn kind_of(&self, id: &str) -> ApiResult<Kind> {
        let e = self.find(id)?;
        match e.kind() {
            Some(k) => Ok(k),
            None => Ok(self.detect(e).map_err(|err| detect_error(id, &err))?.0),
        }
    }

    /// `f` on the loaded model when it is loaded and idle (never waits, never loads).
    pub fn peek<R>(&self, id: &str, f: impl FnOnce(&mut Loaded) -> R) -> Option<R> {
        let e = self.lookup(id)?;
        let mut g = e.slot.try_lock().ok()?;
        g.as_mut().map(f)
    }

    /// The model's files when they are on disk (a local path, or a repo in the cache).
    pub fn local_path(&self, id: &str) -> Option<PathBuf> {
        let e = self.lookup(id)?;
        local_path(&e.spec.source, self.cache_dir.as_deref())
    }

    /// The cache directory repo ids are fetched to (None: the default).
    pub fn cache_dir(&self) -> Option<&Path> {
        self.cache_dir.as_deref()
    }

    /// Checks that `id` is listed and, when its kind is already known, that it is `want`.
    pub fn check(&self, id: &str, want: Kind) -> ApiResult<()> {
        self.checked_entry(id, want).map(|_| ())
    }

    /// A choice-only engine shares the language model pool, but cannot
    /// generate text. Reject it before a model load or the first SSE header.
    pub(super) fn check_chat(&self, id: &str) -> ApiResult<()> {
        let entry = self.checked_entry(id, Kind::Chat)?;
        if entry.tasks().is_some_and(|t| t.caps.contains(&crate::advisor::Cap::Choice)) {
            return Err(ApiError::bad("This model scores choices only. Use /v1/decide with kind=choice").param("model"));
        }
        Ok(())
    }

    fn checked_entry(&self, id: &str, want: Kind) -> ApiResult<&Entry> {
        let e = self.find(id)?;
        match e.kind() {
            Some(k) if k != want => Err(self.wrong_kind(e, k, want)),
            _ => Ok(e),
        }
    }

    /// A single ZONOS3-Small speech lease also serves audio input and text replies.
    /// Use the detected tasks of the registered source, never the public alias.
    pub(super) fn zonos_small(&self, id: &str) -> bool {
        self.lookup(id)
            .and_then(Entry::tasks)
            .is_some_and(|t| t.kind == Kind::Speech && t.caps.contains(&crate::advisor::Cap::SpeechToText))
    }

    /// These checkpoints share a single load between chat and image generation.
    pub(super) fn vision_chat(&self, id: &str) -> Option<ImageKind> {
        match *lock(&self.lookup(id)?.detected) {
            Some((Kind::Image, Some(kind @ (ImageKind::Janus | ImageKind::Bagel)))) => Some(kind),
            _ => None,
        }
    }

    /// A panorama entry selects one adapter at load time. Check its inputs
    /// before fetching either the adapter or the corresponding FLUX base.
    pub(super) fn check_image(&self, id: &str) -> ApiResult<Option<WorldMode>> {
        let e = self.checked_entry(id, Kind::Image)?;
        if matches!(*lock(&e.detected), Some((Kind::Image, Some(ImageKind::HunyuanWorld)))) {
            Ok(Some(world_mode(e.spec.option("world_mode").unwrap_or("text"))?))
        } else {
            Ok(None)
        }
    }

    /// Image operations supported by the detected pipeline. Use the
    /// same metadata as the loader, even for a local path or alias.
    /// No model slot, files or network access are needed for listing.
    pub(super) fn image_capabilities(&self, id: &str) -> Option<&'static [crate::advisor::Cap]> {
        let e = self.lookup(id)?;
        let Some((Kind::Image, Some(kind))) = *lock(&e.detected) else {
            return None;
        };
        if let Some(tasks) = e.tasks().filter(|t| t.kind == Kind::Image) {
            return Some(tasks.caps);
        }
        kind.capabilities(Some(&e.spec))
    }

    pub(super) fn sd_kind(&self, id: &str) -> Option<SdKind> {
        match *lock(&self.lookup(id)?.detected) {
            Some((Kind::Image, Some(ImageKind::Sd(kind)))) => kind,
            _ => None,
        }
    }

    pub(super) fn sd_lora_ids(&self, id: &str) -> Vec<&str> {
        let Some(e) = self.lookup(id) else { return vec![] };
        if matches!(*lock(&e.detected), Some((_, Some(kind))) if !matches!(kind, ImageKind::Sd(_))) {
            return vec![];
        }
        super::media::lora_ids(&e.spec)
    }

    pub(super) fn is_flux(&self, id: &str) -> bool {
        self.lookup(id)
            .is_some_and(|e| matches!(*lock(&e.detected), Some((Kind::Image, Some(ImageKind::Flux)))))
    }

    pub(super) fn is_layered(&self, id: &str) -> bool {
        self.image_capabilities(id)
            .is_some_and(|caps| caps.contains(&crate::advisor::Cap::LayerDecomposition))
    }

    /// The input contract for a registered panorama model, including when
    /// the client is a user key and cannot read model paths or options.
    pub(super) fn panorama_mode(&self, id: &str) -> Option<&'static str> {
        Some(match self.check_image(id).ok()?? {
            WorldMode::Text => "text",
            WorldMode::Image => "image",
            WorldMode::Scene => "scene",
            WorldMode::Sky => "sky",
        })
    }

    /// [`wrong_kind`], and for a chat request to an Orpheus checkpoint (a Llama that the server
    /// lists as a speech model) what to do instead.
    fn wrong_kind(&self, e: &Entry, kind: Kind, want: Kind) -> ApiError {
        let mut err = wrong_kind(&e.spec.id, kind, want);
        if kind == Kind::Speech && want == Kind::Chat && is_orpheus_source(&e.spec.source, self.cache_dir.as_deref()) {
            err.message.push_str(
                " (Orpheus is served as text to speech: POST /v1/audio/speech; the model option kind=chat serves its language model as text instead)",
            );
        }
        err
    }

    /// Waits for the model, loads it if needed, and checks its kind.
    pub fn acquire(&self, id: &str, want: Kind) -> ApiResult<Lease<'_>> {
        self.acquire_with(id, want, None)
    }

    /// [`Registry::acquire`] reporting what it waits for to `on`: another request holding the
    /// model, the files being fetched, the load.
    pub fn acquire_with(&self, id: &str, want: Kind, mut on: Option<OnStage<'_, '_>>) -> ApiResult<Lease<'_>> {
        let gone = || ApiError::new(499, "the client closed the request");
        let entry = self.find(id)?;
        // The request this thread runs (the status page's), which may be cancelled while it
        // waits.
        let task = activity::current();
        activity::set_model(id);
        let mut guard = match (&mut on, entry.slot.try_lock()) {
            (_, Ok(g)) => g,
            (_, Err(std::sync::TryLockError::Poisoned(p))) => p.into_inner(),
            (None, Err(std::sync::TryLockError::WouldBlock)) if task.is_none() => lock(&entry.slot),
            // In use: say so every two seconds until it is free.
            (on, Err(std::sync::TryLockError::WouldBlock)) => {
                activity::set_stage(activity::Stage::Queued);
                activity::note("waiting for the model, which another request or a load holds");
                let mut next = std::time::Instant::now();
                loop {
                    if activity::cancelled() {
                        return Err(activity::cancelled_error());
                    }
                    if std::time::Instant::now() >= next {
                        if let Some(on) = on.as_mut()
                            && !on(&Stage::Waiting)
                        {
                            return Err(gone());
                        }
                        next = std::time::Instant::now() + std::time::Duration::from_secs(2);
                    }
                    std::thread::sleep(std::time::Duration::from_millis(20));
                    match entry.slot.try_lock() {
                        Ok(g) => break g,
                        Err(std::sync::TryLockError::Poisoned(p)) => break p.into_inner(),
                        Err(std::sync::TryLockError::WouldBlock) => {}
                    }
                }
            }
        };
        if activity::cancelled() {
            return Err(activity::cancelled_error());
        }
        if guard.is_none() && self.refusing.load(Ordering::SeqCst) {
            return Err(ApiError::new(503, format!("{id} is not loaded: the server is restarting")));
        }
        if guard.is_none() {
            activity::set_stage(activity::Stage::Loading);
            let load = || -> ApiResult<Loaded> {
                let (kind, image) = self.detect(entry).map_err(|e| detect_error(id, &e))?;
                if kind != want {
                    return Err(self.wrong_kind(entry, kind, want));
                }
                self.load(entry, kind, image)
                    .map_err(|e| no_room(&e).unwrap_or_else(|| ApiError::new(500, format!("load {id}: {e:#}"))))
            };
            *guard = Some(match &mut on {
                None if task.is_none() => load()?,
                on => {
                    if let Some(on) = on.as_mut()
                        && !on(&Stage::Loading)
                    {
                        return Err(gone());
                    }
                    // Downloads report through the hook; once the last file is whole the rest
                    // of the wait is the load.
                    #[cfg(feature = "hf")]
                    {
                        // (What the hub gives this download, for the cluster's placement.)
                        let mut meter = super::cluster::place::DownloadMeter::default();
                        let mut hook = |p: &crate::hf::Progress| {
                            let last = p.count > 0 && p.index == p.count && p.total == Some(p.done);
                            if p.index > 0 {
                                activity::download(p.done, p.total);
                                meter.report(p.file, p.done);
                                if last {
                                    meter.finish();
                                    activity::set_stage(activity::Stage::Loading);
                                }
                            }
                            let Some(on) = on.as_mut() else { return !activity::cancelled() };
                            !activity::cancelled()
                                && on(&Stage::Downloading {
                                    file: p.file,
                                    index: p.index,
                                    count: p.count,
                                    done: p.done,
                                    total: p.total,
                                })
                                && (!last || on(&Stage::Loading))
                        };
                        crate::hf::with_progress(&mut hook, || Ok(load())).map_err(|_| {
                            if activity::cancelled() {
                                activity::cancelled_error()
                            } else {
                                gone()
                            }
                        })??
                    }
                    // Without `hf` nothing is downloaded: the wait is the load alone.
                    #[cfg(not(feature = "hf"))]
                    load()?
                }
            });
        }
        let kind = guard.as_ref().unwrap().kind();
        if kind != want {
            return Err(self.wrong_kind(entry, kind, want));
        }
        if let Some(t) = &task {
            if let Some(h) = guard.as_ref().unwrap().cancel_hook() {
                t.on_cancel(h);
            }
            activity::set_stage(activity::Stage::Generating);
            activity::note("in the model's code");
        }
        entry.last_used.store(self.clock.fetch_add(1, Ordering::Relaxed), Ordering::Relaxed);
        entry.used_at.store(now_ms(), Ordering::Relaxed);
        entry.served.store(true, Ordering::Relaxed);
        Ok(Lease { entry, guard })
    }

    /// [`Registry::acquire_with`] for a chat model, returning as soon as it is loaded: the
    /// sessions of its pool are taken per request ([`ChatLease::engine`]), so that up to
    /// `parallel` requests run at once.
    pub fn acquire_chat(&self, id: &str, on: Option<OnStage<'_, '_>>) -> ApiResult<ChatLease<'_>> {
        self.acquire_language(id, Kind::Chat, on)
    }

    /// Rerankers use the same session pool, but only answer scoring requests.
    pub fn acquire_reranker(&self, id: &str) -> ApiResult<ChatLease<'_>> {
        self.acquire_language(id, Kind::Rerank, None)
    }

    fn acquire_language(&self, id: &str, kind: Kind, on: Option<OnStage<'_, '_>>) -> ApiResult<ChatLease<'_>> {
        let lease = self.acquire_with(id, kind, on)?;
        let entry = lease.entry;
        let Some(Loaded::Language(_, pool)) = lease.guard.as_ref() else {
            unreachable!()
        };
        let pool = pool.clone();
        // Counted in before the slot is released: the model is not unloaded under the request.
        entry.inuse.fetch_add(1, Ordering::SeqCst);
        drop(lease);
        Ok(ChatLease { entry, pool })
    }

    /// Writes the snapshot a loaded chat model's prompt cache has waiting (see
    /// [`crate::engine::Engine::flush_prompt_cache`]); nothing if the model is not loaded.
    pub fn flush_prompt_cache(&self, id: &str) {
        let Ok(e) = self.find(id) else { return };
        let pool = match lock(&e.slot).as_ref() {
            Some(Loaded::Language(_, pool)) => pool.clone(),
            _ => return,
        };
        // (A busy session flushes its own when its next conversation moves its cache.)
        for r in pool.each_idle(|engine| engine.flush_prompt_cache()) {
            if let Err(err) = r {
                eprintln!("[{id}: prompt cache: {err:#}]");
            }
        }
    }

    /// `(id, kind, loaded)` of every model.
    pub fn list(&self) -> Vec<(String, Option<Kind>, bool)> {
        self.active()
            .into_iter()
            .map(|e| (e.spec.id.clone(), e.listed_kind(), e.bytes.load(Ordering::Relaxed) > 0))
            .collect()
    }

    /// The listed kind and, separately, what the chat engine observed on its most recent load.
    pub(super) fn list_capabilities(&self) -> impl Iterator<Item = (String, Option<Kind>, bool, Option<crate::engine::Capabilities>)> {
        self.active().into_iter().map(|e| {
            (
                e.spec.id.clone(),
                e.listed_kind(),
                e.bytes.load(Ordering::Relaxed) > 0,
                *lock(&e.caps),
            )
        })
    }

    /// Why chat model `id` takes no images, as its engine said when it was loaded (None: it
    /// takes them, or it has not been loaded yet).
    pub fn no_images(&self, id: &str) -> Option<String> {
        let e = self.lookup(id)?;
        lock(&e.no_images).clone()
    }

    fn vad_dir(&self, spec: &ModelSpec) -> Result<PathBuf> {
        #[cfg(feature = "hf")]
        if spec.source == crate::gigaam::vad::CDN_ID {
            return crate::hf::fetch_release(&spec.source, self.cache_dir.as_deref());
        }
        self.path_of(spec).context("GigaAM VAD requires a local checkpoint")
    }

    /// Fetches every model (and detects its kind).
    pub fn download(&self) -> Result<()> {
        for e in self.active() {
            if external_runtime(&e.spec.source) {
                // Managed by a separately started local runtime.
                continue;
            }
            #[cfg(feature = "media")]
            if super::video::avatar::is_source(&e.spec.source) {
                super::video::avatar::resolve(&e.spec, self.cache_dir.as_deref())?;
                continue;
            }
            if let (_, Some(ImageKind::HunyuanWorld)) = self.detect(e)? {
                // As for the CLI, only the selected adapter. The FLUX base is separate.
                let mode = world_mode(e.spec.option("world_mode").unwrap_or("text"))?;
                hunyuan_world::resolve_adapter(Path::new(&e.spec.source), mode, self.cache_dir.as_deref())?;
            } else if e.spec.source == crate::gigaam::vad::CDN_ID {
                self.vad_dir(&e.spec)?;
            } else if crate::demucs::is_model_name(&e.spec.source) {
                crate::demucs::resolve(&e.spec.source, self.cache_dir.as_deref())?;
            } else if e.spec.source.contains('/') && !Path::new(&e.spec.source).exists() {
                crate::engine::resolve_model_for(
                    &e.spec.source,
                    self.cache_dir.as_deref(),
                    &spec_mmproj(&e.spec),
                    spec_draft(&e.spec),
                )
                .with_context(|| e.spec.id.clone())?;
            }
        }
        Ok(())
    }

    /// Loads every model (as far as the memory budget allows: later ones may unload earlier ones).
    pub fn preload(&self) -> Result<()> {
        for e in self.active() {
            if external_runtime(&e.spec.source) {
                // Managed by a separately started local runtime.
                continue;
            }
            let mut g = lock(&e.slot);
            if g.is_none() {
                let (kind, image) = self.detect(e)?;
                *g = Some(self.load(e, kind, image).with_context(|| format!("load {}", e.spec.id))?);
            }
            e.last_used.store(self.clock.fetch_add(1, Ordering::Relaxed), Ordering::Relaxed);
            e.used_at.store(now_ms(), Ordering::Relaxed);
        }
        Ok(())
    }

    /// Unloads idle models, least recently used first, until `need` more bytes fit in the budget
    /// (`u64::MAX`: all of them). Models in use are skipped.
    pub fn unload_idle(&self, need: u64) {
        self.make_room(None, need);
    }

    /// Unloads idle models, least recently used first, until `need` more bytes fit: in the
    /// budget, in the memory the system can still give (keeping its reserve, see
    /// [`crate::platform::memory_headroom`]) and, for `gpu`, in the GPU's free memory (only
    /// models that took some of it are unloaded for that). `u64::MAX`: all of them.
    fn make_room_for(&self, except: Option<&Entry>, need: u64, gpu: bool) {
        let budget = self.budget.unwrap_or(u64::MAX);
        let mut tried: Vec<*const Entry> = Vec::new();
        let entries = self.all();
        loop {
            // (With what is held beside the list, and the load under way: they take the same
            // memory, and nothing here can unload them.)
            let used: u64 = entries.iter().map(|e| e.bytes.load(Ordering::Relaxed)).sum::<u64>()
                + self.outside()
                + self.loading_bytes.load(Ordering::Relaxed);
            let all = need == u64::MAX;
            let over_budget = all || used.saturating_add(need) > budget;
            let short_ram = !all && crate::platform::memory_headroom().is_some_and(|h| h < need);
            // On the GPU: what the model can put there (at most the device, less a spare).
            let short_vram =
                !all && gpu && device_memory().is_some_and(|(free, total)| free < need.min(total.saturating_sub(VRAM_SPARE)) + VRAM_SPARE);
            if !over_budget && !short_ram && !short_vram {
                return;
            }
            // Release disposable adapter weights before evicting an entire
            // model. Explicit unload-all still takes the models themselves.
            if !all
                && entries.iter().copied().any(|e| {
                    except.is_none_or(|x| !std::ptr::eq(e, x))
                        && (over_budget || short_ram || e.may_hold_device_weights())
                        && e.discard_blends()
                })
            {
                continue;
            }
            let victim = entries
                .iter()
                .copied()
                .filter(|e| e.bytes.load(Ordering::Relaxed) > 0)
                .filter(|e| over_budget || short_ram || e.may_hold_device_weights())
                .filter(|e| except.is_none_or(|x| !std::ptr::eq(*e, x)) && !tried.contains(&(*e as *const Entry)))
                .min_by_key(|e| e.last_used.load(Ordering::Relaxed));
            let Some(v) = victim else { return };
            tried.push(v as *const Entry);
            let why = if over_budget {
                "to make room"
            } else if short_ram {
                "to make room in memory"
            } else {
                "to make room on the GPU"
            };
            self.drop_model(v, why);
        }
    }

    fn make_room(&self, except: Option<&Entry>, need: u64) {
        self.make_room_for(except, need, false);
    }

    /// Unloads the least recently used idle model that runs on the device, for a request of
    /// another model that found no memory there ([`crate::gpu::decode::add_model_hook`]): a
    /// decode plan, the weights it reads or a session's KV copies. False when no such model
    /// is idle. The model comes back at its next request (a load). The models a request used
    /// go first: one that was only loaded may hold next to nothing there (six Qwen3.5-4B
    /// preloaded without the load's check: 0.3 GB of the card each, 3.1 GB once used), and
    /// unloading it would free no room and cost its next request a load.
    pub(crate) fn free_device_model(&self) -> bool {
        let entries = self.all();
        let mut victims: Vec<&Entry> = entries
            .iter()
            .copied()
            .filter(|e| e.bytes.load(Ordering::Relaxed) > 0)
            .filter(|e| {
                e.may_hold_device_weights()
                    || lock(&e.details)
                        .as_ref()
                        .is_some_and(|d| d.device.as_deref().is_some_and(|d| d != "cpu"))
            })
            .collect();
        victims.sort_by_key(|e| (!e.served.load(Ordering::Relaxed), e.last_used.load(Ordering::Relaxed)));
        if victims.iter().any(|e| e.discard_blends()) {
            return true;
        }
        victims
            .into_iter()
            .any(|v| self.drop_model(v, "to make room on the device for a request of another model"))
    }

    /// Unloads `e` unless a request uses it (true when it did).
    fn drop_model(&self, e: &Entry, why: &str) -> bool {
        let Some(mut g) = e.try_idle() else { return false };
        if g.take().is_none() {
            return false;
        }
        let b = e.unloaded();
        if self.log {
            eprintln!("[unloaded {} ({:.1} GB) {why}]", e.spec.id, b as f64 / 1e9);
        }
        true
    }

    /// The loaded chat models' session pools.
    fn chat_pools(&self) -> Vec<(String, Arc<EnginePool>)> {
        self.active()
            .into_iter()
            .filter_map(|e| match e.slot.try_lock().ok().as_deref() {
                Some(Some(Loaded::Language(_, pool))) => Some((e.spec.id.clone(), pool.clone())),
                _ => None,
            })
            .collect()
    }

    /// Bytes the chat models' sessions' caches hold together (as last measured).
    pub fn session_cache_bytes(&self) -> u64 {
        self.chat_pools().iter().map(|(_, p)| p.cache_bytes()).sum()
    }

    /// Evicts idle sessions' caches over [`Registry::session_cache`] (see
    /// [`super::ServerOptions::session_cache`]); returns the bytes freed.
    pub fn trim_sessions(&self) -> u64 {
        match self.session_cache {
            Some(b) => self.evict_sessions(b, false).1,
            None => 0,
        }
    }

    /// Evicts the idle sessions' caches of every chat model, least recently used first
    /// ([`EnginePool::evict`]), until they hold at most `budget` bytes together; with `pressure`
    /// (the system short of memory), the least recently used one whatever the budget, more while
    /// it stays short. The most recently used idle session is kept for the budget. Returns the
    /// sessions evicted and the bytes freed.
    pub fn evict_sessions(&self, budget: u64, pressure: bool) -> (usize, u64) {
        let pools = self.chat_pools();
        let mut idle: Vec<(usize, crate::engine::IdleCache)> = pools
            .iter()
            .enumerate()
            .flat_map(|(i, (_, p))| p.idle_caches().into_iter().map(move |c| (i, c)))
            .collect();
        idle.sort_by_key(|(_, c)| c.used);
        if !pressure {
            // (The last one is the most recently used.)
            idle.pop();
        }
        let (mut n, mut freed) = (0, 0);
        for (i, c) in idle {
            let short = pressure && crate::platform::memory_headroom() == Some(0);
            if pressure {
                if n > 0 && !short {
                    break;
                }
            } else if pools.iter().map(|(_, p)| p.cache_bytes()).sum::<u64>() <= budget {
                break;
            }
            if !pressure && c.bytes == 0 {
                continue;
            }
            let (id, pool) = &pools[i];
            match pool.evict(c.index) {
                Some(Ok(b)) => {
                    n += 1;
                    freed += b;
                    if self.log {
                        let why = if short {
                            "the system is short of memory"
                        } else {
                            "over the session cache budget"
                        };
                        eprintln!(
                            "[{id}: session {} let go of its cache ({} tokens, {:.2} GB): {why}]",
                            c.index,
                            c.tokens,
                            b as f64 / 1e9
                        );
                    }
                }
                Some(Err(e)) => eprintln!("[{id}: session {}: {e:#}]", c.index),
                None => {}
            }
        }
        (n, freed)
    }

    /// The background upkeep ([`super::Api`] runs it every few seconds): unloads the models idle
    /// for `idle` or longer, and while the system is short of memory (below its reserve, other
    /// programs' demand included), the least recently used idle model.
    pub fn sweep(&self, idle: Option<std::time::Duration>) {
        let now = now_ms();
        let loaded = || self.all().into_iter().filter(|e| e.bytes.load(Ordering::Relaxed) > 0);
        if let Some(idle) = idle {
            for e in loaded() {
                let since = now.saturating_sub(e.used_at.load(Ordering::Relaxed));
                if since >= idle.as_millis() as u64 && !e.busy() {
                    self.drop_model(e, &format!("after {} idle", minutes(since)));
                }
            }
        }
        self.trim_sessions();
        // Short of memory: the idle sessions' caches go first, then idle models.
        if crate::platform::memory_headroom() == Some(0) && self.evict_sessions(u64::MAX, true).0 == 0 {
            let mut idle: Vec<&Entry> = loaded().filter(|e| !e.busy()).collect();
            idle.sort_by_key(|e| e.last_used.load(Ordering::Relaxed));
            for e in idle {
                if self.drop_model(e, "(the system is short of memory)") {
                    break;
                }
            }
        }
    }

    /// The model's kind (and image pipeline), from the `kind` option and its files; a repo id
    /// that is not in the cache yet has its small files fetched for this.
    fn detect(&self, e: &Entry) -> Result<(Kind, Option<ImageKind>)> {
        if let Some(d) = *lock(&e.detected) {
            return Ok(d);
        }
        #[cfg(feature = "media")]
        if super::video::magi::is_source(&e.spec.source) {
            return Ok((Kind::Video, None));
        }
        if crate::magi2::is_repo(&e.spec.source) {
            if crate::magi2::is_w3a8(Path::new(&e.spec.source)) {
                bail!("{}", crate::magi2::W3A8_STATUS);
            }
            bail!("only MAGI-2-preview can serve video jobs. Use sand-ai/MAGI-2-preview with the media feature (docs/magi2.md)");
        }
        let given = e.spec.option("kind").and_then(Kind::parse);
        let d = match given {
            Some(k) if k != Kind::Image => (k, None),
            // Told apart by its name: the repository has no config.json to probe.
            _ if crate::zonos::small::is_small(Path::new(&e.spec.source)) || crate::zonos::is_zonos(Path::new(&e.spec.source)) => {
                (Kind::Speech, None)
            }
            _ if crate::ltx::is_repo(&e.spec.source) => (Kind::Video, None),
            _ if crate::model_cache::qwen21_pipeline(&e.spec.source).is_some() => {
                (Kind::Image, Some(ImageKind::QwenImage(crate::qwen_image::Kind::V21)))
            }
            _ if hunyuan_world::is_world(Path::new(&e.spec.source)) => (Kind::Image, Some(ImageKind::HunyuanWorld)),
            _ if !Path::new(&e.spec.source).exists() && crate::fish::is_drama(Path::new(&e.spec.source)) => (Kind::Speech, None),
            _ if e.spec.source == crate::gigaam::vad::CDN_ID => (Kind::Vad, None),
            _ if crate::demucs::is_model_name(&e.spec.source) => (Kind::Separation, None),
            _ if !Path::new(&e.spec.source).exists() && crate::voice_isolator::is_repo_id(&e.spec.source) => (Kind::Isolation, None),
            _ if !Path::new(&e.spec.source).exists() && crate::ocria::is_repo_id(&e.spec.source) => (Kind::Ocr, None),
            // One file of a repository that the catalog lists as a video model (Sulphur-3's
            // single-file transformers): its kind there, without fetching the file to tell.
            _ if !Path::new(&e.spec.source).exists()
                && crate::model_cache::file_spec(&e.spec.source).is_some()
                && crate::advisor::lookup(&e.spec.source).is_some_and(|m| m.kind == crate::advisor::Kind::Video) =>
            {
                (Kind::Video, None)
            }
            _ => {
                // A GGUF repository named without a file has nothing its kind is told from
                // (it would be called a chat model, whatever it is): the error of its load.
                if let Some(names) = cached_ggufs(&e.spec.source, self.cache_dir.as_deref()) {
                    let names: Vec<&str> = names.iter().map(String::as_str).collect();
                    bail!("{}", crate::model_cache::pick_quant_message(&e.spec.source, &names));
                }
                let path = self.probe_path(&e.spec)?;
                // The same for a repository not fetched yet that has none of those files: what
                // a fetch of it would say (nothing is downloaded for this).
                #[cfg(feature = "hf")]
                if !Path::new(&e.spec.source).exists() && !e.spec.source.contains(':') && !PROBE.iter().any(|f| path.join(f).is_file()) {
                    crate::hf::plan(&e.spec.source, self.cache_dir.as_deref())?;
                }
                let (k, img) = detect_path(&path, &e.spec.source);
                match given {
                    Some(Kind::Image) if img.is_none() => bail!("{}: not an image pipeline oxinfer knows", e.spec.source),
                    _ => (k, img),
                }
            }
        };
        let path = self.path_of(&e.spec);
        *lock(&e.tasks) = spec_tasks(&e.spec, Some(d.0), path.as_deref());
        *lock(&e.detected) = Some(d);
        Ok(d)
    }

    /// A local path holding enough of the model to tell its kind.
    fn probe_path(&self, spec: &ModelSpec) -> Result<PathBuf> {
        let source = spec.source.as_str();
        if let Some(p) = local_path(source, self.cache_dir.as_deref()) {
            return Ok(p);
        }
        if source.contains(':') {
            // org/name:QUANT, a GGUF file: the model itself (with its vision projector and its
            // draft, as the load fetches them).
            return crate::engine::resolve_model_for(source, self.cache_dir.as_deref(), &spec_mmproj(spec), spec_draft(spec));
        }
        #[cfg(feature = "hf")]
        {
            crate::hf::resolve_files(source, &PROBE, self.cache_dir.as_deref())
        }
        #[cfg(not(feature = "hf"))]
        bail!("{source}: no such file or directory (built without the `hf` feature, so repo ids cannot be fetched)")
    }

    fn load(&self, e: &Entry, kind: Kind, image: Option<ImageKind>) -> Result<Loaded> {
        activity::note("waiting for another load to end");
        let _l = lock(&self.loading);
        let spec = &e.spec;
        let split = lock(&e.split).clone();
        let est = match (spec.option("memory_gb"), &split) {
            (Some(g), _) => (g.parse::<f64>().context("memory_gb")? * 1e9) as u64,
            (None, Some((_, bytes))) => *bytes,
            (None, None) => estimate(spec, self.cache_dir.as_deref()),
        };
        let budget = self.budget.unwrap_or(u64::MAX);
        // HunyuanWorld modes each load their own FLUX base. Make room for it
        // before placing weights or an idle panorama can force CPU fallback.
        let gpu = (matches!(kind, Kind::Chat | Kind::Rerank) || image == Some(ImageKind::HunyuanWorld))
            && spec.option("device").is_none_or(|d| !d.eq_ignore_ascii_case("cpu"));
        activity::note("unloading idle models to make room");
        self.make_room_for(Some(e), est.min(budget), gpu);
        // What cannot be unloaded stays: the model is not loaded beside it beyond what the
        // machine may hold (docs/server.md).
        if !self.can_hold(est) {
            return Err(anyhow::Error::new(NoRoom(self.held_text(&spec.id, est))));
        }
        struct Reserved<'a>(&'a AtomicU64);
        impl Drop for Reserved<'_> {
            fn drop(&mut self) {
                self.0.store(0, Ordering::Relaxed);
            }
        }
        self.loading_bytes.store(est, Ordering::Relaxed);
        let _reserved = Reserved(&self.loading_bytes);
        activity::note("reading the model into memory");
        let vram_before = device_memory();
        if self.log {
            // A GGUF in parts: the estimate is its first file's, which may hold the header
            // alone; the weights are the parts' sum (and may be streamed: the line after the
            // load says what stays in memory).
            let parts = local_path(&spec.source, self.cache_dir.as_deref())
                .filter(|p| crate::gguf::is_gguf(p))
                .map_or(0, |p| crate::safetensors::checkpoint_bytes(&p));
            if parts > est && spec.option("memory_gb").is_none() && split.is_none() {
                eprintln!("[loading {} ({}, {:.1} GB of weights)]", spec.id, kind.as_str(), parts as f64 / 1e9);
            } else {
                eprintln!("[loading {} ({}, ~{:.1} GB)]", spec.id, kind.as_str(), est as f64 / 1e9);
            }
        }
        let t0 = std::time::Instant::now();
        let opts: Vec<(&str, &str)> = spec
            .options
            .iter()
            .filter(|(k, _)| !server_key(k))
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        let cache = self.cache_dir.as_ref().map(|p| p.to_string_lossy().into_owned());
        let src = spec.source.as_str();
        let loaded = match kind {
            Kind::Chat | Kind::Rerank => {
                let mut o = EngineOptions {
                    cache_dir: self.cache_dir.clone(),
                    prompt_cache: self.prompt_cache.clone(),
                    prompt_cache_gb: self.prompt_cache_gb,
                    prompt_clock: self.prompt_clock.clone(),
                    ..Default::default()
                };
                for (k, v) in &opts {
                    o.set(k, v)?;
                }
                // The cluster's automatic split: plain decoding, the last layers on a member.
                if let Some((name, _)) = &split {
                    o.split = Some(format!("{}{name}", crate::split::CLUSTER_PREFIX));
                    o.prompt_cache = None;
                }
                let n = match spec.option("parallel") {
                    Some(v) => v
                        .parse::<usize>()
                        .map_err(|_| anyhow::anyhow!("parallel: expected a count, got {v:?}"))?,
                    None => self.parallel,
                };
                let mut b = crate::batch::BatchOptions::default();
                // A request waiting for its turn on the model says so (`GET /v1/requests`...).
                crate::batch::set_wait_hook(activity::turn_wait);
                crate::batch::set_host_hook(activity::on_host);
                if let Some(v) = spec.option("batch_fast") {
                    b.fast = matches!(v, "1" | "true" | "yes" | "on");
                    if !b.fast {
                        // Also where the backend's default is the fast kernels.
                        crate::batch::set_fast(false);
                    }
                }
                if let Some(v) = spec.option("decode_chunk") {
                    b.decode_chunk = v
                        .parse()
                        .map_err(|_| anyhow::anyhow!("decode_chunk: expected a count, got {v:?}"))?;
                }
                if let Some(v) = spec.option("decode_share") {
                    b.decode_share = v
                        .parse()
                        .ok()
                        .filter(|&p: &u32| p <= 95)
                        .ok_or_else(|| anyhow::anyhow!("decode_share: expected a percentage from 0 to 95, got {v:?}"))?;
                }
                if let Some(v) = spec.option("prompt_burst") {
                    b.prompt_burst = v
                        .parse()
                        .map_err(|_| anyhow::anyhow!("prompt_burst: expected milliseconds, got {v:?}"))?;
                }
                if let Some(v) = spec.option("prompt_rows") {
                    b.prompt_rows = v
                        .parse()
                        .map_err(|_| anyhow::anyhow!("prompt_rows: expected a count of tokens, got {v:?}"))?;
                }
                if let Some(v) = spec.option("prompt_share") {
                    let gb: f64 = v
                        .parse()
                        .ok()
                        .filter(|g: &f64| *g >= 0.0)
                        .ok_or_else(|| anyhow::anyhow!("prompt_share: expected GiB >= 0, got {v:?}"))?;
                    b.prompt_share = (gb * (1u64 << 30) as f64) as u64;
                }
                if let Some(v) = spec.option("max_batch") {
                    b.max_batch = v.parse().map_err(|_| anyhow::anyhow!("max_batch: expected a count, got {v:?}"))?;
                }
                Loaded::Language(kind, Arc::new(EnginePool::new(Engine::load(src, &o)?, n.max(1), b)))
            }
            Kind::Embedding => {
                let mut quant = Quant::Bf16;
                for (k, v) in &opts {
                    match *k {
                        "quant" => quant = Quant::parse(v).with_context(|| format!("quant={v}: expected bf16, q8 or q4"))?,
                        _ => bail!("unknown embedding model option {k:?} (quant)"),
                    }
                }
                let dir = crate::engine::resolve_model(src, self.cache_dir.as_deref())?;
                let files = Box::new(crate::safetensors::ModelFiles::open(&dir, false)?);
                // SAFETY: the files are boxed (their address is stable) and dropped after the
                // embedder, which is declared first in EmbedModel.
                let files_ref: &'static crate::safetensors::ModelFiles = unsafe { &*(&*files as *const _) };
                let emb = crate::embed::Embedder::load(&dir, files_ref, quant)?;
                Loaded::Embedding(Box::new(EmbedModel { emb, _files: files }))
            }
            Kind::Transcription => {
                let mut o = crate::whisper::TranscriberOptions {
                    cache_dir: self.cache_dir.clone(),
                    ..Default::default()
                };
                for (k, v) in &opts {
                    o.set(k, v)?;
                }
                // A build without a hub client can still open a complete CDN folder.
                #[cfg(not(feature = "hf"))]
                let cached = cdn_name(src).and_then(|_| self.path_of(spec));
                #[cfg(not(feature = "hf"))]
                let src = cached.as_deref().and_then(Path::to_str).unwrap_or(src);
                Loaded::Transcription(Box::new(crate::whisper::Transcriber::load(src, &o)?))
            }
            Kind::Speech if crate::zonos::small::is_small(Path::new(src)) => {
                let mut o = crate::zonos::ZonosOptions {
                    cache_dir: self.cache_dir.clone(),
                    exact: false,
                    ..Default::default()
                };
                for (k, v) in &opts {
                    match *k {
                        "exact" => o.exact = matches!(*v, "1" | "true" | "yes" | "on"),
                        "device" if matches!(*v, "cpu" | "auto") => {}
                        _ => bail!("unknown ZONOS3-Small option {k}={v} (exact, device=cpu or auto)"),
                    }
                }
                #[cfg(not(feature = "hf"))]
                let cached = self.path_of(spec);
                #[cfg(not(feature = "hf"))]
                let src = cached.as_deref().and_then(Path::to_str).unwrap_or(src);
                Loaded::ZonosSmall(Box::new(crate::zonos::small::Small::load(src, &o)?))
            }
            Kind::Speech if crate::zonos::is_zonos(Path::new(src)) => {
                let mut o = crate::zonos::ZonosOptions {
                    cache_dir: self.cache_dir.clone(),
                    ..Default::default()
                };
                for (k, v) in &opts {
                    match *k {
                        "threads" => o.threads = Some(v.parse().with_context(|| format!("threads: {v:?}"))?),
                        "decoder" => o.decoder = Some(v.to_string()),
                        "exact" => o.exact = matches!(*v, "1" | "true" | "yes" | "on"),
                        _ => bail!("unknown ZONOS3 option {k:?} (threads, decoder, exact)"),
                    }
                }
                Loaded::Zonos(Box::new(crate::zonos::Zonos::load(src, &o)?))
            }
            Kind::Speech if crate::fish::is_drama(Path::new(src)) => {
                let mut o = crate::fish::DramaOptions {
                    cache_dir: self.cache_dir.clone(),
                    ..Default::default()
                };
                for (k, v) in &opts {
                    match *k {
                        "threads" => o.threads = Some(v.parse().with_context(|| format!("threads: {v:?}"))?),
                        "mmap" => o.mmap = matches!(*v, "1" | "true" | "yes" | "on"),
                        "quant" => o.quant = crate::model::Quant::parse(v).with_context(|| format!("quant: {v:?} (bf16, q8, q4)"))?,
                        _ => bail!("unknown Drama 3 option {k:?} (threads, mmap, quant)"),
                    }
                }
                Loaded::Drama(Box::new(crate::fish::Drama::load(src, &o)?))
            }
            Kind::Speech if local_path(src, self.cache_dir.as_deref()).is_some_and(|p| crate::haru::is_haru(&p)) => {
                let mut o = crate::haru::HaruOptions {
                    cache_dir: self.cache_dir.clone(),
                    ..Default::default()
                };
                for (k, v) in &opts {
                    match *k {
                        "quant" => o.quant = Quant::parse(v).with_context(|| format!("quant: {v:?} (bf16, q8, q4)"))?,
                        "mmap" => o.mmap = matches!(*v, "1" | "true" | "yes" | "on"),
                        _ => bail!("unknown Haru option {k:?} (quant, mmap)"),
                    }
                }
                Loaded::Haru(Box::new(crate::haru::Haru::load(src, &o)?))
            }
            Kind::Speech if local_path(src, self.cache_dir.as_deref()).is_some_and(|p| crate::arktts::is_arktts(&p)) => {
                Loaded::Arktts(Box::new(crate::arktts::load_for_server(src, &opts, self.cache_dir.clone())?))
            }
            Kind::Speech => {
                let mut o = crate::tts::SpeakerOptions {
                    cache_dir: self.cache_dir.clone(),
                    ..Default::default()
                };
                for (k, v) in &opts {
                    o.set(k, v)?;
                }
                Loaded::Speech(Box::new(crate::tts::Speaker::load(src, &o)?))
            }
            Kind::Image => {
                let ik = image.context("not an image pipeline oxinfer knows")?;
                // The exact extra weight bytes are known after matching the
                // adapter to the checkpoint, before allocating each blend.
                let reserve = |bytes: u64| {
                    if self.loading_bytes.load(Ordering::Relaxed) == 0 && spec.option("memory_gb").is_none() {
                        self.loading_bytes
                            .store(estimate(spec, self.cache_dir.as_deref()), Ordering::Relaxed);
                    }
                    self.make_room_for(Some(e), bytes, false);
                    if self.limit.is_some_and(|l| self.held().saturating_add(bytes) > l) {
                        return Err(anyhow::Error::new(NoRoom(self.held_text(&spec.id, bytes))));
                    }
                    self.loading_bytes.fetch_add(bytes, Ordering::Relaxed);
                    Ok(())
                };
                Loaded::Image(Box::new(load_image(
                    ik,
                    src,
                    &opts,
                    self.cache_dir.as_deref(),
                    cache.as_deref(),
                    reserve,
                )?))
            }
            Kind::Video => Loaded::Video(load_video(spec, &opts, self.cache_dir.as_deref())?),
            Kind::Vad => {
                for (k, v) in &opts {
                    if *k != "device" || !matches!(*v, "auto" | "cpu") {
                        bail!("unknown GigaAM VAD option {k}={v} (device=cpu or auto)");
                    }
                }
                Loaded::Vad(Box::new(crate::gigaam::vad::Vad::load(&self.vad_dir(spec)?)?))
            }
            Kind::Separation => {
                let mut o = crate::demucs::DemucsOptions {
                    cache_dir: self.cache_dir.clone(),
                    ..Default::default()
                };
                for (k, v) in &opts {
                    o.set(k, v)?;
                }
                Loaded::Separation(Box::new(crate::demucs::Demucs::load(src, &o)?))
            }
            Kind::Isolation => {
                let mut o = crate::voice_isolator::IsolatorOptions {
                    cache_dir: self.cache_dir.clone(),
                    ..Default::default()
                };
                for (k, v) in &opts {
                    o.set(k, v)?;
                }
                Loaded::Isolation(Box::new(crate::voice_isolator::VoiceIsolator::load(src, &o)?))
            }
            Kind::Segmentation => {
                for (k, v) in &opts {
                    if *k != "device" || !matches!(*v, "cpu" | "auto") {
                        bail!("SAM 3 accepts only device=cpu or device=auto");
                    }
                }
                let dir = crate::engine::resolve_model(src, self.cache_dir.as_deref())?;
                Loaded::Segmentation(Box::new(crate::sam3::Sam3::load(&dir)?))
            }
            Kind::Depth => {
                let mut o = crate::depth_pro::DepthOptions {
                    cache_dir: self.cache_dir.clone(),
                    ..Default::default()
                };
                for (k, v) in &opts {
                    o.set(k, v)?;
                }
                Loaded::Depth(Box::new(crate::depth_pro::DepthPro::load(src, &o)?))
            }
            Kind::ComputerUse => bail!("{}", crate::skycua::STATUS),
            Kind::Ocr => {
                let mut o = crate::ocria::OcrOptions {
                    cache_dir: self.cache_dir.clone(),
                    ..Default::default()
                };
                for (k, v) in &opts {
                    o.set(k, v)?;
                }
                Loaded::Ocr(Box::new(crate::ocria::Ocria::load(src, &o)?))
            }
        };
        // Repo ids are resolved now: count what is on disk.
        let est = match (spec.option("memory_gb"), &split) {
            (Some(_), _) | (None, Some(_)) => est,
            (None, None) => estimate(spec, self.cache_dir.as_deref()),
        };
        e.bytes.store(est.clamp(1, budget), Ordering::Relaxed);
        if let Loaded::Image(image) = &loaded
            && let ImageModel::Sd(sd) = image.as_ref()
        {
            *lock(&e.detected) = Some((Kind::Image, Some(ImageKind::Sd(SdKind::loaded(sd.base())))));
            if let super::media::SdModel::Selectable { pipe, .. } = sd {
                e.account_blends(pipe.cached_weight_bytes());
            }
        }
        let vram = match (vram_before, device_memory()) {
            (Some((before, _)), Some((after, _))) => before.saturating_sub(after),
            // The GPU started with this load.
            (None, Some((after, total))) => total.saturating_sub(after),
            _ => 0,
        };
        e.vram.store(vram, Ordering::Relaxed);
        *lock(&e.details) = Some(loaded.details(t0.elapsed().as_secs_f64()));
        if let Loaded::Language(_, pool) = &loaded {
            let engine = pool.slot(0);
            *lock(&e.fingerprint) = Some(engine.prompt_cache_fingerprint().to_string());
            *lock(&e.no_images) = engine.image_input_error();
            let info = engine.info();
            let projector = spec_mmproj(&e.spec);
            let mut observed = engine.capabilities();
            let tasks = if let Some(assets) = engine.decision_assets().filter(|a| a.is_jeff()) {
                Some(Tasks::choice(Some(assets.max_choice_options())))
            } else if engine.decision_assets().is_some() {
                Some(Tasks::decisions(Tasks::chat_inputs(
                    info.family,
                    &info.path,
                    &projector,
                    &mut observed,
                )))
            } else {
                Tasks::detect(Some(kind), src, Some(&info.path), &projector)
                    .or_else(|| Tasks::chat_inputs(info.family, &info.path, &projector, &mut observed))
            };
            *lock(&e.caps) = Some(observed);
            *lock(&e.tasks) = tasks;
        } else if let Loaded::Image(model) = &loaded
            && let ImageModel::Flux(pipe) = &**model
        {
            *lock(&e.tasks) = Some(Tasks::flux(pipe));
        } else if let Loaded::Transcription(t) = &loaded {
            *lock(&e.tasks) = Some(Tasks::transcriber(src, t));
        } else if let Loaded::Speech(sp) = &loaded {
            *lock(&e.tasks) = Some(Tasks::speaker(sp.info().snac_encoder.then_some(true)));
        } else if let Loaded::ZonosSmall(_) = &loaded {
            *lock(&e.tasks) = Some(Tasks::zonos_small());
        } else if let Loaded::Zonos(z) = &loaded {
            *lock(&e.tasks) = Some(Tasks::speaker(
                super::capabilities::zonos_encoder(&z.info().backbone).then_some(false),
            ));
        } else if matches!(&loaded, Loaded::Drama(_) | Loaded::Arktts(_)) {
            *lock(&e.tasks) = Some(Tasks::speaker(Some(true)));
        }
        crate::model_cache::touch(src, self.cache_dir.as_deref());
        let streamer = lock(&e.details)
            .as_ref()
            .and_then(|d| d.streamer.as_ref())
            .and_then(|w| w.upgrade());
        // A streamed GGUF in parts: the estimate is its first file's (the header alone, a few
        // MB), under what the model keeps in memory. It counts what it keeps.
        if let (Some(s), None, None) = (&streamer, spec.option("memory_gb"), &split) {
            let resident = s.plan().resident_bytes;
            if resident > est {
                e.bytes.store(resident.clamp(1, budget), Ordering::Relaxed);
            }
        }
        if self.log {
            eprintln!(
                "[loaded {} in {:.1}s{}]",
                spec.id,
                t0.elapsed().as_secs_f64(),
                streamer.map_or(String::new(), |s| streamed_text(s.plan()))
            );
            // The adapters a `lora=` option attached (the CLI's line).
            if let Loaded::Language(_, pool) = &loaded {
                for l in pool.slot(0).loras() {
                    eprintln!("[{}: LoRA {}]", spec.id, l.summary());
                }
            }
        }
        Ok(loaded)
    }
}

/// What a streamed model's load line says after the time: the weights kept in memory and those
/// read from storage as they are used (whole layers a pass, and routed experts on demand
/// through a cache of the recently used ones).
fn streamed_text(p: &crate::stream::StreamPlan) -> String {
    let gb = |b: u64| b as f64 / 1e9;
    let mut t = format!(": streamed, {:.1} GB resident", gb(p.resident_bytes));
    if p.streamed_bytes > 0 {
        t += &format!(", {:.1} GB read every pass", gb(p.streamed_bytes));
    }
    if p.part_bytes > 0 {
        t += &format!(
            ", {:.1} GB of experts read on demand through a {:.1} GB cache",
            gb(p.part_bytes),
            gb(p.part_cache_bytes)
        );
    }
    t
}

/// The `mmproj` option of a model (what fetching a GGUF repository brings beside the model).
fn spec_mmproj(spec: &ModelSpec) -> crate::pixtral::Mmproj {
    spec.option("mmproj").map(crate::pixtral::Mmproj::parse).unwrap_or_default()
}

/// The draft a model's options ask for (what fetching a GGUF repository brings beside the
/// model), on the device they ask for ([`crate::dspark::Fetch::for_load`]: `device=cpu` on a
/// machine with a GPU fetches what the CPU run uses, not what the GPU would).
fn spec_draft(spec: &ModelSpec) -> crate::dspark::Fetch {
    spec_draft_on(spec, crate::dspark::Decodes::expected)
}

/// [`spec_draft`] with `expected` saying where a load asking for a device decodes
/// ([`crate::dspark::Decodes::expected`], which reads the process's backend once it has one).
fn spec_draft_on(spec: &ModelSpec, expected: impl FnOnce(crate::platform::DevicePref) -> crate::dspark::Decodes) -> crate::dspark::Fetch {
    use crate::dspark::Fetch;
    let set = |k: &str| spec.option(k).filter(|v| !v.is_empty());
    let mtp = set("mtp").is_some_and(|v| matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"));
    // (A device the load will refuse: nothing to predict, the load says so.)
    let device = set("device")
        .and_then(crate::platform::DevicePref::parse)
        .unwrap_or(crate::platform::DevicePref::Auto);
    match Fetch::for_options(set("draft"), mtp || set("mtp_from").is_some()) {
        Fetch::Default => Fetch::DefaultOn(expected(device)),
        f => f,
    }
}

pub(super) fn world_mode(value: &str) -> Result<WorldMode> {
    Ok(match value {
        "text" => WorldMode::Text,
        "image" => WorldMode::Image,
        "scene" => WorldMode::Scene,
        "sky" => WorldMode::Sky,
        _ => bail!("world_mode={value}: expected text, image, scene or sky"),
    })
}

fn load_image(
    ik: ImageKind,
    src: &str,
    opts: &[(&str, &str)],
    cache_dir: Option<&Path>,
    cache: Option<&str>,
    reserve: impl FnMut(u64) -> Result<()>,
) -> Result<ImageModel> {
    // Applies the options to a loader's option struct (with the cache directory when it takes one).
    macro_rules! options {
        ($o:expr, $cache:expr) => {{
            let mut o = $o;
            if $cache && let Some(c) = cache {
                o.set("cache_dir", c)?;
            }
            for (k, v) in opts {
                o.set(k, v)?;
            }
            o
        }};
    }
    Ok(match ik {
        ImageKind::Sd(_) => ImageModel::Sd(
            super::media::SdModel::load(
                src,
                opts,
                cache_dir,
                |path| crate::lora::resolve(&path.to_string_lossy(), cache_dir),
                reserve,
            )
            .map_err(|err| {
                if err.is::<crate::sd::named::WarmError>() && !err.is::<NoRoom>() {
                    eprintln!("[SD warm failed: {err:#}]");
                    anyhow::anyhow!(err.to_string())
                } else {
                    err
                }
            })?,
        ),
        ImageKind::Flux => ImageModel::Flux(crate::flux::Pipeline::load(
            src,
            &options!(crate::flux::LoadOptions::default(), true),
        )?),
        ImageKind::HunyuanWorld => {
            let mut mode = WorldMode::Text;
            let mut o = crate::flux::LoadOptions {
                cache_dir: cache_dir.map(Path::to_path_buf),
                ..Default::default()
            };
            for &(k, v) in opts {
                if k == "world_mode" {
                    mode = world_mode(v)?;
                } else {
                    o.set(k, v)?;
                }
            }
            ImageModel::HunyuanWorld(hunyuan_world::load(Path::new(src), mode, o)?, mode)
        }
        ImageKind::QwenImage(kind) => {
            let mut o = options!(crate::qwen_image::Options::default(), false);
            if let Some(path) = &o.text_encoder {
                if kind != crate::qwen_image::Kind::V21 {
                    bail!("text_encoder requires Qwen-Image-2.1 or Qwen-Image-2.1-Turbo");
                }
                o.text_encoder = Some(crate::qwen_image::resolve_text_encoder(&path.to_string_lossy(), cache_dir)?);
            }
            if let Some(path) = &o.transformer
                && !path.is_dir()
            {
                o.transformer = Some(crate::engine::resolve_file(&path.to_string_lossy(), cache_dir)?);
            }
            let dir = crate::engine::resolve_model(src, cache_dir)?;
            ImageModel::QwenImage(crate::qwen_image::Pipeline::load(&dir.to_string_lossy(), o)?)
        }
        ImageKind::OmniGen2 => ImageModel::OmniGen2(crate::omnigen2::Pipeline::load(
            src,
            options!(crate::omnigen2::Options::default(), false),
        )?),
        ImageKind::Step1x => ImageModel::Step1x(crate::step1x::Pipeline::load(
            src,
            options!(crate::step1x::Options::default(), false),
        )?),
        ImageKind::Bagel => ImageModel::Bagel(crate::bagel::Bagel::load(
            src,
            &options!(crate::bagel::LoadOptions::default(), true),
        )?),
        ImageKind::Moss => ImageModel::Moss(crate::moss_image::Pipeline::load(
            src,
            options!(crate::moss_image::Options::default(), true),
        )?),
        ImageKind::Flux2 => ImageModel::Flux2(crate::flux2::Pipeline::load(src, options!(crate::flux2::Options::default(), true))?),
        ImageKind::Janus => ImageModel::Janus(crate::janus::Janus::load(
            src,
            &options!(crate::janus::JanusOptions::default(), true),
        )?),
        ImageKind::NemotronImage => ImageModel::NemotronImage(crate::nemotron_image::NemotronImage::load(
            src,
            &options!(crate::nemotron_image::LoadOptions::default(), true),
        )?),
        ImageKind::Sd3 => ImageModel::Sd3(crate::sd3::Pipeline::load(
            src,
            &options!(crate::sd3::LoadOptions::default(), true),
        )?),
        ImageKind::H3Image => {
            let mut reuse = true;
            let gpu = crate::gpu::media_device(opts)?;
            let _scope = crate::gpu::cpu_scope(!gpu);
            let path = std::path::Path::new(src);
            let dir = if path.is_file() {
                path.to_path_buf()
            } else {
                crate::engine::resolve_model(src, cache_dir)?
            };
            let part = |v: &str| {
                if std::path::Path::new(v).exists() {
                    Ok(std::path::PathBuf::from(v))
                } else if v.ends_with(".safetensors") || v.ends_with(".gguf") {
                    crate::engine::resolve_file(v, cache_dir)
                } else {
                    crate::engine::resolve_model(v, cache_dir)
                }
            };
            let (mut te, mut vae, mut attention, mut inputs) = (None, None, None, None);
            for (k, v) in opts {
                match *k {
                    "text_encoder" => te = Some(part(v)?),
                    "vae" => vae = Some(part(v)?),
                    "device" => {}
                    "conditioning_cache" => reuse = crate::sd::parse_flag(k, v)?,
                    "attention" | "gpu_attention" => {
                        attention =
                            Some(crate::gpu::dit::AttnPrecision::parse(v).with_context(|| format!("{k}: {v:?} (half, split, f32)"))?)
                    }
                    "inputs" | "gpu_inputs" => {
                        inputs = Some(crate::gpu::dit::InputPrecision::parse(v).with_context(|| format!("{k}: {v:?} (half, split)"))?)
                    }
                    k => bail!("unknown MiniMax-H3-Image option {k:?} (text_encoder, vae, device, attention, inputs, conditioning_cache)"),
                }
            }
            let te = match te {
                Some(t) => t,
                None => crate::minimax_h3::find_text_encoder(&dir, cache_dir)?,
            };
            let mut p = if dir.is_file() {
                let vae = vae.context("a single-file MiniMax-H3-Image transformer needs the vae option (its image VAE file)")?;
                crate::minimax_h3::Pipeline::load_files(&dir, &vae, &te)?
            } else {
                crate::minimax_h3::Pipeline::load(&dir, &te)?
            };
            p.contexts.enabled = reuse;
            p.dit.gpu = gpu;
            p.vae.gpu = gpu;
            if attention.is_some() {
                p.dit.gpu_attention = attention;
            }
            if inputs.is_some() {
                p.dit.gpu_inputs = inputs;
            }
            ImageModel::H3Image(p)
        }
        ImageKind::KandinskySr => ImageModel::KandinskySr(crate::kandinsky_sr::Pipeline::load(
            src,
            options!(crate::kandinsky_sr::Options::default(), true),
        )?),
    })
}

/// Loads a MiniMax-H3 video model with its options
/// ([`crate::minimax_h3::video::load_with_options`]).
fn load_video(spec: &ModelSpec, opts: &[(&str, &str)], cache_dir: Option<&Path>) -> Result<VideoModel> {
    let src = spec.source.as_str();
    #[cfg(feature = "media")]
    if super::video::magi::is_source(src) {
        return Ok(VideoModel::Magi(super::video::magi::Model::load(src, opts, cache_dir)?));
    }
    #[cfg(feature = "media")]
    if super::video::avatar::is_source(src) {
        return Ok(VideoModel::Avatar(Box::new(super::video::avatar::Model::load(spec, cache_dir)?)));
    }
    let mut reuse = true;
    let mut parts = Vec::with_capacity(opts.len());
    for &(k, v) in opts {
        if k == "conditioning_cache" {
            reuse = crate::sd::parse_flag(k, v)?;
        } else {
            parts.push((k, v));
        }
    }
    // LTX-2.5 or LTX-2.3: a release's repository id (the parts a run reads fetched) or a local
    // folder / transformer file.
    let ltx = if crate::ltx::is_repo(src) || crate::ltx::is_ltx(Path::new(src)) {
        Some(src.to_string())
    } else {
        local_path(src, cache_dir)
            .filter(|p| crate::ltx::is_ltx(p))
            .map(|p| p.to_string_lossy().to_string())
    };
    if let Some(src) = ltx {
        let mut pipe = crate::ltx::api::load_with_options(&src, &parts, cache_dir)?;
        pipe.contexts.enabled = reuse;
        return Ok(VideoModel::Ltx(Box::new(pipe)));
    }
    let (mut pipe, steps) = crate::minimax_h3::video::load_with_options(src, &parts, cache_dir)?;
    pipe.contexts.enabled = reuse;
    pipe.references.enabled = reuse;
    Ok(VideoModel::H3 {
        pipe: Box::new(pipe),
        steps,
    })
}

/// Whether a model name a request gives may be listed on request ([`Registry::admit`]): a repo
/// id (`org/name`, `org/name:QUANT`), a cached GigaAM CDN model or a catalog preset.
pub(crate) fn auto_name(id: &str) -> bool {
    if crate::demucs::is_model_name(id) || cdn_name(id).is_some() {
        return !Path::new(id).exists();
    }
    if crate::advisor::preset(id).is_some() {
        return true;
    }
    // A catalog id that names one file of a repository (Sulphur-3's transformers).
    if crate::model_cache::file_spec(id).is_some() && crate::advisor::lookup(id).is_some() {
        return !Path::new(id).exists();
    }
    let repo = id.split_once(':').map_or(id, |(r, _)| r);
    let parts: Vec<&str> = repo.split('/').collect();
    parts.len() == 2
        && parts
            .iter()
            .all(|p| !p.is_empty() && !p.starts_with('.') && p.chars().all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c)))
        && id
            .split_once(':')
            .is_none_or(|(_, q)| !q.is_empty() && q.chars().all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c)))
        && !Path::new(id).exists()
}

/// The API error of a model whose kind could not be told. A repository of GGUF files named
/// without its quant ([`crate::model_cache::pick_quant_message`]) is the request's to correct:
/// 400 with `param: model` and the code `model_quant_required`. Anything else is the server's.
fn detect_error(id: &str, err: &anyhow::Error) -> ApiError {
    let msg = format!("model {id}: {err:#}");
    if msg.contains(crate::model_cache::PICK_QUANT) {
        ApiError::bad(msg).param("model").code("model_quant_required")
    } else {
        ApiError::new(500, msg)
    }
}

/// `40 s`, `12 min`, `1.5 h`.
fn minutes(ms: u64) -> String {
    let m = ms as f64 / 60e3;
    if m < 1.0 {
        format!("{:.0} s", ms as f64 / 1e3)
    } else if m < 90.0 {
        format!("{m:.0} min")
    } else {
        format!("{:.1} h", m / 60.0)
    }
}

fn wrong_kind(id: &str, kind: Kind, want: Kind) -> ApiError {
    ApiError::bad(format!(
        "the model {id:?} is a{} {} model; this endpoint needs a{} {} model",
        if kind == Kind::Embedding { "n" } else { "" },
        kind.as_str(),
        if want == Kind::Embedding { "n" } else { "" },
        want.as_str()
    ))
    .param("model")
}

#[track_caller]
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    // (In the tests: a lock that is never given back is a panic that says where.)
    super::watch::lock(m)
}

/// The small files of a repository that its kind is told from.
const PROBE: [&str; 8] = [
    "model_index.json",
    "config.json",
    // (Mistral 5: Mistral's own configuration, no transformers one.)
    "params.json",
    "modules.json",
    "llm_config.json",
    "vit_config.json",
    "meta.yaml",
    "tokenizer_config.json",
];

/// The SD loader is the fallback for any diffusers index. Only advertise
/// routes for recognized pipelines. Match `sd::Pipeline::edit_kind` when
/// UNet metadata is present, or use the class during a config-only probe.
fn sd_kind(dir: &Path) -> Option<SdKind> {
    use crate::sd::EditKind::*;
    let read = |name| serde_json::from_slice::<serde_json::Value>(&crate::fsx::read(&dir.join(name)).ok()?).ok();
    let index = read("model_index.json")?;
    let class = index["_class_name"].as_str()?.strip_prefix("StableDiffusion")?;
    let xl = class.starts_with("XL");
    let default = match class.strip_prefix("XL").unwrap_or(class) {
        "Pipeline" | "Img2ImgPipeline" => Img2Img,
        "InpaintPipeline" | "InpaintPipelineLegacy" => Inpaint,
        "InstructPix2PixPipeline" if !xl => Instruct,
        _ => return None,
    };
    // SDXL refiners omit one of the text encoders.
    if xl && (!index["text_encoder"][1].is_string() || !index["text_encoder_2"][1].is_string()) {
        return None;
    }
    let unet = read("unet/config.json").unwrap_or_default();
    let edit = match unet["in_channels"].as_u64() {
        Some(4) => Img2Img,
        Some(8) if !xl => Instruct,
        Some(9) => Inpaint,
        None => default,
        _ => return None,
    };
    let text = read("text_encoder/config.json").unwrap_or_default();
    let hidden = text["hidden_size"].as_u64().or_else(|| unet["cross_attention_dim"].as_u64());
    let clip = (!xl && hidden.is_some_and(|n| n < 1024)).then(|| text["num_hidden_layers"].as_u64().unwrap_or(12) as usize);
    let side = unet["sample_size"]
        .as_u64()
        .filter(|n| (8..=512).contains(n))
        .map_or(if xl { 1024 } else { 512 }, |n| n as usize * 8);
    let multiple = unet["block_out_channels"]
        .as_array()
        .map(Vec::len)
        .filter(|n| (1..=10).contains(n))
        .map_or(if xl { 32 } else { 64 }, |n| 8 << (n - 1));
    Some(SdKind {
        edit,
        xl,
        clip,
        side,
        multiple,
    })
}

/// The kind of the model at `path` (a directory or a GGUF file).
pub(crate) fn detect_path(path: &Path, source: &str) -> (Kind, Option<ImageKind>) {
    if source == crate::gigaam::vad::CDN_ID
        || (!path.join("config.json").exists()
            && (path.join("vad.ckpt").is_file() || crate::gigaam::vad::VAD_FILES.iter().all(|f| path.join(f).is_file())))
    {
        return (Kind::Vad, None);
    }
    if crate::demucs::is_model_name(source)
        || (path.is_file() && matches!(path.extension().and_then(|s| s.to_str()), Some("th" | "yml" | "yaml")))
    {
        return (Kind::Separation, None);
    }
    if crate::skycua::is_checkpoint(path) {
        return (Kind::ComputerUse, None);
    }
    let img = |k| (Kind::Image, Some(k));
    if crate::zonos::small::is_small(path) || crate::zonos::is_zonos(path) || crate::fish::is_drama(path) {
        return (Kind::Speech, None);
    }
    if hunyuan_world::is_world(path) {
        return img(ImageKind::HunyuanWorld);
    }
    if crate::nemotron_image::is_nemotron_image(path) {
        return img(ImageKind::NemotronImage);
    }
    if crate::voice_isolator::is_voice_isolator(path) {
        return (Kind::Isolation, None);
    }
    if crate::sam3::is_model(path) {
        return (Kind::Segmentation, None);
    }
    if crate::depth_pro::is_depth_pro(path) {
        return (Kind::Depth, None);
    }
    if crate::ocria::is_ocria(path) {
        return (Kind::Ocr, None);
    }
    if crate::flux2::is_flux2_file(path) {
        return img(ImageKind::Flux2);
    }
    if crate::gguf::is_gguf(path) {
        if crate::flux::is_flux_gguf(path) {
            return img(ImageKind::Flux);
        }
        if crate::sd3::is_sd3_gguf(path) {
            return img(ImageKind::Sd3);
        }
        // GigaAM conversions (transcribe.cpp's, audio.cpp's).
        if crate::gigaam::gguf::is_conversion(path) {
            return (Kind::Transcription, None);
        }
        // Orpheus GGUFs are plain Llama files; their names tell them apart.
        let name = format!("{source} {}", path.display()).to_ascii_lowercase();
        return if name.contains("orpheus") {
            (Kind::Speech, None)
        } else {
            (Kind::Chat, None)
        };
    }
    #[cfg(feature = "media")]
    if crate::magi2::is_preview_dir(path) {
        return (Kind::Video, None);
    }
    if crate::minimax_h3::video::is_h3_video(path) || crate::ltx::is_ltx(path) || crate::longcat_avatar::is_avatar(path) {
        return (Kind::Video, None);
    }
    if crate::moss_image::is_moss_image(path) {
        img(ImageKind::Moss)
    } else if crate::flux2::is_flux2(path) {
        img(ImageKind::Flux2)
    } else if crate::kandinsky_sr::is_kandinsky_sr(path) {
        img(ImageKind::KandinskySr)
    } else if crate::omnigen2::is_omnigen2(path) {
        img(ImageKind::OmniGen2)
    } else if crate::flux::is_flux_dir(path) {
        img(ImageKind::Flux)
    } else if let Some(kind) = crate::qwen_image::kind_of(path) {
        img(ImageKind::QwenImage(kind))
    } else if crate::bagel::is_bagel(path) {
        img(ImageKind::Bagel)
    } else if crate::step1x::is_step1x(path) {
        img(ImageKind::Step1x)
    } else if crate::minimax_h3::is_h3_image(path) || crate::minimax_h3::is_h3_image_file(path) {
        img(ImageKind::H3Image)
    } else if crate::sd3::is_sd3_dir(path) {
        img(ImageKind::Sd3)
    } else if crate::sd::is_diffusers(path) {
        img(ImageKind::Sd(sd_kind(path)))
    } else if crate::janus::is_janus(path) {
        img(ImageKind::Janus)
    } else if crate::fsx::exists(&path.join("modules.json")) {
        let kind = if crate::rerank::is_reranker(path) {
            Kind::Rerank
        } else {
            Kind::Embedding
        };
        (kind, None)
    } else if crate::whisper::is_whisper(path)
        || crate::nemotron_asr::is_speech_lm(path)
        || crate::cohere_asr::is_cohere_asr(path)
        || crate::gigaam::is_gigaam(path)
    {
        (Kind::Transcription, None)
    } else if is_orpheus(path) || crate::arktts::is_arktts(path) || crate::haru::is_haru(path) {
        (Kind::Speech, None)
    } else {
        (Kind::Chat, None)
    }
}

/// Orpheus checkpoints: Llama with the SNAC audio codes as extra vocabulary (156940 tokens).
fn is_orpheus(dir: &Path) -> bool {
    let cfg: Option<serde_json::Value> = crate::fsx::read(&dir.join("config.json"))
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok());
    cfg.is_some_and(|c| c["model_type"] == "llama" && c["vocab_size"].as_u64().is_some_and(|v| v >= 156_000))
}

/// Whether `source` is an Orpheus checkpoint on disk (a folder with its configuration, or a GGUF
/// file told by its name, as [`detect_path`] does).
fn is_orpheus_source(source: &str, cache_dir: Option<&Path>) -> bool {
    local_path(source, cache_dir).is_some_and(|p| {
        if crate::gguf::is_gguf(&p) {
            detect_path(&p, source).0 == Kind::Speech
                && !crate::zonos::small::is_small(&p)
                && !crate::zonos::is_zonos(&p)
                && !crate::fish::is_drama(&p)
        } else {
            is_orpheus(&p)
        }
    })
}

/// The GGUF files in the cache folder of `source` when it is a repo id without `:QUANT` whose
/// folder holds them and none of the files a kind is told from (None otherwise: a path, a repo
/// with its configuration, a repo not fetched).
fn cached_ggufs(source: &str, cache_dir: Option<&Path>) -> Option<Vec<String>> {
    if Path::new(source).exists() || source.contains(':') || local_path(source, cache_dir).is_some() {
        return None;
    }
    if source.split('/').count() != 2 || source.starts_with('/') || source.contains("..") {
        return None;
    }
    let dir = cache_dir
        .map(Path::to_path_buf)
        .or_else(cache_root)?
        .join(source.replace('/', "--"));
    if PROBE.iter().any(|f| dir.join(f).is_file()) {
        return None;
    }
    let mut names: Vec<String> = std::fs::read_dir(&dir)
        .ok()?
        .flatten()
        .filter_map(|e| e.file_name().into_string().ok())
        .filter(|n| {
            n.to_ascii_lowercase().ends_with(".gguf")
                && !n.eq_ignore_ascii_case(crate::ajax::GGUF_ADAPTER)
                && !crate::gguf::is_mmproj_name(n)
        })
        .collect();
    names.sort();
    (!names.is_empty()).then_some(names)
}

/// The model's files when they are on disk: a local path, or a repo in the cache (with its
/// configuration, or for `org/name:QUANT` the GGUF file).
fn local_path(source: &str, cache_dir: Option<&Path>) -> Option<PathBuf> {
    let p = Path::new(source);
    if !p.exists() && crate::zonos::small::is_small(p) {
        let repo = source.split_once("/gguf/").map_or(source, |(repo, _)| repo);
        let dir = crate::model_cache::folder_of(repo, cache_dir)?;
        return crate::zonos::small::cached(&dir, source);
    }
    if p.exists() {
        // The transformer GGUF can live beside HunyuanWorld's adapter folders.
        return Some(
            crate::gguf::model_in_dir(p)
                .filter(|_| !hunyuan_world::is_world(p))
                .unwrap_or_else(|| p.to_path_buf()),
        );
    }
    if hunyuan_world::is_world(p) {
        // The aliases share one repository, and it has no model_index.json.
        let dir = cache_dir
            .map(Path::to_path_buf)
            .or_else(cache_root)?
            .join(hunyuan_world::REPO.replace('/', "--"));
        return hunyuan_world::is_world(&dir).then_some(dir);
    }
    #[cfg(feature = "media")]
    if super::video::magi::is_source(source) {
        return super::video::magi::cached(source, cache_dir);
    }
    if crate::demucs::is_model_name(source) {
        let dir = crate::model_cache::root(cache_dir).join(crate::demucs::CACHE_FOLDER);
        return crate::demucs::cached_bytes(&dir, source).map(|_| dir);
    }
    if let Some(name) = cdn_name(source) {
        let dir = crate::model_cache::root(cache_dir).join(format!("gigaam--{name}"));
        return crate::gigaam::config::cdn_ready(&dir, name).then_some(dir);
    }
    // One file of a repository (`org/name/path/file`): where a fetch of it puts it.
    if let Some((repo, file)) = crate::model_cache::file_spec(source) {
        if file.eq_ignore_ascii_case(crate::ajax::GGUF_ADAPTER) {
            return None;
        }
        if let Some(q) = crate::ajax::gguf_quant(&file) {
            return crate::model_cache::cached_quant(&repo, q, cache_dir);
        }
        let f = cache_dir
            .map(Path::to_path_buf)
            .or_else(cache_root)?
            .join(repo.replace('/', "--"))
            .join(file);
        return f.is_file().then_some(f);
    }
    let (repo, quant) = match source.split_once(':') {
        Some((r, q)) => (r, Some(q)),
        None => (source, None),
    };
    if repo.split('/').count() != 2 || repo.starts_with('/') || repo.contains("..") {
        return None;
    }
    let dir = cache_dir.map(Path::to_path_buf).or_else(cache_root)?.join(repo.replace('/', "--"));
    match quant {
        // The file a load opens, as the fetch names it: one file, or the first part of a model
        // in several, at the top of the repository's folder or in a folder of it.
        Some(q) => crate::model_cache::cached_quant(repo, q, cache_dir),
        None if let Some(ready) = crate::ajax::ready(repo, &dir) => ready.then_some(dir),
        None if crate::model_cache::mixed_repo(repo) => crate::model_cache::has_base(&dir).then_some(dir),
        None if let Some(pipeline) = crate::model_cache::bundle(repo) => pipeline.ready(&dir).then_some(dir),
        None => ["config.json", "model_index.json", "modules.json", "meta.yaml", "params.json"]
            .iter()
            .any(|f| dir.join(f).is_file())
            .then_some(dir),
    }
}

/// The memory a model takes, from the size of its weight files (a repo id not fetched yet: 0),
/// scaled down when it is quantized at load.
fn estimate(spec: &ModelSpec, cache_dir: Option<&Path>) -> u64 {
    if crate::demucs::is_model_name(&spec.source) {
        return crate::advisor::lookup(&spec.source)
            .map(|m| (m.memory_gb * 1e9) as u64)
            .or_else(|| crate::demucs::checkpoint(&spec.source).map(|(size, _)| 2 * size))
            .unwrap_or_default();
    }
    // A Small bundle holds one backbone and three shared codecs. The directory
    // may also contain a second quantization which this request will never load.
    let source = Path::new(&spec.source);
    if let Some(model) = crate::advisor::lookup(&spec.source).filter(|m| m.repo.starts_with(crate::zonos::small::REPO)) {
        if let Some(backbone) = local_path(&spec.source, cache_dir) {
            return small_bytes(&backbone);
        }
        return (crate::advisor::memory_of(model, None) * 1e9) as u64;
    }
    if source.exists()
        && (source.is_dir() || source.with_file_name("refcomp.gguf").is_file())
        && crate::zonos::small::is_small(source)
        && let Ok((backbone, _)) = crate::zonos::small::Small::resolve(&spec.source, &Default::default())
    {
        return small_bytes(&backbone);
    }
    // (A repo without a config file oxinfer probes, such as ZONOS3: its cache folder.)
    let found =
        local_path(&spec.source, cache_dir).or_else(|| crate::model_cache::folder_of(&spec.source, cache_dir).filter(|f| f.is_dir()));
    if hunyuan_world::is_world(Path::new(&spec.source))
        && let Ok(mode) = world_mode(spec.option("world_mode").unwrap_or("text"))
    {
        // A panorama model keeps one adapter and a separate FLUX pipeline. Only
        // count the components it uses, including externally supplied weights.
        let base = local_path(spec.option("base").unwrap_or(mode.base()), cache_dir);
        let part = |dir: &str, key: &str, quant: Option<&str>| {
            let path = match spec.option(key) {
                Some(src) => local_path(src, cache_dir),
                None => base.as_ref().map(|b| b.join(dir)),
            };
            path.map_or(0, |p| weight_bytes(&p, quant))
        };
        let quant = spec.option("quant");
        return found.map_or(0, |dir| disk_bytes(&dir.join(mode.adapter()), 0))
            + part("transformer", "transformer", quant)
            + part("text_encoder_2", "text_encoder", spec.option("text_quant").or(quant))
            + base.as_ref().map_or(0, |dir| disk_bytes(&dir.join("text_encoder"), 0))
            + part("vae", "vae", None);
    }
    #[cfg(feature = "media")]
    if super::video::avatar::is_source(&spec.source)
        && let Some(src) = super::video::avatar::cached(spec, cache_dir)
    {
        // Only the selected transformer. The two encoders run in succession.
        let transformer = if src.int8 { "base_model_int8" } else { "base_model" };
        return disk_bytes(&src.avatar.join(transformer), 0)
            + disk_bytes(&src.avatar.join("loraA"), 0)
            + disk_bytes(&src.avatar.join("loraB"), 0)
            + disk_bytes(&src.base.join("vae"), 0)
            + weight_bytes(&src.base.join("text_encoder"), spec.option("text_quant").or(spec.option("quant")))
                .max(disk_bytes(&src.avatar.join("whisper-large-v3"), 0));
    }
    #[cfg(feature = "media")]
    if super::video::magi::is_source(&spec.source)
        && let Some(m) = crate::advisor::lookup(crate::magi2::PREVIEW_REPO)
    {
        return (crate::advisor::memory_of(m, spec.option("quant").or(Some("q4"))) * 1e9) as u64;
    }
    // Ajax needs its agent adapter. The MLX and GPTQ releases also
    // expand some weights at load, even when given by local path.
    if let Some(path) = &found {
        if path
            .file_name()
            .and_then(|name| name.to_str())
            .and_then(crate::ajax::gguf_quant)
            .is_some()
        {
            let adapter = path.with_file_name(crate::ajax::GGUF_ADAPTER);
            let projector = path.with_file_name("mmproj-ajax-f16.gguf");
            let vision = if spec.option("mmproj") == Some("none") {
                0
            } else {
                disk_bytes(&projector, 0)
            };
            return disk_bytes(path, 0).saturating_add(disk_bytes(&adapter, 0)).saturating_add(vision);
        }
        if path.join("ajax-adapter").is_dir()
            && let Some(m) = [crate::ajax::MLX4, crate::ajax::MLX8, crate::ajax::GPTQ]
                .into_iter()
                .find(|repo| crate::ajax::ready(repo, path) == Some(true))
                .and_then(crate::advisor::lookup)
        {
            if spec.option("device").is_none_or(|d| !d.eq_ignore_ascii_case("cpu"))
                && let Some((gb, _)) = crate::ajax::packed_cost(m.repo, None)
            {
                return (gb * 1e9) as u64;
            }
            return (crate::advisor::memory_of(m, None) * 1e9) as u64;
        }
    }
    // Ora's file size measures the trellises. Admission must budget for
    // the reconstructed projections, including for a renamed directory.
    if (spec.source.eq_ignore_ascii_case(crate::glimmer::ora::REPO) || found.as_ref().is_some_and(|dir| ora_glimmer(dir)))
        && let Some(m) = crate::advisor::lookup(crate::glimmer::ora::REPO)
    {
        return (crate::advisor::memory_of(m, spec.option("quant")) * 1e9) as u64;
    }
    found.map_or(0, |path| weight_bytes(&path, spec.option("quant")))
}

fn small_bytes(backbone: &Path) -> u64 {
    crate::zonos::small::bundle::COMPANIONS
        .iter()
        .fold(disk_bytes(backbone, 0), |total, file| {
            let name = Path::new(file).file_name().expect("companion filename");
            total.saturating_add(disk_bytes(&backbone.with_file_name(name), 0))
        })
}

fn ora_glimmer(dir: &Path) -> bool {
    dir.join("model.safetensors.index.json").is_file() && crate::glimmer::ora::is_checkpoint(dir)
}

fn weight_bytes(path: &Path, quant: Option<&str>) -> u64 {
    let bytes = disk_bytes(path, 0);
    let factor = match (crate::gguf::is_gguf(path), quant) {
        // Drama 3: nine tenths of it are FP8 experts, kept as stored.
        _ if crate::fish::is_drama(path) => 1.0,
        (false, Some("q4" | "q4_0")) => 0.3,
        (false, Some("q8" | "int8")) => 0.55,
        _ => 1.0,
    };
    (bytes as f64 * factor) as u64
}

fn cache_root() -> Option<PathBuf> {
    #[cfg(feature = "hf")]
    {
        Some(crate::hf::cache_root())
    }
    #[cfg(not(feature = "hf"))]
    None
}

/// Bytes of the files over 1 MB under `path` (the weights).
fn disk_bytes(path: &Path, depth: usize) -> u64 {
    let Ok(md) = std::fs::metadata(path) else { return 0 };
    if md.is_file() {
        return md.len();
    }
    if depth > 4 {
        return 0;
    }
    std::fs::read_dir(path)
        .map(|rd| {
            rd.flatten()
                .map(|e| {
                    let p = e.path();
                    match std::fs::metadata(&p) {
                        Ok(m) if m.is_file() && m.len() > 1 << 20 => m.len(),
                        Ok(m) if m.is_dir() => disk_bytes(&p, depth + 1),
                        _ => 0,
                    }
                })
                .sum()
        })
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The draft a model's download brings is the one of the device its options ask for
    /// (`device=cpu` on a machine with a GPU: what the CPU run uses), not of the device the
    /// process would pick by itself.
    #[test]
    fn a_models_draft_follows_its_device() {
        use crate::dspark::{Decodes, Fetch};
        use crate::platform::DevicePref;
        // Where a load decodes is the process's backend's once it has one, and the platform's
        // devices' before (`Decodes::expected`): a backend another test installs meanwhile
        // would change the answer between two lines of this one, so the test says it itself,
        // as a machine whose device runs the passes.
        let expected = |d: DevicePref| if d == DevicePref::Cpu { Decodes::CPU } else { Decodes::STEPS };
        let draft = |s: &str| spec_draft_on(&ModelSpec::parse(s).unwrap(), expected);
        assert_eq!(draft("m=org/repo-GGUF:Q4,device=cpu"), Fetch::DefaultOn(Decodes::CPU));
        let auto = Fetch::DefaultOn(Decodes::STEPS);
        assert_eq!(draft("m=org/repo-GGUF:Q4"), auto);
        assert_eq!(draft("m=org/repo-GGUF:Q4,device=auto"), auto);
        assert_eq!(draft("m=org/repo-GGUF:Q4,device="), auto);
        // A device no load takes: nothing to predict.
        assert_eq!(draft("m=org/repo-GGUF:Q4,device=tpu"), auto);
        // A draft that is asked for or refused does not depend on the device.
        let unasked = |_: DevicePref| -> Decodes { panic!("the device decides nothing here") };
        let draft = |s: &str| spec_draft_on(&ModelSpec::parse(s).unwrap(), unasked);
        assert_eq!(draft("m=org/repo-GGUF:Q4,device=cpu,draft=auto"), Fetch::Any);
        assert_eq!(draft("m=org/repo-GGUF:Q4,device=cpu,draft=none"), Fetch::None);
        assert_eq!(draft("m=org/repo-GGUF:Q4,device=cpu,mtp=1"), Fetch::None);
        assert_eq!(draft("m=org/repo-GGUF:Q4,device=cpu,mtp_from=org/side"), Fetch::None);
        // The process's own answer is one of the two for any device it is asked about.
        let here = spec_draft(&ModelSpec::parse("m=org/repo-GGUF:Q4,device=cpu").unwrap());
        assert!(matches!(here, Fetch::DefaultOn(_)));
    }

    #[test]
    fn kinds() {
        for k in [
            Kind::Chat,
            Kind::Rerank,
            Kind::Embedding,
            Kind::Image,
            Kind::Transcription,
            Kind::Speech,
            Kind::Video,
            Kind::Isolation,
            Kind::Separation,
            Kind::Vad,
            Kind::Depth,
            Kind::Segmentation,
            Kind::Ocr,
            Kind::ComputerUse,
        ] {
            assert_eq!(Kind::parse(k.as_str()), Some(k));
        }
        assert_eq!(Kind::parse("audio"), None);
        let e = wrong_kind("m", Kind::Embedding, Kind::Chat);
        assert!(
            e.message.contains("is an embedding model; this endpoint needs a chat model"),
            "{}",
            e.message
        );
    }

    #[test]
    fn omni_is_an_image_pipeline_even_when_its_gguf_arrives_first() {
        use crate::qwen_image::omni;
        let root = crate::testdir::TestDir::new("omni-cache");
        let dir = root.join(omni::REPO.replace('/', "--"));
        let spec = ModelSpec::parse(&format!("art={}", omni::REPO)).unwrap();
        let model = crate::advisor::lookup(omni::REPO).unwrap();
        assert!(model.can(crate::advisor::Cap::TextToImage) && model.can(crate::advisor::Cap::ImageEdit));
        let r = Registry::new(std::slice::from_ref(&spec), None, Some(root.to_path_buf()), false);
        assert_eq!(r.find("art").unwrap().kind(), Some(Kind::Image));
        let write = |file: &str| {
            let path = dir.join(file);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, r#"{"_class_name":"QwenImage21Pipeline"}"#).unwrap();
        };
        write(omni::TRANSFORMER);
        assert!(!r.downloaded(&spec));
        assert!(r.local_path("art").is_none());
        assert!(!crate::model_cache::entry_at(&dir).unwrap().usable);
        for f in omni::BASE_FILES {
            write(f);
        }
        assert!(r.downloaded(&spec));
        assert_eq!(r.local_path("art").as_ref(), Some(&dir));
        assert_eq!(
            detect_path(&dir, omni::REPO),
            (Kind::Image, Some(ImageKind::QwenImage(crate::qwen_image::Kind::V21)))
        );
        let e = crate::model_cache::entry_at(&dir).unwrap();
        assert_eq!(e.specs(), [omni::REPO]);
        assert_eq!(crate::server::web::cache_kind(&e), Some("image"));
    }

    #[test]
    fn heretic_pipeline_needs_its_projector_and_original_transformer() {
        use crate::qwen_image::heretic;
        let root = crate::testdir::TestDir::new("heretic-cache");
        let dir = root.join(heretic::REPO.replace('/', "--"));
        let spec = ModelSpec::new(heretic::REPO).unwrap();
        let r = Registry::new(std::slice::from_ref(&spec), None, Some(root.to_path_buf()), false);
        assert_eq!(r.kind_of(heretic::REPO).unwrap(), Kind::Image);
        assert_eq!(
            r.image_capabilities(heretic::REPO),
            Some(crate::advisor::lookup(heretic::REPO).unwrap().caps)
        );
        let write = |file: &str| {
            let path = dir.join(file);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, r#"{"_class_name":"QwenImage21Pipeline"}"#).unwrap();
        };
        let partial = || {
            let e = crate::model_cache::entry_at(&dir).unwrap();
            assert!(!e.usable && e.specs().is_empty());
            assert!(crate::server::web::cache_kind(&e).is_none());
            assert!(!r.downloaded(&spec));
            assert!(r.path_of(&spec).is_none());
        };
        write(heretic::ENCODER);
        partial();
        let encoder = format!("{}:Q4_K_M", heretic::REPO);
        assert!(crate::advisor::lookup(&encoder).is_none());
        assert_eq!(local_path(&encoder, Some(&root)), Some(dir.join(heretic::ENCODER)));
        for name in heretic::BASE_FILES {
            write(name);
        }
        partial();
        write(heretic::PROJECTOR);
        assert!(r.downloaded(&spec));
        assert_eq!(r.path_of(&spec), Some(dir.clone()));
        let e = crate::model_cache::entry_at(&dir).unwrap();
        assert_eq!(e.specs(), [heretic::REPO]);
        assert_eq!(crate::server::web::cache_kind(&e), Some("image"));
        std::fs::remove_file(dir.join("transformer/config.json")).unwrap();
        partial();
    }

    #[test]
    fn heretic_override_requires_qwen_image_21_before_resolving_files() {
        let result = load_image(
            ImageKind::QwenImage(crate::qwen_image::Kind::EditPlus),
            "unused",
            &[("text_encoder", "missing.gguf")],
            None,
            None,
            |_| Ok(()),
        );
        assert!(result.err().unwrap().to_string().contains("text_encoder requires Qwen-Image-2.1"));
    }

    #[test]
    fn detect_hunyuan_world() {
        let dir = crate::testdir::TestDir::new("server-world");
        let adapter = dir.join(WorldMode::Sky.adapter());
        std::fs::create_dir_all(adapter.parent().unwrap()).unwrap();
        std::fs::write(&adapter, []).unwrap();
        let specs = [
            ModelSpec::parse("pano=tencent/HunyuanWorld-1").unwrap(),
            ModelSpec::parse("photo=HunyuanWorld-1.0,world_mode=image").unwrap(),
            ModelSpec::parse("scene=tencent/HunyuanWorld-1.0,world_mode=scene").unwrap(),
            ModelSpec::parse(&format!("sky={},world_mode=sky", dir.display())).unwrap(),
        ];
        let registry = Registry::new(&specs, None, Some(dir.join("cache")), false);
        for (id, mode) in [
            ("pano", WorldMode::Text),
            ("photo", WorldMode::Image),
            ("scene", WorldMode::Scene),
            ("sky", WorldMode::Sky),
        ] {
            assert_eq!(registry.check_image(id).unwrap(), Some(mode));
            let entry = registry.find(id).unwrap();
            assert_eq!(entry.kind(), Some(Kind::Image));
            *lock(&entry.detected) = None;
            assert_eq!(registry.detect(entry).unwrap(), (Kind::Image, Some(ImageKind::HunyuanWorld)));
        }
        assert!(ModelSpec::parse("pano=tencent/HunyuanWorld-1,world_mode=auto").is_err());
        // A missing adapter fails before the loader touches the larger base.
        let err = load_image(
            ImageKind::HunyuanWorld,
            dir.to_str().unwrap(),
            &[("world_mode", "scene"), ("device", "cpu"), ("quant", "q8")],
            None,
            None,
            |_| Ok(()),
        )
        .err()
        .unwrap();
        assert!(err.to_string().contains(WorldMode::Scene.adapter()), "{err}");
    }

    #[test]
    fn warm_blends_are_budgeted_before_the_first_request() {
        let dir = crate::testdir::TestDir::new("server-warm-adapters");
        let base = dir.join("sd");
        let file = dir.join("private-style.safetensors");
        crate::sd::tiny::write_pipeline(&base).unwrap();
        let spec = ModelSpec::parse(&format!(
            "studio={},device=cpu,lora.ink={},lora_warm=ink:0.5|ink,lora_cache=2",
            base.display(),
            file.display()
        ))
        .unwrap();
        let plain = estimate(&spec, None);
        let mut registry = Registry::new(&[spec], None, None, false);
        let err = registry.acquire("studio", Kind::Image).err().unwrap();
        assert!(err.message.contains("lora_warm"));
        assert!(!err.message.contains("private-style"));
        crate::sd::tiny::write_lora(&file).unwrap();
        registry.limit = Some(plain);
        assert!(registry.acquire("studio", Kind::Image).is_err());
        assert_eq!(registry.held(), 0);
        registry.limit = None;
        let held = registry.acquire("studio", Kind::Image).unwrap();
        let entry = held.entry;
        let extra = entry.blend_bytes.load(Ordering::Relaxed);
        assert!(extra > 0);
        assert_eq!(entry.bytes.load(Ordering::Relaxed), plain + extra);
        drop(held);
        assert_eq!(entry.bytes.load(Ordering::Relaxed), plain + extra);
        assert!(entry.discard_blends());
        assert_eq!(entry.bytes.load(Ordering::Relaxed), plain);
    }

    #[test]
    fn idle_adapter_weights_go_before_the_loaded_base() {
        let dir = crate::testdir::TestDir::new("idle-adapters");
        let base = dir.join("sd");
        let file = dir.join("ink.safetensors");
        crate::sd::tiny::write_pipeline(&base).unwrap();
        crate::sd::tiny::write_lora(&file).unwrap();
        let spec = ModelSpec::parse(&format!("studio={},device=cpu,lora.ink={}", base.display(), file.display())).unwrap();
        let mut registry = Registry::new(&[spec], None, None, false);
        let mut held = registry.acquire("studio", Kind::Image).unwrap();
        let entry = held.entry;
        let base = entry.bytes.load(Ordering::Relaxed);
        let add = |lease: &mut Lease<'_>| {
            let Loaded::Image(image) = lease.model() else { panic!() };
            let ImageModel::Sd(sd) = image.as_mut() else { panic!() };
            let sel = serde_json::from_str::<Vec<crate::sd::named::Selection>>(r#"[{"id":"ink"}]"#).unwrap();
            sd.with_selection(&sel, |_| ()).unwrap();
        };
        add(&mut held);
        drop(held);
        let cached = entry.blend_bytes.load(Ordering::Relaxed);
        assert!(cached > 0);
        assert_eq!(entry.bytes.load(Ordering::Relaxed), base + cached);
        let held = registry.acquire("studio", Kind::Image).unwrap();
        assert!(!entry.discard_blends());
        drop(held);
        assert_eq!(entry.bytes.load(Ordering::Relaxed), base + cached);
        assert!(!entry.may_hold_device_weights());
        registry.budget = Some(base + cached);
        registry.unload_idle(1);
        let entry = registry.find("studio").unwrap();
        assert_eq!(entry.bytes.load(Ordering::Relaxed), base);
        assert_eq!(entry.blend_bytes.load(Ordering::Relaxed), 0);
        let mut held = registry.acquire("studio", Kind::Image).unwrap();
        add(&mut held);
        drop(held);
        registry.unload_idle(u64::MAX);
        assert_eq!(entry.bytes.load(Ordering::Relaxed), 0);
        assert_eq!(entry.blend_bytes.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn world_device_weights_can_arrive_after_load() {
        for (device, on_gpu) in [("cuda", true), ("auto", true), ("cpu", false)] {
            let spec = ModelSpec::parse(&format!("pano=tencent/HunyuanWorld-1,device={device}")).unwrap();
            let entry = Entry::new(&spec, None);
            assert!(!entry.may_hold_device_weights());
            entry.served.store(true, Ordering::Relaxed);
            assert_eq!(entry.may_hold_device_weights(), on_gpu);
            entry.unloaded();
            assert!(!entry.may_hold_device_weights());
        }
    }

    #[test]
    fn zonos_small_requires_all_companions_and_counts_only_one_quant() -> Result<()> {
        use crate::zonos::small::{
            REPO,
            bundle::{BACKBONES, COMPANIONS},
        };
        let dir = crate::testdir::TestDir::new("server-zonos-small");
        let folder = dir.join(REPO.replace('/', "--"));
        std::fs::create_dir_all(folder.join("gguf"))?;
        let reg = Registry::new(&[], None, Some(dir.path().to_path_buf()), false);
        let default = ModelSpec::new(REPO)?;
        let q8 = ModelSpec::new(&format!("{REPO}:Q8_0"))?;
        std::fs::write(folder.join(BACKBONES[1].1), b"eight")?;
        assert!(!reg.downloaded(&default) && !reg.downloaded(&q8));
        for f in COMPANIONS {
            std::fs::write(folder.join(f), b"xyz")?;
        }
        assert!(!reg.downloaded(&default) && reg.downloaded(&q8));
        assert_eq!(reg.size_on_disk(&q8), Some(5 + 9));
        std::fs::write(folder.join(BACKBONES[0].1), b"four")?;
        assert_eq!(reg.size_on_disk(&default), Some(4 + 9));
        let file_id = format!("{REPO}/{}", BACKBONES[0].1);
        assert_eq!(local_path(&file_id, Some(&dir)), Some(folder.join(BACKBONES[0].1)));
        assert_eq!(reg.size_on_disk(&q8), Some(5 + 9));
        assert_eq!(estimate(&ModelSpec::new(&folder.to_string_lossy())?, None), 4 + 9);
        Ok(())
    }

    #[test]
    fn ajax_budget_and_cached_names_cover_companions() -> Result<()> {
        let dir = crate::testdir::TestDir::new("server-ajax-estimate");
        let repo = "pewdsiepie/Ajax-9B-GGUF";
        let folder = dir.join(repo.replace('/', "--"));
        std::fs::create_dir_all(&folder)?;
        let file = "ajax-base-Q8_0.gguf";
        let spec = format!("{repo}/{file}");
        std::fs::write(folder.join(file), b"GGUF")?;
        assert!(local_path(&spec, Some(&dir)).is_none());
        std::fs::write(folder.join(crate::ajax::GGUF_ADAPTER), b"adapter")?;
        std::fs::write(folder.join("mmproj-ajax-f16.gguf"), b"proj")?;
        assert_eq!(cached_ggufs(repo, Some(&dir)), Some(vec![file.to_string()]));
        for id in [spec, format!("{repo}:Q8_0"), folder.join(file).display().to_string()] {
            let spec = |opts| ModelSpec::parse(&format!("agent={id}{opts}"));
            assert_eq!(estimate(&spec("")?, Some(&dir)), 4 + 7 + 4);
            assert_eq!(estimate(&spec(",mmproj=none")?, Some(&dir)), 4 + 7);
        }
        for repo in [crate::ajax::MLX4, crate::ajax::MLX8, crate::ajax::GPTQ] {
            let folder = dir.join(repo.replace('/', "--"));
            std::fs::create_dir_all(folder.join("ajax-adapter"))?;
            for name in ["config.json", "tokenizer.json"].iter().chain(crate::ajax::tensors(repo).unwrap()) {
                std::fs::write(folder.join(name), b"x")?;
            }
            let memory = crate::advisor::memory_of(crate::advisor::lookup(repo).unwrap(), None);
            for id in [repo, folder.to_str().unwrap()] {
                let auto = crate::ajax::packed_cost(repo, None).map_or(memory, |(gb, _)| gb);
                assert_eq!(
                    estimate(&ModelSpec::parse(&format!("agent={id}"))?, Some(&dir)),
                    (auto * 1e9) as u64
                );
                assert_eq!(
                    estimate(&ModelSpec::parse(&format!("agent={id},device=cpu"))?, Some(&dir)),
                    (memory * 1e9) as u64
                );
            }
        }
        Ok(())
    }

    #[test]
    fn ora_estimate_counts_expanded_projections_even_for_local_paths() {
        let root = crate::testdir::TestDir::new("server-ora-estimate");
        let by_name = ModelSpec::parse(&format!("chat={}", crate::glimmer::ora::REPO)).unwrap();
        assert!((53_000_000_000..54_000_000_000).contains(&estimate(&by_name, Some(&root))));
        std::fs::write(root.join("model.safetensors.index.json"), "{}").unwrap();
        std::fs::write(
            root.join("config.json"),
            r#"{"model_type":"muse_glimmer","quantization_config":{"quant_method":"ora"}}"#,
        )
        .unwrap();
        let local = ModelSpec::parse(&format!("chat={},quant=q4", root.display())).unwrap();
        assert!((15_000_000_000..16_000_000_000).contains(&estimate(&local, None)));
    }

    #[test]
    fn world_cache_and_base_size() {
        let root = crate::testdir::TestDir::new("server-world-cache");
        let dir = root.join("tencent--HunyuanWorld-1");
        let base = root.join(WorldMode::Text.base().replace('/', "--"));
        let weights = |path: PathBuf, bytes: u64| {
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::File::create(path).unwrap().set_len(bytes).unwrap();
        };
        weights(dir.join(WorldMode::Text.adapter()), 10);
        weights(dir.join(WorldMode::Sky.adapter()), 15);
        weights(base.join("model_index.json"), 0);
        let n = 2 << 20;
        for component in ["transformer", "text_encoder", "text_encoder_2", "vae"] {
            weights(base.join(component).join("model.safetensors"), n);
        }
        let mut spec = ModelSpec::parse("pano=HunyuanWorld-1.0").unwrap();
        assert_eq!(local_path(&spec.source, Some(&root)), Some(dir.clone()));
        assert_eq!(estimate(&spec, Some(&root)), 10 + 4 * n);
        let tr = dir.join("alternative.gguf");
        weights(tr.clone(), 100);
        assert_eq!(local_path(dir.to_str().unwrap(), None), Some(dir));
        spec.options.push(("transformer".into(), tr.display().to_string()));
        assert_eq!(estimate(&spec, Some(&root)), 10 + 3 * n + 100);
    }

    #[test]
    fn detect_local_folders() {
        let dir = crate::testdir::path("detect");
        let sub = |name: &str, file: &str, body: &str| {
            let d = dir.join(name);
            std::fs::create_dir_all(&d).unwrap();
            std::fs::write(d.join(file), body).unwrap();
            d
        };
        let st = sub("st", "modules.json", "[]");
        assert_eq!(detect_path(&st, "st").0, Kind::Embedding);
        let w = sub("w", "config.json", r#"{"model_type": "whisper"}"#);
        assert_eq!(detect_path(&w, "w").0, Kind::Transcription);
        let o = sub("o", "config.json", r#"{"model_type": "llama", "vocab_size": 156940}"#);
        assert_eq!(detect_path(&o, "o").0, Kind::Speech);
        let l = sub("l", "config.json", r#"{"model_type": "llama", "vocab_size": 128256}"#);
        assert_eq!(detect_path(&l, "l").0, Kind::Chat);
        let sd = sub("sd", "model_index.json", r#"{"_class_name": "StableDiffusionPipeline"}"#);
        assert_eq!(
            detect_path(&sd, "sd"),
            (
                Kind::Image,
                Some(ImageKind::Sd(Some(SdKind {
                    edit: crate::sd::EditKind::Img2Img,
                    xl: false,
                    clip: None,
                    side: 512,
                    multiple: 64
                })))
            )
        );
        let xl = sub(
            "xl",
            "model_index.json",
            r#"{"_class_name":"StableDiffusionXLInpaintPipeline","text_encoder":["transformers","CLIPTextModel"],"text_encoder_2":["transformers","CLIPTextModelWithProjection"]}"#,
        );
        let caps = |dir: &Path| detect_path(dir, "alias").1.unwrap().capabilities(None).unwrap();
        use crate::advisor::Cap::{Inpainting, SizeConditioning};
        assert_eq!(caps(&xl), &[Inpainting, SizeConditioning]);
        assert!(!caps(&sd).contains(&SizeConditioning));
        let refiner = sub(
            "refiner",
            "model_index.json",
            r#"{"_class_name":"StableDiffusionXLPipeline","text_encoder":[null,null],"text_encoder_2":["transformers","CLIPTextModelWithProjection"]}"#,
        );
        assert!(caps(&refiner).is_empty());
        let fx = sub("fx", "model_index.json", r#"{"_class_name": "FluxKontextPipeline"}"#);
        assert_eq!(detect_path(&fx, "fx"), (Kind::Image, Some(ImageKind::Flux)));
        // Chroma runs through the FLUX pipeline.
        let ch = sub("ch", "model_index.json", r#"{"_class_name": "ChromaPipeline"}"#);
        assert_eq!(detect_path(&ch, "ch"), (Kind::Image, Some(ImageKind::Flux)));
        // FLUX.2 has a pipeline of its own.
        let f2 = sub("f2", "model_index.json", r#"{"_class_name": "Flux2KleinPipeline"}"#);
        assert_eq!(detect_path(&f2, "f2"), (Kind::Image, Some(ImageKind::Flux2)));
        let sd3 = sub("sd3", "model_index.json", r#"{"_class_name": "StableDiffusion3Pipeline"}"#);
        assert_eq!(detect_path(&sd3, "sd3"), (Kind::Image, Some(ImageKind::Sd3)));
        let h3i = sub("h3i", "model_index.json", r#"{"_class_name": "MiniMaxH3ImagePipeline"}"#);
        assert_eq!(detect_path(&h3i, "h3i"), (Kind::Image, Some(ImageKind::H3Image)));
        let ksr = sub("ksr", "model_index.json", r#"{"_class_name": "KandinskyImageSRPipeline"}"#);
        assert_eq!(detect_path(&ksr, "ksr"), (Kind::Image, Some(ImageKind::KandinskySr)));
        let h3 = sub("h3", "model_index.json", r#"{"_class_name": "MiniMaxH3ModularPipeline"}"#);
        assert_eq!(detect_path(&h3, "h3"), (Kind::Video, None));
        let haru = sub("haru", "config.json", r#"{"model_type": "haru"}"#);
        assert_eq!(detect_path(&haru, "haru").0, Kind::Speech);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// `org/name:QUANT` is on disk when the file a load opens is: one file at the top of the
    /// repository's folder, or the first part of a model in several, in a folder per
    /// quantization as unsloth and AtomicChat keep them (until December 2026 only the first
    /// was found, so a model in parts was "not downloaded", had no size, and a client was told
    /// the default context before its first load).
    #[test]
    #[cfg(feature = "hf")]
    fn a_gguf_in_parts_is_on_disk() {
        let dir = crate::testdir::path("registry-gguf-parts");
        let _ = std::fs::remove_dir_all(&dir);
        let repo = dir.join("org--name-GGUF");
        let sub = repo.join("UD-Q4_K_M");
        std::fs::create_dir_all(&sub).unwrap();
        let id = "org/name-GGUF:UD-Q4_K_M";
        assert_eq!(local_path(id, Some(&dir)), None);
        std::fs::write(repo.join("mmproj-BF16.gguf"), b"x").unwrap();
        let first = sub.join("name-UD-Q4_K_M-00001-of-00002.gguf");
        std::fs::write(&first, b"x").unwrap();
        // (A part is missing: a load would fetch.)
        assert_eq!(local_path(id, Some(&dir)), None);
        std::fs::write(sub.join("name-UD-Q4_K_M-00002-of-00002.gguf"), b"x").unwrap();
        assert_eq!(local_path(id, Some(&dir)), Some(first));
        assert_eq!(local_path("org/name-GGUF:ud-q4_k_m", Some(&dir)), local_path(id, Some(&dir)));
        assert_eq!(local_path("org/name-GGUF:Q5_K_M", Some(&dir)), None);
        let one = repo.join("name-Q8_0.gguf");
        std::fs::write(&one, b"x").unwrap();
        assert_eq!(local_path("org/name-GGUF:Q8_0", Some(&dir)), Some(one));
        let r = Registry::new(&[ModelSpec::new(id).unwrap()], None, Some(dir.clone()), false);
        assert!(r.downloaded(&ModelSpec::new(id).unwrap()));
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A chat request to an Orpheus checkpoint says where its speech is served and how to serve
    /// its language model as text; a GGUF repository named without `:QUANT` is not called a
    /// chat model (which sent `/v1/audio/speech` requests away as meant for another kind).
    #[test]
    fn file_of_a_repository() {
        // The catalog's Sulphur-3 transformers are single files of a repository.
        let id = "SulphurAI/Sulphur-3/s3.safetensors";
        assert!(crate::advisor::lookup(id).is_some());
        assert!(auto_name(id));
        assert!(!auto_name("org/name/file.safetensors"));
        let dir = crate::testdir::path("registry-file");
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(local_path(id, Some(&dir)), None);
        std::fs::create_dir_all(dir.join("SulphurAI--Sulphur-3")).unwrap();
        let f = dir.join("SulphurAI--Sulphur-3").join("s3.safetensors");
        std::fs::write(&f, b"x").unwrap();
        assert_eq!(local_path(id, Some(&dir)), Some(f));
        // Its kind is the catalog's, before anything is fetched.
        let r = Registry::new(&[ModelSpec::new(id).unwrap()], None, Some(dir.join("empty")), false);
        assert_eq!(r.kind_of(id).ok(), Some(Kind::Video));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn orpheus_kinds_and_bare_gguf_repo() {
        // (A GGUF file is told by `orpheus` anywhere in its path: none in the folder's name.)
        let dir = crate::testdir::path("speech-kind");
        let file = |folder: &str, name: &str, body: &[u8]| {
            let d = dir.join(folder);
            std::fs::create_dir_all(&d).unwrap();
            std::fs::write(d.join(name), body).unwrap();
            d.join(name)
        };
        let cfg = file("st", "config.json", br#"{"model_type": "llama", "vocab_size": 156940}"#);
        let gguf = file("org--orpheus-3b-GGUF", "orpheus-3b-q4_k_m.gguf", b"GGUF\x03\0\0\0");
        let llama = file("org--llama-GGUF", "llama-q4_k_m.gguf", b"GGUF\x03\0\0\0");
        let spec = |s: String| ModelSpec::parse(&s).unwrap();
        let specs = [
            spec(format!("st={}", cfg.parent().unwrap().display())),
            spec(format!("file={}", gguf.display())),
            spec(format!("text={},kind=chat", gguf.display())),
            spec(format!("llama={}", llama.display())),
            spec("quant=org/orpheus-3b-GGUF:Q4_K_M".into()),
            spec("bare=org/orpheus-3b-GGUF".into()),
        ];
        let r = Registry::new(&specs, None, Some(dir.clone()), false);
        let kinds: Vec<Option<Kind>> = r.list().into_iter().map(|m| m.1).collect();
        let (speech, chat) = (Some(Kind::Speech), Some(Kind::Chat));
        assert_eq!(kinds, [speech, speech, chat, chat, speech, None]);
        for id in ["st", "file", "quant"] {
            let e = r.check(id, Kind::Chat).unwrap_err();
            assert!(
                e.message.contains("is a speech model; this endpoint needs a chat model"),
                "{}",
                e.message
            );
            assert!(
                e.message.contains("POST /v1/audio/speech") && e.message.contains("kind=chat"),
                "{}",
                e.message
            );
            r.check(id, Kind::Speech).unwrap();
        }
        r.check("text", Kind::Chat).unwrap();
        let e = r.check("llama", Kind::Speech).unwrap_err();
        assert!(e.message.ends_with("this endpoint needs a speech model"), "{}", e.message);
        // The bare repo id: no kind, and the same error at either endpoint (found in the cache,
        // without asking the hub).
        for want in [Kind::Speech, Kind::Chat] {
            r.check("bare", want).unwrap();
            let e = r.acquire("bare", want).err().unwrap();
            assert!(
                e.message
                    .contains("pick one as org/orpheus-3b-GGUF:QUANT, for example org/orpheus-3b-GGUF:q4_k_m"),
                "{}",
                e.message
            );
            // The request's to correct, not a server failure.
            assert_eq!((e.status, e.code, e.param), (400, Some("model_quant_required"), Some("model")));
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn replacing_an_alias_keeps_existing_references_and_order() {
        let specs = ["first", "second"].map(|id| ModelSpec::new(id).unwrap());
        let r = Registry::new(&specs, None, None, false);
        let first = r.find("first").unwrap();
        assert!(!r.add(specs[0].clone()).unwrap());
        assert!(std::ptr::eq(first, r.lookup("first").unwrap()));
        let mut replacement = specs[0].clone();
        replacement.source = "replacement".into();
        let held = lock(&first.slot);
        assert_eq!(r.add(replacement.clone()).unwrap_err().status, 409);
        assert!(std::ptr::eq(first, r.lookup("first").unwrap()));
        drop(held);
        assert!(r.add(replacement.clone()).unwrap());
        assert_eq!(first.spec, specs[0]);
        assert_eq!(r.lookup("first").unwrap().spec, replacement);
        assert!(r.lookup("missing").is_none());
        assert_eq!(
            r.active().iter().map(|e| e.spec.id.as_str()).collect::<Vec<_>>(),
            ["second", "first"]
        );
    }

    #[test]
    fn lru_unloading_order() {
        let specs: Vec<ModelSpec> = ["a", "b", "c"].iter().map(|s| ModelSpec::new(s).unwrap()).collect();
        let r = Registry::new(&specs, Some(100), None, false);
        // Pretend every model is loaded (a slot holding a model is only needed to unload it).
        for (i, e) in r.all().into_iter().enumerate() {
            e.bytes.store(40, Ordering::Relaxed);
            e.last_used.store([3, 1, 2][i], Ordering::Relaxed);
        }
        // Nothing is in the slots, so nothing can be unloaded: the loop ends.
        r.make_room(None, 50);
        assert!(r.all().iter().all(|e| e.bytes.load(Ordering::Relaxed) == 40));
    }
}
