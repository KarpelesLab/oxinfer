//! Operations for one served checkpoint. Inspect the source once when registering
//! it, and refine the result on load. A public alias never identifies a backend.

use super::{Api, Kind};
use crate::advisor::{self, Cap, Cap::*};
use crate::gigaam::config::{cdn_kind, cdn_name};
use serde_json::{Value, json};
use std::path::Path;

type Caps = &'static [Cap];

/// Static tasks that can be determined independently of a chat session.
#[derive(Clone, Copy)]
pub(super) struct Tasks {
    pub kind: Kind,
    pub caps: Caps,
    voice_reference_text: Option<bool>,
    pub choice_max: Option<usize>,
    asr: Option<Transcription>,
}

/// Public options for the particular transcription head behind an alias.
/// Keep this small enough for the cached task list and cluster adverts.
#[derive(Clone, Copy)]
pub(super) enum Transcription {
    Whisper { multilingual: bool },
    Nemotron,
    ZonosSmall,
    Cohere { words: bool, clean: bool, verbatim: bool },
    GigaAm { dual: bool, streaming: bool },
}

impl Transcription {
    fn detect(source: &str, path: Option<&Path>, caps: Caps) -> Option<Self> {
        if !caps.contains(&SpeechToText) {
            return None;
        }
        let repo = advisor::lookup(source).map_or("", |m| m.repo);
        let cdn = cdn_name(source);
        if caps.contains(&Embeddings) {
            let dual = matches!(cdn, Some("v4_rnnt" | "v4_ctc" | "multilingual_v2_rnnt"))
                || matches!(
                    repo,
                    "ai-sage/GigaAM-v4" | "ai-sage/GigaAM-Multilingual-v2" | "amx-community/GigaAM-v4-GGUF:rnnt-q8_0"
                );
            let streaming = dual || repo == "handy-computer/gigaam-multilingual-v2-e2e-rnnt-gguf:Q8_0";
            return Some(Self::GigaAm { dual, streaming });
        }
        let ty = path.and_then(|p| crate::config::model_type(p).ok());
        match ty.as_deref() {
            Some(crate::nemotron::SPEECHLM) => Some(Self::Nemotron),
            Some("whisper") => Some(Self::Whisper {
                multilingual: caps.contains(&LanguageDetection),
            }),
            Some(crate::cohere_asr::MODEL_TYPE) => Some(Self::cohere()),
            _ if repo.starts_with("openai/whisper-") || repo.starts_with("distil-whisper/") => Some(Self::Whisper {
                multilingual: caps.contains(&LanguageDetection),
            }),
            _ if repo == "nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B" => Some(Self::Nemotron),
            _ if repo == "CohereLabs/cohere-transcribe-2.0" => Some(Self::cohere()),
            _ => None,
        }
    }

    fn cohere() -> Self {
        Self::Cohere {
            words: true,
            clean: true,
            verbatim: true,
        }
    }

    fn loaded(t: &crate::whisper::Transcriber) -> Self {
        if let Some(g) = t.gigaam() {
            Self::GigaAm {
                dual: g.model.heads.len() > 1,
                streaming: g.model.zapformer().is_some(),
            }
        } else if let Some(c) = t.cohere() {
            Self::Cohere {
                words: c.has_word_timestamps(),
                clean: c.cfg.transcript_modes.iter().any(|s| s == "clean"),
                verbatim: c.cfg.transcript_modes.iter().any(|s| s == "verbatim"),
            }
        } else if t.speech_lm().is_some() {
            Self::Nemotron
        } else {
            Self::Whisper {
                multilingual: t.special().multilingual,
            }
        }
    }

    /// Rebuild only public fields and known values from a peer.
    pub(super) fn advertised(v: &Value) -> Option<Self> {
        let mode = |m: &str| v["modes"].as_array().is_some_and(|a| a.iter().any(|x| x == m));
        Some(match v["family"].as_str()? {
            "whisper" => Self::Whisper {
                multilingual: v["language_detection"] == true,
            },
            "nemotron-transcribe" => Self::Nemotron,
            "zonos3_small" => Self::ZonosSmall,
            "cohere-transcribe" => Self::Cohere {
                words: v["word_timestamps"] == true,
                clean: mode("clean"),
                verbatim: mode("verbatim"),
            },
            "gigaam" => Self::GigaAm {
                dual: mode("e2e") && mode("raw"),
                streaming: v["future_context_ms"] == json!([160, 320, 640]),
            },
            _ => return None,
        })
    }

    pub(super) fn describe(self) -> Value {
        match self {
            Self::Whisper { multilingual } => json!({"family":"whisper","word_timestamps":true,"language_detection":multilingual}),
            Self::Nemotron => json!({"family":"nemotron-transcribe","word_timestamps":false,"audio_question_answering":true}),
            Self::ZonosSmall => json!({"family":"zonos3_small","word_timestamps":false}),
            Self::Cohere { words, clean, verbatim } => {
                let modes: Vec<_> = [verbatim.then_some("verbatim"), clean.then_some("clean")]
                    .into_iter()
                    .flatten()
                    .collect();
                json!({"family":"cohere-transcribe","word_timestamps":words,"modes":modes})
            }
            Self::GigaAm { dual, streaming } => {
                let mut v = json!({"family":"gigaam","word_timestamps":true});
                if dual {
                    v["modes"] = json!(["e2e", "raw"]);
                }
                if streaming {
                    v["future_context_ms"] = json!([160, 320, 640]);
                }
                v
            }
        }
    }
}

fn whisper_caps(path: &Path) -> Caps {
    let read = |file| {
        crate::fsx::read(&path.join(file))
            .ok()
            .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
            .unwrap_or_default()
    };
    let cfg = read("config.json");
    let generation = read("generation_config.json");
    let get = |k: &str| generation.get(k).filter(|v| !v.is_null()).unwrap_or(&cfg[k]);
    // Whisper's Special::load also sees the tokenizer. Until load, respect
    // explicit restrictions and rely on the advertised multilingual vocabulary.
    let multilingual = get("is_multilingual")
        .as_bool()
        .unwrap_or_else(|| cfg["vocab_size"].as_u64().is_some_and(|n| n >= 51865))
        && get("lang_to_id").as_object().is_none_or(|languages| !languages.is_empty());
    let translate = get("task_to_id")
        .as_object()
        .is_none_or(|tasks| tasks.get("translate").is_some_and(Value::is_u64));
    if !multilingual {
        &[AudioInput, SpeechToText]
    } else if translate {
        advisor::WHISPER
    } else {
        advisor::WHISPER_ASR
    }
}

impl Tasks {
    pub fn detect(kind: Option<Kind>, source: &str, path: Option<&Path>, mmproj: &crate::pixtral::Mmproj) -> Option<Self> {
        // Exact catalog matches can identify an unprobed source. A JEV bundle
        // also supports decisions, but generates text and has no Clef joint head.
        let known = || advisor::lookup(source);
        let clef = || source.eq_ignore_ascii_case("Cloudflare/clef-2") || path.is_some_and(crate::clef::has_head);
        if kind.is_none_or(|k| k == Kind::Speech)
            && (crate::zonos::small::is_small(Path::new(source)) || path.is_some_and(crate::zonos::small::is_small))
        {
            return Some(Self::zonos_small());
        }
        if kind.is_none_or(|k| k == Kind::Chat) {
            if source == crate::decide::jeff::REPO || path.is_some_and(crate::decide::jeff::bundled) {
                return Some(Self::choice(Some(crate::decide::jeff::ROUTER_LIMIT)));
            }
            if let Some(dir) = path.filter(|p| crate::decide::jeff::has_assets(p)) {
                return Some(Self::choice(crate::decide::jeff::local_limit(dir)));
            }
        }
        let decision = || path.is_some_and(crate::decide::has_assets) || known().is_some_and(|m| m.can(Decisions) && m.can(Text));
        let kind = kind.or_else(|| {
            if clef() || decision() {
                Some(Kind::Chat)
            } else if source == crate::gigaam::vad::CDN_ID {
                Some(Kind::Vad)
            } else if cdn_name(source).and_then(cdn_kind).is_some() {
                Some(Kind::Transcription)
            } else {
                match known()?.kind {
                    advisor::Kind::Speech => Some(Kind::Transcription),
                    advisor::Kind::Tts => Some(Kind::Speech),
                    advisor::Kind::Depth => Some(Kind::Depth),
                    _ => None,
                }
            }
        })?;
        let caps: Caps = match kind {
            Kind::Chat if clef() => &[Decisions],
            Kind::Chat if decision() => {
                if *mmproj != crate::pixtral::Mmproj::None && known().is_some_and(|m| m.can(ImageInput)) {
                    &[Text, Decisions, ImageInput]
                } else {
                    &[Text, Decisions]
                }
            }
            Kind::Chat if path.is_some_and(crate::minicpmo::is_model) => {
                let p = path?;
                let vision = crate::minicpmo::vision_path(p, mmproj).is_some();
                let audio = *mmproj != crate::pixtral::Mmproj::None && crate::minicpmo::audio_path(p).is_some();
                match (vision, audio) {
                    (true, true) => &[Text, ImageInput, VideoInput, AudioInput],
                    (true, false) => &[Text, ImageInput, VideoInput],
                    (false, true) => &[Text, AudioInput],
                    (false, false) => &[Text],
                }
            }
            Kind::Chat if path.is_some_and(|p| p.is_dir() && crate::lfm3_omni::is_omni(p)) => {
                &[Text, AudioInput, SpeechToSpeech, TextToSpeech]
            }
            Kind::Chat | Kind::Video | Kind::Image => return None,
            Kind::Embedding => &[Embeddings, Rerank],
            Kind::Rerank => &[Rerank],
            Kind::Transcription => {
                if let Some(p) = path.filter(|p| crate::gguf::is_gguf(p) || crate::gigaam::is_gigaam(p)) {
                    advisor::gigaam_caps(crate::gigaam::peek_kind(p).ok()?)
                } else if let Some(name) = cdn_name(source) {
                    advisor::gigaam_caps(cdn_kind(name)?)
                } else if let Some(m) = known().filter(|m| m.kind == advisor::Kind::Speech) {
                    m.caps
                } else if path.is_some_and(crate::nemotron_asr::is_speech_lm) {
                    advisor::SPEECH_LM
                } else if let Some(p) = path.filter(|p| crate::whisper::is_whisper(p)) {
                    whisper_caps(p)
                } else {
                    &[AudioInput, SpeechToText]
                }
            }
            Kind::Speech
                if path.is_some_and(crate::haru::is_haru)
                    || known().is_some_and(|m| m.kind == advisor::Kind::Tts && m.can(SpeechToSpeech)) =>
            {
                &[AudioInput, SpeechToSpeech, VoiceCloning]
            }
            Kind::Speech => {
                // An optional speaker encoder is installed beside the ZONOS3 backbone.
                let reference = if let Some(p) = path.filter(|p| crate::zonos::is_zonos(p)) {
                    zonos_encoder(p).then_some(false)
                } else if path.is_some_and(|p| crate::arktts::is_arktts(p) || crate::fish::is_drama(p)) {
                    Some(true)
                } else {
                    known()
                        .filter(|m| m.kind == advisor::Kind::Tts && m.can(VoiceCloning))
                        .map(|m| !crate::zonos::is_zonos(Path::new(m.repo)))
                };
                return Some(Self::speaker(reference));
            }
            Kind::Isolation => &[AudioInput, VoiceIsolation],
            Kind::Separation => &[AudioInput, SourceSeparation],
            Kind::Vad => &[AudioInput, VoiceActivityDetection],
            Kind::Depth if cfg!(feature = "media") => &[ImageInput, VideoInput, DepthEstimation],
            Kind::Depth => &[ImageInput, DepthEstimation],
            Kind::Segmentation => &[ImageInput, Segmentation],
            Kind::Ocr => &[ImageInput, Ocr],
            Kind::ComputerUse => return None, // Only an operator-configured runtime can serve it.
        };
        Some(Self {
            kind,
            caps,
            voice_reference_text: None,
            choice_max: None,
            asr: if kind == Kind::Transcription {
                Transcription::detect(source, path, caps)
            } else {
                None
            },
        })
    }

    /// Additional input types accepted by the loaded chat model's media
    /// processor. Only use this for ordinary chat models without specialized
    /// tasks (MiniCPM-o, LFM3 Omni, decision heads).
    pub fn chat_inputs(
        family: crate::engine::Family,
        path: &Path,
        mmproj: &crate::pixtral::Mmproj,
        observed: &mut crate::engine::Capabilities,
    ) -> Option<Self> {
        use crate::engine::Family;
        if !cfg!(feature = "media") || !observed.vision {
            return None;
        }
        // The engine accepts safetensors Gemma 4 models in general. A local
        // text-only copy can lack one or both towers.
        let caps: Caps = match family {
            Family::Gemma4 => {
                let config = crate::mm_config::MmConfig::load(path).ok();
                let enabled = *mmproj != crate::pixtral::Mmproj::None;
                observed.vision = enabled && config.as_ref().is_some_and(|c| c.vision.is_some());
                match (observed.vision, enabled && config.is_some_and(|c| c.audio.is_some())) {
                    (true, true) => &[Text, ImageInput, VideoInput, AudioInput],
                    (true, false) => &[Text, ImageInput, VideoInput],
                    (false, true) => &[Text, AudioInput],
                    (false, false) => &[Text],
                }
            }
            Family::Qwen => {
                let q = crate::qwen_vision::QwenMmConfig::load_with(path, mmproj).ok()??;
                if q.vision.minimax_m3 || q.vision.is_qwen25() {
                    return None;
                }
                &[Text, ImageInput, VideoInput]
            }
            Family::Glm5 => &[Text, ImageInput, VideoInput],
            _ => return None,
        };
        Some(Self {
            kind: Kind::Chat,
            caps,
            voice_reference_text: None,
            choice_max: None,
            asr: None,
        })
    }

    /// A FLUX control LoRA can change the transformer's input width.
    /// Only the loaded pipeline tells us whether a control or mask is mandatory.
    pub fn flux(pipe: &crate::flux::Pipeline) -> Self {
        let packed = 4 * pipe.vae.latent_channels;
        let caps: Caps = if pipe.is_chroma() || pipe.vae.encoder.is_none() {
            &[TextToImage]
        } else if pipe.transformer.cfg.in_channels == 2 * packed {
            &[Control, ImageToImage, Inpainting]
        } else if pipe.transformer.cfg.in_channels > packed {
            &[Inpainting]
        } else {
            &[TextToImage, ImageEdit, ImageToImage, Inpainting]
        };
        Self {
            kind: Kind::Image,
            caps,
            voice_reference_text: None,
            choice_max: None,
            asr: None,
        }
    }

    pub fn choice(choice_max: Option<usize>) -> Self {
        Self {
            kind: Kind::Chat,
            caps: &[Decisions, Choice],
            voice_reference_text: None,
            choice_max,
            asr: None,
        }
    }

    /// A server can attach the decision head to a compatible base under any alias.
    pub fn decisions(inputs: Option<Self>) -> Self {
        let basic = inputs.map_or(&[][..], |t| t.caps);
        // Decision heads leave ordinary chat and its media towers intact.
        let caps: Caps = match (basic.contains(&VideoInput), basic.contains(&AudioInput)) {
            (true, true) => &[Text, Decisions, ImageInput, VideoInput, AudioInput],
            (true, false) => &[Text, Decisions, ImageInput, VideoInput],
            (false, true) => &[Text, Decisions, AudioInput],
            _ => &[Text, Decisions],
        };
        Self {
            kind: Kind::Chat,
            caps,
            voice_reference_text: None,
            choice_max: None,
            asr: None,
        }
    }

    pub fn zonos_small() -> Self {
        Self {
            kind: Kind::Speech,
            caps: advisor::ZONOS_SMALL,
            voice_reference_text: Some(false),
            choice_max: None,
            asr: Some(Transcription::ZonosSmall),
        }
    }

    pub fn speaker(voice_reference_text: Option<bool>) -> Self {
        let caps: Caps = if voice_reference_text.is_some() {
            &[TextToSpeech, AudioInput, VoiceCloning]
        } else {
            &[TextToSpeech]
        };
        Self {
            kind: Kind::Speech,
            caps,
            voice_reference_text,
            choice_max: None,
            asr: None,
        }
    }

    fn describe(self, row: &mut Value) {
        write_caps(row, self.caps);
        if let Some(asr) = self.asr {
            row["transcription"] = asr.describe();
        }
        if self.kind == Kind::Speech && self.caps.contains(&SpeechToText) {
            row["modalities"] = json!({"input":["audio","text"],"output":["audio","text"]});
            row["context_length"] = json!(16384);
        }
        if self.caps.contains(&Choice) {
            row["modalities"] = json!({"input":["text"],"output":["choice"]});
            row["context_length"] = json!(crate::decide::jeff::MAX_TOKENS);
            if let Some(max) = self.choice_max {
                row["max_options"] = json!(max);
            }
        }
        if let Some(required) = self.voice_reference_text {
            row["voice_reference_text"] = json!(required);
        }
    }

    pub fn transcriber(source: &str, t: &crate::whisper::Transcriber) -> Self {
        let caps = if let Some(g) = t.gigaam() {
            advisor::gigaam_caps(g.model.kind)
        } else if t.speech_lm().is_some() {
            advisor::SPEECH_LM
        } else if t.info().family == "whisper" && t.special().multilingual {
            // A turbo or distilled checkpoint can still have the translate token.
            if t.special().translate.is_some() && advisor::lookup(source).is_none_or(|m| m.can(Translation)) {
                advisor::WHISPER
            } else {
                advisor::WHISPER_ASR
            }
        } else {
            &[AudioInput, SpeechToText]
        };
        Self {
            kind: Kind::Transcription,
            caps,
            voice_reference_text: None,
            choice_max: None,
            asr: caps.contains(&SpeechToText).then(|| Transcription::loaded(t)),
        }
    }
}

pub(super) fn zonos_encoder(path: &Path) -> bool {
    let dir = if path.is_file() { path.parent().unwrap_or(path) } else { path };
    dir.join("spk-encoder.gguf").is_file() || dir.join("gguf/spk-encoder.gguf").is_file()
}

fn write_caps(row: &mut Value, caps: &[Cap]) {
    row["capabilities"] = json!(caps.iter().map(|c| c.as_str()).collect::<Vec<_>>());
    if caps == [Decisions] {
        row["systemone"] = json!(true);
    } else if caps.contains(&SpeechToSpeech) {
        row["audio_out"] = json!(if caps.contains(&Text) { "lfm3_omni" } else { "haru" });
    }
}

/// Before the first load, an exact catalog match is useful for picking
/// a tool. Keep the estimate distinct from the engine's observed features.
/// In particular, an explicit empty set of operations is authoritative.
fn catalog_preview(row: &mut Value, kind: Option<Kind>, entry: &super::registry::Entry) {
    let Some(model) = entry.catalog else { return };
    if !matches!(kind, Some(Kind::Chat | Kind::Image)) || super::web::catalog_kind(model) != kind.map(Kind::as_str) {
        return;
    }
    let mut caps = model.caps.to_vec();
    if kind == Some(Kind::Chat) {
        let no_projector = entry
            .spec
            .option("mmproj")
            .is_some_and(|s| crate::pixtral::Mmproj::parse(s) == crate::pixtral::Mmproj::None);
        if no_projector || !cfg!(feature = "media") {
            caps.retain(|c| !matches!(c, ImageInput | VideoInput | AudioInput));
        }
    } else if let Some(sd) = super::registry::SdKind::catalog(model) {
        row["sd"] = sd.describe();
    } else if caps.contains(&Control) {
        if model.repo.contains("FLUX") {
            if matches!(entry.spec.option("vae_encoder"), Some("0" | "false" | "no")) {
                caps.retain(|c| *c == TextToImage);
            } else {
                row["control_type"] = json!("flux");
            }
        } else if entry.spec.option("controlnet").is_some_and(|s| !s.is_empty()) {
            row["control_type"] = json!("controlnet");
        } else {
            caps.retain(|c| *c != Control);
        }
    }
    write_caps(row, &caps);
    row["capabilities_source"] = json!("catalog");
}

fn video(row: &mut Value, pipeline: &str, path: Option<&Path>) {
    row["video_pipeline"] = json!(pipeline);
    match pipeline {
        "joi" => {
            row["runtime"] = json!("joi");
            write_caps(row, &[ImageToVideo, ImageInput, AudioInput]);
            row["modalities"] = json!({"input":["image","audio","text"],"output":["video"]});
        }
        "magi2-preview" if path.is_some_and(|dir| !crate::magi2::has_image_encoder(dir)) => {
            write_caps(row, &[TextToVideo]);
            row["modalities"] = json!({"input":["text"],"output":["video"]});
        }
        "h3" if cfg!(feature = "media") && path.and_then(crate::minimax_h3::video::release_partition).as_deref() == Some("ref2va") => {
            write_caps(row, &[ImageToVideo, ImageInput, AudioInput, VideoInput]);
            row["modalities"] = json!({"input":["text","image","audio","video"],"output":["video"]});
        }
        "h3" | "ltx" if !cfg!(feature = "media") => {
            write_caps(row, &[TextToVideo]);
            row["modalities"] = json!({"input":["text"],"output":["video"]});
        }
        "h3" | "magi2-preview" => {
            write_caps(row, &[TextToVideo, ImageToVideo, ImageInput]);
            row["modalities"] = json!({"input":["text","image"],"output":["video"]});
        }
        "ltx" => {
            write_caps(row, &[TextToVideo, ImageToVideo, ImageInput, AudioInput, VideoInput]);
            row["modalities"] = json!({"input":["text","image","audio","video"],"output":["video"]});
        }
        crate::longcat_avatar::PIPELINE => {
            write_caps(row, &[TextToVideo, ImageToVideo, ImageInput, AudioInput]);
            row["modalities"] = json!({"input":["text","image","audio"],"output":["video"]});
        }
        _ => {}
    }
}

impl Api {
    /// The public projection shared by /v1/models, both web roles and cluster inventory.
    pub(super) fn describe_model(&self, row: &mut Value, id: &str, kind: Option<Kind>, observed: Option<crate::engine::Capabilities>) {
        if kind == Some(Kind::Isolation)
            && let Some(info) = self.models.lookup(id).and_then(|e| e.isolation())
        {
            row["isolation"] = info;
        }
        if kind == Some(Kind::Vad) {
            write_caps(row, &[AudioInput, VoiceActivityDetection]);
            row["modalities"] = json!({"input":["audio"], "output":["timestamps","audio"]});
            row["sample_rate"] = json!(crate::gigaam::SAMPLE_RATE);
        } else if kind == Some(Kind::Separation) {
            write_caps(row, &[AudioInput, SourceSeparation]);
            row["modalities"] = json!({"input":["audio"],"output":["audio"]});
            if let Some((sources, rate, segment)) = self.models.lookup(id).and_then(|e| e.separation()) {
                row["sources"] = json!(sources);
                row["sample_rate"] = json!(rate);
                row["segment"] = json!(segment);
            }
        } else if kind == Some(Kind::Image) {
            if let Some(sd) = self.models.sd_kind(id) {
                row["sd"] = sd.describe();
            }
            let ids = self.models.sd_lora_ids(id);
            if !ids.is_empty() {
                row["lora_ids"] = json!(ids);
            }
            if let Some(mode) = self.models.panorama_mode(id) {
                row["world_mode"] = json!(mode);
            }
            if let Some(caps) = self.models.image_capabilities(id) {
                write_caps(row, caps);
                if caps.contains(&Control) {
                    row["control_type"] = json!(if self.models.is_flux(id) { "flux" } else { "controlnet" });
                }
            } else if let Some(entry) = self.models.lookup(id) {
                catalog_preview(row, kind, entry);
            }
        } else if kind == Some(Kind::Video) {
            if let Some(pipeline) = self.video_pipeline(id) {
                let path = if matches!(pipeline, "magi2-preview" | "h3") {
                    self.models.lookup(id).and_then(|e| self.models.path_of(&e.spec))
                } else {
                    None
                };
                video(row, pipeline, path.as_deref());
            }
        } else if self.skycua(id).is_some() {
            row["runtime"] = json!("skycua");
            write_caps(row, &[ImageInput, ComputerUse]);
            row["modalities"] = json!({"input":["text","image"],"output":["actions"]});
        } else if self.fermion(id).is_some() {
            row["runtime"] = json!("fermion");
            write_caps(row, &[Text, Thinking, Tools]);
            row["modalities"] = json!({"input":["text"],"output":["text"]});
        } else {
            let entry = self.models.lookup(id);
            let tasks = entry.and_then(|e| e.tasks());
            if let Some(tasks) = tasks {
                tasks.describe(row);
                if tasks.caps.contains(&Choice)
                    && let Some(limit) = observed.and_then(|c| c.context)
                {
                    row["context_length"] = json!(limit);
                }
                if !tasks.caps.contains(&Text) {
                    return;
                }
            }
            let Some(caps) = observed else {
                if tasks.is_none()
                    && let Some(entry) = entry
                {
                    catalog_preview(row, kind, entry);
                }
                return;
            };
            let mut labels = tasks.map_or(&[Text][..], |t| t.caps).to_vec();
            for (enabled, label) in [(caps.vision, ImageInput), (caps.tools, Tools), (caps.thinking, Thinking)] {
                if enabled && !labels.contains(&label) {
                    labels.push(label);
                }
            }
            write_caps(row, &labels);
            if let Some(limit) = caps.context {
                row["context_length"] = json!(limit);
            }
            let mut input = vec!["text"];
            if caps.vision {
                input.push("image");
            }
            if labels.contains(&VideoInput) {
                input.push("video");
            }
            if labels.contains(&AudioInput) {
                input.push("audio");
            }
            row["modalities"] =
                json!({"input": input, "output": if labels.contains(&SpeechToSpeech) { vec!["text","audio"] } else { vec!["text"] }});
        }
    }
}

/// Disk-only models use the same backend rules, with no per-alias options.
pub(super) fn describe_cache(row: &mut Value, e: &crate::model_cache::Entry) -> Option<Kind> {
    let (kind, image, path) = super::web::cache_detection(e)?;
    row["kind"] = json!(kind.as_str());
    if let Some(image) = image {
        if let Some(caps) = image.capabilities(None) {
            write_caps(row, caps);
        }
        if let super::registry::ImageKind::Sd(Some(sd)) = image {
            row["sd"] = sd.describe();
        }
        if image == super::registry::ImageKind::HunyuanWorld {
            row["world_mode"] = json!("text");
        }
    } else if kind == Kind::Video {
        let pipeline = if crate::ltx::is_ltx(&path) {
            "ltx"
        } else if crate::magi2::is_preview_dir(&path) {
            "magi2-preview"
        } else if crate::longcat_avatar::is_avatar(&path) {
            crate::longcat_avatar::PIPELINE
        } else {
            "h3"
        };
        video(row, pipeline, Some(&path));
    } else if let Some(tasks) = Tasks::detect(
        Some(kind),
        e.repo.as_deref().unwrap_or(&e.name),
        Some(&path),
        &crate::pixtral::Mmproj::Auto,
    ) {
        tasks.describe(row);
    }
    Some(kind)
}

#[cfg(all(test, feature = "media"))]
mod tests {
    use super::*;
    use crate::engine::{Capabilities, Family};
    use crate::pixtral::Mmproj;
    use crate::testdir::TestDir;

    #[test]
    fn transcription_controls_follow_the_checkpoint() {
        fn options(source: &str) -> Value {
            let task = Tasks::detect(None, source, None, &Mmproj::Auto).unwrap();
            let mut row = json!({"id":"alias"});
            task.describe(&mut row);
            row["transcription"].clone()
        }
        let dual = options("gigaam:v4_rnnt");
        assert_eq!(dual["modes"], json!(["e2e", "raw"]));
        assert_eq!(dual["future_context_ms"], json!([160, 320, 640]));
        let single = options("handy-computer/gigaam-multilingual-v2-e2e-rnnt-gguf:Q8_0");
        assert!(single["modes"].is_null());
        assert_eq!(single["future_context_ms"], dual["future_context_ms"]);
        assert!(options("gigaam:emo").is_null());
        assert_eq!(options("openai/whisper-large-v3-turbo")["family"], "whisper");
        assert_eq!(options("CohereLabs/cohere-transcribe-2.0")["modes"], json!(["verbatim", "clean"]));
        assert_eq!(options("nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B")["word_timestamps"], false);
        assert_eq!(options("Zyphra/ZONOS3-Small")["family"], "zonos3_small");
        for m in advisor::CATALOG
            .iter()
            .filter(|m| m.kind == advisor::Kind::Speech && m.can(SpeechToText))
        {
            let v = options(m.repo);
            let asr = Transcription::advertised(&v).unwrap_or_else(|| panic!("{}", m.repo));
            assert_eq!(asr.describe(), v, "{}", m.repo);
        }
    }

    #[test]
    fn chat_inputs_follow_the_towers_and_projector() {
        let dir = TestDir::new("chat-inputs");
        let inputs = |family, vision, mmproj, config: Value| {
            std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
            let mut observed = Capabilities {
                vision,
                ..Default::default()
            };
            let tasks = Tasks::chat_inputs(family, dir.path(), &mmproj, &mut observed);
            (observed.vision, tasks.map(|t| t.caps))
        };
        let gemma = json!({"vision_config":{"hidden_size":16,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":1,"num_key_value_heads":1},"audio_config":{}});
        assert_eq!(
            inputs(Family::Gemma4, true, Mmproj::Auto, gemma.clone()),
            (true, Some(&[Text, ImageInput, VideoInput, AudioInput][..]))
        );
        let mut observed = Capabilities {
            vision: true,
            ..Default::default()
        };
        let towers = Tasks::chat_inputs(Family::Gemma4, dir.path(), &Mmproj::Auto, &mut observed);
        assert_eq!(
            Tasks::decisions(towers).caps,
            &[Text, Decisions, ImageInput, VideoInput, AudioInput]
        );
        assert_eq!(inputs(Family::Gemma4, true, Mmproj::None, gemma), (false, Some(&[Text][..])));
        assert_eq!(
            inputs(Family::Gemma4, true, Mmproj::Auto, json!({"audio_config":{}})),
            (false, Some(&[Text, AudioInput][..]))
        );
        let mut qwen = json!({"vision_config":{"hidden_size":16,"intermediate_size":64,"depth":1,"num_heads":1,"out_hidden_size":16,"spatial_merge_size":2}});
        assert_eq!(
            inputs(Family::Qwen, true, Mmproj::Auto, qwen.clone()),
            (true, Some(&[Text, ImageInput, VideoInput][..]))
        );
        assert_eq!(inputs(Family::Qwen, false, Mmproj::Auto, qwen.clone()), (false, None));
        qwen["vision_config"]["window_size"] = json!(112);
        assert_eq!(inputs(Family::Qwen, true, Mmproj::Auto, qwen), (true, None));
        assert_eq!(
            inputs(Family::Glm5, true, Mmproj::Auto, json!({})),
            (true, Some(&[Text, ImageInput, VideoInput][..]))
        );
    }

    #[test]
    fn h3_reference_and_keyframe_partitions_offer_different_tasks() {
        let dir = TestDir::new("h3-inputs");
        for (partition, expected) in [
            ("fl2va", json!(["text-to-video", "image-to-video", "image-input"])),
            ("ref2va", json!(["image-to-video", "image-input", "audio-input", "video-input"])),
        ] {
            let index = json!({"_class_name":"MiniMaxH3Pipeline","_minimax_h3":{"partition":partition}});
            std::fs::write(dir.join("model_index.json"), index.to_string()).unwrap();
            let mut row = json!({});
            video(&mut row, "h3", Some(dir.path()));
            assert_eq!(row["capabilities"], expected);
        }
    }
}
