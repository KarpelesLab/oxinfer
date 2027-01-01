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
}

fn whisper_translation(path: &Path) -> bool {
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
    get("is_multilingual")
        .as_bool()
        .unwrap_or_else(|| cfg["vocab_size"].as_u64().is_some_and(|n| n >= 51865))
        && get("lang_to_id").as_object().is_none_or(|languages| !languages.is_empty())
        && get("task_to_id")
            .as_object()
            .is_none_or(|tasks| tasks.get("translate").is_some_and(Value::is_u64))
}

fn transcription(translate: bool) -> Caps {
    if translate {
        &[AudioInput, SpeechToText, Translation]
    } else {
        &[AudioInput, SpeechToText]
    }
}

impl Tasks {
    pub fn detect(kind: Option<Kind>, source: &str, path: Option<&Path>, mmproj: &crate::pixtral::Mmproj) -> Option<Self> {
        // Exact catalog matches can identify an unprobed source. A JEV bundle
        // also supports decisions, but generates text and has no Clef joint head.
        let known = || advisor::lookup(source);
        let clef = || source.eq_ignore_ascii_case("Cloudflare/clef-2") || path.is_some_and(crate::clef::has_head);
        let decision = || path.is_some_and(crate::decide::has_assets) || known().is_some_and(|m| m.can(Decisions) && m.can(Text));
        let kind = kind.or_else(|| {
            if clef() || decision() {
                Some(Kind::Chat)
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
        let caps: Caps =
            match kind {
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
                    } else {
                        transcription(path.is_some_and(|p| {
                            crate::nemotron_asr::is_speech_lm(p) || (crate::whisper::is_whisper(p) && whisper_translation(p))
                        }))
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
                Kind::Depth if cfg!(feature = "media") => &[ImageInput, VideoInput, DepthEstimation],
                Kind::Depth => &[ImageInput, DepthEstimation],
                Kind::Segmentation => &[ImageInput, Segmentation],
                Kind::Ocr => &[ImageInput, Ocr],
            };
        Some(Self {
            kind,
            caps,
            voice_reference_text: None,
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
        }
    }

    /// A server can attach the decision head to a compatible base under any alias.
    pub fn decisions() -> Self {
        Self {
            kind: Kind::Chat,
            caps: &[Text, Decisions],
            voice_reference_text: None,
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
        }
    }

    fn describe(self, row: &mut Value) {
        write_caps(row, self.caps);
        if let Some(required) = self.voice_reference_text {
            row["voice_reference_text"] = json!(required);
        }
    }

    pub fn transcriber(source: &str, t: &crate::whisper::Transcriber) -> Self {
        let caps = if let Some(g) = t.gigaam() {
            advisor::gigaam_caps(g.model.kind)
        } else {
            // A turbo or distilled checkpoint can still have the translate token.
            let whisper = t.info().family == "whisper"
                && t.special().multilingual
                && t.special().translate.is_some()
                && advisor::lookup(source).is_none_or(|m| m.can(Translation));
            transcription(t.speech_lm().is_some() || whisper)
        };
        Self {
            kind: Kind::Transcription,
            caps,
            voice_reference_text: None,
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
        "h3" | "magi2-preview" => {
            write_caps(row, &[TextToVideo, ImageToVideo, ImageInput]);
            row["modalities"] = json!({"input":["text","image"],"output":["video"]});
        }
        crate::longcat_avatar::PIPELINE | "ltx" => {
            write_caps(row, &[TextToVideo, ImageToVideo, ImageInput, AudioInput]);
            row["modalities"] = json!({"input":["text","image","audio"],"output":["video"]});
        }
        _ => {}
    }
}

impl Api {
    /// The public projection shared by /v1/models, both web roles and cluster inventory.
    pub(super) fn describe_model(&self, row: &mut Value, id: &str, kind: Option<Kind>, observed: Option<crate::engine::Capabilities>) {
        if kind == Some(Kind::Image) {
            if let Some(mode) = self.models.panorama_mode(id) {
                row["world_mode"] = json!(mode);
            }
            if let Some(caps) = self.models.image_capabilities(id) {
                write_caps(row, caps);
                if caps.contains(&Control) {
                    row["control_type"] = json!(if self.models.is_flux(id) { "flux" } else { "controlnet" });
                }
            }
        } else if kind == Some(Kind::Video) {
            if let Some(pipeline) = self.video_pipeline(id) {
                let path = if pipeline == "magi2-preview" {
                    self.models.lookup(id).and_then(|e| self.models.path_of(&e.spec))
                } else {
                    None
                };
                video(row, pipeline, path.as_deref());
            }
        } else if self.fermion(id).is_some() {
            row["runtime"] = json!("fermion");
            write_caps(row, &[Text, Thinking, Tools]);
            row["modalities"] = json!({"input":["text"],"output":["text"]});
        } else {
            let tasks = self.models.lookup(id).and_then(|e| e.tasks());
            if let Some(tasks) = tasks {
                tasks.describe(row);
                if !tasks.caps.contains(&Text) {
                    return;
                }
            }
            let Some(caps) = observed else { return };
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
