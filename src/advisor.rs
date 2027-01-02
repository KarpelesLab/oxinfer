//! The curated model catalog (`oxinfer --models`). Checks models against the detected memory,
//! GPU and free disk space and estimates text decoding speed. Catalog-only entries have no
//! execution plan or speed estimate.
//!
//! The estimate is the cost model the measurements follow: a decoded token reads every dense
//! weight once, so its time is the bytes read per token over the rate at which the kernel of that
//! weight format streams them, plus a fixed cost per layer (thread dispatch, attention, norms):
//!
//! ```text
//! seconds per token = bytes per token / rate(format) + layers * cost per layer
//! ```
//!
//! - On the CPU the rates are measured on the spot ([`calibrate`]): the real decode kernels of
//!   each format run on a random matrix for a fraction of a second. The cost per layer and the
//!   ratio between that rate and a model's are constants fitted on one machine ([`CPU_LAYER_MS`],
//!   [`CPU_FIT`]), so the estimate is rougher on a very different CPU.
//! - A GPU cannot be timed without loading a model, so its rates are those measured on one
//!   reference device per backend ([`GPU_REFS`]); on another device of that backend the estimate
//!   is marked as coming from the reference and may be far off.
//! - A checkpoint over 60% of the memory is streamed from storage ([`crate::stream`]): it runs,
//!   at a speed set by the storage, which is not estimated.
//!
//! What a model needs (download size, bytes read per token, layers) is a table of this file,
//! filled from the loader's own report on the checkpoints and from the README's model table.

use crate::platform::{DevicePref, GpuKind, Platform};
use std::path::{Path, PathBuf};

/// What a model is for. Only chat models get a speed estimate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Kind {
    Chat,
    Embedding,
    Image,
    Speech,
    Tts,
    Video,
    /// Audio in, audio out (voice isolation).
    Audio,
    /// Image in, a depth map out.
    Depth,
    /// Text-guided instance masks from a still image.
    Segmentation,
    /// Images in, text out (OCR).
    Ocr,
    /// Style prompt and lyrics to a song.
    Music,
    /// Predict GUI actions from a screenshot and a task.
    ComputerUse,
}

impl Kind {
    pub fn as_str(self) -> &'static str {
        match self {
            Kind::Chat => "chat",
            Kind::Embedding => "embedding",
            Kind::Image => "image",
            Kind::Speech => "speech-to-text",
            Kind::Tts => "text-to-speech",
            Kind::Video => "video",
            Kind::Audio => "audio",
            Kind::Depth => "depth",
            Kind::Segmentation => "segmentation",
            Kind::Ocr => "ocr",
            Kind::Music => "music",
            Kind::ComputerUse => "computer-use",
        }
    }
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "chat" | "llm" | "text" => Kind::Chat,
            "embedding" | "embeddings" | "embed" => Kind::Embedding,
            "image" | "images" => Kind::Image,
            "speech" | "speech-to-text" | "stt" | "whisper" => Kind::Speech,
            "tts" | "text-to-speech" => Kind::Tts,
            "video" | "videos" => Kind::Video,
            "audio" | "isolation" | "voice-isolation" | "separation" | "source-separation" | "vad" | "voice-activity-detection" => {
                Kind::Audio
            }
            "depth" | "depth-estimation" => Kind::Depth,
            "segmentation" | "segment" => Kind::Segmentation,
            "ocr" => Kind::Ocr,
            "music" | "text-to-music" => Kind::Music,
            "computer-use" => Kind::ComputerUse,
            _ => return None,
        })
    }
}

/// How the weights read at every token are stored, i.e. which kernel streams them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Format {
    /// bf16 safetensors as stored.
    Bf16,
    /// oxinfer's int8 blocks (`--quant q8`).
    Q8,
    /// oxinfer's 4-bit blocks (`--quant q4`) and MLX 4-bit checkpoints.
    Q4,
    /// GGUF Q8_0.
    GgufQ8,
    /// GGUF Q4_K / Q5_K / Q6_K mixes (`Q4_K_M` and the like).
    GgufQ4K,
    /// GGUF Q4_0.
    GgufQ4,
    /// GGUF Q2_K / Q3_K mixes (`UD-Q2_K_XL`).
    GgufLow,
    /// Atomic Chat's prequantized MAGI-2. No calibrated text kernel.
    W3A8,
    /// Tencent Joi Turbo. Served by its local W4A8 or NVFP4 runtime.
    W4A8,
    /// Platform-specific .weights served by Fermion. No native kernel.
    Fermion,
    /// GroovaMusic Producer and the MSVAE decoder (external research runtime).
    GroovaMusic,
    /// SkyCUA's vision-language backbone and fast policy, served by the local SkyCUA runtime.
    SkyCua,
    /// Half-precision Demucs checkpoint expanded to float32 at load.
    Demucs,
    /// GigaAM voice activity detector in the publisher's checkpoint format.
    GigaAmVad,
}

impl Format {
    /// Formats with text decode profiles, in the order of the cluster rate arrays.
    pub const ALL: [Format; 7] = [
        Format::Bf16,
        Format::Q8,
        Format::Q4,
        Format::GgufQ8,
        Format::GgufQ4K,
        Format::GgufQ4,
        Format::GgufLow,
    ];
    fn profile(self) -> Option<usize> {
        Format::ALL.iter().position(|f| *f == self)
    }
    fn index(self) -> usize {
        self.profile().expect("calibrated kernel")
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Format::Bf16 => "bf16",
            Format::Q8 => "q8",
            Format::Q4 => "q4",
            Format::GgufQ8 => "gguf-q8_0",
            Format::GgufQ4K => "gguf-q4_k",
            Format::GgufQ4 => "gguf-q4_0",
            Format::GgufLow => "gguf-q2_k",
            Format::W4A8 => "w4a8",
            Format::W3A8 => "w3a8",
            Format::Fermion => "fermion",
            Format::GroovaMusic => "groovamusic",
            Format::SkyCua => "skycua",
            Format::Demucs => "demucs-fp16",
            Format::GigaAmVad => "gigaam-vad",
        }
    }
    /// The GGUF block type timed for this format.
    fn ggml(self) -> Option<&'static str> {
        match self {
            Format::GgufQ8 => Some("Q8_0"),
            Format::GgufQ4K => Some("Q4_K"),
            Format::GgufQ4 => Some("Q4_0"),
            Format::GgufLow => Some("Q2_K"),
            _ => None,
        }
    }
    /// Higher is closer to the original weights.
    fn quality(self) -> u8 {
        match self {
            Format::Bf16 => 4,
            Format::Q8 | Format::GgufQ8 => 3,
            Format::Q4 | Format::GgufQ4K | Format::GgufQ4 => 2,
            Format::GgufLow
            | Format::W3A8
            | Format::W4A8
            | Format::Fermion
            | Format::GroovaMusic
            | Format::SkyCua
            | Format::Demucs
            | Format::GigaAmVad => 1,
        }
    }
}

/// `--quant q8` and `--quant q4` of a bf16 checkpoint read this fraction of its bytes per token
/// (measured: 0.85 / 1.50 and 0.42 / 1.50 GB on Qwen3.5-0.8B, 8.93 / 15.87 and 4.46 / 15.87 on
/// Qwen3.5-9B).
const Q8_OF_BF16: f64 = 0.565;
const Q4_OF_BF16: f64 = 0.281;

/// How a catalog entry is stored.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub enum Source {
    /// A bf16 (or fp16 / fp32) safetensors checkpoint: runs as stored, or quantized at load with
    /// `--quant q8` / `--quant q4` (the download is the same).
    Safetensors,
    /// A checkpoint in one fixed format (a GGUF file, an MLX 4-bit folder).
    Fixed(Format, &'static str),
}

/// What a model can do, as `--can` takes it and the table prints it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Cap {
    // Append new capabilities at the end to preserve published discriminants.
    /// Text in, text out.
    Text,
    ImageInput,
    VideoInput,
    AudioInput,
    /// A thinking block before the answer (`--think`).
    Thinking,
    /// Tool calls in the model's own format (`--tools`, the server's `tools`).
    Tools,
    /// Typed decisions (`--decide`, `/v1/decide`).
    Decisions,
    /// Rank documents with a cross-encoder or embedding model.
    Rerank,
    Embeddings,
    TextToImage,
    ImageToImage,
    /// Editing an image from an instruction.
    ImageEdit,
    Inpainting,
    /// A control image (edges, depth) or a ControlNet.
    Control,
    SpeechToText,
    /// Translate speech to text in the target language (English by default).
    Translation,
    TextToSpeech,
    VoiceCloning,
    TextToVideo,
    /// A first and / or last frame to video.
    ImageToVideo,
    /// The voice of a recording kept, the background removed (denoising).
    VoiceIsolation,
    /// Metric depth of an image (and the focal length).
    DepthEstimation,
    /// One mask for each matching object in a still image.
    Segmentation,
    /// The text of an image, line by line with boxes.
    Ocr,
    /// An image at a higher resolution (super-resolution), or enhanced at its own.
    Upscaling,
    /// A spoken response to a recording.
    SpeechToSpeech,
    /// Per-class probabilities for a recorded voice.
    EmotionRecognition,
    /// Separate an image into ordered RGBA layers.
    LayerDecomposition,
    /// Generate a song from a style prompt and lyrics.
    TextToMusic,
    /// Propose GUI actions from a task and a screenshot.
    ComputerUse,
    /// Guide image composition with SDXL original size, crop and target hints.
    SizeConditioning,
    /// A choice-only classifier with per-option probabilities.
    Choice,
    /// Generate a sound from a caption.
    TextToAudio,
    /// Split a recording into instrument and vocal stems.
    SourceSeparation,
    /// Timestamp speech regions and split recordings into transcribable clips.
    VoiceActivityDetection,
    /// Identify the language spoken in a recording.
    LanguageDetection,
    /// Answer a free-form question about a recording.
    AudioQuestionAnswering,
    /// Upscale and refine the generated image with a second pass.
    HiresFix,
    /// Select a normalized CLIP hidden state for prompt conditioning.
    ClipSkip,
}

impl Cap {
    pub const ALL: [Cap; 39] = [
        Cap::Text,
        Cap::ImageInput,
        Cap::VideoInput,
        Cap::AudioInput,
        Cap::Thinking,
        Cap::Tools,
        Cap::Decisions,
        Cap::Rerank,
        Cap::Embeddings,
        Cap::TextToImage,
        Cap::ImageToImage,
        Cap::ImageEdit,
        Cap::Inpainting,
        Cap::Control,
        Cap::SpeechToText,
        Cap::Translation,
        Cap::TextToSpeech,
        Cap::VoiceCloning,
        Cap::TextToVideo,
        Cap::ImageToVideo,
        Cap::VoiceIsolation,
        Cap::DepthEstimation,
        Cap::Segmentation,
        Cap::Ocr,
        Cap::Upscaling,
        Cap::SpeechToSpeech,
        Cap::EmotionRecognition,
        Cap::LayerDecomposition,
        Cap::TextToMusic,
        Cap::ComputerUse,
        Cap::SizeConditioning,
        Cap::Choice,
        Cap::TextToAudio,
        Cap::SourceSeparation,
        Cap::VoiceActivityDetection,
        Cap::LanguageDetection,
        Cap::AudioQuestionAnswering,
        Cap::HiresFix,
        Cap::ClipSkip,
    ];
    pub fn as_str(self) -> &'static str {
        match self {
            Cap::Text => "text",
            Cap::ImageInput => "image-input",
            Cap::VideoInput => "video-input",
            Cap::AudioInput => "audio-input",
            Cap::Thinking => "thinking",
            Cap::Tools => "tools",
            Cap::Decisions => "decisions",
            Cap::Rerank => "rerank",
            Cap::Embeddings => "embeddings",
            Cap::TextToImage => "text-to-image",
            Cap::ImageToImage => "image-to-image",
            Cap::ImageEdit => "image-edit",
            Cap::Inpainting => "inpainting",
            Cap::Control => "control",
            Cap::SpeechToText => "speech-to-text",
            Cap::Translation => "translation",
            Cap::TextToSpeech => "text-to-speech",
            Cap::VoiceCloning => "voice-cloning",
            Cap::TextToVideo => "text-to-video",
            Cap::ImageToVideo => "image-to-video",
            Cap::VoiceIsolation => "voice-isolation",
            Cap::DepthEstimation => "depth-estimation",
            Cap::Segmentation => "segmentation",
            Cap::Ocr => "ocr",
            Cap::Upscaling => "upscaling",
            Cap::SpeechToSpeech => "speech-to-speech",
            Cap::EmotionRecognition => "emotion-recognition",
            Cap::LayerDecomposition => "layer-decomposition",
            Cap::TextToMusic => "text-to-music",
            Cap::ComputerUse => "computer-use",
            Cap::SizeConditioning => "size-conditioning",
            Cap::Choice => "choice",
            Cap::TextToAudio => "text-to-audio",
            Cap::SourceSeparation => "source-separation",
            Cap::VoiceActivityDetection => "voice-activity-detection",
            Cap::LanguageDetection => "language-detection",
            Cap::AudioQuestionAnswering => "audio-question-answering",
            Cap::HiresFix => "hires-fix",
            Cap::ClipSkip => "clip-skip",
        }
    }
    pub fn parse(s: &str) -> Option<Self> {
        Cap::ALL.into_iter().find(|c| c.as_str() == s)
    }
}

/// One catalog entry.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct Model {
    /// What `--model` takes.
    pub repo: &'static str,
    pub kind: Kind,
    pub caps: &'static [Cap],
    /// Total parameters, in billions.
    pub params_b: f64,
    pub source: Source,
    /// Download size in GB. For catalog-only entries this counts the listed checkpoint alone.
    pub download_gb: f64,
    /// Bytes read per decoded token as stored, in GB (the loader's `streaming N GB/token`); 0
    /// where no speed is estimated (the kinds other than chat, and the chat models whose bytes
    /// per token were not measured).
    pub token_gb: f64,
    /// Transformer layers of the language model (0 where no speed is estimated).
    pub layers: u16,
    /// Mixture of experts: a decoded token reads only the routed experts, and the routing costs
    /// more per layer.
    pub moe: bool,
    pub note: &'static str,
    /// Memory the model keeps, in GB, where it differs from the download (0: the download): a
    /// LookAtMyQuant split reads its cold experts and n-gram table from storage as needed.
    pub memory_gb: f64,
    /// Bytes read per decoded token under `--quant q4`, in GB, where they are not `token_gb`
    /// times the 4-bit ratio (0: they are): a family that keeps some of its matrices in q8
    /// there (Nemotron-H: all but the routed experts).
    pub q4_token_gb: f64,
    /// Parameters a token routes through, in billions, of a mixture of experts whose bytes per
    /// token were not measured (0: not known): its guess reads this share of its weights rather
    /// than a tenth (`MOE_TOKEN_FRACTION`).
    pub active_b: f64,
    /// The checkpoint's `config.json` (the parts its loader reads) for a model whose layers do
    /// not each run once (GLM-5.4's loop), "" for any other: the layers' bytes and work per
    /// token are computed from it as the loader computes them from the files
    /// (`layer_cuts`), for a cluster none of whose members has the files.
    pub config: &'static str,
    /// The model this entry packages, where [`family_name`]'s reading of the repo id is wrong
    /// ("": that reading): the entries of one family (its quantizations, formats and
    /// derivatives such as uncensored builds) are one model to choose a variant of.
    pub family: &'static str,
    /// Decoding speed measured on each backend's reference device ([`GPU_REFS`]), tokens/s:
    /// `[Metal, CUDA]`, 0 where not measured. For a model the bandwidth model does not describe:
    /// a LookAtMyQuant pack decodes its codes as it goes and reads cold experts from storage, so
    /// its bytes per token over the device's rate would be several times its speed. On another
    /// device of the backend it is scaled as the rates are.
    pub gpu_tok_s: [f64; 2],
    /// The bf16 size, in GB, of the part `--quant` quantizes in a model where it quantizes only
    /// part of the weights (MAGI-2: the routed experts; the dense projections and the text
    /// encoder stay bf16), 0 for any other. With [`Model::memory_gb`] the bf16 run's resident
    /// size, its variants are `bf16`, `--quant q8` and the default `--quant q4`.
    pub quant_gb: f64,
}

impl Model {
    const fn new(repo: &'static str, kind: Kind, params_b: f64, download_gb: f64, caps: &'static [Cap]) -> Model {
        Model {
            repo,
            kind,
            caps,
            params_b,
            source: Source::Safetensors,
            download_gb,
            token_gb: 0.0,
            layers: 0,
            moe: false,
            note: "",
            memory_gb: 0.0,
            q4_token_gb: 0.0,
            active_b: 0.0,
            config: "",
            family: "",
            gpu_tok_s: [0.0, 0.0],
            quant_gb: 0.0,
        }
    }
    /// `--quant` quantizes `gb` of the weights (see [`Model::quant_gb`]).
    const fn quantizes(mut self, gb: f64) -> Model {
        self.quant_gb = gb;
        self
    }
    /// Measured decoding speed on the Metal and CUDA reference devices (see [`Model::gpu_tok_s`]).
    const fn gpu_measured(mut self, metal: f64, cuda: f64) -> Model {
        self.gpu_tok_s = [metal, cuda];
        self
    }
    /// The family this entry belongs to, by name (see [`Model::family`](Model#structfield.family)).
    const fn family(mut self, name: &'static str) -> Model {
        self.family = name;
        self
    }
    /// `b` billion parameters routed through per token (see [`Model::active_b`]).
    const fn active(mut self, b: f64) -> Model {
        self.active_b = b;
        self
    }
    /// The checkpoint's configuration (see [`Model::config`]).
    const fn config(mut self, json: &'static str) -> Model {
        self.config = json;
        self
    }
    /// Bytes per token under `--quant q4` (see [`Model::q4_token_gb`]).
    const fn q4_reads(mut self, gb: f64) -> Model {
        self.q4_token_gb = gb;
        self
    }
    /// Keeps `gb` in memory rather than the whole download (see [`Model::memory_gb`]).
    const fn memory(mut self, gb: f64) -> Model {
        self.memory_gb = gb;
        self
    }
    /// Bytes read per token (GB) and layers: the model gets a speed estimate.
    const fn speed(mut self, token_gb: f64, layers: u16) -> Model {
        self.token_gb = token_gb;
        self.layers = layers;
        self
    }
    /// Stored in one fixed format (a GGUF file, an MLX 4-bit folder, FP8 / NVFP4 weights).
    const fn fixed(mut self, format: Format, label: &'static str) -> Model {
        self.source = Source::Fixed(format, label);
        self
    }
    const fn moe(mut self) -> Model {
        self.moe = true;
        self
    }
    const fn note(mut self, note: &'static str) -> Model {
        self.note = note;
        self
    }
    pub fn can(&self, cap: Cap) -> bool {
        self.caps.contains(&cap)
    }
}

use Cap::*;
const QWEN_VL: &[Cap] = &[Text, ImageInput, VideoInput, Thinking, Tools];
const OMNI_INPUT: &[Cap] = &[Text, ImageInput, VideoInput, AudioInput, Thinking, Tools];
const GEMMA_L: &[Cap] = &[Text, ImageInput, Thinking, Tools];
const QWEN4: &[Cap] = &[Text, ImageInput, Thinking, Tools];
const AGENT: &[Cap] = &[Text, Thinking, Tools];
const EMBED: &[Cap] = &[Embeddings, Rerank];
pub(crate) const ZONOS_SMALL: &[Cap] = &[TextToSpeech, VoiceCloning, AudioInput, SpeechToText, Translation, Text, TextToAudio];
pub(crate) const WHISPER: &[Cap] = &[AudioInput, SpeechToText, Translation, LanguageDetection];
pub(crate) const WHISPER_ASR: &[Cap] = &[AudioInput, SpeechToText, LanguageDetection];
pub(crate) const SPEECH_LM: &[Cap] = &[AudioInput, SpeechToText, Translation, AudioQuestionAnswering];
const GIGAAM_ASR: &[Cap] = gigaam_caps(crate::gigaam::Kind::Asr);

pub(crate) const fn gigaam_caps(kind: crate::gigaam::Kind) -> &'static [Cap] {
    match kind {
        crate::gigaam::Kind::Asr => &[AudioInput, Embeddings, SpeechToText],
        crate::gigaam::Kind::Emo => &[AudioInput, Embeddings, EmotionRecognition],
        crate::gigaam::Kind::Ssl => &[AudioInput, Embeddings],
    }
}
const EDIT: &[Cap] = &[ImageEdit];
const JANUS: &[Cap] = &[TextToImage, ImageInput, Text];
/// A Stable Diffusion 1.x checkpoint, and an SDXL one.
pub(crate) const SD15: &[Cap] = &[TextToImage, ImageToImage, Inpainting, HiresFix, ClipSkip];
const SDXL: &[Cap] = &[TextToImage, ImageToImage, Inpainting, SizeConditioning];
const PARAMS: &str = "bytes per token and layers from the parameter count";
/// Mistral 5 Nano (measured on a DGX Spark and a Mac Studio M3 Ultra, see docs/mistral-5.md).
const MISTRAL5_NANO: &str = "tested on a DGX Spark: 17-19 tok/s with CUDA (the steps' products on the device; 22 with --quant q8, 28 with q4) \
     and 11 on its CPU, the Q4_K_M GGUF 34, eight replies at once 46 tok/s together, prompts 130 tok/s with CUDA and 78 on the CPU, 81 for \
     one of 65,536 tokens and 70 for one of 131,072 (20 KiB of session a token); on a Mac Studio M3 Ultra (96 GB) with Metal 50 tok/s (64 with --quant q8, 74 with q4; 20 on its CPU), \
     four replies at once 95 together, prompts 412 tok/s, 291 for one of 65,536 tokens: the release is kept in memory whole there (its \
     experts read by the device, given back under memory pressure) and gives 31 tok/s streamed; images, tools and the reasoning effort on \
     both chat APIs; mapped, nothing copied at the load; --mtp drafts with its own head (no faster there)";
/// Mistral 5 Flash (docs/mistral-5.md).
const MISTRAL5_FLASH: &str = "tested on a DGX Spark, streamed (258 GB against 121 GB of memory, 216 GB of experts read on demand): 1.8-3.4 tok/s, \
     prompts 19 tok/s with CUDA; images, tools and the reasoning effort on both chat APIs; --mtp 2.2 tok/s where plain is 1.8";
/// Ternary-Bonsai 2.5 27B (measured on an M5 Max, see docs/weights.md).
const BONSAI25: &str = "agentic Qwen3.8-27B in Hadamard-folded ternary weights with an MTP head (--mtp) and the mmproj \
     for images (also :Q2_0-mtp, and :PQ2_0 / :PTQ1_0 / :Q2_0 without the head); M5 Max Metal: PQ2_0 / Q2_0 32-37 tok/s \
     decoding, 600-760 tok/s prefill at 512 tokens, PTQ1_0 24-26 and 740-820; CPU 9-12 tok/s";
const NEMO_IMAGE_F32: &str = "autoregressive (4,176 tokens a 1024x1024 image), rendered by its ViT tokenizer; the float32 \
     release is converted at load (--quant q4: 23 GB peak, 3.9 min); M5 Max CPU 24 tok/s, 3 min an image; the GGUFs load \
     faster; source images experimental";
const NEMO_IMAGE_GGUF: &str = "18.9 GB + the 2.6 GB tokenizer folder of nvidia/Nemotron-Labs-Image-30B-A3B; a 1024x1024 \
     image (4,176 tokens) in 30-32 s on the M5 Max GPU (141-147 tok/s; 4 at once in 74-80 s), 107 s on its CPU (41 tok/s); \
     also Q8_0, Q4_K_M";
const GLM_TINY: &str = "text only (no vision tower, no MTP); only its header was loaded, not its weights";
/// GLM-5.4's `config.json` as the releases have it (the language model's part, the lists left to
/// their defaults; as `glm5::tests` reads it): its layers' bytes and work per token, for a
/// cluster none of whose members has its files ([`layer_cuts`]).
const GLM54_CONFIG: &str = r#"{"model_type": "glm_loop", "text_config": {
    "model_type": "glm_loop_text", "hidden_size": 6144, "num_hidden_layers": 78, "num_attention_heads": 64,
    "vocab_size": 154880, "intermediate_size": 12288, "n_routed_experts": 256, "kv_lora_rank": 512,
    "q_lora_rank": 2048, "qk_nope_head_dim": 192, "qk_rope_head_dim": 64, "v_head_dim": 256,
    "rms_norm_eps": 1e-5, "loop_prelude_layers": 26, "loop_layers": 28, "loop_cycles": 2,
    "loop_coda_layers": 24, "loop_swa_window": 128, "num_nextn_predict_layers": 1, "dtype": "bfloat16",
    "rope_parameters": {"mrope_section": [8, 12, 12], "rope_theta": 8000000, "rope_type": "default"}}}"#;
const GLM54: &str = "not run on its weights (checked on tiny checkpoints, its vision tower on the real weights, the layout from its header); images, video, MTP drafts (mtp=1)";

/// The models oxinfer was run with (the README's model table), by kind and size. What each can
/// do is what the README states for it. Bytes per token: the loader's report where the
/// checkpoint was loaded for the measurements of this file (Qwen3.5-0.8B / 4B / 9B, Qwen3-4B 4-bit,
/// Gemma 4 26B-A4B 4-bit, Llama 3.2 1B), the README's performance table for Gemma 4 and
/// Qwen3.8-27B, parameters x bits where the note says so; the other chat models get no speed
/// estimate.
pub const CATALOG: &[Model] = &[
    Model::new("taobao-mnn/MNN-Pocket-0.3B", Kind::Chat, 0.36, 0.72, &[Text])
        .speed(0.61, 28)
        .note("a small Qwen3 without a thinking block"),
    Model::new("Qwen/Qwen3-Reranker-0.6B", Kind::Chat, 0.6, 1.2, &[Rerank])
        .note("score documents with --rerank QUERY or POST /v1/rerank"),
    Model::new(crate::decide::jeff::REPO, Kind::Chat, 0.85, 1.81, &[Decisions, Choice])
        .note("Jeff v1.3 tool router. Use --decide choice with 1–93 options or --decision-from ajax-think-router with 1–5. The model scores options without calling tools."),
    Model::new("Qwen/Qwen3.5-0.8B", Kind::Chat, 0.8, 1.7, QWEN_VL).speed(1.50, 24),
    Model::new("bartowski/Llama-3.2-1B-Instruct-GGUF:Q4_K_M", Kind::Chat, 1.2, 0.8, &[Text])
        .fixed(Format::GgufQ4K, "GGUF Q4_K_M")
        .speed(0.80, 16),
    Model::new("bartowski/Llama-3.2-1B-Instruct-GGUF:Q8_0", Kind::Chat, 1.2, 1.3, &[Text])
        .fixed(Format::GgufQ8, "GGUF Q8_0")
        .speed(1.31, 16),
    Model::new("prism-ml/Ternary-Bonsai-2-2B-gguf:PTQ1_0", Kind::Chat, 1.9, 0.43, AGENT)
        .fixed(Format::GgufLow, "GGUF PTQ1_0 (ternary)")
        .note("Hadamard-folded ternary weights (also :PQ2_0, :Q2_0); the Metal decode graph (CUDA: the CPU)"),
    Model::new("KRAFTON/Raon-1-nano", Kind::Chat, 3.1, 7.1, AGENT)
        .speed(3.06, 24)
        .note("half of its parameters are a per-layer embedding table read one row a token"),
    Model::new("LiquidAI/LFM3-1.7B", Kind::Chat, 1.7, 3.5, AGENT).speed(3.46, 24),
    Model::new("Qwen/Qwen3.5-2B", Kind::Chat, 2.0, 4.57, QWEN_VL).speed(3.76, 24),
    Model::new("HauhauCS/Qwen3.5-2B-Uncensored-HauhauCS-Aggressive:Q4_K_M", Kind::Chat, 2.0, 1.94, QWEN_VL)
        .family("Qwen3.5-2B")
        .fixed(Format::GgufQ4K, "GGUF Q4_K_M")
        .speed(1.26, 24)
        .note("HauhauCS Aggressive (Uncensored). Includes the 0.67 GB F16 vision projector for images and video. Use --mmproj none for text only."),
    Model::new("HauhauCS/Qwen3.5-2B-Uncensored-HauhauCS-Aggressive:Q8_0", Kind::Chat, 2.0, 2.68, QWEN_VL)
        .family("Qwen3.5-2B")
        .fixed(Format::GgufQ8, "GGUF Q8_0")
        .speed(2.00, 24)
        .note("HauhauCS Aggressive (Uncensored). Includes the 0.67 GB F16 vision projector for images and video. Use --mmproj none for text only."),
    Model::new("LiquidAI/LFM3-Omni-2B", Kind::Chat, 2.2, 4.5, &[Text, ImageInput, AudioInput, SpeechToText, TextToSpeech, SpeechToSpeech])
        .speed(3.46, 24)
        .note("text, images and audio in; text or 24 kHz speech out (--speak TEXT -o out.wav, --audio Q.wav -o reply.wav); on the CPU"),
    Model::new("Qwen/Qwen2.5-VL-3B-Instruct", Kind::Chat, 3.8, 7.5, &[Text, ImageInput]),
    Model::new("ibm-granite/granite-4.2-3b", Kind::Chat, 3.7, 7.3, AGENT).speed(6.81, 40),
    Model::new("ibm-granite/granite-4.2-3b-GGUF:Q4_K_M", Kind::Chat, 3.7, 2.2, AGENT)
        .fixed(Format::GgufQ4K, "GGUF Q4_K_M")
        .speed(2.10, 40),
    Model::new("DFloat11/Qwen3-4B-DF11", Kind::Chat, 4.0, 5.74, AGENT)
        .family("Qwen3-4B")
        .memory(8.05)
        .speed(8.04,36)
        .note("Lossless DFloat11. Loading restores BF16 in host memory. Use --quant bf16 to keep it. Discrete CUDA GPUs can recompress selected projections automatically to avoid splitting layers across CPU and GPU."),
    Model::new("mlx-community/Qwen3-4B-4bit", Kind::Chat, 4.0, 2.4, AGENT)
        .fixed(Format::Q4, "MLX 4-bit")
        .speed(2.39, 36),
    Model::new("Qwen/Qwen3.5-4B", Kind::Chat, 4.0, 9.3, QWEN_VL).speed(8.41, 32),
    // The pre-training-only release beside Qwen3.5-4B: the same tensor names and shapes, the same
    // chat template (in tokenizer_config.json), meant for fine-tuning (docs/qwen.md).
    Model::new("Qwen/Qwen3.5-4B-Base", Kind::Chat, 4.0, 9.3, &[Text, ImageInput, VideoInput])
        .speed(8.41, 32)
        .note("the pre-trained model without post-training, a base for fine-tuning: it continues a text (--raw, /v1/completions); chat requests use its template"),
    Model::new("mlx-community/gemma-3-4b-it-4bit", Kind::Chat, 4.3, 3.4, &[Text]).fixed(Format::Q4, "MLX 4-bit"),
    Model::new("google/gemma-4-E2B-it", Kind::Chat, 5.1, 10.2, OMNI_INPUT).speed(4.6, 35),
    Model::new(
        "mlx-community/gemma-4-e2b-it-4bit",
        Kind::Chat,
        5.1,
        3.6,
        &[Text, ImageInput, AudioInput],
    )
    .fixed(Format::Q4, "MLX 4-bit"),
    Model::new("MiniMaxAI/SynLogic-7B", Kind::Chat, 7.6, 15.0, &[Text]).note("a Qwen2.5 fine-tune"),
    Model::new("google/gemma-4-E4B-it", Kind::Chat, 8.0, 16.0, OMNI_INPUT).speed(9.3, 42),
    Model::new(
        "mlx-community/gemma-4-e4b-it-4bit",
        Kind::Chat,
        8.0,
        5.2,
        &[Text, ImageInput, AudioInput],
    )
    .fixed(Format::Q4, "MLX 4-bit"),
    Model::new("Qwen/Qwen2.5-VL-7B-Instruct", Kind::Chat, 8.3, 16.6, &[Text, ImageInput]),
    Model::new("webAI-Official/TwIL-8B:Q4_K_M-balanced", Kind::Chat, 8.8, 5.3, AGENT)
        .fixed(Format::GgufQ4K, "GGUF Q4_K_M")
        .speed(5.11, 40)
        .note("a Granite 4.2 8B fine-tune that reasons at length (--think)"),
    Model::new("Qwen/Qwen3.5-9B", Kind::Chat, 9.0, 19.3, QWEN_VL).speed(15.87, 32),
    // The required agent adapter changes the chat model. Give Ajax its own
    // hardware recommendation across the six bundle formats.
    Model::new(crate::ajax::BASE, Kind::Chat, 9.0, 19.67, QWEN_VL)
        .family("Ajax-9B")
        .speed(16.22, 32)
        .note("Ajax-9B by PewDiePie, based on Qwen3.5-9B. Automatically loads the bundled rank-32 agent adapter. Trained for Odysseus tools. Ajax Router is available separately."),
    Model::new("pewdsiepie/Ajax-9B-GGUF:Q4_K_M", Kind::Chat, 9.0, 7.04, QWEN_VL)
        .family("Ajax-9B")
        .fixed(Format::GgufQ4K, "GGUF Q4_K_M")
        .speed(5.39, 32)
        .note("Ajax-9B by PewDiePie, based on Qwen3.5-9B. Includes the required F32 adapter and optional vision projector. Trained for Odysseus tools."),
    Model::new("pewdsiepie/Ajax-9B-GGUF:Q8_0", Kind::Chat, 9.0, 11.05, QWEN_VL)
        .family("Ajax-9B")
        .fixed(Format::GgufQ8, "GGUF Q8_0")
        .speed(8.78, 32)
        .note("Ajax-9B by PewDiePie, based on Qwen3.5-9B. Includes the required F32 adapter and optional vision projector. Trained for Odysseus tools."),
    Model::new(crate::ajax::MLX4, Kind::Chat, 9.0, 8.40, QWEN_VL)
        .family("Ajax-9B")
        .fixed(Format::Q4, "MLX 4-bit")
        .memory(14.69)
        .speed(9.71, 32)
        .note("Ajax-9B by PewDiePie, based on Qwen3.5-9B. Mixed 4/8-bit MLX with the bundled Odysseus agent adapter. Uses packed 8-bit projections on M1–M3 by default, otherwise expands them to BF16."),
    Model::new(crate::ajax::MLX8, Kind::Chat, 9.0, 11.28, QWEN_VL)
        .family("Ajax-9B")
        .fixed(Format::Q8, "MLX 8-bit")
        .memory(20.81)
        .speed(16.22, 32)
        .note("Ajax-9B by PewDiePie, based on Qwen3.5-9B. MLX with the bundled Odysseus agent adapter. Uses packed 8-bit projections on M1–M3 by default, otherwise expands them to BF16."),
    Model::new(crate::ajax::GPTQ, Kind::Chat, 9.0, 12.26, QWEN_VL)
        .family("Ajax-9B")
        .fixed(Format::Q4, "GPTQ Int4")
        .memory(15.50)
        .speed(9.05, 32)
        .note("Ajax-9B by PewDiePie, based on Qwen3.5-9B. The author's recommended NVIDIA release. Mixed GPTQ Int4 and BF16 with the bundled Odysseus agent adapter."),
    Model::new("HauhauCS/Qwen3.5-9B-Uncensored-HauhauCS-Aggressive:Q4_K_M", Kind::Chat, 9.0, 6.55, QWEN_VL)
        .family("Qwen3.5-9B")
        .fixed(Format::GgufQ4K, "GGUF Q4_K_M")
        .speed(5.04, 32)
        .note("HauhauCS Aggressive (Uncensored). Includes the 0.92 GB BF16 vision projector for images and video. Use --mmproj none for text only."),
    Model::new("HauhauCS/Qwen3.5-9B-Uncensored-HauhauCS-Aggressive:Q8_0", Kind::Chat, 9.0, 10.45, QWEN_VL)
        .family("Qwen3.5-9B")
        .fixed(Format::GgufQ8, "GGUF Q8_0")
        .speed(8.43, 32)
        .note("HauhauCS Aggressive (Uncensored). Includes the 0.92 GB BF16 vision projector for images and video. Use --mmproj none for text only."),
    Model::new("autotrust/JEV-9B", Kind::Chat, 9.0, 18.2, &[Decisions, Text]).note("typed decisions; image decisions with its vl/ folder"),
    Model::new("google/gemma-4-12B-it", Kind::Chat, 12.0, 24.0, GEMMA_L).note("supported, untested"),
    Model::new("openbmb/MiniCPM5-15B-A2.5B", Kind::Chat, 15.0, 30.0, AGENT)
        .speed(4.99, 28)
        .moe()
        .note("2.5B active; RTX PRO 6000: 194 tok/s decoding"),
    Model::new("openbmb/MiniCPM5-15B-A2.5B-GGUF:Q4_K_M", Kind::Chat, 15.0, 9.1, AGENT)
        .fixed(Format::GgufQ4K, "GGUF Q4_K_M")
        .speed(1.54, 28)
        .moe()
        .note("RTX PRO 6000: 302 tok/s decoding, 1240 tok/s prefill"),
    Model::new("google/gemma-4-26B-A4B-it", Kind::Chat, 25.8, 52.0, GEMMA_L)
        .speed(7.6, 30)
        .moe(),
    Model::new("mlx-community/gemma-4-26b-a4b-it-4bit", Kind::Chat, 25.8, 15.4, &[Text, ImageInput])
        .fixed(Format::Q4, "MLX 4-bit")
        .speed(2.26, 30)
        .moe(),
    Model::new("ggml-org/gemma-4-26B-A4B-it-GGUF:Q4_0", Kind::Chat, 25.8, 14.6, &[Text])
        .fixed(Format::GgufQ4, "GGUF Q4_0")
        .moe()
        .active(3.8),
    // (Gemma 4 26B-A4B's weights: google/gemma-4-26B-A4B-it's bytes per token and layers.)
    Model::new("autotrust/GEV-26B-Decide", Kind::Chat, 25.8, 52.2, &[Decisions, Text, ImageInput])
        .speed(7.6, 30)
        .moe()
        .note("typed decisions over text and images"),
    Model::new("MiniMaxAI/MiniMax-H3-Image-PE", Kind::Chat, 27.4, 18.0, &[Text, Thinking])
        .fixed(Format::Q4, "NVFP4")
        .note("the prompt enhancer of MiniMax-H3-Image (Qwen3.5-27B)"),
    Model::new("prism-ml/Ternary-Bonsai-2-27B-gguf:PTQ1_0", Kind::Chat, 27.4, 5.9, AGENT)
        .fixed(Format::GgufLow, "GGUF PTQ1_0 (ternary)")
        .note("Qwen3.8-27B in Hadamard-folded ternary weights (also :PQ2_0, :Q2_0); the Metal decode graph (CUDA: the CPU)"),
    Model::new("prism-ml/Ternary-Bonsai-2.5-27B-GGUF:PQ2_0-mtp", Kind::Chat, 27.3, 8.1, &[Text, ImageInput, Thinking, Tools])
        .fixed(Format::GgufLow, "GGUF PQ2_0 (ternary)")
        .speed(6.85, 64)
        .note(BONSAI25),
    Model::new("prism-ml/Ternary-Bonsai-2.5-27B-GGUF:PTQ1_0-mtp", Kind::Chat, 27.3, 6.9, &[Text, ImageInput, Thinking, Tools])
        .fixed(Format::GgufLow, "GGUF PTQ1_0 (ternary)")
        .speed(5.65, 64)
        .note(BONSAI25),
    Model::new("Qwen/Qwen3.8-27B", Kind::Chat, 27.8, 55.6, QWEN_VL).speed(51.0, 64),
    Model::new("ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF:IQ2_XS-mtp", Kind::Chat, 27.8, 8.8, AGENT)
        .fixed(Format::GgufLow, "GGUF GSQ-RCO IQ2_XS")
        .note("a ggml type per tensor (1 to 6 bits), with the MTP layer for --mtp; also :IQ2_S, :IQ3_XXS, :IQ3_S"),
    Model::new("autotrust/JEV-27B", Kind::Chat, 27.8, 54.4, &[Decisions, Text]).note("typed decisions"),
    Model::new("autotrust/JEV-27B-VL", Kind::Chat, 27.8, 56.1, &[Decisions, Text, ImageInput]).note("typed decisions over text and images"),
    Model::new("google/gemma-4-31B-it", Kind::Chat, 31.0, 62.0, GEMMA_L).note("supported, untested"),
    Model::new("ggml-org/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF:Q4_0", Kind::Chat, 31.6, 18.9, AGENT)
        .fixed(Format::GgufQ4, "GGUF Q4_0")
        .speed(2.73, 52)
        .moe()
        .note("no MTP, no speculative decoding (Mamba-2 state)"),
    Model::new("nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16", Kind::Chat, 31.6, 65.8, AGENT)
        .speed(6.44, 52)
        .q4_reads(2.85)
        .moe()
        .note("not run in this layout (its GGUF and the Transcribe fine-tune were); bytes per token from the parameter count"),
    // Nemotron-Labs Cascade 3: the bf16 release and the Q4_K_M GGUF ran (docs/nemotron.md).
    // (`--quant q4`: the routed experts in 4 bits, the other matrices in 8: 2.85 GB a token.)
    Model::new("nvidia/Nemotron-Labs-Cascade-3-30B-A3B", Kind::Chat, 31.6, 63.2, AGENT)
        .speed(6.44, 52)
        .q4_reads(2.85)
        .moe()
        .note("calls tools with thinking on (think=on; without it the model answers without calling); thinking kept across turns by its template; no speculative decoding (Mamba-2 state)"),
    Model::new("Jpluethe/Nemotron-Labs-Cascade-3-30B-A3B-GGUF:Q4_K_M", Kind::Chat, 31.6, 24.5, AGENT)
        .fixed(Format::GgufQ4, "GGUF Q4_K_M")
        .speed(2.47, 52)
        .moe()
        .note("Cascade 3 in GGUF (tools: with think=on); also :Q4_0-experts-Q8_0 (18.9 GB) and mradermacher/Nemotron-Labs-Cascade-3-30B-A3B-GGUF"),
    Model::new("MiniMaxAI/SynLogic-32B", Kind::Chat, 32.8, 66.0, &[Text]).note("a Qwen2.5 fine-tune"),
    Model::new("Qwen/Qwen3.6-35B-A3B", Kind::Chat, 35.0, 69.0, AGENT)
        .speed(6.0, 40)
        .moe()
        .note("bytes per token from the active parameter count"),
    Model::new("AtomicChat/MiniCPM-o-5_5-Uncensored-GGUF:Q4_K_M", Kind::Chat, 35.0, 23.88, OMNI_INPUT)
        .family("MiniCPM-o-5_5")
        .fixed(Format::GgufQ4K, "GGUF Q4_K_M")
        .speed(2.65, 40)
        .moe()
        .active(3.0)
        .note("Text replies from text, whole images, sampled video frames and audio. Includes vision and audio encoders. Use --mmproj none for text only. No speech output or full duplex."),
    Model::new("PixilabAI/Zawen-v0.1-35B-A3B", Kind::Chat, 35.0, 69.3, AGENT)
        .speed(6.0, 40)
        .moe()
        .note("a Qwen3.6-35B-A3B fine-tune for roleplay and creative writing; text only (no vision tower)"),
    Model::new("mradermacher/Zawen-v0.1-35B-A3B-GGUF:Q4_K_M", Kind::Chat, 35.0, 21.2, AGENT)
        .fixed(Format::GgufQ4, "GGUF Q4_K_M")
        .speed(1.84, 40)
        .moe()
        .note("Zawen in GGUF; also :IQ4_XS, :Q5_K_M, :Q6_K, :Q8_0"),
    // Qwen4: the GGUF ran (bytes per token are the loader's); the safetensors releases were
    // checked from their headers (zero weights in files of the real sizes), their bytes per token
    // the loader's report on those.
    Model::new("unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M", Kind::Chat, 35.0, 35.2, QWEN4)
        .fixed(Format::GgufQ4K, "GGUF UD-Q4_K_M")
        .speed(3.10, 40)
        .moe()
        .note("11.5 GB of it an n-gram table read a few rows a token; also :UD-Q4_K_XL, :UD-Q3_K_XL, :Q8_0 and the other quants"),
    Model::new("ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M", Kind::Chat, 35.0, 32.9, QWEN4)
        .fixed(Format::GgufQ4K, "GGUF Q4_K_M")
        .speed(3.18, 40)
        .moe()
        .note("llama.cpp's own conversion, in three parts with the n-gram table inside; not run with its weights (loaded from its headers over zeros; its Q8_0 projector run with unsloth's weights); --mtp fetches its MTP sidecar; also :Q2_K, :Q8_0"),
    Model::new("Qwen/Qwen4-35B-A3B", Kind::Chat, 35.0, 113.7, QWEN4)
        .speed(6.60, 40)
        .moe()
        .note("41 GB of it an n-gram table read a few rows a token; not run with its weights (its GGUF was)"),
    Model::new("OBLITERATUS/Qwen4-35B-A3B-OBLITERATED", Kind::Chat, 35.0, 113.7, QWEN4)
        .family("Qwen4-35B-A3B")
        .speed(6.60, 40)
        .moe()
        .note("OBLITERATUS edit of Qwen4. BF16 with vision tower and MTP head. Loaded from headers and n-gram constants over zeros. For text, :Q4_K_M and :Q8_0 select smaller files in the same repository."),
    Model::new("OBLITERATUS/Qwen4-35B-A3B-OBLITERATED:Q4_K_M", Kind::Chat, 35.0, 35.52, AGENT)
        .family("Qwen4-35B-A3B")
        .fixed(Format::GgufQ4K, "GGUF Q4_K_M")
        .speed(2.16, 40)
        .moe()
        .note("OBLITERATUS edit of Qwen4. Single GGUF with the n-gram table, tested on CPU. The repository has no GGUF vision projector."),
    Model::new("OBLITERATUS/Qwen4-35B-A3B-OBLITERATED:Q8_0", Kind::Chat, 35.0, 59.08, AGENT)
        .family("Qwen4-35B-A3B")
        .fixed(Format::GgufQ8, "GGUF Q8_0")
        .speed(3.52, 40)
        .moe()
        .note("OBLITERATUS edit of Qwen4. Single GGUF with the n-gram table, loaded from its header over zeros. The repository has no GGUF vision projector."),
    // OpenUncensored's Qwen4: its own GGUF ran (the loader's bytes per token); the safetensors
    // release is Qwen's files with 17 shards changed (the same headers, so its bytes per token),
    // and its edit ran over unsloth's UD-Q4_K_M (--lora). bartowski's quants of it were checked
    // from a header (zero weights).
    Model::new("OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF:Q4_K_M", Kind::Chat, 35.0, 36.0, QWEN4)
        .fixed(Format::GgufQ4K, "GGUF Q4_K_M")
        .speed(2.65, 40)
        .moe()
        .note("uncensored (abliterated): the publisher's GGUF of its edited weights, one file with the n-gram table inside; --mtp fetches its MTP sidecar (1.3 GB); also :Q6_K, :Q8_0 (not run)"),
    Model::new("bartowski/OpenUncensored_Qwen4-35B-A3B-Uncensored-GGUF:Q4_K_M", Kind::Chat, 35.0, 37.3, QWEN4)
        .family("Qwen4-35B-A3B")
        .fixed(Format::GgufQ4K, "GGUF Q4_K_M")
        .speed(3.07, 40)
        .moe()
        .note("uncensored (abliterated): imatrix quants of OpenUncensored's weights, the MTP layer inside; not run with its weights (loaded from its header over zeros); also :IQ1_M to :Q8_0"),
    Model::new("OpenUncensored/Qwen4-35B-A3B-Uncensored", Kind::Chat, 35.0, 113.7, QWEN4)
        .speed(6.60, 40)
        .moe()
        .note("uncensored (abliterated: the residual writers of layers 8-33 edited, 78 tensors; n-gram table, vision tower and MTP layer unchanged); same files as the release, not run with its weights (its GGUF was); the edit alone over any Qwen4-35B-A3B (run): --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M --lora OpenUncensored/Qwen4-35B-A3B-Uncensored (its edit.safetensors, 1.3 MB) or its PEFT form, --lora OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA (138 MB)"),
    Model::new("Qwen/Qwen4-35B-A3B-FP8", Kind::Chat, 35.0, 60.2, QWEN4)
        .fixed(Format::Q8, "FP8")
        .speed(5.59, 40)
        .moe()
        .note("FP8 experts and n-gram table; not run with its weights (its GGUF was)"),
    // (Qwen4-35B-A3B's bf16 layout with a 109M head: its bytes per token and layers.)
    Model::new("Cloudflare/clef-2", Kind::Chat, 35.0, 113.9, &[Decisions, ImageInput, VideoInput])
        .speed(6.60, 40)
        .moe()
        .note("a decision model on Qwen4-35B-A3B: typed questions scored by a joint schema head (--systemone, POST /v1/systemone)"),
    // Looped Qwen4: unsloth's UD-Q4_K_M and the loop adapter; bytes per token and layers are the
    // base's with layers 12-27 run three times.
    Model::new("sliderforthewin/Looped-Qwen4-35B-A3B", Kind::Chat, 35.0, 35.3, QWEN4)
        .fixed(Format::GgufQ4K, "GGUF UD-Q4_K_M + loop adapter")
        .speed(5.58, 72)
        .moe()
        .note("a 0.1 GB loop adapter over unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M: layers 12-27 run 3 times (--loop-depth); :QUANT picks another quant of the base"),
    // LookAtMyQuant's 3.5 GB split: the loader's bytes per token (the codes read: hot weights
    // and the routed experts), 3.5 GB peak resident measured on an M3 Ultra.
    Model::new("shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB", Kind::Chat, 35.0, 18.6, AGENT)
        .family("Qwen4-35B-A3B")
        .fixed(Format::GgufLow, "LookAtMyQuant 2-3 bit split")
        .speed(1.31, 40)
        .moe()
        .memory(3.5)
        .gpu_measured(29.0, 46.5)
        .note("2.9 GB of hot weights in memory, cold experts (8.6 GB) and the n-gram table (6.9 GB) read from storage as \
             needed; --router-mode stock|fast; decoding on Metal 29 tok/s (M3 Ultra; its CPU 17-18), on CUDA 46-47 \
             (RTX 5080); no images, no MTP"),
    // Ripple-65B: the NVFP4 checkpoint ran (its bytes per token are the loader's); the bf16 one
    // was never downloaded (a token reads all of it but the embedding table).
    Model::new("ricursiveAI/Ripple-65B-Preview-NVFP4", Kind::Chat, 65.0, 57.2, AGENT)
        .fixed(Format::Q4, "NVFP4")
        .speed(56.18, 80)
        .note("MLPs in NVFP4, attention in bf16; needs 60 GB of memory"),
    Model::new("ricursiveAI/Ripple-65B-Preview", Kind::Chat, 65.0, 129.6, AGENT)
        .speed(128.5, 80)
        .note("supported, untested (only its NVFP4 copy was run)"),
    // Muse Glimmer 1.5: every form ran on a DGX Spark (their bytes per token are
    // the loader's; docs/muse-glimmer.md); the INT4 one reads the same codes as the GGUF, the
    // bf16 one every matrix but the embedding table and the vision tower. The four forms also
    // on an M3 Ultra (Metal and its CPU).
    Model::new("meta-models/Muse-Glimmer-1.5-30B-GGUF:Q4_K", Kind::Chat, 30.0, 15.7, GEMMA_L)
        .fixed(Format::GgufQ4K, "GGUF Q4_K (INT4)")
        .speed(14.91, 52)
        .note("the INT4 weights as Q4_K, images through its mmproj file; tested on a DGX Spark: 14-21 tok/s with CUDA, 8-10 on the CPU; draft=auto (the dflash file beside it) doubles both; on an M3 Ultra 35-39 tok/s with Metal (draft=auto gains nothing there), 15-17 on its CPU"),
    Model::new("meta-models/Muse-Glimmer-1.5-30B-NVFP4", Kind::Chat, 30.0, 17.4, GEMMA_L)
        .fixed(Format::Q4, "NVFP4")
        .speed(14.91, 52)
        .note("NVFP4 weights and quantized MLP inputs as released; tested on a DGX Spark: 15-17 tok/s with CUDA, 5-6 on the CPU (its prompts at 13-15 tok/s there: use the GGUF on a CPU); on an M3 Ultra 36-37 tok/s with Metal, 10-12 on its CPU; 31 GB while loading"),
    Model::new("meta-models/Muse-Glimmer-1.5-30B-INT4", Kind::Chat, 30.0, 16.1, GEMMA_L)
        .fixed(Format::Q4, "INT4")
        .speed(14.91, 52)
        .note("tested on a DGX Spark: 14-17 tok/s with CUDA (26 with draft=auto), 8-9 on the CPU; its prompts on CUDA at 100 tok/s (the GGUF, the same model: 900); on an M3 Ultra 34-37 tok/s with Metal, 14-16 on its CPU, 32 GB resident (the GGUF: 16)"),
    Model::new("meta-models/Muse-Glimmer-1.5-30B", Kind::Chat, 30.0, 59.6, GEMMA_L)
        .speed(53.1, 52)
        .note("tested on a DGX Spark: 4-6 tok/s with CUDA (14-15 with draft=auto, 14 with --quant q4), 2.5 on the CPU; on an M3 Ultra 14-18 tok/s with Metal (30-38 with draft=auto, 65 GB resident then), 4-6 on its CPU"),
    // Ora's text-only checkpoint retains a 0.35 GB packed embedding. Reconstruct the
    // 26.51B projection weights in the requested precision when loading.
    Model::new(crate::glimmer::ora::REPO, Kind::Chat, 30.0, 6.635, AGENT)
        .family("Muse-Glimmer-1.5-30B")
        .memory(53.37)
        .speed(53.02, 52)
        .note("Ora 1.9 bpw, text only. EXL3 projections expand on load to bf16, q8 or q4. The IQ2_XXS token embedding stays packed. Allow extra memory during loading. Use the root checkpoint."),
    // Unbound's twelve bf16 shards include the vision tower. Enpitsu JA
    // quantizes this derivative, with its own Japanese DFlash-2 sidecars.
    // GGUF sizes exclude the optional projector and drafter. Per-token
    // reads exclude the token embedding (Q8_0 in IQ3_S).
    Model::new("nokeepai/Muse-Glimmer-1.5-30B-Unbound", Kind::Chat, 30.0, 59.58, GEMMA_L)
        .family("Muse-Glimmer-1.5-30B")
        .speed(53.02, 52)
        .note("Unbound, nokeep's uncensored Glimmer derivative with vision, reasoning and tools. Full bf16 weights in 12 shards. Also loads with --quant q8 or q4."),
    Model::new("yasono-enpitsu/Muse-Glimmer-1.5-30B-Enpitsu-JA-Uncensored:IQ3_S", Kind::Chat, 30.0, 13.59, GEMMA_L)
        .family("Muse-Glimmer-1.5-30B")
        .fixed(Format::GgufLow, "GGUF IQ3_S (v1.1)")
        .speed(12.15, 52)
        .note("日本語向けの軽量版。Japanese-focused quantization of Unbound with a Q8_0 token embedding. Images use the 3.85 GB BF16 projector. draft=auto adds the 1.37 GB Japanese Q3_K_M DFlash-2 drafter."),
    Model::new("yasono-enpitsu/Muse-Glimmer-1.5-30B-Enpitsu-JA-Uncensored:IQ2_M", Kind::Chat, 30.0, 10.30, GEMMA_L)
        .family("Muse-Glimmer-1.5-30B")
        .fixed(Format::GgufLow, "GGUF IQ2_M")
        .speed(9.53, 52)
        .note("日本語向けの最小版。The smallest Japanese-focused GGUF of Unbound. Images use the 3.85 GB BF16 projector."),
    Model::new("yasono-enpitsu/Muse-Glimmer-1.5-30B-Enpitsu-JA-Uncensored:Q4_K_M", Kind::Chat, 30.0, 16.92, GEMMA_L)
        .family("Muse-Glimmer-1.5-30B")
        .fixed(Format::GgufQ4K, "GGUF Q4_K_M")
        .speed(16.16, 52)
        .note("日本語向けの4ビット版。Japanese-focused GGUF of Unbound. Images use the 3.85 GB BF16 projector. The Q4_K_M drafter is a separate file."),
    // Kujirachan retained the V2 ID for the V3 update. Each file stands alone.
    // Read volume excludes the GGUF header and token embedding.
    Model::new("Kujirachan/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-V2-GGUF:UD-Q4_K_XL", Kind::Chat, 30.0, 15.69, AGENT)
        .family("Muse-Glimmer-1.5-30B")
        .fixed(Format::GgufQ4K, "GGUF UD-Q4_K_XL")
        .speed(14.92, 52)
        .note("CHiPS Abliterated V2 (December 29 V3 update). Q4_K throughout. Text only. No projector or drafter in this repository."),
    Model::new("Kujirachan/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-V2-GGUF:UD-IQ2_XXS", Kind::Chat, 30.0, 10.74, AGENT)
        .family("Muse-Glimmer-1.5-30B")
        .fixed(Format::GgufLow, "GGUF UD-IQ2_XXS")
        .speed(10.15, 52)
        .note("CHiPS Abliterated V2 (December 29 V3 update). Smallest file, with a mix of IQ, Q3_K and Q4_K blocks. Text only. No projector or drafter in this repository."),
    Model::new("Kujirachan/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-V2-GGUF:NVFP4", Kind::Chat, 30.0, 16.36, AGENT)
        .family("Muse-Glimmer-1.5-30B")
        .fixed(Format::Q4, "GGUF NVFP4")
        .speed(14.92, 52)
        .note("CHiPS Abliterated V2 (December 29 V3 update). NVFP4 weights with a Q8_0 token embedding. Text only. No projector or drafter in this repository."),
    Model::new("Kujirachan/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-V2-GGUF:Q8_0", Kind::Chat, 30.0, 29.61, AGENT)
        .family("Muse-Glimmer-1.5-30B")
        .fixed(Format::GgufQ8, "GGUF Q8_0")
        .speed(28.17, 52)
        .note("CHiPS Abliterated V2 (December 29 V3 update). Eight-bit weights. Text only. No projector or drafter in this repository."),
    // AtomicChat's Uncensored GGUFs of the bf16 release (llama.cpp's conversion, a rank-1
    // refusal-direction edit merged at strength 1.1 into the 105 writers of the residual stream):
    // 20 quants from 7.2 to 29.6 GB, ggml-org's DFlash-2 drafters, a BF16 / F16 projector.
    // Bytes per token: the headers' tensors but the embedding table. Run on shiro (RTX PRO 6000,
    // CUDA and CPU); docs/muse-glimmer.md.
    Model::new("AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF:Q4_K_M", Kind::Chat, 30.0, 16.9, GEMMA_L)
        .fixed(Format::GgufQ4K, "GGUF Q4_K_M")
        .speed(16.17, 52)
        .note("uncensored (a rank-1 refusal-direction edit baked in); images with the BF16 projector beside it, draft=auto takes the Q8_0 DFlash-2 drafter; tested: perplexity 7.942 (llama.cpp 7.942), 80 tok/s decode on an RTX PRO 6000; also 19 other quants, :Q8_0 (29.6 GB) to :AD-IQ2_V2 (7.2 GB); the edit alone: --lora AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF/Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf:1.1 on an unedited file"),
    Model::new("AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF:GSQ-RCO-7950M-IQ2_XXS_S", Kind::Chat, 30.0, 7.95, GEMMA_L)
        .fixed(Format::GgufLow, "GGUF GSQ-RCO IQ2_XXS_S")
        .speed(7.50, 52)
        .note("uncensored; a ggml type per tensor (RCO), GSQ rounding; tested: coherent chat, perplexity 10.45 (Q4_K_M 7.94; llama.cpp 10.45), 85 tok/s on an RTX PRO 6000; also the RCO builds :RCO-7460M-IQ2_XXS_RXS (7.5 GB) to :RCO-10650M-IQ3_S_RCO (10.6 GB)"),
    Model::new("AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF:AD-IQ2_V2", Kind::Chat, 30.0, 7.21, GEMMA_L)
        .fixed(Format::GgufLow, "GGUF AD-IQ2_V2")
        .speed(6.85, 52)
        .note("uncensored; the smallest file, IQ2_XXS and IQ2_S only; tested: coherent chat, perplexity 12.72 (Q4_K_M 7.94; llama.cpp 12.74), 100 tok/s on an RTX PRO 6000; also :AD-IQ2_XXXXS (7.3 GB)"),
    Model::new("unsloth/Qwen3.8-Flash-Next-GGUF:UD-Q4_K_XL", Kind::Chat, 125.0, 111.0, AGENT)
        .fixed(Format::GgufQ4K, "GGUF UD-Q4_K_XL")
        .speed(3.8, 48)
        .moe()
        .note("29 GB of it an n-gram table read a few rows a token; bytes per token and layers from the parameter count"),
    Model::new("SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF:IQ2_XS", Kind::Chat, 125.0, 68.5, AGENT)
        .fixed(Format::GgufLow, "GGUF GSQ-RCO IQ2_XS")
        .moe()
        .note("abliterated Qwen3.8-Flash-Next, a ggml type per tensor; also :IQ3_XXS, :IQ3_S, :Q2_0 (ternary experts); supported, untested"),
    Model::new("unsloth/MiniMax-M3.1-Flash-GGUF:UD-Q2_K_XL", Kind::Chat, 220.0, 144.0, AGENT)
        .fixed(Format::GgufLow, "GGUF UD-Q2_K_XL")
        .moe(),
    Model::new("unsloth/MiniMax-M2.7-GGUF:UD-Q4_K_XL", Kind::Chat, 229.0, 141.0, AGENT)
        .fixed(Format::GgufQ4K, "GGUF UD-Q4_K_XL")
        .moe()
        .active(10.0),
    Model::new("MiniMaxAI/MiniMax-M2.7", Kind::Chat, 229.0, 230.0, AGENT)
        .fixed(Format::Q8, "FP8")
        .moe()
        .active(10.0),
    Model::new("unsloth/DeepSeek-V4-Flash-GGUF:UD-Q2_K_XL", Kind::Chat, 284.0, 97.0, AGENT)
        .fixed(Format::GgufLow, "GGUF UD-Q2_K_XL")
        .speed(4.4, 48)
        .moe()
        .note(PARAMS),
    Model::new("unsloth/GLM-5.3-Flash-GGUF:UD-Q2_K_XL", Kind::Chat, 313.0, 109.0, AGENT)
        .fixed(Format::GgufLow, "GGUF UD-Q2_K_XL")
        .speed(8.95, 45)
        .moe()
        .note("text only (no vision tower, no MTP)"),
    Model::new("ggml-org/GLM-5.3-Flash-GGUF:Q4_K", Kind::Chat, 313.0, 181.0, AGENT)
        .fixed(Format::GgufQ4K, "GGUF Q4_K")
        .speed(13.9, 45)
        .moe()
        .note(GLM_TINY),
    Model::new("zai-org/GLM-5.3-Flash", Kind::Chat, 313.0, 328.0, AGENT)
        .fixed(Format::Q8, "FP8")
        .speed(22.2, 45)
        .moe()
        .note(GLM_TINY),
    // (A GLM-5.3-Flash fine-tune: the release's layout, so the loader's 22.2 GB a token.)
    Model::new("nex-agi/Nex-N2.6", Kind::Chat, 313.0, 328.0, AGENT)
        .fixed(Format::Q8, "FP8")
        .speed(22.2, 45)
        .moe()
        .note("a GLM-5.3-Flash fine-tune; text only; not run (the same architecture and template)"),
    Model::new("Scantist/GLM-5.3-SLIM-GGUF:UD-IQ2_M-E192", Kind::Chat, 573.0, 180.0, AGENT)
        .fixed(Format::GgufLow, "GGUF UD-IQ2_M")
        .speed(21.2, 78)
        .moe()
        .note("GLM-5.3 pruned to 192 experts; only its header was loaded, not its weights"),
    Model::new("unsloth/GLM-5.3-GGUF:UD-IQ1_S", Kind::Chat, 754.0, 217.0, AGENT)
        .fixed(Format::GgufLow, "GGUF UD-IQ1_S")
        .moe()
        .note("not run (GLM-5.3 was checked on tiny checkpoints and on the SLIM header)"),
    // GLM-5.4: the loop transformer (78 layers, 106 run per token: the layers' fixed cost is per
    // slot, as Inkling's), MXFP8 / BF16 releases and RadixArk's requantizations; bytes per token
    // from the loader on each layout (headers only, docs/glm.md), the slots counted.
    Model::new("zai-org/GLM-5.4", Kind::Chat, 754.0, 780.2, QWEN_VL)
        .fixed(Format::Q8, "MXFP8")
        .speed(56.9, 106)
        .moe()
        .config(GLM54_CONFIG)
        .note(GLM54),
    Model::new("zai-org/GLM-5.4-BF16", Kind::Chat, 754.0, 1508.0, QWEN_VL)
        .fixed(Format::Bf16, "BF16")
        .speed(108.8, 106)
        .moe()
        .config(GLM54_CONFIG)
        .note(GLM54),
    Model::new("RadixArk/GLM-5.4-INT8", Kind::Chat, 754.0, 757.6, QWEN_VL)
        .fixed(Format::Q8, "INT8")
        .speed(56.9, 106)
        .moe()
        .config(GLM54_CONFIG)
        .note(GLM54),
    Model::new("RadixArk/GLM-5.4-MXFP4-FP8", Kind::Chat, 754.0, 412.5, QWEN_VL)
        .fixed(Format::Q4, "MXFP4 experts")
        .speed(42.3, 106)
        .moe()
        .config(GLM54_CONFIG)
        .note("GLM-5.4 with MXFP4 experts; not run (its experts are repacked when routed to); only its header was read"),
    Model::new("RadixArk/GLM-5.4-NVFP4", Kind::Chat, 754.0, 466.1, QWEN_VL)
        .fixed(Format::Q4, "NVFP4 experts")
        .speed(64.0, 106)
        .moe()
        .config(GLM54_CONFIG)
        .note("GLM-5.4 with NVFP4 experts; not run (its experts are repacked when routed to); only its header was read"),
    // ERNIE 5.5 Flash Base: a base model (completions, no chat template), never run on the real
    // weights (the agreement with Baidu's code is measured on tiny checkpoints; bytes per token
    // from the loader on the layout of the release).
    Model::new("baidu/ERNIE-5.5-Flash-Base", Kind::Chat, 280.0, 288.0, &[Text])
        .fixed(Format::Q8, "FP8")
        .speed(14.2, 43)
        .moe()
        .note("supported, untested; a base model: it continues a text, there is no chat template"),
    Model::new("baidu/ERNIE-5.5-Flash-Base-BF16", Kind::Chat, 280.0, 573.0, &[Text])
        .speed(26.3, 43)
        .moe()
        .note("supported, untested; a base model: it continues a text, there is no chat template"),
    Model::new(crate::neutrino::REPO, Kind::Chat, 26.4, 4.842, &[Text, Thinking, Tools])
        .family("Neutrino-2")
        .fixed(Format::Fermion, "Fermion .weights")
        .moe()
        .note("Looped Inkling-2 Mini derivative. Uses a separate local Fermion runtime. 4.84 GB on Apple silicon or 4.80 GB on NVIDIA plus an optional 0.13 GB draft. Fermion Community License 1.1. Powered by Neutrino, Fermion Research."),
    // Inkling-2 Mini: the loop runs layers 6..18 three times (48 layer applications per token,
    // which is what `speed` counts; bytes per token from the loader on each file).
    Model::new(
        "thinkingmachines/Inkling-2-Mini",
        Kind::Chat,
        26.4,
        19.5,
        &[Text, ImageInput, Thinking, Tools],
    )
    .fixed(Format::Q4, "NVFP4")
    .speed(5.34, 48)
    .moe()
    .note("matches transformers on the real weights; Metal: ~56 tok/s decode, ~1850 tok/s prefill (M5 Max); --mtp drafts with its MTP head"),
    Model::new(
        "OpenUncensored/Inkling-2-Mini-Uncensored",
        Kind::Chat,
        26.4,
        19.5,
        &[Text, ImageInput, Thinking, Tools],
    )
    .fixed(Format::Q4, "NVFP4")
    .speed(5.34, 48)
    .moe()
    .note("uncensored (abliterated: the 20 attention output projections edited, experts, vision tower and MTP head unchanged); same files as the release; the edit alone as a PEFT LoRA: --lora OpenUncensored/Inkling-2-Mini-Uncensored-LoRA"),
    Model::new(
        "ggml-org/Inkling-2-Mini-GGUF:Q8_0",
        Kind::Chat,
        26.4,
        27.8,
        &[Text, ImageInput, Thinking, Tools],
    )
    .fixed(Format::GgufQ8, "GGUF Q8_0")
    .speed(5.11, 48)
    .moe()
    .note("images with the mmproj beside it; Metal: ~59 tok/s decode, ~1600 tok/s prefill (M5 Max; llama.cpp 38 / 1000); --draft auto with unsloth's drafter (used unasked on M4 / M5 class Metal only: slower than plain decoding on an M3 Ultra and on CUDA, measured on a DGX Spark)"),
    Model::new(
        "unsloth/Inkling-2-Mini-GGUF:UD-IQ3_XXS",
        Kind::Chat,
        26.4,
        11.7,
        &[Text, ImageInput, Thinking, Tools],
    )
    .fixed(Format::GgufLow, "GGUF UD-IQ3_XXS")
    .speed(2.92, 48)
    .moe()
    .note("unsloth's own layout (the root files); --kv-cache q8 for long contexts on 16-24 GB; Metal: ~66 tok/s decode; the drafter beside it is fetched and used unasked on M4 / M5 class Metal only (--draft auto elsewhere)"),
    Model::new(
        "unsloth/Inkling-2-Mini-GGUF:UD-IQ2_XXS",
        Kind::Chat,
        26.4,
        8.5,
        &[Text, ImageInput, Thinking, Tools],
    )
    .fixed(Format::GgufLow, "GGUF UD-IQ2_XXS")
    .speed(2.40, 48)
    .moe()
    .note("the phone file: in memory (GPU) on a 16 GB iPad, streamed from flash on 8-12 GB iPhones (docs/inkling.md, iOS); --kv-cache q8; Metal: ~73 tok/s decode (M5 Max); also :UD-IQ1_S (7.8 GB)"),
    Model::new(
        "AtomicChat/Inkling-2-Mini-Uncensored-GGUF:AD-Q4_K",
        Kind::Chat,
        26.4,
        16.5,
        &[Text, ImageInput, Thinking, Tools],
    )
    .fixed(Format::GgufQ4, "GGUF AD-Q4_K")
    .moe()
    .note("uncensored (a rank-1 refusal-direction LoRA baked in); llama.cpp's layout; Metal: ~62 tok/s decode (llama.cpp 41); also :AD-IQ3_S (13.3 GB), :AD-IQ2_M (8.7 GB, run); images with the mmproj beside it"),
    // The same quantizations without the LoRA, which AtomicChat ships separately: applied at
    // run time (`--lora`), switchable, closer to the baked files than the base (docs/lora.md).
    Model::new(
        "AtomicChat/Inkling-2-Mini-GGUF:AD-IQ2_M",
        Kind::Chat,
        26.4,
        8.7,
        &[Text, ImageInput, Thinking, Tools],
    )
    .fixed(Format::GgufLow, "GGUF AD-IQ2_M")
    .moe()
    .note("the base of the Uncensored files; + --lora AtomicChat/Inkling-2-Mini-Uncensored-GGUF/Inkling-2-Mini-Uncensored-LoRA.gguf (44 MB) applies their LoRA at run time (strength :SCALE, 0 = off) instead of a second 8.7 GB file; also :AD-Q4_K (16.5 GB), :AD-IQ3_S (13.3 GB)"),
    // Inkling-2 Small: never run on the real weights (neither release fits the download budget;
    // the agreement with transformers is measured on tiny checkpoints, the vision tower on the
    // real one; bytes per token from the layout of the releases).
    Model::new(
        "thinkingmachines/Inkling-2-Small-MXFP8",
        Kind::Chat,
        594.0,
        622.8,
        &[Text, ImageInput, Thinking, Tools],
    )
    .fixed(Format::Q8, "MXFP8")
    .speed(23.5, 48)
    .moe()
    .note("supported, untested on the real weights; 73 GB of memory for the experts' scales; no MTP"),
    Model::new(
        "thinkingmachines/Inkling-2-Small",
        Kind::Chat,
        594.0,
        393.5,
        &[Text, ImageInput, Thinking, Tools],
    )
    .fixed(Format::Q4, "NVFP4")
    .speed(19.0, 48)
    .moe()
    .note("supported, untested on the real weights; its NVFP4 experts are repacked in memory (290 GB): MXFP8 streams; no MTP"),
    Model::new(
        "MiniMaxAI/MiniMax-M3",
        Kind::Chat,
        427.0,
        854.0,
        &[Text, ImageInput, Thinking, Tools],
    )
    .moe(),
    Model::new("MiniMaxAI/MiniMax-Text-01", Kind::Chat, 456.0, 912.0, &[Text, Tools])
        .moe()
        .active(46.0),
    Model::new("MiniMaxAI/MiniMax-VL-01", Kind::Chat, 456.0, 913.0, &[Text, ImageInput, Tools])
        .moe()
        .active(46.0),
    // Document OCR: pages in, text with its layout out (docs/ocr.md). 2.4B of the parameters are
    // the routed experts of its 12 layers (6 of 64 per token), 0.4B its SAM + CLIP image encoder.
    Model::new("baidu/Unlimited-OCR-2", Kind::Chat, 3.3, 6.7, &[Text, ImageInput])
        .moe()
        .note("document OCR: page images to text with layout blocks; not a chat model"),
    // An image redrawn as SVG markup (docs/unlimited-svg.md): the encoder and the decoder of
    // Unlimited-OCR-2 without its block-sparse attention, the same sizes.
    Model::new("baidu/Unlimited-SVG", Kind::Chat, 3.3, 6.7, &[Text, ImageInput])
        .moe()
        .note("an image redrawn as SVG markup; not a chat model"),
    // DeepSeek V4.1 Flash: this conversion was never run on the real weights (the
    // agreement with DeepSeek's code is measured on tiny checkpoints). Sizes with the 111 GB of
    // engram tables (IQ4_NL), which every conversion needs. Images where the repository has
    // the vision tower as an mmproj file (0.97 GB, fetched with the model): the tower alone
    // matches DeepSeek's code on the released weights of both snapshots (the mmproj files of
    // unsloth, ISTA-DASLab, ggml-org and AtomicChat, on the CPU and on CUDA), and images were run
    // with the 1214 language model only. The tokenizer in each build's header gives the official
    // one's ids (docs/deepseek-v4.md).
    Model::new(
        "unsloth/DeepSeek-V4.1-Flash-1017-GGUF:UD-IQ1_S",
        Kind::Chat,
        748.0,
        233.0,
        &[Text, ImageInput, Thinking, Tools],
    )
    .fixed(Format::GgufLow, "GGUF UD-IQ1_S")
    .moe()
    .note("supported, untested; 111 GB of it engram tables read a few rows a token; image input from its mmproj file (the tower alone matches DeepSeek's code), not run on these weights"),
    // The 1214 snapshot in unsloth's layout (as its 1017 repository: each quantization's last
    // part is the engram file, a Q8_0 draft at the top level, the tower as mmproj files). Run
    // on the real UD-IQ1_S weights on a DGX Spark, CPU and CUDA (docs/deepseek-v4.md).
    Model::new(
        "unsloth/DeepSeek-V4.1-Flash-1214-GGUF:UD-IQ1_S",
        Kind::Chat,
        748.0,
        233.0,
        &[Text, ImageInput, Thinking, Tools],
    )
    .fixed(Format::GgufLow, "GGUF UD-IQ1_S")
    .speed(7.93, 40)
    .moe()
    .note("tested on a DGX Spark (streamed, 6.1 GB resident): chat, thinking, tool calls, images from its mmproj file, a 16k-token prompt; perplexity 3.137 against llama.cpp's 3.158, the same greedy tokens until two are near even; decode 8.7-8.9 tok/s plain, 8.3-12.7 with its draft (fetched and used by default), prefill 15-22 tok/s; 111 GB of it engram tables read a few rows a token; larger builds up to BF16 (699 GB) as `:UD-Q2_K_XL`, `:Q8_0`, ... were not run"),
    // The smallest complete V4.1 checkpoint (120.7 GB of backbone + the 110.6 GB engram file,
    // which `org/repo:IQ1_M` fetches as the build's sixth part): run on the real weights.
    Model::new(
        "ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF:IQ1_M",
        Kind::Chat,
        748.0,
        231.3,
        &[Text, ImageInput, Thinking, Tools],
    )
    .fixed(Format::GgufLow, "GGUF IQ1_M")
    .speed(7.18, 40)
    .moe()
    .note("tested: same greedy tokens and perplexity as llama.cpp on the same file; streamed (5.4 GB resident); image input from its mmproj file (the tower alone matches DeepSeek's code), not run on these weights"),
    Model::new(
        "ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF:IQ2_XXS",
        Kind::Chat,
        748.0,
        183.0,
        &[Text, ImageInput, Thinking, Tools],
    )
    // (Half of its experts pruned for code: not the release's model.)
    .family("DeepSeek-V4.1-Flash-1017-Coder")
    .fixed(Format::GgufLow, "GGUF IQ2_XXS")
    .moe()
    .note("supported, untested; 192 of 384 experts kept; fetch DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf (111 GB, the repository's root) by hand"),
    Model::new(
        "AtomicChat/DeepSeek-V4.1-Flash-1017-Uncensored-GSQ-RCO-GGUF:IQ1_M",
        Kind::Chat,
        748.0,
        232.0,
        AGENT,
    )
    .fixed(Format::GgufLow, "GGUF IQ1_M")
    .moe()
    .note("supported, untested; needs DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf (111 GB) of ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF beside it; text only (no mmproj file in the repository)"),
    // The 1214 snapshot: 1017's architecture, tensors and tokenizer with new weights. The one
    // GGUF so far keeps the release's MXFP4 experts (its engram table is a part of the folder).
    Model::new(
        "AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF:AD-MXFP4",
        Kind::Chat,
        748.0,
        433.0,
        &[Text, ImageInput, Thinking, Tools],
    )
    .fixed(Format::GgufQ4, "GGUF AD-MXFP4")
    .speed(12.5, 40)
    .moe()
    .note("tested: runs streamed (8.0 GB resident) on the CPU and on Metal, greedy tokens as llama.cpp's on chat prompts, 5-6 tok/s on an M3 Ultra with 96 GB (bound by storage: 290 GB of MXFP4 experts); image input from its mmproj file, run on these weights (drawn PNG and JPEG pictures described, one and two a prompt); its DSpark draft (8.5 GB) is fetched with it and used on the CPU path (5.8 against 5.5 tok/s), not by default on Metal there (4.8-6.1 against 5.5-6.3)"),
    // AtomicChat's GSQ-RCO builds of the 1214 snapshot (ordinary GGUF, llama.cpp's `deepseek41`
    // layout in seven parts, a ggml type per tensor: IQ1_M to Q5_K, the head with GSQ rounding),
    // and the same with a rank-1 refusal-direction LoRA merged into 82 Q5_K tensors. Six builds
    // each, 223 to 304 GB: `:IQ1_M`, `:IQ2_XXS`, `:IQ2_XS`, `:Q2_K-Fast`, and the twins with a
    // smaller engram table `:IQ2_XXS-Engram-Q3_K`, `:IQ2_XS-Engram-Q2_K`. Parts that builds
    // share (the IQ4_NL engram table, a twin's experts) are fetched once (docs/deepseek-v4.md).
    Model::new(
        "AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF:IQ2_XXS",
        Kind::Chat,
        748.0,
        249.0,
        &[Text, ImageInput, Thinking, Tools],
    )
    .fixed(Format::GgufLow, "GGUF IQ2_XXS")
    .speed(7.45, 40)
    .moe()
    .note("supported, not run on the weights: the Uncensored repository's first three parts are these byte for byte, and its other four differ in 82 tensors; six builds from 223 GB (`:IQ2_XXS-Engram-Q3_K`) to 304 GB (`:Q2_K-Fast`), 111 GB of each the engram table (84 GB as Q3_K, 65 GB as Q2_K); image input from its mmproj file and its DSpark draft are those of AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF; `--lora AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF/lora/DeepSeek-V4.1-Flash-1214-Uncensored-LoRA.gguf:2` is the Uncensored release's edit at run time"),
    Model::new(
        "AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF:IQ2_XXS",
        Kind::Chat,
        748.0,
        249.0,
        &[Text, ImageInput, Thinking, Tools],
    )
    .fixed(Format::GgufLow, "GGUF IQ2_XXS")
    .speed(7.45, 40)
    .moe()
    .note("tested on an M3 Ultra with 96 GB (streamed, Metal and CPU, the same tokens on both): chat, thinking, tool calls, two calls in one reply, an image from its mmproj file, the server's endpoints with 1 to 8 requests at once; perplexity 2.594 on 16 chunks of wikitext-2 (AD-MXFP4 2.137, UD-IQ1_S 2.778); decode 16-17 tok/s on Metal, 10 on the CPU (9-12 with its draft, the CPU's default), prefill 8-34 tok/s; on a DGX Spark with CUDA the same checks, perplexity 2.594, decode 6-9 tok/s; the merged tensors are the base repository's plus twice the repository's LoRA (checked on sampled rows); six builds from 223 GB (`:IQ2_XXS-Engram-Q3_K`) to 304 GB (`:Q2_K-Fast`), 111 GB of each the engram table (84 GB as Q3_K, 65 GB as Q2_K); image input from its mmproj file and its DSpark draft are those of AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF"),
    Model::new(
        "unsloth/Mistral-Large-4-1T-A52B-GGUF:UD-Q2_K_XL",
        Kind::Chat,
        1000.0,
        378.0,
        &[Text, ImageInput, Tools],
    )
    .fixed(Format::GgufLow, "GGUF UD-Q2_K_XL")
    .speed(19.6, 48)
    .moe()
    .note(PARAMS),
    // Mistral 5 Nano and Flash ("NemoChonk"): the releases keep the trunk in bf16 and the routed
    // experts as MXFP4, read in place. Bytes per token: the loader's report (the trunk and 10
    // experts in each mixture), which is nearly all bf16.
    Model::new(
        "mistralai/NemoChonk-Nano-95B-A7B-Preview",
        Kind::Chat,
        95.2,
        63.3,
        &[Text, ImageInput, Thinking, Tools],
    )
    .fixed(Format::Bf16, "bf16, MXFP4 experts")
    .speed(9.4, 40)
    .moe()
    .note(MISTRAL5_NANO),
    Model::new(
        "mistralai/NemoChonk-Flash-422B-A24B-Preview",
        Kind::Chat,
        422.1,
        258.3,
        &[Text, ImageInput, Thinking, Tools],
    )
    .fixed(Format::Bf16, "bf16, MXFP4 experts")
    .speed(34.0, 52)
    .moe()
    .note(MISTRAL5_FLASH),
    // llama.cpp's conversion (the `nemochonk` architecture). The repository was
    // `...-Preview-GGUF` until December (that name redirects) and now holds an mmproj file.
    Model::new(
        "AtomicChat/NemoChonk-Nano-95B-A7B-GGUF:Q4_K_M",
        Kind::Chat,
        95.2,
        59.1,
        &[Text, Thinking, Tools],
    )
    .family("NemoChonk-Nano-95B-A7B-Preview")
    .fixed(Format::GgufQ4K, "GGUF Q4_K_M")
    .speed(3.94, 40)
    .moe()
    .note("tested on a DGX Spark (CPU and CUDA): 18-21 tok/s, four replies at once 28 tok/s together, prompts 121 tok/s on the CPU and 153 with CUDA (measured before the steps' products went to the device); images with the repository's mmproj file (3.4 GB); the same repository's MXFP4_MOE (53.4 GB) gives 22 tok/s with its trunk on an RTX 5080; further from the release than the release itself (KL 1e-2 to 2e-2 on a short prompt)"),
    // LongCat-2.5 and LongCat-2.0: never run (3.5 TB each); the agreement with the published code
    // is measured on tiny checkpoints, the loader on the releases' headers, and
    // LongCat-Flash-Lite-Sparse (the same architecture) was run on its real weights. Bytes per
    // token: the loader's report.
    Model::new("meituan-longcat/LongCat-2.5", Kind::Chat, 1600.0, 3562.0, AGENT)
        .fixed(Format::Bf16, "bf16")
        .speed(112.2, 38)
        .moe()
        .note("supported, untested; text only (no vision tower, no MTP)"),
    Model::new("meituan-longcat/LongCat-2.0", Kind::Chat, 1600.0, 3552.0, AGENT)
        .fixed(Format::Bf16, "bf16")
        .speed(112.2, 38)
        .moe()
        .note("supported, untested; the text model of LongCat-2.5"),
    Model::new("meituan-longcat/LongCat-Flash-Lite-Sparse", Kind::Chat, 69.0, 138.3, &[Text, Tools])
        .fixed(Format::Bf16, "bf16")
        .speed(9.1, 14)
        .moe()
        .note("63 GB of it n-gram tables read a few rows a token; no thinking mode"),
    // Kimi K3.1 Pro: text only here (no vision tower), never run on the real weights (the
    // agreement with Moonshot's code is measured on tiny checkpoints; the loader was tried on
    // these files' headers). Bytes per token: the dense weights of 93 layers and 16 experts each.
    Model::new("midagedev/Kimi-K3.1-Pro-GGUF:IQ1_S", Kind::Chat, 2800.0, 580.0, AGENT)
        .fixed(Format::GgufLow, "GGUF IQ1_S")
        .speed(41.7, 93)
        .moe()
        .note("supported, untested; text only"),
    Model::new("KarLexAI/Kimi-K3.1-Pro-GGUF:KLX-IQ1_S", Kind::Chat, 2800.0, 593.0, AGENT)
        .fixed(Format::GgufLow, "GGUF KLX-IQ1_S")
        .speed(55.5, 93)
        .moe()
        .note("supported, untested; text only"),
    Model::new("DevQuasar/moonshotai.Kimi-K3.1-Pro-GGUF:MXFP4_MOE", Kind::Chat, 2800.0, 1509.0, AGENT)
        .family("Kimi-K3.1-Pro")
        .fixed(Format::GgufQ4, "GGUF MXFP4_MOE")
        .speed(84.6, 93)
        .moe()
        .note("supported, untested; the release's own 4-bit experts; text only"),
    // Amazon Ergo: the agreement with transformers' model is measured on tiny checkpoints, and
    // the loader was run on the release's headers; the whole model was never run (docs/ergo.md).
    // Bytes per token: 41.6 GB of bf16 matrices outside the experts and 8 MXFP4 experts in each
    // of 63 layers. Mapped, never loaded: the matrices outside the experts must fit in memory.
    Model::new("Amazon-FMR/Ergo", Kind::Chat, 1100.0, 626.1, AGENT)
        .fixed(Format::Q4, "MXFP4 experts")
        .speed(59.6, 64)
        .moe()
        .note("supported, untested on the real weights; CPU only, mapped from disk (18 GB of experts read per token)"),
    Model::new("sentence-transformers/all-MiniLM-L6-v2", Kind::Embedding, 0.023, 0.09, EMBED),
    Model::new("BAAI/bge-small-en-v1.5", Kind::Embedding, 0.033, 0.13, EMBED),
    Model::new(
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        Kind::Embedding,
        0.118,
        0.47,
        EMBED,
    ),
    Model::new("intfloat/multilingual-e5-small", Kind::Embedding, 0.118, 0.47, EMBED).note("size from the parameter count"),
    Model::new("google/embeddinggemma-300m", Kind::Embedding, 0.3, 1.2, EMBED),
    Model::new("google/embeddinggemma-2", Kind::Embedding, 0.74, 1.5, EMBED).note("text, images and audio in one space (--image, --audio)"),
    Model::new("mixedbread-ai/mxbai-embed-large-v1", Kind::Embedding, 0.335, 1.3, EMBED),
    Model::new("Qwen/Qwen3-Embedding-0.6B", Kind::Embedding, 0.6, 1.2, EMBED),
    Model::new("BAAI/bge-m3", Kind::Embedding, 0.6, 2.3, EMBED).note("dense, sparse and ColBERT"),
    Model::new("NovaSearch/stella_en_1.5B_v5", Kind::Embedding, 1.5, 6.2, EMBED).note("a head per output size (--dim)"),
    Model::new("Alibaba-NLP/gte-Qwen2-1.5B-instruct", Kind::Embedding, 1.5, 7.1, EMBED),
    Model::new("openai/whisper-tiny", Kind::Speech, 0.039, 0.15, WHISPER),
    Model::new("openai/whisper-base", Kind::Speech, 0.074, 0.29, WHISPER),
    Model::new("openai/whisper-small", Kind::Speech, 0.24, 0.97, WHISPER),
    Model::new("distil-whisper/distil-large-v3", Kind::Speech, 0.756, 1.5, &[AudioInput, SpeechToText]).note("English"),
    Model::new("openai/whisper-medium", Kind::Speech, 0.769, 3.1, WHISPER),
    Model::new("openai/whisper-large-v3-turbo", Kind::Speech, 0.809,1.6,WHISPER_ASR),
    Model::new("openai/whisper-large-v3", Kind::Speech, 1.55, 3.1, WHISPER),
    Model::new("nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B", Kind::Speech, 34.0,67.5,SPEECH_LM)
        .note("a speech LM (audio encoders in front of Nemotron-H); one segment per file, no timestamps"),
    Model::new("CohereLabs/cohere-transcribe-2.0", Kind::Speech, 2.0, 4.3, &[AudioInput, SpeechToText])
        .note("14 languages, word timestamps, verbatim or clean transcripts"),
    Model::new("ai-sage/GigaAM-v4", Kind::Speech, 0.24, 0.49, GIGAAM_ASR)
        .note("Russian and English, punctuated (e2e) or raw (GigaAM Zapformer); streaming at 160-640 ms (stream=true)"),
    Model::new("ai-sage/GigaAM-Multilingual-v2", Kind::Speech, 0.77, 1.6, GIGAAM_ASR)
        .note("21 languages (GigaAM Zapformer, --language tags), punctuated or raw; streaming at 160-640 ms"),
    Model::new("ai-sage/GigaAM-v3@e2e_rnnt", Kind::Speech, 0.24, 0.45, GIGAAM_ASR)
        .note("Russian, punctuated and normalized (GigaAM); also @e2e_ctc, @rnnt, @ctc; word timestamps, the GigaAM VAD past 30 s"),
    Model::new("ai-sage/GigaAM-Multilingual@large_ctc", Kind::Speech, 0.6, 2.3, GIGAAM_ASR)
        .note("GigaAM's charwise CTC for 70+ languages (best on Russian, Kazakh, Kyrgyz, Uzbek); @ctc is the 220M one"),
    // GigaAM's community GGUF conversions: dequantized to float32 at load (the memory of the
    // float32 model), the transcripts of the rounded weights (docs/gigaam.md).
    Model::new("handy-computer/gigaam-v3-e2e-rnnt-gguf:Q8_0", Kind::Speech, 0.24, 0.27, GIGAAM_ASR)
        .fixed(Format::GgufQ8, "GGUF Q8_0")
        .memory(0.95)
        .note("GigaAM-v3 e2e RNN-T for transcribe.cpp (F16 / F32 files: the original's transcripts); 1 word in 124 differs from the original on the 71 s sample"),
    Model::new("amx-community/GigaAM-v4-GGUF:rnnt-q8_0", Kind::Speech, 0.24, 0.27, GIGAAM_ASR)
        .fixed(Format::GgufQ8, "GGUF Q8_0")
        .memory(0.96)
        .note("GigaAM-v4 for audio.cpp, both heads; :rnnt-f16 gives the original's transcripts; streaming at 160-640 ms"),
    Model::new("handy-computer/gigaam-multilingual-v2-e2e-rnnt-gguf:Q8_0", Kind::Speech, 0.77, 0.83, GIGAAM_ASR)
        .fixed(Format::GgufQ8, "GGUF Q8_0")
        .memory(3.1)
        .note("GigaAM-Multilingual-v2's e2e head for transcribe.cpp, 21 languages (--language)"),
    Model::new("isaiahbjork/orpheus-3b-0.1-ft-Q4_K_M-GGUF:Q4_K_M", Kind::Tts, 3.3, 2.5, &[TextToSpeech])
        .family("orpheus-3b-0.1-ft")
        .note("with hubertsiuzdak/snac_24khz"),
    Model::new("lex-au/Orpheus-3b-FT-Q8_0.gguf:Q8_0", Kind::Tts, 3.3, 4.1, &[TextToSpeech])
        .family("orpheus-3b-0.1-ft")
        .note("with hubertsiuzdak/snac_24khz"),
    Model::new("unsloth/orpheus-3b-0.1-ft", Kind::Tts, 3.3, 6.7, &[TextToSpeech]).note("with hubertsiuzdak/snac_24khz"),
    Model::new(
        "unsloth/orpheus-3b-0.1-pretrained",
        Kind::Tts,
        3.3,
        6.7,
        &[TextToSpeech, VoiceCloning],
    )
    .note("voice cloning from a reference clip"),
    Model::new("Zyphra/ZONOS3-Mini", Kind::Tts, 0.8, 1.2, &[TextToSpeech, VoiceCloning])
        .fixed(Format::GgufQ4, "GGUF Q4_0 / Q8_0")
        .note("44.1 kHz, 43 languages, 27 voices; cloning from a clip's speaker embedding; on the CPU"),
    Model::new("Zyphra/ZONOS3-Small:Q4_0", Kind::Tts, 61.0, 38.736, ZONOS_SMALL)
        .fixed(Format::GgufQ4, "GGUF Q4_0")
        .moe()
        .active(3.9)
        .note("44.1 kHz speech, voice cloning, sound generation, transcription, translation, captioning and audio chat on CPU. Default for Zyphra/ZONOS3-Small."),
    Model::new("Zyphra/ZONOS3-Small:Q8_0", Kind::Tts, 61.0, 68.306, ZONOS_SMALL)
        .fixed(Format::GgufQ8, "GGUF Q8_0")
        .moe()
        .active(3.9)
        .note("44.1 kHz speech, voice cloning, sound generation, transcription, translation, captioning and audio chat on CPU."),
    Model::new("fishaudio/drama-3", Kind::Tts, 35.9, 41.5, &[TextToSpeech, VoiceCloning])
        .fixed(Format::Q8, "FP8")
        .moe()
        .note("44.1 kHz, up to 16 speakers per text; cloning from a clip and its transcript; on the CPU"),
    Model::new("Edge0/Audio8-TTS-Realistic-Air", Kind::Tts, 0.6, 2.6, &[TextToSpeech, VoiceCloning])
        .note("44.1 kHz, 23 languages; cloning from a clip and its transcript; on the CPU"),
    Model::new("higurashi-ai/Haru-4B", Kind::Tts, 5.3, 10.5, &[AudioInput, SpeechToSpeech, VoiceCloning])
        .note("speech to speech, full duplex at 24 kHz: --audio USER.wav -o REPLY.wav; a research base model; on the CPU"),
    Model::new(
        "stable-diffusion-v1-5/stable-diffusion-v1-5",
        Kind::Image,
        1.1,
        2.0,
        SD15,
    ),
    Model::new(
        "stable-diffusion-v1-5/stable-diffusion-inpainting",
        Kind::Image,
        1.1,
        2.0,
        &[Inpainting, ClipSkip],
    ),
    // Community fine-tunes of SD 1.5, from diffusers conversions (docs/stable-diffusion.md,
    // "Community checkpoints"): the full-precision files, stored as bf16.
    Model::new("Lykon/dreamshaper-8", Kind::Image, 1.1, 4.3, SD15)
        .family("DreamShaper 8")
        .note("SD 1.5 fine-tune, general purpose"),
    Model::new("frankjoshua/lyriel_v16", Kind::Image, 1.1, 4.3, SD15)
        .family("Lyriel")
        .note("SD 1.5 fine-tune (Lyriel v1.6): fantasy, portraits"),
    Model::new("gsdf/Counterfeit-V2.5", Kind::Image, 1.1, 4.3, SD15)
        .family("Counterfeit")
        .note("SD 1.5 anime fine-tune; prompts in danbooru tags"),
    Model::new("digiplay/Koji_v2.1_diffusers", Kind::Image, 1.1, 4.3, SD15)
        .family("Koji")
        .note("SD 1.5 anime fine-tune (Koji v2.1); prompts in danbooru tags"),
    Model::new("timbrooks/instruct-pix2pix", Kind::Image, 1.1, 2.0, &[ImageEdit, ClipSkip]),
    Model::new("vinesmsuic/magicbrush-jul7", Kind::Image, 1.1, 4.3, &[ImageEdit, ClipSkip]),
    Model::new("stabilityai/sd-turbo", Kind::Image, 1.3, 2.6, &[TextToImage, ImageToImage]).note("one step"),
    Model::new("deepseek-ai/JanusFlow-1.3B", Kind::Image, 2.0, 4.4, JANUS).note("384x384"),
    Model::new("deepseek-ai/Janus-Pro-1B", Kind::Image, 2.1, 4.2, JANUS).note("384x384"),
    Model::new("stabilityai/sdxl-turbo", Kind::Image, 3.5, 7.0, &[TextToImage, ImageToImage, Inpainting, SizeConditioning]).note("fp16 files"),
    Model::new(
        "stabilityai/stable-diffusion-xl-base-1.0",
        Kind::Image,
        3.5,
        7.0,
        &[TextToImage, ImageToImage, Inpainting, SizeConditioning],
    )
    .note("fp16 files"),
    // Community fine-tunes and merges of SDXL, from diffusers conversions.
    Model::new("Lykon/dreamshaper-xl-1-0", Kind::Image, 3.5, 13.9, SDXL)
        .family("DreamShaper XL")
        .note("SDXL fine-tune, general purpose"),
    Model::new("Lykon/dreamshaper-xl-v2-turbo", Kind::Image, 3.5, 13.9, SDXL)
        .family("DreamShaper XL")
        .note("few-step SDXL merge: --steps 6 --guidance 2 --sampler euler_a"),
    Model::new("John6666/albedobase-xl-v31large-sdxl", Kind::Image, 3.5, 6.9, SDXL)
        .family("AlbedoBase XL")
        .note("SDXL merge (AlbedoBase XL v3.1-Large), fp16 files"),
    Model::new("alwyabdl/Hassaku_XL_Illustrious_v34", Kind::Image, 3.5, 6.9, SDXL)
        .family("Hassaku XL Illustrious")
        .note("SDXL (Illustrious) anime fine-tune, v3.4, fp16 files; prompts in danbooru tags"),
    Model::new("alwyabdl/WAI_Illustrious_v170", Kind::Image, 3.5, 6.9, SDXL)
        .family("WAI-illustrious-SDXL")
        .note("SDXL (Illustrious) anime fine-tune, v17, adult content, fp16 files; prompts in danbooru tags"),
    Model::new("deepseek-ai/Janus-Pro-7B", Kind::Image, 7.4, 14.8, JANUS).note("384x384"),
    Model::new(
        "v2ray/stable-diffusion-3-medium-diffusers",
        Kind::Image,
        7.2,
        15.3,
        &[TextToImage, ImageToImage],
    )
    .note("with T5-XXL; --no-t5 saves 9.5 GB"),
    Model::new(
        "adamo1139/stable-diffusion-3.5-medium-ungated",
        Kind::Image,
        7.6,
        16.0,
        &[TextToImage, ImageToImage],
    )
    .note("with T5-XXL; --no-t5 saves 9.5 GB"),
    Model::new("city96/FLUX.1-schnell-gguf:Q4_0", Kind::Image, 12.0, 16.6, &[TextToImage])
        .note("Q4_0 transformer + T5 / CLIP / VAE of --base; 4 steps"),
    Model::new(
        "city96/FLUX.1-dev-gguf:Q4_0",
        Kind::Image,
        12.0,
        16.6,
        &[TextToImage, ImageToImage, Inpainting, Control],
    )
    .note("Q4_0 transformer + T5 / CLIP / VAE of --base; LoRAs, Canny / Depth control LoRAs, Redux"),
    Model::new(
        "QuantStack/FLUX.1-Kontext-dev-GGUF:Q4_0",
        Kind::Image,
        17.0,
        16.6,
        &[ImageEdit, TextToImage],
    )
    .note("Q4_0 transformer + T5 / CLIP / VAE of unsloth/FLUX.1-Kontext-dev"),
    Model::new(
        "ByteDance-Seed/BAGEL-7B-MoT",
        Kind::Image,
        14.0,
        29.5,
        &[ImageEdit, TextToImage, ImageInput, Text, Thinking],
    ),
    Model::new(
        "OmniGen2/OmniGen2",
        Kind::Image,
        7.8,
        31.2,
        &[ImageEdit, TextToImage],
    )
    .note("Up to 5 input images. For visual questions, check oxinfer_models for a separate chat alias of the bundled mllm/ (Qwen2.5-VL)."),
    Model::new("unsloth/FLUX.1-Kontext-dev", Kind::Image, 17.0, 33.3, &[ImageEdit, TextToImage]),
    Model::new(
        crate::hunyuan_world::REPO,
        Kind::Image,
        17.2,
        34.2,
        &[TextToImage, ImageToImage, Inpainting],
    )
    .note("360° panoramas with FLUX.1 dev or Fill dev. Size includes the text adapter and dev base. Use `oxinfer world` for GLB or PLY export."),
    Model::new("lodestones/Chroma1-HD", Kind::Image, 13.6, 27.5, &[TextToImage])
        .note("FLUX.1 [schnell] derivative with T5-XXL only; 40 steps, CFG 3 against a negative prompt (two passes per step)"),
    Model::new("silveroxides/Chroma1-HD-GGUF:Q4_0", Kind::Image, 13.6, 15.1, &[TextToImage])
        .fixed(Format::GgufQ4, "GGUF Q4_0 transformer")
        .note("the transformer as GGUF (also Q4_K_M ... Q8_0); T5 / VAE of lodestones/Chroma1-HD"),
    Model::new("black-forest-labs/FLUX.2-klein-4B", Kind::Image, 7.9, 16.0, &[TextToImage, ImageEdit])
        .note("FLUX.2 [klein] with Qwen3-4B, step-distilled: 4 steps, no guidance; editing from one or more reference images"),
    Model::new("kandinskylab/Kandinsky-ImageSR-2.0", Kind::Image, 3.96, 8.1, &[Upscaling]).note(
        "super-resolution x2 / x4 and enhancement at x1 of an input image (--init-image, --scale): one transformer pass \
         per 1024-pixel output tile, no prompt (docs/kandinsky-sr.md)",
    ),
    Model::new("stepfun-ai/Step1X-Edit-v1p1-diffusers", Kind::Image, 20.7, 41.8, EDIT),
    Model::new("stepfun-ai/Step1X-Edit-v1p2", Kind::Image, 20.7, 41.8, &[ImageEdit, Thinking]),
    Model::new(
        "Qwen/Qwen-Image-2512",
        Kind::Image,
        28.3,
        57.9,
        &[TextToImage, ImageToImage, Inpainting, Control],
    )
    .note("ControlNet: InstantX/Qwen-Image-ControlNet-Union"),
    Model::new("Qwen/Qwen-Image-Edit-2511", Kind::Image, 28.3, 57.9, &[ImageEdit, Inpainting]).note("one or more input images"),
    Model::new("Qwen/Qwen-Image-Layered", Kind::Image, 28.3, 57.7, &[LayerDecomposition])
        .note("Separate a single image into RGBA layers with oxinfer_edit_image. Optional caption. Tested on tiny weights."),
    Model::new(crate::qwen_image::omni::REPO, Kind::Image, 16.2, 23.4, &[TextToImage, ImageEdit])
        .fixed(Format::GgufQ4K, "Omni v0.2 Q4_K_M transformer")
        .note("Merged Omni v0.2. Includes the Qwen-Image-2.1 text encoder and RGBA VAE. 35 steps, CFG 5."),
    Model::new(crate::qwen_image::heretic::REPO, Kind::Image, 16.2, 21.8, &[TextToImage, ImageEdit])
        .family("Qwen-Image-2.1")
        .fixed(Format::GgufQ4K, "Heretic GGUF Q4_K_M text encoder")
        .note("Qwen-Image-2.1 with the Heretic Qwen3-VL-8B text encoder and F16 vision projector. Includes the original BF16 transformer and RGBA VAE. Use the bare ID for the full pipeline. :QUANT selects only the encoder."),
    Model::new("Qwen/Qwen-Image-2.1-Turbo", Kind::Image, 16.2, 32.4, &[TextToImage, ImageEdit])
        .note("8 steps; GGUF transformers: abenzerps/Qwen-Image-2.1-Turbo-Quantized"),
    Model::new("Qwen/Qwen-Image-2.1", Kind::Image, 16.2, 33.1, &[TextToImage, ImageEdit]).note("40 steps; RGBA output"),
    Model::new("lodestones/Kromoss", Kind::Image, 13.5, 29.5, &[TextToImage])
        .note("MOSS-Image fine-tune with Qwen3.5-9B (the cached Qwen/Qwen3.5-9B is reused); 50 steps, CFG 3; presets kromoss-dmd2, kromoss-famegrid"),
    Model::new("molbal/Kromoss-GGUF:Q4_K_M", Kind::Image, 13.5, 21.7, &[TextToImage])
        .fixed(Format::GgufQ4K, "GGUF Q4_K_M transformer")
        .note("the transformer as GGUF (also Q6_K, Q8_0); text encoder and VAE from lodestones/Kromoss"),
    Model::new("molbal/Kromoss-GGUF:Q8_CR", Kind::Image, 13.5, 23.5, &[TextToImage])
        .fixed(Format::GgufQ8, "GGUF Q8_CR transformer (ComfyUI ConvRot int8)")
        .note("rotated int8 rows (5.4 GB), the int8 of kromoss_int8_convrot; text encoder and VAE from lodestones/Kromoss"),
    Model::new("molbal/Kromoss-GGUF:Q4_CR_L", Kind::Image, 13.5, 21.9, &[TextToImage])
        .fixed(Format::GgufQ4, "GGUF Q4_CR_L transformer (ComfyUI ConvRot int4 / int8)")
        .note("rotated int4 feed-forward, int8 attention (3.8 GB); text encoder and VAE from lodestones/Kromoss"),
    Model::new("OpenMOSS-Team/MOSS-Image-SFT", Kind::Image, 13.5, 29.5, &[TextToImage])
        .note("the release's instruction-tuned MOSS-Image (Qwen3.5-9B, the cached Qwen/Qwen3.5-9B is reused); 50 steps, CFG 3"),
    Model::new("OpenMOSS-Team/MOSS-Image-Base", Kind::Image, 13.5, 29.5, &[TextToImage])
        .note("the release's base model, Kromoss' starting point; 50 steps, CFG 3"),
    Model::new("MiniMaxAI/MiniMax-H3-Image", Kind::Image, 63.0, 127.2, &[TextToImage])
        .note("with MiniMax-H3's Qwen3-VL text encoder; 2048x2048 and up"),
    Model::new(
        "nvidia/Nemotron-Labs-Image-30B-A3B",
        Kind::Image,
        32.6,
        133.0,
        &[TextToImage],
    )
    .note(NEMO_IMAGE_F32),
    Model::new(
        "wiz0floyd/Nemotron-Labs-Image-30B-A3B-GGUF:Q4_0",
        Kind::Image,
        32.6,
        21.5,
        &[TextToImage],
    )
    .fixed(Format::GgufQ4, "GGUF Q4_0 language model")
    .note(NEMO_IMAGE_GGUF),
    Model::new("MiniMaxAI/MiniMax-H3", Kind::Video, 67.4, 140.1, &[TextToVideo, ImageToVideo, ImageInput])
        .note(
            "transformer/, text_encoder/, vae/ and audio_vae/ of the 498 GB repository; 24 fps, 5 to 15 s with a stereo \
             soundtrack; on the CPU (CUDA: the blocks and the VAE decoder); Comfy-Org/MiniMax-H3's single files, the turbo \
             LoRAs and a GGUF text encoder (with its mmproj for keyframes and references) load too (48 GB, 4 or 8 forwards): \
             docs/video.md",
        ),
    // SulphurAI/Sulphur-3: a fine-tune of MiniMax-H3 as ComfyUI single files; the downloads
    // count the VAEs of Comfy-Org/MiniMax-H3 (5.8 GB) and the Q8_0 GGUF text encoder (34.8 GB).
    Model::new("SulphurAI/Sulphur-3/s3.safetensors", Kind::Video, 53.5, 88.8, &[TextToVideo, ImageToVideo, ImageInput])
        .note(
            "Sulphur-3 (a MiniMax-H3 fine-tune), the release's pruned bf16 file (40.2 GB) with its corrector \
             (--corrector SulphurAI/Sulphur-3/s3_corrector.safetensors, 8.0 GB); --vae / --audio-vae from \
             Comfy-Org/MiniMax-H3, --text-encoder unsloth/Qwen3-VL-32B-Instruct-GGUF (Q8_0); 20 Euler steps (--steps 21), \
             JSON captions; CPU: 448x256, 22 frames in 12 min (33 s a forward, corrector 1.7 s), 62 GB resident: docs/video.md#sulphur-3",
        ),
    Model::new("SulphurAI/Sulphur-3/quantized/s3_w4a8.safetensors", Kind::Video, 53.5, 52.0, &[TextToVideo, ImageToVideo, ImageInput])
        .note(
            "Sulphur-3 in comfy_kitchen's W4A8 (4-bit codebook codes, 11.4 GB; decoded to int8 at load), same parts and \
             settings as s3.safetensors; CPU: 448x256, 22 frames in 11 min (31 s a forward), 34 GB resident: \
             docs/video.md#sulphur-3",
        ),
    Model::new(
        "SulphurAI/Sulphur-3/experimental/Sulphur-3_Ref2VA-hybrid_mid_int8_convrot_keepB0-1-49.safetensors",
        Kind::Video,
        54.1,
        63.9,
        &[TextToVideo, ImageToVideo, ImageInput],
    )
    .family("Sulphur-3 Ref2VA")
    .note(
        "Sulphur-3's experimental Ref2VA transformer (int8 ConvRot blocks 2-48, 22.1 GB): references with --ref, the \
         text encoder's vision tower from mmproj-F16.gguf beside the GGUF (1.2 GB); CPU: one image reference, 448x256, 22 frames, 12 forwards in 7 min (32 s each), 37 GB resident: docs/video.md#sulphur-3",
    ),
    // Turbo backbone only for the parameter count. Include the upload dependencies
    // (H3 VAEs, shard 14, processor, Qwen3-VL GGUF and QuickSRNet) in the download.
    Model::new(crate::joi::REPO, Kind::Video, 20.7, 44.530_433_793, &[ImageToVideo, ImageInput, AudioInput])
        .family("Joi C1-Avatar")
        .fixed(Format::W4A8, "Turbo W4A8")
        .note(
            "Lip-synced video from a portrait, optional speech and motion prompt. Requires Tencent's local NVIDIA service. \
             10.47 GB backbone and decoder, 44.53 GB including upload dependencies. Allow another 50.32 GB for the layer cache. \
             Optional 720p upscaler adds 10.84 GB. MiniMax H3 Community License with territory restrictions. See docs/joi.md.",
        ),
    Model::new(crate::longcat_avatar::AVATAR_REPO, Kind::Video, 22.2, 47.3, &[TextToVideo, ImageToVideo, ImageInput, AudioInput])
        .note(
            "audio-driven avatar video (--audio, --init-image), 25 fps, 93 frames a clip; the int8 transformer, the two LoRAs \
             and Whisper of the repository with umT5 and the VAE of meituan-longcat/LongCat-Video; presets \
             longcat-avatar-int8, longcat-avatar; CUDA or CPU. Video jobs take audio_input, prompt and optional first_frame. See docs/longcat-avatar.md",
        ),
    Model::new("Lightricks/LTX-2.5", Kind::Video, 34.6, 39.7, &[TextToVideo, ImageToVideo, ImageInput, AudioInput, VideoInput])
        .fixed(Format::Q8, "ComfyUI int8 ConvRot transformer and text encoder")
        .note(
            "22B audio-video DiT + Gemma 4 12B text encoder, the distilled two-stage pipeline (8 + 3 forwards) with a 48 kHz \
             stereo soundtrack; image to video, the duration head, the spatial / temporal upsamplers, LoRAs (the distilled \
             LoRA on the dev transformer); fetched from the public mirror comfyicu/LTX-2.5 (the release is gated); the \
             transformer in whole passes on Metal: 768x512, 121 frames (two stages) in 88 s on an M5 Max, \
             22 GB resident; 7.8 s a forward on the CPU at 384x256x25 (docs/ltx.md)",
        ),
    Model::new("Lightricks/LTX-2.3", Kind::Video, 34.6, 71.5, &[TextToVideo, ImageToVideo, ImageInput, AudioInput, VideoInput])
        .fixed(Format::Bf16, "bf16 checkpoint (distilled 1.1) and Gemma 3 12B")
        .note(
            "LTX-2.5's predecessor: 22B audio-video DiT in one bf16 checkpoint (46.1 GB, VAEs included) + the Gemma 3 12B \
             text encoder (Lightricks/gemma-3-12b-it-qat-q4_0-unquantized, 24.4 GB, fetched with it); the distilled two-stage \
             pipeline (8 + 3 Euler forwards) with a 48 kHz stereo soundtrack; image to video, the x2 / x1.5 spatial \
             upsamplers, LoRAs (the distilled LoRA on the dev transformer), the FP8 (Lightricks/LTX-2.3-fp8) and NVFP4 \
             files; 768x512, 121 frames (two stages) in 115 s on an M3 Ultra (the Metal session), 24 min on a GB10's \
             CPU (docs/ltx.md#ltx-23)",
        ),
    Model::new("sand-ai/MAGI-2-preview", Kind::Video, 148.0, 302.0, &[TextToVideo, ImageToVideo, ImageInput])
        .memory(228.0)
        .quantizes(217.4)
        .note(
            "114B / 6B-active MoE audio-video transformer (preview/, 228 GB bf16, 217 GB of it routed experts) + the dense \
             6.7B refiner (refiner/, 13.5 GB, --refine 1920x1088) + Qwen3.5-27B text encoder (54 GB, run first and freed) + \
             TurboVAED, Stable Audio Open's VAE and the Wan2.2 encoder (--image); 10 s clips with sound, 100 guided steps \
             then 5; matches the reference on real layers. --quant picks the experts' format: q4 (default) keeps 72 GB and \
             fits a 96 GB card, q8 133 GB and bf16 228 GB fit no single card (the experts past its memory run on the CPU; \
             not measured). CUDA, q4: 448x256, 2 s, 20 steps in 14-20 min on an RTX PRO 6000, ~38 s a guided step \
             (docs/magi2.md)",
        ),
    Model::new("sand-ai/MAGI-2", Kind::Video, 509.0, 1020.0, &[TextToVideo, ImageToVideo])
        .memory(965.0)
        .quantizes(927.7)
        .note(
            "482B / 27B-active MoE audio-video transformer (965 GB bf16, 928 GB of it routed experts; non-commercial MAGI \
             license) with Qwen/Qwen3.5-27B, sand-ai/MAGI-2-TurboVAED and earlab/EAR_VAE; 16 steps without guidance; layout \
             built from the preview's code, the model card and the weight index: not run with weights (docs/magi2.md). \
             Would keep 298 GB with the experts q4, 561 GB q8, 965 GB bf16: several GPUs' worth",
        ),
    Model::new(crate::magi2::W3A8_REPO, Kind::Video, 509.0, 214.730_047_936, &[TextToVideo])
        .family("MAGI-2")
        .moe()
        .active(27.0)
        .fixed(Format::W3A8, "W3A8")
        .note(
            "Catalog only. Atomic Chat's 41-shard, 3-bit conversion of the full 482B MAGI-2 transformer with stereo audio. \
             The 214.73 GB covers the transformer alone. The text encoder, tokenizer, TurboVAED and EAR VAE are separate. \
             Non-commercial MAGI license. oxinfer cannot run the packed expert banks or the full pipeline (docs/magi2.md).",
        ),
    // Producer (2,981,655,616 floats) and MSVAE (113,575,430 floats), plus tokenizer and configs.
    Model::new(crate::groova::REPO, Kind::Music, 3.095, 12.392_568_434, &[TextToMusic])
        .family("GroovaMusic")
        .fixed(Format::GroovaMusic, "Producer + MSVAE")
        .note("Style prompt and structured lyrics to 48 kHz stereo WAV. Local CUDA research CLI only (`oxinfer music --help`). Requires the upstream runtime. Noncommercial academic research only. Production and hosted generation for others are prohibited."),
    Model::new(crate::gigaam::vad::CDN_ID,Kind::Audio,0.00135,0.005_417_979,&[AudioInput,VoiceActivityDetection])
        .family("GigaAM VAD")
        .fixed(Format::GigaAmVad,"VAD · 40 ms")
        .note("Find speech in audio. Return timestamped regions, probabilities or short 16 kHz WAV clips for transcription."),
    Model::new("htdemucs", Kind::Audio, 0.042, 0.084_141_911, &[AudioInput, SourceSeparation])
        .family("Demucs")
        .fixed(Format::Demucs, "FP16 · 4 stems")
        .memory(0.169)
        .note("Separate drums, bass, other and vocals from a recording into stereo WAV files at 44.1 kHz."),
    Model::new("htdemucs_ft", Kind::Audio, 0.168, 0.336_565_084, &[AudioInput, SourceSeparation])
        .family("Demucs fine-tuned")
        .fixed(Format::Demucs, "FP16 · 4 fine-tuned models")
        .memory(0.674)
        .note("One fine-tuned model per stem for drums, bass, other and vocals. Running all four takes about four times the work of htdemucs."),
    Model::new("htdemucs_6s", Kind::Audio, 0.027, 0.054_996_327, &[AudioInput, SourceSeparation])
        .family("Demucs 6 stems")
        .fixed(Format::Demucs, "FP16 · 6 stems")
        .memory(0.110)
        .note("Also separates guitar and piano alongside drums, bass, other and vocals. The piano stem is experimental."),
    Model::new("inworld/voice-isolator", Kind::Audio, 0.064, 0.49, &[AudioInput, VoiceIsolation]).note(
        "48 kHz voice isolation (oxinfer isolate, /v1/audio/isolations): voice-isolator-v1 offline (64M, 256 MB; 2.4x real \
         time on an M5 Max with Metal), --mode streaming the realtime one (58M, 233 MB; 63 ms latency, about real time \
         in 20 ms pieces on the CPU); f32 like the reference (126-132 dB SNR against it)",
    ),
    // The v1 manifest includes the Qwen3.8-27B backbone and a 1.40 GB FP32 policy.
    Model::new(crate::skycua::REPO, Kind::ComputerUse, 28.1, 56.989_404_492, &[ImageInput, ComputerUse])
        .fixed(Format::SkyCua, "BF16 backbone + FP32 policy")
        .note(
            "Proposes GUI actions from a task and screenshot. Requires the complete Qwen3.8-27B and SkyCUA policy bundle \
             served by the local SkyCUA CUDA runtime (--skycua-port). No desktop control. Apache-2.0. See docs/skycua.md.",
        ),
    Model::new("facebook/sam3", Kind::Segmentation, 0.86, 3.445, &[ImageInput, Segmentation])
        .note("SAM 3 on CPU. A short text phrase selects objects in a still image. Returns per-instance masks, boxes and scores. Requires approved access on Hugging Face. Tested on synthetic weights. No video tracking."),
    Model::new("apple/DepthPro2-S", Kind::Depth, 0.048, 0.19, &[ImageInput, DepthEstimation])
        .note("metric depth at full resolution (oxinfer depth, /v1/images/depth), with apple/DepthPro2-focal; research-only license"),
    Model::new("apple/DepthPro2-B", Kind::Depth, 0.12, 0.48, &[ImageInput, DepthEstimation]).note("with apple/DepthPro2-focal; research-only license"),
    Model::new("apple/DepthPro2-L", Kind::Depth, 0.36, 1.43, &[ImageInput, DepthEstimation]).note("with apple/DepthPro2-focal; research-only license"),
    Model::new("apple/DepthPro2-H", Kind::Depth, 0.9, 3.6, &[ImageInput, DepthEstimation])
        .note("DINOv3 ViT-H+ (SwiGLU), with apple/DepthPro2-focal; research-only license; not run against the reference"),
    Model::new("llamaindex/OCRia-nano-1", Kind::Ocr, 0.0039, 0.014, &[ImageInput, Ocr]).note(
        "OCR (oxinfer ocr, /v1/ocr): LiteParse's line detector, script router and Latin / CJK / right-to-left / world \
         recognizers (ONNX, 3.9M parameters, 14 MB) on oxinfer's own ONNX interpreter, the CPU; 72 ms for a 2000 x 2600 \
         page of 70 lines on an M5 Max, 316 ms on one core",
    ),
];

/// A curated stack: a base model of the catalog with LoRA files at set strengths, a trigger word
/// and the generation settings the authors recommend. `oxinfer --preset ID` (or `--model ID`),
/// the server's model sources and the pipelines' `preset` option take the id.
#[derive(Clone, Copy, Debug, Default)]
#[non_exhaustive]
pub struct Preset {
    pub id: &'static str,
    /// The catalog model it runs on (what `--model` takes).
    pub base: &'static str,
    /// The pipeline that reads [`Preset::load`] and [`Preset::defaults`] (`moss-image`).
    pub pipeline: &'static str,
    /// Load options of that pipeline (`lora` = `org/name/file.safetensors:STRENGTH`, ...).
    pub load: &'static [(&'static str, &'static str)],
    /// Generation defaults (`steps`, `guidance`, `sampler`, `scheduler`, ...); requests override them.
    pub defaults: &'static [(&'static str, &'static str)],
    /// Put at the start of prompts that lack it.
    pub trigger: &'static str,
    /// Downloads on top of the base, in GB.
    pub extra_download_gb: f64,
    /// Where the LoRA files come from and where the settings are documented.
    pub source: &'static str,
    pub note: &'static str,
}

/// The curated presets.
pub const PRESETS: &[Preset] = &[
    Preset {
        id: "kromoss",
        base: "lodestones/Kromoss",
        pipeline: "moss-image",
        load: &[],
        defaults: &[("steps", "50"), ("guidance", "3"), ("uncond_skip_layers", "22")],
        trigger: "",
        extra_download_gb: 0.0,
        source: "https://huggingface.co/lodestones/Kromoss (README: 50 steps, CFG 3, shift 5, negative branch without block 22)",
        note: "the full model, as the release's pipeline",
    },
    Preset {
        id: "kromoss-dmd2",
        base: "lodestones/Kromoss",
        pipeline: "moss-image",
        load: &[("lora", "lodestones/Kromoss/8-steps-dmd2-lora.safetensors:1")],
        defaults: &[("steps", "8"), ("guidance", "1")],
        trigger: "",
        extra_download_gb: 1.2,
        source: "https://huggingface.co/lodestones/Kromoss (8-steps-dmd2-lora: 8 steps, CFG 1, no negative branch)",
        note: "8-step turbo LoRA (DMD2), about 12x faster than 50 steps with CFG",
    },
    Preset {
        id: "kromoss-dmd",
        base: "lodestones/Kromoss",
        pipeline: "moss-image",
        load: &[("lora", "lodestones/Kromoss/8-steps-dmd-lora.safetensors:1")],
        defaults: &[("steps", "8"), ("guidance", "1")],
        trigger: "",
        extra_download_gb: 1.2,
        source: "https://huggingface.co/lodestones/Kromoss (8-steps-dmd-lora: 8 steps, CFG 1)",
        note: "8-step turbo LoRA (data-space DMD)",
    },
    Preset {
        id: "kromoss-famegrid",
        base: "lodestones/Kromoss",
        pipeline: "moss-image",
        load: &[("lora", "Lnypuuuu/txt2image/FameGrid-MOSS-Preview.safetensors:1.4")],
        defaults: &[
            ("steps", "24"),
            ("guidance", "2.5"),
            ("sampler", "er_sde"),
            ("scheduler", "beta57"),
            ("uncond_skip_layers", "none"),
        ],
        trigger: "famegrid",
        extra_download_gb: 0.58,
        source: "FameGrid Moss Image Preview by UltraMuse (civitai.com/models/2088956, version 3478421: trigger famegrid, \
                 ER_SDE + beta57, 24 steps, CFG 2.5, weight 1.5-2; Kromoss bf16 recommended); ungated copy with the same \
                 SHA-256 at huggingface.co/Lnypuuuu/txt2image",
        note: "photographic social-media look (a LyCORIS LoKr, merged at load) at strength 1.4",
    },
    // LongCat-Video-Avatar: the transformer and the two LoRAs are folders of the base repository
    // (`extra_download_gb`: nothing beyond it), with the text encoder and VAE of
    // meituan-longcat/LongCat-Video.
    Preset {
        id: "longcat-avatar-int8",
        base: "meituan-longcat/LongCat-Video-Avatar-1.6",
        pipeline: "longcat-avatar",
        load: &[
            ("transformer", "base_model_int8"),
            ("lora", "loraA/lora.safetensors:1"),
            ("lora", "loraB/lora.safetensors:1"),
        ],
        defaults: &[("steps", "8"), ("guidance", "1"), ("mix_steps", "4"), ("mix_alpha", "1")],
        trigger: "",
        extra_download_gb: 0.0,
        source: "https://huggingface.co/meituan-longcat/LongCat-Video-Avatar-1.6 (Quick Inference: --use_distill --use_int8 \
                 --mix_steps=4 --mix_alpha=1.0: 8 steps without guidance, the DMD LoRA (loraA) for the first four and the \
                 OPSD LoRA (loraB) for the rest)",
        note: "audio-driven avatar video (--audio, --init-image): the int8 transformer (15.9 GB) with the two LoRAs",
    },
    Preset {
        id: "longcat-avatar",
        base: "meituan-longcat/LongCat-Video-Avatar-1.6",
        pipeline: "longcat-avatar",
        load: &[
            ("transformer", "base_model"),
            ("lora", "loraA/lora.safetensors:1"),
            ("lora", "loraB/lora.safetensors:1"),
        ],
        defaults: &[("steps", "8"), ("guidance", "1"), ("mix_steps", "4"), ("mix_alpha", "1")],
        trigger: "",
        extra_download_gb: 0.0,
        source: "https://huggingface.co/meituan-longcat/LongCat-Video-Avatar-1.6 (Quick Inference: --use_distill \
                 --mix_steps=4 --mix_alpha=1.0)",
        note: "audio-driven avatar video (--audio, --init-image): the bf16 transformer (31.7 GB) with the two LoRAs",
    },
];

/// The preset of that id.
pub fn preset(id: &str) -> Option<&'static Preset> {
    PRESETS.iter().find(|p| p.id == id)
}

/// The presets as JSON (`oxinfer --presets --format json`).
pub fn presets_json() -> serde_json::Value {
    serde_json::Value::Array(
        PRESETS
            .iter()
            .map(|p| {
                serde_json::json!({
                    "id": p.id,
                    "base": p.base,
                    "pipeline": p.pipeline,
                    "load": p.load.iter().map(|(k, v)| serde_json::json!([k, v])).collect::<Vec<_>>(),
                    "defaults": p.defaults.iter().map(|(k, v)| (k.to_string(), serde_json::json!(v))).collect::<serde_json::Map<_, _>>(),
                    "trigger": p.trigger,
                    "extra_download_gb": p.extra_download_gb,
                    "source": p.source,
                    "note": p.note,
                })
            })
            .collect(),
    )
}

/// Fixed CPU cost per layer and decoded token, in milliseconds, on top of streaming the weights.
///
/// This and [`CPU_FIT`] are fitted on two machines (docs/cluster.md, "The CPU estimates"): a
/// DGX Spark's Grace CPU (20 cores; [`calibrate`]: bf16 130, q8 137, q4 149, GGUF Q8_0 133,
/// Q4_K 140 GB/s) and a Threadripper 9970X (64 threads; bf16 75, q8 80, q4 96, GGUF Q8_0 80,
/// Q4_K 89 GB/s, while other jobs ran on it), 512 greedy tokens of Qwen3.5-0.8B and 9B (bf16,
/// q8, q4), Qwen3.5-4B bf16 and Llama 3.2 1B GGUF Q4_K_M / Q8_0. Each pair of a small and a
/// large model of one format gives a layer cost between 0.09 and 0.2 ms on both machines (the
/// earlier fit's 0.35 ms, on the second machine alone, put Qwen3.5-9B bf16 17% above the
/// Spark's 7.6 tokens/s and Llama GGUF 30% and 33% under its 79 and 116). Every one of the 17
/// runs is now within 18% of what was measured (the earlier fit: -51% to +33%).
pub const CPU_LAYER_MS: f64 = 0.15;
/// The same for a mixture-of-experts layer (router, top-k, one small matmul group per expert):
/// fitted on Gemma 4 26B-A4B 4-bit alone, with the earlier dense fit (not measured again).
pub const CPU_MOE_LAYER_MS: f64 = 1.1;
/// The rate a format's kernel reaches inside a model, over the rate [`calibrate`] measures on
/// its synthetic matrix, per [`Format::ALL`] entry (the fit above; GGUF Q4_0 and Q2_K were not
/// measured on a model and take the other GGUF formats' factor).
pub const CPU_FIT: [f64; 7] = [0.94, 0.92, 0.8, 0.86, 0.86, 0.86, 0.86];

/// The speed of GPU decoding as measured on one device of a backend.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct GpuRef {
    pub kind: GpuKind,
    /// The device measured (matched against the detected device's name).
    pub device: &'static str,
    /// Milliseconds per layer and token.
    pub layer_ms: f64,
    /// GB/s per [`Format::ALL`] entry; 0 where the backend's decode plans do not take the format
    /// (decoding then runs on the CPU).
    pub rates: [f64; 7],
    /// Whether mixture-of-experts models decode faster on it than on the CPU.
    pub moe: bool,
}

/// - CUDA: an RTX 5080. bf16 and the layers' cost from 512 greedy tokens of Qwen3.5-0.8B and
///   4B (`--no-draft`) on it, on an RTX PRO 6000 and on a DGX Spark, each brought to the 5080
///   by the bandwidth its member measured (docs/cluster.md, "The GPU estimates"): the three
///   give 0.038 to 0.041 ms a layer and 743 to 836 GB/s. GGUF Q4_K from Llama 3.2 1B Q4_K_M on
///   the three and Qwen3-8B Q4_K_M on the 5080 and the RTX PRO 6000 (762 to 1008 GB/s); Q8_0
///   and the other GGUF types were not measured and take Q4_K's figure. q8 and q4 are the
///   first fit's (Qwen3.5-9B on the 5080, 200 tokens), not measured again.
/// - Metal: the M3 Ultra of a Mac Studio (its member measured 784 GB/s), 512 greedy tokens of
///   Qwen3.5-0.8B and 9B bf16 (`--no-draft`; 4B checks it, 2% off), Llama 3.2 1B Q4_K_M and
///   Qwen3-8B Q4_K_M (567 and 609 GB/s for Q4_K). q8, q4 and the other GGUF types were not
///   measured there: q8 and q4 take bf16's figure, the GGUF ones Q4_K's. (The reference was an
///   M5 Max's figures from an earlier build, 400 GB/s for every format and 0.03 ms a layer:
///   25% to 29% under what the M3 Ultra did with Qwen3.5-4B and 9B, scaled by the bandwidths.
///   The M3 Ultra's figures brought to an M5 Max (614 of 819 GB/s) are 22% and 25% under its
///   478 and 347 tokens/s of Llama 3.2 1B Q4_K_M and Q8_0 in docs/performance.md, 3% over its
///   351 of Qwen3.5-0.8B q8.)
/// - Vulkan can decode dense models. There is no calibrated cross-device speed fit
///   for its shaders yet, so estimates still use the CPU rates.
pub const GPU_REFS: &[GpuRef] = &[
    GpuRef {
        kind: GpuKind::Cuda,
        device: "RTX 5080",
        layer_ms: 0.04,
        rates: [820.0, 740.0, 540.0, 850.0, 850.0, 850.0, 850.0],
        moe: true,
    },
    GpuRef {
        kind: GpuKind::Metal,
        device: "M3 Ultra",
        layer_ms: 0.055,
        rates: [780.0, 780.0, 780.0, 590.0, 590.0, 590.0, 590.0],
        moe: true,
    },
];

/// The memory bandwidth of GPUs, GB/s, as their makers publish it (not measured here): a decoded
/// token reads every weight once, so a device's decode rate is its reference's
/// ([`GPU_REFS`]) scaled by its bandwidth over the reference's ([`gpu_scale`]). A name matches
/// when it holds the entry's words as a whole (`L4` is not `L40S`), the longest entry first.
/// A unified-memory device is listed with its system memory's bandwidth.
///
/// The M5 Pro and M5 Max figures are the base M5's 153 GB/s doubled and quadrupled, as for
/// the M4 and M3 lines: not checked against Apple's specification.
pub const GPU_BANDWIDTH: &[(&str, f64)] = &[
    // NVIDIA data centre.
    ("GB300", 8000.0),
    ("GB200", 8000.0),
    ("B300", 8000.0),
    ("B200", 8000.0),
    ("B100", 8000.0),
    ("GH200", 4000.0),
    ("H200", 4800.0),
    ("H100 NVL", 3900.0),
    ("H100 PCIe", 2000.0),
    ("H100", 3350.0),
    ("H800", 3350.0),
    ("A100", 1935.0),
    ("A800", 1935.0),
    ("L40S", 864.0),
    ("L40", 864.0),
    ("L20", 864.0),
    ("L4", 300.0),
    ("A40", 696.0),
    ("A30", 933.0),
    ("A10", 600.0),
    ("A10G", 600.0),
    ("T4", 320.0),
    ("V100", 900.0),
    // NVIDIA workstation.
    ("RTX PRO 6000", 1792.0),
    ("RTX PRO 5000", 1344.0),
    ("RTX PRO 4500", 896.0),
    ("RTX PRO 4000", 672.0),
    ("RTX 6000 Ada", 960.0),
    ("RTX 5000 Ada", 576.0),
    ("RTX 4500 Ada", 432.0),
    ("RTX 4000 Ada", 360.0),
    ("RTX A6000", 768.0),
    ("RTX A5000", 768.0),
    ("RTX A4500", 640.0),
    ("RTX A4000", 448.0),
    ("Quadro RTX 8000", 672.0),
    ("Quadro RTX 6000", 672.0),
    // NVIDIA GeForce.
    ("RTX 5090", 1792.0),
    ("RTX 5080", 960.0),
    ("RTX 5070 Ti", 896.0),
    ("RTX 5070", 672.0),
    ("RTX 5060 Ti", 448.0),
    ("RTX 5060", 448.0),
    ("RTX 4090", 1008.0),
    ("RTX 4080 SUPER", 736.0),
    ("RTX 4080", 717.0),
    ("RTX 4070 Ti SUPER", 672.0),
    ("RTX 4070 Ti", 504.0),
    ("RTX 4070 SUPER", 504.0),
    ("RTX 4070", 504.0),
    ("RTX 4060 Ti", 288.0),
    ("RTX 4060", 272.0),
    ("RTX 3090 Ti", 1008.0),
    ("RTX 3090", 936.0),
    ("RTX 3080 Ti", 912.0),
    ("RTX 3080", 760.0),
    ("RTX 3070", 448.0),
    ("RTX 3060", 360.0),
    // NVIDIA unified memory.
    ("GB10", 273.0),
    ("Thor", 273.0),
    ("AGX Orin", 205.0),
    // Apple silicon.
    ("M1", 68.0),
    ("M1 Pro", 200.0),
    ("M1 Max", 400.0),
    ("M1 Ultra", 800.0),
    ("M2", 100.0),
    ("M2 Pro", 200.0),
    ("M2 Max", 400.0),
    ("M2 Ultra", 800.0),
    ("M3", 100.0),
    ("M3 Pro", 150.0),
    ("M3 Max", 400.0),
    ("M3 Ultra", 819.0),
    ("M4", 120.0),
    ("M4 Pro", 273.0),
    ("M4 Max", 546.0),
    ("M5", 153.0),
    ("M5 Pro", 307.0),
    ("M5 Max", 614.0),
];

/// Whether `name` holds `word` as whole words (case aside): `NVIDIA L40S` holds `L40S`, not `L4`.
fn holds_words(name: &str, word: &str) -> bool {
    let (name, word) = (name.to_ascii_uppercase(), word.to_ascii_uppercase());
    let b = name.as_bytes();
    let alnum = |i: usize| b.get(i).is_some_and(u8::is_ascii_alphanumeric);
    name.match_indices(&word)
        .any(|(i, _)| (i == 0 || !alnum(i - 1)) && !alnum(i + word.len()))
}

/// The published memory bandwidth of the GPU named `name`, GB/s ([`GPU_BANDWIDTH`]).
pub fn gpu_bandwidth(name: &str) -> Option<f64> {
    GPU_BANDWIDTH
        .iter()
        .filter(|(w, _)| holds_words(name, w))
        .max_by_key(|(w, _)| w.len())
        .map(|(_, b)| *b)
}

/// How a device's decode rates compare with its backend's reference ([`GPU_REFS`]): their
/// bandwidths' ratio, from `gbps` (what the device's member says of it, a measured figure
/// first) or [`GPU_BANDWIDTH`]. None: neither is known, and the reference's rates stand as they
/// are (the estimate is then the reference's, for a device that may be far from it).
pub fn gpu_scale(kind: GpuKind, name: &str, gbps: Option<f64>) -> Option<f64> {
    let r = GPU_REFS.iter().find(|r| r.kind == kind)?;
    let reference = gpu_bandwidth(r.device)?;
    let own = gbps.filter(|g| g.is_finite() && *g > 0.0).or_else(|| gpu_bandwidth(name))?;
    Some(own / reference)
}

/// [`gpu_scale`] with what it rests on: 1 and [`Basis::Reference`] on the reference device
/// itself, the bandwidths' ratio and [`Basis::Bandwidth`] on another known one, 1 and
/// [`Basis::OtherDevice`] on a device whose bandwidth nothing says.
pub fn gpu_basis(kind: GpuKind, name: &str, gbps: Option<f64>) -> (f64, Basis) {
    let Some(r) = GPU_REFS.iter().find(|r| r.kind == kind) else {
        return (1.0, Basis::OtherDevice);
    };
    // (The reference device itself: its rates, whatever bandwidth its member says.)
    if holds_words(name, r.device) {
        return (1.0, Basis::Reference);
    }
    match gpu_scale(kind, name, gbps) {
        Some(x) => (x, Basis::Bandwidth),
        None => (1.0, Basis::OtherDevice),
    }
}

/// What [`crate::gpu::Backend::measure_bandwidth`] reaches of a device's published bandwidth
/// ([`GPU_BANDWIDTH`]), by backend: a measured figure is divided by this before it is compared
/// with the reference device's published one, so that a measured device and one known by its
/// name alone are on one scale. CUDA: the RTX 5080 (the reference device) measured 818 GB/s of
/// its 960 (an RTX PRO 6000: 1468 of 1792, 0.82; a DGX Spark's GB10, unified memory: 226 to
/// 227 of its 273, 0.83, which this share puts at 266, 3% under its table's). Metal: the M3
/// Ultra of a Mac Studio measured 793 to 794 GB/s of its 819 (five runs of `membench
/// gpu-bandwidth`, the median 793.4: 0.969), the reference device itself.
pub const GPU_MEASURED_SHARE: &[(GpuKind, f64)] = &[(GpuKind::Cuda, 0.852), (GpuKind::Metal, 0.969)];

/// [`gpu_basis`] for a device as its member describes it: a bandwidth it measured
/// ([`GpuDevice::measured`]) is brought to a published figure ([`GPU_MEASURED_SHARE`]) and the
/// basis is [`Basis::Measured`]; the reference device itself stays [`Basis::Reference`].
pub fn gpu_basis_on(g: &GpuDevice) -> (f64, Basis) {
    let share = GPU_MEASURED_SHARE.iter().find(|(k, _)| *k == g.kind).map(|(_, x)| *x);
    let is_ref = GPU_REFS.iter().any(|r| r.kind == g.kind && holds_words(g.name, r.device));
    match (g.measured, g.gbps.filter(|x| x.is_finite() && *x > 0.0), share) {
        (true, Some(m), Some(share)) if !is_ref => match gpu_scale(g.kind, "", Some(m / share)) {
            Some(x) => (x, Basis::Measured),
            None => gpu_basis(g.kind, g.name, None),
        },
        // (A measured figure the backend has no share for: the name's, as before.)
        (true, ..) => gpu_basis(g.kind, g.name, None),
        _ => gpu_basis(g.kind, g.name, g.gbps),
    }
}

/// Weights over this fraction of the memory are streamed from storage (the engine's rule,
/// [`crate::stream::DeviceMemory::too_big`]).
const RAM_FRACTION: f64 = 0.6;
/// GPU decoding keeps the weights on the device: they must fit in this fraction of its memory
/// with [`GPU_HEADROOM_GB`] to spare (activations, the KV cache, the desktop).
const GPU_FRACTION: f64 = 0.92;
const GPU_HEADROOM_GB: f64 = 1.0;

/// Whether the device keeps its own copy of the weights in the memory it shares with the CPU: a
/// CUDA device with unified memory (DGX Spark, Jetson), where `cuMemAlloc` takes system memory
/// beside the host's copy (Qwen3.5-0.8B bf16 on a Spark: 1.76 GB resident and 1.67 GB on the
/// device). Vulkan also copies weights into its own buffers. Metal wraps the host's pages.
fn copies_in_shared_memory(kind: GpuKind, unified: bool) -> bool {
    unified && matches!(kind, GpuKind::Cuda | GpuKind::Vulkan)
}

/// Whether `memory_gb` of weights fit a device with `mem` GB for a decode plan: its own memory
/// with the headroom, and twice the weights where the device's copy shares the host's memory.
fn fits_device(kind: GpuKind, unified: bool, mem: f64, memory_gb: f64) -> bool {
    let copies = if copies_in_shared_memory(kind, unified) { 2.0 } else { 1.0 };
    copies * memory_gb + GPU_HEADROOM_GB <= GPU_FRACTION * mem
}
/// What an app keeps for itself where the OS limits apps ([`crate::stream::DeviceMemory::APP_RESERVE`]).
const APP_RESERVE_GB: f64 = 1.073741824;

/// The GPU the estimates are for.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Gpu {
    pub kind: GpuKind,
    pub name: String,
    pub memory_gb: Option<f64>,
    pub unified: bool,
}

/// What was detected (or is assumed, for a what-if).
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Hardware {
    pub summary: String,
    pub cores: usize,
    pub ram_gb: Option<f64>,
    pub ram_available_gb: Option<f64>,
    /// What an app may still allocate where the OS limits apps (iOS: `os_proc_available_memory`,
    /// raised by the increased-memory-limit entitlement); None elsewhere. The weights must then
    /// fit in it less 1 GB (the engine's rule, [`crate::stream::DeviceMemory::budget`]).
    pub app_memory_gb: Option<f64>,
    pub gpu: Option<Gpu>,
    /// Where repo ids are downloaded, and the space left there.
    pub cache_dir: PathBuf,
    pub disk_free_gb: Option<f64>,
    /// CPU streaming rate per [`Format::ALL`] entry, GB/s ([`calibrate`]).
    pub cpu_rates: [f64; 7],
    /// Core ML loads (Apple Silicon): models converted for the Neural Engine run.
    pub neural_engine: bool,
    /// Every accelerator found, one line each ([`accelerators`]).
    pub accelerators: Vec<Accelerator>,
}

/// `$OXINFER_CACHE`, else `~/.cache/oxinfer/hub` (as `crate::hf::cache_root`, without the
/// `hf` feature).
pub fn default_cache_dir() -> PathBuf {
    if let Ok(p) = std::env::var("OXINFER_CACHE") {
        return PathBuf::from(p);
    }
    let home = PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| ".".to_string()));
    if cfg!(target_os = "ios") {
        return home.join("Library").join("Application Support").join("oxinfer").join("hub");
    }
    home.join(".cache").join("oxinfer").join("hub")
}

/// Times the single-token kernel of every format on a random matrix of 268M weights (67M on
/// a machine with less than 8 GB), larger than the caches so that memory feeds the kernel as it
/// does in a model: about 0.1 s per format, the best run counts, with the current thread pool.
/// GB of weights streamed per second; the whole takes 2 to 3 seconds and up to 0.9 GB.
pub fn calibrate() -> [f64; 7] {
    use crate::clock::Instant;
    const N: usize = 8192;
    let small = crate::platform::total_memory().is_some_and(|m| m < 8 << 30);
    let rows: usize = if small { N } else { 4 * N };
    let w: Vec<u16> = (0..rows * N)
        .map(|i| ((((i as u32).wrapping_mul(2654435761) >> 8) as f32 / (1u32 << 24) as f32 - 0.5).to_bits() >> 16) as u16)
        .collect();
    let x: Vec<f32> = (0..N).map(|i| ((i * 7919) % 1000) as f32 / 500.0 - 1.0).collect();
    let mut y = vec![0f32; rows];
    let mut time = |bytes: usize, run: &mut dyn FnMut(&mut [f32])| -> f64 {
        let (mut best, start) = (f64::MAX, Instant::now());
        let mut reps = 0;
        while reps < 3 || (start.elapsed().as_secs_f64() < 0.1 && reps < 200) {
            let t = Instant::now();
            run(&mut y);
            best = best.min(t.elapsed().as_secs_f64());
            reps += 1;
        }
        std::hint::black_box(&y);
        bytes as f64 / best.max(1e-9) / 1e9
    };
    let mut rates = [0f64; 7];
    rates[Format::Bf16.index()] = time(w.len() * 2, &mut |y| crate::kernels::matmul(&w, rows, N, &x, 1, y));
    {
        let q8 = crate::quant::quantize_bf16(&w, rows, N);
        rates[Format::Q8.index()] = time(q8.bytes(), &mut |y| crate::kernels::matmul_quant_multi(&mut [(&q8, y)], &x, 1));
    }
    {
        let q4 = crate::quant::quantize_q4(&w, rows, N);
        rates[Format::Q4.index()] = time(q4.bytes(), &mut |y| crate::kernels::matmul_quant_multi(&mut [(&q4, y)], &x, 1));
    }
    drop(w);
    for f in Format::ALL {
        let Some(name) = f.ggml() else { continue };
        let Some(kind) = crate::ggml::GgmlType::ALL.into_iter().find(|t| t.name() == name) else {
            continue;
        };
        let raw = crate::ggml::random_blocks(kind, rows * N / kind.block_size(), &mut 1);
        let Ok(m) = crate::ggml::GgufMatrix::from_bytes(kind, &raw, rows, N) else {
            continue;
        };
        drop(raw);
        rates[f.index()] = time(m.bytes(), &mut |y| crate::kernels::matmul_quant_multi(&mut [(&m, y)], &x, 1));
    }
    rates
}

impl Hardware {
    /// Detects this machine and times its CPU kernels ([`calibrate`]). `device` restricts the
    /// estimates as `--device` restricts a run (`cpu`: no GPU; a backend by name: that one).
    pub fn detect(device: DevicePref, cache_dir: Option<&Path>) -> Self {
        let plat = crate::platform::detect();
        let mut hw = Self::from_platform(&plat, device, cache_dir);
        hw.cpu_rates = calibrate();
        hw
    }

    /// The same without timing anything (`cpu_rates` all zero: set them, or no CPU speed is
    /// estimated).
    pub fn from_platform(plat: &Platform, device: DevicePref, cache_dir: Option<&Path>) -> Self {
        let gpu = match device {
            DevicePref::Cpu => None,
            DevicePref::Auto => plat.auto_order().next(),
            DevicePref::Gpu(_) => plat.pick(device),
        }
        .map(|g| Gpu {
            kind: g.kind,
            name: g.name.clone(),
            memory_gb: g.memory_bytes.map(|b| b as f64 / 1e9),
            unified: g.unified_memory,
        });
        let cache_dir = cache_dir.map(Path::to_path_buf).unwrap_or_else(default_cache_dir);
        let accelerators = accelerators(plat, device);
        Hardware {
            neural_engine: accelerators.iter().any(|a| a.backend == "neural-engine" && a.available),
            accelerators,
            summary: plat.summary(),
            cores: plat.cpu.cores,
            ram_gb: plat.cpu.memory_bytes.map(|b| b as f64 / 1e9),
            ram_available_gb: crate::platform::available_memory().map(|b| b as f64 / 1e9),
            app_memory_gb: crate::platform::process_available_memory().map(|b| b as f64 / 1e9),
            gpu,
            disk_free_gb: crate::platform::free_disk(&cache_dir).map(|b| b as f64 / 1e9),
            cache_dir,
            cpu_rates: [0.0; 7],
        }
    }

    /// The weights that stay in memory, GB: 60% of the RAM, and where the OS limits apps, at most
    /// what the app may use less 1 GB (as [`crate::stream::DeviceMemory::budget`]).
    pub fn memory_budget_gb(&self) -> Option<f64> {
        let ram = self.ram_gb.map(|r| RAM_FRACTION * r);
        match self.app_memory_gb.map(|a| (a - APP_RESERVE_GB).max(1.0)) {
            Some(a) => Some(ram.map_or(a, |r| r.min(a))),
            None => ram,
        }
    }

    fn gpu_ref(&self) -> Option<(&'static GpuRef, bool)> {
        let g = self.gpu.as_ref()?;
        let r = GPU_REFS.iter().find(|r| r.kind == g.kind)?;
        Some((r, g.name.contains(r.device)))
    }

    /// The GPU's rates over its reference's, and what that rests on ([`gpu_scale`]).
    fn gpu_rate_scale(&self) -> (f64, Basis) {
        match self.gpu.as_ref() {
            Some(g) => gpu_basis(g.kind, &g.name, None),
            None => (1.0, Basis::OtherDevice),
        }
    }
}

/// Where a variant decodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Runs {
    /// Whole decode steps on the GPU.
    Gpu,
    /// In memory, decoding on the CPU.
    Cpu,
    /// Larger than 60% of the memory: weights read from storage as they are needed.
    Streamed,
    /// Outside the memory budget and the loader cannot stream this format.
    OverBudget,
    /// Fits in memory; where it computes is not looked at (the kinds without a speed estimate:
    /// they use the GPU backend for their matmuls when there is one).
    InMemory,
    /// Listed for reference, no execution path in this build.
    CatalogOnly,
}

impl Runs {
    pub fn as_str(self) -> &'static str {
        match self {
            Runs::Gpu => "gpu",
            Runs::Cpu => "cpu",
            Runs::Streamed => "streamed",
            Runs::OverBudget => "over-budget",
            Runs::InMemory => "memory",
            Runs::CatalogOnly => "catalog-only",
        }
    }
}

/// What a speed estimate rests on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Basis {
    /// CPU kernels timed on this machine.
    Calibrated,
    /// GPU rates measured on this very device model.
    Reference,
    /// GPU rates measured on another device of the backend (named in [`GpuRef::device`]).
    OtherDevice,
    /// GPU rates measured on another device of the backend, scaled by the two devices' memory
    /// bandwidths ([`gpu_scale`]).
    Bandwidth,
    /// The same, with this device's bandwidth as its machine measured it
    /// ([`crate::gpu::Backend::measure_bandwidth`]) rather than as published.
    Measured,
}

impl Basis {
    pub fn as_str(self) -> &'static str {
        match self {
            Basis::Calibrated => "cpu-calibration",
            Basis::Reference => "gpu-reference",
            Basis::OtherDevice => "gpu-reference-other-device",
            Basis::Bandwidth => "gpu-reference-scaled",
            Basis::Measured => "gpu-reference-measured",
        }
    }
}

/// One way to run a model on the hardware.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Variant {
    /// `bf16`, `--quant q8`, `GGUF Q4_K_M`, ...
    pub label: String,
    pub format: Format,
    /// Extra command-line arguments after `--model REPO` (`--quant q8`).
    pub args: &'static str,
    /// Bytes in memory while it runs.
    pub memory_gb: f64,
    pub token_gb: f64,
    pub runs: Runs,
    /// Estimated decoding speed; None where it is not estimated (streamed models, the kinds
    /// other than chat, a CPU that was not calibrated).
    pub tok_s: Option<f64>,
    pub basis: Option<Basis>,
    /// The one to pick: the most precise variant decoding in memory at 10 tokens/s or more,
    /// else the fastest in memory, else the smallest.
    pub recommended: bool,
    /// Which accelerator the engine uses for it here ([`Accel`]).
    pub accel: Accel,
}

/// A catalog entry on the hardware.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Row {
    pub model: &'static Model,
    /// Already in the cache directory.
    pub on_disk: bool,
    /// Exact size of the selected cached GGUF weights or named file.
    /// Repository totals can include other variants and sidecars.
    pub checkpoint_bytes: Option<u64>,
    /// Not on disk and more to download than there is free space.
    pub disk_short_gb: Option<f64>,
    pub variants: Vec<Variant>,
}

fn variants_of(m: &Model) -> Vec<(String, Format, &'static str, f64, f64)> {
    // (label, format, args, memory, bytes per token)
    match m.source {
        Source::Fixed(f, label) => {
            let memory = if m.memory_gb > 0.0 { m.memory_gb } else { m.download_gb };
            vec![(label.to_string(), f, "", memory, m.token_gb)]
        }
        // `--quant` quantizes part of the weights (MAGI-2's routed experts, q4 unless told).
        Source::Safetensors if m.quant_gb > 0.0 => {
            let full = if m.memory_gb > 0.0 { m.memory_gb } else { m.download_gb };
            let at = |r: f64| full - m.quant_gb + m.quant_gb * r;
            vec![
                ("bf16".to_string(), Format::Bf16, "--quant bf16", full, 0.0),
                ("--quant q8".to_string(), Format::Q8, "--quant q8", at(Q8_OF_BF16), 0.0),
                ("--quant q4 (default)".to_string(), Format::Q4, "", at(Q4_OF_BF16), 0.0),
            ]
        }
        // Mixture of experts: every expert is quantized, so the whole checkpoint shrinks even
        // where the bytes per token (and so the speed) are not known.
        Source::Safetensors if m.token_gb == 0.0 && m.moe && m.kind == Kind::Chat => vec![
            ("bf16".to_string(), Format::Bf16, "", m.download_gb, 0.0),
            ("--quant q8".to_string(), Format::Q8, "--quant q8", m.download_gb * Q8_OF_BF16, 0.0),
            ("--quant q4".to_string(), Format::Q4, "--quant q4", m.download_gb * Q4_OF_BF16, 0.0),
        ],
        Source::Safetensors if m.token_gb == 0.0 => vec![("as stored".to_string(), Format::Bf16, "", m.download_gb, 0.0)],
        Source::Safetensors => {
            // Dense models: what is not read per token (embedding tables, vision and audio towers)
            // is counted as stored. Mixture of experts: the experts a token does not route to
            // are quantized like the others, so the whole checkpoint shrinks.
            let full = if m.memory_gb > 0.0 { m.memory_gb } else { m.download_gb };
            let memory = |ratio: f64| {
                if m.moe {
                    full * ratio
                } else {
                    (full - m.token_gb).max(0.0) + m.token_gb * ratio
                }
            };
            vec![
                ("bf16".to_string(), Format::Bf16, "", full, m.token_gb),
                (
                    "--quant q8".to_string(),
                    Format::Q8,
                    "--quant q8",
                    memory(Q8_OF_BF16),
                    m.token_gb * Q8_OF_BF16,
                ),
                (
                    "--quant q4".to_string(),
                    Format::Q4,
                    "--quant q4",
                    memory(Q4_OF_BF16),
                    if m.q4_token_gb > 0.0 {
                        m.q4_token_gb
                    } else {
                        m.token_gb * Q4_OF_BF16
                    },
                ),
            ]
        }
    }
}

/// Tokens per second of a decode streaming `token_gb` at `rate` GB/s over `layers` layers.
fn speed(token_gb: f64, rate: f64, layers: u16, layer_ms: f64) -> Option<f64> {
    (rate > 0.0 && token_gb > 0.0).then_some(1.0 / (token_gb / rate + layers as f64 * layer_ms / 1e3))
}

/// The repo folder of the cache (`org--name`), for a `repo` or `repo:FILE` spec.
fn cache_folder(repo: &str) -> String {
    if repo == crate::gigaam::vad::CDN_ID {
        return "gigaam--vad".into();
    }
    if crate::demucs::is_model_name(repo) {
        return crate::demucs::CACHE_FOLDER.into();
    }
    // `org/name`, `org/name:QUANT` or a file of a repository, `org/name/path/file.safetensors`.
    let r = crate::ltx::fetch_repo(repo.split(':').next().unwrap_or(repo));
    r.splitn(3, '/').take(2).collect::<Vec<_>>().join("--")
}

impl Row {
    #[cfg(test)]
    fn new(m: &'static Model, hw: &Hardware) -> Row {
        Self::with_files(m, hw, &mut crate::model_cache::QuantFiles::default())
    }

    fn with_files(m: &'static Model, hw: &Hardware, files: &mut crate::model_cache::QuantFiles) -> Row {
        let dir = hw.cache_dir.join(cache_folder(m.repo));
        let mut checkpoint_bytes = None;
        let on_disk = if m.repo == crate::gigaam::vad::CDN_ID {
            checkpoint_bytes = crate::gigaam::config::cdn_ready(&dir, "vad").then_some(crate::gigaam::vad::CDN_BYTES);
            checkpoint_bytes.is_some()
        } else if m.can(Cap::SourceSeparation) {
            checkpoint_bytes = crate::demucs::cached_bytes(&dir, m.repo);
            checkpoint_bytes.is_some()
        } else if m.repo == crate::groova::REPO {
            crate::groova::complete(&dir)
        } else if matches!(m.repo, crate::neutrino::REPO | crate::joi::REPO | crate::skycua::REPO) || !dir.is_dir() {
            false
        } else if m.repo == crate::longcat_avatar::AVATAR_REPO {
            crate::longcat_avatar::cached(m.repo, None, true, Some(&hw.cache_dir)).is_some()
        } else if let Some(ready) = crate::ajax::ready(m.repo, &dir) {
            ready
        } else if let Some(pipeline) = crate::model_cache::bundle(m.repo) {
            pipeline.ready(&dir)
        } else if let Some((repo, quant)) = m.repo.split_once(':') {
            checkpoint_bytes = files.find(repo, quant, Some(&hw.cache_dir)).map(|(_, bytes)| bytes);
            checkpoint_bytes.is_some()
        } else if let Some((_, file)) = crate::model_cache::file_spec(m.repo) {
            checkpoint_bytes = dir.join(file).metadata().ok().filter(|m| m.is_file()).map(|m| m.len());
            checkpoint_bytes.is_some()
        } else {
            !crate::model_cache::mixed_repo(m.repo) || crate::model_cache::has_base(&dir)
        };
        let disk_short_gb = match hw.disk_free_gb {
            Some(free) if !on_disk && m.download_gb > free => Some(m.download_gb - free),
            _ => None,
        };
        let mut variants: Vec<Variant> = variants_of(m)
            .into_iter()
            .map(|(label, format, args, memory_gb, token_gb)| {
                let (memory_gb, token_gb) = hw
                    .gpu
                    .as_ref()
                    .filter(|g| g.kind == GpuKind::Metal)
                    .and_then(|g| crate::ajax::packed_cost(m.repo, Some(&g.name)))
                    .unwrap_or((memory_gb, token_gb));
                let in_ram = hw.memory_budget_gb().is_none_or(|b| memory_gb <= b);
                let audio_checkpoint = matches!(format, Format::Demucs | Format::GigaAmVad);
                let needs_ram = (m.repo == crate::glimmer::ora::REPO || audio_checkpoint) && !in_ram;
                if audio_checkpoint && in_ram {
                    return Variant {
                        accel: accel_of(m, &label, format, memory_gb, false, hw),
                        label,
                        format,
                        args,
                        memory_gb,
                        token_gb,
                        runs: Runs::InMemory,
                        tok_s: None,
                        basis: None,
                        recommended: false,
                    };
                }
                let Some(profile) = format.profile().filter(|_| !needs_ram) else {
                    return Variant {
                        label,
                        format,
                        args,
                        memory_gb,
                        token_gb,
                        runs: if needs_ram { Runs::OverBudget } else { Runs::CatalogOnly },
                        tok_s: None,
                        basis: None,
                        recommended: false,
                        accel: Accel {
                            prefill: Unit::Unavailable,
                            decode: Unit::Unavailable,
                            decode_measured: false,
                            streamed: false,
                            label: if needs_ram { "over memory budget" } else { "catalog only" }.into(),
                        },
                    };
                };
                let cpu = speed(
                    token_gb,
                    hw.cpu_rates[profile] * CPU_FIT[profile],
                    m.layers,
                    if m.moe { CPU_MOE_LAYER_MS } else { CPU_LAYER_MS },
                );
                let (scale, scaled) = hw.gpu_rate_scale();
                let gpu = hw.gpu_ref().and_then(|(r, _)| {
                    let g = hw.gpu.as_ref()?;
                    let fits = fits_device(g.kind, g.unified, g.memory_gb?, memory_gb);
                    // (A family the backend has no decode plan for, a format it does not read:
                    // the CPU decodes.)
                    let plan = m.kind != Kind::Chat
                        || (family_decodes(g.kind, None, m.repo) != Some(false) && gpu_takes(g.kind, format, &label, m.repo));
                    let measured = match g.kind {
                        GpuKind::Metal => m.gpu_tok_s[0],
                        GpuKind::Cuda => m.gpu_tok_s[1],
                        _ => 0.0,
                    };
                    let s = if measured > 0.0 {
                        measured * scale
                    } else {
                        speed(token_gb, r.rates[profile] * scale, m.layers, r.layer_ms)?
                    };
                    (fits && plan && (r.moe || !m.moe)).then_some((s, scaled))
                });
                let (runs, tok_s, basis) = match (in_ram, gpu, cpu) {
                    (false, _, _) => (Runs::Streamed, None, None),
                    (true, _, _) if token_gb == 0.0 => (Runs::InMemory, None, None),
                    (true, Some((g, b)), c) if c.is_none_or(|c| g > c) => (Runs::Gpu, Some(g), Some(b)),
                    (true, _, c) => (Runs::Cpu, c, c.map(|_| Basis::Calibrated)),
                };
                let accel = accel_of(m, &label, format, memory_gb, runs == Runs::Streamed, hw);
                Variant {
                    accel,
                    label,
                    format,
                    args,
                    memory_gb,
                    token_gb,
                    runs,
                    tok_s,
                    basis,
                    recommended: false,
                }
            })
            .collect();
        let in_memory = |v: &Variant| !matches!(v.runs, Runs::Streamed | Runs::OverBudget);
        // (A model that only streams: its smallest variant.)
        let pick = variants
            .iter()
            .enumerate()
            .filter(|(_, v)| in_memory(v) && v.tok_s.is_none_or(|s| s >= 10.0))
            .max_by_key(|(_, v)| v.format.quality())
            .or_else(|| {
                variants
                    .iter()
                    .enumerate()
                    .filter(|(_, v)| in_memory(v))
                    .max_by(|a, b| a.1.tok_s.unwrap_or(0.0).total_cmp(&b.1.tok_s.unwrap_or(0.0)))
            })
            .or_else(|| variants.iter().enumerate().min_by(|a, b| a.1.memory_gb.total_cmp(&b.1.memory_gb)))
            .map(|(i, _)| i);
        if let Some(i) = pick
            && !matches!(variants[i].runs, Runs::CatalogOnly | Runs::OverBudget)
        {
            variants[i].recommended = true;
        }
        Row {
            model: m,
            on_disk,
            checkpoint_bytes,
            disk_short_gb,
            variants,
        }
    }

    pub fn recommended(&self) -> &Variant {
        self.variants.iter().find(|v| v.recommended).unwrap_or(&self.variants[0])
    }
}

/// Every catalog entry on `hw`, in catalog order (by kind, then size).
pub fn survey(hw: &Hardware) -> Vec<Row> {
    survey_models(hw, CATALOG.iter())
}

pub(crate) fn survey_models(hw: &Hardware, models: impl Iterator<Item = &'static Model>) -> Vec<Row> {
    let mut files = crate::model_cache::QuantFiles::default();
    models.map(|m| Row::with_files(m, hw, &mut files)).collect()
}

// ---- families: the entries that package one model -----------------------------------------------

/// Endings of a repository's name that say how it is packaged or which derivative it is, not
/// which model: `-GGUF`, `-BF16`, `-NVFP4`, `-4bit`, `-Uncensored`, ...
const PACKAGING_SUFFIXES: &[&str] = &[
    "-gguf",
    ".gguf",
    "-bf16",
    "-fp8",
    "-mxfp4",
    "-mxfp8",
    "-nvfp4",
    "-int4",
    "-int8",
    "-4bit",
    "-8bit",
    "-uncensored",
    "-abliterated",
    "-heretic",
    "-gsq-rco",
];

/// The name of the model `m` packages: [`Model::family`](Model#structfield.family) when it is
/// set, else the repository's name (one file of a repository: the repository's) without its
/// packaging endings (`-GGUF`, `-BF16`, `-NVFP4`, `-4bit`, `-Uncensored`, ...) or a `Looped-`
/// start. Case as written: entries of one family may differ in case (`gemma-4-E2B-it`,
/// `gemma-4-e2b-it-4bit`); [`family_id`] does not.
pub fn family_name(m: &Model) -> String {
    if !m.family.is_empty() {
        return m.family.to_string();
    }
    let base = m.repo.split(':').next().unwrap_or(m.repo);
    let mut name = base.split('/').nth(1).unwrap_or(base).to_string();
    if name.to_ascii_lowercase().starts_with("looped-") {
        name.drain(.."looped-".len());
    }
    while let Some(s) = PACKAGING_SUFFIXES.iter().find(|s| name.to_ascii_lowercase().ends_with(*s)) {
        name.truncate(name.len() - s.len());
    }
    name
}

/// The family of `m` as an id: [`family_name`] in lower case, spaces as `-`.
pub fn family_id(m: &Model) -> String {
    family_name(m).to_ascii_lowercase().replace(' ', "-")
}

/// What makes `m` a derivative of its family's model rather than a packaging of it: its weights
/// edited (`Uncensored`, `Abliterated`, `Heretic`) or its layers run in a loop (`Looped`).
pub fn derivative(m: &Model) -> Option<&'static str> {
    let lower = m.repo.to_ascii_lowercase();
    [
        ("-uncensored-hauhaucs-aggressive", "HauhauCS Aggressive (Uncensored)"),
        ("-chips-abliterated-v2", "CHiPS Abliterated V2"),
        ("-enpitsu-ja-uncensored", "Enpitsu JA (日本語, Uncensored)"),
        ("-30b-unbound", "Unbound"),
        ("uncensored", "Uncensored"),
        ("abliterated", "Abliterated"),
        ("-obliterated", "Obliterated"),
        ("heretic", "Heretic"),
        ("/looped-", "Looped"),
    ]
    .iter()
    .find(|(k, _)| lower.contains(k))
    .map(|(_, v)| *v)
}

/// How `m` is packaged, in a few words: its fixed format's label (`GGUF Q4_K_M`, `MLX 4-bit`),
/// `GGUF QUANT` for one file of a GGUF repository, the file's name for one file of a
/// repository, else `safetensors`.
pub fn packaging(m: &Model) -> String {
    if m.repo == crate::glimmer::ora::REPO {
        return "Ora EXL3 1.9 bpw".into();
    }
    if let Source::Fixed(_, label) = m.source {
        return label.to_string();
    }
    if let Some((_, q)) = m.repo.split_once(':') {
        return format!("GGUF {q}");
    }
    match m.repo.splitn(3, '/').nth(2) {
        Some(path) => path.rsplit('/').next().unwrap_or(path).to_string(),
        None => "safetensors".to_string(),
    }
}

/// Parameters a token routes through, in billions: [`Model::active_b`] when set, else read from
/// a mixture of experts' name (`Qwen4-35B-A3B`: 3, `MiniCPM5-15B-A2.5B`: 2.5).
pub fn active_params_b(m: &Model) -> Option<f64> {
    if m.active_b > 0.0 {
        return Some(m.active_b);
    }
    if !m.moe {
        return None;
    }
    let name = m.repo.split(':').next().unwrap_or(m.repo);
    let b = name.as_bytes();
    (1..b.len()).find_map(|i| {
        if b[i] != b'A' || !matches!(b[i - 1], b'-' | b'_') {
            return None;
        }
        let rest = &name[i + 1..];
        let end = rest.find(|c: char| !(c.is_ascii_digit() || c == '.'))?;
        let after = &rest[end..];
        if end == 0 || !after.starts_with('B') || after[1..].chars().next().is_some_and(|c| c.is_ascii_alphanumeric()) {
            return None;
        }
        rest[..end].parse().ok()
    })
}

/// For each row, whether it is the one of its family to propose on this hardware. Among the
/// family's packagings (its derivatives only when it has nothing else), not short of disk
/// space when one is not: one already on the disk that runs in memory, else the rule of a
/// row's own variants ([`Variant::recommended`]) applied to each row's recommended variant
/// (the most precise decoding in memory at 10 tokens/s or more, the larger of one format, else
/// the fastest in memory, else the smallest). The first in catalog order wins a tie.
pub fn family_picks(rows: &[Row]) -> Vec<bool> {
    let ids: Vec<String> = rows.iter().map(|r| family_id(r.model)).collect();
    let mut picks = vec![false; rows.len()];
    let mut done = std::collections::HashSet::new();
    for id in &ids {
        if !done.insert(id.as_str()) {
            continue;
        }
        let mut cands: Vec<usize> = (0..rows.len()).filter(|&i| &ids[i] == id).collect();
        let keep = |cands: &mut Vec<usize>, f: &dyn Fn(&Row) -> bool| {
            if cands.iter().any(|&i| f(&rows[i])) {
                cands.retain(|&i| f(&rows[i]));
            }
        };
        let in_memory = |r: &Row| r.recommended().runs != Runs::Streamed;
        cands.retain(|&i| !matches!(rows[i].recommended().runs, Runs::CatalogOnly | Runs::OverBudget));
        keep(&mut cands, &|r| derivative(r.model).is_none());
        keep(&mut cands, &|r| r.disk_short_gb.is_none());
        keep(&mut cands, &|r| r.on_disk && in_memory(r));
        let first_max = |cands: &[usize], key: &dyn Fn(&Row) -> f64| {
            cands.iter().copied().fold(None, |best: Option<usize>, i| match best {
                Some(b) if key(&rows[b]) >= key(&rows[i]) => Some(b),
                _ => Some(i),
            })
        };
        let quick: Vec<usize> = cands
            .iter()
            .copied()
            .filter(|&i| in_memory(&rows[i]) && rows[i].recommended().tok_s.is_none_or(|s| s >= 10.0))
            .collect();
        let held: Vec<usize> = cands.iter().copied().filter(|&i| in_memory(&rows[i])).collect();
        // (Of one format, the larger: entries listed without their fixed format.)
        let pick = first_max(&quick, &|r| {
            f64::from(r.recommended().format.quality()) * 1e5 + r.recommended().memory_gb
        })
        .or_else(|| first_max(&held, &|r| r.recommended().tok_s.unwrap_or(0.0)))
        .or_else(|| first_max(&cands, &|r| -r.recommended().memory_gb));
        if let Some(i) = pick {
            picks[i] = true;
        }
    }
    picks
}

// ---- for the cluster's placement (`server::cluster::place`) -----------------------------------

/// What a decoded token of a chat model costs, as far as it can be told without loading it: the
/// catalog's figures when the model is one of [`CATALOG`], else a guess from its size.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct Decode {
    /// GB read per decoded token.
    pub token_gb: f64,
    /// GB the weights take in memory.
    pub memory_gb: f64,
    pub layers: u16,
    pub moe: bool,
    pub format: Format,
    /// From the catalog (measured on the checkpoint), not guessed from the size.
    pub known: bool,
    /// It decodes with its own MTP layer unless told otherwise ([`mtp_by_default`]): the
    /// speed estimates count that ([`mtp_gain`]).
    pub mtp: bool,
}

/// A dense model reads this fraction of its weights per token (the rest: the embedding table,
/// read one row a token). Qwen3.5-9B: 15.87 of 17 GB.
const DENSE_TOKEN_FRACTION: f64 = 0.93;
/// A mixture-of-experts model whose bytes per token were not measured is taken to read this
/// fraction of its weights per token (GLM-5.3-Flash Q4_K: 13.9 of 181 GB; Gemma 4 26B-A4B 4-bit
/// about a sixth). A guess: an observed speed replaces it wherever there is one.
const MOE_TOKEN_FRACTION: f64 = 0.1;

/// What [`calibrate`] gave on the machine [`CPU_FIT`] was fitted on (a Threadripper 9970X: 32
/// cores, 4-channel DDR5), per [`Format::ALL`] entry (GGUF Q4_0 and Q2_K as Q4_K): what a machine
/// that publishes no figure of its own is taken to reach, scaled by its cores.
pub const REF_CPU_RATES: [f64; 7] = [74.0, 80.0, 94.0, 84.0, 96.0, 96.0, 96.0];
const REF_CPU_CORES: f64 = 32.0;

/// CPU streaming rates guessed from a core count alone: [`REF_CPU_RATES`] scaled by the cores,
/// between a fifth and one and a half of them. Memory bandwidth, not cores, is what bounds the
/// rate: this is only what is used for a machine that did not measure itself.
pub fn guess_cpu_rates(cores: usize) -> [f64; 7] {
    let scale = (cores.max(1) as f64 / REF_CPU_CORES).clamp(0.2, 1.5);
    REF_CPU_RATES.map(|r| r * scale)
}

impl Format {
    /// The format a model's weights are read in: a GGUF file's quantization from its name
    /// (`repo:Q4_K_M`, `file-Q8_0.gguf`), an MLX 4-bit folder, else what `quant` (the load's
    /// option) makes of a bf16 checkpoint.
    pub fn of(source: &str, quant: Option<&str>) -> Format {
        let s = source.to_ascii_lowercase();
        if s.contains("gguf") {
            let tag = s.rsplit([':', '/']).next().unwrap_or(&s);
            return if tag.contains("q8") {
                Format::GgufQ8
            } else if tag.contains("q4_0") {
                Format::GgufQ4
            } else if ["q2", "q3", "iq1", "iq2", "iq3", "q1_0"].iter().any(|t| tag.contains(t)) {
                Format::GgufLow
            } else {
                Format::GgufQ4K
            };
        }
        match quant {
            Some("q4" | "q4_0") => Format::Q4,
            Some("q8" | "int8") => Format::Q8,
            _ if s.contains("4bit") || s.contains("4-bit") => Format::Q4,
            _ if s.contains("8bit") || s.contains("8-bit") => Format::Q8,
            _ => Format::Bf16,
        }
    }
}

/// The catalog entry a model source names (`org/name`, `org/name:QUANT`; not a path).
pub fn lookup(source: &str) -> Option<&'static Model> {
    let source = if source.eq_ignore_ascii_case(crate::zonos::small::REPO) {
        "Zyphra/ZONOS3-Small:Q4_0"
    } else {
        source
    };
    CATALOG.iter().find(|m| m.repo.eq_ignore_ascii_case(source))
}

/// The catalog entry a local file or folder is, by its name: a GGUF file named as its
/// repository names its files (`GLM-5.3-Flash-Q4_K-00001-of-00002.gguf` for
/// `ggml-org/GLM-5.3-Flash-GGUF:Q4_K`), or a folder named after the repository (`name`,
/// `org--name`). A guess from a name, for an estimate: a model listed by its path is then
/// estimated as the catalog's model it is (a mixture of experts reads a tenth of its weights
/// per token, not all of them).
pub fn lookup_path(source: &str) -> Option<&'static Model> {
    let lower = source.replace('\\', "/").to_ascii_lowercase();
    let parts: Vec<&str> = lower.split('/').filter(|p| !p.is_empty()).collect();
    // Loading only SkyCUA's backbone uses the native Qwen path.
    if matches!(parts.as_slice(), [.., "skycua-27b" | "accio-lab--skycua-27b", "backbone"]) {
        return lookup("Qwen/Qwen3.8-27B");
    }
    let file = parts.last()?;
    let stem = file.strip_suffix(".gguf").unwrap_or(file);
    // (`-00001-of-00002`: one part of a GGUF in several.)
    let stem = match stem.rsplit_once("-of-") {
        Some((head, n)) if n.len() == 5 && n.bytes().all(|b| b.is_ascii_digit()) => match head.rsplit_once('-') {
            Some((name, k)) if k.len() == 5 && k.bytes().all(|b| b.is_ascii_digit()) => name,
            _ => stem,
        },
        _ => stem,
    };
    CATALOG.iter().find(|m| {
        let repo = m.repo.to_ascii_lowercase();
        let (repo, quant) = match repo.split_once(':') {
            Some((r, q)) => (r, Some(q)),
            None => (repo.as_str(), None),
        };
        let name = repo.rsplit('/').next().unwrap_or(repo);
        let folder = repo.replace('/', "--");
        match quant {
            Some(q) => {
                let base = name.strip_suffix("-gguf").unwrap_or(name);
                stem == format!("{base}-{q}") || stem == format!("{base}.{q}")
            }
            None => parts.iter().any(|p| *p == name || *p == folder),
        }
    })
}

/// [`Decode`] of the model loaded from `source` with the load option `quant`, taking `memory_gb`
/// in memory.
pub fn decode_of(source: &str, quant: Option<&str>, memory_gb: f64) -> Decode {
    let entry = lookup(source).or_else(|| lookup_path(source));
    // (A checkpoint stored in one format, FP8 or NVFP4 weights, is read in it unless a quant
    // says otherwise: its name does not say it.)
    let format = match entry.map(|m| m.source) {
        Some(Source::Fixed(f, _)) if quant.is_none() => f,
        _ => Format::of(source, quant),
    };
    let measured = entry.and_then(|m| {
        variants_of(m)
            .into_iter()
            .find(|v| v.1 == format && v.4 > 0.0)
            .map(|v| (v.4, m.layers))
    });
    let moe = entry.is_some_and(|m| m.moe);
    let (token_gb, layers) = measured.unwrap_or_else(|| {
        // (A mixture of experts whose active parameters the catalog has: their share.)
        let fraction = match entry {
            Some(m) if moe && m.active_b > 0.0 && m.params_b > 0.0 => (m.active_b / m.params_b).min(1.0),
            _ if moe => MOE_TOKEN_FRACTION,
            _ => DENSE_TOKEN_FRACTION,
        };
        // (16 layers at 1 GB, 48 at 16 GB, 76 at 180 GB: the layers' fixed cost is small beside
        // the weights of a model of that size.)
        let layers = (16.0 + 8.0 * memory_gb.max(1.0).log2()).min(96.0) as u16;
        (memory_gb * fraction, layers)
    });
    Decode {
        token_gb,
        memory_gb,
        layers,
        moe,
        format,
        known: measured.is_some(),
        mtp: mtp_by_default(source, format),
    }
}

/// The memory a load of catalog model `m` takes with the load option `quant`, in GB: its variant
/// in that format ([`Row`]'s figure), else as stored. What a cluster counts for a model none of
/// its members has the files of.
pub fn memory_of(m: &Model, quant: Option<&str>) -> f64 {
    let format = match m.source {
        Source::Fixed(f, _) if quant.is_none() => f,
        _ => Format::of(m.repo, quant),
    };
    let variants = variants_of(m);
    variants
        .iter()
        .find(|v| v.1 == format)
        .or(variants.first())
        .map_or(m.download_gb, |v| v.3)
}

/// What a decoded token reads of each layer of catalog model `m`, and the cuts a split may make
/// ([`crate::split::Cuts`]), computed from its configuration ([`Model::config`]) as the loader
/// computes them from the files (`cluster::place::layer_work`): each layer's parameters
/// ([`crate::glm5::weight_params`]) times the checkpoint's bytes per parameter (its download
/// over its parameters). None for a model whose layers each run once, or without a config.
// (Read by the cluster's placement alone.)
#[cfg_attr(not(all(feature = "server", not(target_arch = "wasm32"))), allow(dead_code))]
pub(crate) fn layer_cuts(m: &Model) -> Option<crate::split::Cuts> {
    if m.config.is_empty() || m.params_b <= 0.0 {
        return None;
    }
    let cfg = crate::glm5::Glm5Config::from_json(&serde_json::from_str(m.config).ok()?).ok()?;
    cfg.looped.as_ref()?;
    let p = crate::glm5::weight_params(&cfg);
    let per = m.download_gb / m.params_b;
    let bytes = |x: u64| (x as f64 * per).round() as u64;
    let b = crate::glm5::WeightBytes {
        embed: bytes(p.embed),
        layers: p.layers.iter().map(|&x| bytes(x)).collect(),
        head: bytes(p.head),
    };
    Some(crate::split::Cuts::glm5(&b, &cfg))
}

/// Whether the model loaded from `source` in `format` decodes with its own MTP layer by default:
/// a Qwen3.5 checkpoint that [`crate::qwen_mtp::BY_DEFAULT`] names (`org/name`, a folder named
/// `name` or `org--name`), in its own safetensors (bf16, or quantized at load). A GGUF file is
/// not counted: whether a conversion kept the MTP layer is not known from its name (not checked).
pub fn mtp_by_default(source: &str, format: Format) -> bool {
    if matches!(format, Format::GgufQ8 | Format::GgufQ4K | Format::GgufQ4 | Format::GgufLow) {
        return false;
    }
    let base = source.split(':').next().unwrap_or(source).replace('\\', "/");
    let last = base.trim_end_matches('/').rsplit('/').next().unwrap_or("");
    let name = last.rsplit("--").next().unwrap_or(last);
    crate::qwen_mtp::BY_DEFAULT.iter().any(|d| d.eq_ignore_ascii_case(name))
}

/// What decoding with the MTP layer gains over plain decoding, as a factor of the plain speed,
/// by where the model decodes (`gpu`: its backend, None: the CPU; `unified`: the GPU shares the
/// machine's memory). Measured on Qwen3.5-4B / 9B (docs/cluster.md, "On four machines of one
/// LAN"): the default's tokens per second over `--no-draft`'s, 512-token greedy answers.
pub fn mtp_gain(gpu: Option<GpuKind>, unified: bool) -> f64 {
    match (gpu, unified) {
        (None, _) => MTP_GAIN_CPU,
        (Some(GpuKind::Cuda), false) => MTP_GAIN_CUDA,
        (Some(GpuKind::Cuda), true) => MTP_GAIN_CUDA_UNIFIED,
        (Some(GpuKind::Metal), _) => MTP_GAIN_METAL,
        _ => 1.0,
    }
}

/// [`mtp_gain`]'s figures, each from the runs of one kind of device (default over `--no-draft`,
/// the better of two runs each): the CPU, Qwen3.5-4B on a Threadripper 9970X (8.9 / 7.2 = 1.23)
/// and Qwen3.5-9B on a DGX Spark's Grace CPU (11.3 / 7.6 = 1.49), between the two; CUDA,
/// Qwen3.5-4B on an RTX 5080 (106.7 / 88.4 = 1.21) and an RTX PRO 6000 (164.6 / 141.9 = 1.16), Qwen3.5-9B on
/// the RTX PRO 6000 (111.8 / 83.4 = 1.34), their geometric mean;
/// CUDA in unified memory, whose multi-token passes cost little more than one token's
/// ([`crate::spec_cost`]'s `CUDA_FAST`), Qwen3.5-9B on a DGX Spark (20.0 / 13.9 = 1.44); Metal,
/// Qwen3.5-4B and 9B on an M3 Ultra (86.2 / 78.4 = 1.10, 53.0 / 45.2 = 1.17).
const MTP_GAIN_CPU: f64 = 1.3;
const MTP_GAIN_CUDA: f64 = 1.23;
const MTP_GAIN_CUDA_UNIFIED: f64 = 1.44;
const MTP_GAIN_METAL: f64 = 1.13;

/// Tokens per second of `d` decoding on a CPU that streams at `rates` ([`calibrate`], or
/// [`guess_cpu_rates`]).
pub fn cpu_tok_s(d: &Decode, rates: &[f64; 7]) -> Option<f64> {
    let i = d.format.profile()?;
    let layer_ms = if d.moe { CPU_MOE_LAYER_MS } else { CPU_LAYER_MS };
    let gain = if d.mtp { mtp_gain(None, false) } else { 1.0 };
    speed(d.token_gb, rates[i] * CPU_FIT[i], d.layers, layer_ms).map(|s| s * gain)
}

/// A GPU as a cluster member describes it, for [`gpu_tok_s_on`].
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct GpuDevice<'a> {
    pub kind: GpuKind,
    pub name: &'a str,
    /// Its memory bandwidth as its member says (None: [`GPU_BANDWIDTH`] by its name).
    pub gbps: Option<f64>,
    /// It shares the machine's memory.
    pub unified: bool,
    /// Its memory, GB.
    pub mem_gb: f64,
    /// `gbps` is what its machine measured ([`crate::gpu::Backend::measure_bandwidth`]), not
    /// a published figure.
    pub measured: bool,
}

impl<'a> GpuDevice<'a> {
    pub fn new(kind: GpuKind, name: &'a str, gbps: Option<f64>, unified: bool, mem_gb: f64) -> Self {
        GpuDevice {
            kind,
            name,
            gbps,
            unified,
            mem_gb,
            measured: false,
        }
    }

    /// The same device, `gbps` being a figure its machine measured (true) or a published one.
    pub fn measured(mut self, measured: bool) -> Self {
        self.measured = measured;
        self
    }
}

/// Tokens per second of `d` decoding on a GPU of `kind` named `name` with `mem_gb` of memory
/// (`unified`: shared with the CPU), and whether `name` is the device the rates were measured
/// on ([`GPU_REFS`]): [`gpu_tok_s_on`] for a model of unknown family, with the bandwidth taken
/// from the device's name.
pub fn gpu_tok_s(d: &Decode, source: &str, kind: GpuKind, name: &str, unified: bool, mem_gb: f64) -> Option<(f64, bool)> {
    let g = GpuDevice::new(kind, name, None, unified, mem_gb);
    gpu_tok_s_on(d, source, None, &g).map(|(s, b)| (s, b == Basis::Reference))
}

/// Tokens per second of `d` (loaded from `source`, of the family `arch` when known) decoding on
/// the GPU `g`, and what the figure rests on ([`gpu_basis`]). None when the backend does not
/// decode that model on the device ([`gpu_decodes`]) or the weights do not fit it.
pub fn gpu_tok_s_on(d: &Decode, source: &str, arch: Option<&str>, g: &GpuDevice) -> Option<(f64, Basis)> {
    let (kind, unified, mem_gb) = (g.kind, g.unified, g.mem_gb);
    let r = GPU_REFS.iter().find(|r| r.kind == kind)?;
    if !gpu_decodes(kind, d, source, arch) || !fits_device(kind, unified, mem_gb, d.memory_gb) {
        return None;
    }
    let (scale, basis) = gpu_basis_on(g);
    let token_gb = if kind == GpuKind::Metal {
        crate::ajax::packed_cost(source, Some(g.name)).map_or(d.token_gb, |(_, reads)| reads)
    } else {
        d.token_gb
    };
    let s = speed(token_gb, r.rate(d.format) * scale, d.layers, r.layer_ms)?;
    let gain = if d.mtp { mtp_gain(Some(kind), unified) } else { 1.0 };
    Some((s * gain, basis))
}

/// Whether the backend `kind` decodes the model `d` loaded from `source` whole on the GPU (a
/// decode plan for every token): its family has a plan there ([`family_decodes`]; a family the
/// table does not know is taken to have one, as the models that have none are listed), the
/// backend reads its weights' format, and a mixture of experts is decoded there.
pub fn gpu_decodes(kind: GpuKind, d: &Decode, source: &str, arch: Option<&str>) -> bool {
    if kind == GpuKind::Vulkan {
        // Plan coverage is independent of whether this backend has a speed fit.
        return !d.moe
            && family_decodes(kind, arch, source) == Some(true)
            && gpu_takes(kind, d.format, &source.to_ascii_uppercase(), source);
    }
    let Some(r) = GPU_REFS.iter().find(|r| r.kind == kind) else {
        return false;
    };
    family_decodes(kind, arch, source) != Some(false)
        && gpu_takes(kind, d.format, "", source)
        && (r.moe || !d.moe)
        && r.rate(d.format) > 0.0
}

impl GpuRef {
    /// The rate of the reference device for weights of `format`, GB/s (0: not decoded there).
    pub fn rate(&self, format: Format) -> f64 {
        format.profile().map_or(0.0, |i| self.rates[i])
    }
}

/// Whether `memory_gb` of weights fit a GPU of `kind` with `mem_gb` of memory, for a model that
/// computes there (the rule the estimates above use for a decode plan).
pub fn fits_gpu(kind: GpuKind, unified: bool, mem_gb: f64, memory_gb: f64) -> bool {
    fits_device(kind, unified, mem_gb, memory_gb)
}

/// Where one part of a model's work runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Unit {
    Cpu,
    Gpu(GpuKind),
    /// Apple's Neural Engine, through Core ML.
    NeuralEngine,
    /// A model listed for reference only.
    Unavailable,
}

impl Unit {
    /// `cpu`, `metal`, `cuda`, `vulkan` or `neural-engine`.
    pub fn as_str(self) -> &'static str {
        match self {
            Unit::Cpu => "cpu",
            Unit::Gpu(k) => k.as_str(),
            Unit::NeuralEngine => "neural-engine",
            Unit::Unavailable => "unavailable",
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Unit::Cpu => "CPU",
            Unit::Gpu(GpuKind::Metal) => "GPU (Metal)",
            Unit::Gpu(GpuKind::Cuda) => "GPU (CUDA)",
            Unit::Gpu(GpuKind::Vulkan) => "GPU (Vulkan)",
            Unit::NeuralEngine => "Neural Engine",
            Unit::Unavailable => "Unavailable",
        }
    }
}

/// Which accelerator the engine uses for a variant on this machine, with the defaults
/// (`--device auto`, `--gpu-decode on`).
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Accel {
    /// The prompt (chat models), the audio encoder (speech to text), or the whole pipeline (the
    /// other kinds, which have one stage).
    pub prefill: Unit,
    /// Token generation; the same as `prefill` for the kinds with one stage.
    pub decode: Unit,
    /// Decoding times the GPU and the CPU on the first tokens and keeps the faster (a streamed
    /// mixture of experts on unified memory, `gpu::decode::DeviceChoice`).
    pub decode_measured: bool,
    /// The weights are read from storage as they are needed.
    pub streamed: bool,
    /// What the GUI and the table print: `GPU (Metal) prefill + decode`, `GPU (CUDA) prefill, CPU
    /// decode`, `CPU`, `CPU, streamed from disk`, `Neural Engine`, ...
    pub label: String,
}

/// What the engine has for a model, as far as the accelerators go.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EnginePath {
    /// A whole-token decode graph (`gpu::decode`, `qwen.rs` / `model_gpu.rs`): Llama 3 (Orpheus
    /// TTS too), Qwen3 / 3.5 / 3.6 / 3.8 dense and MoE, Granite 4, Gemma 3 / 4. The GPU runs the
    /// prompt and every decoded token.
    Graph,
    /// Qwen4-Exp (Qwen3.8-Flash-Next) and Qwen4, Hadamard-folded ternary weights
    /// (Ternary-Bonsai): a decode graph Metal runs and CUDA declines.
    GraphMetal,
    /// The shared linear layers only (`model::linear_multi`): the GPU takes the prompt's large
    /// matmuls, decoding runs on the CPU (the families without a graph, and Qwen2.5 / LFM3 /
    /// MiniMax, whose layers the graph does not cover).
    Matmuls,
    /// Speech to text (Whisper): the encoder on the GPU, text decoding on the CPU.
    Encoder,
    /// One stage whose products (convolutions, attention, matmuls) run on the GPU: images,
    /// embeddings.
    Pipeline,
    /// The CPU alone (the pipelines whose docs say so).
    Cpu,
    /// A Core ML package (ANEMLL): the Neural Engine.
    CoreMl,
}

/// The engine path of a catalog entry, from its family (named in its repo id) and kind. An entry
/// not listed here (a family added later) is taken as [`EnginePath::Matmuls`] for chat, the path every
/// language model has.
fn path_of(m: &Model) -> EnginePath {
    let r = m.repo.to_ascii_lowercase();
    let has = |s: &[&str]| s.iter().any(|p| r.contains(p));
    if r.starts_with("anemll/") {
        return EnginePath::CoreMl;
    }
    match m.kind {
        Kind::Chat if has(&["ternary-bonsai", "deepseek-v4.1"]) => EnginePath::GraphMetal,
        // (Nemotron-H: Metal's plans, and CUDA's since December 2026.)
        Kind::Chat if has(&["nemotron"]) => EnginePath::Graph,
        Kind::Chat
            if has(&[
                "qwen3.5",
                "pewdsiepie/ajax-9b",
                "pewdsiepie/ajax-router",
                "qwen3.6",
                "qwen3.8",
                "qwen3-",
                "mnn-pocket",
                "zawen",
                "jev-",
                "llama-3",
                "gemma-3",
                "gemma-4",
                "gev-",
                "granite-4",
                "twil-",
                "minimax-h3-image-pe",
                "flash-next",
                "qwen4-",
                "inkling",
                "muse-glimmer",
            ]) =>
        {
            EnginePath::Graph
        }
        Kind::Chat => EnginePath::Matmuls,
        Kind::Speech if has(&["whisper"]) => EnginePath::Encoder,
        Kind::Speech => EnginePath::Matmuls,
        Kind::Tts if has(&["orpheus"]) => EnginePath::Graph,
        Kind::Video if has(&["ltx-2"]) => EnginePath::Pipeline,
        Kind::Tts | Kind::Video | Kind::Audio | Kind::Music | Kind::ComputerUse | Kind::Ocr | Kind::Segmentation => EnginePath::Cpu,
        Kind::Image | Kind::Embedding | Kind::Depth => EnginePath::Pipeline,
    }
}

/// Whether the backend has kernels for the bulk of the weights: Metal takes every format but
/// MXFP8 and, of NVFP4, only Muse Glimmer's (FP8 with 128 x 128 block scales only; the
/// ternary GGUF types too); CUDA takes bf16, oxinfer's / MLX's Q8 and Q4 blocks, the GGUF
/// types but the ternary ones (`cuda.rs`'s `gg_supported`) and, since December 27, FP8 E4M3
/// with its scales per tensor, row, block or MXFP8 run (`CudaBackend::upload_fp8`: the prompt
/// GEMMs, the matvecs, the experts, the decode and prefill plans); of NVFP4, Muse Glimmer's
/// on both (its decode plans read the blocks and quantize the MLPs' inputs; Ripple's steps
/// stay on the host, its long passes' products alone go to the device); Vulkan bf16, Q8 / Q4 and selected GGUF types
/// (`vulkan.rs` `upload_weight`).
/// A GGUF file is also recognized by its repo id (entries such as the Orpheus GGUFs are listed
/// without a fixed format).
fn gpu_takes(kind: GpuKind, format: Format, label: &str, repo: &str) -> bool {
    let lower = repo.to_ascii_lowercase();
    let nvfp4 = label.contains("NVFP4") || lower.contains("nvfp4");
    if (label.contains("MXFP8") && kind != GpuKind::Cuda)
        || (nvfp4 && !(matches!(kind, GpuKind::Cuda | GpuKind::Metal) && lower.contains("muse-glimmer")))
    {
        return false;
    }
    let gguf = lower.contains("gguf") || format.ggml().is_some();
    match kind {
        GpuKind::Metal => true,
        GpuKind::Cuda => !(gguf && ternary(&lower)),
        // The advisor groups multiple GGUF types into the same speed profile.
        // Only advertise a known block type, e.g. Q2_K and IQ2_S share GgufLow.
        GpuKind::Vulkan if gguf => {
            !ternary(&lower)
                && [
                    "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "IQ4_NL", "IQ4_XS", "MXFP4",
                ]
                .iter()
                .any(|k| label.contains(k))
        }
        GpuKind::Vulkan => matches!(format, Format::Bf16 | Format::Q8 | Format::Q4) && !label.contains("FP8"),
    }
}

/// A GGUF of the ternary / 1-bit types CUDA has no kernel for (Q2_0, PQ2_0, PTQ1_0, Q1_0: the
/// Bonsai checkpoints), by its name.
fn ternary(lower: &str) -> bool {
    ["tq1", "tq2", "q1_0", "q2_0", "ternary", "bonsai"]
        .iter()
        .any(|t| lower.contains(t))
}

/// Whether a chat model decodes every token on a GPU of `kind` (a decode plan: `gpu::decode`),
/// by its family: Some(true) where the backend has a plan for the family, Some(false) where only
/// the prompt's matmuls (or nothing) run on the GPU and tokens decode on the CPU, None for a
/// family this table does not know. `arch` is the checkpoint's `model_type` when a member that
/// has its files says it, else the family is read from the model's name (`source`).
///
/// Kept with the plan builders (`qwen.rs`, `model_gpu.rs`, `qwen4exp.rs`, `nemotron.rs`,
/// `inkling*.rs`, `deepseek41_gpu.rs`) and the backends' declines (`cuda_decode.rs`): Qwen2 /
/// Qwen2.5-VL, LFM3, MiniMax, GLM-5.3, Kimi, LongCat, Mistral Large 4, Mistral 5, DeepSeek V4.0, ERNIE,
/// Raon, Ripple build no plan; CUDA has no DeepSeek V4.1 plan, which Metal has (Nemotron-H's,
/// with its Mamba-2 blocks and grouped norms, CUDA takes since December 2026). Ergo runs on the CPU alone.
/// Vulkan takes a subset of the dense graphs (`vulkan/decode.rs`).
pub fn family_decodes(kind: GpuKind, arch: Option<&str>, source: &str) -> Option<bool> {
    if kind == GpuKind::Vulkan {
        let s = source.to_ascii_lowercase();
        // Some mixtures use the dense model_type too (Gemma 4 26B-A4B).
        if s.contains("moe")
            || s.contains("lookatmyquant")
            || s.contains("flash-next")
            || s.split(['-', '_'])
                .any(|part| part.starts_with('a') && part.as_bytes().get(1).is_some_and(u8::is_ascii_digit))
        {
            return Some(false);
        }
        return Some(match arch.filter(|a| !a.is_empty()) {
            Some(a) => matches!(
                a,
                "llama" | "qwen3" | "qwen3_5" | "qwen3_5_text" | "qwen35" | "gemma3" | "gemma3_text" | "gemma4" | "gemma4_text"
            ),
            None => [
                "llama-3",
                "llama3",
                "qwen3-",
                "qwen3.5",
                "pewdsiepie/ajax-9b",
                "gemma-3",
                "gemma3",
                "gemma-4-e2b",
                "gemma4-e2b",
            ]
            .iter()
            .any(|p| s.contains(p)),
        });
    }
    // LookAtMyQuant packs (Qwen4 by their model_type): plans of their own on Metal and CUDA
    // (`lamq_metal.rs`, `lamq_cuda.rs`).
    if source.to_ascii_lowercase().contains("lookatmyquant") {
        return Some(true);
    }
    let metal = kind == GpuKind::Metal;
    if let Some(mt) = arch.filter(|a| !a.is_empty()) {
        return Some(match mt {
            "llama"
            | "granite"
            | "qwen3"
            | "qwen3_moe"
            | "qwen3_5"
            | "qwen3_5_text"
            | "qwen3_5_moe"
            | "qwen3_5_moe_text"
            | "qwen3_6"
            | "qwen3_8"
            | "qwen3_vl"
            | "qwen3moe"
            | "qwen35"
            | "qwen35moe"
            | "gemma3"
            | "gemma3_text"
            | "gemma4"
            | "gemma4_text"
            | "gemma4_unified"
            | "gemma4_unified_text" => true,
            m if crate::qwen4exp::is_model_type(m) || crate::inkling::is_model_type(m) || crate::minicpm::is_model_type(m) => true,
            m if crate::glimmer::is_model_type(m) => true,
            m if crate::nemotron::is_model_type(m) => true,
            "deepseek_v41" => metal,
            _ => false,
        });
    }
    let s = source.to_ascii_lowercase();
    let has = |p: &[&str]| p.iter().any(|x| s.contains(x));
    // (Most specific first: `deepseek-v4.1` before `deepseek`, `qwen2` before `qwen`.)
    if has(&["deepseek-v4.1"]) {
        return Some(metal);
    }
    if has(&[
        "glm-",
        "glm5",
        "kimi",
        "longcat",
        "minimax",
        "deepseek",
        "mistral-large",
        "nemochonk",
        "ernie",
        "lfm",
        "qwen2",
        "raon",
        "ripple",
        "ergo",
        "unlimited",
    ]) {
        return Some(false);
    }
    if has(&[
        "qwen3",
        "pewdsiepie/ajax-9b",
        "pewdsiepie/ajax-router",
        "qwen4",
        "flash-next",
        "llama-3",
        "llama3",
        "gemma-3",
        "gemma-4",
        "gemma3",
        "gemma4",
        "granite-4",
        "inkling",
        "nemotron",
        "muse-glimmer",
        "minicpm5",
        "mnn-pocket",
        "zawen",
        "jev-",
        "gev-",
        "twil-",
    ]) {
        return Some(true);
    }
    None
}

fn accel_of(m: &Model, label: &str, format: Format, memory_gb: f64, streamed: bool, hw: &Hardware) -> Accel {
    let path = path_of(m);
    let gpu = hw.gpu.as_ref().filter(|g| gpu_takes(g.kind, format, label, m.repo));
    let single = !matches!(m.kind, Kind::Chat | Kind::Speech | Kind::Tts);
    let (prefill, decode, measured) = match path {
        EnginePath::CoreMl => (Unit::NeuralEngine, Unit::NeuralEngine, false),
        EnginePath::Cpu => (Unit::Cpu, Unit::Cpu, false),
        _ if single => {
            let u = gpu.map_or(Unit::Cpu, |g| Unit::Gpu(g.kind));
            (u, u, false)
        }
        _ => {
            let prefill = gpu.map_or(Unit::Cpu, |g| Unit::Gpu(g.kind));
            let graph = match path {
                EnginePath::Graph => true,
                EnginePath::GraphMetal => gpu.is_some_and(|g| g.kind == GpuKind::Metal),
                _ => false,
            };
            // A device decode plan keeps every weight on the device: on a discrete GPU they must
            // fit its memory; Metal's unified memory wraps the host's (streamed layers per pass),
            // CUDA's holds a second copy. FP8 has Metal GEMMs but no decode matvec; CUDA
            // decodes it.
            let on_gpu = gpu.filter(|g| {
                graph
                    && (g.kind != GpuKind::Vulkan
                        || (!streamed
                            && !m.moe
                            && family_decodes(g.kind, None, m.repo) == Some(true)
                            && hw.accelerators.iter().any(|a| a.used && a.backend == "vulkan" && a.decode)))
                    && !(label.contains("FP8") && g.kind != GpuKind::Cuda)
                    && ((g.unified && !copies_in_shared_memory(g.kind, g.unified))
                        || g.memory_gb.is_some_and(|mem| fits_device(g.kind, g.unified, mem, memory_gb)))
            });
            let measured = streamed && m.moe && on_gpu.is_some_and(|g| g.unified);
            (prefill, on_gpu.map_or(Unit::Cpu, |g| Unit::Gpu(g.kind)), measured)
        }
    };
    let mut text = match (path, prefill, decode) {
        (EnginePath::CoreMl, ..) if hw.neural_engine => "Neural Engine (Core ML)".to_string(),
        (EnginePath::CoreMl, ..) => "Neural Engine (Core ML), not available here".to_string(),
        (_, Unit::Cpu, Unit::Cpu) => "CPU".to_string(),
        (_, Unit::Gpu(GpuKind::Vulkan), _) if single => "GPU (Vulkan) matmuls, the rest on the CPU".to_string(),
        (EnginePath::Encoder, p, _) => format!("{} encoder, CPU decode", p.label()),
        (_, Unit::Gpu(GpuKind::Vulkan), Unit::Cpu) if !crate::gpu::decode_enabled() => {
            "GPU (Vulkan) prefill matmuls, CPU generation".to_string()
        }
        (_, Unit::Gpu(GpuKind::Vulkan), Unit::Cpu) if !streamed => "GPU (Vulkan) prefill and decode matmuls, CPU generation".to_string(),
        (_, p, _) if single => p.label().to_string(),
        (_, p, _) if measured => format!("{} prefill, GPU or CPU decode (the faster)", p.label()),
        (_, p, d) if p == d => format!("{} prefill + decode", p.label()),
        (_, p, d) => format!("{} prefill, {} decode", p.label(), d.label()),
    };
    if streamed {
        text.push_str(", streamed from disk");
    }
    Accel {
        prefill,
        decode,
        decode_measured: measured,
        streamed,
        label: text,
    }
}

/// One accelerator of the machine, as the GUI's machine panel and `--models` list them.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct Accelerator {
    /// `cpu`, `metal`, `cuda`, `vulkan`, `neural-engine`, or `gpu` for the line saying there is
    /// none.
    pub backend: &'static str,
    pub name: String,
    pub available: bool,
    /// What `--device auto` (or the device asked for) uses: the CPU always, one GPU at most.
    pub used: bool,
    /// The CPU's SIMD features (`neon`, `dotprod`, `i8mm`, `sme`, `avx2`, `avx512f`, `simd128`,
    /// ...).
    pub features: Vec<&'static str>,
    pub memory_gb: Option<f64>,
    /// What models may take on this path: the CPU keeps in memory weights up to 60% of RAM
    /// (larger ones stream from storage); a discrete GPU decodes models whose weights fit in
    /// this; a unified one shares the RAM, up to the system's working-set limit.
    pub budget_gb: Option<f64>,
    pub unified: bool,
    /// Runs the prompt's matmuls / whole decode steps.
    pub prefill: bool,
    pub decode: bool,
    /// One sentence for people.
    pub status: String,
}

fn feature_name(f: &str) -> &str {
    match f {
        "neon" => "NEON",
        "dotprod" => "SDOT",
        "i8mm" => "i8mm",
        "sme" => "SME",
        "sve" => "SVE",
        "sve2" => "SVE2",
        "avx" => "AVX",
        "avx2" => "AVX2",
        "fma" => "FMA",
        "f16c" => "F16C",
        "avx512f" => "AVX-512",
        "avx512bw" => "AVX-512BW",
        "avx512vnni" => "AVX-512 VNNI",
        "avxvnni" => "AVX-VNNI",
        "avx512bf16" => "AVX-512 BF16",
        "simd128" => "wasm simd128",
        "sse4.2" => "SSE4.2",
        f => f,
    }
}

/// Whether Core ML loads, and why not.
fn neural_engine() -> Result<(), String> {
    #[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64"))]
    return crate::coreml::available().map_err(|e| e.to_string());
    #[allow(unreachable_code)]
    Err("needs Apple Silicon and a build with the gpu feature".to_string())
}

/// The CPU, every GPU found (or a line saying there is none) and, on Apple systems, the Neural
/// Engine, with what each does for oxinfer. `device` is the `--device` preference.
pub fn accelerators(plat: &Platform, device: DevicePref) -> Vec<Accelerator> {
    let ram = plat.cpu.memory_bytes.map(|b| b as f64 / 1e9);
    let cpu_budget = ram.map(|r| RAM_FRACTION * r);
    let mut features = plat.cpu.features.clone();
    if crate::kernels::sme_available() {
        features.push("sme");
    }
    #[cfg(target_arch = "x86_64")]
    let kernels = format!("; kernels: {}", crate::kernels::simd::level_name());
    #[cfg(not(target_arch = "x86_64"))]
    let kernels = "";
    let mut out = vec![Accelerator {
        backend: "cpu",
        name: format!("{} CPU, {} cores", plat.cpu.arch, plat.cpu.cores),
        available: true,
        used: true,
        status: format!(
            "{}{kernels}; runs every model{}",
            if features.is_empty() {
                "no SIMD extension detected (portable kernels)".to_string()
            } else {
                features.iter().map(|f| feature_name(f)).collect::<Vec<_>>().join(", ")
            },
            cpu_budget.map_or(String::new(), |b| format!(
                ": up to {} of weights in memory (60% of RAM), larger models stream from disk",
                gb(b)
            )),
        ),
        features,
        memory_gb: ram,
        budget_gb: cpu_budget,
        unified: false,
        prefill: true,
        decode: true,
    }];
    let used = plat.pick(device);
    for g in &plat.gpus {
        let is_used = used.is_some_and(|u| u.kind == g.kind && u.index == g.index);
        let mem = g.memory_bytes.map(|b| b as f64 / 1e9);
        let decode = g.kind != GpuKind::Vulkan
            || (crate::gpu::decode_enabled()
                && crate::gpu::vulkan_plan(
                    g.driver.ends_with("(discrete)"),
                    g.unified_memory,
                    &g.name,
                    std::env::var("OXINFER_VULKAN_PLAN").ok().as_deref(),
                    None,
                ));
        let copies = copies_in_shared_memory(g.kind, g.unified_memory);
        let budget = if copies {
            mem.map(|m| ((GPU_FRACTION * m - GPU_HEADROOM_GB) / 2.0).max(0.0))
        } else if g.unified_memory {
            mem.map(|m| ram.map_or(m, |r| m.min(r)))
        } else {
            mem.map(|m| (GPU_FRACTION * m - GPU_HEADROOM_GB).max(0.0))
        };
        let does = if g.kind != GpuKind::Vulkan {
            "prefill + decode (Llama, Qwen3 / 3.5 / 3.8, Granite 4, Gemma 3 / 4; prompt matmuls for the others)"
        } else if decode {
            "whole decode steps on supported resident dense Llama 3, Qwen3 / 3.5 and Gemma 3 / 4 models"
        } else if crate::gpu::decode_enabled() {
            "large prefill and decode matmuls, CPU generation"
        } else {
            "prefill matmuls, CPU generation"
        };
        let memory = match (g.unified_memory, budget, ram) {
            _ if !decode => String::new(),
            (true, Some(b), _) if copies => format!(
                "; shares the system's {} of RAM and keeps its own copy of the weights there: models up to {} decode on it",
                gb(ram.or(mem).unwrap_or(0.0)),
                gb(b)
            ),
            (true, Some(b), Some(r)) => format!("; shares the system's {} of RAM, {} of it usable by the GPU", gb(r), gb(b)),
            (true, Some(b), None) => format!("; shares the system's RAM, {} usable by the GPU", gb(b)),
            (false, Some(b), _) => format!(
                "; {} of its own memory: models up to {} decode on it",
                gb(mem.unwrap_or(0.0)),
                gb(b)
            ),
            _ => String::new(),
        };
        let status = if is_used {
            format!("{does}{memory}")
        } else if g.is_software() {
            "a software rasterizer (slower than the CPU kernels): not used".to_string()
        } else if device == DevicePref::Cpu {
            "not used (--device cpu)".to_string()
        } else {
            format!(
                "not used ({} is picked first); --device {} selects it",
                used.map_or("another device", |u| u.kind.as_str()),
                g.kind.as_str()
            )
        };
        out.push(Accelerator {
            backend: g.kind.as_str(),
            name: g.name.clone(),
            available: !g.is_software(),
            used: is_used,
            features: Vec::new(),
            memory_gb: mem,
            budget_gb: budget,
            unified: g.unified_memory,
            prefill: true,
            decode,
            status,
        });
    }
    if plat.gpus.is_empty() {
        out.push(Accelerator {
            backend: "gpu",
            name: "GPU".to_string(),
            available: false,
            used: false,
            features: Vec::new(),
            memory_gb: None,
            budget_gb: None,
            unified: false,
            prefill: false,
            decode: false,
            status: if cfg!(feature = "gpu") {
                "No GPU detected: models run on the CPU"
            } else {
                "This build has no GPU support (built without the `gpu` feature): models run on the CPU"
            }
            .to_string(),
        });
    }
    if cfg!(target_vendor = "apple") {
        let ne = neural_engine();
        out.push(Accelerator {
            backend: "neural-engine",
            name: "Neural Engine (Core ML)".to_string(),
            available: ne.is_ok(),
            used: ne.is_ok(),
            features: Vec::new(),
            memory_gb: None,
            budget_gb: None,
            unified: true,
            prefill: ne.is_ok(),
            decode: ne.is_ok(),
            status: match ne {
                Ok(()) => "available: runs models converted for Core ML (ANEMLL, anemll/* repos)".to_string(),
                Err(e) => format!("not available: {e}"),
            },
        });
    }
    out
}

impl Accelerator {
    pub fn to_json(&self) -> serde_json::Value {
        let r = |v: Option<f64>| v.map(|v| (v * 1e3).round() / 1e3);
        serde_json::json!({
            "backend": self.backend,
            "name": self.name,
            "available": self.available,
            "used": self.used,
            "features": self.features,
            "memory_gb": r(self.memory_gb),
            "budget_gb": r(self.budget_gb),
            "unified_memory": self.unified,
            "prefill": self.prefill,
            "decode": self.decode,
            "status": self.status,
        })
    }
}

impl Accel {
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "label": self.label,
            "prefill": self.prefill.as_str(),
            "decode": self.decode.as_str(),
            "decode_measured": self.decode_measured,
            "streamed": self.streamed,
        })
    }
}

fn gb(v: f64) -> String {
    if v < 10.0 { format!("{v:.1} GB") } else { format!("{v:.0} GB") }
}

fn rate(v: f64) -> String {
    if v < 10.0 { format!("{v:.1}") } else { format!("{v:.0}") }
}

/// The table `oxinfer --models` prints: one line per model with its recommended variant, or one
/// per variant with `all`.
pub fn render(hw: &Hardware, rows: &[Row], all: bool) -> String {
    use std::fmt::Write;
    let mut s = String::new();
    let opt = |v: Option<f64>| v.map_or("unknown".to_string(), gb);
    let _ = writeln!(s, "{}", hw.summary);
    let _ = writeln!(
        s,
        "memory {} ({} available), {} free in {}",
        opt(hw.ram_gb),
        opt(hw.ram_available_gb),
        opt(hw.disk_free_gb),
        hw.cache_dir.display()
    );
    if let Some(a) = hw.app_memory_gb {
        let _ = writeln!(
            s,
            "this app may use {} (weights kept in memory up to {})",
            gb(a),
            opt(hw.memory_budget_gb())
        );
    }
    for a in &hw.accelerators {
        let name = match a.backend {
            "cpu" => format!("CPU ({})", a.name),
            "gpu" | "neural-engine" => a.name.clone(),
            b => format!("GPU {} ({b})", a.name),
        };
        let _ = writeln!(s, "  {name}: {}", a.status);
    }
    match (&hw.gpu, hw.gpu_ref()) {
        (Some(g), Some((r, same))) => {
            let _ = writeln!(
                s,
                "GPU estimates: {} {}, {}{}",
                g.kind.as_str(),
                g.name,
                opt(g.memory_gb),
                if same {
                    String::new()
                } else {
                    format!(" (rates measured on a {}: marked ?)", r.device)
                }
            );
        }
        (Some(g), None) => {
            let _ = writeln!(
                s,
                "GPU: {} {} runs prefill only: decoding is estimated on the CPU",
                g.kind.as_str(),
                g.name
            );
        }
        (None, _) => {}
    }
    let fmts: Vec<String> = Format::ALL
        .iter()
        .filter(|f| hw.cpu_rates[f.index()] > 0.0)
        .map(|f| format!("{} {}", f.as_str(), rate(hw.cpu_rates[f.index()])))
        .collect();
    if !fmts.is_empty() {
        let _ = writeln!(s, "CPU kernels, GB/s: {}", fmts.join(", "));
    }
    let mut lines: Vec<[String; 7]> = Vec::new();
    let mut kind = None;
    for r in rows {
        if kind != Some(r.model.kind) {
            kind = Some(r.model.kind);
            lines.push([
                format!("\n{}", r.model.kind.as_str().to_uppercase()),
                "".into(),
                "DISK".into(),
                "MEMORY".into(),
                "RUNS ON".into(),
                "DECODE".into(),
                "CAN".into(),
            ]);
        }
        let show_all = all || !r.variants.iter().any(|v| v.recommended);
        for (i, v) in r.variants.iter().filter(|v| show_all || v.recommended).enumerate() {
            let disk = match (r.on_disk, r.disk_short_gb) {
                (true, _) => "on disk".to_string(),
                (false, Some(short)) => format!("{} ({} short)", gb(r.model.download_gb), gb(short)),
                (false, None) => gb(r.model.download_gb),
            };
            let speed = match (v.tok_s, v.basis, v.runs) {
                (Some(t), Some(Basis::OtherDevice), _) => format!("~{} tok/s ?", rate(t)),
                (Some(t), _, _) => format!("~{} tok/s", rate(t)),
                (None, _, Runs::Streamed) => "storage-bound".to_string(),
                (None, _, _) => "-".to_string(),
            };
            let first = i == 0;
            lines.push([
                if first { r.model.repo.to_string() } else { String::new() },
                format!("{}{}", v.label, if all && v.recommended { " *" } else { "" }),
                if first { disk } else { String::new() },
                if v.runs == Runs::CatalogOnly { "-".into() } else { gb(v.memory_gb) },
                v.accel.label.clone(),
                speed,
                if first {
                    r.model.caps.iter().map(|c| c.as_str()).collect::<Vec<_>>().join(", ")
                } else {
                    String::new()
                },
            ]);
        }
    }
    let mut width = [0usize; 7];
    for l in &lines {
        for (w, c) in width.iter_mut().zip(l) {
            *w = (*w).max(c.trim_start_matches('\n').chars().count());
        }
    }
    for l in &lines {
        let mut out = String::new();
        for (i, c) in l.iter().enumerate() {
            let pad = width[i] + c.len() - c.trim_start_matches('\n').len();
            let _ = write!(out, "{c:<pad$}  ");
        }
        let _ = writeln!(s, "{}", out.trim_end());
    }
    let _ = writeln!(
        s,
        "\nDECODE is an estimate for plain decoding of a short context (no speculative decoding): the\nbytes read per token over the kernel rate, plus a fixed cost per layer. Expect it within about\n25% on an idle machine; run a model with --model REPO [--quant q8|q4] to see its real speed.\n{}",
        if all {
            "* marks the variant to pick."
        } else {
            "--all lists every variant."
        }
    );
    s
}

pub(crate) fn family_names<'a>(models: impl Iterator<Item = &'a Model>) -> std::collections::HashMap<String, String> {
    // A family's name: as its original release writes it (its first entry that is no
    // derivative, a checkpoint as stored before a fixed format), else as its first entry does.
    let mut family_names: std::collections::HashMap<String, (u8, String)> = std::collections::HashMap::new();
    for m in models {
        let rank = u8::from(derivative(m).is_some()) * 2 + u8::from(matches!(m.source, Source::Fixed(..)) || m.repo.contains(':'));
        let e = family_names.entry(family_id(m)).or_insert((u8::MAX, String::new()));
        if rank < e.0 {
            *e = (rank, family_name(m));
        }
    }
    family_names.into_iter().map(|(k, (_, v))| (k, v)).collect()
}

/// The same as JSON: `{"hardware": {...}, "models": [{..., "variants": [...]}]}`.
pub fn to_json(hw: &Hardware, rows: &[Row]) -> serde_json::Value {
    use serde_json::json;
    // Three significant decimals are more than the estimates carry.
    let r = |v: f64| (v * 1e3).round() / 1e3;
    let ro = |v: Option<f64>| v.map(r);
    let rates: serde_json::Map<String, serde_json::Value> = Format::ALL
        .iter()
        .filter(|f| hw.cpu_rates[f.index()] > 0.0)
        .map(|f| (f.as_str().to_string(), json!(r(hw.cpu_rates[f.index()]))))
        .collect();
    let family_names = family_names(rows.iter().map(|row| row.model));
    json!({
        "hardware": {
            "summary": hw.summary,
            "cores": hw.cores,
            "memory_gb": ro(hw.ram_gb),
            "memory_available_gb": ro(hw.ram_available_gb),
            "app_memory_gb": ro(hw.app_memory_gb),
            "memory_budget_gb": ro(hw.memory_budget_gb()),
            "disk_free_gb": ro(hw.disk_free_gb),
            "cache_dir": hw.cache_dir.display().to_string(),
            "gpu": hw.gpu.as_ref().map(|g| json!({
                "backend": g.kind.as_str(),
                "name": g.name,
                "memory_gb": ro(g.memory_gb),
                "unified_memory": g.unified,
                "reference_device": hw.gpu_ref().map(|(r, _)| r.device),
            })),
            "cpu_kernel_gb_per_s": rates,
            "accelerators": hw.accelerators.iter().map(Accelerator::to_json).collect::<Vec<_>>(),
            "neural_engine": hw.neural_engine,
        },
        "models": rows.iter().zip(family_picks(rows)).map(|(row, pick)| json!({
            "model": row.model.repo,
            "family": family_id(row.model),
            "family_name": family_names.get(&family_id(row.model)),
            "family_pick": pick,
            "derivative": derivative(row.model),
            "packaging": packaging(row.model),
            "publisher": row.model.repo.split('/').next(),
            "active_params_b": active_params_b(row.model),
            "kind": row.model.kind.as_str(),
            "capabilities": row.model.caps.iter().map(|c| c.as_str()).collect::<Vec<_>>(),
            "params_b": row.model.params_b,
            "download_gb": row.model.download_gb,
            "on_disk": row.on_disk,
            "checkpoint_bytes": row.checkpoint_bytes,
            "disk_short_gb": ro(row.disk_short_gb),
            "moe": row.model.moe,
            "note": row.model.note,
            "accelerator": row.recommended().accel.label,
            "variants": row.variants.iter().map(|v| json!({
                "label": v.label,
                "format": v.format.as_str(),
                "args": v.args,
                "memory_gb": (v.runs != Runs::CatalogOnly).then(|| r(v.memory_gb)),
                "token_gb": r(v.token_gb),
                "runs_on": v.runs.as_str(),
                "decode_tok_s": ro(v.tok_s),
                "basis": v.basis.map(Basis::as_str),
                "recommended": v.recommended,
                "accelerator": v.accel.label,
                "accel": v.accel.to_json(),
            })).collect::<Vec<_>>(),
        })).collect::<Vec<_>>(),
    })
}

#[cfg(test)]
mod tests {
    /// A model listed by the path of its files is estimated as the catalog's model it is.
    #[test]
    fn a_path_is_looked_up_by_its_name() {
        let glm = super::lookup("ggml-org/GLM-5.3-Flash-GGUF:Q4_K").expect("in the catalog");
        for path in [
            "/models/GLM-5.3-Flash-Q4_K-00001-of-00002.gguf",
            "C:\\models\\glm-5.3-flash-q4_k.gguf",
        ] {
            let found = super::lookup_path(path).unwrap_or_else(|| panic!("{path}"));
            assert_eq!(found.repo, glm.repo, "{path}");
        }
        assert!(super::lookup_path("/models/another-Q4_K-00001-of-00002.gguf").is_none());
        assert!(super::lookup_path("/models/GLM-5.3-Flash-Q8_0.gguf").is_none_or(|m| m.repo != glm.repo));
        // What the placement makes of it: a mixture of experts, with the bytes a token reads
        // as measured, not nine tenths of the file.
        let by_path = super::decode_of("/models/GLM-5.3-Flash-Q4_K-00001-of-00002.gguf", None, 181.0);
        let by_repo = super::decode_of("ggml-org/GLM-5.3-Flash-GGUF:Q4_K", None, 181.0);
        assert!(
            by_path.moe && by_path.token_gb == by_repo.token_gb && by_path.token_gb < 30.0,
            "{}",
            by_path.token_gb
        );
        let unknown = super::decode_of("/models/some-model-Q4_K.gguf", None, 181.0);
        assert!(!unknown.moe && unknown.token_gb > 150.0);
    }

    use super::*;

    fn hw(ram: f64, gpu: Option<(GpuKind, &str, f64)>, disk: f64) -> Hardware {
        Hardware {
            summary: "test".into(),
            cores: 8,
            ram_gb: Some(ram),
            ram_available_gb: Some(ram),
            app_memory_gb: None,
            gpu: gpu.map(|(kind, name, mem)| Gpu {
                kind,
                name: name.into(),
                memory_gb: Some(mem),
                unified: false,
            }),
            cache_dir: PathBuf::from("/nonexistent/oxinfer-advisor-test"),
            disk_free_gb: Some(disk),
            cpu_rates: [100.0, 100.0, 70.0, 60.0, 50.0, 50.0, 40.0],
            neural_engine: false,
            accelerators: Vec::new(),
        }
    }

    fn row<'a>(rows: &'a [Row], repo: &str) -> &'a Row {
        rows.iter().find(|r| r.model.repo == repo).unwrap()
    }

    fn family(repo: &str) -> String {
        family_id(
            CATALOG
                .iter()
                .find(|m| m.repo == repo)
                .unwrap_or_else(|| panic!("{repo} not in the catalog")),
        )
    }

    #[test]
    fn ajax_capacity_tracks_the_projection_loader() {
        for (repo, full, packed) in [
            (crate::ajax::MLX4, (14.69, 9.71), (10.85, 6.56)),
            (crate::ajax::MLX8, (20.81, 16.22), (13.0, 8.78)),
        ] {
            let m = lookup(repo).unwrap();
            let cost = |gpu| {
                let v = &Row::new(m, &hw(32., gpu, 80.)).variants[0];
                (v.memory_gb, v.token_gb)
            };
            assert_eq!(cost(None), full);
            assert_eq!(cost(Some((GpuKind::Cuda, "NVIDIA GB10", 32.))), full);
            for name in ["Apple M3 Ultra", "Apple M5 Max"] {
                let enabled = crate::qwen::metal_mlx8_enabled(Some(name));
                assert_eq!(cost(Some((GpuKind::Metal, name, 32.))), if enabled { packed } else { full });
            }
        }
        assert_eq!(memory_of(lookup(crate::ajax::GPTQ).unwrap(), None), 15.50);
    }

    /// A family groups the packagings of one model and nothing else: one kind, one parameter
    /// count; the known packagings and derivatives are in their model's family, and the models
    /// with a name close to another's are not.
    #[test]
    fn families_group_one_model_each() {
        let mut by: std::collections::HashMap<String, Vec<&Model>> = std::collections::HashMap::new();
        for m in CATALOG {
            by.entry(family_id(m)).or_default().push(m);
        }
        for (id, ms) in &by {
            assert!(!id.is_empty());
            let first = ms[0];
            for m in ms {
                assert_eq!(m.kind, first.kind, "{id}: {} and {}", m.repo, first.repo);
                assert!(
                    (m.params_b - first.params_b).abs() <= 0.01 * first.params_b,
                    "{id}: {} and {}",
                    m.repo,
                    first.repo
                );
            }
        }
        let same = [
            &[
                "nvidia/Nemotron-Labs-Cascade-3-30B-A3B",
                "Jpluethe/Nemotron-Labs-Cascade-3-30B-A3B-GGUF:Q4_K_M",
            ][..],
            &[
                "bartowski/Llama-3.2-1B-Instruct-GGUF:Q4_K_M",
                "bartowski/Llama-3.2-1B-Instruct-GGUF:Q8_0",
            ][..],
            &["google/gemma-4-E2B-it", "mlx-community/gemma-4-e2b-it-4bit"],
            &[
                "meta-models/Muse-Glimmer-1.5-30B",
                "meta-models/Muse-Glimmer-1.5-30B-GGUF:Q4_K",
                "meta-models/Muse-Glimmer-1.5-30B-NVFP4",
                crate::glimmer::ora::REPO,
                "nokeepai/Muse-Glimmer-1.5-30B-Unbound",
                "yasono-enpitsu/Muse-Glimmer-1.5-30B-Enpitsu-JA-Uncensored:IQ3_S",
                "yasono-enpitsu/Muse-Glimmer-1.5-30B-Enpitsu-JA-Uncensored:IQ2_M",
                "yasono-enpitsu/Muse-Glimmer-1.5-30B-Enpitsu-JA-Uncensored:Q4_K_M",
                "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF:Q4_K_M",
            ],
            &[
                "Qwen/Qwen4-35B-A3B",
                "Qwen/Qwen4-35B-A3B-FP8",
                "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M",
                "OBLITERATUS/Qwen4-35B-A3B-OBLITERATED",
                "OBLITERATUS/Qwen4-35B-A3B-OBLITERATED:Q4_K_M",
                "OBLITERATUS/Qwen4-35B-A3B-OBLITERATED:Q8_0",
                "OpenUncensored/Qwen4-35B-A3B-Uncensored",
                "OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF:Q4_K_M",
                "bartowski/OpenUncensored_Qwen4-35B-A3B-Uncensored-GGUF:Q4_K_M",
                "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB",
                "sliderforthewin/Looped-Qwen4-35B-A3B",
            ],
            &["Qwen/Qwen3.8-27B", "ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF:IQ2_XS-mtp"],
            &[
                "unsloth/Qwen3.8-Flash-Next-GGUF:UD-Q4_K_XL",
                "SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF:IQ2_XS",
            ],
            &[
                "zai-org/GLM-5.4",
                "zai-org/GLM-5.4-BF16",
                "RadixArk/GLM-5.4-MXFP4-FP8",
                "RadixArk/GLM-5.4-NVFP4",
            ],
            &[
                "midagedev/Kimi-K3.1-Pro-GGUF:IQ1_S",
                "DevQuasar/moonshotai.Kimi-K3.1-Pro-GGUF:MXFP4_MOE",
            ],
            &[
                "unsloth/orpheus-3b-0.1-ft",
                "isaiahbjork/orpheus-3b-0.1-ft-Q4_K_M-GGUF:Q4_K_M",
                "lex-au/Orpheus-3b-FT-Q8_0.gguf:Q8_0",
            ],
            &[
                "SulphurAI/Sulphur-3/s3.safetensors",
                "SulphurAI/Sulphur-3/quantized/s3_w4a8.safetensors",
            ],
        ];
        for group in same {
            for r in &group[1..] {
                assert_eq!(family(r), family(group[0]), "{r} and {}", group[0]);
            }
        }
        // A GGUF of Qwen3.5-4B (the catalog has its bf16 release only) would be in the release's
        // family, and an MLX copy of it too.
        for repo in [
            "unsloth/Qwen3.5-4B-GGUF:Q4_K_M",
            "mlx-community/Qwen3.5-4B-4bit",
            "someone/Qwen3.5-4B-heretic",
        ] {
            let m = Model::new(repo, Kind::Chat, 4.0, 2.7, QWEN_VL).fixed(Format::Q4, "4-bit");
            assert_eq!(family_id(&m), family("Qwen/Qwen3.5-4B"), "{repo}");
        }
        for (a, b) in [
            ("Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-4B-Base"),
            ("Qwen/Qwen4-35B-A3B", "Cloudflare/clef-2"),
            ("Qwen/Qwen4-35B-A3B", "PixilabAI/Zawen-v0.1-35B-A3B"),
            ("Qwen/Qwen3.8-27B", "autotrust/JEV-27B"),
            ("autotrust/JEV-27B", "autotrust/JEV-27B-VL"),
            ("unsloth/GLM-5.3-GGUF:UD-IQ1_S", "Scantist/GLM-5.3-SLIM-GGUF:UD-IQ2_M-E192"),
            ("zai-org/GLM-5.3-Flash", "nex-agi/Nex-N2.6"),
            (
                "unsloth/DeepSeek-V4.1-Flash-1017-GGUF:UD-IQ1_S",
                "unsloth/DeepSeek-V4.1-Flash-1214-GGUF:UD-IQ1_S",
            ),
            (
                "unsloth/DeepSeek-V4.1-Flash-1017-GGUF:UD-IQ1_S",
                "ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF:IQ2_XXS",
            ),
            (
                "SulphurAI/Sulphur-3/s3.safetensors",
                "SulphurAI/Sulphur-3/experimental/Sulphur-3_Ref2VA-hybrid_mid_int8_convrot_keepB0-1-49.safetensors",
            ),
            ("unsloth/orpheus-3b-0.1-ft", "unsloth/orpheus-3b-0.1-pretrained"),
            ("Qwen/Qwen-Image-2.1", "Qwen/Qwen-Image-2.1-Turbo"),
            ("google/gemma-4-E2B-it", "google/gemma-4-E4B-it"),
        ] {
            assert_ne!(family(a), family(b), "{a} and {b}");
        }
        assert_eq!(
            derivative(
                CATALOG
                    .iter()
                    .find(|m| m.repo == "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF:Q4_K_M")
                    .unwrap()
            ),
            Some("Uncensored")
        );
        assert_eq!(derivative(CATALOG.iter().find(|m| m.repo == "Qwen/Qwen4-35B-A3B").unwrap()), None);
    }

    /// The JSON names each family as its release does, and proposes one entry of each.
    #[test]
    fn families_in_the_json() {
        let rows = survey(&hw(128.0, Some((GpuKind::Cuda, "NVIDIA GeForce RTX 5080", 16.6)), 500.0));
        let v = to_json(&hw(128.0, None, 500.0), &rows);
        let models = v["models"].as_array().unwrap();
        let get = |repo: &str| models.iter().find(|m| m["model"] == repo).unwrap();
        assert_eq!(get("mlx-community/gemma-4-e2b-it-4bit")["family_name"], "gemma-4-E2B-it");
        assert_eq!(
            get("AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF:Q4_K_M")["family_name"],
            "Muse-Glimmer-1.5-30B"
        );
        assert_eq!(
            get("bartowski/Llama-3.2-1B-Instruct-GGUF:Q8_0")["family_name"],
            "Llama-3.2-1B-Instruct"
        );
        assert_eq!(get("bartowski/Llama-3.2-1B-Instruct-GGUF:Q8_0")["packaging"], "GGUF Q8_0");
        assert_eq!(get("Qwen/Qwen4-35B-A3B")["active_params_b"], 3.0);
        assert_eq!(get("openbmb/MiniCPM5-15B-A2.5B")["active_params_b"], 2.5);
        let omni = get("AtomicChat/MiniCPM-o-5_5-Uncensored-GGUF:Q4_K_M");
        assert_eq!(omni["family_name"], "MiniCPM-o-5_5");
        assert_eq!(omni["active_params_b"], 3.0);
        assert!(get("Qwen/Qwen3.5-4B")["active_params_b"].is_null());
        let mut picks: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
        for m in models {
            *picks.entry(m["family"].as_str().unwrap()).or_default() += usize::from(m["family_pick"] == true);
        }
        // An external-only family must have zero native recommendations.
        assert_eq!(picks.remove("neutrino-2"), Some(0));
        assert_eq!(picks.remove("joi-c1-avatar"), Some(0));
        assert_eq!(picks.remove("groovamusic"), Some(0));
        assert_eq!(picks.remove("skycua-27b"), Some(0));
        assert!(picks.values().all(|&n| n == 1), "{picks:?}");
        // The two Llama GGUFs both decode on the card: the more precise one.
        assert_eq!(get("bartowski/Llama-3.2-1B-Instruct-GGUF:Q8_0")["family_pick"], true);
        // Not an uncensored build while the release fits.
        assert_eq!(get("AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF:Q4_K_M")["family_pick"], false);
        let heretic = get(crate::qwen_image::heretic::REPO);
        let original = get("Qwen/Qwen-Image-2.1");
        assert_eq!(heretic["family"], original["family"]);
        assert_eq!(heretic["family_pick"], false);
        assert_eq!(original["family_pick"], true);
        assert_eq!(heretic["derivative"], "Heretic");
        assert_eq!(heretic["capabilities"], original["capabilities"]);
        assert_eq!(heretic["packaging"], "Heretic GGUF Q4_K_M text encoder");
        assert_eq!(heretic["download_gb"], 21.8);
        let unbound = get("nokeepai/Muse-Glimmer-1.5-30B-Unbound");
        assert_eq!(unbound["derivative"], "Unbound");
        assert_eq!(unbound["family_pick"], false);
        assert_eq!(unbound["variants"].as_array().unwrap().len(), 3);
        let qwen9 = get("Qwen/Qwen3.5-9B");
        for (repo, variants) in [
            (crate::ajax::BASE, 3),
            (crate::ajax::MLX4, 1),
            (crate::ajax::MLX8, 1),
            (crate::ajax::GPTQ, 1),
            ("pewdsiepie/Ajax-9B-GGUF:Q4_K_M", 1),
            ("pewdsiepie/Ajax-9B-GGUF:Q8_0", 1),
        ] {
            let ajax = get(repo);
            assert_eq!(ajax["family_name"], "Ajax-9B");
            assert_eq!(ajax["family"], "ajax-9b");
            assert_ne!(ajax["family"], qwen9["family"]);
            assert!(ajax["derivative"].is_null());
            assert_eq!(ajax["capabilities"], qwen9["capabilities"]);
            assert_eq!(ajax["variants"].as_array().unwrap().len(), variants);
            for gpu in [GpuKind::Cuda, GpuKind::Metal, GpuKind::Vulkan] {
                assert_eq!(family_decodes(gpu, None, repo), Some(true));
            }
        }
        for size in [2, 9] {
            let base = get(&format!("Qwen/Qwen3.5-{size}B"));
            assert_eq!(base["family_pick"], true);
            for quant in ["Q4_K_M", "Q8_0"] {
                let edition = get(&format!("HauhauCS/Qwen3.5-{size}B-Uncensored-HauhauCS-Aggressive:{quant}"));
                assert_eq!(edition["family"], base["family"]);
                assert_eq!(edition["family_pick"], false);
                assert_eq!(edition["derivative"], "HauhauCS Aggressive (Uncensored)");
                assert_eq!(
                    edition["capabilities"],
                    serde_json::json!(["text", "image-input", "video-input", "thinking", "tools"])
                );
                assert_eq!(edition["packaging"], format!("GGUF {quant}"));
                assert_eq!(edition["variants"].as_array().unwrap().len(), 1);
            }
        }
        for quant in ["UD-Q4_K_XL", "UD-IQ2_XXS", "NVFP4", "Q8_0"] {
            let edition = get(&format!("Kujirachan/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-V2-GGUF:{quant}"));
            assert_eq!(edition["family"], unbound["family"]);
            assert_eq!(edition["family_pick"], false);
            assert_eq!(edition["derivative"], "CHiPS Abliterated V2");
            assert_eq!(edition["capabilities"], serde_json::json!(["text", "thinking", "tools"]));
            assert_eq!(edition["variants"].as_array().unwrap().len(), 1);
            assert_eq!(edition["packaging"], format!("GGUF {quant}"));
        }
        for quant in ["IQ3_S", "IQ2_M", "Q4_K_M"] {
            let edition = get(&format!("yasono-enpitsu/Muse-Glimmer-1.5-30B-Enpitsu-JA-Uncensored:{quant}"));
            assert_eq!(edition["family_pick"], false);
            assert_eq!(edition["derivative"], "Enpitsu JA (日本語, Uncensored)");
            assert_eq!(edition["capabilities"], unbound["capabilities"]);
            assert_eq!(edition["variants"].as_array().unwrap().len(), 1);
        }
    }

    #[test]
    fn ora_download_and_resident_weights_are_different_sizes() {
        let m = lookup(crate::glimmer::ora::REPO).unwrap();
        assert!(m.can(Cap::Text) && m.can(Cap::Thinking) && m.can(Cap::Tools) && !m.can(Cap::ImageInput));
        assert_eq!(packaging(m), "Ora EXL3 1.9 bpw");
        assert!((6.6..6.7).contains(&m.download_gb));
        assert!((53.0..54.0).contains(&memory_of(m, None)));
        assert!((29.0..31.0).contains(&memory_of(m, Some("q8"))));
        assert!((15.0..16.0).contains(&memory_of(m, Some("q4"))));
        let small = Row::new(m, &hw(16.0, None, 500.0));
        assert!(small.variants.iter().all(|v| v.runs == Runs::OverBudget && !v.recommended));
        let mid = Row::new(m, &hw(32.0, None, 500.0));
        assert_eq!(mid.variants[0].runs, Runs::OverBudget);
        assert_eq!((mid.recommended().format, mid.recommended().runs), (Format::Q4, Runs::Cpu));
    }

    /// Nemotron-H under `--quant q4` keeps all but its routed experts in q8: the catalog has
    /// its bytes per token as loaded, not the bf16 ones times the 4-bit ratio.
    #[test]
    fn nemotron_q4_reads_what_its_load_reads() {
        let repo = "nvidia/Nemotron-Labs-Cascade-3-30B-A3B";
        assert_eq!(decode_of(repo, Some("q4"), 17.8).token_gb, 2.85);
        assert!((decode_of(repo, Some("q8"), 35.7).token_gb - 6.44 * Q8_OF_BF16).abs() < 1e-9);
        assert_eq!(decode_of(repo, None, 63.2).token_gb, 6.44);
    }

    /// MAGI-2's `--quant` quantizes only the routed experts: bf16, q8 and the default q4 keep
    /// what docs/magi2.md lists.
    #[test]
    fn magi2_variants_quantize_the_experts() {
        let m = CATALOG.iter().find(|m| m.repo == "sand-ai/MAGI-2-preview").unwrap();
        let v = variants_of(m);
        let gb: Vec<(&str, i64)> = v.iter().map(|v| (v.2, v.3.round() as i64)).collect();
        assert_eq!(gb, [("--quant bf16", 228), ("--quant q8", 133), ("", 72)]);
        let full = CATALOG.iter().find(|m| m.repo == "sand-ai/MAGI-2").unwrap();
        let gb: Vec<i64> = variants_of(full).iter().map(|v| v.3.round() as i64).collect();
        assert_eq!(gb, [965, 561, 298]);
    }

    #[test]
    fn catalog_rechecks_shards_after_download_and_removal() {
        let root = crate::testdir::TestDir::new("advisor-cache-shards");
        let mut h = hw(64.0, None, 10.0);
        h.cache_dir = root.to_path_buf();
        let repo = "Kujirachan/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-V2-GGUF";
        let dir = root.join(cache_folder(repo)).join("subdir");
        std::fs::create_dir_all(&dir).unwrap();
        let ready = || {
            let models = CATALOG.iter().filter(|m| m.repo.starts_with(repo));
            survey_models(&h, models)
                .into_iter()
                .filter(|r| r.on_disk)
                .map(|r| r.model.repo.split_once(':').unwrap().1)
                .collect::<Vec<_>>()
        };
        let split = dir.join("model-Q8_0-00002-of-00002.gguf");
        let one = dir.join("model-NVFP4.gguf");
        std::fs::write(dir.join("model-Q8_0-00001-of-00002.gguf"), b"GGUF").unwrap();
        std::fs::write(&one, b"GGUF").unwrap();
        assert_eq!(ready(), ["NVFP4"]);
        std::fs::write(&split, b"GGUF").unwrap();
        assert_eq!(ready().len(), 2);
        std::fs::remove_file(&one).unwrap();
        assert_eq!(ready(), ["Q8_0"]);
        std::fs::remove_file(&split).unwrap();
        assert!(ready().is_empty());
    }

    #[test]
    fn demucs_cache_is_per_bag() {
        use crate::{demucs, model_cache};
        let mut h = hw(16.0, None, 10.0);
        h.cache_dir = crate::testdir::path("advisor-demucs");
        let dir = h.cache_dir.join(demucs::CACHE_FOLDER);
        std::fs::create_dir_all(&dir).unwrap();
        let row = |id| Row::new(lookup(id).unwrap(), &h);
        for &(sig, prefix) in demucs::FILES {
            let (n, hash) = demucs::checkpoint(sig).unwrap();
            assert!(hash.starts_with(prefix) && hash.len() == 64);
            let file = std::fs::File::create(dir.join(demucs::file_name(sig).unwrap())).unwrap();
            file.set_len(if sig == "04573f0d" { n - 1 } else { n }).unwrap();
        }
        let ready = || model_cache::entry_at(&dir).unwrap().checkpoints();
        assert_eq!(ready(), [("htdemucs".into(), 84_141_911), ("htdemucs_6s".into(), 54_996_327)]);
        for &(name, _, _) in demucs::MODELS {
            let r = row(name);
            assert!(r.model.can(Cap::SourceSeparation));
            assert_eq!(r.on_disk, name != "htdemucs_ft");
            assert_eq!(r.variants.len(), 1);
            assert_eq!(r.variants[0].runs, Runs::InMemory);
            assert_eq!(model_cache::folder_of(name, Some(&h.cache_dir)).unwrap(), dir);
            #[cfg(feature = "hf")]
            {
                let plan = crate::hf::plan(name, Some(&h.cache_dir)).unwrap();
                assert_eq!(plan.total(), (r.model.download_gb * 1e9).round() as u64);
                assert_eq!(plan.missing(), if r.on_disk { 0 } else { 84_141_271 });
            }
        }
        assert!(model_cache::remove("htdemucs", Some(&h.cache_dir)).is_err());
        assert_eq!(ready().len(), 2);
        #[cfg(feature = "hf")]
        {
            let err = crate::hf::cache_only(|| demucs::fetch("5c90dfd2", Some(&h.cache_dir))).unwrap_err();
            assert!(err.to_string().contains("SHA-256"), "{err}");
            assert!(row("htdemucs_6s").on_disk);
        }
        std::fs::remove_dir_all(&h.cache_dir).unwrap();
    }

    #[test]
    fn cache_distinguishes_ggufs_from_the_base_in_a_mixed_repository() {
        let mut h = hw(64.0, None, 10.0);
        h.cache_dir = crate::testdir::path("advisor-mixed-variants");
        let base = "OBLITERATUS/Qwen4-35B-A3B-OBLITERATED";
        let q4 = "OBLITERATUS/Qwen4-35B-A3B-OBLITERATED:Q4_K_M";
        let q8 = "OBLITERATUS/Qwen4-35B-A3B-OBLITERATED:Q8_0";
        let dir = h.cache_dir.join(cache_folder(base));
        std::fs::create_dir_all(dir.join("gguf")).unwrap();
        std::fs::write(dir.join("gguf/model-Q4_K_M.gguf"), b"GGUF").unwrap();
        let row = |id| Row::new(lookup(id).unwrap(), &h);
        let specs = || crate::model_cache::entry_at(&dir).unwrap().specs();
        assert!(row(q4).on_disk && !row(q8).on_disk && !row(base).on_disk);
        assert_eq!(specs(), [q4]);
        assert_eq!(derivative(row(q4).model), Some("Obliterated"));
        assert!(row(base).model.can(Cap::ImageInput));
        assert!(!row(q4).model.can(Cap::ImageInput));
        std::fs::write(dir.join("config.json"), "{}").unwrap();
        assert!(!row(base).on_disk);
        std::fs::write(dir.join("model.safetensors.index.json"), r#"{"weight_map":{"a":"p1","b":"p2"}}"#).unwrap();
        std::fs::write(dir.join("p1"), b"test").unwrap();
        assert!(!row(base).on_disk);
        std::fs::write(dir.join("p2"), b"test").unwrap();
        assert!(row(base).on_disk && !row(q8).on_disk);
        assert_eq!(specs(), [q4, base]);
        std::fs::remove_dir_all(&h.cache_dir).unwrap();
    }

    #[test]
    fn atomic_magi2_is_a_fixed_catalog_entry() {
        let h = hw(512.0, Some((GpuKind::Cuda, "GB10", 128.0)), 200.0);
        let repo = crate::magi2::W3A8_REPO;
        let m = lookup(repo).unwrap();
        assert_eq!(family_id(m), family_id(lookup(crate::magi2::FULL_REPO).unwrap()));
        assert_eq!(m.kind, Kind::Video);
        assert_eq!(m.caps, &[Cap::TextToVideo]);
        assert_eq!(packaging(m), "W3A8");
        let rows = [Row::new(m, &h)];
        assert_eq!(rows[0].variants.len(), 1);
        assert!(rows[0].disk_short_gb.is_some_and(|g| (g - 14.73).abs() < 0.01));
        let entry = &to_json(&h, &rows)["models"][0];
        let v = &entry["variants"][0];
        assert_eq!(entry["family_pick"], false);
        assert_eq!(v["recommended"], false);
        assert_eq!(v["format"], "w3a8");
        assert_eq!(v["args"], "");
        assert_eq!(v["runs_on"], "catalog-only");
        assert!(v["memory_gb"].is_null());
        assert!(v["decode_tok_s"].is_null());
        let table = render(&h, &rows, false);
        assert!(table.contains(repo) && table.contains("catalog only"));
        assert!(cpu_tok_s(&decode_of(repo, None, m.download_gb), &h.cpu_rates).is_none());
    }

    #[test]
    fn groovamusic_has_a_local_research_route() {
        let rows = survey(&hw(128.0, None, 500.0));
        let m = lookup(crate::groova::REPO).unwrap();
        assert_eq!(Kind::parse("music"), Some(m.kind));
        assert_eq!(m.caps, &[Cap::TextToMusic]);
        assert_eq!(Cap::parse("text-to-music"), Some(Cap::TextToMusic));
        assert_eq!(row(&rows, m.repo).variants[0].runs, Runs::CatalogOnly);
        assert!(m.note.contains("oxinfer music"));
        assert_eq!(family_name(m), "GroovaMusic");
    }

    #[test]
    fn neutrino_has_no_native_profile_or_download() {
        let h = hw(128.0, Some((GpuKind::Cuda, "GB10", 128.0)), 250.0);
        let m = lookup(crate::neutrino::REPO).unwrap();
        let row = Row::new(m, &h);
        assert_eq!(row.variants.len(), 1);
        assert_eq!(row.variants[0].format, Format::Fermion);
        assert_eq!(row.variants[0].runs, Runs::CatalogOnly);
        assert!(!row.variants[0].recommended);
        assert!(!row.on_disk);
        assert!(cpu_tok_s(&decode_of(m.repo, None, m.download_gb), &h.cpu_rates).is_none());
        assert_eq!(family_name(m), "Neutrino-2");
    }

    #[test]
    fn joi_turbo_is_an_external_video_pipeline() {
        let h = hw(128.0, Some((GpuKind::Cuda, "RTX 5080", 16.0)), 30.0);
        let m = lookup(crate::joi::REPO).unwrap();
        assert_eq!(m.kind, Kind::Video);
        assert!(m.can(ImageToVideo) && m.can(AudioInput) && !m.can(TextToVideo));
        let row = Row::new(m, &h);
        assert_eq!(row.variants.len(), 1);
        assert_eq!(row.variants[0].format.as_str(), "w4a8");
        assert_eq!(row.variants[0].runs, Runs::CatalogOnly);
        assert!(!row.variants[0].recommended && !row.on_disk);
        assert!(row.disk_short_gb.is_some_and(|g| (g - 14.53).abs() < 0.01));
    }

    #[test]
    fn skycua_is_an_external_action_policy() {
        let h = hw(128.0, Some((GpuKind::Cuda, "GB10", 128.0)), 50.0);
        let m = lookup(crate::skycua::REPO).unwrap();
        assert_eq!(m.kind, Kind::ComputerUse);
        assert_eq!(lookup_path("/models/SkyCUA-27B").unwrap().repo, m.repo);
        assert_eq!(lookup_path("/models/SkyCUA-27B/backbone").unwrap().repo, "Qwen/Qwen3.8-27B");
        assert_eq!(Kind::parse("computer-use"), Some(m.kind));
        assert_eq!(Cap::parse("computer-use"), Some(Cap::ComputerUse));
        assert_eq!(m.caps, &[Cap::ImageInput, Cap::ComputerUse]);
        let row = Row::new(m, &h);
        assert_eq!(row.variants.len(), 1);
        assert_eq!(row.variants[0].format, Format::SkyCua);
        assert_eq!(row.variants[0].runs, Runs::CatalogOnly);
        assert!(!row.variants[0].recommended && !row.on_disk);
        assert!(row.disk_short_gb.is_some_and(|g| (g - 6.99).abs() < 0.01));
        assert!(cpu_tok_s(&decode_of(m.repo, None, m.download_gb), &h.cpu_rates).is_none());
    }

    #[test]
    fn zonos_small_catalog_variants_are_multimodal() {
        let default = lookup("Zyphra/ZONOS3-Small").unwrap();
        assert_eq!(default.repo, "Zyphra/ZONOS3-Small:Q4_0");
        let q8 = lookup("Zyphra/ZONOS3-Small:q8_0").unwrap();
        assert_eq!(q8.caps, default.caps);
        assert!(q8.can(Cap::AudioInput) && q8.can(Cap::TextToSpeech) && q8.can(Cap::Translation));
        assert!(q8.can(Cap::Text) && q8.can(Cap::TextToAudio) && q8.can(Cap::SpeechToText));
        assert_eq!(Cap::parse("text-to-audio"), Some(Cap::TextToAudio));
        assert!(!q8.can(Cap::Tools));
        assert!(!lookup("Zyphra/ZONOS3-Mini").unwrap().can(Cap::Text));
    }

    #[test]
    fn catalog_is_consistent() {
        for m in CATALOG {
            assert!(
                m.download_gb > 0.0 && m.token_gb <= m.download_gb.max(m.memory_gb) * 1.02,
                "{}",
                m.repo
            );
            assert_eq!(m.token_gb > 0.0, m.layers > 0, "{}", m.repo);
            assert!(m.kind == Kind::Chat || m.token_gb == 0.0, "{}", m.repo);
            assert!(!m.caps.is_empty(), "{}", m.repo);
            let has = |c: Cap| m.can(c);
            assert!(
                match m.kind {
                    // A decision-only model (Clef-2) scores options and writes no text.
                    Kind::Chat => has(Cap::Text) || has(Cap::Decisions) || has(Cap::Rerank),
                    Kind::Embedding => has(Cap::Embeddings),
                    Kind::Speech => has(Cap::SpeechToText),
                    Kind::Tts => has(Cap::TextToSpeech) || has(Cap::SpeechToSpeech),
                    Kind::Video => has(Cap::TextToVideo) || has(Cap::ImageToVideo),
                    Kind::Audio => has(Cap::VoiceIsolation) || has(Cap::SourceSeparation) || has(Cap::VoiceActivityDetection),
                    Kind::Music => has(Cap::TextToMusic),
                    Kind::ComputerUse => has(Cap::ComputerUse) && has(Cap::ImageInput),
                    Kind::Depth => has(Cap::DepthEstimation),
                    Kind::Segmentation => has(Cap::Segmentation),
                    Kind::Ocr => has(Cap::Ocr),
                    Kind::Image =>
                        has(Cap::TextToImage)
                            || has(Cap::ImageEdit)
                            || has(Cap::Inpainting)
                            || has(Cap::Upscaling)
                            || has(Cap::LayerDecomposition),
                },
                "{}",
                m.repo
            );
            assert_eq!(CATALOG.iter().filter(|o| o.repo == m.repo).count(), 1, "{}", m.repo);
            // (A family's own `--quant q4` reads: between the all-4-bit and the 8-bit ones.)
            let q4 = m.q4_token_gb;
            assert!(
                q4 == 0.0 || (q4 > m.token_gb * Q4_OF_BF16 && q4 < m.token_gb * Q8_OF_BF16),
                "{}",
                m.repo
            );
            // The id is what a request, `--model` and the GUI's download take as it stands: a
            // single GGUF is named with its quant (`org/name:QUANT`). A composed image
            // pipeline uses its bare repository ID to resolve all required components.
            let repo = m.repo.split(':').next().unwrap_or(m.repo);
            assert!(
                !repo.to_ascii_lowercase().contains("gguf")
                    || m.repo.contains(':')
                    || crate::model_cache::qwen21_pipeline(m.repo).is_some(),
                "{}: a GGUF repository needs its :QUANT",
                m.repo
            );
        }
        // Grouped by kind, as the table prints them.
        let kinds: Vec<Kind> = CATALOG.iter().map(|m| m.kind).collect();
        let mut seen = Vec::new();
        for k in kinds {
            if seen.last() != Some(&k) {
                assert!(!seen.contains(&k), "{k:?} appears twice");
                seen.push(k);
            }
        }
    }

    #[test]
    fn cost_model() {
        // 1 GB at 100 GB/s is 10 ms; 20 layers at 0.5 ms are 10 ms more.
        assert!((speed(1.0, 100.0, 20, 0.5).unwrap() - 50.0).abs() < 1e-9);
        assert_eq!(speed(1.0, 0.0, 20, 0.5), None);
        assert_eq!(speed(0.0, 100.0, 20, 0.5), None);
    }

    #[test]
    fn cpu_only_machine() {
        let rows = survey(&hw(16.0, None, 500.0));
        // 1.5 GB at 100 x 1.2 GB/s + 24 layers: about 48 tok/s as stored, so bf16 is the pick.
        let small = row(&rows, "Qwen/Qwen3.5-0.8B");
        let v = small.recommended();
        assert_eq!((v.format, v.runs, v.basis), (Format::Bf16, Runs::Cpu, Some(Basis::Calibrated)));
        assert!((v.tok_s.unwrap() - 1.0 / (1.5 / (100.0 * CPU_FIT[0]) + 24.0 * CPU_LAYER_MS / 1e3)).abs() < 1e-6);
        // 9B: bf16 (19.3 GB) and q8 (12.4 GB) are over 60% of 16 GB and stream; q4 (7.9 GB) fits.
        let mid = row(&rows, "Qwen/Qwen3.5-9B");
        assert_eq!((mid.variants[0].runs, mid.variants[1].runs), (Runs::Streamed, Runs::Streamed));
        assert_eq!(mid.variants[0].tok_s, None);
        assert_eq!((mid.recommended().format, mid.recommended().runs), (Format::Q4, Runs::Cpu));
        // 27B: nothing fits in 9.6 GB; the smallest is recommended and nothing is estimated.
        let big = row(&rows, "Qwen/Qwen3.8-27B");
        assert!(big.variants.iter().all(|v| v.runs == Runs::Streamed && v.tok_s.is_none()));
        assert_eq!(big.recommended().format, Format::Q4);
        // Kinds without an estimate: one variant, a verdict, no speed.
        let sd = row(&rows, "stabilityai/sd-turbo");
        assert_eq!(sd.variants.len(), 1);
        assert_eq!((sd.variants[0].runs, sd.variants[0].tok_s), (Runs::InMemory, None));
        assert_eq!(row(&rows, "Qwen/Qwen-Image-Edit-2511").variants[0].runs, Runs::Streamed);
    }

    #[test]
    fn gpu_fit_and_reference() {
        let rows = survey(&hw(128.0, Some((GpuKind::Cuda, "NVIDIA GeForce RTX 5080", 16.6)), 500.0));
        let mid = row(&rows, "Qwen/Qwen3.5-9B");
        // bf16 (19.3 GB) does not fit the card: CPU. q8 (12.4 GB) and q4 do: GPU.
        assert_eq!(mid.variants[0].runs, Runs::Cpu);
        assert_eq!((mid.variants[1].runs, mid.variants[1].basis), (Runs::Gpu, Some(Basis::Reference)));
        // The measured 71.6 and 101.4 tok/s, within 10%.
        assert!(
            (mid.variants[1].tok_s.unwrap() / 71.6 - 1.0).abs() < 0.1,
            "{:?}",
            mid.variants[1].tok_s
        );
        assert!(
            (mid.variants[2].tok_s.unwrap() / 101.4 - 1.0).abs() < 0.1,
            "{:?}",
            mid.variants[2].tok_s
        );
        assert_eq!(mid.recommended().format, Format::Q8);
        // CUDA decode plans take GGUF blocks (7f6bc82); a mixture of experts that does not fit
        // the card: CPU. A family CUDA has no plan for (GLM-5.3): CPU, whatever its size.
        assert_eq!(row(&rows, "bartowski/Llama-3.2-1B-Instruct-GGUF:Q8_0").variants[0].runs, Runs::Gpu);
        assert_eq!(row(&rows, "mlx-community/gemma-4-26b-a4b-it-4bit").variants[0].runs, Runs::Cpu);
        // Another card of the backend that the bandwidth table names: the rates scaled by it.
        let rows = survey(&hw(128.0, Some((GpuKind::Cuda, "NVIDIA GeForce RTX 3060", 12.0)), 500.0));
        let v = &row(&rows, "Qwen/Qwen3.5-0.8B").variants[0];
        assert_eq!((v.runs, v.basis), (Runs::Gpu, Some(Basis::Bandwidth)));
        let slow = v.tok_s.unwrap();
        let rows5080 = survey(&hw(128.0, Some((GpuKind::Cuda, "NVIDIA GeForce RTX 5080", 16.6)), 500.0));
        assert!(slow < row(&rows5080, "Qwen/Qwen3.5-0.8B").variants[0].tok_s.unwrap());
        // One it does not name: the reference's rates, flagged.
        let rows = survey(&hw(128.0, Some((GpuKind::Cuda, "NVIDIA Some Future Card", 12.0)), 500.0));
        let v = &row(&rows, "Qwen/Qwen3.5-0.8B").variants[0];
        assert_eq!((v.runs, v.basis), (Runs::Gpu, Some(Basis::OtherDevice)));
        // Vulkan has no cross-device speed fit.
        let rows = survey(&hw(128.0, Some((GpuKind::Vulkan, "Some GPU", 24.0)), 500.0));
        assert!(rows.iter().all(|r| r.variants.iter().all(|v| v.runs != Runs::Gpu)));
    }

    #[test]
    fn phone_app_limit() {
        // An 8 GB iPhone whose app may use 6 GB: weights up to 4.8 GB stay in memory (60% of
        // the RAM, under 6 - 1 GB); Inkling-2 Mini's 8.5 GB phone file streams from flash.
        let mut h = unified(8.0, 5.7);
        h.app_memory_gb = Some(6.0);
        assert!((h.memory_budget_gb().unwrap() - 4.8).abs() < 1e-9);
        let rows = survey(&h);
        assert_eq!(
            row(&rows, "unsloth/Inkling-2-Mini-GGUF:UD-IQ2_XXS").variants[0].runs,
            Runs::Streamed
        );
        assert_ne!(row(&rows, "Qwen/Qwen3.5-0.8B").recommended().runs, Runs::Streamed);
        // A low app limit binds before the RAM: 3 GB leaves 1.9 GB of weights.
        h.app_memory_gb = Some(3.0);
        assert!((h.memory_budget_gb().unwrap() - (3.0 - APP_RESERVE_GB)).abs() < 1e-9);
        // A 16 GB iPad whose app may use 12 GB: 9.6 GB of weights, the phone file in memory,
        // UD-IQ3_XXS (11.7 GB) streamed.
        let mut h = unified(16.0, 12.0);
        h.app_memory_gb = Some(12.0);
        let rows = survey(&h);
        assert_ne!(
            row(&rows, "unsloth/Inkling-2-Mini-GGUF:UD-IQ2_XXS").variants[0].runs,
            Runs::Streamed
        );
        assert_eq!(
            row(&rows, "unsloth/Inkling-2-Mini-GGUF:UD-IQ3_XXS").variants[0].runs,
            Runs::Streamed
        );
        let j = to_json(&h, &rows);
        assert_eq!(j["hardware"]["app_memory_gb"], 12.0);
        assert!(render(&h, &rows, false).contains("this app may use 12 GB"));
    }

    #[test]
    fn disk_and_output() {
        let h = hw(128.0, None, 10.0);
        let rows = survey(&h);
        assert_eq!(row(&rows, "Qwen/Qwen3.5-0.8B").disk_short_gb, None);
        let short = row(&rows, "Qwen/Qwen3.8-27B").disk_short_gb.unwrap();
        assert!((short - 45.6).abs() < 1e-6);
        let table = render(&h, &rows, false);
        assert!(table.contains("Qwen/Qwen3.8-27B") && table.contains("short)") && table.contains("tok/s"));
        assert_eq!(table.matches("Qwen/Qwen3.5-9B").count(), 1);
        assert!(render(&h, &rows, true).contains("--quant q4"));
        let j = to_json(&h, &rows);
        assert_eq!(j["models"].as_array().unwrap().len(), CATALOG.len());
        assert_eq!(j["models"][0]["variants"].as_array().unwrap().len(), 3);
        assert_eq!(j["models"][0]["capabilities"][0], "text");
        assert!(table.contains("CAN") && table.contains("text, image-input, video-input, thinking, tools"));
        for c in Cap::ALL {
            assert_eq!(Cap::parse(c.as_str()), Some(c));
            // The emotion classifier is published as a direct CDN checkpoint.
            let cdn = crate::gigaam::config::CDN_MODELS
                .iter()
                .filter_map(|name| crate::gigaam::config::cdn_kind(name));
            assert!(
                CATALOG.iter().any(|m| m.can(c)) || cdn.map(gigaam_caps).any(|caps| caps.contains(&c)),
                "{c:?} is used"
            );
        }
        assert_eq!(j["hardware"]["gpu"], serde_json::Value::Null);
        assert_eq!(cache_folder("org/name:Q4_K_M"), "org--name");
        // The accelerator fields: per variant, the recommended one per model, the hardware list.
        assert_eq!(j["models"][0]["variants"][0]["accelerator"], "CPU");
        assert_eq!(j["models"][0]["variants"][0]["accel"]["prefill"], "cpu");
        assert_eq!(j["models"][0]["variants"][0]["accel"]["decode"], "cpu");
        assert_eq!(j["models"][0]["accelerator"], "CPU");
        assert!(j["hardware"]["accelerators"].is_array());
        assert_eq!(j["hardware"]["neural_engine"], false);
    }

    #[test]
    fn a_lookatmyquant_pack_decodes_on_the_gpu_at_its_measured_speed() {
        let repo = "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB";
        let mut ultra = hw(192.0, Some((GpuKind::Metal, "Apple M3 Ultra", 144.0)), 500.0);
        ultra.gpu.as_mut().unwrap().unified = true;
        let rows = survey(&ultra);
        let v = &row(&rows, repo).variants[0];
        assert_eq!(v.runs, Runs::Gpu);
        assert!((v.tok_s.unwrap() - 29.0).abs() < 1e-9, "{:?}", v.tok_s);
        let rows = survey(&hw(64.0, Some((GpuKind::Cuda, "NVIDIA GeForce RTX 5080", 16.0)), 500.0));
        let v = &row(&rows, repo).variants[0];
        assert_eq!(v.runs, Runs::Gpu);
        assert!((v.tok_s.unwrap() - 46.5).abs() < 1e-9, "{:?}", v.tok_s);
        // An 18 GB Mac keeps its 3.5 GB in memory.
        let mut pro = hw(18.0, Some((GpuKind::Metal, "Apple M3 Pro", 12.0)), 500.0);
        pro.gpu.as_mut().unwrap().unified = true;
        let rows = survey(&pro);
        assert_ne!(row(&rows, repo).variants[0].runs, Runs::Streamed);
    }

    fn unified(ram: f64, gpu: f64) -> Hardware {
        let mut h = hw(ram, Some((GpuKind::Metal, "Apple M5 Max", gpu)), 500.0);
        h.gpu.as_mut().unwrap().unified = true;
        h
    }

    fn label<'a>(rows: &'a [Row], repo: &str, i: usize) -> &'a str {
        &row(rows, repo).variants[i].accel.label
    }

    #[test]
    fn accelerator_per_model() {
        // Metal, unified memory: the families with a decode graph run whole on the GPU, the
        // others only their prompt there.
        let rows = survey(&unified(128.0, 110.0));
        let a = &row(&rows, "Qwen/Qwen3.5-9B").variants[0].accel;
        assert_eq!((a.prefill, a.decode), (Unit::Gpu(GpuKind::Metal), Unit::Gpu(GpuKind::Metal)));
        assert_eq!(a.label, "GPU (Metal) prefill + decode");
        assert_eq!(
            label(&rows, "bartowski/Llama-3.2-1B-Instruct-GGUF:Q4_K_M", 0),
            "GPU (Metal) prefill + decode"
        );
        assert_eq!(
            label(&rows, "mlx-community/gemma-4-26b-a4b-it-4bit", 0),
            "GPU (Metal) prefill + decode"
        );
        assert_eq!(
            label(&rows, "unsloth/Qwen3.8-Flash-Next-GGUF:UD-Q4_K_XL", 0),
            "GPU (Metal) prefill, GPU or CPU decode (the faster), streamed from disk"
        );
        // Qwen2.5 (attention biases), LFM3 (convolutions), DeepSeek V4 (no graph): CPU decode.
        assert_eq!(label(&rows, "MiniMaxAI/SynLogic-7B", 0), "GPU (Metal) prefill, CPU decode");
        assert_eq!(label(&rows, "LiquidAI/LFM3-1.7B", 0), "GPU (Metal) prefill, CPU decode");
        // FP8 has Metal GEMMs, no decode matvec; NVFP4 neither, but Muse Glimmer's.
        assert_eq!(label(&rows, "MiniMaxAI/MiniMax-H3-Image-PE", 0), "CPU");
        for form in ["-NVFP4", "-GGUF:Q4_K", "-INT4", ""] {
            assert_eq!(
                label(&rows, &format!("meta-models/Muse-Glimmer-1.5-30B{form}"), 0),
                "GPU (Metal) prefill + decode"
            );
        }
        // Folded ternary weights: the Metal decode graph.
        assert_eq!(
            label(&rows, "prism-ml/Ternary-Bonsai-2.5-27B-GGUF:PQ2_0-mtp", 0),
            "GPU (Metal) prefill + decode"
        );
        // A streamed mixture of experts on unified memory: both are timed.
        let small = survey(&unified(64.0, 50.0));
        let v = &row(&small, "Qwen/Qwen3.6-35B-A3B").variants[0];
        assert!(v.accel.decode_measured && v.accel.streamed, "{:?}", v.accel);
        assert_eq!(
            v.accel.label,
            "GPU (Metal) prefill, GPU or CPU decode (the faster), streamed from disk"
        );
        // The other kinds.
        assert_eq!(label(&rows, "openai/whisper-small", 0), "GPU (Metal) encoder, CPU decode");
        assert_eq!(label(&rows, "stabilityai/sd-turbo", 0), "GPU (Metal)");
        assert_eq!(label(&rows, "BAAI/bge-m3", 0), "GPU (Metal)");
        assert_eq!(label(&rows, "unsloth/orpheus-3b-0.1-ft", 0), "GPU (Metal) prefill + decode");
        assert_eq!(label(&rows, "Zyphra/ZONOS3-Mini", 0), "CPU");
        assert_eq!(label(&rows, "MiniMaxAI/MiniMax-H3", 0), "CPU, streamed from disk");

        // CUDA: GGUF and Qwen4-Exp decode there too; decoding needs the weights in VRAM.
        let rows = survey(&hw(128.0, Some((GpuKind::Cuda, "NVIDIA GeForce RTX 5080", 16.6)), 500.0));
        assert_eq!(label(&rows, "Qwen/Qwen3.5-9B", 0), "GPU (CUDA) prefill, CPU decode");
        assert_eq!(label(&rows, "Qwen/Qwen3.5-9B", 1), "GPU (CUDA) prefill + decode");
        assert_eq!(
            label(&rows, "bartowski/Llama-3.2-1B-Instruct-GGUF:Q8_0", 0),
            "GPU (CUDA) prefill + decode"
        );
        assert_eq!(
            label(&rows, "isaiahbjork/orpheus-3b-0.1-ft-Q4_K_M-GGUF:Q4_K_M", 0),
            "GPU (CUDA) prefill + decode"
        );
        assert_eq!(label(&rows, "stabilityai/sd-turbo", 0), "GPU (CUDA)");
        // FP8 (block scales, MXFP8) goes to a CUDA card and decodes there when it fits: not
        // Qwen4-35B-A3B-FP8's 35 GB on 16, but on an RTX PRO 6000.
        assert_eq!(label(&rows, "Qwen/Qwen4-35B-A3B-FP8", 0), "GPU (CUDA) prefill, CPU decode");
        let pro = survey(&hw(256.0, Some((GpuKind::Cuda, "NVIDIA RTX PRO 6000 Blackwell", 96.0)), 500.0));
        assert_eq!(label(&pro, "Qwen/Qwen4-35B-A3B-FP8", 0), "GPU (CUDA) prefill + decode");
        assert!(gpu_takes(
            GpuKind::Cuda,
            Format::Q8,
            "MXFP8",
            "thinkingmachines/Inkling-2-Small-MXFP8"
        ));
        assert!(!gpu_takes(
            GpuKind::Metal,
            Format::Q8,
            "MXFP8",
            "thinkingmachines/Inkling-2-Small-MXFP8"
        ));
        assert!(!gpu_takes(GpuKind::Vulkan, Format::Q8, "FP8", "Qwen/Qwen4-35B-A3B-FP8"));
        for (format, quant, takes) in [
            (Format::GgufQ4K, "GGUF Q4_K_M", true),
            (Format::GgufQ8, "GGUF Q8_0", true),
            (Format::GgufLow, "GGUF UD-Q2_K_XL", true),
            (Format::GgufLow, "GGUF IQ2_S", false),
            (Format::GgufQ4, "GGUF Q4_CR_L", false),
        ] {
            assert_eq!(gpu_takes(GpuKind::Vulkan, format, quant, "sample/model-GGUF"), takes, "{quant}");
        }
        let v = &row(&pro, "Qwen/Qwen4-35B-A3B-FP8").variants[0];
        assert_eq!(v.runs, Runs::Gpu, "{v:?}");
        // On a DGX Spark (CUDA, unified memory) the device's copy of its FP8 matrices is a
        // second one in the system's memory (views of them are not the default there): 60 GB
        // decode on the CPU, as any model of that size.
        let mut spark = hw(121.0, Some((GpuKind::Cuda, "NVIDIA GB10", 121.0)), 500.0);
        spark.gpu.as_mut().unwrap().unified = true;
        let rows = survey(&spark);
        assert_eq!(label(&rows, "Qwen/Qwen4-35B-A3B-FP8", 0), "GPU (CUDA) prefill, CPU decode");
        // Without a known whole-step device, advertise individual Vulkan products.
        let rows = survey(&hw(128.0, Some((GpuKind::Vulkan, "Some GPU", 24.0)), 500.0));
        assert_eq!(
            label(&rows, "Qwen/Qwen3.5-0.8B", 0),
            "GPU (Vulkan) prefill and decode matmuls, CPU generation"
        );
        assert_eq!(label(&rows, "stabilityai/sd-turbo", 0), "GPU (Vulkan) matmuls, the rest on the CPU");
        // No GPU.
        let rows = survey(&hw(128.0, None, 500.0));
        assert!(rows.iter().all(|r| {
            r.variants.iter().all(|v| match v.runs {
                Runs::CatalogOnly | Runs::OverBudget => v.accel.prefill == Unit::Unavailable && v.accel.decode == Unit::Unavailable,
                _ => v.accel.prefill == Unit::Cpu && v.accel.decode == Unit::Cpu,
            })
        }));

        // Core ML packages: the Neural Engine, or a note that it is missing.
        static ANE: Model = Model::new("anemll/anemll-Qwen-Qwen3-0.6B-ctx512_0.3.4", Kind::Chat, 0.6, 1.2, &[Cap::Text]);
        let mut h = unified(128.0, 110.0);
        assert_eq!(
            Row::new(&ANE, &h).variants[0].accel.label,
            "Neural Engine (Core ML), not available here"
        );
        h.neural_engine = true;
        let a = &Row::new(&ANE, &h).variants[0].accel;
        assert_eq!(
            (a.prefill, a.decode, a.label.as_str()),
            (Unit::NeuralEngine, Unit::NeuralEngine, "Neural Engine (Core ML)")
        );
    }

    #[test]
    fn vulkan_dense_plans() {
        let vk = GpuKind::Vulkan;
        for (arch, source, expected) in [
            (Some("qwen3"), "", true),
            (Some("qwen3_5_text"), "", true),
            (None, "Qwen/Qwen3.5-0.8B", true),
            (None, "google/gemma-4-E2B-it", true),
            (Some("gemma4"), "google/gemma-4-26B-A4B-it", false),
            (Some("qwen3_5_moe"), "", false),
            (None, "Qwen/Qwen3.5-35B-A3B", false),
            (Some("qwen4_moe"), "Qwen/Qwen3.8-Flash-Next", false),
            (Some("unknown"), "unrecognized", false),
        ] {
            assert_eq!(family_decodes(vk, arch, source), Some(expected), "{arch:?} {source}");
        }
        for (suffix, expected) in [("Q4_K_M", true), ("IQ2_S", false)] {
            let id = format!("bartowski/Llama-3.2-1B-Instruct-GGUF:{suffix}");
            assert_eq!(gpu_decodes(vk, &decode_of(&id, None, 1.0), &id, None), expected);
        }
        assert!(fits_device(vk, false, 16.0, 9.0));
        assert!(!fits_device(vk, true, 16.0, 9.0));
        let mut machine = hw(128.0, Some((vk, "NVIDIA GeForce RTX 5080", 16.0)), 500.0);
        machine.accelerators.push(Accelerator {
            backend: "vulkan",
            used: true,
            decode: true,
            ..Default::default()
        });
        let rows = survey(&machine);
        assert_eq!(row(&rows, "Qwen/Qwen3.5-0.8B").variants[0].accel.decode, Unit::Gpu(vk));
        assert_eq!(
            row(&rows, "mlx-community/gemma-4-26b-a4b-it-4bit").variants[0].accel.decode,
            Unit::Cpu
        );
        assert_eq!(row(&rows, "Qwen/Qwen3.5-9B").variants[0].accel.decode, Unit::Cpu);
    }

    #[test]
    fn machine_accelerators() {
        use crate::platform::{CpuInfo, GpuInfo};
        let cpu = CpuInfo {
            arch: "aarch64",
            os: "macos",
            features: vec!["neon", "dotprod", "i8mm"],
            cores: 18,
            memory_bytes: Some(137_400_000_000),
        };
        let metal = GpuInfo {
            kind: GpuKind::Metal,
            index: 0,
            name: "Apple M5 Max".into(),
            memory_bytes: Some(115_400_000_000),
            driver: String::new(),
            unified_memory: true,
        };
        let plat = Platform {
            cpu: cpu.clone(),
            gpus: vec![metal],
            notes: Vec::new(),
        };
        let list = accelerators(&plat, DevicePref::Auto);
        assert_eq!(list[0].backend, "cpu");
        assert!(list[0].status.starts_with("NEON, SDOT, i8mm"), "{}", list[0].status);
        assert!((list[0].budget_gb.unwrap() - 0.6 * 137.4).abs() < 1e-6);
        let g = &list[1];
        assert_eq!(
            (g.backend, g.used, g.prefill, g.decode, g.unified),
            ("metal", true, true, true, true)
        );
        assert!(
            g.status
                .contains("shares the system's 137 GB of RAM, 115 GB of it usable by the GPU"),
            "{}",
            g.status
        );
        assert_eq!(list.iter().any(|a| a.backend == "neural-engine"), cfg!(target_vendor = "apple"));
        // --device cpu: the GPU is listed, not used.
        let list = accelerators(&plat, DevicePref::Cpu);
        assert!(!list[1].used && list[1].status.contains("--device cpu"));
        // CUDA beside Vulkan on one card: CUDA is used, its own memory bounds decoding.
        let card = |kind, mem| GpuInfo {
            kind,
            index: 0,
            name: "NVIDIA GeForce RTX 5080".into(),
            memory_bytes: Some(mem),
            driver: String::new(),
            unified_memory: false,
        };
        let plat = Platform {
            cpu: cpu.clone(),
            gpus: vec![card(GpuKind::Cuda, 16_600_000_000), card(GpuKind::Vulkan, 17_100_000_000)],
            notes: Vec::new(),
        };
        let list = accelerators(&plat, DevicePref::Auto);
        assert!(list[1].used && list[1].decode && !list[1].unified);
        assert!((list[1].budget_gb.unwrap() - (0.92 * 16.6 - 1.0)).abs() < 1e-6);
        // A CUDA device sharing the system's memory (DGX Spark): the device's copy of the
        // weights is a second one in it.
        let mut spark = card(GpuKind::Cuda, 130_660_000_000);
        spark.unified_memory = true;
        let spark = Platform {
            cpu: cpu.clone(),
            gpus: vec![spark],
            notes: Vec::new(),
        };
        let s = &accelerators(&spark, DevicePref::Auto)[1];
        assert!(s.used && s.decode && s.unified);
        assert!((s.budget_gb.unwrap() - (0.92 * 130.66 - 1.0) / 2.0).abs() < 1e-6);
        assert!(
            s.status
                .contains("keeps its own copy of the weights there: models up to 60 GB decode on it"),
            "{}",
            s.status
        );
        assert!(fits_device(GpuKind::Cuda, true, 130.66, 59.0) && !fits_device(GpuKind::Cuda, true, 130.66, 61.0));
        assert!(fits_device(GpuKind::Cuda, false, 130.66, 61.0) && fits_device(GpuKind::Metal, true, 130.66, 61.0));
        assert!(
            !list[2].used && !list[2].decode && list[2].status.contains("cuda is picked first"),
            "{}",
            list[2].status
        );
        // No GPU.
        let plat = Platform {
            cpu,
            gpus: Vec::new(),
            notes: Vec::new(),
        };
        let list = accelerators(&plat, DevicePref::Auto);
        assert!(list[1].status.ends_with("models run on the CPU"), "{}", list[1].status);
        assert_eq!(list[1].to_json()["available"], false);
    }

    /// A bandwidth a member measured is brought to the published scale before it scales the
    /// reference's rates; the reference device keeps its own rates; a published figure is
    /// taken as it is.
    #[test]
    fn a_measured_bandwidth() {
        let dev = |name, gbps, measured| GpuDevice::new(GpuKind::Cuda, name, gbps, false, 96.0).measured(measured);
        let pro = "NVIDIA RTX PRO 6000 Blackwell Workstation Edition";
        let (table, b) = gpu_basis_on(&dev(pro, None, false));
        assert_eq!(b, Basis::Bandwidth);
        assert!((table - 1792.0 / 960.0).abs() < 1e-9);
        // (Its 1468 GB/s measured: within a few percent of what its published figure gives.)
        let (x, b) = gpu_basis_on(&dev(pro, Some(1468.0), true));
        assert_eq!(b, Basis::Measured);
        assert!((x / table - 1.0).abs() < 0.05, "{x} {table}");
        // A card that measures half that (another program's load, a slower memory clock).
        let (half, _) = gpu_basis_on(&dev(pro, Some(734.0), true));
        assert!((half / x - 0.5).abs() < 1e-9);
        // The reference device: its rates as measured on it, whatever it measures.
        assert_eq!(
            gpu_basis_on(&dev("NVIDIA GeForce RTX 5080", Some(500.0), true)),
            (1.0, Basis::Reference)
        );
        // A device nobody lists: the measured figure is all there is.
        let (x, b) = gpu_basis_on(&dev("Some New Card", Some(818.0), true));
        assert_eq!(b, Basis::Measured);
        assert!((x - 1.0).abs() < 0.01, "{x}");
        assert_eq!(gpu_basis_on(&dev("Some New Card", None, false)).1, Basis::OtherDevice);
        assert_eq!(Basis::Measured.as_str(), "gpu-reference-measured");
    }

    /// A model stored in one format (FP8, MXFP8, NVFP4 weights, a GGUF whose name says another
    /// quant) is estimated by the catalog's figures in that format, not as bf16 of its size; a
    /// mixture of experts the catalog has the active parameters of, by their share.
    #[test]
    fn a_fixed_format_and_the_active_share_are_the_catalogs() {
        let d = decode_of("zai-org/GLM-5.4", None, 780.2);
        assert_eq!((d.format, d.known, d.token_gb, d.layers), (Format::Q8, true, 56.9, 106));
        let d = decode_of("RadixArk/GLM-5.4-NVFP4", None, 466.1);
        assert_eq!((d.format, d.known, d.token_gb), (Format::Q4, true, 64.0));
        let d = decode_of("zai-org/GLM-5.3-Flash", None, 328.0);
        assert_eq!((d.format, d.known, d.token_gb, d.layers), (Format::Q8, true, 22.2, 45));
        // A quant asked of it still decides.
        assert_eq!(decode_of("zai-org/GLM-5.4", Some("q4"), 300.0).format, Format::Q4);
        let d = decode_of("MiniMaxAI/MiniMax-M2.7", None, 230.0);
        assert!(!d.known && (d.token_gb - 230.0 * 10.0 / 229.0).abs() < 1e-9, "{d:?}");
        let d = decode_of("ggml-org/gemma-4-26B-A4B-it-GGUF:Q4_0", None, 14.6);
        assert!((d.token_gb - 14.6 * 3.8 / 25.8).abs() < 1e-9, "{d:?}");
        // Unknown active parameters: a tenth.
        let d = decode_of("unsloth/MiniMax-M3.1-Flash-GGUF:UD-Q2_K_XL", None, 144.0);
        assert!((d.token_gb - 14.4).abs() < 1e-9, "{d:?}");
        // The memory of a load: the variant's.
        let m = lookup("Qwen/Qwen3.5-9B").unwrap();
        assert!(memory_of(m, Some("q4")) < memory_of(m, None));
        assert_eq!(memory_of(lookup("zai-org/GLM-5.4").unwrap(), None), 780.2);
        // Only a loop model's configuration gives a layer work.
        assert!(layer_cuts(lookup("zai-org/GLM-5.4").unwrap()).is_some());
        assert!(layer_cuts(lookup("zai-org/GLM-5.3-Flash").unwrap()).is_none());
    }
}
