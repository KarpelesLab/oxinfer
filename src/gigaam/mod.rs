//! Sber's GigaAM speech models (salute-developers/GigaAM, MIT; ported from its `gigaam/`
//! package at commit 323ca69): Conformer and Zapformer encoders over 64-bin log-mel features,
//! with CTC or RNN-T heads (one, or v4's dual `e2e` / `raw` heads), an emotion classifier, the
//! self-supervised encoders' embeddings, and GigaAM's own VAD for long recordings.
//!
//! The line ([`docs/gigaam.md`](../../docs/gigaam.md)): v1 (`v1_ssl`, `emo`, `v1_ctc`,
//! `v1_rnnt`) and v2 (`v2_ssl`, `v2_ctc`, `v2_rnnt`) from Sber's CDN; v3 (`ai-sage/GigaAM-v3`,
//! revisions `ctc`, `rnnt`, `e2e_ctc`, `e2e_rnnt`, `ssl`); the multilingual Conformers
//! (`ai-sage/GigaAM-Multilingual`, `ctc`, `ssl`, `large_ctc`, `large_ssl`); v4 and
//! multilingual v2 (Zapformer, `ai-sage/GigaAM-v4`, `ai-sage/GigaAM-Multilingual-v2`).
//!
//! # The shared API (stable: the encoders, the streaming code and the wiring build on it)
//!
//! - [`features`]: [`FeatureExtractor`] (`FeatureExtractor::load(section: &Value, w:
//!   Option<&Weights>) -> Result<Self>`, `features(&self, pcm: &[f32]) -> Features`,
//!   `out_len(samples) -> usize`), [`Features`] (`data: Vec<f32>` `[frames, n_mels]`
//!   time-major, `frames`, `n_mels`).
//! - [`weights`]: [`Weights`] (the checkpoint under the reference's module names: `has`,
//!   `shape`, `f32`, `f32_shaped`, `f32_n`, `dense(name, n_out, n_in) -> Result<Dense>`,
//!   `layer_norm(name, n) -> Result<LayerNorm>`, `names()`), [`weights::Dense`]
//!   (`forward(&self, x: &[f32], rows) -> Vec<f32>`, `forward_into`), [`weights::LayerNorm`],
//!   `silu`, `sigmoid`, `argmax`, `log_softmax_inplace`.
//! - [`Encoder`], the trait the heads take encoder outputs from: `dim()`, `subsampling()`,
//!   `encode(&self, feats: &Features, opts: &EncodeOptions) -> Result<Encoded>`, `as_any()`.
//!   [`Encoded`] is `data: Vec<f32>` `[frames, dim]` time-major (the reference's `[B, dim, T]`
//!   transposed), `frames`, `dim`. [`EncodeOptions`] carries `language` and
//!   `future_context_ms` (the Zapformer's; a Conformer refuses a streaming context). An encoder
//!   applies whatever sits between the reference's encoder and heads (multilingual v2's late
//!   language fusion) itself, so that [`Encoded`] is what the heads read.
//! - [`load_encoder`]`(cfg: &Value, w: &Weights) -> Result<Box<dyn Encoder>>`: dispatches on
//!   `cfg["encoder"]["_target_"]` (`ConformerEncoder` here; the `ZapformerEncoder` arm is the
//!   one line the Zapformer module adds).
//! - [`heads`]: [`Head`] (`Ctc` / `Rnnt`; `load(w, prefix, section)`, `decode(&self, enc:
//!   &Encoded, max_symbols: usize, state: Option<&mut DecodeState>) -> Decoded`,
//!   `new_state()`), [`heads::CtcHead`] (`logits`, `log_probs`), [`heads::RnntHead`]
//!   (`predict`, `project_encoder`, `joint`), [`Decoded`] (`tokens`, encoder `frames`),
//!   [`heads::ctc_collapse`]`(labels, blank, state)`, [`DecodeState`] (`Ctc(CtcState)` /
//!   `Rnnt(RnntState)`: the last label, the LSTM state, the frame offset), [`heads::EmoHead`].
//! - [`tokenizer`]: [`Tokenizer`] (`Chars` / `SentencePiece`; `decode(&[u32]) -> String`,
//!   `piece(id) -> &str`, `len()`; the blank is `len()`).
//! - [`AsrHead`]: a head with its tokenizer and `max_symbols_per_step`, named (`""` for a single
//!   head, `e2e` / `raw`); [`AsrHead::load_all`]`(cfg, w, dir)` reads `head` + `decoding` or
//!   `heads` + `decodings`. [`AsrHead::transcribe`]`(enc, samples, words, state)` gives a
//!   [`HeadResult`] (text, tokens, frames, [`Word`]s).
//! - [`timestamps::frames_to_words`]`(tok, tokens, frames, frame_shift)` (timestamps_utils.py).
//! - [`config`]: [`config::load_config`]`(dir) -> Result<Checkpoint>` (the model configuration
//!   as JSON, wherever the checkpoint keeps it, and its [`Weights`]).
//! - [`GigaAm`]: a loaded model (`load(dir)`, `encode`, `transcribe`, `transcribe_longform`,
//!   `embed`, `emotions`); [`vad::Vad`] for long recordings.
//! - [`gguf`]: the community GGUF conversions (transcribe.cpp's, audio.cpp's) read as the
//!   checkpoints they were made from ([`config::load_config`] takes a `.gguf` file too).

pub mod asr;
pub mod config;
pub mod conformer;
pub mod features;
pub mod gguf;
pub mod heads;
pub mod language;
pub mod stream;
pub mod timestamps;
pub mod tokenizer;
pub mod vad;
pub mod weights;
pub mod zap_glue;
pub mod zapformer;

#[cfg(all(test, has_test_data))]
mod tests;

pub use features::{FeatureExtractor, Features, SAMPLE_RATE};
pub use heads::{DecodeState, Decoded, Head};
pub use tokenizer::Tokenizer;
pub use weights::Weights;

use anyhow::{Context, Result, bail};
use serde_json::Value;
use std::path::Path;

/// `config.json`'s `model_type` for every GigaAM checkpoint.
pub const MODEL_TYPE: &str = "gigaam";

/// The reference's limit for a short-form transcription (`LONGFORM_THRESHOLD`, 30 s); longer
/// recordings go through the VAD.
pub const SHORT_FORM_SAMPLES: usize = 30 * SAMPLE_RATE;

/// Encoder output: `data` is `[frames, dim]`, time-major.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct Encoded {
    pub data: Vec<f32>,
    pub frames: usize,
    pub dim: usize,
}

impl Encoded {
    pub fn new(data: Vec<f32>, dim: usize) -> Self {
        let frames = data.len() / dim.max(1);
        Self { data, frames, dim }
    }
}

/// What an encoder pass may take beyond the features.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct EncodeOptions {
    /// The language of multilingual v2's conditioning (a code as the reference takes it).
    pub language: Option<String>,
    /// A streaming encoder's future context (160, 320 or 640 ms; None: full context).
    pub future_context_ms: Option<u32>,
}

/// A GigaAM encoder. Implementations: [`conformer::Conformer`] and the Zapformer.
pub trait Encoder: Send + Sync {
    /// Width of the output frames.
    fn dim(&self) -> usize;
    /// Feature frames per output frame (4 for every released model).
    fn subsampling(&self) -> usize;
    /// The encoder output of a recording's features.
    fn encode(&self, feats: &Features, opts: &EncodeOptions) -> Result<Encoded>;
    /// For downcasting to the concrete encoder (streaming state lives there).
    fn as_any(&self) -> &dyn std::any::Any;
}

/// The encoder of model configuration `cfg` (its `encoder` section's `_target_`), weights
/// under `encoder.`.
pub fn load_encoder(cfg: &Value, w: &Weights) -> Result<Box<dyn Encoder>> {
    let section = cfg.get("encoder").context("configuration: no encoder section")?;
    let target = section.get("_target_").and_then(Value::as_str).unwrap_or("");
    if target.ends_with("ConformerEncoder") {
        return Ok(Box::new(conformer::Conformer::load(section, w, "encoder.")?));
    }
    if target.ends_with("ZapformerEncoder") {
        return Ok(Box::new(zap_glue::ZapEncoder::load(cfg, w)?));
    }
    bail!("encoder {target}: not a GigaAM encoder")
}

/// A word with its time span, seconds from the start of the audio given.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
#[non_exhaustive]
pub struct Word {
    pub text: String,
    pub start: f64,
    pub end: f64,
}

/// One head's transcription of one recording (or segment).
#[derive(Clone, Debug, Default, serde::Serialize)]
#[non_exhaustive]
pub struct HeadResult {
    /// The head's name: `""` for a single head, `e2e` or `raw`.
    pub head: String,
    pub text: String,
    pub tokens: Vec<u32>,
    /// The encoder frame of each token.
    pub frames: Vec<usize>,
    /// With word timestamps.
    pub words: Vec<Word>,
}

/// An ASR head with its decoding.
pub struct AsrHead {
    pub name: String,
    pub head: Head,
    pub tokenizer: Tokenizer,
    /// RNN-T's `max_symbols_per_step` (10 by default).
    pub max_symbols: usize,
}

impl AsrHead {
    /// The tokenizer of a `decoding` section: its `model_path`'s file (by base name) in `dir`, or
    /// its `vocabulary`.
    pub fn tokenizer(decoding: &Value, dir: &Path) -> Result<Tokenizer> {
        // A SentencePiece model's pieces inlined in the configuration (the GGUF conversions:
        // `sentencepiece: {pieces, kinds}`).
        if let Some(sp) = decoding.get("sentencepiece").filter(|v| v.is_object()) {
            let texts = sp
                .get("pieces")
                .and_then(Value::as_array)
                .context("decoding.sentencepiece.pieces")?;
            let kinds = sp.get("kinds").and_then(Value::as_array);
            let pieces = texts
                .iter()
                .enumerate()
                .map(|(i, t)| crate::flux::spiece::Piece {
                    text: t.as_str().unwrap_or_default().to_string(),
                    score: 0.0,
                    kind: kinds.and_then(|k| k.get(i)).and_then(Value::as_u64).unwrap_or(1) as u32,
                })
                .collect();
            return Ok(Tokenizer::SentencePiece(tokenizer::SpDecoder { pieces }));
        }
        if let Some(p) = decoding.get("model_path").and_then(Value::as_str) {
            let base = Path::new(p).file_name().context("decoding: empty model_path")?;
            let path = dir.join(base);
            return Tokenizer::sentencepiece(&path);
        }
        let vocab = decoding
            .get("vocabulary")
            .and_then(Value::as_array)
            .context("decoding: no model_path and no vocabulary")?;
        Ok(Tokenizer::chars(
            vocab.iter().map(|v| v.as_str().unwrap_or_default().to_string()).collect(),
        ))
    }

    /// The heads of model configuration `cfg`: `head` + `decoding` (one, named `""`) or
    /// `heads` + `decodings` (`e2e` then `raw`, as the reference orders them). Tokenizer files
    /// are looked up in `dir`. Empty for a model without heads (SSL, emotion).
    pub fn load_all(cfg: &Value, w: &Weights, dir: &Path) -> Result<Vec<AsrHead>> {
        let one = |name: &str, head: &Value, decoding: &Value, prefix: &str| -> Result<AsrHead> {
            let h = Head::load(w, prefix, head).with_context(|| format!("head {name:?}"))?;
            let tokenizer = Self::tokenizer(decoding, dir)?;
            if tokenizer.len() + 1 != h.classes() {
                bail!("head {name:?}: {} classes for a vocabulary of {}", h.classes(), tokenizer.len());
            }
            let max_symbols = decoding.get("max_symbols_per_step").and_then(Value::as_u64).unwrap_or(10) as usize;
            Ok(AsrHead {
                name: name.to_string(),
                head: h,
                tokenizer,
                max_symbols,
            })
        };
        if let Some(heads) = cfg.get("heads").filter(|h| h.is_object()) {
            let decodings = cfg.get("decodings").context("configuration: heads without decodings")?;
            let mut out = Vec::new();
            for name in ["e2e", "raw"] {
                let (Some(h), Some(d)) = (heads.get(name), decodings.get(name)) else {
                    continue;
                };
                out.push(one(name, h, d, &format!("heads.{name}."))?);
            }
            return Ok(out);
        }
        match (cfg.get("head"), cfg.get("decoding")) {
            (Some(h), Some(d)) => Ok(vec![one("", h, d, "head.")?]),
            _ => Ok(Vec::new()),
        }
    }

    /// Decodes `enc` (from `samples` samples of audio), with the words when asked.
    pub fn transcribe(&self, enc: &Encoded, samples: usize, words: bool, state: Option<&mut DecodeState>) -> HeadResult {
        let d = self.head.decode(enc, self.max_symbols, state);
        let words = if words && enc.frames > 0 {
            let shift = timestamps::compute_frame_shift(samples, enc.frames);
            timestamps::frames_to_words(&self.tokenizer, &d.tokens, &d.frames, shift)
        } else {
            Vec::new()
        };
        HeadResult {
            head: self.name.clone(),
            text: self.tokenizer.decode(&d.tokens),
            tokens: d.tokens,
            frames: d.frames,
            words,
        }
    }
}

/// What a model is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[non_exhaustive]
pub enum Kind {
    /// Speech recognition (one head or dual heads).
    Asr,
    /// A self-supervised encoder: embeddings only.
    Ssl,
    /// The emotion classifier.
    Emo,
}

/// Options of a transcription.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct TranscribeOptions {
    pub word_timestamps: bool,
    pub encode: EncodeOptions,
    /// Decode only this head (`e2e` or `raw`); None: every head.
    pub head: Option<String>,
}

/// A segment of a long-form transcription (`transcribe_longform`).
#[derive(Clone, Debug, Default, serde::Serialize)]
#[non_exhaustive]
pub struct LongformSegment {
    pub start: f64,
    pub end: f64,
    /// One per head; word times are from the start of the recording.
    pub heads: Vec<HeadResult>,
}

/// A loaded GigaAM model.
pub struct GigaAm {
    /// The model configuration (the reference's `cfg`), as JSON.
    pub cfg: Value,
    /// `model_name` (`v3_e2e_rnnt`, `v2_ctc`, ...; empty when the checkpoint has none).
    pub name: String,
    pub kind: Kind,
    pub features: FeatureExtractor,
    pub encoder: Box<dyn Encoder>,
    pub heads: Vec<AsrHead>,
    pub emo: Option<heads::EmoHead>,
}

impl GigaAm {
    /// Loads the checkpoint in `dir` (a Hugging Face snapshot, or a CDN checkpoint's folder).
    pub fn load(dir: &Path) -> Result<Self> {
        let ck = config::load_config(dir)?;
        Self::from_checkpoint(ck, dir.parent().filter(|_| dir.is_file()).unwrap_or(dir))
    }

    /// The model of a configuration and its weights (tokenizers looked up in `dir`).
    pub fn from_checkpoint(ck: config::Checkpoint, dir: &Path) -> Result<Self> {
        let cfg = ck.cfg;
        let w = ck.weights;
        let name = cfg.get("model_name").and_then(Value::as_str).unwrap_or_default().to_string();
        let features = FeatureExtractor::load(cfg.get("preprocessor").context("configuration: no preprocessor")?, Some(&w))?;
        let encoder = load_encoder(&cfg, &w)?;
        let heads = AsrHead::load_all(&cfg, &w, dir)?;
        let emo = if name.contains("emo") || cfg.get("id2name").is_some() {
            let labels = cfg
                .get("id2name")
                .and_then(config::string_list)
                .context("emotion model: no id2name")?;
            Some(heads::EmoHead::load(&w, labels)?)
        } else {
            None
        };
        let kind = if emo.is_some() {
            Kind::Emo
        } else if heads.is_empty() {
            Kind::Ssl
        } else {
            Kind::Asr
        };
        Ok(Self {
            cfg,
            name,
            kind,
            features,
            encoder,
            heads,
            emo,
        })
    }

    /// The encoder output of 16 kHz mono samples.
    pub fn encode(&self, pcm: &[f32], opts: &EncodeOptions) -> Result<Encoded> {
        let f = self.features.features(pcm);
        if f.frames == 0 {
            return Ok(Encoded::new(Vec::new(), self.encoder.dim()));
        }
        self.encoder.encode(&f, opts)
    }

    /// The SSL embeddings (the encoder output, one row per 40 ms frame).
    pub fn embed(&self, pcm: &[f32], opts: &EncodeOptions) -> Result<Encoded> {
        self.encode(pcm, opts)
    }

    /// The heads a transcription decodes.
    pub(crate) fn chosen(&self, head: Option<&str>) -> Result<Vec<&AsrHead>> {
        if self.heads.is_empty() {
            bail!("{}: not a speech recognition model ({:?})", self.name, self.kind);
        }
        match head {
            None => Ok(self.heads.iter().collect()),
            Some(h) => {
                let found: Vec<&AsrHead> = self.heads.iter().filter(|a| a.name == h).collect();
                if found.is_empty() {
                    bail!(
                        "{}: no head {h:?} (heads: {})",
                        self.name,
                        self.heads.iter().map(|a| format!("{:?}", a.name)).collect::<Vec<_>>().join(", ")
                    );
                }
                Ok(found)
            }
        }
    }

    /// Transcribes one recording in one pass (the reference's `transcribe`, which refuses more
    /// than 30 s: this does not), one result per head.
    pub fn transcribe(&self, pcm: &[f32], o: &TranscribeOptions) -> Result<Vec<HeadResult>> {
        let heads = self.chosen(o.head.as_deref())?;
        let enc = self.encode(pcm, &o.encode)?;
        Ok(heads
            .iter()
            .map(|h| h.transcribe(&enc, pcm.len(), o.word_timestamps, None))
            .collect())
    }

    /// Long-form transcription (`transcribe_longform`): the VAD's segments, each transcribed on
    /// its own. `on_segment` sees each segment as it is done (false stops).
    pub fn transcribe_longform(
        &self,
        pcm: &[f32],
        vad: &vad::Vad,
        vo: &vad::SegmentOptions,
        o: &TranscribeOptions,
        on_segment: &mut dyn FnMut(&LongformSegment) -> bool,
    ) -> Result<Vec<LongformSegment>> {
        let heads = self.chosen(o.head.as_deref())?;
        let bounds = vad.segment(pcm, vo)?;
        let mut out = Vec::with_capacity(bounds.len());
        for (s, e) in bounds {
            let a = ((s * SAMPLE_RATE as f64).round() as usize).min(pcm.len());
            let b = ((e * SAMPLE_RATE as f64).round() as usize).clamp(a, pcm.len());
            let seg = &pcm[a..b];
            let enc = self.encode(seg, &o.encode)?;
            let results = heads
                .iter()
                .map(|h| {
                    let mut r = h.transcribe(&enc, seg.len(), o.word_timestamps, None);
                    for w in &mut r.words {
                        w.start = round3(w.start + s);
                        w.end = round3(w.end + s);
                    }
                    r
                })
                .collect();
            let seg = LongformSegment {
                start: s,
                end: e,
                heads: results,
            };
            let go = on_segment(&seg);
            out.push(seg);
            if !go {
                break;
            }
        }
        Ok(out)
    }

    /// The emotion probabilities (`GigaAMEmo.get_probs`), in the labels' order.
    pub fn emotions(&self, pcm: &[f32]) -> Result<Vec<(String, f32)>> {
        let emo = self.emo.as_ref().with_context(|| format!("{}: not the emotion model", self.name))?;
        let enc = self.encode(pcm, &EncodeOptions::default())?;
        Ok(emo.labels.iter().cloned().zip(emo.probs(&enc)).collect())
    }
}

/// Rounded to milliseconds (as the reference rounds long-form word times).
fn round3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

/// What the checkpoint in `dir` is, from its configuration alone (no weights read): a CDN
/// checkpoint's folder by the `model_name` of its `config.json`.
pub fn peek_kind(dir: &Path) -> Result<Kind> {
    // The GGUF conversions are all speech recognition models.
    if gguf::is_conversion(dir) {
        return Ok(Kind::Asr);
    }
    let cj = dir.join("config.json");
    let raw: Value = serde_json::from_slice(&std::fs::read(&cj).with_context(|| cj.display().to_string())?)?;
    let cfg = config::model_section(&raw).unwrap_or(&raw);
    let name = cfg.get("model_name").and_then(Value::as_str).unwrap_or_default();
    Ok(if name.contains("emo") || cfg.get("id2name").is_some() {
        Kind::Emo
    } else if cfg.get("heads").is_some() || cfg.get("head").is_some() || (raw.get("checkpoint").is_some() && !name.contains("ssl")) {
        Kind::Asr
    } else {
        Kind::Ssl
    })
}

/// Whether `dir` holds a GigaAM checkpoint (`config.json` with `model_type: gigaam`).
pub fn is_gigaam(dir: &Path) -> bool {
    crate::config::model_type(dir).is_ok_and(|t| t == MODEL_TYPE)
}

/// Whether `dir` holds a GigaAM speech recognition checkpoint (the server's transcription
/// models).
pub fn is_gigaam_asr(dir: &Path) -> bool {
    is_gigaam(dir) && peek_kind(dir).is_ok_and(|k| k == Kind::Asr)
}

/// The files of a GigaAM repository listing a fetch takes beside the weights and configs: the
/// SentencePiece models of its decodings (a repository with `modeling_gigaam.py`).
pub fn repo_files(names: &[&str]) -> Vec<String> {
    if !names.contains(&"modeling_gigaam.py") {
        return Vec::new();
    }
    names
        .iter()
        .filter(|n| matches!(**n, "tokenizer.model" | "e2e_tokenizer.model" | "raw_tokenizer.model"))
        .map(|n| n.to_string())
        .collect()
}
