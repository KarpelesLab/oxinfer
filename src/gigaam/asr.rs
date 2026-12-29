//! GigaAM behind [`crate::whisper::Transcriber`] (the CLI's `--transcribe`, the server's
//! `/v1/audio/transcriptions`, the C API): a recording of up to 30 s is one pass and one
//! segment; a longer one is cut by the GigaAM VAD (`ai-sage/GigaAM-v4`'s `vad.safetensors`,
//! fetched on first use) into segments transcribed on their own, as `transcribe_longform`.

use super::vad::{SegmentOptions, VAD_FILES, VAD_REPO, Vad};
use super::{EncodeOptions, GigaAm, HeadResult, Kind, LongformSegment, SAMPLE_RATE, SHORT_FORM_SAMPLES, TranscribeOptions};
use anyhow::{Context, Result, bail};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// A GigaAM speech recognition model and, once needed, the VAD.
pub struct Asr {
    pub model: GigaAm,
    vad: OnceLock<Vad>,
    vad_lock: std::sync::Mutex<()>,
    cache_dir: Option<PathBuf>,
    /// The first head's vocabulary as a [`crate::tokenizer::Tokenizer`] (ids to pieces), for
    /// the callers that read token ids.
    pub tok: crate::tokenizer::Tokenizer,
}

/// One segment of a transcription: its span and each decoded head's result.
pub type Segment = LongformSegment;

impl Asr {
    /// Loads the ASR checkpoint in `dir`; the VAD comes from `cache_dir` (or the default cache).
    pub fn load(dir: &Path, cache_dir: Option<&Path>) -> Result<Self> {
        let a = Self::load_any(dir, cache_dir)?;
        let model = &a.model;
        if model.kind != Kind::Asr {
            bail!(
                "{}: GigaAM {} is not a speech recognition model ({:?}: {})",
                dir.display(),
                model.name,
                model.kind,
                match model.kind {
                    Kind::Ssl => "its embeddings: oxinfer -m MODEL --embed --audio FILE",
                    _ => "emotion scores: oxinfer -m MODEL --audio FILE",
                }
            );
        }
        Ok(a)
    }

    /// [`Self::load`] for any GigaAM model: an SSL encoder or the emotion classifier too (the
    /// server serves their embeddings and emotions, `transcribe` refuses them).
    pub fn load_any(dir: &Path, cache_dir: Option<&Path>) -> Result<Self> {
        let model = GigaAm::load(dir)?;
        let tok = match model.heads.first() {
            Some(h) => vocab_tokenizer(&h.tokenizer)?,
            None => vocab_tokenizer(&super::Tokenizer::chars(Vec::new()))?,
        };
        Ok(Self {
            model,
            vad: OnceLock::new(),
            vad_lock: std::sync::Mutex::new(()),
            cache_dir: cache_dir.map(Path::to_path_buf),
            tok,
        })
    }

    /// The VAD, loaded (and fetched) on first use.
    pub fn vad(&self) -> Result<&Vad> {
        if let Some(v) = self.vad.get() {
            return Ok(v);
        }
        let _g = self.vad_lock.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(v) = self.vad.get() {
            return Ok(v);
        }
        let v = Vad::load(&vad_dir(self.cache_dir.as_deref())?).context("the GigaAM VAD (for audio over 30 s)")?;
        Ok(self.vad.get_or_init(|| v))
    }

    /// The head names a transcript mode picks: `e2e` / `raw` for the dual-head models (`clean`
    /// and `verbatim` as their aliases), the e2e head by default.
    pub fn head_for(&self, mode: Option<&str>) -> Result<Option<String>> {
        let names: Vec<&str> = self.model.heads.iter().map(|h| h.name.as_str()).collect();
        let dual = names.len() > 1;
        Ok(match mode {
            None if dual => Some("e2e".to_string()),
            None => None,
            Some(m) if dual => Some(
                match m {
                    "e2e" | "clean" => "e2e",
                    "raw" | "verbatim" => "raw",
                    _ => bail!("transcript_mode {m:?}: this GigaAM model has the heads e2e and raw"),
                }
                .to_string(),
            ),
            // (A conversion of a dual-head model with its e2e head alone: that head.)
            Some("e2e" | "clean") if names == ["e2e"] => Some("e2e".to_string()),
            Some(m) if names == ["e2e"] => {
                bail!("transcript_mode {m:?}: this GigaAM conversion has the e2e head alone (the original checkpoint has raw too)")
            }
            Some(m) => bail!("transcript_mode {m:?}: this GigaAM model has one head (only v4 and multilingual v2 have e2e and raw)"),
        })
    }

    /// Transcribes 16 kHz mono samples: one pass up to 30 s, else the VAD's segments.
    /// `on_segment` sees each segment when it is done (false stops).
    pub fn transcribe(&self, pcm: &[f32], o: &TranscribeOptions, on_segment: &mut dyn FnMut(&Segment) -> bool) -> Result<Vec<Segment>> {
        if self.model.kind != Kind::Asr {
            bail!(
                "GigaAM {} is not a speech recognition model ({})",
                self.model.name,
                match self.model.kind {
                    Kind::Ssl => "an SSL encoder: its embeddings at /v1/embeddings, from input_audio parts",
                    _ => "the emotion classifier: its emotions at /v1/audio/transcriptions",
                }
            );
        }
        if pcm.len() <= SHORT_FORM_SAMPLES {
            let heads: Vec<HeadResult> = self.model.transcribe(pcm, o)?;
            let seg = Segment {
                start: 0.0,
                end: pcm.len() as f64 / SAMPLE_RATE as f64,
                heads,
            };
            on_segment(&seg);
            return Ok(vec![seg]);
        }
        let vad = self.vad()?;
        self.model.transcribe_longform(pcm, vad, &SegmentOptions::default(), o, on_segment)
    }

    /// The encode options of a request (the language for multilingual v2).
    pub fn encode_options(language: Option<&str>) -> EncodeOptions {
        EncodeOptions {
            language: language.map(str::to_string),
            future_context_ms: None,
        }
    }
}

/// Where the VAD is: fetched from [`VAD_REPO`] into the cache.
#[cfg(feature = "hf")]
fn vad_dir(cache_dir: Option<&Path>) -> Result<PathBuf> {
    crate::hf::resolve_files(VAD_REPO, VAD_FILES, cache_dir)
}

#[cfg(not(feature = "hf"))]
fn vad_dir(_cache_dir: Option<&Path>) -> Result<PathBuf> {
    bail!(
        "audio over 30 s needs the GigaAM VAD from {VAD_REPO} ({}): this build cannot fetch it",
        VAD_FILES.join(", ")
    )
}

/// A word-level tokenizer over a decoding's vocabulary (the blank is `<blank>`).
fn vocab_tokenizer(t: &super::Tokenizer) -> Result<crate::tokenizer::Tokenizer> {
    let mut vocab = serde_json::Map::new();
    for i in 0..t.len() {
        vocab.entry(t.piece(i as u32).to_string()).or_insert(serde_json::Value::from(i));
    }
    vocab.insert("<blank>".to_string(), serde_json::Value::from(t.len()));
    let j = serde_json::json!({
        "version": "1.0",
        "added_tokens": [],
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "<blank>"},
    });
    crate::tokenizer::from_value(&j).context("GigaAM vocabulary as a tokenizer")
}
