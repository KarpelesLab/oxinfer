//! Local speech generation, transcription, translation and audio questions with
//! Zyphra's ZONOS3-Small, using the four GGUF components of the selected quantization.
pub(crate) mod bundle;
mod lm;
mod prompt;
mod sample;
mod wave;
use super::{ZonosOptions, codec::Decoder, file::Gg};
use crate::engine::CancelHandle;
use crate::tts::Speech;
use crate::{clock::Instant, engine::StopReason, tokenizer::Tokenizer, tts::SpeakStats};
use anyhow::{Context, Result, ensure};
pub use bundle::{cached, is_small};
use lm::{Lm, State};
use prompt::Prompt;
use sample::Sampler;
use serde::Deserialize;
use std::path::{Path, PathBuf};
use std::sync::{
    Arc, OnceLock,
    atomic::{AtomicBool, Ordering},
};
use wave::Wave;

const CONTEXT: usize = 16384;

/// The published repository, defaulting to Q4_0.
pub const REPO: &str = "Zyphra/ZONOS3-Small";

/// A voice can be described in the instructions or supplied as reference audio.
#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
#[non_exhaustive]
pub struct Speak {
    /// Generate a sound from a description instead of speaking the input.
    pub generate: bool,
    /// Enable explicit pause control. Speaker markers then begin separate turns.
    pub pauses: bool,
    /// Guidance scales. Set a scale to one to skip that extra model pass.
    pub reference_cfg: f32,
    pub instruction_cfg: f32,
    pub tag_cfg: f32,
    pub instructions: Option<String>,
    pub seed: u64,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub repetition_penalty: f32,
    /// Maximum output length at 15 frames per second.
    pub max_frames: usize,
    /// Mono PCM samples and their sample rate. One clip per speaker.
    #[serde(skip)]
    pub references: Vec<(Vec<f32>, u32)>,
    /// Optional transcripts in the same order.
    pub transcripts: Vec<String>,
}
impl Default for Speak {
    fn default() -> Self {
        Self {
            generate: false,
            pauses: true,
            reference_cfg: 1.4,
            instruction_cfg: 2.,
            tag_cfg: 1.5,
            instructions: None,
            seed: 0,
            temperature: 0.75,
            top_p: 0.5,
            top_k: 80,
            repetition_penalty: 2.4,
            max_frames: 1800,
            references: Vec::new(),
            transcripts: Vec::new(),
        }
    }
}

/// Settings for transcription, translation and chat. By default decoding is greedy.
#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
#[non_exhaustive]
pub struct Text {
    pub instructions: Option<String>,
    /// Target language for speech translation. Omit for transcription.
    pub language: Option<String>,
    /// Completed chat turns, in chronological order. Audio goes on the current turn.
    pub history: Vec<(String, String)>,
    /// Use the dedicated audio captioning task.
    pub caption: bool,
    pub seed: u64,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub max_tokens: usize,
}
impl Default for Text {
    fn default() -> Self {
        Self {
            instructions: None,
            language: None,
            history: Vec::new(),
            caption: false,
            seed: 0,
            temperature: 0.,
            top_p: 1.,
            top_k: 0,
            max_tokens: 2048,
        }
    }
}

// Also probe the current HTTP connection at row and encoder tile boundaries.
// Outside a server request the per-instance cancellation handle suffices.
fn cancelled(flag: &AtomicBool) -> bool {
    #[cfg(all(feature = "server", not(target_arch = "wasm32")))]
    if crate::server::request_cancelled() {
        return true;
    }
    flag.load(Ordering::Relaxed)
}

/// Memory-mapped Small backbone with independent, lazily opened input and output codecs.
/// A plain chat request touches neither codec.
pub struct Small {
    backbone: PathBuf,
    decoder_path: PathBuf,
    lm: Lm,
    tok: Tokenizer,
    wave: OnceLock<Wave>,
    decoder: OnceLock<Decoder>,
    bytes: usize,
    cancel: Arc<AtomicBool>,
}

impl Small {
    /// Resolve one backbone together with the three shared GGUF components.
    pub fn resolve(model: &str, opts: &ZonosOptions) -> Result<(PathBuf, PathBuf)> {
        bundle::resolve(model, opts)
    }

    pub fn load(model: &str, opts: &ZonosOptions) -> Result<Self> {
        if let Some(n) = opts.threads {
            let mut o = crate::pool::options();
            o.threads = n;
            crate::pool::configure_with(o);
        }
        let (backbone, decoder_path) = Self::resolve(model, opts)?;
        let dir = backbone.parent().unwrap_or(Path::new("."));
        let lm = Lm::load(&Gg::open(&backbone, "zonos3_small")?, opts.exact)?;
        ensure!(
            lm.audio_len() == 40980 && lm.text_len() == 41088,
            "unexpected ZONOS3-Small output heads"
        );
        let tok = Tokenizer::from_bytes(lm.tokenizer_json.as_bytes()).context("ZONOS3-Small embedded tokenizer")?;
        let mut bytes = lm.weight_bytes;
        for file in [&decoder_path, &dir.join("wave-encoder.gguf"), &dir.join("refcomp.gguf")] {
            bytes = bytes.saturating_add(usize::try_from(file.metadata()?.len())?);
        }
        Ok(Self {
            backbone,
            decoder_path,
            lm,
            tok,
            wave: OnceLock::new(),
            decoder: OnceLock::new(),
            bytes,
            cancel: Arc::new(AtomicBool::new(false)),
        })
    }

    /// Total file size of this variant, including its three companions.
    pub fn weight_bytes(&self) -> usize {
        self.bytes
    }
    pub fn backbone(&self) -> &Path {
        &self.backbone
    }
    pub fn cancel_handle(&self) -> CancelHandle {
        CancelHandle::from_flag(self.cancel.clone())
    }

    fn wave(&self) -> Result<&Wave> {
        if self.wave.get().is_none() {
            let w = Wave::load(self.backbone.parent().unwrap_or(Path::new(".")))?;
            let _ = self.wave.set(w);
        }
        Ok(self.wave.get().expect("just set"))
    }

    fn decoder(&self) -> Result<&Decoder> {
        if self.decoder.get().is_none() {
            let decoder = Decoder::load(&Gg::open(&self.decoder_path, "mossdual_istft")?)?;
            ensure!(
                decoder.n_codebooks == 10 && decoder.codebook_size == 4096 && decoder.sample_rate == 44100,
                "{}: incompatible ZONOS3-Small decoder",
                self.decoder_path.display()
            );
            let _ = self.decoder.set(decoder);
        }
        Ok(self.decoder.get().expect("just set"))
    }

    // Keep the temporary projection buffers bounded even for several minutes of audio.
    fn prefill(&self, state: &mut State, p: &Prompt<'_>) -> Result<Vec<f32>> {
        const CHUNK: usize = 32;
        ensure!(
            !p.rows.is_empty() && p.rows.len() <= CONTEXT.saturating_sub(state.pos),
            "ZONOS3-Small prompt exceeds {CONTEXT} rows"
        );
        let mut hidden = Vec::new();
        for (i, rows) in p.rows.chunks(CHUNK).enumerate() {
            ensure!(!cancelled(&self.cancel), "cancelled");
            let start = i * CHUNK;
            let local: Vec<_> = p
                .overrides
                .iter()
                .filter(|(pos, _)| (start..start + rows.len()).contains(pos))
                .map(|&(pos, v)| (pos - start, v))
                .collect();
            hidden = self.lm.forward(state, rows, &local)?;
        }
        Ok(hidden.split_off(hidden.len() - self.lm.dim()))
    }

    /// Transcribe mono PCM or translate it to the target language in the request.
    pub fn transcribe(&self, pcm: &[f32], sample_rate: u32, o: &Text) -> Result<String> {
        ensure!(!pcm.is_empty(), "transcription needs an audio clip");
        Ok(self.answer(pcm, sample_rate, None, o)?.0)
    }

    /// Ask a question with optional audio, or supply just the audio as a user turn.
    pub fn chat(&self, pcm: &[f32], sample_rate: u32, question: &str, o: &Text) -> Result<String> {
        Ok(self.chat_counted(pcm, sample_rate, question, o)?.0)
    }

    /// Returns the answer, prompt rows (including audio), and sampled rows.
    pub fn chat_counted(&self, pcm: &[f32], sample_rate: u32, question: &str, o: &Text) -> Result<(String, usize, usize)> {
        ensure!(
            !question.trim().is_empty() || !pcm.is_empty(),
            "ZONOS3-Small chat needs text or audio"
        );
        self.answer(pcm, sample_rate, Some(question), o)
    }

    fn answer(&self, pcm: &[f32], sample_rate: u32, question: Option<&str>, o: &Text) -> Result<(String, usize, usize)> {
        self.cancel.store(false, Ordering::Relaxed);
        ensure!((1..=CONTEXT).contains(&o.max_tokens), "max_tokens must be in 1..={CONTEXT}");
        let mut sampler = Sampler::new(o.temperature, o.top_k, o.top_p, o.seed)?;
        let emb = if pcm.is_empty() {
            None
        } else {
            ensure!(
                sample_rate > 0 && pcm.len() as u64 <= 300 * sample_rate as u64,
                "ZONOS3-Small accepts up to 300 seconds of user audio"
            );
            Some(self.wave()?.encode_with_cancel(pcm, sample_rate as usize, 4, &self.cancel)?)
        };
        let p = prompt::question(&self.tok, self.lm.dim(), emb.as_deref(), question, o)?;
        let mut state = State::default();
        let mut h = self.prefill(&mut state, &p)?;
        let mut ids = Vec::new();
        let mut count = 0;
        loop {
            ensure!(!cancelled(&self.cancel), "cancelled");
            let id = sampler.text(&self.lm.text(&h), question.is_none())?;
            count += 1;
            if id == prompt::END {
                break;
            }
            ids.push(id);
            if count == o.max_tokens || state.pos >= CONTEXT {
                break;
            }
            h = self.lm.forward(&mut state, &[prompt::text_row(id)], &[])?;
        }
        Ok((prompt::decode(&self.tok, &ids)?, p.rows.len(), count))
    }

    /// Synthesize speech, or generate audio from a description with `generate`.
    pub fn speak(&self, text: &str, o: &Speak) -> Result<Speech> {
        let begin = Instant::now();
        self.cancel.store(false, Ordering::Relaxed);
        ensure!(!text.trim().is_empty(), "ZONOS3-Small needs text");
        ensure!((1..=9000).contains(&o.max_frames), "max_frames must be in 1..=9000");
        ensure!(
            o.repetition_penalty.is_finite() && o.repetition_penalty > 0.,
            "repetition_penalty must be positive"
        );
        ensure!(
            o.references.len() <= 16 && (o.transcripts.is_empty() || o.transcripts.len() == o.references.len()),
            "supply up to 16 voices, optionally with one transcript per voice"
        );
        ensure!(
            !o.generate || o.references.is_empty(),
            "sound generation does not use voice references"
        );
        let mut sampler = Sampler::new(o.temperature, o.top_k, o.top_p, o.seed)?;
        let mut seconds = 0.;
        for (pcm, sr) in &o.references {
            ensure!(
                *sr > 0 && pcm.len() >= *sr as usize,
                "each reference must have at least a second of audio"
            );
            seconds += pcm.len() as f64 / *sr as f64;
        }
        ensure!(seconds <= 240., "voice references exceed 240 seconds");
        let embeddings = o
            .references
            .iter()
            .map(|(pcm, sr)| self.wave()?.encode_with_cancel(pcm, *sr as usize, 2, &self.cancel))
            .collect::<Result<Vec<_>>>()?;
        let mut branches = prompt::speech(&self.tok, self.lm.dim(), text, &embeddings, o)?;
        let decoder = self.decoder()?;
        let mut states = vec![State::default(); branches.len()];
        let mut codes = Vec::new();
        let mut prompt_tokens = 0;
        let mut tokens = 0;
        let mut finish = StopReason::Stop;
        let mut previous = None;
        let mut prefill_secs = begin.elapsed().as_secs_f64();
        let mut recent = Vec::new();
        for turn in 0..branches[0].turns.len() {
            let start = Instant::now();
            let mut hidden = Vec::new();
            let mut limit = o.max_frames - codes.len() / 10;
            for (i, (b, state)) in branches.iter_mut().zip(&mut states).enumerate() {
                let mut p = std::mem::take(&mut b.prefix);
                if i == 0 {
                    prompt_tokens += p.rows.len() + b.turns[turn].len();
                }
                p.rows.extend(previous);
                p.rows.append(&mut b.turns[turn]);
                ensure!(
                    state.pos + p.rows.len() + 10 < CONTEXT,
                    "ZONOS3-Small speech exceeds the {CONTEXT}-row context"
                );
                hidden.extend(self.prefill(state, &p)?);
                limit = limit.min(CONTEXT - state.pos - 10);
            }
            prefill_secs += start.elapsed().as_secs_f64();
            let first = recent.len();
            let mut end = None;
            let n = loop {
                if cancelled(&self.cancel) {
                    finish = StopReason::Cancelled;
                    break (recent.len() - first).saturating_sub(9).min(end.unwrap_or(limit));
                }
                let mut logits = self.lm.audio(&hidden);
                let (base, others) = logits.split_at_mut(self.lm.audio_len());
                if !others.is_empty() {
                    for (i, x) in base.iter_mut().enumerate() {
                        let full = *x;
                        for (b, other) in branches[1..].iter().zip(others.chunks_exact(self.lm.audio_len())) {
                            *x += b.gain * (full - other[i]);
                        }
                    }
                }
                let j = recent.len() - first;
                let row = sampler.audio(base, &recent, j, limit, o.repetition_penalty)?;
                recent.push(row);
                tokens += 1;
                if end.is_none() {
                    end = sample::end_frame(&row, j);
                }
                if let Some(n) = end
                    && j + 1 >= n + 10
                {
                    previous = Some(row);
                    if n == limit {
                        finish = StopReason::Length;
                    }
                    break n;
                }
                hidden.clear();
                for state in &mut states {
                    hidden.extend(self.lm.forward(state, &[row], &[])?);
                }
            };
            sample::frames(&recent[first..], n, &mut codes);
            if !matches!(finish, StopReason::Stop) {
                break;
            }
        }
        let frames = codes.len() / 10;
        let t = Instant::now();
        let audio = crate::tts::Audio {
            samples: super::decode_samples(decoder, &codes, frames, None)?,
            sample_rate: decoder.sample_rate,
        };
        let snac_secs = t.elapsed().as_secs_f64();
        let total_secs = begin.elapsed().as_secs_f64();
        let stats = SpeakStats {
            prompt_tokens,
            tokens,
            frames,
            dropped_tokens: 0,
            loops: 0,
            audio_secs: audio.duration_secs(),
            prefill_secs,
            generate_secs: (total_secs - snac_secs - prefill_secs).max(0.),
            snac_secs,
            total_secs,
            first_chunk_secs: None,
        };
        Ok(Speech {
            audio,
            tokens: codes,
            frames: Vec::new(),
            finish,
            stats,
        })
    }
}

#[cfg(test)]
pub(crate) fn write_test_bundle(dir: &Path) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let json = crate::inkling::tiny::byte_tokenizer(&["<|endoftext|>"], 256).to_string();
    lm::tiny::write(&dir.join("backbone-q4_0.gguf"), &json)?;
    super::tiny::write_codec_sized(&dir.join("zac.gguf"), 10, 4096, 44100)?;
    for name in ["wave-encoder.gguf", "refcomp.gguf"] {
        std::fs::write(dir.join(name), [0])?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn small_end_to_end_without_published_weights() -> Result<()> {
        let dir = crate::testdir::path("zonos-small-runtime");
        write_test_bundle(&dir)?;
        crate::gpu::on_cpu(|| {
            let m = Small::load(&dir.to_string_lossy(), &ZonosOptions::default())?;
            let text = Text {
                max_tokens: 2,
                ..Text::default()
            };
            let (_, input, output) = m.chat_counted(&[], 0, "hi", &text)?;
            assert_eq!(input, 7);
            assert!((1..=2).contains(&output));
            assert!(m.decoder.get().is_none() && m.wave.get().is_none());
            assert!(m.transcribe(&[], 16000, &text).is_err());
            assert!(m.transcribe(&[0.; 10], 0, &text).is_err());
            let mut o = Speak {
                max_frames: 2,
                seed: 37,
                instructions: Some("warm".into()),
                ..Speak::default()
            };
            let a = m.speak("hello", &o)?;
            assert_eq!(a.tokens.len(), 10 * a.stats.frames);
            assert_eq!(a.stats.tokens, a.stats.frames + 10);
            assert_eq!(a.audio.sample_rate, 44100);
            assert_eq!(a.audio.samples.len(), a.stats.frames * m.decoder()?.hop);
            assert!(a.audio.samples.iter().all(|v| v.is_finite() && v.abs() <= 1.));
            assert_eq!(m.speak("hello", &o)?.tokens, a.tokens);
            o.generate = true;
            assert!(m.speak("footsteps", &o).is_err());
            o.instructions = None;
            assert!(!m.speak("footsteps", &o)?.tokens.is_empty());
            o.max_frames = 0;
            assert!(m.speak("hello", &o).is_err());
            assert!(m.wave.get().is_none());
            Ok(())
        })
    }
}
