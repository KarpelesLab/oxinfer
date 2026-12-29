//! Streaming transcription with a Zapformer GigaAM model (the reference's `GigaAMStreaming`,
//! `gigaam/streaming.py`, MIT): audio arrives in pieces of any size; whole feature frames
//! (`center=False` log-mel, so each frame depends on its own samples only) go to the encoder's
//! stream ([`Zapformer::stream`]), which encodes whole chunks (`future_context_ms` / 40 ms
//! frames: 4, 8 or 16) with its per-layer caches; every head's greedy decoding continues on the
//! new frames, and each call returns the text that has grown since the last one (its trailing
//! U+FFFD, a partial UTF-8 byte sequence, held back until it completes). [`Stream::flush`]
//! encodes what is left and returns the rest.
//!
//! The feature extractor and the heads' decodings are the shared GigaAM ones, through the small
//! traits below.

use super::language::{LanguageConditioning, Languages};
use super::zapformer::{Zapformer, ZapformerState};
use anyhow::{Result, ensure};

/// Log-mel features without centering: frames of `n_fft` samples every `hop`.
pub trait FrameFeatures {
    fn n_fft(&self) -> usize;
    fn hop(&self) -> usize;
    fn mels(&self) -> usize;
    /// The features of `pcm` (exactly `(len - n_fft) / hop + 1` frames), `[frames, mels]`.
    fn frames(&self, pcm: &[f32]) -> Vec<f32>;
}

/// A head's greedy decoding that continues across calls (the reference's `DecoderStreamState`:
/// the previous label, the prediction network's state, the tokens so far).
pub trait StreamDecoder {
    /// Decodes `t` more encoder frames `[t, d]`.
    fn decode(&mut self, encoded: &[f32], t: usize) -> Result<()>;
    /// The text of every token so far.
    fn text(&self) -> String;
}

/// The model's parts a stream reads.
pub struct StreamModel<'m> {
    pub encoder: &'m Zapformer,
    pub languages: Option<&'m Languages>,
    pub features: &'m dyn FrameFeatures,
}

/// The new text of one head.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Piece {
    pub head: String,
    pub text: String,
}

/// One stream (one utterance; [`Stream::flush`] ends it).
pub struct Stream<'m> {
    model: StreamModel<'m>,
    cond: Option<LanguageConditioning>,
    state: ZapformerState,
    decoders: Vec<(String, Box<dyn StreamDecoder + 'm>)>,
    published: Vec<String>,
    wave: Vec<f32>,
    samples: usize,
    finished: bool,
}

/// Encoder frames per chunk for a future context in milliseconds (40 ms frames).
pub fn chunk_frames(future_context_ms: usize) -> usize {
    future_context_ms / 40
}

impl<'m> Stream<'m> {
    /// A stream at `future_context_ms` (160, 320 or 640 for the releases) with `left_context`
    /// encoder frames of history (their config's 32), conditioned on `language` (multilingual
    /// models; None is the model's default, `auto`), decoding with `decoders` (name, decoder).
    pub fn new(
        model: StreamModel<'m>,
        future_context_ms: usize,
        left_context: usize,
        language: Option<&str>,
        decoders: Vec<(String, Box<dyn StreamDecoder + 'm>)>,
    ) -> Result<Self> {
        let chunk = chunk_frames(future_context_ms);
        ensure!(chunk > 0, "future context {future_context_ms} ms is under one 40 ms frame");
        ensure!(
            model.features.mels() == model.encoder.config().in_channels,
            "the features do not match the encoder"
        );
        let cond = match model.languages {
            Some(l) => Some(l.condition(language)?),
            None => None,
        };
        let state = model.encoder.stream_state(chunk, left_context);
        Ok(Self {
            published: vec![String::new(); decoders.len()],
            model,
            cond,
            state,
            decoders,
            wave: Vec::new(),
            samples: 0,
            finished: false,
        })
    }

    /// Seconds of audio received.
    pub fn seconds(&self) -> f64 {
        self.samples as f64 / 16000.0
    }

    /// Feeds 16 kHz mono samples: the new text of every head (empty when nothing completed).
    pub fn push(&mut self, pcm: &[f32]) -> Result<Vec<Piece>> {
        self.step(pcm, false)
    }

    /// Ends the utterance: the remaining text of every head. Later calls return nothing.
    pub fn flush(&mut self) -> Result<Vec<Piece>> {
        self.step(&[], true)
    }

    fn step(&mut self, pcm: &[f32], last: bool) -> Result<Vec<Piece>> {
        if self.finished {
            return Ok(self
                .decoders
                .iter()
                .map(|(h, _)| Piece {
                    head: h.clone(),
                    text: String::new(),
                })
                .collect());
        }
        self.samples += pcm.len();
        self.wave.extend_from_slice(pcm);
        let f = self.model.features;
        let (n_fft, hop) = (f.n_fft(), f.hop());
        let frames = if self.wave.len() >= n_fft {
            (self.wave.len() - n_fft) / hop + 1
        } else {
            0
        };
        let feats = if frames > 0 {
            let count = (frames - 1) * hop + n_fft;
            let feats = f.frames(&self.wave[..count]);
            self.wave.drain(..frames * hop);
            feats
        } else {
            Vec::new()
        };
        let encoded = self.model.encoder.stream(&mut self.state, &feats, last, self.cond.as_ref())?;
        let mut encoded = encoded;
        if let (Some(l), Some(c)) = (self.model.languages, &self.cond) {
            l.fuse(&mut encoded, c);
        }
        let t = encoded.len() / self.model.encoder.config().d_model();
        if t > 0 {
            for (_, d) in self.decoders.iter_mut() {
                d.decode(&encoded, t)?;
            }
        }
        self.finished = last;
        let mut out = Vec::with_capacity(self.decoders.len());
        for ((head, d), published) in self.decoders.iter().zip(self.published.iter_mut()) {
            let mut text = d.text();
            if !last {
                while text.ends_with('\u{fffd}') {
                    text.pop();
                }
            }
            // The reference's `text[len(published):]`, in characters.
            let new: String = text.chars().skip(published.chars().count()).collect();
            *published = text;
            out.push(Piece {
                head: head.clone(),
                text: new,
            });
        }
        Ok(out)
    }
}
