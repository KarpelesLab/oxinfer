//! The Zapformer models (v4, multilingual v2) on the shared pieces: [`ZapEncoder`] is the
//! [`Encoder`] the heads read (the Zapformer, its language FiLM and late fusion), and the
//! feature extractor and the heads' decodings are what [`super::stream::Stream`] takes
//! ([`super::stream::FrameFeatures`], [`super::stream::StreamDecoder`]).

use super::language::Languages;
use super::stream::{FrameFeatures, Stream, StreamDecoder, StreamModel};
use super::zapformer::{Zapformer, ZapformerConfig};
use super::{AsrHead, DecodeState, EncodeOptions, Encoded, Encoder, FeatureExtractor, Features, GigaAm, Weights};
use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;

/// A Zapformer encoder with its language conditioning and streaming contexts.
pub struct ZapEncoder {
    pub enc: Zapformer,
    pub languages: Option<Languages>,
    /// `streaming.contexts`: (future context in ms, left context in encoder frames).
    pub contexts: Vec<(u32, usize)>,
}

impl ZapEncoder {
    /// The encoder of model configuration `cfg` (weights under `encoder.`, the language tables
    /// at the top).
    pub fn load(cfg: &Value, w: &Weights) -> Result<Self> {
        let section = cfg.get("encoder").context("configuration: no encoder section")?;
        let zc = ZapformerConfig::from_json(section)?;
        let p = w.prefix();
        let mut enc = Zapformer::load(w.files(), &format!("{p}encoder."), &zc)?;
        let languages =
            Languages::load(w.files(), p, cfg.get("language_conditioning"), &zc.layer_dims(), zc.d_model())?.map(|(l, film)| {
                enc.set_film(film);
                l
            });
        let contexts = cfg
            .get("streaming")
            .and_then(|s| s.get("contexts"))
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(|c| {
                        Some((
                            c.get("future_context_ms")?.as_u64()? as u32,
                            c.get("left_context").and_then(Value::as_u64).unwrap_or(32) as usize,
                        ))
                    })
                    .collect()
            })
            .unwrap_or_default();
        Ok(Self { enc, languages, contexts })
    }

    /// The left context of a future context (the configuration's, else 32 frames).
    pub fn left_context(&self, future_context_ms: u32) -> Result<usize> {
        if self.contexts.is_empty() {
            return Ok(32);
        }
        self.contexts
            .iter()
            .find(|c| c.0 == future_context_ms)
            .map(|c| c.1)
            .with_context(|| {
                format!(
                    "future context {future_context_ms} ms: this model streams at {} ms",
                    self.contexts.iter().map(|c| c.0.to_string()).collect::<Vec<_>>().join(", ")
                )
            })
    }
}

impl Encoder for ZapEncoder {
    fn dim(&self) -> usize {
        self.enc.config().d_model()
    }
    fn subsampling(&self) -> usize {
        self.enc.config().subsampling()
    }
    fn encode(&self, feats: &Features, opts: &EncodeOptions) -> Result<Encoded> {
        let cond = match &self.languages {
            Some(l) => Some(l.condition(opts.language.as_deref())?),
            None if opts.language.is_some() => None,
            None => None,
        };
        let (mut x, _, valid) = match opts.future_context_ms {
            None => self.enc.forward(&feats.data, feats.frames, feats.frames, cond.as_ref())?,
            Some(ms) => {
                let left = self.left_context(ms)?;
                let chunk = super::stream::chunk_frames(ms as usize);
                ensure!(chunk > 0, "future context {ms} ms is under one 40 ms frame");
                self.enc
                    .forward_chunked(&feats.data, feats.frames, feats.frames, chunk, left, cond.as_ref())?
            }
        };
        let d = self.dim();
        x.truncate(valid * d);
        if let (Some(l), Some(c)) = (&self.languages, &cond) {
            l.fuse(&mut x, c);
        }
        Ok(Encoded::new(x, d))
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

impl FrameFeatures for FeatureExtractor {
    fn n_fft(&self) -> usize {
        self.cfg.n_fft
    }
    fn hop(&self) -> usize {
        self.cfg.hop_length
    }
    fn mels(&self) -> usize {
        self.cfg.n_mels
    }
    fn frames(&self, pcm: &[f32]) -> Vec<f32> {
        debug_assert!(!self.cfg.center, "streaming needs features that are not centered");
        self.features(pcm).data
    }
}

/// A head's greedy decoding continued across calls (the previous label, the LSTM state and its
/// pending prediction, the frame offset) and the tokens so far.
pub struct HeadDecoder<'a> {
    pub head: &'a AsrHead,
    pub state: DecodeState,
    pub tokens: Vec<u32>,
    pub frames: Vec<usize>,
}

impl<'a> HeadDecoder<'a> {
    pub fn new(head: &'a AsrHead) -> Self {
        Self {
            state: head.head.new_state(),
            head,
            tokens: Vec::new(),
            frames: Vec::new(),
        }
    }
}

impl StreamDecoder for HeadDecoder<'_> {
    fn decode(&mut self, encoded: &[f32], t: usize) -> Result<()> {
        if t == 0 {
            return Ok(());
        }
        let d = encoded.len() / t;
        let e = Encoded::new(encoded[..t * d].to_vec(), d);
        let r = self.head.head.decode(&e, self.head.max_symbols, Some(&mut self.state));
        self.tokens.extend(r.tokens);
        self.frames.extend(r.frames);
        Ok(())
    }
    fn text(&self) -> String {
        self.head.tokenizer.decode(&self.tokens)
    }
}

impl GigaAm {
    /// The Zapformer encoder, None for a Conformer model.
    pub fn zapformer(&self) -> Option<&ZapEncoder> {
        self.encoder.as_any().downcast_ref::<ZapEncoder>()
    }

    /// A streaming transcription (the reference's `GigaAMStreaming`) at `future_context_ms`
    /// (160, 320 or 640), every head decoded (or only `head`), conditioned on `language`.
    pub fn stream(&self, future_context_ms: u32, language: Option<&str>, head: Option<&str>) -> Result<Stream<'_>> {
        let Some(z) = self.zapformer() else {
            bail!("{}: only the Zapformer models (v4, multilingual v2) stream", self.name);
        };
        let heads = self.chosen(head)?;
        let left = z.left_context(future_context_ms)?;
        let decoders: Vec<(String, Box<dyn StreamDecoder + '_>)> = heads
            .into_iter()
            .map(|h| (h.name.clone(), Box::new(HeadDecoder::new(h)) as Box<dyn StreamDecoder + '_>))
            .collect();
        Stream::new(
            StreamModel {
                encoder: &z.enc,
                languages: z.languages.as_ref(),
                features: &self.features,
            },
            future_context_ms as usize,
            left,
            language,
            decoders,
        )
    }
}
