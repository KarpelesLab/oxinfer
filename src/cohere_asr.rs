//! Cohere Transcribe 2 (`cohere_asr_v2`, CohereLabs/cohere-transcribe-2.0 and its Nano
//! sibling), as transformers' `CohereAsrV2ForConditionalGeneration` with its
//! `CohereAsrFeatureExtractor` and `CohereAsrV2Processor` runs it:
//!
//! - Features: the feature extractor's deterministic dither (1e-5 times `torch.randn` of a
//!   generator seeded with the number of samples, [`crate::torch_rng`]), pre-emphasis 0.97, a
//!   centered STFT (512 points, a 400-sample symmetric Hann window every 160 samples, zero
//!   padding), 128 Slaney mel bins of the power spectrum, `ln(x + 2^-24)`, each bin normalized
//!   over the `samples / 160` valid frames (unbiased deviation, plus 1e-5).
//! - The encoder (a FastConformer): three stride-2 convolutions over time and frequency (the
//!   last two depthwise then pointwise, SiLU), a projection, then macaron Conformer blocks with
//!   pre-RMSNorm: half a SwiGLU feed-forward, self-attention with RMSNorm on each head's queries
//!   and keys and rotary positions, a convolution module (pointwise, GLU, depthwise over time,
//!   batch norm, SiLU, pointwise), the other half feed-forward; a final RMSNorm.
//! - The decoder: the encoder output projected to its width, pre-RMSNorm layers of causal
//!   grouped-query self-attention (QK RMSNorm, rotary positions), cross-attention (QK RMSNorm)
//!   and a SwiGLU feed-forward, a final RMSNorm and the tied output projection.
//! - The prompt: `▁<|startofcontext|><|startoftranscript|><|pnc|><|mode|><|lang|>` with the
//!   transcript mode (`verbatim` or `clean`) and the language (`<|unklang|>` lets the model detect
//!   it); greedy decoding (or sampling) up to `<|endoftext|>` or `max_length` tokens.
//! - Long audio (over `max_audio_clip_s - overlap_chunk_second`, 30 s): split at the quietest
//!   100 ms of the last 5 s before each 35 s boundary, each chunk transcribed on its own and the
//!   texts joined with a space (none for Chinese and Japanese).
//! - Word timestamps: the word timestamp head (a CTC classifier on an early encoder block) is
//!   force-aligned on the transcript's words (their labels from the alignment tokenizer), then
//!   the word boundary head (dilated convolutions over a later block and the features, per 10 ms
//!   frame) moves each start and end to the best-scored frame near it, as
//!   `CohereAsrV2Processor.align_word_timestamps` does.

use crate::engine::Flow;
use crate::kernels::*;
use crate::model::{LayerCache, Lin, Quant, attention_masked, linear};
use crate::safetensors::ModelFiles;
use crate::tokenizer::Tokenizer;
use anyhow::{Context, Result, bail};
use serde_json::Value;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

/// `model_type` of the checkpoints.
pub const MODEL_TYPE: &str = "cohere_asr_v2";
/// The folder of the word timestamp head's vocabulary, beside the checkpoint.
pub const ALIGNMENT_TOKENIZER_DIR: &str = "alignment_tokenizer";

/// Whether `dir` holds a Cohere Transcribe 2 checkpoint.
pub fn is_cohere_asr(dir: &Path) -> bool {
    crate::config::model_type(dir).is_ok_and(|t| t == MODEL_TYPE)
}

/// The batch norm's epsilon (`nn.BatchNorm1d`'s default).
const BN_EPS: f32 = 1e-5;
/// Added to the mel energies before the logarithm.
const LOG_GUARD: f32 = 1.0 / 16_777_216.0;
/// Added to each mel bin's deviation.
const STD_EPS: f32 = 1e-5;
/// The window of the energy search when splitting long audio, in samples.
const ENERGY_WINDOW: usize = 1600;

/// The encoder (`encoder_config`).
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct EncoderConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f64,
    pub mlp_bias: bool,
    pub attention_bias: bool,
    pub convolution_bias: bool,
    pub conv_kernel_size: usize,
    pub subsampling_factor: usize,
    pub subsampling_conv_channels: usize,
    pub subsampling_conv_kernel_size: usize,
    pub subsampling_conv_stride: usize,
    pub num_mel_bins: usize,
}

/// The decoder (`decoder_config`).
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct DecoderConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f64,
    pub mlp_bias: bool,
    pub attention_bias: bool,
    pub max_position_embeddings: usize,
}

/// The word timestamp and word boundary heads (`alignment_head_config`).
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct AlignmentConfig {
    /// The encoder block the word timestamp (CTC) head reads.
    pub word_timestamp_layer: usize,
    /// Classes of the CTC head (the alignment vocabulary and the blank).
    pub vocab_size: usize,
    /// The encoder block the word boundary head reads.
    pub word_boundary_layer: usize,
    pub hidden_size: usize,
    pub kernel_size: usize,
    pub word_boundary_dilations: Vec<usize>,
}

/// The feature extractor and processor settings (`processor_config.json`).
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct FeatureConfig {
    pub sampling_rate: usize,
    pub n_fft: usize,
    pub win_length: usize,
    pub hop_length: usize,
    pub preemphasis: f32,
    pub dither: f32,
    pub max_audio_clip_s: f64,
    pub overlap_chunk_second: f64,
    pub word_boundary_window_frames: usize,
    pub word_boundary_penalty: f64,
    pub word_boundary_min_duration_frames: usize,
}

/// A checkpoint's settings.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct CohereConfig {
    pub encoder: EncoderConfig,
    pub decoder: DecoderConfig,
    pub alignment: Option<AlignmentConfig>,
    pub features: FeatureConfig,
    pub decoder_start_token_id: u32,
    pub eos_token_id: u32,
    /// Tokens of a sequence at most, the prompt included (`generation_config.json`).
    pub max_length: usize,
    /// The prompt's languages (`prompt_slots.language.values`).
    pub languages: Vec<String>,
    /// The prompt's transcript modes, the first the default.
    pub transcript_modes: Vec<String>,
}

fn get_usize(v: &Value, k: &str, default: usize) -> usize {
    v.get(k).and_then(Value::as_u64).map_or(default, |x| x as usize)
}

fn get_f64(v: &Value, k: &str, default: f64) -> f64 {
    v.get(k).and_then(Value::as_f64).unwrap_or(default)
}

fn get_bool(v: &Value, k: &str, default: bool) -> bool {
    v.get(k).and_then(Value::as_bool).unwrap_or(default)
}

fn rope_theta(v: &Value) -> f64 {
    v.get("rope_parameters")
        .and_then(|r| r.get("rope_theta"))
        .and_then(Value::as_f64)
        .or_else(|| v.get("rope_theta").and_then(Value::as_f64))
        .unwrap_or(10000.0)
}

fn check_act(v: &Value, k: &str, want: &str) -> Result<()> {
    match v.get(k).and_then(Value::as_str) {
        None => Ok(()),
        Some(a) if a == want => Ok(()),
        Some(a) => bail!("{k} {a:?} is not supported (only {want})"),
    }
}

impl CohereConfig {
    /// Reads `config.json`, `processor_config.json` and `generation_config.json` of `dir`.
    pub fn load(dir: &Path) -> Result<Self> {
        let raw: Value = crate::config::read_config(&dir.join("config.json"))?;
        let read_opt = |name: &str| -> Result<Value> {
            let p = dir.join(name);
            if p.exists() {
                Ok(crate::config::read_config_as(&p).with_context(|| name.to_string())?)
            } else {
                Ok(Value::Null)
            }
        };
        Self::from_json(&raw, &read_opt("processor_config.json")?, &read_opt("generation_config.json")?)
    }

    /// The settings from the three files' contents (Null for a missing one).
    pub fn from_json(raw: &Value, processor: &Value, generation: &Value) -> Result<Self> {
        let mt = raw.get("model_type").and_then(Value::as_str).unwrap_or_default();
        if mt != MODEL_TYPE {
            bail!("model_type {mt:?} is not {MODEL_TYPE}");
        }
        let e = raw.get("encoder_config").context("config.json has no encoder_config")?;
        let d = raw.get("decoder_config").context("config.json has no decoder_config")?;
        for (v, k) in [
            (e, "hidden_act"),
            (e, "subsampling_act"),
            (e, "subsampler_hidden_act"),
            (d, "hidden_act"),
        ] {
            check_act(v, k, "silu")?;
        }
        let ehs = get_usize(e, "hidden_size", 1280);
        let enh = get_usize(e, "num_attention_heads", 8);
        let encoder = EncoderConfig {
            hidden_size: ehs,
            num_hidden_layers: get_usize(e, "num_hidden_layers", 48),
            num_attention_heads: enh,
            head_dim: e.get("head_dim").and_then(Value::as_u64).map_or(ehs / enh.max(1), |x| x as usize),
            intermediate_size: get_usize(e, "intermediate_size", 3840),
            rms_norm_eps: get_f64(e, "rms_norm_eps", 2.44140625e-10) as f32,
            rope_theta: rope_theta(e),
            mlp_bias: get_bool(e, "mlp_bias", true),
            attention_bias: get_bool(e, "attention_bias", false),
            convolution_bias: get_bool(e, "convolution_bias", true),
            conv_kernel_size: get_usize(e, "conv_kernel_size", 9),
            subsampling_factor: get_usize(e, "subsampling_factor", 8),
            subsampling_conv_channels: get_usize(e, "subsampling_conv_channels", 256),
            subsampling_conv_kernel_size: get_usize(e, "subsampling_conv_kernel_size", 3),
            subsampling_conv_stride: get_usize(e, "subsampling_conv_stride", 2),
            num_mel_bins: get_usize(e, "num_mel_bins", 128),
        };
        if encoder.head_dim * encoder.num_attention_heads != encoder.hidden_size {
            bail!("encoder: {} heads of {} do not make {}", enh, encoder.head_dim, ehs);
        }
        if !encoder.subsampling_factor.is_power_of_two() || encoder.subsampling_factor < 2 {
            bail!("encoder: subsampling_factor {} is not a power of two", encoder.subsampling_factor);
        }
        if encoder.subsampling_conv_stride != 2 {
            bail!("encoder: subsampling_conv_stride {} (only 2)", encoder.subsampling_conv_stride);
        }
        if encoder.conv_kernel_size.is_multiple_of(2) || encoder.subsampling_conv_kernel_size.is_multiple_of(2) {
            bail!("encoder: convolution kernels must be odd");
        }
        let dhs = get_usize(d, "hidden_size", 1024);
        let dnh = get_usize(d, "num_attention_heads", 8);
        let decoder = DecoderConfig {
            vocab_size: get_usize(d, "vocab_size", get_usize(raw, "vocab_size", 16384)),
            hidden_size: dhs,
            num_hidden_layers: get_usize(d, "num_hidden_layers", 8),
            num_attention_heads: dnh,
            num_key_value_heads: get_usize(d, "num_key_value_heads", dnh),
            head_dim: d.get("head_dim").and_then(Value::as_u64).map_or(dhs / dnh.max(1), |x| x as usize),
            intermediate_size: get_usize(d, "intermediate_size", 3072),
            rms_norm_eps: get_f64(d, "rms_norm_eps", 2.44140625e-10) as f32,
            rope_theta: rope_theta(d),
            mlp_bias: get_bool(d, "mlp_bias", false),
            attention_bias: get_bool(d, "attention_bias", false),
            max_position_embeddings: get_usize(d, "max_position_embeddings", 4096),
        };
        if decoder.num_key_value_heads == 0 || !decoder.num_attention_heads.is_multiple_of(decoder.num_key_value_heads) {
            bail!("decoder: {} heads over {} key-value heads", dnh, decoder.num_key_value_heads);
        }
        let alignment = match raw.get("alignment_head_config") {
            Some(a) if a.is_object() => {
                let dil: Vec<usize> = match a.get("word_boundary_dilations") {
                    Some(Value::Array(v)) => v.iter().filter_map(Value::as_u64).map(|x| x as usize).collect(),
                    _ => vec![1, 2, 4, 8],
                };
                check_act(a, "hidden_act", "gelu")?;
                let c = AlignmentConfig {
                    word_timestamp_layer: get_usize(a, "word_timestamp_layer", 8),
                    vocab_size: get_usize(a, "vocab_size", 14965),
                    word_boundary_layer: get_usize(a, "word_boundary_layer", 24),
                    hidden_size: get_usize(a, "hidden_size", 256),
                    kernel_size: get_usize(a, "kernel_size", 5),
                    word_boundary_dilations: dil,
                };
                if c.word_timestamp_layer >= encoder.num_hidden_layers || c.word_boundary_layer >= encoder.num_hidden_layers {
                    bail!("alignment_head_config reads encoder blocks past the last");
                }
                if c.kernel_size.is_multiple_of(2) {
                    bail!("alignment_head_config: kernel_size {} must be odd", c.kernel_size);
                }
                Some(c)
            }
            _ => None,
        };
        let fe = processor.get("feature_extractor").unwrap_or(processor);
        let features = FeatureConfig {
            sampling_rate: get_usize(fe, "sampling_rate", 16000),
            n_fft: get_usize(fe, "n_fft", 512),
            win_length: get_usize(fe, "win_length", 400),
            hop_length: get_usize(fe, "hop_length", 160),
            preemphasis: get_f64(fe, "preemphasis", 0.97) as f32,
            dither: get_f64(fe, "dither", 1e-5) as f32,
            max_audio_clip_s: get_f64(fe, "max_audio_clip_s", 35.0),
            overlap_chunk_second: get_f64(fe, "overlap_chunk_second", 5.0),
            word_boundary_window_frames: get_usize(processor, "word_boundary_window_frames", 48),
            word_boundary_penalty: get_f64(processor, "word_boundary_penalty", 0.05),
            word_boundary_min_duration_frames: get_usize(processor, "word_boundary_min_duration_frames", 6),
        };
        if fe
            .get("feature_size")
            .and_then(Value::as_u64)
            .is_some_and(|n| n as usize != encoder.num_mel_bins)
        {
            bail!(
                "processor_config.json: feature_size does not match the encoder's {} mel bins",
                encoder.num_mel_bins
            );
        }
        if features.win_length > features.n_fft
            || features.n_fft > 1 << 16
            || features.hop_length == 0
            || features.sampling_rate == 0
            || features.sampling_rate > 1 << 20
        {
            bail!("processor_config.json: bad STFT settings");
        }
        // (Long audio is cut in chunks of the clip less the overlap.)
        let (clip, overlap) = (features.max_audio_clip_s, features.overlap_chunk_second);
        if !(clip.is_finite() && overlap.is_finite() && 0.0 <= overlap && overlap < clip && clip <= 3600.0) {
            bail!("processor_config.json: clips of {clip} s overlapping by {overlap} s");
        }
        let slot = |name: &str| processor.get("prompt_slots").and_then(|s| s.get(name));
        let strings = |v: Option<&Value>| -> Vec<String> {
            v.and_then(|v| v.get("values"))
                .and_then(Value::as_array)
                .map(|a| a.iter().filter_map(Value::as_str).map(str::to_string).collect())
                .unwrap_or_default()
        };
        let mut languages = strings(slot("language"));
        if languages.is_empty() {
            languages = ["ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"]
                .map(str::to_string)
                .to_vec();
        }
        let mut transcript_modes = strings(slot("transcript_mode"));
        if transcript_modes.is_empty() {
            transcript_modes = vec!["verbatim".into(), "clean".into()];
        }
        if let Some(def) = slot("transcript_mode").and_then(|s| s.get("default")).and_then(Value::as_str)
            && let Some(i) = transcript_modes.iter().position(|m| m == def)
        {
            transcript_modes.swap(0, i);
        }
        let id = |k: &str, default: u32| {
            generation
                .get(k)
                .and_then(Value::as_u64)
                .or_else(|| raw.get(k).and_then(Value::as_u64))
                .map_or(default, |x| x as u32)
        };
        let (start, eos) = (id("decoder_start_token_id", 13764), id("eos_token_id", 3));
        if start as usize >= decoder.vocab_size || eos as usize >= decoder.vocab_size {
            bail!(
                "decoder start / end token {start} / {eos} past the {} of the vocabulary",
                decoder.vocab_size
            );
        }
        Ok(Self {
            encoder,
            decoder,
            alignment,
            features,
            decoder_start_token_id: start,
            eos_token_id: eos,
            max_length: generation.get("max_length").and_then(Value::as_u64).map_or(512, |x| x as usize),
            languages,
            transcript_modes,
        })
    }
}

/// A matrix `[n_out, n_in]` (any tensor of that many values: convolution kernels of width 1 too)
/// stored as bf16 or quantized at `q`.
fn mat<'a>(files: &'a ModelFiles, name: &str, n_out: usize, n_in: usize, q: Quant) -> Result<Lin<'a>> {
    let info = files.info(name).with_context(|| format!("missing tensor {name}"))?;
    if info.shape.iter().product::<usize>() != n_out * n_in {
        bail!("tensor {name} has shape {:?}, expected [{n_out}, {n_in}]", info.shape);
    }
    if info.shape.len() == 2 {
        return crate::model::load_lin(files, name, n_out, n_in, q);
    }
    files.note_use(name, true, false);
    let w = files.bf16(name)?;
    Ok(match q {
        Quant::Q8 => Lin::q8(crate::quant::quantize_bf16(w, n_out, n_in)),
        Quant::Q4 => Lin::q4(crate::quant::quantize_q4(w, n_out, n_in)),
        Quant::Bf16 => Lin::bf16(w),
    })
}

/// A float32 copy of a tensor of `n` values.
fn vector(files: &ModelFiles, name: &str, n: usize) -> Result<Vec<f32>> {
    let info = files.info(name).with_context(|| format!("missing tensor {name}"))?;
    if info.shape.iter().product::<usize>() != n {
        bail!("tensor {name} has shape {:?}, expected {n} values", info.shape);
    }
    files.f32(name)
}

fn opt_vector(files: &ModelFiles, name: &str, n: usize, present: bool) -> Result<Option<Vec<f32>>> {
    if present { Ok(Some(vector(files, name, n)?)) } else { Ok(None) }
}

/// `y += b` on every row.
fn add_bias(y: &mut [f32], b: Option<&[f32]>) {
    if let Some(b) = b {
        let n = b.len();
        for_chunks(y, n, y.len() > 64 * n, |_, r| {
            for (v, &x) in r.iter_mut().zip(b) {
                *v += x;
            }
        });
    }
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// A SwiGLU feed-forward block.
struct Ffn<'a> {
    gate: Lin<'a>,
    up: Lin<'a>,
    down: Lin<'a>,
    gate_b: Option<Vec<f32>>,
    up_b: Option<Vec<f32>>,
    down_b: Option<Vec<f32>>,
    d: usize,
    inter: usize,
}

impl<'a> Ffn<'a> {
    fn load(files: &'a ModelFiles, p: &str, d: usize, inter: usize, bias: bool, q: Quant) -> Result<Self> {
        Ok(Self {
            gate: mat(files, &format!("{p}gate_proj.weight"), inter, d, q)?,
            up: mat(files, &format!("{p}up_proj.weight"), inter, d, q)?,
            down: mat(files, &format!("{p}down_proj.weight"), d, inter, q)?,
            gate_b: opt_vector(files, &format!("{p}gate_proj.bias"), inter, bias)?,
            up_b: opt_vector(files, &format!("{p}up_proj.bias"), inter, bias)?,
            down_b: opt_vector(files, &format!("{p}down_proj.bias"), d, bias)?,
            d,
            inter,
        })
    }

    /// `down(silu(gate x) * up x)` over the `t` rows of `x`.
    fn forward(&self, x: &[f32], t: usize) -> Vec<f32> {
        let (d, inter) = (self.d, self.inter);
        let mut g = vec![0f32; t * inter];
        let mut u = vec![0f32; t * inter];
        crate::model::linear_multi(&mut [(&self.gate, inter, &mut g), (&self.up, inter, &mut u)], d, x, t);
        add_bias(&mut g, self.gate_b.as_deref());
        add_bias(&mut u, self.up_b.as_deref());
        for_chunks(&mut g, inter, t > 1, |i, r| {
            for (gv, &uv) in r.iter_mut().zip(&u[i * inter..(i + 1) * inter]) {
                *gv = silu(*gv) * uv;
            }
        });
        let mut y = vec![0f32; t * d];
        linear(&self.down, d, inter, &g, t, &mut y);
        add_bias(&mut y, self.down_b.as_deref());
        y
    }
}

struct EncLayer<'a> {
    norm_ff1: Vec<f32>,
    ff1: Ffn<'a>,
    norm_att: Vec<f32>,
    q: Lin<'a>,
    k: Lin<'a>,
    v: Lin<'a>,
    qkv_b: Option<[Vec<f32>; 3]>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    o: Lin<'a>,
    o_b: Vec<f32>,
    norm_conv: Vec<f32>,
    pw1: Lin<'a>,
    pw1_b: Option<Vec<f32>>,
    /// `[channels, kernel]`.
    dw: Vec<f32>,
    dw_b: Option<Vec<f32>>,
    /// The batch norm (running statistics) as a scale and a shift per channel.
    bn_scale: Vec<f32>,
    bn_shift: Vec<f32>,
    pw2: Lin<'a>,
    pw2_b: Option<Vec<f32>>,
    norm_ff2: Vec<f32>,
    ff2: Ffn<'a>,
}

/// A later subsampling stage: depthwise weights and bias, pointwise matrix and bias.
type Stage<'a> = (Vec<f32>, Vec<f32>, Lin<'a>, Vec<f32>);

/// The convolutional subsampling: a convolution from one channel, then (depthwise, pointwise)
/// pairs, each stride 2 over time and frequency, SiLU after each stage; then a projection.
struct Subsampler<'a> {
    /// `[channels, k, k]` of the first convolution.
    conv0: Vec<f32>,
    conv0_b: Vec<f32>,
    /// Depthwise `[channels, k, k]` and pointwise convolutions of the later stages.
    stages: Vec<Stage<'a>>,
    out: Lin<'a>,
    out_b: Vec<f32>,
}

/// The encoder's output and the block outputs the alignment heads read.
pub struct Encoded {
    /// `[n, d]` after the final norm.
    pub states: Vec<f32>,
    /// Encoder positions.
    pub n: usize,
    /// (block, `[n, d]` output before the final norm) for the blocks asked for.
    pub taps: Vec<(usize, Vec<f32>)>,
}

enum EncoderInput<'a> {
    Features(&'a [f32]),
    Subsampled(&'a [f32]),
}

struct Encoder<'a> {
    cfg: EncoderConfig,
    sub: Subsampler<'a>,
    layers: Vec<EncLayer<'a>>,
    out_norm: Vec<f32>,
    inv_freq: Vec<f32>,
    /// Whole encoder passes on the device ([`crate::gpu::cohere`]), made on first use.
    gpu: std::sync::Mutex<Option<Box<dyn crate::gpu::cohere::Session>>>,
}

/// Output length of a stride-2 convolution with "same" padding over `n` positions.
fn conv_len(n: usize, k: usize) -> usize {
    let pad = (k - 1) / 2;
    (n + 2 * pad).saturating_sub(k) / 2 + 1
}

impl<'a> Encoder<'a> {
    fn load(files: &'a ModelFiles, c: &EncoderConfig, q: Quant) -> Result<Self> {
        let (d, inter, ch, k) = (
            c.hidden_size,
            c.intermediate_size,
            c.subsampling_conv_channels,
            c.subsampling_conv_kernel_size,
        );
        let p = "encoder.pre_encode.";
        let stages_n = c.subsampling_factor.trailing_zeros() as usize;
        let mut stages = Vec::new();
        for s in 1..stages_n {
            // NeMo's indices: conv.0, act, then (depthwise, pointwise, act) per stage.
            let (dwi, pwi) = (3 * s - 1, 3 * s);
            stages.push((
                vector(files, &format!("{p}conv.{dwi}.weight"), ch * k * k)?,
                vector(files, &format!("{p}conv.{dwi}.bias"), ch)?,
                mat(files, &format!("{p}conv.{pwi}.weight"), ch, ch, Quant::Bf16)?,
                vector(files, &format!("{p}conv.{pwi}.bias"), ch)?,
            ));
        }
        let mut f = c.num_mel_bins;
        for _ in 0..stages_n {
            f = conv_len(f, k);
        }
        let sub = Subsampler {
            conv0: vector(files, &format!("{p}conv.0.weight"), ch * k * k)?,
            conv0_b: vector(files, &format!("{p}conv.0.bias"), ch)?,
            stages,
            out: mat(files, &format!("{p}out.weight"), d, ch * f, q)?,
            out_b: vector(files, &format!("{p}out.bias"), d)?,
        };
        let hd = c.head_dim;
        let kc = c.conv_kernel_size;
        let mut layers = Vec::with_capacity(c.num_hidden_layers);
        for l in 0..c.num_hidden_layers {
            let lp = format!("encoder.layers.{l}.");
            let a = format!("{lp}self_attn.");
            let cv = format!("{lp}conv.");
            let qkv_b = if c.attention_bias {
                Some([
                    vector(files, &format!("{a}linear_q.bias"), d)?,
                    vector(files, &format!("{a}linear_k.bias"), d)?,
                    vector(files, &format!("{a}linear_v.bias"), d)?,
                ])
            } else {
                None
            };
            let bn = |n: &str| vector(files, &format!("{cv}batch_norm.{n}"), d);
            let (w, b, rm, rv) = (bn("weight")?, bn("bias")?, bn("running_mean")?, bn("running_var")?);
            let bn_scale: Vec<f32> = w.iter().zip(&rv).map(|(&w, &v)| w / (v + BN_EPS).sqrt()).collect();
            let bn_shift: Vec<f32> = b.iter().zip(&rm).zip(&bn_scale).map(|((&b, &m), &s)| b - m * s).collect();
            let cb = c.convolution_bias;
            layers.push(EncLayer {
                norm_ff1: vector(files, &format!("{lp}norm_feed_forward1.weight"), d)?,
                ff1: Ffn::load(files, &format!("{lp}feed_forward1."), d, inter, c.mlp_bias, q)?,
                norm_att: vector(files, &format!("{lp}norm_self_att.weight"), d)?,
                q: mat(files, &format!("{a}linear_q.weight"), d, d, q)?,
                k: mat(files, &format!("{a}linear_k.weight"), d, d, q)?,
                v: mat(files, &format!("{a}linear_v.weight"), d, d, q)?,
                qkv_b,
                q_norm: vector(files, &format!("{a}q_norm.weight"), hd)?,
                k_norm: vector(files, &format!("{a}k_norm.weight"), hd)?,
                o: mat(files, &format!("{a}linear_out.weight"), d, d, q)?,
                o_b: vector(files, &format!("{a}linear_out.bias"), d)?,
                norm_conv: vector(files, &format!("{lp}norm_conv.weight"), d)?,
                pw1: mat(files, &format!("{cv}pointwise_conv1.weight"), 2 * d, d, q)?,
                pw1_b: opt_vector(files, &format!("{cv}pointwise_conv1.bias"), 2 * d, cb)?,
                dw: vector(files, &format!("{cv}depthwise_conv.weight"), d * kc)?,
                dw_b: opt_vector(files, &format!("{cv}depthwise_conv.bias"), d, cb)?,
                bn_scale,
                bn_shift,
                pw2: mat(files, &format!("{cv}pointwise_conv2.weight"), d, d, q)?,
                pw2_b: opt_vector(files, &format!("{cv}pointwise_conv2.bias"), d, cb)?,
                norm_ff2: vector(files, &format!("{lp}norm_feed_forward2.weight"), d)?,
                ff2: Ffn::load(files, &format!("{lp}feed_forward2."), d, inter, c.mlp_bias, q)?,
            });
        }
        Ok(Self {
            sub,
            layers,
            out_norm: vector(files, "encoder.final_norm.weight", d)?,
            inv_freq: rope_inv_freq(hd, c.rope_theta, 1.0),
            cfg: c.clone(),
            gpu: std::sync::Mutex::new(None),
        })
    }

    /// Encoder positions of `valid` feature frames.
    fn positions(&self, valid: usize) -> usize {
        let k = self.cfg.subsampling_conv_kernel_size;
        let mut n = valid;
        for _ in 0..self.cfg.subsampling_factor.trailing_zeros() {
            n = conv_len(n, k);
        }
        n
    }

    /// The subsampling of the normalized features `[frames, mels]`, of which the first `valid`
    /// are the audio's: `[n, d]` for the `n` positions that cover them (the later ones, which
    /// the reference masks out of every attention and convolution, are dropped).
    fn subsample(&self, feats: &[f32], frames: usize, valid: usize) -> Vec<f32> {
        let c = &self.cfg;
        let (ch, k, mels, d) = (
            c.subsampling_conv_channels,
            c.subsampling_conv_kernel_size,
            c.num_mel_bins,
            c.hidden_size,
        );
        let pad = (k - 1) / 2;
        // Channel-last activations `[t, f, ch]`.
        let (mut t_len, mut f_len, mut len) = (conv_len(frames, k), conv_len(mels, k), conv_len(valid, k));
        let mut x = vec![0f32; t_len * f_len * ch];
        let s = &self.sub;
        for_chunks(&mut x, f_len * ch, t_len > 1, |t, row| {
            if t >= len {
                return;
            }
            for f in 0..f_len {
                let o = &mut row[f * ch..(f + 1) * ch];
                o.copy_from_slice(&s.conv0_b);
                for kt in 0..k {
                    let ti = (2 * t + kt) as isize - pad as isize;
                    if ti < 0 || ti as usize >= valid {
                        continue;
                    }
                    for kf in 0..k {
                        let fi = (2 * f + kf) as isize - pad as isize;
                        if fi < 0 || fi as usize >= mels {
                            continue;
                        }
                        let xv = feats[ti as usize * mels + fi as usize];
                        for (cc, ov) in o.iter_mut().enumerate() {
                            *ov += s.conv0[(cc * k + kt) * k + kf] * xv;
                        }
                    }
                }
                for v in o.iter_mut() {
                    *v = silu(*v);
                }
            }
        });
        for (dw, dw_b, pw, pw_b) in &s.stages {
            let (nt, nf, nl) = (conv_len(t_len, k), conv_len(f_len, k), conv_len(len, k));
            let mut y = vec![0f32; nt * nf * ch];
            let src = &x;
            for_chunks(&mut y, nf * ch, nt > 1, |t, row| {
                if t >= nl {
                    return;
                }
                for f in 0..nf {
                    let o = &mut row[f * ch..(f + 1) * ch];
                    o.copy_from_slice(dw_b);
                    for kt in 0..k {
                        let ti = (2 * t + kt) as isize - pad as isize;
                        if ti < 0 || ti as usize >= len {
                            continue;
                        }
                        for kf in 0..k {
                            let fi = (2 * f + kf) as isize - pad as isize;
                            if fi < 0 || fi as usize >= f_len {
                                continue;
                            }
                            let xr = &src[(ti as usize * f_len + fi as usize) * ch..][..ch];
                            for (cc, (ov, &xv)) in o.iter_mut().zip(xr).enumerate() {
                                *ov += dw[(cc * k + kt) * k + kf] * xv;
                            }
                        }
                    }
                }
            });
            // Pointwise over the valid rows, then SiLU (the masked rows stay zero).
            let rows = nl * nf;
            let mut z = vec![0f32; nt * nf * ch];
            linear(pw, ch, ch, &y[..rows * ch], rows, &mut z[..rows * ch]);
            for_chunks(&mut z[..rows * ch], ch, rows > 1, |_, r| {
                for (v, &b) in r.iter_mut().zip(pw_b) {
                    *v = silu(*v + b);
                }
            });
            x = z;
            (t_len, f_len, len) = (nt, nf, nl);
        }
        // `[t, f, ch]` to `[t, ch * f]` (channel-major, as the reference flattens), projected.
        let n = len;
        let mut flat = vec![0f32; n * ch * f_len];
        for_chunks(&mut flat, ch * f_len, n > 1, |t, r| {
            for f in 0..f_len {
                for cc in 0..ch {
                    r[cc * f_len + f] = x[(t * f_len + f) * ch + cc];
                }
            }
        });
        let mut out = vec![0f32; n * d];
        linear(&s.out, d, ch * f_len, &flat, n, &mut out);
        add_bias(&mut out, Some(&s.out_b));
        let _ = t_len;
        out
    }

    /// The layers and optionally subsampling in one device session pass
    /// ([`crate::gpu::cohere`]), when the active backend has one and takes every layer (not in
    /// exact mode, where the per-op path keeps the CPU's arithmetic; `OXINFER_COHERE_DEVICE=0`
    /// keeps the per-op path too).
    fn forward_device(&self, input: EncoderInput, n: usize, taps: &[usize]) -> Option<Encoded> {
        use crate::gpu::cohere::{Encoder as DEnc, Ffn as DFfn, Layer as DLayer, Lin as DLin};
        static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let be = crate::gpu::active()?;
        let off = *OFF.get_or_init(|| std::env::var("OXINFER_COHERE_DEVICE").is_ok_and(|v| v == "0"));
        if crate::gpu::exact() || n == 0 || off {
            return None;
        }
        let mut sess = self.gpu.lock().unwrap_or_else(|e| e.into_inner());
        if sess.is_none() {
            *sess = Some(be.cohere_session()?);
        }
        let sess = sess.as_mut()?;
        if matches!(input, EncoderInput::Features(_)) && !sess.subsamples() {
            return None;
        }
        let c = &self.cfg;
        let (d, inter) = (c.hidden_size, c.intermediate_size);
        fn lin<'s>(l: &'s Lin<'_>, n_out: usize, n_in: usize, b: Option<&'s [f32]>) -> Option<DLin<'s>> {
            Some(DLin {
                w: l.as_ref(),
                dev: l.device_weight(n_out, n_in)?,
                n_out,
                n_in,
                bias: b,
            })
        }
        fn ffn<'s>(f: &'s Ffn<'_>, d: usize, inter: usize) -> Option<DFfn<'s>> {
            Some(DFfn {
                gate: lin(&f.gate, inter, d, f.gate_b.as_deref())?,
                up: lin(&f.up, inter, d, f.up_b.as_deref())?,
                down: lin(&f.down, d, inter, f.down_b.as_deref())?,
            })
        }
        let layers = self
            .layers
            .iter()
            .map(|l| {
                let qkv_b = |i: usize| l.qkv_b.as_ref().map(|b| b[i].as_slice());
                Some(DLayer {
                    norm_ff1: &l.norm_ff1,
                    ff1: ffn(&l.ff1, d, inter)?,
                    norm_att: &l.norm_att,
                    q: lin(&l.q, d, d, qkv_b(0))?,
                    k: lin(&l.k, d, d, qkv_b(1))?,
                    v: lin(&l.v, d, d, qkv_b(2))?,
                    q_norm: &l.q_norm,
                    k_norm: &l.k_norm,
                    o: lin(&l.o, d, d, Some(&l.o_b))?,
                    norm_conv: &l.norm_conv,
                    pw1: lin(&l.pw1, 2 * d, d, l.pw1_b.as_deref())?,
                    dw: &l.dw,
                    dw_b: l.dw_b.as_deref(),
                    bn_scale: &l.bn_scale,
                    bn_shift: &l.bn_shift,
                    pw2: lin(&l.pw2, d, d, l.pw2_b.as_deref())?,
                    norm_ff2: &l.norm_ff2,
                    ff2: ffn(&l.ff2, d, inter)?,
                })
            })
            .collect::<Option<Vec<_>>>()?;
        let enc = DEnc {
            d,
            heads: c.num_attention_heads,
            head_dim: c.head_dim,
            inter,
            kernel: c.conv_kernel_size,
            eps: c.rms_norm_eps,
            ff_scale: 0.5,
            inv_freq: &self.inv_freq,
            layers,
            out_norm: &self.out_norm,
        };

        let (mut states, mut out_taps) = (Vec::new(), Vec::new());
        let ok = match input {
            EncoderInput::Subsampled(x) => sess.encode(&enc, x, n, taps, &mut states, &mut out_taps),
            EncoderInput::Features(features) => {
                use crate::gpu::cohere::{SubStage, Subsampler as DSub};
                let s = &self.sub;
                let ch = c.subsampling_conv_channels;
                let sub = DSub {
                    features,
                    mels: c.num_mel_bins,
                    kernel: c.subsampling_conv_kernel_size,
                    conv: &s.conv0,
                    conv_bias: &s.conv0_b,
                    stages: s
                        .stages
                        .iter()
                        .map(|(dw, dw_bias, pw, pw_bias)| {
                            Some(SubStage {
                                dw,
                                dw_bias,
                                pointwise: lin(pw, ch, ch, Some(pw_bias))?,
                            })
                        })
                        .collect::<Option<_>>()?,
                    out: lin(&s.out, d, ch * self.positions(c.num_mel_bins), Some(&s.out_b))?,
                };
                sess.encode_features(&enc, &sub, taps, &mut states, &mut out_taps)
            }
        };
        ok.then_some(Encoded { states, n, taps: out_taps })
    }

    /// Runs the encoder over normalized features; `taps` are block indices whose outputs (before
    /// the final norm) are kept.
    fn forward(&self, feats: &[f32], frames: usize, valid: usize, taps: &[usize]) -> Encoded {
        let c = &self.cfg;
        if c.subsampling_factor == 8
            && c.subsampling_conv_kernel_size == 3
            && c.num_mel_bins == 128
            && c.subsampling_conv_channels.is_multiple_of(32)
        {
            let n = self.positions(valid);
            let input = EncoderInput::Features(&feats[..valid * c.num_mel_bins]);
            let t0 = crate::clock::Instant::now();
            if let Some(e) = self.forward_device(input, n, taps) {
                if std::env::var_os("OXINFER_COHERE_PROF").is_some() {
                    eprintln!(
                        "[cohere encoder: {n} positions, subsampling and layers on the device {:.1} ms]",
                        t0.elapsed().as_secs_f64() * 1e3
                    );
                }
                return e;
            }
        }
        let x = self.subsample(feats, frames, valid);
        self.layers_forward(x, taps)
    }

    /// The layers (and the final norm) over the subsampled positions `x` (`[n, d]`): in one
    /// device pass where the backend has one, else op by op.
    fn layers_forward(&self, x: Vec<f32>, taps: &[usize]) -> Encoded {
        let n = x.len() / self.cfg.hidden_size;
        let t0 = crate::clock::Instant::now();
        if let Some(e) = self.forward_device(EncoderInput::Subsampled(&x), n, taps) {
            if std::env::var_os("OXINFER_COHERE_PROF").is_some() {
                eprintln!(
                    "[cohere encoder: {n} positions, layers on the device {:.1} ms]",
                    t0.elapsed().as_secs_f64() * 1e3
                );
            }
            return e;
        }
        self.layers_cpu(x, taps)
    }

    /// [`Self::layers_forward`] op by op (matmuls on the accelerator where it takes them).
    fn layers_cpu(&self, mut x: Vec<f32>, taps: &[usize]) -> Encoded {
        let c = &self.cfg;
        let (d, nh, hd) = (c.hidden_size, c.num_attention_heads, c.head_dim);
        let n = x.len() / d;
        let eps = c.rms_norm_eps;
        let positions: Vec<usize> = (0..n).collect();
        let (cos, sin) = rope_tables(&positions, &self.inv_freq);
        let half = hd / 2;
        let scale = (hd as f32).powf(-0.5);
        let kc = c.conv_kernel_size;
        let kpad = (kc - 1) / 2;
        let mut out_taps = Vec::new();
        let mut h = vec![0f32; n * d];
        for (li, l) in self.layers.iter().enumerate() {
            // Half a feed-forward.
            h.copy_from_slice(&x);
            rmsnorm_f32w_rows_inplace(&mut h, d, &l.norm_ff1, eps);
            let y = l.ff1.forward(&h, n);
            for (xv, &yv) in x.iter_mut().zip(&y) {
                *xv += 0.5 * yv;
            }
            // Self-attention.
            h.copy_from_slice(&x);
            rmsnorm_f32w_rows_inplace(&mut h, d, &l.norm_att, eps);
            let (mut q, mut k, mut v) = (vec![0f32; n * d], vec![0f32; n * d], vec![0f32; n * d]);
            crate::model::linear_multi(&mut [(&l.q, d, &mut q), (&l.k, d, &mut k), (&l.v, d, &mut v)], d, &h, n);
            if let Some([qb, kb, vb]) = &l.qkv_b {
                add_bias(&mut q, Some(qb));
                add_bias(&mut k, Some(kb));
                add_bias(&mut v, Some(vb));
            }
            let norm_rope = |m: &mut [f32], w: &[f32]| {
                for_chunks(m, hd, true, |i, head| {
                    rmsnorm_f32w_inplace(head, w, eps);
                    let ti = i / nh;
                    apply_rope(head, &cos[ti * half..(ti + 1) * half], &sin[ti * half..(ti + 1) * half]);
                });
            };
            norm_rope(&mut q, &l.q_norm);
            norm_rope(&mut k, &l.k_norm);
            scale_inplace(&mut q, scale);
            let mut cache = LayerCache::new(nh, hd);
            cache.push(&k, &v, n);
            let mut att = vec![0f32; n * d];
            attention_masked(&q, &cache, nh, n, 0, None, false, &mut att);
            let mut o = vec![0f32; n * d];
            linear(&l.o, d, d, &att, n, &mut o);
            for_chunks(&mut x, d, n > 1, |ti, row| {
                for ((xv, &ov), &b) in row.iter_mut().zip(&o[ti * d..(ti + 1) * d]).zip(&l.o_b) {
                    *xv += ov + b;
                }
            });
            // The convolution module.
            h.copy_from_slice(&x);
            rmsnorm_f32w_rows_inplace(&mut h, d, &l.norm_conv, eps);
            let mut a = vec![0f32; n * 2 * d];
            linear(&l.pw1, 2 * d, d, &h, n, &mut a);
            add_bias(&mut a, l.pw1_b.as_deref());
            let mut g = vec![0f32; n * d];
            for_chunks(&mut g, d, n > 1, |ti, r| {
                let ar = &a[ti * 2 * d..(ti + 1) * 2 * d];
                for (j, gv) in r.iter_mut().enumerate() {
                    *gv = ar[j] / (1.0 + (-ar[d + j]).exp());
                }
            });
            let mut cv = vec![0f32; n * d];
            for_chunks(&mut cv, d, n > 1, |ti, r| {
                for (ch, rv) in r.iter_mut().enumerate() {
                    let mut s = l.dw_b.as_ref().map_or(0.0, |b| b[ch]);
                    for j in 0..kc {
                        let src = ti as isize + j as isize - kpad as isize;
                        if src >= 0 && (src as usize) < n {
                            s += l.dw[ch * kc + j] * g[src as usize * d + ch];
                        }
                    }
                    *rv = silu(s * l.bn_scale[ch] + l.bn_shift[ch]);
                }
            });
            linear(&l.pw2, d, d, &cv, n, &mut o);
            add_bias(&mut o, l.pw2_b.as_deref());
            for (xv, &ov) in x.iter_mut().zip(&o) {
                *xv += ov;
            }
            // The other half feed-forward.
            h.copy_from_slice(&x);
            rmsnorm_f32w_rows_inplace(&mut h, d, &l.norm_ff2, eps);
            let y = l.ff2.forward(&h, n);
            for (xv, &yv) in x.iter_mut().zip(&y) {
                *xv += 0.5 * yv;
            }
            if taps.contains(&li) {
                out_taps.push((li, x.clone()));
            }
        }
        rmsnorm_f32w_rows_inplace(&mut x, d, &self.out_norm, eps);
        Encoded {
            states: x,
            n,
            taps: out_taps,
        }
    }
}

struct DecLayer<'a> {
    self_norm: Vec<f32>,
    q: Lin<'a>,
    k: Lin<'a>,
    v: Lin<'a>,
    o: Lin<'a>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    cross_norm: Vec<f32>,
    cq: Lin<'a>,
    ck: Lin<'a>,
    cv: Lin<'a>,
    co: Lin<'a>,
    cq_norm: Vec<f32>,
    ck_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    ffn: Ffn<'a>,
}

struct Decoder<'a> {
    cfg: DecoderConfig,
    /// The token embedding (bf16 rows), also the output projection.
    embed: &'a [u16],
    head: Lin<'a>,
    bridge: Lin<'a>,
    layers: Vec<DecLayer<'a>>,
    norm: Vec<f32>,
    inv_freq: Vec<f32>,
    /// The device session of decoder steps ([`crate::gpu::cohere::DecSession`]), made on first
    /// use.
    gpu: std::sync::Mutex<Option<Box<dyn crate::gpu::cohere::DecSession>>>,
}

/// The decoder's caches for one sequence: per layer the self-attention keys and values and the
/// cross-attention keys and values over the encoder output.
pub struct DecoderState {
    selfs: Vec<LayerCache>,
    cross: Vec<LayerCache>,
    pos: usize,
}

impl<'a> Decoder<'a> {
    fn load(files: &'a ModelFiles, c: &DecoderConfig, enc_d: usize, q: Quant) -> Result<Self> {
        if c.attention_bias {
            bail!("decoder attention biases are not supported");
        }
        let p = "transf_decoder._decoder.";
        let (d, nh, nkv, hd, inter) = (
            c.hidden_size,
            c.num_attention_heads,
            c.num_key_value_heads,
            c.head_dim,
            c.intermediate_size,
        );
        let en = format!("{p}embedding.token_embedding.weight");
        let embed_info = files.info(&en).with_context(|| format!("missing tensor {en}"))?;
        if embed_info.shape != [c.vocab_size, d] {
            bail!("tensor {en} has shape {:?}, expected [{}, {d}]", embed_info.shape, c.vocab_size);
        }
        let mut layers = Vec::with_capacity(c.num_hidden_layers);
        for l in 0..c.num_hidden_layers {
            let lp = format!("{p}layers.{l}.");
            let sa = format!("{lp}self_attention.");
            let ca = format!("{lp}cross_attention.");
            layers.push(DecLayer {
                self_norm: vector(files, &format!("{lp}self_norm.weight"), d)?,
                q: mat(files, &format!("{sa}q_proj.weight"), nh * hd, d, q)?,
                k: mat(files, &format!("{sa}k_proj.weight"), nkv * hd, d, q)?,
                v: mat(files, &format!("{sa}v_proj.weight"), nkv * hd, d, q)?,
                o: mat(files, &format!("{sa}o_proj.weight"), d, nh * hd, q)?,
                q_norm: vector(files, &format!("{sa}q_norm.weight"), hd)?,
                k_norm: vector(files, &format!("{sa}k_norm.weight"), hd)?,
                cross_norm: vector(files, &format!("{lp}cross_norm.weight"), d)?,
                cq: mat(files, &format!("{ca}q_proj.weight"), nh * hd, d, q)?,
                ck: mat(files, &format!("{ca}k_proj.weight"), nh * hd, d, q)?,
                cv: mat(files, &format!("{ca}v_proj.weight"), nh * hd, d, q)?,
                co: mat(files, &format!("{ca}o_proj.weight"), d, nh * hd, q)?,
                cq_norm: vector(files, &format!("{ca}q_norm.weight"), hd)?,
                ck_norm: vector(files, &format!("{ca}k_norm.weight"), hd)?,
                ffn_norm: vector(files, &format!("{lp}ffn_norm.weight"), d)?,
                ffn: Ffn::load(files, &format!("{lp}ffn."), d, inter, c.mlp_bias, q)?,
            });
        }
        files.note_use(&en, true, false);
        Ok(Self {
            embed: files.bf16(&en)?,
            head: mat(files, &en, c.vocab_size, d, q)?,
            bridge: mat(files, &format!("{p}encoder_bridge.weight"), d, enc_d, q)?,
            layers,
            norm: vector(files, &format!("{p}final_norm.weight"), d)?,
            inv_freq: rope_inv_freq(hd, c.rope_theta, 1.0),
            cfg: c.clone(),
            gpu: std::sync::Mutex::new(None),
        })
    }

    /// The cross-attention keys (normed per head) and values of every layer over the encoder
    /// output `enc` (`[n, enc_d]`), `[n, heads * head_dim]` each.
    fn cross_kv(&self, enc: &[f32], n: usize, enc_d: usize) -> Vec<(Vec<f32>, Vec<f32>)> {
        let c = &self.cfg;
        let (d, nh, hd, eps) = (c.hidden_size, c.num_attention_heads, c.head_dim, c.rms_norm_eps);
        let mut mem = vec![0f32; n * d];
        linear(&self.bridge, d, enc_d, enc, n, &mut mem);
        self.layers
            .iter()
            .map(|l| {
                let (mut k, mut v) = (vec![0f32; n * nh * hd], vec![0f32; n * nh * hd]);
                crate::model::linear_multi(&mut [(&l.ck, nh * hd, &mut k), (&l.cv, nh * hd, &mut v)], d, &mem, n);
                for_chunks(&mut k, hd, true, |_, head| rmsnorm_f32w_inplace(head, &l.ck_norm, eps));
                (k, v)
            })
            .collect()
    }

    /// Extra weights needed only by sessions that project the encoder
    /// states directly into the cross-attention cache.
    fn device_cross(&self, enc_d: usize) -> Option<crate::gpu::cohere::Cross<'_>> {
        use crate::gpu::cohere::{Cross, CrossLayer};
        let d = self.cfg.hidden_size;
        if self.cfg.num_attention_heads.checked_mul(self.cfg.head_dim)? != d {
            return None;
        }
        Some(Cross {
            bridge: Self::device_lin(&self.bridge, d, enc_d)?,
            layers: self
                .layers
                .iter()
                .map(|l| {
                    Some(CrossLayer {
                        k: Self::device_lin(&l.ck, d, d)?,
                        v: Self::device_lin(&l.cv, d, d)?,
                        norm: &l.ck_norm,
                    })
                })
                .collect::<Option<_>>()?,
        })
    }

    fn device_lin<'s>(l: &'s Lin<'_>, n_out: usize, n_in: usize) -> Option<crate::gpu::cohere::Lin<'s>> {
        Some(crate::gpu::cohere::Lin {
            w: l.as_ref(),
            dev: l.device_weight(n_out, n_in)?,
            n_out,
            n_in,
            bias: None,
        })
    }

    /// The decoder as `crate::gpu::cohere` describes it to a device session; None without device
    /// weights for every matrix, in exact mode, or with `OXINFER_COHERE_DEC_DEVICE=0`.
    fn device(&self) -> Option<crate::gpu::cohere::Decoder<'_>> {
        use crate::gpu::cohere::{DecLayer as DL, Decoder as DD, Ffn as DF};
        static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if crate::gpu::exact() || *OFF.get_or_init(|| std::env::var("OXINFER_COHERE_DEC_DEVICE").is_ok_and(|v| v == "0")) {
            return None;
        }
        let c = &self.cfg;
        let (d, nh, nkv, hd, inter) = (
            c.hidden_size,
            c.num_attention_heads,
            c.num_key_value_heads,
            c.head_dim,
            c.intermediate_size,
        );
        let lin = Self::device_lin;
        let layers = self
            .layers
            .iter()
            .map(|l| {
                if l.ffn.gate_b.is_some() || l.ffn.up_b.is_some() || l.ffn.down_b.is_some() {
                    return None;
                }
                Some(DL {
                    self_norm: &l.self_norm,
                    q: lin(&l.q, nh * hd, d)?,
                    k: lin(&l.k, nkv * hd, d)?,
                    v: lin(&l.v, nkv * hd, d)?,
                    o: lin(&l.o, d, nh * hd)?,
                    q_norm: &l.q_norm,
                    k_norm: &l.k_norm,
                    cross_norm: &l.cross_norm,
                    cq: lin(&l.cq, nh * hd, d)?,
                    co: lin(&l.co, d, nh * hd)?,
                    cq_norm: &l.cq_norm,
                    ffn_norm: &l.ffn_norm,
                    ffn: DF {
                        gate: lin(&l.ffn.gate, inter, d)?,
                        up: lin(&l.ffn.up, inter, d)?,
                        down: lin(&l.ffn.down, d, inter)?,
                    },
                })
            })
            .collect::<Option<Vec<_>>>()?;
        Some(DD {
            d,
            heads: nh,
            kv_heads: nkv,
            head_dim: hd,
            inter,
            vocab: c.vocab_size,
            eps: c.rms_norm_eps,
            layers,
            norm: &self.norm,
            head: lin(&self.head, c.vocab_size, d)?,
        })
    }

    /// The f32 rows of the embeddings of `ids`.
    fn embed_rows(&self, ids: &[u32]) -> Vec<f32> {
        let d = self.cfg.hidden_size;
        let mut x = vec![0f32; ids.len() * d];
        for (row, &id) in x.chunks_exact_mut(d).zip(ids) {
            for (xv, &w) in row.iter_mut().zip(&self.embed[id as usize * d..(id as usize + 1) * d]) {
                *xv = bf16_to_f32(w);
            }
        }
        x
    }

    /// A state for decoding over the encoder output `enc` (`[n, enc_d]`): the cross-attention
    /// keys and values of every layer.
    fn start(&self, enc: &[f32], n: usize, enc_d: usize) -> DecoderState {
        let c = &self.cfg;
        let (nh, hd) = (c.num_attention_heads, c.head_dim);
        let mut cross = Vec::with_capacity(self.layers.len());
        for (k, v) in self.cross_kv(enc, n, enc_d) {
            let mut cache = LayerCache::new(nh, hd);
            cache.push(&k, &v, n);
            cross.push(cache);
        }
        DecoderState {
            selfs: (0..self.layers.len()).map(|_| LayerCache::new(c.num_key_value_heads, hd)).collect(),
            cross,
            pos: 0,
        }
    }

    /// Runs `tokens` at the next positions of `st`; returns the logits of the last.
    fn step(&self, st: &mut DecoderState, tokens: &[u32]) -> Vec<f32> {
        self.step_multi(&mut [(st, tokens)]).pop().unwrap_or_default()
    }

    /// Runs each segment's tokens at the next positions of its state: the segments' rows go
    /// through the matrices together (the weights read once for all of them), each segment's
    /// attention over its own caches. Returns the logits of each segment's last token. (One
    /// segment computes exactly what it computes alone.)
    fn step_multi(&self, segs: &mut [(&mut DecoderState, &[u32])]) -> Vec<Vec<f32>> {
        let c = &self.cfg;
        let (d, nh, nkv, hd, eps) = (
            c.hidden_size,
            c.num_attention_heads,
            c.num_key_value_heads,
            c.head_dim,
            c.rms_norm_eps,
        );
        // Each segment's rows `r0 .. r0 + len`.
        let mut ranges = Vec::with_capacity(segs.len());
        let mut t = 0;
        for (_, toks) in segs.iter() {
            ranges.push((t, toks.len()));
            t += toks.len();
        }
        if segs.is_empty() || segs.iter().any(|s| s.1.is_empty()) {
            return Vec::new();
        }
        let mut x = vec![0f32; t * d];
        for (i, &id) in segs.iter().flat_map(|s| s.1.iter()).enumerate() {
            let row = &self.embed[id as usize * d..(id as usize + 1) * d];
            for (xv, &w) in x[i * d..(i + 1) * d].iter_mut().zip(row) {
                *xv = bf16_to_f32(w);
            }
        }
        let positions: Vec<usize> = segs.iter().flat_map(|(st, toks)| st.pos..st.pos + toks.len()).collect();
        let (cos, sin) = rope_tables(&positions, &self.inv_freq);
        let half = hd / 2;
        let scale = (hd as f32).powf(-0.5);
        let mut h = vec![0f32; t * d];
        let mut o = vec![0f32; t * d];
        for (li, l) in self.layers.iter().enumerate() {
            h.copy_from_slice(&x);
            rmsnorm_f32w_rows_inplace(&mut h, d, &l.self_norm, eps);
            let (mut q, mut k, mut v) = (vec![0f32; t * nh * hd], vec![0f32; t * nkv * hd], vec![0f32; t * nkv * hd]);
            crate::model::linear_multi(
                &mut [(&l.q, nh * hd, &mut q), (&l.k, nkv * hd, &mut k), (&l.v, nkv * hd, &mut v)],
                d,
                &h,
                t,
            );
            let norm_rope = |m: &mut [f32], w: &[f32], heads: usize| {
                for_chunks(m, hd, m.len() > 16 * hd, |i, head| {
                    rmsnorm_f32w_inplace(head, w, eps);
                    let ti = i / heads;
                    apply_rope(head, &cos[ti * half..(ti + 1) * half], &sin[ti * half..(ti + 1) * half]);
                });
            };
            norm_rope(&mut q, &l.q_norm, nh);
            norm_rope(&mut k, &l.k_norm, nkv);
            scale_inplace(&mut q, scale);
            let mut att = vec![0f32; t * nh * hd];
            for ((st, _), &(r0, n)) in segs.iter_mut().zip(&ranges) {
                let (qa, ka) = (nh * hd, nkv * hd);
                st.selfs[li].push(&k[r0 * ka..(r0 + n) * ka], &v[r0 * ka..(r0 + n) * ka], n);
                attention_masked(
                    &q[r0 * qa..(r0 + n) * qa],
                    &st.selfs[li],
                    nh,
                    n,
                    st.pos,
                    None,
                    true,
                    &mut att[r0 * qa..(r0 + n) * qa],
                );
            }
            linear(&l.o, d, nh * hd, &att, t, &mut o);
            for (xv, &ov) in x.iter_mut().zip(&o) {
                *xv += ov;
            }
            h.copy_from_slice(&x);
            rmsnorm_f32w_rows_inplace(&mut h, d, &l.cross_norm, eps);
            let mut q = vec![0f32; t * nh * hd];
            linear(&l.cq, nh * hd, d, &h, t, &mut q);
            for_chunks(&mut q, hd, t * nh > 16, |_, head| rmsnorm_f32w_inplace(head, &l.cq_norm, eps));
            scale_inplace(&mut q, scale);
            for ((st, _), &(r0, n)) in segs.iter().zip(&ranges) {
                let qa = nh * hd;
                attention_masked(
                    &q[r0 * qa..(r0 + n) * qa],
                    &st.cross[li],
                    nh,
                    n,
                    0,
                    None,
                    false,
                    &mut att[r0 * qa..(r0 + n) * qa],
                );
            }
            linear(&l.co, d, nh * hd, &att, t, &mut o);
            for (xv, &ov) in x.iter_mut().zip(&o) {
                *xv += ov;
            }
            h.copy_from_slice(&x);
            rmsnorm_f32w_rows_inplace(&mut h, d, &l.ffn_norm, eps);
            let y = l.ffn.forward(&h, t);
            for (xv, &yv) in x.iter_mut().zip(&y) {
                *xv += yv;
            }
        }
        // Each segment's last row, normed, through the output projection together.
        let ns = segs.len();
        let mut last = vec![0f32; ns * d];
        for (((st, _), &(r0, n)), row) in segs.iter_mut().zip(&ranges).zip(last.chunks_exact_mut(d)) {
            st.pos += n;
            row.copy_from_slice(&x[(r0 + n - 1) * d..(r0 + n) * d]);
            rmsnorm_f32w_inplace(row, &self.norm, eps);
        }
        let mut logits = vec![0f32; ns * c.vocab_size];
        linear(&self.head, c.vocab_size, d, &last, ns, &mut logits);
        logits.chunks_exact(c.vocab_size).map(|r| r.to_vec()).collect()
    }
}

/// The log-mel features of one chunk of audio.
#[derive(Clone, Debug)]
pub struct Features {
    /// `[frames, mels]`, normalized per mel bin; frames past `valid` are zero.
    pub data: Vec<f32>,
    pub frames: usize,
    /// Frames of the audio (`samples / hop`).
    pub valid: usize,
}

fn hz_to_mel(f: f64) -> f64 {
    if f < 1000.0 {
        3.0 * f / 200.0
    } else {
        15.0 + (f / 1000.0).ln() * 27.0 / 6.4f64.ln()
    }
}

fn mel_to_hz(m: f64) -> f64 {
    if m < 15.0 {
        200.0 * m / 3.0
    } else {
        1000.0 * ((m - 15.0) * 6.4f64.ln() / 27.0).exp()
    }
}

/// transformers' `mel_filter_bank(..., norm="slaney", mel_scale="slaney")` as `[mels, bins]`.
pub fn mel_filters(n_mels: usize, n_fft: usize, sample_rate: usize) -> Vec<f32> {
    let bins = n_fft / 2 + 1;
    let top = (sample_rate / 2) as f64;
    let (lo, hi) = (hz_to_mel(0.0), hz_to_mel(top));
    let edges: Vec<f64> = (0..n_mels + 2)
        .map(|i| mel_to_hz(lo + (hi - lo) * i as f64 / (n_mels + 1) as f64))
        .collect();
    let mut fb = vec![0f32; n_mels * bins];
    for m in 0..n_mels {
        let norm = 2.0 / (edges[m + 2] - edges[m]);
        for b in 0..bins {
            let f = top * b as f64 / (bins - 1) as f64;
            let down = (f - edges[m]) / (edges[m + 1] - edges[m]);
            let up = (edges[m + 2] - f) / (edges[m + 2] - edges[m + 1]);
            fb[m * bins + b] = (down.min(up).max(0.0) * norm) as f32;
        }
    }
    fb
}

/// The feature extractor: the filter bank, the window and the FFT.
pub struct FeatureExtractor {
    cfg: FeatureConfig,
    n_mels: usize,
    fb: Vec<f32>,
    window: Vec<f32>,
    fft: crate::whisper::mel::Fft,
}

impl FeatureExtractor {
    pub fn new(cfg: &FeatureConfig, n_mels: usize) -> Self {
        let n = cfg.win_length;
        // `torch.hann_window(n, periodic=False)`.
        let window = (0..n)
            .map(|i| {
                if n == 1 {
                    1.0
                } else {
                    (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / (n - 1) as f64).cos()) as f32
                }
            })
            .collect();
        Self {
            fb: mel_filters(n_mels, cfg.n_fft, cfg.sampling_rate),
            window,
            fft: crate::whisper::mel::Fft::new(cfg.n_fft),
            n_mels,
            cfg: cfg.clone(),
        }
    }

    /// The normalized log-mel features of 16 kHz mono samples (dither: the feature extractor's
    /// amount, 0 for none).
    pub fn features(&self, pcm: &[f32], dither: f32) -> Features {
        let c = &self.cfg;
        let (n_fft, hop, mels) = (c.n_fft, c.hop_length, self.n_mels);
        let bins = n_fft / 2 + 1;
        let valid = pcm.len() / hop;
        let frames = pcm.len() / hop + 1;
        let mut wave = pcm.to_vec();
        // Seeded by the number of samples, so the same audio gets the same noise in any batch.
        if dither > 0.0 && wave.len() >= 16 {
            let noise = crate::torch_rng::TorchGenerator::new(wave.len() as u64).randn(wave.len());
            for (w, nv) in wave.iter_mut().zip(noise) {
                *w += dither * nv;
            }
        }
        let pad = n_fft / 2;
        let mut x = vec![0f32; wave.len() + 2 * pad];
        for i in 0..wave.len() {
            x[pad + i] = if i == 0 { wave[0] } else { wave[i] - c.preemphasis * wave[i - 1] };
        }
        let off = (n_fft - c.win_length) / 2;
        let mut data = vec![0f32; frames * mels];
        for_chunks(&mut data, mels, frames > 16, |t, row| {
            if t >= valid {
                return;
            }
            let mut buf = vec![(0f64, 0f64); n_fft];
            for (i, &w) in self.window.iter().enumerate() {
                buf[off + i].0 = (x[t * hop + off + i] * w) as f64;
            }
            let mut out = vec![(0f64, 0f64); n_fft];
            self.fft.run(&buf, &mut out);
            let power: Vec<f32> = out[..bins].iter().map(|&(re, im)| (re * re + im * im) as f32).collect();
            for (m, v) in row.iter_mut().enumerate() {
                *v = (dot(&self.fb[m * bins..(m + 1) * bins], &power) + LOG_GUARD).ln();
            }
        });
        // Per mel bin over the valid frames: zero mean, unit (unbiased) deviation.
        if valid > 0 {
            let nv = valid as f32;
            for m in 0..mels {
                let mean = (0..valid).map(|t| data[t * mels + m]).sum::<f32>() / nv;
                let var = (0..valid).map(|t| (data[t * mels + m] - mean).powi(2)).sum::<f32>() / (nv - 1.0);
                let std = var.sqrt() + STD_EPS;
                for t in 0..valid {
                    data[t * mels + m] = (data[t * mels + m] - mean) / std;
                }
            }
        }
        Features { data, frames, valid }
    }
}

/// Chunks of a long recording decoded together with greedy decoding (the decoder's weights are
/// read once a step for all of them; each chunk's encoder output and decoder caches, ~30 MB,
/// are kept until its group is done): 16, or `OXINFER_COHERE_BATCH` (0 or 1: one at a time).
fn decode_group() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("OXINFER_COHERE_BATCH")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(16)
            .max(1)
    })
}

/// Where the feature extractor splits audio of `n` samples: chunks of at most
/// `max_audio_clip_s`, each cut at the quietest window of the last `overlap_chunk_second` before
/// its end; one chunk when the audio is at most `max_audio_clip_s - overlap_chunk_second` long.
pub fn split_points(pcm: &[f32], c: &FeatureConfig) -> Vec<(usize, usize)> {
    let total = pcm.len();
    let rate = c.sampling_rate as f64;
    if total as f64 / rate <= (c.max_audio_clip_s - c.overlap_chunk_second).max(0.0) {
        return vec![(0, total)];
    }
    let chunk = ((c.max_audio_clip_s * rate).round() as usize).max(1);
    let context = ((c.overlap_chunk_second * rate).round() as usize).max(1);
    if total <= chunk {
        return vec![(0, total)];
    }
    let quietest = |start: usize, end: usize| -> usize {
        let seg = &pcm[start..end];
        if seg.len() <= ENERGY_WINDOW {
            return (start + end) / 2;
        }
        let (mut best, mut at) = (f64::INFINITY, start);
        for i in (0..seg.len() - ENERGY_WINDOW).step_by(ENERGY_WINDOW) {
            let w = &seg[i..i + ENERGY_WINDOW];
            let e = (w.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / ENERGY_WINDOW as f64).sqrt();
            if e < best {
                best = e;
                at = start + i;
            }
        }
        at
    };
    let mut out = Vec::new();
    let mut idx = 0;
    while idx < total {
        if idx + chunk >= total {
            out.push((idx, total));
            break;
        }
        let s0 = idx.max(idx + chunk - context);
        let s1 = (idx + chunk).min(total);
        let split = if s1 <= s0 { idx + chunk } else { quietest(s0, s1) };
        let split = split.min(total).max(idx + 1);
        out.push((idx, split));
        idx = split;
    }
    out
}

/// Whether most letters of `text` are Chinese characters or kana (the processor's guess for
/// text without spaces when the language was not given).
pub fn is_chinese_or_japanese_script(text: &str) -> bool {
    let cj = |c: char| {
        let u = c as u32;
        (0x4E00..=0x9FFF).contains(&u)
            || (0x3400..=0x4DBF).contains(&u)
            || (0x20000..=0x2A6DF).contains(&u)
            || (0x2A700..=0x2B73F).contains(&u)
            || (0x2B740..=0x2B81F).contains(&u)
            || (0x2B820..=0x2CEAF).contains(&u)
            || (0xF900..=0xFAFF).contains(&u)
            || (0x2F800..=0x2FA1F).contains(&u)
            || (0x3040..=0x30FF).contains(&u)
            || (0x31F0..=0x31FF).contains(&u)
            || (0xFF66..=0xFF9F).contains(&u)
    };
    use intl::unicode::{GeneralCategory as G, general_category};
    let letter = |c: char| {
        matches!(
            general_category(c),
            G::UppercaseLetter | G::LowercaseLetter | G::TitlecaseLetter | G::ModifierLetter | G::OtherLetter
        )
    };
    let letters: Vec<char> = text.chars().filter(|&c| letter(c)).collect();
    2 * letters.iter().filter(|&&c| cj(c)).count() > letters.len()
}

/// Languages written without spaces between words.
pub const NO_SPACE_LANGUAGES: [&str; 2] = ["ja", "zh"];

/// Keep word alignment, segment deltas and the final transcript on the
/// same spacing rule. When the language is automatic a live segment
/// can only use the script of the text available at that point.
pub(crate) fn no_space(language: Option<&str>, text: &str) -> bool {
    match language {
        Some(l) => NO_SPACE_LANGUAGES.contains(&l),
        None => is_chinese_or_japanese_script(text),
    }
}

/// How to transcribe one recording.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Request<'r> {
    /// A language code of [`CohereConfig::languages`]; None lets the model detect it (the
    /// transcript does not say which).
    pub language: Option<&'r str>,
    /// `verbatim` (fillers and repetitions kept) or `clean`; None is the checkpoint's default.
    pub transcript_mode: Option<&'r str>,
    /// 0 is greedy decoding.
    pub temperature: f32,
    pub seed: u64,
    /// Tokens generated per chunk at most (default: up to `max_length` with the prompt).
    pub max_new_tokens: Option<usize>,
    /// Tokens never generated.
    pub suppress_tokens: &'r [u32],
    /// Time the words (needs the alignment heads and `alignment_tokenizer/`).
    pub word_timestamps: bool,
}

impl Default for Request<'_> {
    fn default() -> Self {
        Self {
            language: None,
            transcript_mode: None,
            temperature: 0.0,
            seed: 0,
            max_new_tokens: None,
            suppress_tokens: &[],
            word_timestamps: false,
        }
    }
}

/// A timed word.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct TimedWord {
    pub word: String,
    /// Seconds from the start of the recording.
    pub start: f64,
    pub end: f64,
}

/// The transcript of one chunk of a recording.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Chunk {
    /// Seconds from the start of the recording.
    pub start: f64,
    pub end: f64,
    /// The decoded text (special tokens skipped, trimmed).
    pub text: String,
    /// Generated tokens, without the end of text.
    pub tokens: Vec<u32>,
    pub avg_logprob: f32,
    pub words: Vec<TimedWord>,
    /// Why some words keep the word timestamp head's times or are not timed (None: all fine).
    pub alignment_error: Option<String>,
}

/// The transcript of a recording.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct Output {
    pub text: String,
    pub chunks: Vec<Chunk>,
    /// Stopped by the callback or the cancel flag.
    pub stopped: bool,
    pub feature_secs: f64,
    pub encode_secs: f64,
    pub decode_secs: f64,
    pub tokens: usize,
}

/// A loaded Cohere Transcribe 2 checkpoint.
pub struct CohereAsr {
    pub cfg: CohereConfig,
    pub tok: Tokenizer,
    fx: FeatureExtractor,
    encoder: Encoder<'static>,
    decoder: Decoder<'static>,
    aligner: Option<crate::cohere_align::Aligner<'static>>,
    /// The encoder and decoder storage.
    pub encoder_quant: Quant,
    pub decoder_quant: Quant,
    // Declared last: the models above borrow it.
    _files: Box<ModelFiles>,
}

impl CohereAsr {
    /// Loads the checkpoint in `dir`, its encoder and decoder matrices stored as `encoder` and
    /// `decoder` (bf16 as released, or quantized).
    pub fn load(dir: &Path, encoder: Quant, decoder: Quant, mmap: bool) -> Result<Self> {
        let cfg = CohereConfig::load(dir)?;
        let files = Box::new(ModelFiles::open(dir, !mmap)?);
        // SAFETY: the files are boxed (their address is stable) and dropped after the models,
        // which are declared first.
        let fr: &'static ModelFiles = unsafe { &*(&*files as *const ModelFiles) };
        if !fr.has("encoder.pre_encode.conv.0.weight") {
            bail!(
                "{}: no encoder.pre_encode.* tensors: not a Cohere Transcribe 2 checkpoint",
                dir.display()
            );
        }
        let tok = crate::whisper::tokens::load_tokenizer(dir)?;
        let enc = Encoder::load(fr, &cfg.encoder, encoder)?;
        let dec = Decoder::load(fr, &cfg.decoder, cfg.encoder.hidden_size, decoder)?;
        let aligner = match &cfg.alignment {
            Some(a) if fr.has(&format!("aux_ctc.heads.{}.net.1.weight", a.word_timestamp_layer)) => {
                let tdir = dir.join(ALIGNMENT_TOKENIZER_DIR);
                if tdir.join("tokenizer.json").exists() {
                    Some(crate::cohere_align::Aligner::load(fr, &tdir, &cfg)?)
                } else {
                    None
                }
            }
            _ => None,
        };
        Ok(Self {
            fx: FeatureExtractor::new(&cfg.features, cfg.encoder.num_mel_bins),
            encoder: enc,
            decoder: dec,
            aligner,
            tok,
            cfg,
            encoder_quant: encoder,
            decoder_quant: decoder,
            _files: files,
        })
    }

    /// Whether word timestamps are available (the heads and the alignment vocabulary).
    pub fn has_word_timestamps(&self) -> bool {
        self.aligner.is_some()
    }

    /// The feature extractor.
    pub fn feature_extractor(&self) -> &FeatureExtractor {
        &self.fx
    }

    /// The decoder prompt of a request.
    pub fn prompt(&self, req: &Request) -> Result<Vec<u32>> {
        let id = |t: &str| self.tok.token_to_id(t).with_context(|| format!("the tokenizer has no {t} token"));
        let mode = req.transcript_mode.unwrap_or(&self.cfg.transcript_modes[0]);
        if !self.cfg.transcript_modes.iter().any(|m| m == mode) {
            bail!("transcript_mode {mode:?}: expected one of {}", self.cfg.transcript_modes.join(", "));
        }
        let lang = match req.language {
            None => "unklang".to_string(),
            Some(l) => {
                if !self.cfg.languages.iter().any(|x| x == l) {
                    bail!(
                        "language {l:?} is not one of the model's: {} (or none, to detect it)",
                        self.cfg.languages.join(", ")
                    );
                }
                l.to_string()
            }
        };
        Ok(vec![
            self.cfg.decoder_start_token_id,
            id("<|startofcontext|>")?,
            id("<|startoftranscript|>")?,
            id("<|pnc|>")?,
            id(&format!("<|{mode}|>"))?,
            id(&format!("<|{lang}|>"))?,
        ])
    }

    /// Encodes one chunk's features; keeps the blocks the alignment heads read when `taps`.
    pub fn encode(&self, feats: &Features, taps: bool) -> Encoded {
        self.encoder.forward(&feats.data, feats.frames, feats.valid, &self.tap_blocks(taps))
    }

    /// The encoder blocks whose outputs the alignment heads read (with `taps`).
    fn tap_blocks(&self, taps: bool) -> Vec<usize> {
        match (&self.cfg.alignment, taps) {
            (Some(a), true) => vec![a.word_timestamp_layer, a.word_boundary_layer],
            _ => Vec::new(),
        }
    }

    /// Encoder positions of a chunk of `samples` samples.
    pub fn encoder_positions(&self, samples: usize) -> usize {
        self.encoder.positions(samples / self.cfg.features.hop_length)
    }

    /// Generates the transcript tokens of one encoded chunk (without the prompt and the end of
    /// text) and their mean log-probability; `on_token` can stop it.
    pub fn generate(
        &self,
        enc: &Encoded,
        prompt: &[u32],
        req: &Request,
        sampler: &mut crate::sampler::Sampler,
        on_token: &mut dyn FnMut(&[u32]) -> Flow,
    ) -> (Vec<u32>, f32, bool) {
        let mut st = self.decoder.start(&enc.states, enc.n, self.cfg.encoder.hidden_size);
        let room = self.cfg.max_length.saturating_sub(prompt.len());
        let max_new = req.max_new_tokens.map_or(room, |m| m.min(room));
        let mut logits = self.decoder.step(&mut st, prompt);
        // One-token steps: the pool's decode threads (short regions, see `pool::decode_scope`).
        let _decode = crate::pool::decode_scope();
        let (mut sum, mut count) = (0f64, 0usize);
        let mut out = Vec::new();
        let mut stopped = false;
        for _ in 0..max_new {
            for &s in req.suppress_tokens {
                if let Some(v) = logits.get_mut(s as usize) {
                    *v = f32::NEG_INFINITY;
                }
            }
            let id = sampler.sample(&logits);
            if id == self.cfg.eos_token_id {
                break;
            }
            let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let lse = m + logits.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln();
            sum += logits[id as usize] as f64 - lse;
            count += 1;
            out.push(id);
            if on_token(&out) == Flow::Stop {
                stopped = true;
                break;
            }
            if out.len() == max_new {
                break;
            }
            logits = self.decoder.step(&mut st, &[id]);
        }
        (out, if count > 0 { (sum / count as f64) as f32 } else { 0.0 }, stopped)
    }

    /// [`Self::generate`] with greedy decoding over several encoded chunks at once: the prompts
    /// one chunk at a time, then at each step the unfinished chunks' next tokens in one decoder
    /// pass (the decoder's weights read once a step for all of them). `stop` is asked before each
    /// step; when it says so every chunk ends there, marked stopped.
    pub fn generate_many(
        &self,
        encs: &[&Encoded],
        prompt: &[u32],
        req: &Request,
        sampler: &mut crate::sampler::Sampler,
        stop: &dyn Fn() -> bool,
    ) -> Vec<(Vec<u32>, f32, bool)> {
        if let Some(r) = self.generate_many_device(encs, prompt, req, sampler, stop) {
            return r;
        }
        let k = encs.len();
        let d = self.cfg.encoder.hidden_size;
        let room = self.cfg.max_length.saturating_sub(prompt.len());
        let max_new = req.max_new_tokens.map_or(room, |m| m.min(room));
        let mut sts: Vec<DecoderState> = encs.iter().map(|e| self.decoder.start(&e.states, e.n, d)).collect();
        let mut logits: Vec<Vec<f32>> = sts.iter_mut().map(|st| self.decoder.step(st, prompt)).collect();
        let _decode = crate::pool::decode_scope();
        let mut out = vec![Vec::new(); k];
        let mut sums = vec![(0f64, 0usize); k];
        let mut done = vec![max_new == 0; k];
        let mut stopped = false;
        loop {
            // The next token of each unfinished chunk.
            let mut next: Vec<(usize, [u32; 1])> = Vec::new();
            for i in 0..k {
                if done[i] {
                    continue;
                }
                let lg = &mut logits[i];
                for &s in req.suppress_tokens {
                    if let Some(v) = lg.get_mut(s as usize) {
                        *v = f32::NEG_INFINITY;
                    }
                }
                let id = sampler.sample(lg);
                if id == self.cfg.eos_token_id {
                    done[i] = true;
                    continue;
                }
                let m = lg.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                let lse = m + lg.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln();
                sums[i].0 += lg[id as usize] as f64 - lse;
                sums[i].1 += 1;
                out[i].push(id);
                if out[i].len() == max_new {
                    done[i] = true;
                } else {
                    next.push((i, [id]));
                }
            }
            if next.is_empty() {
                break;
            }
            if stop() {
                stopped = true;
                break;
            }
            let mut segs: Vec<(&mut DecoderState, &[u32])> = Vec::with_capacity(next.len());
            let mut want = next.iter().peekable();
            for (i, st) in sts.iter_mut().enumerate() {
                if let Some((j, tok)) = want.peek()
                    && *j == i
                {
                    segs.push((st, tok.as_slice()));
                    want.next();
                }
            }
            for ((i, _), l) in next.iter().zip(self.decoder.step_multi(&mut segs)) {
                logits[*i] = l;
            }
        }
        out.into_iter()
            .zip(sums)
            .map(|(o, (sum, count))| (o, if count > 0 { (sum / count as f64) as f32 } else { 0.0 }, stopped))
            .collect()
    }

    /// [`Self::generate_many`] with the decoder's steps on the device
    /// ([`crate::gpu::cohere::DecSession`]: the chunks' rows through every matrix together, each
    /// row's attention over its own chunk's caches; the prompt's tokens fed to every chunk at
    /// once). Only plain greedy sampling can restart on the host after a failed device step
    /// without advancing a generator or committing tokens to a guide.
    fn generate_many_device(
        &self,
        encs: &[&Encoded],
        prompt: &[u32],
        req: &Request,
        sampler: &mut crate::sampler::Sampler,
        stop: &dyn Fn() -> bool,
    ) -> Option<Vec<(Vec<u32>, f32, bool)>> {
        let k = encs.len();
        let dec = &self.decoder;
        if k == 0 || k > 16 || prompt.is_empty() || !sampler.plain_greedy() {
            return None;
        }
        let be = crate::gpu::active()?;
        let mut guard = dec.gpu.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            *guard = Some(be.cohere_dec_session()?);
        }
        let sess = guard.as_mut()?;
        let dd = dec.device()?;
        let d = self.cfg.encoder.hidden_size;
        let v = dd.vocab;
        let room = self.cfg.max_length.saturating_sub(prompt.len());
        let max_new = req.max_new_tokens.map_or(room, |m| m.min(room));
        let t0 = crate::clock::Instant::now();
        let ns: Vec<usize> = encs.iter().map(|e| e.n).collect();
        let capacity = prompt.len() + max_new + 1;
        let projected = sess.projects_cross()
            && dec.device_cross(d).is_some_and(|cross| {
                let states = encs.iter().map(|e| e.states.as_slice()).collect::<Vec<_>>();
                sess.start_encoded(&dd, &cross, &states, &ns, capacity)
            });
        if !projected {
            let cross = encs.iter().map(|e| dec.cross_kv(&e.states, e.n, d)).collect::<Vec<_>>();
            if !sess.start(&dd, &cross, &ns, capacity) {
                return None;
            }
        }
        let t_cross = t0.elapsed().as_secs_f64();
        // The prompt, its token j at position j of every chunk.
        let all: Vec<usize> = (0..k).collect();
        let mut logits = vec![0f32; k * v];
        for (j, &id) in prompt.iter().enumerate() {
            let x = dec.embed_rows(&vec![id; k]);
            let (cos, sin) = rope_tables(&vec![j; k], &dec.inv_freq);
            let last = j + 1 == prompt.len();
            if !sess.step(&dd, &all, &x, &cos, &sin, last.then_some(&mut logits[..])) {
                return None;
            }
        }
        let t_prompt = t0.elapsed().as_secs_f64();
        let (mut t_dev, mut n_steps) = (0f64, 0usize);
        let _decode = crate::pool::decode_scope();
        let mut out = vec![Vec::new(); k];
        let mut sums = vec![(0f64, 0usize); k];
        let mut done = vec![max_new == 0; k];
        // Each chunk's logits row in `logits` (the rows of the last step).
        let mut row: Vec<usize> = (0..k).collect();
        let mut stopped = false;
        loop {
            let mut next: Vec<(usize, u32)> = Vec::new();
            for i in 0..k {
                if done[i] {
                    continue;
                }
                let lg = &mut logits[row[i] * v..(row[i] + 1) * v];
                for &s in req.suppress_tokens {
                    if let Some(x) = lg.get_mut(s as usize) {
                        *x = f32::NEG_INFINITY;
                    }
                }
                let id = sampler.sample(lg);
                if id == self.cfg.eos_token_id {
                    done[i] = true;
                    continue;
                }
                let m = lg.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                let lse = m + lg.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln();
                sums[i].0 += lg[id as usize] as f64 - lse;
                sums[i].1 += 1;
                out[i].push(id);
                if out[i].len() == max_new {
                    done[i] = true;
                } else {
                    next.push((i, id));
                }
            }
            if next.is_empty() {
                break;
            }
            if stop() {
                stopped = true;
                break;
            }
            let slots: Vec<usize> = next.iter().map(|n| n.0).collect();
            let ids: Vec<u32> = next.iter().map(|n| n.1).collect();
            let x = dec.embed_rows(&ids);
            let positions: Vec<usize> = next.iter().map(|&(i, _)| prompt.len() + out[i].len() - 1).collect();
            let (cos, sin) = rope_tables(&positions, &dec.inv_freq);
            let ts = crate::clock::Instant::now();
            let ok = sess.step(&dd, &slots, &x, &cos, &sin, Some(&mut logits[..next.len() * v]));
            t_dev += ts.elapsed().as_secs_f64();
            n_steps += 1;
            if !ok {
                return None;
            }
            for (r, &(i, _)) in next.iter().enumerate() {
                row[i] = r;
            }
        }
        if std::env::var_os("OXINFER_COHERE_PROF").is_some() {
            eprintln!(
                "[decoder on the device: {k} chunks, cross-attention keys {t_cross:.3}s, prompt {:.3}s, {n_steps} steps {:.3}s (of which the device's passes {t_dev:.3}s)]",
                t_prompt - t_cross,
                t0.elapsed().as_secs_f64() - t_prompt
            );
        }
        Some(
            out.into_iter()
                .zip(sums)
                .map(|(o, (sum, count))| (o, if count > 0 { (sum / count as f64) as f32 } else { 0.0 }, stopped))
                .collect(),
        )
    }

    /// The text of generated tokens (special tokens skipped, trimmed).
    pub fn decode_text(&self, tokens: &[u32]) -> String {
        self.tok.decode(tokens, true).unwrap_or_default().trim().to_string()
    }

    /// Transcribes 16 kHz mono samples: each chunk of long audio is reported to `on_chunk` when
    /// done (Stop ends the transcription there), `cancel` stops it from another thread.
    pub fn transcribe(&self, pcm: &[f32], req: &Request, cancel: &AtomicBool, on_chunk: &mut dyn FnMut(&Chunk) -> Flow) -> Result<Output> {
        use crate::clock::Instant;
        let prompt = self.prompt(req)?;
        if req.word_timestamps && self.aligner.is_none() {
            bail!("word timestamps need the checkpoint's alignment heads and its {ALIGNMENT_TOKENIZER_DIR}/tokenizer.json");
        }
        let rate = self.cfg.features.sampling_rate as f64;
        let dither = self.cfg.features.dither;
        let mut out = Output::default();
        let mut sampler = crate::sampler::Sampler::new(req.temperature, 0, 1.0, req.seed);
        // Word times count each earlier chunk as its feature frames, as the processor does.
        let frame_secs = self.cfg.features.hop_length as f64 / rate;
        let mut word_offset = 0f64;
        // Greedy decoding takes the chunks in groups, decoded together (`generate_many`).
        let group = if req.temperature <= 0.0 { decode_group() } else { 1 };
        let stop = || cancel.load(Ordering::SeqCst);
        'groups: for points in split_points(pcm, &self.cfg.features).chunks(group) {
            // The group's features and encoder outputs (None: shorter than one encoder position,
            // nothing to transcribe).
            let mut items = Vec::with_capacity(points.len());
            for &(s0, s1) in points {
                if stop() {
                    out.stopped = true;
                    break 'groups;
                }
                let piece = &pcm[s0..s1];
                let t0 = Instant::now();
                let feats = self.fx.features(piece, dither);
                out.feature_secs += t0.elapsed().as_secs_f64();
                let chunk_offset = word_offset;
                word_offset += feats.valid as f64 * frame_secs;
                let enc = (self.encoder.positions(feats.valid) > 0).then(|| {
                    let t1 = Instant::now();
                    let enc = self.encode(&feats, req.word_timestamps);
                    out.encode_secs += t1.elapsed().as_secs_f64();
                    enc
                });
                items.push((s0, s1, feats, chunk_offset, enc));
            }
            let t2 = Instant::now();
            let encs: Vec<&Encoded> = items.iter().filter_map(|it| it.4.as_ref()).collect();
            // (A single chunk decoded greedily takes the device's steps too, when it has them.)
            let one_greedy = encs.len() == 1 && req.temperature <= 0.0;
            let results = if encs.len() > 1 {
                self.generate_many(&encs, &prompt, req, &mut sampler, &stop)
            } else if let Some(r) = one_greedy
                .then(|| self.generate_many_device(&encs, &prompt, req, &mut sampler, &stop))
                .flatten()
            {
                r
            } else {
                encs.iter()
                    .map(|enc| {
                        self.generate(enc, &prompt, req, &mut sampler, &mut |_| {
                            if stop() { Flow::Stop } else { Flow::Continue }
                        })
                    })
                    .collect()
            };
            out.decode_secs += t2.elapsed().as_secs_f64();
            let mut results = results.into_iter();
            for (s0, s1, feats, chunk_offset, enc) in items {
                let (start, end) = (s0 as f64 / rate, s1 as f64 / rate);
                let Some(enc) = enc else {
                    let chunk = Chunk {
                        start,
                        end,
                        text: String::new(),
                        tokens: Vec::new(),
                        avg_logprob: 0.0,
                        words: Vec::new(),
                        alignment_error: None,
                    };
                    out.stopped |= on_chunk(&chunk) == Flow::Stop;
                    out.chunks.push(chunk);
                    if out.stopped {
                        break 'groups;
                    }
                    continue;
                };
                let Some((tokens, avg_logprob, stopped)) = results.next() else {
                    break 'groups;
                };
                out.tokens += tokens.len();
                let text = self.decode_text(&tokens);
                let (mut words, mut alignment_error) = (Vec::new(), None);
                if req.word_timestamps
                    && let Some(al) = &self.aligner
                {
                    let no_space = no_space(req.language, &text);
                    let (w, err) = al.align(&self.tok, &text, no_space, &enc, &feats)?;
                    words = w
                        .into_iter()
                        .map(|(word, a, b)| TimedWord {
                            word,
                            // Whole 10 ms frames: rounding only removes float noise.
                            start: ((chunk_offset + a) * 100.0).round() / 100.0,
                            end: ((chunk_offset + b) * 100.0).round() / 100.0,
                        })
                        .collect();
                    alignment_error = err;
                }
                let chunk = Chunk {
                    start,
                    end,
                    text,
                    tokens,
                    avg_logprob,
                    words,
                    alignment_error,
                };
                out.stopped |= stopped || on_chunk(&chunk) == Flow::Stop;
                out.chunks.push(chunk);
                if out.stopped {
                    break 'groups;
                }
            }
        }
        let texts: Vec<&str> = out.chunks.iter().map(|c| c.text.as_str()).filter(|t| !t.is_empty()).collect();
        let joined = texts.concat();
        out.text = if no_space(req.language, &joined) { joined } else { texts.join(" ") };
        Ok(out)
    }
}

#[doc(hidden)]
#[path = "cohere_asr_tiny.rs"]
pub mod tiny;

#[cfg(test)]
#[path = "cohere_asr_tests.rs"]
mod tests;
