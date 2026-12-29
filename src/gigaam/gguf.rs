//! The community GGUF conversions of the GigaAM models, read as the reference checkpoints they
//! were made from: their tensors under the reference's names (a [`Weights`]) and the model
//! configuration the reference would have (its `cfg`, as JSON), tokenizers inlined.
//!
//! - **transcribe.cpp** (`general.architecture = gigaam`: `handy-computer/gigaam-*-gguf`, and
//!   the files made from them, `alesha-pro/GigaAM-Dev-GGUF`,
//!   `egorsok/gigaam-multilingual-v2-ruen-e2e-rnnt-gguf`): its own tensor names
//!   (`enc.blocks.N.attn.linear_q`, `enc.stages.S.layers.L.ff1.in`, `pred.lstm.0.Wx`, ...) and
//!   the configuration as `stt.*` metadata; one head per file (the e2e head of the dual-head
//!   models). Where it keeps a value another way than the reference: the mel filter bank
//!   transposed, the LSTM's two biases summed, the Zapformer's stack projections stored scaled
//!   (and transposed again for the upsampling), its input and residual scales and output norm as
//!   metadata, multilingual v2's late fusion matrix split in its encoder and language columns,
//!   the rotary tables left out (recomputed as the checkpoints store them: [`super::zapformer`]).
//! - **audio.cpp** (`general.architecture = audiocpp`, family `gigaam_asr`:
//!   `amx-community/GigaAM-v4-GGUF`, `audio-cpp/audio.cpp-gguf`): the checkpoint's own names
//!   (in `audiocpp.tensor_names` for the names longer than GGUF allows), the repository's
//!   `config.json` and SentencePiece models embedded (`audiocpp.embedded_files.*`).
//!
//! Block-quantized tensors (Q8_0, Q4_K, Q5_K, Q6_K) are dequantized to float32 at load, as
//! every layer here computes in float32: a quantized file takes the memory of a float32 one and
//! gives the transcripts of its rounded weights.

use super::config::{Checkpoint, model_section};
use super::tokenizer::SpDecoder;
use super::weights::Weights;
use crate::gguf::{Header, Value as G};
use crate::safetensors::ModelFiles;
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::path::Path;

/// Which runtime wrote a GigaAM GGUF file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Writer {
    /// transcribe.cpp (`gigaam`).
    TranscribeCpp,
    /// audio.cpp (`audiocpp`, family `gigaam_asr`).
    AudioCpp,
}

/// The writer of a GigaAM conversion, None for any other GGUF file.
pub fn writer(h: &Header) -> Option<Writer> {
    match h.arch() {
        "gigaam" => Some(Writer::TranscribeCpp),
        "audiocpp" if h.get("audiocpp.model_spec.family").and_then(G::as_str) == Some("gigaam_asr") => Some(Writer::AudioCpp),
        _ => None,
    }
}

/// Whether `path` is a GigaAM GGUF conversion.
pub fn is_conversion(path: &Path) -> bool {
    crate::gguf::is_gguf(path) && crate::gguf::header(path).is_ok_and(|h| writer(&h).is_some())
}

/// The checkpoint of the GigaAM conversion at `path`.
pub fn load(path: &Path) -> Result<Checkpoint> {
    let h = crate::gguf::header(path)?;
    let w = writer(&h).with_context(|| format!("{}: not a GigaAM GGUF conversion (architecture {:?})", path.display(), h.arch()))?;
    let files = ModelFiles::open(path, true)?;
    match w {
        Writer::AudioCpp => audiocpp(&h, files),
        Writer::TranscribeCpp => transcribe_cpp(&h, files),
    }
    .with_context(|| path.display().to_string())
}

fn strs(v: &G) -> Option<Vec<String>> {
    v.as_array()?.iter().map(|x| x.as_str().map(str::to_string)).collect()
}

fn nums(v: &G) -> Option<Vec<f64>> {
    v.as_array()?.iter().map(G::as_f64).collect()
}

/// A SentencePiece model's pieces as a decoding's inlined tokenizer (`sentencepiece`: the
/// pieces and their kinds; see [`super::AsrHead::tokenizer`]).
fn inline_pieces(texts: Vec<String>, kinds: Vec<u32>) -> Value {
    json!({"pieces": texts, "kinds": kinds})
}

/// An audio.cpp file: the checkpoint's names, its embedded `config.json` and tokenizers.
fn audiocpp(h: &Header, mut files: ModelFiles) -> Result<Checkpoint> {
    let names = h
        .get("audiocpp.tensor_names")
        .and_then(strs)
        .context("audio.cpp file without audiocpp.tensor_names")?;
    ensure!(
        names.len() == h.tensors.len(),
        "{} tensor names for {} tensors",
        names.len(),
        h.tensors.len()
    );
    let map: HashMap<String, String> = h.tensors.iter().zip(&names).map(|(t, n)| (t.name.clone(), n.clone())).collect();
    files.rename(|n| map.get(n).cloned());
    let embedded = embedded_files(h)?;
    let raw: Value =
        serde_json::from_slice(embedded.get("config.json").context("no embedded config.json")?).context("embedded config.json")?;
    let mut cfg = model_section(&raw)
        .context("embedded config.json: no GigaAM model configuration")?
        .clone();
    // The decodings' SentencePiece models, from the embedded files of their names.
    let inline = |d: &mut Value| -> Result<()> {
        let Some(p) = d.get("model_path").and_then(Value::as_str) else {
            return Ok(());
        };
        let base = Path::new(p).file_name().and_then(|b| b.to_str()).unwrap_or(p).to_string();
        let bytes = embedded.get(&base).with_context(|| format!("no embedded {base}"))?;
        let sp = SpDecoder::parse(bytes).with_context(|| base.clone())?;
        d["sentencepiece"] = inline_pieces(
            sp.pieces.iter().map(|p| p.text.clone()).collect(),
            sp.pieces.iter().map(|p| p.kind).collect(),
        );
        Ok(())
    };
    if let Some(d) = cfg.get_mut("decoding") {
        inline(d)?;
    }
    if let Some(Value::Object(ds)) = cfg.get_mut("decodings") {
        for d in ds.values_mut() {
            inline(d)?;
        }
    }
    let prefix = if names.iter().any(|n| n.starts_with("model.encoder.")) {
        "model."
    } else {
        ""
    };
    Ok(Checkpoint {
        cfg,
        weights: Weights::new(files, prefix),
    })
}

/// The files audio.cpp embeds (`audiocpp.embedded_files.names` / `offsets` / `data`).
fn embedded_files(h: &Header) -> Result<HashMap<String, Vec<u8>>> {
    let names = h.get("audiocpp.embedded_files.names").and_then(strs).unwrap_or_default();
    let offs: Vec<usize> = h
        .get("audiocpp.embedded_files.offsets")
        .and_then(G::as_array)
        .map(|a| a.iter().filter_map(G::as_u64).map(|v| v as usize).collect())
        .unwrap_or_default();
    let data: Vec<u8> = h
        .get("audiocpp.embedded_files.data")
        .and_then(G::as_array)
        .map(|a| a.iter().map(|v| v.as_u64().unwrap_or(0) as u8).collect())
        .unwrap_or_default();
    ensure!(
        offs.len() == names.len() + 1,
        "audiocpp.embedded_files: {} offsets for {} files",
        offs.len(),
        names.len()
    );
    let mut out = HashMap::new();
    for (i, n) in names.into_iter().enumerate() {
        let (a, b) = (offs[i], offs[i + 1]);
        ensure!(a <= b && b <= data.len(), "audiocpp.embedded_files: {n} out of the data");
        out.insert(n, data[a..b].to_vec());
    }
    Ok(out)
}

/// The reference's name of a transcribe.cpp tensor (None: not one the reference has as such).
fn reference_name(n: &str, zap: bool, head: &str) -> Option<String> {
    fn wb(r: &str) -> Option<(&str, &str)> {
        r.rsplit_once('.').filter(|(_, s)| matches!(*s, "weight" | "bias"))
    }
    if n == "frontend.window" {
        return Some("preprocessor.featurizer.0.spectrogram.window".to_string());
    }
    if let Some(r) = n.strip_prefix("pred.") {
        return Some(match r {
            "embed.weight" => format!("{head}decoder.embed.weight"),
            _ => {
                let (l, t) = r.strip_prefix("lstm.")?.split_once('.')?;
                match t {
                    "Wx" => format!("{head}decoder.lstm.weight_ih_l{l}"),
                    "Wh" => format!("{head}decoder.lstm.weight_hh_l{l}"),
                    // (Summed with the other bias: `bias_ih` here, `bias_hh` made zero.)
                    "bias" => format!("{head}decoder.lstm.bias_ih_l{l}"),
                    _ => return None,
                }
            }
        });
    }
    if let Some(r) = n.strip_prefix("joint.") {
        let (m, s) = wb(r)?;
        let m = match m {
            "enc" | "pred" => m,
            "out" => "joint_net.1",
            _ => return None,
        };
        return Some(format!("{head}joint.{m}.{s}"));
    }
    if let Some(r) = n.strip_prefix("head.ctc.") {
        return Some(format!("head.decoder_layers.0.{r}"));
    }
    if !zap {
        // The Conformer (v3).
        if let Some(r) = n.strip_prefix("enc.pre_encode.") {
            return Some(format!("encoder.pre_encode.{r}"));
        }
        let r = n.strip_prefix("enc.blocks.")?;
        let (l, r) = r.split_once('.')?;
        let (m, s) = wb(r)?;
        let m = match m {
            "norm_ff1" => "norm_feed_forward1".to_string(),
            "norm_ff2" => "norm_feed_forward2".to_string(),
            "norm_conv" | "norm_out" => m.to_string(),
            "norm_attn" => "norm_self_att".to_string(),
            "conv.pointwise1" => "conv.pointwise_conv1".to_string(),
            "conv.pointwise2" => "conv.pointwise_conv2".to_string(),
            "conv.depthwise" => "conv.depthwise_conv".to_string(),
            "conv.ln" | "conv.bn" => "conv.batch_norm".to_string(),
            _ => {
                if let Some(x) = m.strip_prefix("ff1.") {
                    format!("feed_forward1.{x}")
                } else if let Some(x) = m.strip_prefix("ff2.") {
                    format!("feed_forward2.{x}")
                } else {
                    format!("self_attn.{}", m.strip_prefix("attn.")?)
                }
            }
        };
        return Some(format!("encoder.layers.{l}.{m}.{s}"));
    }
    // The Zapformer (v4, multilingual v2).
    if let Some(r) = n.strip_prefix("enc.frontend.") {
        let (m, s) = wb(r)?;
        let m = match m {
            "conv.0" => "conv1",
            "conv.1" => "conv2",
            "conv.2" => "conv3",
            "convnext.conv.dw" => "convnext.depthwise_conv",
            "convnext.conv.pw1" => "convnext.pointwise_conv1",
            "convnext.conv.pw2" => "convnext.pointwise_conv2",
            "out" => "out",
            _ => return None,
        };
        return Some(format!("encoder.encoder_embed.{m}.{s}"));
    }
    if let Some(r) = n.strip_prefix("enc.stages.") {
        let (st, r) = r.split_once('.')?;
        let sp = format!("encoder.encoder.encoders.{st}.");
        // (Stored scaled: read as such, see `Zapformer::load`.)
        if r == "proj.weight" {
            return Some(format!("{sp}proj.weight_scaled"));
        }
        let (l, r) = r.strip_prefix("layers.")?.split_once('.')?;
        let (m, s) = wb(r)?;
        let m = match m {
            "attn.in_norm" => "self_attn.in_norm",
            "attn.qk_in" => "self_attn.qk_in_proj",
            "attn.vg_in" => "self_attn.vg_in_proj",
            "attn.out" => "self_attn.out_proj",
            "conv_in" => "conv_module.in_proj",
            "conv_out" => "conv_module.out_proj",
            "conv.dw" => "conv_module.depthwise_conv",
            "conv.weighted_mean" => return Some(format!("{sp}layers.{l}.conv_module.weighted_mean.weights")),
            "ff1.in" => "feed_forward1.in_proj",
            "ff1.out" => "feed_forward1.out_proj",
            "ff2.in" => "feed_forward2.in_proj",
            "ff2.out" => "feed_forward2.out_proj",
            "out_norm" => "norm",
            _ => return None,
        };
        return Some(format!("{sp}layers.{l}.{m}.{s}"));
    }
    if let Some(r) = n.strip_prefix("lang.") {
        if r == "embed.weight" {
            return Some("language_embedding.weight".to_string());
        }
        if let Some(r) = r.strip_prefix("film.") {
            return Some(format!("encoder.language_film.projections.{r}"));
        }
        // (`fusion.0` is put together with its language columns: see `transcribe_cpp`.)
        return match r {
            "fusion.0.bias" => Some("language_fusion.kernel.0.bias".to_string()),
            "fusion.1.weight" => Some("language_fusion.kernel.3.weight".to_string()),
            "fusion.1.bias" => Some("language_fusion.kernel.3.bias".to_string()),
            _ => None,
        };
    }
    None
}

/// A transcribe.cpp file: the configuration from its metadata, its tensors renamed.
fn transcribe_cpp(h: &Header, mut files: ModelFiles) -> Result<Checkpoint> {
    let get = |k: &str| h.get(k);
    let u = |k: &str| -> Result<usize> { get(k).and_then(G::as_u64).map(|v| v as usize).with_context(|| format!("no {k}")) };
    let f = |k: &str| -> Result<f64> { get(k).and_then(G::as_f64).with_context(|| format!("no {k}")) };
    let s = |k: &str| get(k).and_then(G::as_str).unwrap_or_default().to_string();
    let us = |k: &str| -> Result<Vec<usize>> {
        get(k)
            .and_then(nums)
            .map(|v| v.into_iter().map(|x| x as usize).collect())
            .with_context(|| format!("no {k}"))
    };
    let variant = s("stt.variant");
    let zap = s("stt.gigaam.encoder.type") == "zapformer";
    let head_kind = s("stt.gigaam.head_kind");
    ensure!(
        matches!(head_kind.as_str(), "ctc" | "rnnt"),
        "stt.gigaam.head_kind {head_kind:?} (ctc or rnnt)"
    );
    ensure!(
        s("stt.frontend.type") == "mel",
        "stt.frontend.type {:?} (mel)",
        s("stt.frontend.type")
    );
    ensure!(
        s("stt.frontend.window") == "hann_periodic" && s("stt.frontend.normalize") == "none" && s("stt.frontend.mel_norm") == "htk",
        "a frontend other than the reference's (periodic Hann window, HTK mel scale, no normalization)"
    );
    ensure!(
        f("stt.frontend.dither").unwrap_or(0.0) == 0.0 && f("stt.frontend.pre_emphasis").unwrap_or(0.0) == 0.0,
        "a frontend with dither or pre-emphasis"
    );
    let n_mels = u("stt.frontend.num_mels")?;
    let preprocessor = json!({
        "_target_": "gigaam.preprocess.FeatureExtractor",
        "sample_rate": u("stt.frontend.sample_rate")?,
        "features": n_mels,
        "win_length": u("stt.frontend.win_length")?,
        "hop_length": u("stt.frontend.hop_length")?,
        "n_fft": u("stt.frontend.n_fft")?,
        "mel_scale": "htk",
        "mel_norm": null,
        "center": get("stt.frontend.center").and_then(|v| match v { G::Bool(b) => Some(*b), _ => None }).unwrap_or(false),
        "lowfreq": f("stt.frontend.f_min").unwrap_or(0.0),
        "highfreq": f("stt.frontend.f_max").unwrap_or(8000.0),
    });
    let d_model = u("stt.gigaam.encoder.d_model")?;
    let dims_of = |name: &str| -> Option<Vec<usize>> {
        h.tensors
            .iter()
            .find(|t| t.name == name)
            .map(|t| t.ne.iter().rev().copied().collect())
    };
    let mut cfg = json!({"model_name": variant, "preprocessor": preprocessor});
    let mut extra: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    if zap {
        let list = |k: &str| -> Result<String> { Ok(us(k)?.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")) };
        // transcribe.cpp writes the activation when it is not SiLU (multilingual v2's `swish`).
        let act = match s("stt.gigaam.encoder.activation").as_str() {
            "" | "silu" | "SiLU" => "SiLU",
            "swish" => "swish",
            a => bail!("stt.gigaam.encoder.activation {a:?}"),
        };
        cfg["encoder"] = json!({
            "_target_": "gigaam.encoder.ZapformerEncoder",
            "activation": act,
            "causal_frontend": get("stt.gigaam.encoder.causal_frontend").is_some_and(|v| matches!(v, G::Bool(true))),
            "in_channels": u("stt.gigaam.encoder.feat_in")?,
            "frontend_channels": list("stt.gigaam.encoder.frontend_channels")?,
            "num_encoder_layers": list("stt.gigaam.encoder.stage_layers")?,
            "encoder_dim": list("stt.gigaam.encoder.stage_dims")?,
            "num_heads": list("stt.gigaam.encoder.stage_heads")?,
            "query_head_dim": list("stt.gigaam.encoder.stage_qdim")?,
            "value_head_dim": list("stt.gigaam.encoder.stage_vdim")?,
            "feedforward_multiple": list("stt.gigaam.encoder.stage_ff_mult")?,
            "conv_params": list("stt.gigaam.encoder.stage_conv_kernel")?,
            "downsampling_factor": list("stt.gigaam.encoder.stage_downsampling")?,
            // The released Zapformers' (v4, multilingual v2) dual mode: full context, or
            // chunks of 4 / 8 / 16 frames that see 32 back.
            "dual_mode": true,
            "chunk_size": [-1, 4, 8, 16],
            "window_size": [[-1, -1], [32, 0], [32, 0], [32, 0]],
        });
        if let Some(b) = get("stt.gigaam.encoder.rope_base").and_then(G::as_f64) {
            ensure!(b == 10000.0, "stt.gigaam.encoder.rope_base {b} (10000)");
        }
        cfg["streaming"] = json!({"contexts": [
            {"future_context_ms": 160, "left_context": 32},
            {"future_context_ms": 320, "left_context": 32},
            {"future_context_ms": 640, "left_context": 32},
        ]});
        let scales = get("stt.gigaam.encoder.stage_input_scales")
            .and_then(nums)
            .context("no stage_input_scales")?;
        for (i, sc) in scales.iter().enumerate() {
            let sp = format!("encoder.encoder.encoders.{i}.");
            extra.push((format!("{sp}input_scale"), vec![1], vec![*sc as f32]));
            let r = get(&format!("stt.gigaam.encoder.stage_{i}.residual_scales"))
                .and_then(nums)
                .with_context(|| format!("no stage_{i}.residual_scales"))?;
            extra.push((format!("{sp}residual_scales"), vec![r.len()], r.iter().map(|&v| v as f32).collect()));
        }
        extra.push((
            "encoder.encoder.out_norm.scale".into(),
            vec![1],
            vec![f("stt.gigaam.encoder.out_norm.scale")? as f32],
        ));
        extra.push((
            "encoder.encoder.out_norm.eps".into(),
            vec![1],
            vec![f("stt.gigaam.encoder.out_norm.eps")? as f32],
        ));
        if let Some(codes) = get("stt.gigaam.language.codes").and_then(strs) {
            let film = us("stt.gigaam.language.film_layers").unwrap_or_default();
            let slots = dims_of("lang.embed.weight").context("no lang.embed.weight")?[0];
            let hidden = dims_of("lang.fusion.0.weight").map(|d| d[0]);
            cfg["language_conditioning"] = json!({
                "default_tag": null,
                "embedding_dim": u("stt.gigaam.language.embedding_dim")?,
                "film": {"enabled": !film.is_empty(), "placement": "custom", "layers": film},
                "languages": codes,
                "late_fusion": {"enabled": hidden.is_some(), "fusion": "mlp", "activation": "relu", "hidden": hidden.unwrap_or(0)},
                "num_slots": slots,
            });
        }
    } else {
        let pre = dims_of("enc.pre_encode.conv.0.weight").context("no enc.pre_encode.conv.0.weight")?;
        let attn = s("stt.gigaam.encoder.self_attention_model");
        ensure!(attn == "rotary", "stt.gigaam.encoder.self_attention_model {attn:?} (rotary)");
        let mut e = json!({
            "_target_": "gigaam.encoder.ConformerEncoder",
            "feat_in": u("stt.gigaam.encoder.feat_in")?,
            "n_layers": u("stt.gigaam.encoder.n_layers")?,
            "d_model": d_model,
            "subsampling_factor": u("stt.gigaam.encoder.subsampling_factor")?,
            "ff_expansion_factor": u("stt.gigaam.encoder.d_ff")? / d_model.max(1),
            "self_attention_model": attn,
            "pos_emb_max_len": u("stt.gigaam.encoder.pos_emb_max_len")?,
            "n_heads": u("stt.gigaam.encoder.n_heads")?,
            "conv_kernel_size": u("stt.gigaam.encoder.conv_kernel")?,
            "subs_kernel_size": u("stt.gigaam.encoder.subs_kernel_size")?,
            "subsampling": if pre.len() == 3 { "conv1d" } else { "conv2d" },
            "conv_norm_type": s("stt.gigaam.encoder.conv_norm_type"),
        });
        if let Some(b) = get("stt.gigaam.encoder.rope_base").and_then(G::as_f64) {
            e["rope_base"] = json!(b);
        }
        cfg["encoder"] = e;
    }
    // The head and its tokenizer.
    let tokens = get("tokenizer.ggml.tokens").and_then(strs).context("no tokenizer.ggml.tokens")?;
    let blank = u("tokenizer.ggml.blank_token_id")?;
    ensure!(blank <= tokens.len(), "blank id {blank} past {} tokens", tokens.len());
    let pieces = tokens[..blank].to_vec();
    let decoding = if s("tokenizer.ggml.model") == "char" {
        json!({"vocabulary": pieces})
    } else {
        let kinds: Vec<u32> = get("tokenizer.ggml.token_type")
            .and_then(nums)
            .map(|v| v.into_iter().map(|x| x as u32).collect())
            .unwrap_or_else(|| vec![1; tokens.len()]);
        json!({"sentencepiece": inline_pieces(pieces, kinds[..blank.min(kinds.len())].to_vec())})
    };
    let classes = blank + 1;
    // The dual-head models' head is their e2e one: named so (`heads.e2e`).
    let dual = zap;
    let head_prefix = if dual { "heads.e2e." } else { "head." };
    let mut decoding = decoding;
    let head = if head_kind == "ctc" {
        decoding["_target_"] = json!("gigaam.decoding.CTCGreedyDecoding");
        json!({"_target_": "gigaam.decoder.CTCHead", "feat_in": u("stt.gigaam.head.feat_in").unwrap_or(d_model), "num_classes": classes})
    } else {
        decoding["_target_"] = json!("gigaam.decoding.RNNTGreedyDecoding");
        decoding["max_symbols_per_step"] = json!(u("stt.gigaam.rnnt.max_symbols").unwrap_or(10));
        let (ph, jh) = (u("stt.gigaam.predictor.hidden")?, u("stt.gigaam.joint.hidden")?);
        ensure!(
            u("stt.gigaam.joint.num_classes")? == classes,
            "joint classes differ from the vocabulary"
        );
        if let Some(a) = get("stt.gigaam.joint.activation").and_then(G::as_str) {
            ensure!(a == "relu", "stt.gigaam.joint.activation {a:?} (relu)");
        }
        json!({
            "_target_": "gigaam.decoder.RNNTHead",
            "decoder": {"pred_hidden": ph, "pred_rnn_layers": u("stt.gigaam.predictor.n_layers")?, "num_classes": classes},
            "joint": {"enc_hidden": d_model, "pred_hidden": ph, "joint_hidden": jh, "num_classes": classes},
        })
    };
    if dual {
        cfg["heads"] = json!({"e2e": head});
        cfg["decodings"] = json!({"e2e": decoding});
    } else {
        cfg["head"] = head;
        cfg["decoding"] = decoding;
    }
    // The tensors under the reference's names.
    let map: HashMap<String, String> = h
        .tensors
        .iter()
        .filter_map(|t| reference_name(&t.name, zap, head_prefix).map(|r| (t.name.clone(), r)))
        .collect();
    files.rename(|n| map.get(n).cloned());
    let mut w = Weights::new(files, "");
    // The mel filter bank, stored `[n_mels, n_freqs]`: the reference's is `[n_freqs, n_mels]`.
    let fb = w.files().f32("frontend.mel_filterbank").context("no frontend.mel_filterbank")?;
    let n_freqs = fb.len() / n_mels.max(1);
    ensure!(n_freqs * n_mels == fb.len(), "mel filter bank of {} values", fb.len());
    let mut t = vec![0f32; fb.len()];
    for m in 0..n_mels {
        for k in 0..n_freqs {
            t[k * n_mels + m] = fb[m * n_freqs + k];
        }
    }
    w.insert("preprocessor.featurizer.0.mel_scale.fb", vec![n_freqs, n_mels], t)?;
    // The LSTM's biases, summed into `bias_ih`.
    if head_kind == "rnnt" {
        for l in 0..u("stt.gigaam.predictor.n_layers")? {
            let n = format!("{head_prefix}decoder.lstm.bias_ih_l{l}");
            let len = w.shape(&n)?.iter().product();
            w.insert(&format!("{head_prefix}decoder.lstm.bias_hh_l{l}"), vec![len], vec![0.0; len])?;
        }
    }
    // Multilingual v2's late fusion: `[hidden, enc | language]`, from its two parts.
    if w.files().has("lang.fusion.0.weight") {
        let (a, b) = (w.files().f32("lang.fusion.0.weight")?, w.files().f32("lang.fusion.0.emb.weight")?);
        let hidden = dims_of("lang.fusion.0.weight").context("lang.fusion.0.weight")?[0];
        let (ea, eb) = (a.len() / hidden, b.len() / hidden);
        let mut k = Vec::with_capacity(a.len() + b.len());
        for r in 0..hidden {
            k.extend_from_slice(&a[r * ea..(r + 1) * ea]);
            k.extend_from_slice(&b[r * eb..(r + 1) * eb]);
        }
        w.insert("language_fusion.kernel.0.weight", vec![hidden, ea + eb], k)?;
    }
    for (n, shape, d) in extra {
        w.insert(&n, shape, d)?;
    }
    Ok(Checkpoint { cfg, weights: w })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transcribe_cpp_names() {
        let r = |n: &str, zap: bool| reference_name(n, zap, if zap { "heads.e2e." } else { "head." });
        assert_eq!(
            r("enc.blocks.3.attn.linear_q.weight", false).unwrap(),
            "encoder.layers.3.self_attn.linear_q.weight"
        );
        assert_eq!(
            r("enc.blocks.0.norm_ff1.bias", false).unwrap(),
            "encoder.layers.0.norm_feed_forward1.bias"
        );
        assert_eq!(
            r("enc.blocks.15.conv.ln.weight", false).unwrap(),
            "encoder.layers.15.conv.batch_norm.weight"
        );
        assert_eq!(
            r("enc.blocks.1.ff2.linear1.weight", false).unwrap(),
            "encoder.layers.1.feed_forward2.linear1.weight"
        );
        assert_eq!(r("enc.pre_encode.conv.2.bias", false).unwrap(), "encoder.pre_encode.conv.2.bias");
        assert_eq!(r("head.ctc.weight", false).unwrap(), "head.decoder_layers.0.weight");
        assert_eq!(r("pred.lstm.0.Wx", false).unwrap(), "head.decoder.lstm.weight_ih_l0");
        assert_eq!(r("joint.out.bias", true).unwrap(), "heads.e2e.joint.joint_net.1.bias");
        assert_eq!(
            r("enc.stages.1.layers.10.attn.qk_in.weight", true).unwrap(),
            "encoder.encoder.encoders.1.layers.10.self_attn.qk_in_proj.weight"
        );
        assert_eq!(
            r("enc.stages.0.layers.2.conv.weighted_mean.weight", true).unwrap(),
            "encoder.encoder.encoders.0.layers.2.conv_module.weighted_mean.weights"
        );
        assert_eq!(
            r("enc.stages.2.proj.weight", true).unwrap(),
            "encoder.encoder.encoders.2.proj.weight_scaled"
        );
        assert_eq!(r("enc.frontend.conv.1.weight", true).unwrap(), "encoder.encoder_embed.conv2.weight");
        assert_eq!(r("lang.film.7.weight", true).unwrap(), "encoder.language_film.projections.7.weight");
        assert_eq!(r("lang.fusion.1.weight", true).unwrap(), "language_fusion.kernel.3.weight");
        // Read another way, or not at all.
        for n in ["enc.stages.0.proj_out.weight", "lang.fusion.0.weight", "frontend.mel_filterbank"] {
            assert_eq!(r(n, true), None, "{n}");
        }
    }
}
