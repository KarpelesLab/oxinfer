//! Gemma 4 / Gemma 3 text-model configuration, parsed from HuggingFace `config.json`.

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;

fn d256() -> usize {
    256
}
fn d512() -> usize {
    512
}
fn d_eps() -> f64 {
    1e-6
}
fn d_maxpos() -> usize {
    131_072
}
fn d_vocab() -> usize {
    262_144
}

#[derive(Debug, Clone, Deserialize, Default)]
#[non_exhaustive]
pub struct RopeParams {
    pub rope_theta: f64,
    #[serde(default)]
    pub partial_rotary_factor: Option<f64>,
    #[serde(default)]
    pub rope_type: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
#[non_exhaustive]
pub struct TextConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    #[serde(default = "d256")]
    pub head_dim: usize,
    #[serde(default = "d512")]
    pub global_head_dim: usize,
    #[serde(default)]
    pub num_global_key_value_heads: Option<usize>,
    #[serde(default)]
    pub attention_k_eq_v: bool,
    #[serde(default = "d_vocab")]
    pub vocab_size: usize,
    #[serde(default = "d_vocab")]
    pub vocab_size_per_layer_input: usize,
    #[serde(default = "d256")]
    pub hidden_size_per_layer_input: usize,
    #[serde(default = "d512")]
    pub sliding_window: usize,
    #[serde(default)]
    pub num_kv_shared_layers: usize,
    #[serde(default)]
    pub final_logit_softcapping: Option<f64>,
    #[serde(default = "d_eps")]
    pub rms_norm_eps: f64,
    #[serde(default)]
    pub layer_types: Option<Vec<String>>,
    #[serde(default)]
    pub rope_parameters: Option<HashMap<String, RopeParams>>,
    #[serde(default)]
    pub use_double_wide_mlp: bool,
    #[serde(default)]
    pub enable_moe_block: bool,
    #[serde(default)]
    pub num_experts: Option<usize>,
    #[serde(default)]
    pub top_k_experts: Option<usize>,
    #[serde(default)]
    pub moe_intermediate_size: Option<usize>,
    #[serde(default = "d_maxpos")]
    pub max_position_embeddings: usize,
    /// Gemma 3: the attention scale is `query_pre_attn_scalar^-0.5` (Gemma 4 uses 1.0).
    #[serde(default)]
    pub query_pre_attn_scalar: Option<f64>,
    #[serde(default)]
    pub rope_theta: Option<f64>,
    #[serde(default)]
    pub rope_local_base_freq: Option<f64>,
    #[serde(default)]
    pub rope_scaling: Option<serde_json::Value>,
    /// `true` / `"all"` (encoders: EmbeddingGemma): every position attends both ways (within the
    /// window on sliding layers). `"vision"` (Gemma 4 12B / 31B / 26B-A4B): the soft tokens of one
    /// image attend to each other both ways on sliding layers; everything else is causal.
    #[serde(default)]
    pub use_bidirectional_attention: Option<serde_json::Value>,
    /// Gemma 3 (set from `model_type`): RMSNorm scales by `1 + weight`, V is not normed, every
    /// layer has the same head dim, and the layer pattern does not force a global last layer.
    #[serde(skip)]
    pub gemma3: bool,
    /// Muse Glimmer (set from `model_type`, see [`crate::glimmer`]): Gemma 3's layer with the
    /// token embedding RMS-normed instead of scaled, weightless query / key norms, queries times
    /// [`Self::qk_scale_factor`], gated attention outputs, SiLU, an untied head, and the logits
    /// times [`Self::output_multiplier`] before the soft cap.
    #[serde(skip)]
    pub glimmer: bool,
    /// Muse Glimmer: the eps of the two norms after a sublayer (the others use `rms_norm_eps`).
    #[serde(default)]
    pub post_norm_eps: Option<f64>,
    /// Muse Glimmer: the normed queries are multiplied by this.
    #[serde(default)]
    pub qk_scale_factor: Option<f64>,
    /// Muse Glimmer: the head's logits are multiplied by this before the soft cap.
    #[serde(default)]
    pub output_multiplier: Option<f64>,
    /// Muse Glimmer GGUF files (llama.cpp's `muse-glimmer`): the rows of the query and key
    /// projections are in the order of a rotary embedding over adjacent pairs, the norm gains
    /// are stored with their `1 +` and the query norm's with `qk_scale_factor`.
    #[serde(default)]
    pub glimmer_gguf: bool,
    /// Gemma 3 GGUF files (llama.cpp's `gemma3`): the norm gains are stored with their `1 +`.
    #[serde(default)]
    pub gemma3_gguf: bool,
}

#[derive(Debug, Clone)]
pub struct RopeSpec {
    pub theta: f64,
    /// Fraction of the head dim that is rotated (1.0 = full RoPE).
    pub proportion: f64,
    /// Linear position scaling: frequencies are divided by this.
    pub factor: f64,
}

/// Gemma 3 configs (notably multimodal ones) omit fields that equal the transformers defaults.
const GEMMA3_DEFAULTS: [(&str, f64); 13] = [
    ("vocab_size", 262_208.0),
    ("hidden_size", 2304.0),
    ("intermediate_size", 9216.0),
    ("num_hidden_layers", 26.0),
    ("num_attention_heads", 8.0),
    ("num_key_value_heads", 4.0),
    ("head_dim", 256.0),
    ("query_pre_attn_scalar", 256.0),
    ("sliding_window", 4096.0),
    ("rope_theta", 1_000_000.0),
    ("rope_local_base_freq", 10_000.0),
    ("rms_norm_eps", 1e-6),
    ("max_position_embeddings", 131_072.0),
];

/// transformers 5.20+ saves Gemma 4's global-layer attention shape as `per_layer_config`
/// (`{"5": {"head_dim": 512, "num_key_value_heads": 2}, ...}` for the full-attention layers)
/// instead of `global_head_dim` / `num_global_key_value_heads`: maps it back.
fn per_layer_overrides(o: &mut serde_json::Map<String, serde_json::Value>) -> Result<()> {
    let Some(plc) = o.get("per_layer_config").and_then(|v| v.as_object()).cloned() else {
        return Ok(());
    };
    let mut seen: Option<&serde_json::Value> = None;
    for v in plc.values() {
        if seen.is_some_and(|s| s != v) {
            bail!("per_layer_config with different overrides per layer is not supported");
        }
        seen = Some(v);
    }
    if let Some(v) = seen {
        if let Some(extra) = v
            .as_object()
            .and_then(|m| m.keys().find(|k| !matches!(k.as_str(), "head_dim" | "num_key_value_heads")))
        {
            bail!("per_layer_config override {extra:?} is not supported");
        }
        for (from, to) in [
            ("head_dim", "global_head_dim"),
            ("num_key_value_heads", "num_global_key_value_heads"),
        ] {
            if let Some(x) = v.get(from) {
                o.insert(to.into(), x.clone());
            }
        }
    }
    Ok(())
}

/// The most layers a config may have: the loaders build per-layer tables before they look at
/// the weights, so a damaged `num_hidden_layers` must not reach them.
pub const MAX_LAYERS: usize = 1 << 16;

/// An error for a layer count no model has (see [`MAX_LAYERS`]).
pub fn check_layer_count(n: usize) -> Result<()> {
    if n > MAX_LAYERS {
        bail!("config: implausible layer count {n}");
    }
    Ok(())
}

/// The sizes a config may give, by key, wherever the key is (the root, `text_config`,
/// `vision_config`, ...): (keys, the largest value, whether 0 is refused). The loaders size
/// tables and products of these before the weights are read, and divide by some: a damaged
/// value must be an error, not an overflow, a division by zero or an allocation of terabytes.
/// The bounds are far above every released model (the widest hidden size is ~2^15, the largest
/// vocabulary ~2^18, the most experts 2^10), and keep a product of three sizes within 64 bits.
const SIZE_BOUNDS: &[(&[&str], u64, bool)] = &[
    // (Not `head_dim`: GLM-5.3-Flash's config gives 0, its heads' widths being `qk_head_dim`.)
    (&["hidden_size", "vocab_size", "num_attention_heads"], 0, true),
    (
        &[
            "hidden_size",
            "intermediate_size",
            "moe_intermediate_size",
            "shared_expert_intermediate_size",
            "head_dim",
            "kv_lora_rank",
            "q_lora_rank",
            "qk_rope_head_dim",
            "qk_nope_head_dim",
            "v_head_dim",
            "linear_key_head_dim",
            "linear_value_head_dim",
            "linear_conv_kernel_dim",
            "index_head_dim",
            "o_lora_rank",
            "dim",
            "hidden_dim",
            "d_model",
            "n_embd",
            "ffn_dim",
            "d_ff",
            "ffn_hidden_size",
            "moe_inter_dim",
            "inter_dim",
            "embed_dim",
            "projection_dim",
            "patch_size",
            "spatial_merge_size",
            "image_size",
            "num_channels",
            "out_hidden_size",
            "indexer_head_dim",
            "ple_embed_dim",
            "ple_conv_kernel_size",
            "qk_head_dim",
            "conv_kernel_size",
            "engram_head_dim",
            "mamba_head_dim",
            "ssm_state_size",
            "moe_shared_expert_intermediate_size",
            "short_conv_kernel_size",
            "swa_head_dim",
            "d_rel",
            "rel_extent",
            "per_layer_embedding_dim",
            "hidden_size_per_layer_input",
        ],
        1 << 20,
        false,
    ),
    (
        &[
            "num_attention_heads",
            "num_key_value_heads",
            "num_heads",
            "num_kv_heads",
            "n_heads",
            "n_kv_heads",
            "n_head",
            "linear_num_key_heads",
            "linear_num_value_heads",
            "index_n_heads",
            "num_experts",
            "num_local_experts",
            "n_routed_experts",
            "n_experts",
            "num_experts_per_tok",
            "n_shared_experts",
            "num_shared_experts",
            "moe_topk",
            "n_group",
            "topk_group",
            "n_activated_experts",
            "hc_count",
            "hc_lowrank",
            "indexer_n_heads",
            "ngram_size",
            "heads_per_ngram",
            "num_hidden_layers",
            "num_layers",
            "n_layers",
            "n_layer",
            "mtp_num_hidden_layers",
            "num_nextn_predict_layers",
            "num_householder",
            "engram_n_heads",
            "engram_max_ngram_size",
            "o_groups",
            "num_experts_per_token",
            "index_num_heads",
            "zero_expert_num",
            "raon_mhc_streams",
            "downsample_ratio",
            "posemb_grid_size",
        ],
        1 << 16,
        false,
    ),
    (
        &[
            "vocab_size",
            "n_vocab",
            "engram_vocab_size",
            "unpadded_vocab_size",
            "vocab_size_per_layer_input",
        ],
        1 << 24,
        false,
    ),
    (&["unpadded_vocab_size"], 0, true),
    // Image, video and audio models (diffusers' transformers, UNets and VAEs, CLIP, T5, Whisper,
    // codecs): widths, and counts of layers, blocks and heads (in an array too, one per block).
    (
        &[
            "in_channels",
            "out_channels",
            "latent_channels",
            "attention_head_dim",
            "joint_attention_dim",
            "pooled_projection_dim",
            "caption_projection_dim",
            "cross_attention_dim",
            "block_out_channels",
            "norm_num_groups",
            "encoder_ffn_dim",
            "decoder_ffn_dim",
            "num_mel_bins",
            "d_kv",
            "text_embed_dim",
            "z_dim",
            "base_dim",
        ],
        1 << 20,
        false,
    ),
    (
        &[
            "num_single_layers",
            "layers_per_block",
            "encoder_layers",
            "decoder_layers",
            "encoder_attention_heads",
            "decoder_attention_heads",
            "num_res_blocks",
            "transformer_layers_per_block",
            "pos_embed_max_size",
            "connector_num_layers",
        ],
        1 << 16,
        false,
    ),
    (
        &[
            "attention_head_dim",
            "norm_num_groups",
            "encoder_attention_heads",
            "decoder_attention_heads",
            "d_model",
        ],
        0,
        true,
    ),
    (&["sliding_window", "sliding_window_size"], 1 << 32, false),
    // Passes over the same layers for each token.
    (&["loop_num_passes"], 256, false),
    // DeepSeek V4's hyper-connection streams (4 in the releases; their mixing matrices are
    // streams squared per token) and the Sinkhorn iterations that normalize them (20).
    (&["hc_mult", "hc_count"], 256, false),
    (&["hc_sinkhorn_iters"], 1 << 10, false),
];

/// Refuses a config (the whole JSON of `config.json` or `params.json`) with a size out of its
/// bounds, wherever it is: widths up to 2^20, head, expert and layer counts up to 2^16,
/// vocabularies up to 2^24, windows up to 2^32; a hidden size, vocabulary or head count of 0;
/// a `partial_rotary_factor` outside 0 to 1.
pub fn check_sizes(v: &serde_json::Value) -> Result<()> {
    fn walk(v: &serde_json::Value, depth: usize) -> Result<()> {
        match v {
            serde_json::Value::Object(m) => {
                for (k, x) in m {
                    // A fraction of the head's dimensions.
                    if k == "partial_rotary_factor"
                        && let Some(f) = x.as_f64()
                        && !(0.0..=1.0).contains(&f)
                    {
                        bail!("config: implausible {k} {f}");
                    }
                    // (A number, or one per block or layer.)
                    let one = std::slice::from_ref(x);
                    let all = x.as_array().map_or(one, Vec::as_slice);
                    for n in all.iter().filter_map(|x| x.as_u64()) {
                        for (keys, max, nonzero) in SIZE_BOUNDS {
                            // (0 refused in a model's own config and its sub-configs only.)
                            let zero = *nonzero && n == 0 && depth <= 1;
                            if keys.contains(&k.as_str()) && (zero || (*max > 0 && n > *max)) {
                                bail!("config: implausible {k} {n}");
                            }
                        }
                    }
                    if depth < 8 {
                        walk(x, depth + 1)?;
                    }
                }
            }
            serde_json::Value::Array(a) if depth < 8 => a.iter().try_for_each(|x| walk(x, depth + 1))?,
            _ => {}
        }
        Ok(())
    }
    walk(v, 0)
}

/// A JSON configuration (a file's bytes, or the text a weight file's metadata holds) with its
/// sizes checked ([`check_sizes`]): what the image, video and audio families read theirs with.
pub fn parse_config(bytes: &[u8]) -> Result<serde_json::Value> {
    let v: serde_json::Value = serde_json::from_slice(bytes)?;
    check_sizes(&v)?;
    check_magnitudes(&v)?;
    Ok(v)
}

/// The largest number an image, video or audio model's configuration gives (a width, a count, a
/// kernel, a rate, a token id, a pixel count), but for RoPE bases, seeds and context lengths:
/// the families multiply and add these as they size their tables, and a damaged one must be an
/// error, not an overflow. (The product of two stays within 64 bits.) No released configuration
/// comes near: the largest are video processors' 1.5 x 2^24 pixels.
pub const MAX_MEDIA_NUMBER: f64 = (1u64 << 31) as f64;

/// The keys whose values may be larger than [`MAX_MEDIA_NUMBER`] (by substring): RoPE bases,
/// seeds and context lengths.
const LARGE_KEYS: [&str; 5] = ["theta", "base", "seed", "max_position", "max_length"];

/// Refuses a number past [`MAX_MEDIA_NUMBER`] (either sign) anywhere in `v`, but under the keys
/// of [`LARGE_KEYS`].
fn check_magnitudes(v: &serde_json::Value) -> Result<()> {
    fn walk(v: &serde_json::Value, key: &str, depth: usize) -> Result<()> {
        match v {
            serde_json::Value::Number(n) => {
                let x = n.as_f64().unwrap_or(f64::INFINITY);
                if (x.is_nan() || x.abs() > MAX_MEDIA_NUMBER) && !LARGE_KEYS.iter().any(|k| key.contains(k)) {
                    bail!("config: implausible {key} {n}");
                }
            }
            serde_json::Value::Object(m) if depth < 16 => m.iter().try_for_each(|(k, x)| walk(x, k, depth + 1))?,
            serde_json::Value::Array(a) if depth < 16 => a.iter().try_for_each(|x| walk(x, key, depth + 1))?,
            _ => {}
        }
        Ok(())
    }
    walk(v, "", 0)
}

/// [`parse_config`] of the file at `path` (named in the errors).
pub fn read_config(path: &Path) -> Result<serde_json::Value> {
    parse_config(&crate::fsx::read(path)?).with_context(|| path.display().to_string())
}

/// [`read_config`] into a typed configuration.
pub fn read_config_as<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
    serde_json::from_value(read_config(path)?).with_context(|| path.display().to_string())
}

/// A GGUF file's configuration ([`crate::gguf::Header::config_json`]) with the context it was
/// trained for (llama.cpp's `<arch>.context_length`) as `max_position_embeddings` where the
/// conversion gives none.
pub(crate) fn gguf_config(dir: &Path) -> Result<serde_json::Value> {
    let h = crate::gguf::header(dir)?;
    let mut raw = h.config_json()?;
    if let Some(n) = h
        .get(&format!("{}.context_length", h.arch()))
        .and_then(crate::gguf::Value::as_u64)
        .filter(|&n| n > 0)
        && let Some(o) = raw.as_object_mut()
    {
        o.entry("max_position_embeddings").or_insert(n.into());
    }
    Ok(raw)
}

/// The positions a session of the model is made to hold, from a text configuration: its
/// `max_position_embeddings`, or the context a RoPE scaling stretches the original one to
/// (`factor` times `original_max_position_embeddings`: Qwen3's YaRN, 32,768 x 4) where that is
/// more. None when the configuration gives none. Used to stop the KV caches' room there
/// ([`crate::model::kv_grow`]); a session may still go past it.
fn context_of(text: &serde_json::Value) -> Option<usize> {
    let n = text.get("max_position_embeddings")?.as_u64().filter(|&n| n > 0)?;
    let scaled = ["rope_scaling", "rope_parameters"]
        .iter()
        .filter_map(|k| text.get(k))
        .filter_map(|r| {
            let f = r.get("factor")?.as_f64().filter(|f| f.is_finite() && *f > 1.0)?;
            let o = r.get("original_max_position_embeddings").and_then(|v| v.as_u64()).unwrap_or(n);
            Some((o as f64 * f) as u64)
        })
        .max()
        .unwrap_or(0);
    // (Past 2^30 positions: not a context any session holds.)
    usize::try_from(n.max(scaled).min(1 << 30)).ok()
}

impl TextConfig {
    pub fn load(dir: &Path) -> Result<Self> {
        let raw: serde_json::Value = if crate::gguf::is_gguf(dir) {
            gguf_config(dir)?
        } else {
            serde_json::from_slice(&crate::fsx::read(&dir.join("config.json"))?)?
        };
        Self::from_json(raw)
    }

    /// From a `config.json` object (its `text_config` when it has one).
    pub fn from_json(raw: serde_json::Value) -> Result<Self> {
        check_sizes(&raw)?;
        let mt = raw.get("model_type").and_then(|v| v.as_str()).unwrap_or_default();
        let gemma3 = mt == "gemma3" || mt == "gemma3_text";
        let glimmer = crate::glimmer::is_model_type(mt);
        let mut text = raw.get("text_config").cloned().unwrap_or(raw);
        if glimmer && let Some(o) = text.as_object_mut() {
            crate::glimmer::text_config(o)?;
        }
        if gemma3 && let Some(o) = text.as_object_mut() {
            for (k, v) in GEMMA3_DEFAULTS {
                if o.get(k).is_none_or(|x| x.is_null()) {
                    let n = if v.fract() == 0.0 && v > 1.0 {
                        serde_json::Value::from(v as u64)
                    } else {
                        serde_json::Value::from(v)
                    };
                    o.insert(k.to_string(), n);
                }
            }
            let hd = o["head_dim"].clone();
            o.insert("global_head_dim".into(), hd);
            o.insert("hidden_size_per_layer_input".into(), 0.into());
            if o.get("layer_types").is_none_or(|x| x.is_null()) {
                let k = o.get("sliding_window_pattern").and_then(|v| v.as_u64()).unwrap_or(6) as usize;
                let n = o["num_hidden_layers"].as_u64().unwrap_or(0) as usize;
                check_layer_count(n)?;
                let lt: Vec<&str> = (0..n)
                    .map(|i| if (i + 1) % k == 0 { "full_attention" } else { "sliding_attention" })
                    .collect();
                o.insert("layer_types".into(), lt.into());
            }
        }
        if let Some(o) = text.as_object_mut() {
            per_layer_overrides(o)?;
        }
        let mut cfg: TextConfig = serde_json::from_value(text).context("parse text config")?;
        check_layer_count(cfg.num_hidden_layers)?;
        cfg.gemma3 = gemma3;
        cfg.glimmer = glimmer;
        if cfg.bidirectional() && (gemma3 || cfg.use_bidirectional_attention.as_ref().is_some_and(|v| v == "all")) {
            // As transformers' Gemma3TextConfig: the stored window spans both directions, so each
            // side sees `window / 2` (keys less than `window / 2 + 1` positions away).
            cfg.sliding_window = cfg.sliding_window / 2 + 1;
        }
        cfg.finalize()?;
        // Each layer that shares another's K/V has one of its kind before the shared ones.
        if cfg.num_kv_shared_layers > 0 {
            let n = cfg.num_hidden_layers;
            let first = n.checked_sub(cfg.num_kv_shared_layers).filter(|&f| f > 0).unwrap_or(0);
            if first == 0 || (first..n).any(|l| !(0..first).any(|s| cfg.is_sliding(s) == cfg.is_sliding(l))) {
                bail!(
                    "config: {} of {n} layers share K/V with none of their kind",
                    cfg.num_kv_shared_layers
                );
            }
        }
        Ok(cfg)
    }

    pub fn bidirectional(&self) -> bool {
        match &self.use_bidirectional_attention {
            Some(serde_json::Value::Bool(b)) => *b,
            Some(serde_json::Value::String(s)) => s == "all",
            _ => false,
        }
    }

    /// Image soft tokens attend to the other soft tokens of their image both ways (sliding layers).
    pub fn vision_bidirectional(&self) -> bool {
        matches!(&self.use_bidirectional_attention, Some(serde_json::Value::String(s)) if s == "vision")
    }

    /// Whether an image's soft tokens attend to each other both ways, and then on which layers:
    /// Some(false) on the sliding layers only (Gemma 4's `vision_bidirectional`), Some(true) on
    /// every layer (Gemma 3's `token_type_ids` mask: transformers' `create_masks_for_vision_model`
    /// ORs the image blocks into the global layers' causal mask and into the sliding ones' before
    /// their window), None for neither.
    pub fn image_blocks(&self) -> Option<bool> {
        if self.vision_bidirectional() {
            Some(false)
        } else if self.gemma3 && !self.bidirectional() {
            Some(true)
        } else {
            None
        }
    }

    /// Gemma 4 MoE layers (26B-A4B): a router and routed experts beside the dense MLP.
    pub fn moe(&self) -> Option<(usize, usize, usize)> {
        if !self.enable_moe_block {
            return None;
        }
        Some((
            self.num_experts.unwrap_or(0),
            self.top_k_experts.unwrap_or(0),
            self.moe_intermediate_size.unwrap_or(0),
        ))
    }

    /// Attention scale applied to the queries.
    pub fn query_scale(&self) -> f32 {
        self.query_pre_attn_scalar.map_or(1.0, |s| s.powf(-0.5) as f32)
    }

    /// RMSNorm weight offset: Gemma 3 and Muse Glimmer scale by `1 + weight` (a GGUF file of
    /// either stores the sum).
    pub fn norm_offset(&self) -> f32 {
        if (self.gemma3 && !self.gemma3_gguf) || (self.glimmer && !self.glimmer_gguf) {
            1.0
        } else {
            0.0
        }
    }

    /// Whether the values are RMS-normed (Gemma 4).
    pub fn v_norm(&self) -> bool {
        !self.gemma3 && !self.glimmer
    }

    /// The eps of the norms after the attention and after the MLP.
    pub fn post_eps(&self) -> f32 {
        self.post_norm_eps.unwrap_or(self.rms_norm_eps) as f32
    }

    fn finalize(&mut self) -> Result<()> {
        if self.layer_types.is_none() {
            // Default 5:1 pattern.
            self.layer_types = Some(
                (0..self.num_hidden_layers)
                    .map(|i| if (i + 1) % 6 == 0 { "full_attention" } else { "sliding_attention" }.to_string())
                    .collect(),
            );
        }
        let lt = self.layer_types.as_mut().unwrap();
        if lt.len() != self.num_hidden_layers {
            bail!("layer_types has {} entries, expected {}", lt.len(), self.num_hidden_layers);
        }
        if !self.gemma3
            && !self.glimmer
            && let Some(last) = lt.last_mut()
        {
            *last = "full_attention".to_string();
        }
        if let Some((n, k, mi)) = self.moe()
            && (n == 0 || k == 0 || k > n || mi == 0)
        {
            bail!("MoE config: {n} experts, top {k}, expert width {mi}");
        }
        Ok(())
    }

    pub fn is_sliding(&self, layer: usize) -> bool {
        self.layer_types.as_ref().unwrap()[layer] == "sliding_attention"
    }

    pub fn layer_head_dim(&self, layer: usize) -> usize {
        if self.is_sliding(layer) {
            self.head_dim
        } else {
            self.global_head_dim
        }
    }

    pub fn layer_n_kv(&self, layer: usize) -> usize {
        if !self.is_sliding(layer)
            && self.attention_k_eq_v
            && let Some(n) = self.num_global_key_value_heads
        {
            return n;
        }
        self.num_key_value_heads
    }

    /// Global layers reuse K as V when `attention_k_eq_v` is set.
    pub fn layer_k_eq_v(&self, layer: usize) -> bool {
        !self.is_sliding(layer) && self.attention_k_eq_v
    }

    pub fn first_kv_shared_layer(&self) -> usize {
        self.num_hidden_layers - self.num_kv_shared_layers
    }

    pub fn is_kv_shared(&self, layer: usize) -> bool {
        self.num_kv_shared_layers > 0 && layer >= self.first_kv_shared_layer()
    }

    /// Index of the layer whose KV cache this layer reads from.
    pub fn kv_source(&self, layer: usize) -> usize {
        if !self.is_kv_shared(layer) {
            return layer;
        }
        let first = self.first_kv_shared_layer();
        let sliding = self.is_sliding(layer);
        (0..first)
            .rev()
            .find(|&l| self.is_sliding(l) == sliding)
            .expect("no non-shared layer of matching type")
    }

    /// Layers whose K/V are the model's "shared KV states" (consumed by KV-sharing layers and
    /// by the drafter): the last non-shared layer of each type, as (sliding, global).
    pub fn shared_kv_layers(&self) -> (usize, usize) {
        let first = self.first_kv_shared_layer();
        let s = (0..first).rev().find(|&l| self.is_sliding(l)).expect("no sliding layer");
        let g = (0..first).rev().find(|&l| !self.is_sliding(l)).expect("no global layer");
        (s, g)
    }

    pub fn layer_intermediate(&self, layer: usize) -> usize {
        if self.use_double_wide_mlp && self.is_kv_shared(layer) {
            self.intermediate_size * 2
        } else {
            self.intermediate_size
        }
    }

    pub fn rope_spec(&self, sliding: bool) -> RopeSpec {
        if self.gemma3 {
            // Local layers: base 10k, unscaled; global layers: rope_theta with `rope_scaling`.
            let factor = match &self.rope_scaling {
                Some(r) if !sliding && r["rope_type"].as_str().unwrap_or("linear") == "linear" => r["factor"].as_f64().unwrap_or(1.0),
                _ => 1.0,
            };
            return RopeSpec {
                theta: if sliding {
                    self.rope_local_base_freq.unwrap_or(10_000.0)
                } else {
                    self.rope_theta.unwrap_or(1_000_000.0)
                },
                proportion: 1.0,
                factor,
            };
        }
        let key = if sliding { "sliding_attention" } else { "full_attention" };
        match self.rope_parameters.as_ref().and_then(|m| m.get(key)) {
            Some(p) => RopeSpec {
                theta: p.rope_theta,
                proportion: if p.rope_type.as_deref() == Some("proportional") {
                    p.partial_rotary_factor.unwrap_or(1.0)
                } else {
                    1.0
                },
                factor: 1.0,
            },
            None => {
                if sliding {
                    RopeSpec {
                        theta: 10_000.0,
                        proportion: 1.0,
                        factor: 1.0,
                    }
                } else {
                    RopeSpec {
                        theta: 1_000_000.0,
                        proportion: 0.25,
                        factor: 1.0,
                    }
                }
            }
        }
    }

    pub fn has_ple(&self) -> bool {
        self.hidden_size_per_layer_input > 0
    }
}

/// Stop tokens: `eos_token_id` from `generation_config.json`, else from `config.json` (root or
/// `text_config`), else Gemma's `<eos>` and `<turn|>`. Callers add the chat format's end-of-turn
/// token on top (`chat::with_turn_end`), since some checkpoints only list the base model's EOS.
pub fn load_eos_ids(dir: &Path) -> Vec<u32> {
    if crate::gguf::is_gguf(dir) {
        return crate::gguf::header(dir).map(|h| h.eos_ids()).unwrap_or_default();
    }
    fn ids(v: &serde_json::Value) -> Option<Vec<u32>> {
        match v {
            serde_json::Value::Number(n) => n.as_u64().map(|x| vec![x as u32]),
            serde_json::Value::Array(a) => Some(a.iter().filter_map(|x| x.as_u64()).map(|x| x as u32).collect()),
            _ => None,
        }
    }
    let read = |name: &str| {
        crate::fsx::read(&dir.join(name))
            .ok()
            .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
    };
    if let Some(found) = read("generation_config.json").and_then(|v| ids(&v["eos_token_id"])) {
        return found;
    }
    if let Some(v) = read("config.json")
        && let Some(found) = ids(&v["eos_token_id"]).or_else(|| ids(&v["text_config"]["eos_token_id"]))
    {
        return found;
    }
    // Mistral 5 (`params.json`, `tekken.json`): `</s>`.
    if crate::mistral5::is_native_dir(dir) {
        return vec![2];
    }
    vec![1, 106]
}

/// `model_type` from the root of config.json (e.g. "gemma4", "qwen3_5").
pub fn model_type(dir: &Path) -> Result<String> {
    if crate::gguf::is_gguf(dir) {
        return Ok(crate::gguf::header(dir)?.model_type()?.to_string());
    }
    // Mistral 5 in Mistral's own layout: `params.json` only.
    if crate::mistral5::is_native_dir(dir) {
        return Ok(crate::mistral5::MODEL_TYPE.to_string());
    }
    let raw: serde_json::Value = serde_json::from_slice(&crate::fsx::read(&dir.join("config.json"))?)?;
    // Unlimited-SVG's `model_type` is DeepSeek-VL2's: by architecture.
    if let Some(mt) = crate::unlimited_svg::arch_model_type(&raw) {
        return Ok(mt.to_string());
    }
    raw.get("model_type")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .or_else(|| {
            raw.get("text_config")
                .and_then(|t| t.get("model_type"))
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
        })
        // LongCat-2.0 and the LongCat-Flash releases have no `model_type`: by architecture.
        .or_else(|| crate::longcat::arch_model_type(&raw).map(str::to_string))
        .context("config.json has no model_type")
}

fn d4() -> usize {
    4
}
fn d128() -> usize {
    128
}
fn d16() -> usize {
    16
}
fn d32() -> usize {
    32
}
fn d_true() -> bool {
    true
}

#[derive(Debug, Clone, Deserialize)]
pub struct QwenRope {
    pub rope_theta: f64,
    #[serde(default)]
    pub partial_rotary_factor: Option<f64>,
    /// M-RoPE (vision-language checkpoints): rotary frequencies per (time, height, width) axis,
    /// interleaved.
    #[serde(default)]
    pub mrope_section: Option<Vec<usize>>,
    /// "llama3" when transformers 5 folds Llama's `rope_scaling` in here.
    #[serde(default)]
    pub rope_type: Option<String>,
    #[serde(flatten)]
    pub llama3: Option<Llama3Rope>,
}

/// Llama 3's RoPE frequency scaling (`rope_type` "llama3"): wavelengths beyond
/// `original_max_position_embeddings / low_freq_factor` are stretched by `factor`, those below
/// `.. / high_freq_factor` kept, and the band between interpolated.
#[derive(Debug, Clone, Copy, Deserialize)]
pub struct Llama3Rope {
    pub factor: f64,
    pub low_freq_factor: f64,
    pub high_freq_factor: f64,
    pub original_max_position_embeddings: f64,
}

impl Llama3Rope {
    /// Applies the scaling to plain RoPE inverse frequencies (transformers'
    /// `_compute_llama3_parameters`).
    pub fn scale(&self, inv_freq: &mut [f32]) {
        let low_wavelen = self.original_max_position_embeddings / self.low_freq_factor;
        let high_wavelen = self.original_max_position_embeddings / self.high_freq_factor;
        for f in inv_freq.iter_mut() {
            let freq = *f as f64;
            let wavelen = 2.0 * std::f64::consts::PI / freq;
            *f = if wavelen < high_wavelen {
                freq
            } else if wavelen > low_wavelen {
                freq / self.factor
            } else {
                let smooth = (self.original_max_position_embeddings / wavelen - self.low_freq_factor)
                    / (self.high_freq_factor - self.low_freq_factor);
                (1.0 - smooth) * freq / self.factor + smooth * freq
            } as f32;
        }
    }
}

/// `rope_scaling` as transformers 4 configs store it (Llama 3.1 / 3.2).
#[derive(Debug, Clone, Deserialize)]
pub struct RopeScaling {
    #[serde(default)]
    pub rope_type: Option<String>,
    /// The older spelling of `rope_type` (configs may carry both).
    #[serde(default, rename = "type")]
    pub kind: Option<String>,
    /// Qwen2-VL / Qwen2.5-VL M-RoPE: frequencies per (time, height, width) axis, in contiguous
    /// sections (not interleaved).
    #[serde(default)]
    pub mrope_section: Option<Vec<usize>>,
    #[serde(flatten)]
    pub llama3: Option<Llama3Rope>,
}

/// Qwen3.5 / Qwen3.8 dense hybrid text config (Gated DeltaNet + gated full attention), or a
/// plain Qwen3 transformer (`model_type` "qwen3": full attention only, ungated, plain RMSNorm).
#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
#[non_exhaustive]
pub struct QwenConfig {
    pub hidden_size: usize,
    /// Dense MLP width (absent in MoE configs).
    #[serde(default)]
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    #[serde(default = "d256")]
    pub head_dim: usize,
    #[serde(default = "d_eps")]
    pub rms_norm_eps: f64,
    pub vocab_size: usize,
    #[serde(default)]
    pub layer_types: Option<Vec<String>>,
    #[serde(default = "d4")]
    pub full_attention_interval: usize,
    #[serde(default = "d4")]
    pub linear_conv_kernel_dim: usize,
    #[serde(default = "d128")]
    pub linear_key_head_dim: usize,
    #[serde(default = "d128")]
    pub linear_value_head_dim: usize,
    #[serde(default = "d16")]
    pub linear_num_key_heads: usize,
    #[serde(default = "d32")]
    pub linear_num_value_heads: usize,
    #[serde(default)]
    pub rope_parameters: Option<QwenRope>,
    #[serde(default)]
    pub partial_rotary_factor: Option<f64>,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default = "d_true")]
    pub attn_output_gate: bool,
    /// Sparse MoE MLPs (Qwen3.5 MoE: routed experts plus a gated shared expert) when set.
    #[serde(default, alias = "num_local_experts")]
    pub num_experts: Option<usize>,
    #[serde(default)]
    pub num_experts_per_tok: usize,
    #[serde(default)]
    pub moe_intermediate_size: usize,
    #[serde(default)]
    pub shared_expert_intermediate_size: usize,
    /// Qwen3 keeps the RoPE base at the top level.
    #[serde(default)]
    pub rope_theta: Option<f64>,
    /// Multi-token-prediction ("NextN") layers stored under `mtp.*` (Qwen3.5: 1).
    #[serde(default)]
    pub mtp_num_hidden_layers: usize,
    /// RMSNorm scales by `1 + weight` (Qwen3.5) rather than `weight` (Qwen3, and GGUF files,
    /// whose norm weights already include the 1).
    #[serde(skip, default = "d_true")]
    pub zero_centered_norm: bool,
    /// Gated DeltaNet value heads in tiled order (GGUF): value head `h` uses key head `h % n_k`
    /// rather than `h / (n_v / n_k)`.
    #[serde(skip)]
    pub v_heads_tiled: bool,
    /// Llama 3 (`model_type` "llama") runs on the same code: full attention without query / key
    /// norms or output gate, plain RMSNorm, RoPE with the llama3 frequency scaling.
    #[serde(default)]
    pub rope_scaling: Option<RopeScaling>,
    /// Attention has per-head RMSNorms on the queries and keys (all but Llama).
    #[serde(skip, default = "d_true")]
    pub qk_norm: bool,
    /// RoPE rotates adjacent pairs `(2i, 2i + 1)` rather than the halves `(i, i + d/2)`: Llama
    /// GGUF files, whose query / key rows llama.cpp permuted to that layout (see `crate::gguf`).
    #[serde(skip)]
    pub rope_interleaved: bool,
    /// Query / key / value projections have biases (Qwen2, Qwen2.5-VL).
    #[serde(skip)]
    pub attention_bias: bool,
    /// The checkpoint has no final norm (ComfyUI's truncated Qwen3-VL text encoders, read for
    /// the residual stream after their last layer): the final-normed states use unit weights.
    #[serde(skip)]
    pub no_final_norm: bool,
    /// No causal mask: every token attends to the whole input (Qwen2 embedders such as
    /// gte-Qwen2 and stella, whose modeling code runs the decoder that way; set by `crate::embed`).
    #[serde(skip)]
    pub bidirectional: bool,
    /// M-RoPE sections interleaved over the frequencies (Qwen3.5 / 3-VL: `i % 3` picks the axis)
    /// rather than contiguous (Qwen2-VL / 2.5-VL: the first `sections[0]` frequencies rotate with
    /// the time, the next `sections[1]` with the height, the rest with the width).
    #[serde(skip, default = "d_true")]
    pub mrope_interleaved: bool,
    /// MiniCPM-o places the image delimiters on the same spatial canvas.
    #[serde(default)]
    pub(crate) mrope_canvas: bool,
    /// Qwen4-Exp (Qwen3.8-Flash-Next, see `crate::qwen4exp`): residual streams (hyper-connections)
    /// in place of the layer norms; 0 for the other models.
    #[serde(default)]
    pub hc_count: usize,
    #[serde(default)]
    pub hc_lowrank: usize,
    /// The activation of the Gated DeltaNet output gate (`sigmoid` for Qwen4-Exp; default SiLU).
    #[serde(default)]
    pub output_gate_type: Option<String>,
    /// QSA indexer of the full-attention layers (Qwen4-Exp): `indexer_budget` tokens in blocks of
    /// `indexer_compress_ratio`.
    #[serde(default)]
    pub indexer_budget: usize,
    #[serde(default)]
    pub indexer_compress_ratio: usize,
    #[serde(default)]
    pub indexer_head_dim: usize,
    #[serde(default)]
    pub indexer_n_heads: usize,
    /// N-gram hash embedding layers (one-based, Qwen4-Exp), injected before those layers.
    #[serde(default)]
    pub ple_layer_ids: Vec<usize>,
    #[serde(default)]
    pub ple_embed_dim: usize,
    #[serde(default)]
    pub ple_conv_kernel_size: usize,
    #[serde(default)]
    pub ngram_size: usize,
    #[serde(default)]
    pub heads_per_ngram: usize,
    #[serde(default)]
    pub eos_token_id: Option<serde_json::Value>,
    /// The n-gram hash constants when the configuration carries them (GGUF metadata; a
    /// safetensors checkpoint stores them as buffers instead).
    #[serde(default)]
    pub ple_layer_multipliers: Option<Vec<u64>>,
    #[serde(default)]
    pub ple_head_offsets: Option<Vec<u64>>,
    #[serde(default)]
    pub ple_head_vocab_sizes: Option<Vec<u64>>,
    /// The image placeholder token (hashed for image positions by the n-gram embedding).
    #[serde(default)]
    pub image_token_id: Option<u32>,
    /// MiniMax M2 (`model_type` "minimax_m2") runs on the same code: full attention whose query
    /// and key norms span all heads (`qk_norm_type` "per_layer"), partial RoPE given as
    /// `rotary_dim`, sigmoid-scored routing (see [`Self::router_sigmoid`]) without a shared expert.
    #[serde(default, rename = "rotary_dim")]
    pub rotary_dims: Option<usize>,
    /// MoE router scoring: "softmax" (Qwen) or "sigmoid" (MiniMax).
    #[serde(default)]
    pub scoring_func: Option<String>,
    /// Factor on the renormalized routing weights of sigmoid routers (1 when absent).
    #[serde(default)]
    pub routed_scaling_factor: Option<f64>,
    /// "per_layer": one RMSNorm over all heads' queries (keys); "per_head" (or absent): per head.
    #[serde(default)]
    pub qk_norm_type: Option<String>,
    /// MiniMax's shared expert width (0: none).
    #[serde(default)]
    pub shared_intermediate_size: usize,
    /// MiniMax M3 (`minimax_m3_vl`): the width of the leading dense layers' MLPs.
    #[serde(default)]
    pub dense_intermediate_size: usize,
    /// MiniMax M3: per-layer MLP kind, "dense" or "sparse" (MoE); from `moe_layer_freq` (0 / 1).
    #[serde(default)]
    pub mlp_layer_types: Option<Vec<String>>,
    #[serde(default)]
    pub moe_layer_freq: Option<Vec<u8>>,
    /// Qwen3 MoE (`qwen3_moe`): the routed weights are renormalized over the chosen experts
    /// (every release sets it; transformers' default is false: the top k's softmax weights over
    /// all the experts as they are). None for the other families (see
    /// [`QwenConfig::routes_renormalized`]).
    #[serde(default)]
    pub norm_topk_prob: Option<bool>,
    /// Qwen3 MoE: every `decoder_sparse_step`-th layer is a MoE, the others (and those of
    /// `mlp_only_layers`) dense MLPs of `intermediate_size`.
    #[serde(default)]
    pub decoder_sparse_step: Option<usize>,
    #[serde(default)]
    pub mlp_only_layers: Option<Vec<usize>>,
    /// "swigluoai" (MiniMax M3: see [`crate::moe::Act::SwigluOai`]); SiLU otherwise.
    #[serde(default)]
    pub hidden_act: Option<String>,
    #[serde(default)]
    pub swiglu_alpha: Option<f64>,
    #[serde(default)]
    pub swiglu_limit: Option<f64>,
    /// MiniMax M3's lightning indexer (block-sparse attention, see `crate::minimax`): as the
    /// release spells it (`sparse_attention_config`) or as transformers saves it (`index_*`).
    #[serde(default)]
    pub sparse_attention_config: Option<MiniMaxSparse>,
    #[serde(default)]
    pub index_n_heads: Option<usize>,
    #[serde(default)]
    pub index_head_dim: Option<usize>,
    #[serde(default)]
    pub index_block_size: Option<usize>,
    #[serde(default)]
    pub index_topk_blocks: Option<usize>,
    #[serde(default)]
    pub index_local_blocks: Option<usize>,
    /// MiniMax M3's RMSNorm scales by `1 + weight` (Gemma style).
    #[serde(default)]
    pub use_gemma_norm: bool,
    /// MiniMax-Text-01 / M1 (`minimax`, `minimax_text_01`, `minimax_m1`): lightning attention
    /// (see `crate::minimax`) on the layers `attn_type_list` marks 0, softmax attention on those
    /// marked 1 (`layer_types` in the `-hf` releases).
    #[serde(default)]
    pub attn_type_list: Option<Vec<u8>>,
    /// MiniMax-01: the residual is the normed input (`postnorm`), and each sublayer's output is
    /// `alpha * residual + beta * sublayer`.
    #[serde(default)]
    pub postnorm: bool,
    /// The residual scales as the `-hf` releases name them, and as the original ones do
    /// (`layernorm_*`); either may be present, or both.
    #[serde(default)]
    pub full_attn_alpha_factor: Option<f64>,
    #[serde(default)]
    pub full_attn_beta_factor: Option<f64>,
    #[serde(default)]
    pub linear_attn_alpha_factor: Option<f64>,
    #[serde(default)]
    pub linear_attn_beta_factor: Option<f64>,
    #[serde(default)]
    pub mlp_alpha_factor: Option<f64>,
    #[serde(default)]
    pub mlp_beta_factor: Option<f64>,
    #[serde(default)]
    pub layernorm_full_attention_alpha: Option<f64>,
    #[serde(default)]
    pub layernorm_full_attention_beta: Option<f64>,
    #[serde(default)]
    pub layernorm_linear_attention_alpha: Option<f64>,
    #[serde(default)]
    pub layernorm_linear_attention_beta: Option<f64>,
    #[serde(default)]
    pub layernorm_mlp_alpha: Option<f64>,
    #[serde(default)]
    pub layernorm_mlp_beta: Option<f64>,
    /// Liquid LFM3 (`model_type` "lfm3", see `crate::lfm3`): conv and attention layers, the
    /// attention ones with a sigmoid gate per head and RoPE parameters per layer type.
    #[serde(skip)]
    pub lfm3: Option<crate::lfm3::Lfm3Config>,
    /// Tokens the output head never offers (LFM3-Omni's placeholders and speech markers in a
    /// text reply, see `crate::lfm3_omni`).
    #[serde(skip)]
    pub suppress_tokens: Vec<u32>,
    /// Set for MiniMax-01 checkpoints: the linear layers are lightning attention.
    #[serde(skip)]
    pub lightning: bool,
    /// IBM Granite (`model_type` "granite"): a Llama-style decoder whose attention scores are
    /// scaled by `attention_multiplier` (not `1 / sqrt(head_dim)`), embeddings by
    /// `embedding_multiplier`, each sublayer's output by `residual_multiplier` before it joins the
    /// residual, and whose logits are divided by `logits_scaling`. Kept for Granite only.
    #[serde(default)]
    pub attention_multiplier: Option<f64>,
    #[serde(default)]
    pub embedding_multiplier: Option<f64>,
    #[serde(default)]
    pub residual_multiplier: Option<f64>,
    #[serde(default)]
    pub logits_scaling: Option<f64>,
    /// The positions a session is made to hold (`max_position_embeddings`, or more where a RoPE
    /// scaling stretches it; a GGUF's `context_length`): the KV caches take no more room than
    /// that (`LayerCache::set_limit`) until a session goes past it. None: not
    /// given.
    #[serde(skip)]
    pub context_length: Option<usize>,
}

/// `sparse_attention_config` of MiniMax M3's release.
#[derive(Debug, Clone, Deserialize)]
pub struct MiniMaxSparse {
    #[serde(default)]
    pub sparse_num_index_heads: Option<usize>,
    #[serde(default)]
    pub sparse_index_dim: Option<usize>,
    #[serde(default)]
    pub sparse_block_size: Option<usize>,
    #[serde(default)]
    pub sparse_topk_blocks: Option<usize>,
    #[serde(default)]
    pub sparse_local_block: Option<usize>,
}

/// MiniMax M3's lightning indexer: `heads` index heads (one per KV head) of `dim`, keys pooled
/// into blocks of `block` positions by their maximum score, the `topk` best blocks plus the `local`
/// ones ending at the query attended.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[non_exhaustive]
pub struct IndexerConfig {
    pub heads: usize,
    pub dim: usize,
    pub block: usize,
    pub topk: usize,
    pub local: usize,
}

impl QwenConfig {
    pub fn load(dir: &Path) -> Result<Self> {
        let gguf = crate::gguf::is_gguf(dir);
        let raw: serde_json::Value = if gguf {
            gguf_config(dir)?
        } else {
            serde_json::from_slice(&crate::fsx::read(&dir.join("config.json"))?)?
        };
        Self::from_json(raw, gguf)
    }

    /// The configuration from the contents of a `config.json` (`gguf`: built from a GGUF header,
    /// whose tensors follow llama.cpp's conventions).
    pub(crate) fn from_json(raw: serde_json::Value, gguf: bool) -> Result<Self> {
        check_sizes(&raw)?;
        let mt = raw.get("model_type").and_then(|v| v.as_str());
        let granite = mt == Some("granite");
        let llama = mt == Some("llama") || granite;
        let minicpm5 = mt.is_some_and(crate::minicpm::is_model_type);
        // Qwen2 / Qwen2.5 and their vision-language models: no query / key norms, biased q / k / v
        // projections, contiguous M-RoPE sections.
        let qwen2 = matches!(mt, Some("qwen2" | "qwen2_vl" | "qwen2_5_vl"));
        let minimax_m3 = matches!(mt, Some("minimax_m3_vl" | "minimax_m3_vl_text"));
        let minimax_01 = matches!(mt, Some("minimax" | "minimax_text_01" | "minimax_m1" | "minimax_vl_01"));
        let minimax_hf = mt == Some("minimax");
        let minimax_m2 = mt == Some("minimax_m2") || minimax_m3;
        // Qwen3 MoE: Qwen3's attention, softmax-routed experts without a shared expert.
        let qwen3_moe = mt == Some("qwen3_moe");
        // Qwen3-VL's text model is a dense Qwen3 (with M-RoPE, plain for text).
        let dense = matches!(mt, Some("qwen3" | "qwen3_vl" | "qwen3_vl_text")) || qwen3_moe || llama || qwen2 || minimax_m2;
        let image_token = raw.get("image_token_id").and_then(|v| v.as_u64());
        let lfm3 = matches!(mt, Some("lfm3" | "lfm3_omni"));
        let suppress_tokens = crate::lfm3_omni::text_suppressed(&raw);
        let mut text = raw.get("text_config").cloned().unwrap_or(raw);
        let has_head_dim = text.get("head_dim").is_some_and(|v| v.is_u64());
        // LFM3's `rope_parameters` are per layer type: read by `crate::lfm3::configure`.
        let lfm3 = lfm3.then(|| text.clone());
        if lfm3.is_some()
            && let Some(o) = text.as_object_mut()
        {
            o.remove("rope_parameters");
        }
        // MiniCPM5 MoE (`crate::minicpm`): DeepSeek-style MoE keys, read before the parse.
        let minicpm5 = if minicpm5 {
            Some(crate::minicpm::Moe::from_json(&text, has_head_dim)?)
        } else {
            None
        };
        let context = context_of(&text);
        let mut cfg: QwenConfig = serde_json::from_value(text).context("parse qwen text config")?;
        cfg.context_length = context;
        check_layer_count(cfg.num_hidden_layers)?;
        check_layer_count(cfg.mtp_num_hidden_layers)?;
        if let Some(m) = &minicpm5 {
            m.configure(&mut cfg);
        }
        if let Some(raw) = &lfm3 {
            crate::lfm3::configure(&mut cfg, raw)?;
            // (Each indexes a row of logits.)
            if let Some(t) = suppress_tokens.iter().find(|&&t| t as usize >= cfg.vocab_size) {
                bail!("config: placeholder token {t} past the vocabulary of {}", cfg.vocab_size);
            }
            cfg.suppress_tokens = suppress_tokens;
        }
        if cfg.image_token_id.is_none() {
            cfg.image_token_id = image_token.map(|v| v as u32);
        }
        if qwen2 {
            cfg.qk_norm = false;
            cfg.attention_bias = true;
            cfg.mrope_interleaved = false;
            if !has_head_dim {
                cfg.head_dim = cfg.hidden_size / cfg.num_attention_heads.max(1);
            }
            if cfg.rope_theta.is_none() && cfg.rope_parameters.is_none() {
                cfg.rope_theta = Some(1_000_000.0);
            }
        }
        if !granite {
            (cfg.attention_multiplier, cfg.embedding_multiplier) = (None, None);
            (cfg.residual_multiplier, cfg.logits_scaling) = (None, None);
        }
        if llama {
            cfg.qk_norm = false;
            if !has_head_dim {
                cfg.head_dim = cfg.hidden_size / cfg.num_attention_heads.max(1);
            }
            if cfg.rope_theta.is_none() && cfg.rope_parameters.is_none() {
                cfg.rope_theta = Some(10_000.0);
            }
        }
        if minimax_m2 {
            // `intermediate_size` is the experts' width; every layer is a MoE.
            if cfg.moe_intermediate_size == 0 {
                cfg.moe_intermediate_size = cfg.intermediate_size;
            }
            cfg.shared_expert_intermediate_size = cfg.shared_intermediate_size;
            if cfg.scoring_func.is_none() {
                cfg.scoring_func = Some("sigmoid".to_string());
            }
            // transformers' MiniMaxM2Attention norms all heads together whatever the key says;
            // M3 norms each head.
            cfg.qk_norm_type = Some(if minimax_m3 { "per_head" } else { "per_layer" }.to_string());
            if cfg.num_experts.is_none() {
                bail!("MiniMax config has no num_local_experts");
            }
        }
        if minimax_m3 {
            if cfg.mlp_layer_types.is_none() {
                cfg.mlp_layer_types = cfg
                    .moe_layer_freq
                    .as_ref()
                    .map(|f| f.iter().map(|&v| if v != 0 { "sparse" } else { "dense" }.to_string()).collect());
            }
            if cfg.mlp_layer_types.as_ref().is_some_and(|m| m.len() != cfg.num_hidden_layers) {
                bail!("mlp_layer_types length mismatch");
            }
            if cfg.hidden_act.is_none() || cfg.swiglu_alpha.is_some() {
                // transformers rewrites "swigluoai" to "silu" on save, keeping alpha / limit.
                cfg.hidden_act = Some("swigluoai".to_string());
            }
        }
        if qwen3_moe {
            // transformers' `Qwen3MoeDecoderLayer`: a layer is sparse unless it is listed in
            // `mlp_only_layers`, when `(layer + 1) % decoder_sparse_step == 0`.
            let step = cfg.decoder_sparse_step.unwrap_or(1);
            if step == 0 {
                bail!("config: decoder_sparse_step 0");
            }
            if cfg.num_experts == Some(0) {
                cfg.num_experts = None;
            }
            if cfg.num_experts.is_some() {
                // transformers' default (no release leaves it out) is false.
                cfg.norm_topk_prob = Some(cfg.norm_topk_prob == Some(true));
                if cfg.moe_intermediate_size == 0 {
                    bail!("config: moe_intermediate_size 0");
                }
                let dense: Vec<usize> = cfg.mlp_only_layers.clone().unwrap_or_default();
                let types: Vec<String> = (0..cfg.num_hidden_layers)
                    .map(|l| {
                        if !dense.contains(&l) && (l + 1) % step == 0 {
                            "sparse"
                        } else {
                            "dense"
                        }
                        .to_string()
                    })
                    .collect();
                if types.iter().any(|t| t == "dense") && cfg.intermediate_size == 0 {
                    bail!("config: dense layers with intermediate_size 0");
                }
                cfg.dense_intermediate_size = cfg.intermediate_size;
                cfg.mlp_layer_types = Some(types);
            }
            // (No shared expert.)
            cfg.shared_expert_intermediate_size = 0;
        } else {
            // The other families renormalize whatever the key says.
            cfg.norm_topk_prob = None;
        }
        if minimax_01 {
            // Lightning attention plus softmax attention every few layers (no query / key norms,
            // partial RoPE of `rotary_dim`), Mixtral-style softmax-routed experts.
            cfg.lightning = true;
            // transformers' `minimax` always takes the residual after the norm.
            if minimax_hf {
                cfg.postnorm = true;
            }
            cfg.qk_norm = false;
            cfg.attn_output_gate = false;
            cfg.zero_centered_norm = false;
            cfg.moe_intermediate_size = cfg.intermediate_size;
            if cfg.num_experts.is_none() {
                bail!("MiniMax-01 config has no num_local_experts");
            }
            if let Some(a) = &cfg.attn_type_list {
                cfg.layer_types = Some(
                    a.iter()
                        .map(|&v| if v == 1 { "full_attention" } else { "linear_attention" }.to_string())
                        .collect(),
                );
            }
            if cfg.layer_types.is_none() {
                bail!("MiniMax-01 config has neither attn_type_list nor layer_types");
            }
        }
        if dense {
            // MiniMax M3: the sparse layers are full attention whose indexer (present in the
            // checkpoint for those layers only) picks the key blocks.
            cfg.layer_types = Some(vec!["full_attention".to_string(); cfg.num_hidden_layers]);
            cfg.attn_output_gate = false;
            cfg.zero_centered_norm = minimax_m3;
        }
        if cfg.layer_types.is_none() {
            let k = cfg.full_attention_interval.max(1);
            cfg.layer_types = Some(
                (0..cfg.num_hidden_layers)
                    .map(|i| if (i + 1) % k == 0 { "full_attention" } else { "linear_attention" }.to_string())
                    .collect(),
            );
        }
        if gguf {
            cfg.zero_centered_norm = false;
            cfg.v_heads_tiled = cfg.linear_num_key_heads != cfg.linear_num_value_heads;
            cfg.rope_interleaved = llama;
        }
        if cfg.layer_types.as_ref().unwrap().len() != cfg.num_hidden_layers {
            bail!("layer_types length mismatch");
        }
        cfg.check()?;
        Ok(cfg)
    }

    /// The values the model divides by or indexes with, checked once parsed.
    fn check(&self) -> Result<()> {
        // (Three axes: time, height, width.)
        if let Some(s) = self.mrope_section()
            && (s.len() < 3 || s.iter().any(|&x| x > 1 << 20))
        {
            bail!("config: bad mrope_section {s:?}");
        }
        if self.is_exp() {
            if self.indexer_budget > 0 && self.indexer_compress_ratio == 0 {
                bail!("config: indexer_compress_ratio 0");
            }
            if !self.ple_layer_ids.is_empty() && (self.ngram_size < 2 || self.heads_per_ngram == 0) {
                bail!(
                    "config: ngram_size {} with {} heads per n-gram",
                    self.ngram_size,
                    self.heads_per_ngram
                );
            }
        }
        Ok(())
    }
    pub fn is_full(&self, l: usize) -> bool {
        matches!(
            self.layer_types.as_ref().unwrap()[l].as_str(),
            "full_attention" | "indexed_attention" | "sliding_attention"
        )
    }
    /// Layer `l` is an LFM3 gated short convolution.
    pub fn is_conv(&self, l: usize) -> bool {
        self.lfm3.is_some() && !self.is_full(l)
    }
    /// The causal window of layer `l`'s attention (LFM3's `sliding_attention` layers).
    pub fn attn_window(&self, l: usize) -> Option<usize> {
        let lf = self.lfm3.as_ref()?;
        (self.layer_types.as_ref().unwrap()[l] == "sliding_attention").then_some(lf.window)
    }
    /// Qwen4-Exp (hyper-connections, n-gram embedding, QSA; see `crate::qwen4exp`).
    pub fn is_exp(&self) -> bool {
        self.hc_count > 0
    }
    /// The Gated DeltaNet output gate is a sigmoid (Qwen4-Exp) rather than SiLU.
    pub fn gdn_sigmoid_gate(&self) -> bool {
        self.output_gate_type.as_deref() == Some("sigmoid")
    }
    /// The primary end-of-sequence id of the text config (the last of a list).
    pub fn eos_id(&self) -> Option<u32> {
        match self.eos_token_id.as_ref()? {
            serde_json::Value::Number(n) => n.as_u64().map(|v| v as u32),
            serde_json::Value::Array(a) => a.last().and_then(|v| v.as_u64()).map(|v| v as u32),
            _ => None,
        }
    }
    /// The factor on the attention scores: `1 / sqrt(head_dim)`, or Granite's multiplier.
    pub fn attn_scale(&self) -> f32 {
        match self.attention_multiplier {
            Some(m) => m as f32,
            None => (self.head_dim as f32).powf(-0.5),
        }
    }
    /// Granite's `(embedding_multiplier, residual_multiplier, 1 / logits_scaling)` when one of
    /// them is not 1 (Granite 3; Granite 4.1 / 4.2 set all three to 1).
    pub fn granite_scales(&self) -> Option<(f32, f32, f32)> {
        let s = (
            self.embedding_multiplier.unwrap_or(1.0) as f32,
            self.residual_multiplier.unwrap_or(1.0) as f32,
            (1.0 / self.logits_scaling.unwrap_or(1.0)) as f32,
        );
        (s != (1.0, 1.0, 1.0)).then_some(s)
    }
    pub fn rope_theta(&self) -> f64 {
        self.rope_parameters
            .as_ref()
            .map(|r| r.rope_theta)
            .or(self.rope_theta)
            .unwrap_or(10_000_000.0)
    }
    /// Llama 3 frequency scaling, from `rope_scaling` or `rope_parameters`.
    pub fn llama3_rope(&self) -> Option<Llama3Rope> {
        let is_llama3 = |t: &Option<String>| t.as_deref() == Some("llama3");
        match (&self.rope_scaling, &self.rope_parameters) {
            (Some(s), _) if is_llama3(&s.rope_type) || is_llama3(&s.kind) => s.llama3,
            (_, Some(p)) if is_llama3(&p.rope_type) => p.llama3,
            _ => None,
        }
    }
    /// The M-RoPE sections (time, height, width frequency counts), if the config has them.
    pub fn mrope_section(&self) -> Option<&[usize]> {
        self.rope_parameters
            .as_ref()
            .and_then(|r| r.mrope_section.as_deref())
            .or_else(|| self.rope_scaling.as_ref().and_then(|r| r.mrope_section.as_deref()))
            .filter(|s| s.len() == 3)
    }
    /// Number of rotated dimensions per head (partial RoPE).
    pub fn rotary_dim(&self) -> usize {
        let f = self
            .rope_parameters
            .as_ref()
            .and_then(|r| r.partial_rotary_factor)
            .or(self.partial_rotary_factor);
        match (f, self.rotary_dims) {
            (Some(f), _) => (self.head_dim as f64 * f) as usize,
            (None, Some(d)) => d,
            (None, None) => self.head_dim,
        }
    }
    /// Query / key norms over all heads at once (MiniMax M2's `qk_norm_type` "per_layer").
    pub fn qk_norm_full(&self) -> bool {
        self.qk_norm_type.as_deref() == Some("per_layer")
    }
    /// MiniMax-01's residual scales of layer `l`: `(alpha, beta)` of its attention, then of its MLP
    /// (`x = alpha * norm(x) + beta * f(norm(x))`); None for pre-norm models.
    pub fn postnorm_scales(&self, l: usize) -> Option<[(f32, f32); 2]> {
        if !self.postnorm {
            return None;
        }
        let f = |v: Option<f64>| v.unwrap_or(1.0) as f32;
        let attn = if self.is_full(l) {
            (
                f(self.full_attn_alpha_factor.or(self.layernorm_full_attention_alpha)),
                f(self.full_attn_beta_factor.or(self.layernorm_full_attention_beta)),
            )
        } else {
            (
                f(self.linear_attn_alpha_factor.or(self.layernorm_linear_attention_alpha)),
                f(self.linear_attn_beta_factor.or(self.layernorm_linear_attention_beta)),
            )
        };
        let mlp = (
            f(self.mlp_alpha_factor.or(self.layernorm_mlp_alpha)),
            f(self.mlp_beta_factor.or(self.layernorm_mlp_beta)),
        );
        Some([attn, mlp])
    }
    /// Layer `l` has a dense MLP rather than a MoE (MiniMax M3's leading layers).
    pub fn is_dense_mlp(&self, l: usize) -> bool {
        self.num_experts.is_none() || self.mlp_layer_types.as_ref().is_some_and(|m| m[l] == "dense")
    }
    /// The MLP activation: SiLU, or MiniMax M3's clamped "swigluoai".
    pub fn mlp_act(&self) -> crate::moe::Act {
        match self.hidden_act.as_deref() {
            Some("swigluoai") => crate::moe::Act::SwigluOai {
                alpha: self.swiglu_alpha.unwrap_or(1.702) as f32,
                limit: self.swiglu_limit.unwrap_or(7.0) as f32,
            },
            _ => crate::moe::Act::Silu,
        }
    }
    /// MiniMax M3's lightning indexer settings (layers with indexer weights use them).
    pub fn indexer(&self) -> Option<IndexerConfig> {
        let s = self.sparse_attention_config.as_ref();
        let pick = |flat: Option<usize>, nested: Option<usize>| flat.or(nested);
        Some(IndexerConfig {
            heads: pick(self.index_n_heads, s.and_then(|s| s.sparse_num_index_heads))?,
            dim: pick(self.index_head_dim, s.and_then(|s| s.sparse_index_dim))?,
            block: pick(self.index_block_size, s.and_then(|s| s.sparse_block_size))?,
            topk: pick(self.index_topk_blocks, s.and_then(|s| s.sparse_topk_blocks))?,
            local: pick(self.index_local_blocks, s.and_then(|s| s.sparse_local_block)).unwrap_or(1),
        })
    }
    /// Sigmoid-scored MoE routing (MiniMax): experts chosen by `sigmoid(logit) + bias`, weighted
    /// by their sigmoid scores renormalized over the chosen ones (times `routed_scaling_factor`).
    pub fn router_sigmoid(&self) -> bool {
        self.scoring_func.as_deref() == Some("sigmoid")
    }
    /// Softmax MoE routing: the chosen experts' weights renormalized to sum to 1 (every family
    /// but Qwen3 MoE with `norm_topk_prob` false or missing, whose top k keep their softmax
    /// weights over all the experts).
    pub fn routes_renormalized(&self) -> bool {
        self.norm_topk_prob != Some(false)
    }
}

fn d_ml4_one() -> f64 {
    1.0
}
fn d_ml4_dense() -> usize {
    1
}

/// YaRN RoPE parameters of Mistral Large 4 (`rope_parameters`).
#[derive(Debug, Clone, Deserialize, Default)]
#[non_exhaustive]
pub struct YarnParams {
    #[serde(default = "d_ml4_theta")]
    pub rope_theta: f64,
    #[serde(default)]
    pub rope_type: Option<String>,
    #[serde(default)]
    pub factor: Option<f64>,
    #[serde(default)]
    pub original_max_position_embeddings: Option<usize>,
    #[serde(default)]
    pub beta_fast: Option<f64>,
    #[serde(default)]
    pub beta_slow: Option<f64>,
    /// The cos / sin magnitude (None: YaRN's `0.1 ln(factor) + 1`, or the mscale ratio).
    #[serde(default)]
    pub attention_factor: Option<f64>,
    #[serde(default)]
    pub mscale: Option<f64>,
    #[serde(default)]
    pub mscale_all_dim: Option<f64>,
    #[serde(default)]
    pub truncate: Option<bool>,
}

fn d_ml4_theta() -> f64 {
    10_000.0
}

/// Mistral Large 4 text model (`mistral_large4_text`, transformers' `MistralLarge4TextConfig`):
/// MLA attention without query LoRA, DSA indexer, no-RoPE and KV-sharing layers, DeepSeek-style
/// MoE. Defaults are transformers'; a GGUF header is mapped onto the same fields
/// (`gguf::Header::config_json`).
#[derive(Debug, Clone, Deserialize)]
#[non_exhaustive]
pub struct Mistral4Config {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub moe_intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub vocab_size: usize,
    #[serde(default = "d_eps5")]
    pub rms_norm_eps: f64,
    pub kv_lora_rank: usize,
    pub qk_rope_head_dim: usize,
    pub qk_nope_head_dim: usize,
    pub v_head_dim: usize,
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    #[serde(default = "d_ml4_dense")]
    pub n_shared_experts: usize,
    #[serde(default = "d_ml4_one")]
    pub routed_scaling_factor: f64,
    #[serde(default = "d_ml4_dense")]
    pub n_group: usize,
    #[serde(default = "d_ml4_dense")]
    pub topk_group: usize,
    #[serde(default = "d_ml4_dense")]
    pub first_k_dense_replace: usize,
    /// "dense" or "sparse" per layer (default: `first_k_dense_replace` dense layers).
    #[serde(default)]
    pub mlp_layer_types: Option<Vec<String>>,
    pub index_topk: usize,
    pub index_head_dim: usize,
    pub index_n_heads: usize,
    /// "full" (runs the indexer) or "shared" (reuses the previous full layer's top-k) per layer.
    #[serde(default)]
    pub indexer_types: Option<Vec<String>>,
    /// 1 = RoPE, 0 = NoPE, per layer (default: every `no_rope_layer_interval`-th layer is NoPE).
    #[serde(default)]
    pub no_rope_layers: Option<Vec<u8>>,
    #[serde(default = "d4")]
    pub no_rope_layer_interval: usize,
    /// The layer whose latent KV cache each layer attends to (default: its own).
    #[serde(default)]
    pub kv_source_layers: Option<Vec<usize>>,
    #[serde(default)]
    pub final_logit_softcapping: Option<f64>,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub rope_parameters: Option<YarnParams>,
    /// Epsilon of the indexer's LayerNorms (transformers hardcodes 1e-6; GGUF stores it).
    #[serde(default = "d_eps")]
    pub indexer_norm_eps: f64,
}

fn d_eps5() -> f64 {
    1e-5
}

impl Mistral4Config {
    /// The text config of a Mistral Large 4 checkpoint folder (`config.json`, root or
    /// `text_config`) or GGUF file, with transformers' derived defaults filled in.
    pub fn load(dir: &Path) -> Result<Self> {
        let raw: serde_json::Value = if crate::gguf::is_gguf(dir) {
            crate::gguf::header(dir)?.config_json()?
        } else {
            serde_json::from_slice(&crate::fsx::read(&dir.join("config.json"))?)?
        };
        check_sizes(&raw)?;
        let text = raw.get("text_config").cloned().unwrap_or(raw);
        let mut c: Mistral4Config = serde_json::from_value(text.clone()).context("parse mistral_large4 text config")?;
        check_layer_count(c.num_hidden_layers)?;
        let n = c.num_hidden_layers;
        if c.no_rope_layers.is_none() {
            let k = c.no_rope_layer_interval.max(1);
            c.no_rope_layers = Some((0..n).map(|i| ((i + 1) % k != 0) as u8).collect());
        }
        if c.kv_source_layers.is_none() {
            c.kv_source_layers = Some((0..n).collect());
        }
        if c.indexer_types.is_none() {
            // `index_topk_pattern` ("FSSF...") or the freq / offset schedule, as transformers.
            c.indexer_types = Some(match text.get("index_topk_pattern").and_then(|v| v.as_str()) {
                Some(p) => p.chars().map(|ch| if ch == 'S' { "shared" } else { "full" }.to_string()).collect(),
                None => {
                    let freq = text.get("index_topk_freq").and_then(|v| v.as_u64()).unwrap_or(1).max(1) as usize;
                    let off = text.get("index_skip_topk_offset").and_then(|v| v.as_u64()).unwrap_or(2) as usize;
                    (0..n)
                        .map(|i| {
                            if (i + 1).saturating_sub(off) % freq == 0 {
                                "full"
                            } else {
                                "shared"
                            }
                            .to_string()
                        })
                        .collect()
                }
            });
        }
        if c.mlp_layer_types.is_none() {
            let d = c.first_k_dense_replace.min(n);
            c.mlp_layer_types = Some((0..n).map(|i| if i < d { "dense" } else { "sparse" }.to_string()).collect());
        }
        let lens = [
            c.no_rope_layers.as_ref().unwrap().len(),
            c.kv_source_layers.as_ref().unwrap().len(),
            c.indexer_types.as_ref().unwrap().len(),
            c.mlp_layer_types.as_ref().unwrap().len(),
        ];
        if lens.iter().any(|&l| l != n) {
            bail!("mistral_large4: per-layer lists of {lens:?} entries for {n} layers");
        }
        for l in 0..n {
            let s = c.kv_source(l);
            if s > l || c.kv_source(s) != s || c.has_rope(s) != c.has_rope(l) {
                bail!("mistral_large4: layer {l} cannot share the KV cache of layer {s}");
            }
        }
        if c.indexer_types.as_ref().unwrap().first().is_some_and(|t| t != "full") {
            bail!("mistral_large4: the first layer must run its own indexer");
        }
        if !c.n_routed_experts.is_multiple_of(c.n_group.max(1)) || c.topk_group > c.n_group || c.num_experts_per_tok > c.n_routed_experts {
            bail!("mistral_large4: bad expert grouping");
        }
        if !c.qk_rope_head_dim.is_multiple_of(2) || c.qk_rope_head_dim > c.index_head_dim {
            bail!("mistral_large4: bad rotary dimension {}", c.qk_rope_head_dim);
        }
        Ok(c)
    }
    pub fn has_rope(&self, l: usize) -> bool {
        self.no_rope_layers.as_ref().unwrap()[l] != 0
    }
    pub fn kv_source(&self, l: usize) -> usize {
        self.kv_source_layers.as_ref().unwrap()[l]
    }
    pub fn full_indexer(&self, l: usize) -> bool {
        self.indexer_types.as_ref().unwrap()[l] == "full"
    }
    pub fn is_moe(&self, l: usize) -> bool {
        self.mlp_layer_types.as_ref().unwrap()[l] == "sparse"
    }
    /// Query / key head size: the non-rotary part plus the rotary part (the same on NoPE layers,
    /// whose non-rotary part takes the whole head).
    pub fn qk_head_dim(&self) -> usize {
        self.qk_nope_head_dim + self.qk_rope_head_dim
    }
    /// The attention scale: `qk_head_dim^-0.5`, times `mscale^2` when YaRN has `mscale_all_dim`
    /// (transformers' `yarn_apply_mscale`).
    pub fn attn_scale(&self) -> f32 {
        let mut s = (self.qk_head_dim() as f64).powf(-0.5);
        if let Some(r) = &self.rope_parameters
            && r.rope_type.as_deref().is_some_and(|t| t != "default")
            && let Some(m) = r.mscale_all_dim.filter(|&m| m != 0.0)
        {
            let f = r.factor.unwrap_or(1.0);
            let ms = if f <= 1.0 { 1.0 } else { 0.1 * m * f.ln() + 1.0 };
            s *= ms * ms;
        }
        s as f32
    }
    /// The rotary inverse frequencies (`qk_rope_head_dim / 2` of them) and the cos / sin
    /// magnitude, as transformers' YaRN (`_compute_yarn_parameters`) or default RoPE computes
    /// them in float32; the learned LeRoPE factors are applied by the model.
    pub fn rope(&self) -> (Vec<f32>, f32) {
        let r = self.rope_parameters.clone().unwrap_or(YarnParams {
            rope_theta: 10_000.0,
            rope_type: Some("yarn".into()),
            factor: Some(2048.0),
            original_max_position_embeddings: Some(512),
            beta_fast: Some(32.0),
            beta_slow: Some(1.0),
            attention_factor: Some(1.0),
            mscale: None,
            mscale_all_dim: None,
            truncate: None,
        });
        r.inv_freq(self.qk_rope_head_dim)
    }
}

fn d_ds4_sqrtsoftplus() -> String {
    "sqrtsoftplus".into()
}
fn d_ds4_hc() -> usize {
    4
}
fn d_ds4_sinkhorn() -> usize {
    20
}
fn d_ds4_window() -> usize {
    128
}
fn d_ds4_ctheta() -> f64 {
    160_000.0
}

/// The `rope_scaling` of a DeepSeek V4 config (YaRN on the compressed layers).
#[derive(Debug, Clone, Deserialize)]
pub struct Ds4RopeScaling {
    #[serde(default, alias = "rope_type")]
    pub r#type: Option<String>,
    #[serde(default)]
    pub factor: Option<f64>,
    #[serde(default)]
    pub original_max_position_embeddings: Option<usize>,
    #[serde(default)]
    pub beta_fast: Option<f64>,
    #[serde(default)]
    pub beta_slow: Option<f64>,
}

fn d_ds41_pad() -> u32 {
    2
}

/// DeepSeek V4 (`deepseek_v4`, DeepSeek-V4-Flash / -Pro) in DeepSeek's own `config.json` keys (a
/// GGUF header is mapped onto the same fields, `gguf::Header::config_json`); see
/// [`crate::deepseek4`]. DeepSeek V4.1 (`deepseek_v41`) is read from the `text_config` of its
/// `config.json` into the same struct, with `v41` set and the fields after it.
#[derive(Debug, Clone, Deserialize)]
#[non_exhaustive]
pub struct DeepSeek4Config {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub q_lora_rank: usize,
    pub o_groups: usize,
    pub o_lora_rank: usize,
    pub vocab_size: usize,
    #[serde(default = "d_eps")]
    pub rms_norm_eps: f64,
    pub n_routed_experts: usize,
    #[serde(default = "d_ml4_dense")]
    pub n_shared_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    #[serde(default = "d_ml4_one")]
    pub routed_scaling_factor: f64,
    /// `sqrtsoftplus`, `sigmoid` or `softmax`.
    #[serde(default = "d_ds4_sqrtsoftplus")]
    pub scoring_func: String,
    #[serde(default = "d_true")]
    pub norm_topk_prob: bool,
    /// Clamp of the experts' SwiGLU inputs (0: none).
    #[serde(default)]
    pub swiglu_limit: f64,
    /// The first layers route by token id (`ffn.gate.tid2eid`).
    #[serde(default)]
    pub num_hash_layers: usize,
    #[serde(default = "d_ds4_window")]
    pub sliding_window: usize,
    /// Per layer: 0 (sliding window only), 4 (compressed sparse attention with the indexer) or
    /// another rate (heavily compressed attention); may list the MTP / DSpark layers after them.
    pub compress_ratios: Vec<usize>,
    #[serde(default = "d_ds4_ctheta")]
    pub compress_rope_theta: f64,
    #[serde(default = "d_ml4_theta")]
    pub rope_theta: f64,
    #[serde(default)]
    pub rope_scaling: Option<Ds4RopeScaling>,
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    #[serde(default = "d_ds4_hc")]
    pub hc_mult: usize,
    #[serde(default = "d_ds4_sinkhorn")]
    pub hc_sinkhorn_iters: usize,
    #[serde(default = "d_eps")]
    pub hc_eps: f64,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    /// DeepSeek V4.1 (set from `model_type`): compressed keys and indexer choices shared between
    /// layers, engram lookups, no hash routing, no `hc_head`.
    #[serde(default)]
    pub v41: bool,
    /// V4.1: the layers that compress their own keys (the layers after one read its keys).
    #[serde(default)]
    pub kv_source_layer_ids: Vec<usize>,
    /// V4.1: the layers that run an indexer (the layers after one reuse its choice).
    #[serde(default)]
    pub index_source_layer_ids: Vec<usize>,
    /// V4.1: the index layer whose scores choose the candidate blocks of the index layers after
    /// it (None or negative: no candidate filtering).
    #[serde(default)]
    pub candidate_source_layer_id: Option<i64>,
    #[serde(default)]
    pub candidate_topk_blocks: usize,
    #[serde(default)]
    pub candidate_block_size: usize,
    /// V4.1 engram: the layers whose input gets an n-gram lookup, the rows of each one's table,
    /// the longest n-gram, the heads per n-gram size and their width.
    #[serde(default)]
    pub engram_layer_ids: Vec<usize>,
    #[serde(default)]
    pub engram_num_embeddings: Vec<usize>,
    #[serde(default)]
    pub engram_max_ngram_size: usize,
    /// Where the search for each head's prime bucket count starts.
    #[serde(default)]
    pub engram_vocab_size: usize,
    #[serde(default)]
    pub engram_n_heads: usize,
    #[serde(default)]
    pub engram_head_dim: usize,
    #[serde(default = "d_ds41_pad")]
    pub engram_pad_token_id: u32,
    /// Hash inputs a GGUF header carries (otherwise read from the checkpoint's `engram.*` tensors,
    /// the bucket counts and offsets also derived from `engram_vocab_size`): per engram layer the
    /// `max_ngram_size` multipliers, the `(max_ngram_size - 1) * n_heads` prime bucket counts and
    /// their offsets in the layer's table; the compressed id of every token.
    #[serde(default)]
    pub engram_multipliers: Option<Vec<Vec<i64>>>,
    #[serde(default)]
    pub engram_primes: Option<Vec<Vec<i64>>>,
    #[serde(default)]
    pub engram_offsets: Option<Vec<Vec<i64>>>,
    #[serde(default)]
    pub engram_token_map: Option<Vec<i32>>,
    /// V4.1: the id every position of an image span carries.
    #[serde(default)]
    pub image_token_id: Option<u32>,
    /// V4.1: the vision tower (`vision_config`), None for a text-only conversion.
    #[serde(default)]
    pub vision_config: Option<Ds41VisionConfig>,
    /// ERNIE 5.5 (`ernie5_5_moe`, set from `model_type`): see [`Ernie5Config`].
    #[serde(default)]
    pub ernie: Option<Ernie5Config>,
}

/// What ERNIE 5.5 (`ernie5_5_moe`, baidu/ERNIE-5.5-Flash-Base) adds to the DeepSeek V4 fields of
/// [`DeepSeek4Config`] (which then describe its HCA layers), from the keys of its `config.json`;
/// see `crate::deepseek4` (`ernie5.rs`).
#[derive(Debug, Clone, Deserialize, Default)]
#[non_exhaustive]
pub struct Ernie5Config {
    /// Per layer, the MTP layers after the model's: an MLA layer with the DSA indexer (a
    /// `compress_ratios` entry of 0 or less; such a layer has ratio 0 in
    /// [`DeepSeek4Config::compress_ratios`]).
    pub mla_layers: Vec<bool>,
    pub mla_heads: usize,
    pub mla_q_lora_rank: usize,
    pub mla_kv_lora_rank: usize,
    pub mla_qk_nope_head_dim: usize,
    pub mla_qk_rope_head_dim: usize,
    pub mla_v_head_dim: usize,
    /// The first layers have a dense MLP of this width in place of the MoE.
    pub first_k_dense_replace: usize,
    pub intermediate_size: usize,
    /// The routed experts run in a space of this width.
    pub moe_latent_size: usize,
    pub situ_beta: f64,
    pub situ_linear_beta: f64,
    /// `num_nextn_predict_layers`: the MTP layers after the model's.
    #[serde(default)]
    pub mtp_layers: usize,
    /// The MultiMax ranges then temperatures (8 values) a GGUF header carries (otherwise the
    /// checkpoint's `model.lm_head.multimax_*` tensors).
    #[serde(default)]
    pub multimax: Option<Vec<f32>>,
}

impl Ernie5Config {
    /// The `config.json` of an `ernie5_5_moe` checkpoint in the keys of [`DeepSeek4Config`].
    fn rewrite(mut raw: serde_json::Value) -> Result<serde_json::Value> {
        let g = |k: &str| raw.get(k).cloned().with_context(|| format!("ernie5_5_moe: config has no {k}"));
        let on = |k: &str| raw.get(k).and_then(|v| v.as_bool()).unwrap_or(false);
        if !on("moe_split_feature_routing") || !on("routed_scaling_factor_learnable") {
            bail!("ernie5_5_moe: only split-feature routing with learned expert scales is supported");
        }
        if raw.get("hidden_act").and_then(|v| v.as_str()) != Some("situ") {
            bail!("ernie5_5_moe: only the situ activation is supported");
        }
        let ratios: Vec<i64> = serde_json::from_value(g("compress_ratios")?).context("ernie5_5_moe: compress_ratios")?;
        let ernie = serde_json::json!({
            "mla_layers": ratios.iter().map(|&r| r <= 0).collect::<Vec<_>>(),
            "mla_heads": g("hybrid_mla_num_attention_heads")?,
            "mla_q_lora_rank": g("hybrid_mla_q_lora_rank")?,
            "mla_kv_lora_rank": g("hybrid_mla_kv_lora_rank")?,
            "mla_qk_nope_head_dim": g("hybrid_mla_qk_nope_head_dim")?,
            "mla_qk_rope_head_dim": g("hybrid_mla_qk_rope_head_dim")?,
            "mla_v_head_dim": g("hybrid_mla_v_head_dim")?,
            "first_k_dense_replace": raw.get("first_k_dense_replace").cloned().unwrap_or(0.into()),
            "intermediate_size": g("intermediate_size")?,
            "moe_latent_size": g("moe_latent_size")?,
            "situ_beta": g("activation_situ_beta")?,
            "situ_linear_beta": raw.get("activation_situ_linear_beta").cloned().unwrap_or(0.into()),
            "mtp_layers": raw.get("num_nextn_predict_layers").cloned().unwrap_or(0.into()),
            "multimax": raw.get("multimax_values").cloned(),
        });
        let o = raw.as_object_mut().context("ernie5_5_moe: config is not an object")?;
        o.insert(
            "compress_ratios".into(),
            ratios.iter().map(|&r| r.max(0)).collect::<Vec<_>>().into(),
        );
        o.insert("ernie".into(), ernie);
        Ok(raw)
    }

    fn check(&self, c: &DeepSeek4Config) -> Result<()> {
        check_layer_count(self.mtp_layers)?;
        let n = c.num_hidden_layers + self.mtp_layers;
        if self.mla_layers.len() < n {
            bail!("ernie5_5_moe: {} compress_ratios for {n} layers", self.mla_layers.len());
        }
        if self.mla_layers[..c.num_hidden_layers]
            .iter()
            .zip(&c.compress_ratios)
            .any(|(m, &r)| !m && r == 4)
        {
            bail!("ernie5_5_moe: compression rate 4 (overlapping windows with an indexer) is not part of this architecture");
        }
        if self.mla_layers[c.num_hidden_layers..n].iter().any(|m| !m) {
            bail!("ernie5_5_moe: an MTP layer with compressed attention is not supported");
        }
        let rd = self.mla_qk_rope_head_dim;
        if rd != c.qk_rope_head_dim || rd > c.index_head_dim || self.mla_heads == 0 || self.situ_beta <= 0.0 {
            bail!("ernie5_5_moe: bad MLA layout");
        }
        if c.num_hash_layers != 0 || c.scoring_func != "sigmoid" || c.v41 {
            bail!("ernie5_5_moe: only sigmoid routing without hash-routed layers is supported");
        }
        Ok(())
    }
}

/// The `vision_config` of DeepSeek V4.1: a ViT with 2D RoPE and SwiGLU MLPs, whose patches the
/// aligner merges `downsample_ratio` x `downsample_ratio`.
#[derive(Debug, Clone, Deserialize, Default)]
#[non_exhaustive]
pub struct Ds41VisionConfig {
    pub num_hidden_layers: usize,
    pub hidden_size: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub patch_size: usize,
    #[serde(default = "d_ml4_theta")]
    pub rope_theta: f64,
    pub downsample_ratio: usize,
    pub max_image_tokens: usize,
    #[serde(default)]
    pub min_pixels: usize,
    #[serde(default)]
    pub max_wh_ratio: Option<usize>,
}

impl DeepSeek4Config {
    /// The config of a DeepSeek V4 checkpoint folder (`config.json`) or GGUF file.
    pub fn load(dir: &Path) -> Result<Self> {
        let raw: serde_json::Value = if crate::gguf::is_gguf(dir) {
            crate::gguf::header(dir)?.config_json()?
        } else {
            serde_json::from_slice(&crate::fsx::read(&dir.join("config.json"))?)?
        };
        Self::from_json(raw)
    }

    pub fn from_json(mut raw: serde_json::Value) -> Result<Self> {
        check_sizes(&raw)?;
        // DeepSeek V4.1: the text model's keys are in `text_config`.
        if raw.get("model_type").and_then(|v| v.as_str()) == Some("deepseek_v41") {
            let mut text = raw.get("text_config").cloned().unwrap_or_else(|| raw.clone());
            let t = text.as_object_mut().context("deepseek_v41: text_config is not an object")?;
            t.insert("v41".into(), true.into());
            for k in ["image_token_id", "vision_config"] {
                if let Some(v) = raw.get(k).filter(|v| !v.is_null()) {
                    t.insert(k.into(), v.clone());
                }
            }
            raw = text;
        }
        if raw.get("model_type").and_then(|v| v.as_str()) == Some("ernie5_5_moe") && raw.get("ernie").is_none() {
            raw = Ernie5Config::rewrite(raw)?;
        }
        let c: DeepSeek4Config = serde_json::from_value(raw).context("parse deepseek_v4 config")?;
        check_layer_count(c.num_hidden_layers)?;
        let n = c.num_hidden_layers;
        if let Some(e) = &c.ernie {
            e.check(&c)?;
        }
        if c.v41 {
            c.check_v41()?;
        }
        if c.compress_ratios.len() < n {
            bail!("deepseek_v4: {} compress_ratios for {n} layers", c.compress_ratios.len());
        }
        if !c.num_attention_heads.is_multiple_of(c.o_groups.max(1)) || c.qk_rope_head_dim > c.head_dim.min(c.index_head_dim) {
            bail!("deepseek_v4: bad head layout");
        }
        if !matches!(c.scoring_func.as_str(), "sqrtsoftplus" | "sigmoid" | "softmax") {
            bail!("deepseek_v4: scoring function {:?} is not supported", c.scoring_func);
        }
        if c.hc_mult == 0 || !c.qk_rope_head_dim.is_multiple_of(2) {
            bail!("deepseek_v4: bad hyper-connection or rotary settings");
        }
        // (Divided by, a clamp's bounds, multiplied by positions.)
        if c.o_groups == 0 || c.swiglu_limit < 0.0 || c.compress_ratios.iter().any(|&r| r > 1 << 16) {
            bail!("deepseek_v4: bad output groups, SwiGLU limit or compression rates");
        }
        if c.num_experts_per_tok == 0 || c.num_experts_per_tok > c.n_routed_experts {
            bail!("deepseek_v4: {} experts per token of {}", c.num_experts_per_tok, c.n_routed_experts);
        }
        Ok(c)
    }

    fn check_v41(&self) -> Result<()> {
        let n = self.num_hidden_layers;
        if self.num_hash_layers != 0 {
            bail!("deepseek_v41: hash-routed layers are not part of this architecture");
        }
        for l in 0..n.min(self.compress_ratios.len()) {
            let r = self.compress_ratios[l];
            if r == 0 {
                continue;
            }
            let (Some(kv), Some(ix)) = (self.kv_source(l), self.index_source(l)) else {
                bail!("deepseek_v41: layer {l} has compressed attention but no key or index source layer before it");
            };
            if self.compress_ratios[kv] != r || self.compress_ratios[ix] != r || ix < kv {
                bail!("deepseek_v41: layer {l} (rate {r}) does not share the rate of its source layers {kv} / {ix}");
            }
        }
        if let Some(cs) = self.candidate_source() {
            if !self.index_source_layer_ids.contains(&cs) || self.candidate_block_size == 0 || self.candidate_topk_blocks == 0 {
                bail!("deepseek_v41: bad candidate block settings");
            }
            // Every later index layer masks with the candidates: same keys.
            for &l in self.index_source_layer_ids.iter().filter(|&&l| l > cs) {
                if self.kv_source(l) != self.kv_source(cs) {
                    bail!("deepseek_v41: index layer {l} does not share the keys of the candidate source layer {cs}");
                }
            }
        }
        let ne = self.engram_layer_ids.len();
        if ne > 0 {
            if self.engram_max_ngram_size < 2 || self.engram_n_heads == 0 || self.engram_head_dim == 0 {
                bail!("deepseek_v41: bad engram settings");
            }
            if self.engram_layer_ids.iter().any(|&l| l >= n) {
                bail!("deepseek_v41: engram layer out of range");
            }
            let Some(cols) = (self.engram_max_ngram_size - 1).checked_mul(self.engram_n_heads) else {
                bail!("deepseek_v41: bad engram settings");
            };
            let ok = |v: &Option<Vec<Vec<i64>>>, w: usize| v.as_ref().is_none_or(|v| v.len() == ne && v.iter().all(|r| r.len() == w));
            if !ok(&self.engram_multipliers, self.engram_max_ngram_size)
                || !ok(&self.engram_primes, cols)
                || !ok(&self.engram_offsets, cols)
            {
                bail!("deepseek_v41: engram hash tables do not match the engram settings");
            }
        }
        Ok(())
    }

    /// V4.1: the layer whose compressed keys layer `l` attends to (the last key source at or
    /// before it).
    pub fn kv_source(&self, l: usize) -> Option<usize> {
        self.kv_source_layer_ids.iter().copied().filter(|&s| s <= l).max()
    }

    /// V4.1: the layer whose indexer chooses the compressed keys of layer `l`.
    pub fn index_source(&self, l: usize) -> Option<usize> {
        self.index_source_layer_ids.iter().copied().filter(|&s| s <= l).max()
    }

    /// V4.1: the candidate source layer, when candidate filtering is on.
    pub fn candidate_source(&self) -> Option<usize> {
        self.candidate_source_layer_id.filter(|&l| l >= 0).map(|l| l as usize)
    }

    /// The compression rate of layer `l` (0: sliding window only).
    pub fn ratio(&self, l: usize) -> usize {
        self.compress_ratios[l]
    }

    /// Rotary inverse frequencies (`qk_rope_head_dim / 2`) of the sliding-window-only layers
    /// (plain RoPE, `rope_theta`) and of the compressed ones (`compress_rope_theta` with YaRN,
    /// without its magnitude scaling), as DeepSeek's `precompute_freqs_cis`.
    pub fn rope_freqs(&self) -> (Vec<f32>, Vec<f32>) {
        let rd = self.qk_rope_head_dim;
        let plain = YarnParams {
            rope_theta: self.rope_theta,
            rope_type: Some("default".into()),
            factor: None,
            original_max_position_embeddings: None,
            beta_fast: None,
            beta_slow: None,
            attention_factor: None,
            mscale: None,
            mscale_all_dim: None,
            truncate: None,
        };
        let main = plain.inv_freq(rd).0;
        let rs = self.rope_scaling.as_ref();
        let yarn =
            rs.is_some_and(|r| r.r#type.as_deref().unwrap_or("yarn") == "yarn" && r.original_max_position_embeddings.unwrap_or(0) > 0);
        let comp = YarnParams {
            rope_theta: self.compress_rope_theta,
            rope_type: Some(if yarn { "yarn" } else { "default" }.into()),
            factor: rs.and_then(|r| r.factor),
            original_max_position_embeddings: rs.and_then(|r| r.original_max_position_embeddings),
            beta_fast: rs.and_then(|r| r.beta_fast),
            beta_slow: rs.and_then(|r| r.beta_slow),
            attention_factor: Some(1.0),
            mscale: None,
            mscale_all_dim: None,
            truncate: None,
        };
        (main, comp.inv_freq(rd).0)
    }
}

impl YarnParams {
    /// The rotary inverse frequencies (`dim / 2` of them) and the cos / sin magnitude, as
    /// transformers' YaRN (`_compute_yarn_parameters`) or default RoPE computes them in float32.
    pub fn inv_freq(&self, dim: usize) -> (Vec<f32>, f32) {
        let r = self;
        let base = r.rope_theta;
        let pos: Vec<f32> = (0..dim / 2).map(|i| (base as f32).powf((2 * i) as f32 / dim as f32)).collect();
        if r.rope_type.as_deref() != Some("yarn") {
            return (pos.iter().map(|p| 1.0 / p).collect(), 1.0);
        }
        let factor = r.factor.unwrap_or(1.0);
        let orig = r.original_max_position_embeddings.unwrap_or(4096) as f64;
        let mscale = |s: f64, m: f64| if s <= 1.0 { 1.0 } else { 0.1 * m * s.ln() + 1.0 };
        let att = r.attention_factor.unwrap_or_else(|| match (r.mscale, r.mscale_all_dim) {
            (Some(a), Some(b)) if a != 0.0 && b != 0.0 => mscale(factor, a) / mscale(factor, b),
            _ => mscale(factor, 1.0),
        });
        let (bf, bs) = (
            r.beta_fast.filter(|&b| b != 0.0).unwrap_or(32.0),
            r.beta_slow.filter(|&b| b != 0.0).unwrap_or(1.0),
        );
        let corr = |rot: f64| (dim as f64 * (orig / (rot * 2.0 * std::f64::consts::PI)).ln()) / (2.0 * base.ln());
        let (mut lo, mut hi) = (corr(bf), corr(bs));
        if r.truncate.unwrap_or(true) {
            (lo, hi) = (lo.floor(), hi.ceil());
        }
        let (lo, mut hi) = (lo.max(0.0) as f32, hi.min(dim as f64 - 1.0) as f32);
        if lo == hi {
            hi += 0.001;
        }
        let inv = (0..dim / 2)
            .map(|i| {
                let ramp = ((i as f32 - lo) / (hi - lo)).clamp(0.0, 1.0);
                let extra = 1.0 - ramp;
                let (e, ip) = (1.0 / pos[i], 1.0 / (factor as f32 * pos[i]));
                ip * (1.0 - extra) + e * extra
            })
            .collect();
        (inv, att as f32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The context a Qwen-family configuration gives: `max_position_embeddings`, or YaRN's
    /// stretch of the original context where that is more (Qwen3 with `rope_scaling` as its card
    /// sets it), Llama 3.1's own (its llama3 scaling stretches 8,192 to less), none.
    #[test]
    fn qwen_context_length() {
        let base = serde_json::json!({
            "model_type": "qwen3", "hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4,
            "num_key_value_heads": 2, "head_dim": 16, "vocab_size": 300,
        });
        let with = |extra: serde_json::Value| {
            let mut c = base.clone();
            c.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            QwenConfig::from_json(c, false).unwrap().context_length
        };
        assert_eq!(with(serde_json::json!({})), None);
        assert_eq!(with(serde_json::json!({"max_position_embeddings": 40960})), Some(40960));
        assert_eq!(
            with(serde_json::json!({"max_position_embeddings": 40960, "rope_scaling":
                {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768}})),
            Some(131_072)
        );
        assert_eq!(
            with(
                serde_json::json!({"model_type": "llama", "max_position_embeddings": 131072, "rope_scaling":
                {"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
                 "original_max_position_embeddings": 8192}})
            ),
            Some(131_072)
        );
        // A text_config's, as Qwen3.5's releases nest it.
        let nested = serde_json::json!({"model_type": "qwen3_5", "text_config": {
            "hidden_size": 64, "num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 2,
            "vocab_size": 300, "max_position_embeddings": 262144}});
        assert_eq!(QwenConfig::from_json(nested, false).unwrap().context_length, Some(262_144));
    }

    /// Gemma 4 26B-A4B as transformers 5.20 saves it: `per_layer_config` for the global layers,
    /// `"vision"` bidirectional attention, a MoE block.
    #[test]
    fn gemma4_moe_config() {
        let dir = crate::testdir::path("cfg-test");
        std::fs::create_dir_all(&dir).unwrap();
        let cfg = serde_json::json!({"model_type": "gemma4", "text_config": {
            "hidden_size": 2816, "intermediate_size": 2112, "num_hidden_layers": 6, "num_attention_heads": 16,
            "num_key_value_heads": 8, "head_dim": 256, "attention_k_eq_v": true,
            "per_layer_config": {"5": {"head_dim": 512, "num_key_value_heads": 2}},
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
            "use_bidirectional_attention": "vision", "enable_moe_block": true, "num_experts": 128, "top_k_experts": 8,
            "moe_intermediate_size": 704, "hidden_size_per_layer_input": 0}});
        std::fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
        let c = TextConfig::load(&dir).unwrap();
        std::fs::remove_dir_all(&dir).ok();
        assert_eq!(
            (c.global_head_dim, c.layer_n_kv(5), c.layer_n_kv(0), c.layer_head_dim(5)),
            (512, 2, 8, 512)
        );
        assert!(c.vision_bidirectional() && !c.bidirectional());
        assert_eq!(c.moe(), Some((128, 8, 704)));
    }
}
