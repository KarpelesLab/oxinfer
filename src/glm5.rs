//! GLM-5.3 text models, as transformers' `Glm5NextTextModel` (`glm5_next`: zai-org/GLM-5.3-Flash,
//! nex-agi/Nex-N2.6; llama.cpp `glm5-next`) and `GlmMoeDsaModel` (`glm_moe_dsa`: zai-org/GLM-5.3;
//! llama.cpp `glm-dsa`). One implementation runs both; what a checkpoint has comes from its config.
//!
//! GLM-5.3-Flash:
//!
//! - Manifold-constrained hyper-connections: the residual stream is `hc_mult` (4) copies; before
//!   the attention and before the MLP a projection of the RMS-scaled copies gives the `pre` /
//!   `post` / `comb` weights (Sinkhorn-normalized `comb`). This is DeepSeek V4's arithmetic and
//!   runs on [`crate::deepseek4`]'s (`hc_pre`, `hc_post`); the final collapse is a plain mean.
//! - KDA linear attention (`layer_types[l] == "linear_attention"`, 34 of 45 layers): `q` / `k` /
//!   `v` projections through a depthwise causal convolution (kernel 4) and SiLU; `q` and `k`
//!   L2-normalized per head; a matrix state per head updated by the delta rule with a decay per
//!   key channel, `exp(lower_bound * sigmoid(exp(A_log) * (f_b f_a x + dt_bias)))`, and a write
//!   strength `sigmoid(b x)`; the read `S^T q` RMS-normed and gated by `sigmoid(g_b g_a x)`.
//!   No softmax, no cache that grows: the state is `heads * head_dim^2` floats.
//! - MLA attention without positions (NoPE) on the other layers: queries through a LoRA (`q_a`,
//!   RMS norm, `q_b`), keys and values expanded per head from a cached latent (`kv_lora_rank`).
//!   `kv_b` is absorbed into the query and the output, so only the latent is cached and scored.
//! - The DSA indexer of those layers scores pools of `index_kpool` (4) consecutive tokens: each
//!   pool's key is a per-channel softmax (gate projection plus a learned position bias) over its
//!   tokens' LayerNorm'd keys; `sum_h w_h relu(q_h . pool)` ranks the complete pools a query
//!   sees, the best `index_topk / index_kpool` are attended token by token, plus the tokens of
//!   the incomplete pool at the query's end. Up to `index_topk` complete-pool tokens every pool
//!   is taken, so short contexts are dense causal attention.
//! - Three dense layers, then MoE: sigmoid router with a selection bias, top 8 of 288 renormalized
//!   and scaled, one shared expert; every SwiGLU clamps its inputs (`swiglu_limit`).
//!
//! GLM-5.3 has no hyper-connections and no KDA: every layer is MLA with a rotary part (the last
//! `qk_rope_head_dim` dims of each query head against one shared rotary key, interleaved pairs),
//! the indexer scores single tokens (its first `qk_rope_head_dim` dims rotated) and "shared"
//! layers reuse the choice of the last "full" one; the SwiGLUs do not clamp.
//!
//! Not here: the vision tower (`model.visual.*`), and the MTP layer (`layers.{n}`, `eh_proj`),
//! which transformers does not run either.
//!
//! Checkpoints: the release's safetensors (FP8 block-quantized matrices with
//! `weight_scale_inv`, one module per expert; what `save_pretrained` writes too) and llama.cpp
//! GGUF files, named onto the same tensors by `gguf_name`.
//!
//! Runtime interventions ([`crate::intervene`]): residual points as DeepSeek V4 on the copies
//! (the mean is read, edits go to every copy) or on the single stream; neurons are the input of
//! `down_proj` of the dense MLP, the shared expert and the routed experts.

use crate::config::DeepSeek4Config;
use crate::deepseek4::{Hc, hc_post, hc_pre};
use crate::intervene::{NeuronHook, Target};
use crate::kernels::*;
use crate::model::{Lin, Quant, Table, linear, linear_multi, load_lin, table_quant};
use crate::moe::{Act, Experts, NeedExperts, route_sigmoid};
use crate::prof::{self, Cat};
use crate::safetensors::ModelFiles;
use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use std::path::Path;
use std::sync::Arc;

#[path = "glm5_split.rs"]
mod split_part;
pub(crate) use split_part::{Part, WeightBytes, weight_bytes, weight_params};

#[path = "glm5_mtp.rs"]
mod mtp;
pub use mtp::MtpRounds;

#[path = "glm5_snap.rs"]
mod snap;

#[path = "glm_loop_lazy.rs"]
mod lazy;
#[path = "glm_loop.rs"]
pub mod looped;
pub use lazy::LazyStats;
pub use looped::LoopConfig;

/// GLM-5.4's indexer rotates its queries and keys (each head's row, rotary part first) with an
/// orthonormal Hadamard transform before the dot products, as the reference does
/// (`normalized_hadamard`: float32 butterflies on pairs `stride` apart, then the scale
/// `width^-1/2`). The scores are the same up to rounding; GLM-5.3's reference (`glm_moe_dsa`)
/// leaves the transform out, and so does oxinfer for it. `v.len()` is a power of two.
fn hadamard(v: &mut [f32]) {
    let w = v.len();
    let mut s = 1;
    while s < w {
        for b in v.chunks_mut(2 * s) {
            let (l, r) = b.split_at_mut(s);
            for (a, c) in l.iter_mut().zip(r) {
                (*a, *c) = (*a + *c, *a - *c);
            }
        }
        s *= 2;
    }
    let k = (w as f64).powf(-0.5) as f32;
    for x in v {
        *x *= k;
    }
}

/// The indexer's LayerNorm epsilon (`nn.LayerNorm(head_dim, eps=1e-6)`).
const INDEX_NORM_EPS: f32 = 1e-6;

/// Whether `model_type` is one of this family's.
pub fn is_model_type(mt: &str) -> bool {
    matches!(mt, "glm5_next" | "glm5_next_text" | "glm_moe_dsa" | "glm_loop" | "glm_loop_text")
}

/// The settings of a GLM-5.3 text model (`text_config` of a `glm5_next` checkpoint, the root of a
/// `glm_moe_dsa` one, or a GGUF header through `gguf_config`).
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Glm5Config {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub vocab_size: usize,
    pub intermediate_size: usize,
    pub moe_intermediate_size: usize,
    pub n_routed_experts: usize,
    pub n_shared_experts: usize,
    pub num_experts_per_tok: usize,
    pub routed_scaling_factor: f64,
    pub kv_lora_rank: usize,
    pub q_lora_rank: usize,
    pub qk_rope_head_dim: usize,
    pub qk_nope_head_dim: usize,
    pub v_head_dim: usize,
    pub index_topk: usize,
    pub index_head_dim: usize,
    pub index_n_heads: usize,
    /// Tokens per indexer pool (1: the indexer scores single tokens).
    pub index_kpool: usize,
    /// Per layer: KDA linear attention (otherwise MLA).
    pub kda: Vec<bool>,
    /// Per layer: MoE (otherwise a dense MLP).
    pub sparse: Vec<bool>,
    /// Per layer: the indexer mode the config gives ("full"); the loader goes by the tensors.
    pub indexer_full: Vec<bool>,
    pub kda_heads: usize,
    pub kda_head_dim: usize,
    pub kda_kernel: usize,
    /// The forget gate's lower bound (None: `-exp(A_log) softplus(g)`).
    pub kda_lower_bound: Option<f64>,
    /// Clamp of every SwiGLU's inputs (0: none).
    pub swiglu_limit: f64,
    /// Residual copies (1: a plain residual stream).
    pub hc_mult: usize,
    pub hc_sinkhorn_iters: usize,
    pub hc_eps: f64,
    pub rms_norm_eps: f64,
    /// The epsilon of the RMS norms of the query LoRA and of the latent (`rms_norm_eps` for
    /// GLM-5.3-Flash; GLM-5.3 leaves them at the module's default).
    pub latent_norm_eps: f64,
    pub rope_theta: f64,
    pub tie_word_embeddings: bool,
    /// GLM-5.4's loop (None: every layer runs once).
    pub looped: Option<LoopConfig>,
    /// MTP layers stored after the decoder's (`num_nextn_predict_layers`).
    pub mtp_layers: usize,
    /// GLM-5.4's MRoPE sections: how many rotary pairs take the temporal, height and width
    /// position (interleaved, see `mrope_axes`); None: one position.
    pub mrope_section: Option<[usize; 3]>,
}

impl Glm5Config {
    /// The config of a checkpoint folder (`config.json`) or GGUF file.
    pub fn load(dir: &Path) -> Result<Self> {
        let raw: Value = if crate::gguf::is_gguf(dir) {
            crate::gguf::header(dir)?.config_json()?
        } else {
            serde_json::from_slice(&crate::fsx::read(&dir.join("config.json"))?)?
        };
        Self::from_json(&raw)
    }

    pub fn from_json(raw: &Value) -> Result<Self> {
        crate::config::check_sizes(raw)?;
        let t = raw.get("text_config").filter(|v| v.is_object()).unwrap_or(raw);
        let mt = t
            .get("model_type")
            .or_else(|| raw.get("model_type"))
            .and_then(Value::as_str)
            .unwrap_or("");
        let looped = matches!(mt, "glm_loop" | "glm_loop_text");
        let flash = match mt {
            "glm5_next" | "glm5_next_text" => true,
            "glm_moe_dsa" | "glm_loop" | "glm_loop_text" => false,
            other => bail!("model_type {other:?} is not a GLM-5.3 model"),
        };
        let need = |k: &str| -> Result<usize> {
            t.get(k)
                .and_then(Value::as_u64)
                .map(|v| v as usize)
                .with_context(|| format!("GLM-5.3 config has no {k}"))
        };
        let opt = |k: &str, d: usize| t.get(k).and_then(Value::as_u64).map_or(d, |v| v as usize);
        let optf = |k: &str, d: f64| t.get(k).and_then(Value::as_f64).unwrap_or(d);
        let strs = |k: &str| -> Option<Vec<String>> {
            t.get(k)?
                .as_array()
                .map(|a| a.iter().map(|v| v.as_str().unwrap_or("").to_string()).collect())
        };
        let n = need("num_hidden_layers")?;
        let kda: Vec<bool> = match strs("layer_types") {
            Some(v) => v.iter().map(|s| s == "linear_attention").collect(),
            None => (0..n).map(|i| flash && i % 4 != 3).collect(),
        };
        let sparse: Vec<bool> = match strs("mlp_layer_types") {
            Some(v) => v.iter().map(|s| s == "sparse").collect(),
            None => {
                let d = opt("first_k_dense_replace", 3).min(n);
                (0..n).map(|i| i >= d).collect()
            }
        };
        let indexer_full: Vec<bool> = match strs("indexer_types") {
            Some(v) => v.iter().map(|s| s != "shared").collect(),
            // GLM-5.4's default: the first three, then every fourth from layer 2.
            None if looped => (0..n).map(|i| i < 3 || i % 4 == 2).collect(),
            None => match t.get("index_topk_pattern").and_then(Value::as_str) {
                Some(p) => p.chars().map(|c| c != 'S').collect(),
                None => {
                    let freq = opt("index_topk_freq", 1).max(1);
                    let off = opt("index_skip_topk_offset", 2);
                    (0..n).map(|i| (i + 1).saturating_sub(off).is_multiple_of(freq)).collect()
                }
            },
        };
        if kda.len() < n || sparse.len() < n || indexer_full.len() < n {
            bail!("GLM-5.3 config: the per-layer lists are shorter than num_hidden_layers ({n})");
        }
        let la = t.get("linear_attn_config").filter(|v| v.is_object());
        let lin = |k: &str, flat: &str, d: usize| {
            la.and_then(|v| v.get(k))
                .or_else(|| t.get(flat))
                .and_then(Value::as_u64)
                .map_or(d, |v| v as usize)
        };
        let nh = need("num_attention_heads")?;
        // `safe_gate` (the default) gives -5 when no bound is set.
        let lower = match la.and_then(|v| v.get("gate_lower_bound")).or_else(|| t.get("linear_lower_bound")) {
            Some(Value::Null) | None => Some(-5.0),
            Some(v) => v.as_f64(),
        };
        let c = Glm5Config {
            hidden_size: need("hidden_size")?,
            num_hidden_layers: n,
            num_attention_heads: nh,
            vocab_size: need("vocab_size")?,
            intermediate_size: need("intermediate_size")?,
            moe_intermediate_size: opt("moe_intermediate_size", 2048),
            n_routed_experts: opt("n_routed_experts", opt("num_experts", 0)),
            n_shared_experts: opt("n_shared_experts", 1),
            num_experts_per_tok: opt("num_experts_per_tok", 8),
            routed_scaling_factor: optf("routed_scaling_factor", 2.5),
            kv_lora_rank: need("kv_lora_rank")?,
            q_lora_rank: need("q_lora_rank")?,
            qk_rope_head_dim: opt("qk_rope_head_dim", if flash { 0 } else { 64 }),
            qk_nope_head_dim: need("qk_nope_head_dim")?,
            v_head_dim: need("v_head_dim")?,
            index_topk: opt("index_topk", 2048),
            index_head_dim: opt("index_head_dim", 128),
            index_n_heads: opt("index_n_heads", 32),
            index_kpool: if flash { opt("index_kpool", 16) } else { 1 },
            kda,
            sparse,
            indexer_full,
            kda_heads: lin("num_heads", "linear_num_heads", nh),
            kda_head_dim: lin("head_dim", "linear_head_dim", 128),
            kda_kernel: lin("short_conv_kernel_size", "linear_conv_kernel_dim", 4),
            kda_lower_bound: lower,
            swiglu_limit: optf("swiglu_limit", if flash { 10.0 } else { 0.0 }),
            hc_mult: if flash { opt("hc_mult", 4) } else { 1 },
            hc_sinkhorn_iters: opt("hc_sinkhorn_iters", 20),
            hc_eps: optf("hc_eps", 1e-6),
            rms_norm_eps: optf("rms_norm_eps", 1e-5),
            // (GLM-5.4's attention builds those norms with the config's epsilon.)
            latent_norm_eps: if flash || looped { optf("rms_norm_eps", 1e-5) } else { 1e-6 },
            rope_theta: t
                .get("rope_parameters")
                .and_then(|r| r.get("rope_theta"))
                .or_else(|| t.get("rope_theta"))
                .and_then(Value::as_f64)
                .unwrap_or(10000.0),
            tie_word_embeddings: t.get("tie_word_embeddings").and_then(Value::as_bool).unwrap_or(false),
            looped: if looped { Some(LoopConfig::from_json(t, raw, n)?) } else { None },
            mtp_layers: opt("num_nextn_predict_layers", 0),
            mrope_section: match t.get("rope_parameters").and_then(|r| r.get("mrope_section")) {
                Some(Value::Array(a)) if looped => {
                    let v: Vec<usize> = a.iter().filter_map(Value::as_u64).map(|x| x as usize).collect();
                    match v[..] {
                        [a, b, c] if a > 0 && b > 0 && c > 0 => Some([a, b, c]),
                        _ => bail!("GLM-5.4: mrope_section must be three positive sections"),
                    }
                }
                _ if looped => Some([8, 12, 12]),
                _ => None,
            },
        };
        if let Some(s) = c.mrope_section
            && 2 * s.iter().sum::<usize>() != c.qk_rope_head_dim
        {
            bail!(
                "GLM-5.4: mrope_section {s:?} does not cover qk_rope_head_dim ({})",
                c.qk_rope_head_dim
            );
        }
        if looped && t.get("rope_interleave").and_then(Value::as_bool) == Some(false) {
            bail!("GLM-5.4: rope_interleave = false is not supported");
        }
        if c.sparse.iter().take(n).any(|&s| s) && c.n_routed_experts == 0 {
            bail!("GLM-5.3 config has no n_routed_experts");
        }
        if opt("n_group", 1) != 1 || opt("topk_group", 1) != 1 {
            bail!("GLM-5.3: expert groups are not supported");
        }
        if t.get("norm_topk_prob").and_then(Value::as_bool) == Some(false) {
            bail!("GLM-5.3: norm_topk_prob = false is not supported");
        }
        if matches!(t.get("scoring_func").and_then(Value::as_str), Some(s) if s != "sigmoid") {
            bail!("GLM-5.3: only the sigmoid router is supported");
        }
        if t.get("index_kpool_always_select_tail").and_then(Value::as_bool) == Some(false) && c.index_kpool > 1 {
            bail!("GLM-5.3: index_kpool_always_select_tail = false is not supported");
        }
        if c.index_kpool == 0 || !c.index_topk.is_multiple_of(c.index_kpool) {
            bail!(
                "GLM-5.3: index_topk ({}) must be a multiple of index_kpool ({})",
                c.index_topk,
                c.index_kpool
            );
        }
        if !c.qk_rope_head_dim.is_multiple_of(2) || c.qk_rope_head_dim > c.index_head_dim || c.hc_mult == 0 || c.kda_kernel == 0 {
            bail!("GLM-5.3: bad rotary, hyper-connection or convolution settings");
        }
        if let Some(r) = t.get("rope_parameters").and_then(|r| r.get("rope_type")).and_then(Value::as_str)
            && r != "default"
        {
            bail!("GLM-5.3: rope_type {r:?} is not supported");
        }
        Ok(c)
    }

    fn qk_head_dim(&self) -> usize {
        self.qk_nope_head_dim + self.qk_rope_head_dim
    }

    /// The layers run, in order: `(layer, cycle)` per slot (each layer once without a loop).
    pub fn schedule(&self) -> Vec<(usize, usize)> {
        match &self.looped {
            Some(lp) => lp.schedule(),
            None => (0..self.num_hidden_layers).map(|l| (l, 0)).collect(),
        }
    }

    /// The layers run per token (GLM-5.4: its looped region once per cycle).
    pub fn slots(&self) -> usize {
        self.looped.as_ref().map_or(self.num_hidden_layers, LoopConfig::slots)
    }

    /// The settings [`crate::deepseek4`]'s hyper-connection arithmetic reads, as the config type
    /// it takes (the other fields are placeholders it does not look at).
    fn mhc(&self) -> Result<DeepSeek4Config> {
        DeepSeek4Config::from_json(json!({
            "hidden_size": self.hidden_size,
            "rms_norm_eps": self.rms_norm_eps,
            "hc_mult": self.hc_mult,
            "hc_sinkhorn_iters": self.hc_sinkhorn_iters,
            "hc_eps": self.hc_eps,
            "num_hidden_layers": 0, "num_attention_heads": 1, "head_dim": 2, "qk_rope_head_dim": 0,
            "q_lora_rank": 1, "o_groups": 1, "o_lora_rank": 1, "vocab_size": 1, "n_routed_experts": 1,
            "num_experts_per_tok": 1, "moe_intermediate_size": 1, "compress_ratios": [],
            "index_n_heads": 1, "index_head_dim": 2, "index_topk": 1,
        }))
        .context("GLM-5.3 hyper-connection settings")
    }
}

/// The Hugging Face config (the keys [`Glm5Config::from_json`] reads) of a llama.cpp `glm5-next`
/// or `glm-dsa` header.
pub(crate) fn gguf_config(h: &crate::gguf::Header) -> Result<Value> {
    let arch = h.arch();
    let flash = arch == "glm5-next";
    let get = |k: &str| h.get(&format!("{arch}.{k}"));
    let need = |k: &str| -> Result<u64> {
        get(k)
            .and_then(crate::gguf::Value::as_u64)
            .with_context(|| format!("GGUF metadata has no {arch}.{k}"))
    };
    let opt = |k: &str| get(k).and_then(crate::gguf::Value::as_u64);
    let optf = |k: &str| get(k).and_then(crate::gguf::Value::as_f64);
    let flag = |v: &crate::gguf::Value| match v {
        crate::gguf::Value::Bool(b) => Some(*b),
        _ => None,
    };
    let n = h.n_layers();
    if matches!(opt("expert_gating_func"), Some(g) if g != 2) {
        bail!("GGUF {arch}: only the sigmoid expert gating function is supported");
    }
    // Per layer: an array (one entry per block, MTP blocks after the model's) or one value.
    let per_layer = |k: &str| -> Option<Vec<crate::gguf::Value>> {
        match get(k)? {
            crate::gguf::Value::Array(a) if a.len() >= n => Some(a[..n].to_vec()),
            crate::gguf::Value::Array(_) => None,
            v => Some(vec![v.clone(); n]),
        }
    };
    let lat = need("attention.kv_lora_rank")?;
    let dr = opt("rope.dimension_count").unwrap_or(0);
    let qk = need("attention.key_length_mla")?;
    let dense = opt("leading_dense_block_count").unwrap_or(3) as usize;
    let mut j = json!({
        "model_type": if flash { "glm5_next_text" } else { "glm_moe_dsa" },
        "hidden_size": need("embedding_length")?,
        "num_hidden_layers": n,
        "num_attention_heads": need("attention.head_count")?,
        "vocab_size": opt("vocab_size")
            .or_else(|| h.get("tokenizer.ggml.tokens").and_then(crate::gguf::Value::as_array).map(|a| a.len() as u64))
            .context("GGUF has no vocabulary size")?,
        "intermediate_size": need("feed_forward_length")?,
        "moe_intermediate_size": need("expert_feed_forward_length")?,
        "n_routed_experts": need("expert_count")?,
        "n_shared_experts": opt("expert_shared_count").unwrap_or(1),
        "num_experts_per_tok": need("expert_used_count")?,
        "routed_scaling_factor": optf("expert_weights_scale").unwrap_or(1.0),
        "norm_topk_prob": get("expert_weights_norm").and_then(flag).unwrap_or(true),
        "kv_lora_rank": lat,
        "q_lora_rank": need("attention.q_lora_rank")?,
        "qk_rope_head_dim": dr,
        "qk_nope_head_dim": qk.checked_sub(dr).context("GGUF: key_length_mla below the rotary size")?,
        "v_head_dim": need("attention.value_length_mla")?,
        "index_topk": need("attention.indexer.top_k")?,
        "index_head_dim": need("attention.indexer.key_length")?,
        "index_n_heads": need("attention.indexer.head_count")?,
        "mlp_layer_types": (0..n).map(|i| if i < dense { "dense" } else { "sparse" }).collect::<Vec<_>>(),
        "rms_norm_eps": optf("attention.layer_norm_rms_epsilon").unwrap_or(1e-5),
        "rope_theta": optf("rope.freq_base").unwrap_or(10000.0),
        "tie_word_embeddings": false,
    });
    let o = j.as_object_mut().unwrap();
    if let Some(v) = per_layer("attention.indexer.types") {
        let types: Vec<&str> = v.iter().map(|x| if flag(x).unwrap_or(true) { "full" } else { "shared" }).collect();
        o.insert("indexer_types".into(), json!(types));
    } else if !flash {
        // GLM-5.3's schedule (the header does not carry it; the loader goes by the tensors).
        o.insert("index_topk_freq".into(), json!(4));
        o.insert("index_skip_topk_offset".into(), json!(3));
    }
    if flash {
        // A KDA layer has no key-value heads.
        let kv = per_layer("attention.head_count_kv").context("GGUF glm5-next has no per-layer attention.head_count_kv")?;
        let types: Vec<&str> = kv
            .iter()
            .map(|x| {
                if x.as_u64() == Some(0) {
                    "linear_attention"
                } else {
                    "indexed_attention"
                }
            })
            .collect();
        o.insert("layer_types".into(), json!(types));
        o.insert("index_kpool".into(), json!(opt("attention.indexer.kpool").unwrap_or(1)));
        o.insert(
            "index_kpool_always_select_tail".into(),
            json!(get("attention.indexer.kpool_select_tail").and_then(flag).unwrap_or(true)),
        );
        o.insert("linear_head_dim".into(), json!(need("kda.head_dim")?));
        o.insert("linear_conv_kernel_dim".into(), json!(need("ssm.conv_kernel")?));
        o.insert("linear_lower_bound".into(), json!(optf("kda.gate_lower_bound")));
        o.insert("hc_mult".into(), json!(need("hyper_connection.count")?));
        o.insert(
            "hc_sinkhorn_iters".into(),
            json!(opt("hyper_connection.sinkhorn_iterations").unwrap_or(20)),
        );
        o.insert("hc_eps".into(), json!(optf("hyper_connection.epsilon").unwrap_or(1e-6)));
        let first = |k: &str| match get(k) {
            Some(crate::gguf::Value::Array(a)) => a.first().and_then(crate::gguf::Value::as_f64),
            Some(v) => v.as_f64(),
            None => None,
        };
        o.insert("swiglu_limit".into(), json!(first("swiglu_clamp_exp").unwrap_or(0.0)));
    }
    Ok(j)
}

/// The release's name and PyTorch-order shape of a llama.cpp `glm5-next` / `glm-dsa` tensor
/// (`ne`: ggml's shape); None for tensors not read (the MTP block among them).
pub(crate) fn gguf_name(name: &str, ne: &[usize], n_layers: usize) -> Option<(String, Vec<usize>)> {
    let shape: Vec<usize> = ne.iter().rev().copied().collect();
    let top = match name {
        "token_embd.weight" => Some("model.embed_tokens.weight"),
        "output.weight" => Some("lm_head.weight"),
        "output_norm.weight" => Some("model.norm.weight"),
        _ => None,
    };
    if let Some(t) = top {
        return Some((t.to_string(), shape));
    }
    let rest = name.strip_prefix("blk.")?;
    let (l, rest) = rest.split_once('.')?;
    let l: usize = l.parse().ok()?;
    if l >= n_layers {
        return None;
    }
    let n = match rest {
        "attn_norm.weight" => "input_layernorm.weight",
        "ffn_norm.weight" => "post_attention_layernorm.weight",
        "hc_attn_fn.weight" => "hc_attn_fn",
        "hc_attn_base.weight" => "hc_attn_base",
        "hc_attn_scale.weight" => "hc_attn_scale",
        "hc_ffn_fn.weight" => "hc_ffn_fn",
        "hc_ffn_base.weight" => "hc_ffn_base",
        "hc_ffn_scale.weight" => "hc_ffn_scale",
        "attn_q.weight" => "self_attn.q_proj.weight",
        "attn_k.weight" => "self_attn.k_proj.weight",
        "attn_v.weight" => "self_attn.v_proj.weight",
        "attn_output.weight" => "self_attn.o_proj.weight",
        // llama.cpp stores `-exp(A_log)` (as for Qwen3.5).
        "ssm_a" => "self_attn.ssm_a",
        "ssm_dt.bias" => "self_attn.dt_bias",
        "ssm_beta.weight" => "self_attn.b_proj.weight",
        "ssm_f_a.weight" => "self_attn.f_a_proj.weight",
        "ssm_f_b.weight" => "self_attn.f_b_proj.weight",
        "ssm_g_a.weight" => "self_attn.g_a_proj.weight",
        "ssm_g_b.weight" => "self_attn.g_b_proj.weight",
        "ssm_norm.weight" => "self_attn.o_norm.weight",
        "ssm_conv1d_q.weight" => "self_attn.q_conv1d.weight",
        "ssm_conv1d_k.weight" => "self_attn.k_conv1d.weight",
        "ssm_conv1d_v.weight" => "self_attn.v_conv1d.weight",
        "attn_q_a.weight" => "self_attn.q_a_proj.weight",
        "attn_q_a_norm.weight" => "self_attn.q_a_layernorm.weight",
        "attn_q_b.weight" => "self_attn.q_b_proj.weight",
        "attn_kv_a_mqa.weight" => "self_attn.kv_a_proj_with_mqa.weight",
        "attn_kv_a_norm.weight" => "self_attn.kv_a_layernorm.weight",
        // `kv_b` split per head: `[heads, latent, nope]` (the key rows transposed) and
        // `[heads, value, latent]`.
        "attn_k_b.weight" => "self_attn.k_b",
        "attn_v_b.weight" => "self_attn.v_b",
        "indexer.attn_k.weight" => "self_attn.indexer.wk.weight",
        "indexer.attn_q_b.weight" => "self_attn.indexer.wq_b.weight",
        "indexer.k_norm.weight" => "self_attn.indexer.k_norm.weight",
        "indexer.k_norm.bias" => "self_attn.indexer.k_norm.bias",
        "indexer.proj.weight" => "self_attn.indexer.weights_proj.weight",
        "indexer_compressor_ape.weight" => "self_attn.indexer.index_kpool_compress_ape",
        "indexer_compressor_gate.weight" => "self_attn.indexer.index_kpool_compress_gate",
        "ffn_gate.weight" => "mlp.gate_proj.weight",
        "ffn_up.weight" => "mlp.up_proj.weight",
        "ffn_down.weight" => "mlp.down_proj.weight",
        "ffn_gate_inp.weight" => "mlp.gate.weight",
        "exp_probs_b.bias" => "mlp.gate.e_score_correction_bias",
        "ffn_gate_exps.weight" => "mlp.experts.gate_proj",
        "ffn_up_exps.weight" => "mlp.experts.up_proj",
        "ffn_down_exps.weight" => "mlp.experts.down_proj",
        "ffn_gate_shexp.weight" => "mlp.shared_experts.gate_proj.weight",
        "ffn_up_shexp.weight" => "mlp.shared_experts.up_proj.weight",
        "ffn_down_shexp.weight" => "mlp.shared_experts.down_proj.weight",
        _ => return None,
    };
    Some((format!("model.layers.{l}.{n}"), shape))
}

/// Weight streaming for a checkpoint that does not fit in memory (as Mistral Large 4).
pub fn default_stream() -> crate::stream::StreamOptions {
    crate::mistral4::default_stream()
}

/// Whether a checkpoint of `bytes` is too big to hold in memory (over 60% of RAM).
pub fn too_big(bytes: u64) -> bool {
    crate::mistral4::too_big(bytes)
}

struct Mlp<'a> {
    gate: Lin<'a>,
    up: Lin<'a>,
    down: Lin<'a>,
    inter: usize,
}

struct Moe<'a> {
    router: Vec<f32>, // [n_exp, H]
    bias: Vec<f32>,   // [n_exp]
    experts: Experts<'a>,
    shared: Mlp<'a>,
    /// Experts repacked when routed to (their pool and group; see `glm_loop_lazy.rs`): after
    /// `experts`, which are views of the pool's memory and drop first.
    lazy: Option<(Arc<lazy::LazyPool<'a>>, usize)>,
}

enum Ffn<'a> {
    Dense(Mlp<'a>),
    Moe(Moe<'a>),
}

/// The k-pool compressor of a GLM-5.3-Flash indexer.
struct Pool<'a> {
    gate: Lin<'a>, // [D, H]
    ape: Vec<f32>, // [kpool, D]
}

struct Indexer<'a> {
    wq: Lin<'a>,                  // [n_heads * D, q_lora]
    wk: Lin<'a>,                  // [D, H]
    k_norm: (Vec<f32>, Vec<f32>), // LayerNorm [D]
    proj: Lin<'a>,                // [n_heads, H]
    pool: Option<Pool<'a>>,
}

struct Mla<'a> {
    q_a: Lin<'a>, // [q_lora, H]
    q_norm: Vec<f32>,
    q_b: Lin<'a>,  // [nh * (dn + dr), q_lora]
    kv_a: Lin<'a>, // [lat + dr, H]
    kv_norm: Vec<f32>,
    /// Per head: `k_b[h]` `[lat, dn]` maps a non-rotary query onto the latent (the transpose of
    /// `kv_b_proj`'s key rows), `v_b[h]` `[v, lat]` the attended latent onto the value.
    k_b: Vec<Lin<'a>>,
    v_b: Vec<Lin<'a>>,
    o: Lin<'a>, // [H, nh * v]
    indexer: Option<Indexer<'a>>,
}

struct Kda<'a> {
    q: Lin<'a>, // [nh * d, H]
    k: Lin<'a>,
    v: Lin<'a>,
    /// The depthwise kernels of the `q | k | v` channels, `[kernel][3 * nh * d]`.
    conv: Vec<f32>,
    f_a: Lin<'a>, // [d, H]
    f_b: Lin<'a>, // [nh * d, d]
    dt_bias: Vec<f32>,
    /// `exp(A_log)` per head.
    rate: Vec<f32>,
    b: Lin<'a>,   // [nh, H]
    g_a: Lin<'a>, // [d, H]
    g_b: Lin<'a>, // [nh * d, d]
    o_norm: Vec<f32>,
    o: Lin<'a>, // [H, nh * d]
}

// One per layer, built once.
#[allow(clippy::large_enum_variant)]
enum Attn<'a> {
    Kda(Kda<'a>),
    Mla(Mla<'a>),
}

struct Layer<'a> {
    ln_in: Vec<f32>,
    ln_post: Vec<f32>,
    /// The mixers before the attention and before the MLP (GLM-5.3-Flash).
    hc: Option<(Hc, Hc)>,
    attn: Attn<'a>,
    ffn: Ffn<'a>,
}

/// The decoding state of one layer.
#[derive(Clone)]
enum LayerState {
    /// The last `kernel - 1` rows of `q | k | v` before the convolution, and each head's
    /// `[d, d]` state (key rows, value columns).
    Kda {
        conv: Vec<f32>,
        s: Vec<f32>,
    },
    Mla(MlaState),
}

#[derive(Clone, Default)]
struct MlaState {
    /// Per position: the normed latent `[lat]` and the rotated rotary key `[dr]`.
    lat: Vec<f32>,
    rot: Vec<f32>,
    /// What the indexer scores: one key `[D]` per token, or per complete pool.
    keys: Vec<f32>,
    /// The keys and gate logits `[D]` of the tokens of the incomplete pool.
    pend_k: Vec<f32>,
    pend_g: Vec<f32>,
}

/// What a session needs, beside the caches it has, to go back to a position: the recurrent
/// layers' states and the indexers' incomplete pools as they were there.
struct Checkpoint {
    pos: usize,
    layers: Vec<LayerCheckpoint>,
}

enum LayerCheckpoint {
    Kda {
        conv: Vec<f32>,
        s: Vec<f32>,
    },
    /// The incomplete pool, and how long the indexer's keys were.
    Mla {
        pend_k: Vec<f32>,
        pend_g: Vec<f32>,
        keys: usize,
    },
}

#[derive(Clone)]
pub struct Glm5Session {
    /// The states of the layers the model holds (all of them, or one side's of a split model).
    layers: Vec<LayerState>,
    pub pos: usize,
    /// Runtime interventions ([`crate::intervene`]).
    pub iv: crate::intervene::State,
    /// No layer of the whole model keeps a recurrent state or pools: any earlier position can be
    /// cut back to (GLM-5.3).
    free: bool,
    /// Lowest position first ([`Glm5Session::checkpoint`]).
    checkpoints: Vec<Arc<Checkpoint>>,
    /// The session's other half on a worker, when the model is the front of a split one
    /// ([`crate::split`]).
    pub(crate) split: Option<Box<crate::split::Sess>>,
    /// The MTP layer's cache, when the model has the layer loaded.
    mtp: Option<mtp::MtpState>,
    /// GLM-5.4's images in the sequence ([`Glm5Session::add_vision_span`]), by start.
    spans: Vec<crate::qwen::VisionSpan>,
    /// What the session's states are of: what a snapshot is checked against ([`snap`]).
    shape: Arc<snap::Shape>,
}

impl Glm5Session {
    /// Declares `gh` x `gw` image tokens (row-major, one image) at sequence position `start`
    /// (at or after `pos`) before they are fed: they take GLM-5.4's MRoPE positions, and the
    /// text after them continues from `max(gh, gw)` positions later (`get_rope_index`).
    pub fn add_vision_span(&mut self, start: usize, gh: usize, gw: usize) {
        let sp = crate::qwen::VisionSpan { start, gh, gw };
        let i = self.spans.partition_point(|s| s.start < start);
        self.spans.insert(i, sp);
    }

    /// Whether the session takes [checkpoints](Glm5Session::checkpoint): the model has
    /// recurrent layers or indexer pools (GLM-5.3-Flash), whose state cannot be cut back
    /// otherwise.
    pub fn checkpointable(&self) -> bool {
        !self.free
    }

    /// Takes a checkpoint of the current position (none when there is one already, `max` is 0
    /// or the session is not [checkpointable](Glm5Session::checkpointable)), keeping at most
    /// `max`: past that the lowest one (a shared prefix, say) and the newest stay, the second
    /// lowest goes. Each holds the KDA layers' states and convolution histories and the
    /// indexers' incomplete pools: 153 MB for GLM-5.3-Flash (34 layers of 64 heads of 128 x
    /// 128, 4.2 MB, and 0.3 MB of history). The other half of a split model takes its own, of
    /// the same position.
    pub fn checkpoint(&mut self, max: usize) {
        let pos = self.pos;
        if max == 0 || pos == 0 || self.free || self.has_checkpoint(pos) {
            return;
        }
        let layers: Vec<LayerCheckpoint> = self
            .layers
            .iter()
            .map(|l| match l {
                LayerState::Kda { conv, s } => LayerCheckpoint::Kda {
                    conv: conv.clone(),
                    s: s.clone(),
                },
                LayerState::Mla(m) => LayerCheckpoint::Mla {
                    pend_k: m.pend_k.clone(),
                    pend_g: m.pend_g.clone(),
                    keys: m.keys.len(),
                },
            })
            .collect();
        if let Some(sp) = &self.split
            && let Err(e) = sp.checkpoint(pos, max)
        {
            panic!("split: the worker failed to take a checkpoint: {e:#}");
        }
        let at = self.checkpoints.partition_point(|c| c.pos < pos);
        self.checkpoints.insert(at, Arc::new(Checkpoint { pos, layers }));
        while self.checkpoints.len() > max {
            self.checkpoints.remove(if max > 1 { 1 } else { 0 });
        }
    }

    /// Whether there is a checkpoint of position `pos`.
    pub fn has_checkpoint(&self, pos: usize) -> bool {
        self.checkpoints.iter().any(|c| c.pos == pos)
    }

    /// The latest position up to `len` that the session can go back to ([`Self::cut_to`]): the
    /// current one when `len` is not below it, any one without recurrent layers and pools, else
    /// the latest checkpoint up to `len` (0 when none).
    pub fn reachable(&self, len: usize) -> usize {
        if len >= self.pos {
            return self.pos;
        }
        if self.free {
            return len;
        }
        self.checkpoints.iter().map(|c| c.pos).filter(|&p| p <= len).max().unwrap_or(0)
    }

    /// Goes back to position `len`, a checkpoint's (any position without recurrent layers and
    /// pools). The logits from there are those of a session that ran the same tokens up to
    /// `len` in the same passes and nothing after, bit for bit. (The other half of a split
    /// model goes back at its next pass, which names the position it starts at.)
    pub fn cut_to(&mut self, len: usize) -> Result<()> {
        if len >= self.pos {
            return Ok(());
        }
        if self.free {
            if !self.truncate(len) {
                bail!("GLM-5.3: cannot go back to position {len} (at {})", self.pos);
            }
            return Ok(());
        }
        let Some(cp) = self.checkpoints.iter().find(|c| c.pos == len).cloned() else {
            bail!("GLM-5.3: no checkpoint of position {len} to go back to (at {})", self.pos);
        };
        let n = self.pos;
        for (l, c) in self.layers.iter_mut().zip(&cp.layers) {
            match (l, c) {
                (LayerState::Kda { conv, s }, LayerCheckpoint::Kda { conv: c0, s: s0 }) => {
                    conv.clone_from(c0);
                    s.clone_from(s0);
                }
                (LayerState::Mla(m), LayerCheckpoint::Mla { pend_k, pend_g, keys }) => {
                    for v in [&mut m.lat, &mut m.rot] {
                        let w = v.len() / n;
                        v.truncate(len * w);
                    }
                    m.keys.truncate(*keys);
                    m.pend_k.clone_from(pend_k);
                    m.pend_g.clone_from(pend_g);
                }
                _ => unreachable!("checkpoint of another model"),
            }
        }
        self.pos = len;
        self.checkpoints.retain(|c| c.pos <= len);
        Ok(())
    }

    /// Drops cached positions at or beyond `pos`. Only a model without recurrent layers and
    /// without indexer pools (GLM-5.3) can go back; returns whether it did.
    pub fn truncate(&mut self, pos: usize) -> bool {
        if pos >= self.pos {
            return true;
        }
        let ok = self
            .layers
            .iter()
            .all(|l| matches!(l, LayerState::Mla(m) if m.pend_k.is_empty() && m.pend_g.is_empty()));
        if !ok {
            return false;
        }
        let n = self.pos;
        for l in &mut self.layers {
            if let LayerState::Mla(m) = l {
                for v in [&mut m.lat, &mut m.rot, &mut m.keys] {
                    let w = v.len() / n;
                    v.truncate(pos * w);
                }
            }
        }
        if let Some(ms) = &mut self.mtp {
            ms.cut_to(pos);
        }
        self.spans.retain(|s| s.start < pos);
        self.pos = pos;
        true
    }
}

/// The keys each query of a pass attends to: None = every earlier key (causal), or the sorted
/// positions the indexer chose.
type Selection = Vec<Option<Vec<u32>>>;

/// An MLA layer that runs no indexer but attends with the selection given: a later cycle of
/// GLM-5.4's loop (`prev`: cycle 0's cache of the same layer, which the selection is of, and
/// `window` of the slot's own latest positions), or a draft step of the MTP layer after its
/// first (no `prev`: the selection is of the layer's own cache).
struct Later<'s> {
    prev: Option<&'s MlaState>,
    window: usize,
}

pub struct Glm5Model<'a> {
    pub cfg: Glm5Config,
    pub quant: Quant,
    /// The whole model, or one side of a model split across two machines ([`crate::split`]).
    part: Part,
    /// None for the last layers of a split model.
    embed: Option<Table<'a>>,
    /// The LM head and the final norm: None and empty for the first layers of a split model.
    lm_head: Option<Lin<'a>>,
    final_norm: Vec<f32>,
    /// The layers held: `layers[i]` is the model's layer `first + i`.
    layers: Vec<Layer<'a>>,
    first: usize,
    /// The layers run, in order (each layer once; GLM-5.4's looped region once per cycle):
    /// `(i, cycle)` for `layers[i]`. Slot `k` here is the model's slot `first_slot + k`.
    slots: Vec<(usize, usize)>,
    first_slot: usize,
    /// GLM-5.4's damp gates, one per cycle (held with the looped region).
    gates: Vec<looped::DampGate>,
    /// The MTP layer, when loaded ([`Self::load_mtp`]).
    mtp: Option<mtp::MtpLayer<'a>>,
    /// Reads this side's weights into memory behind the load (a split model).
    warm: Option<crate::stream::Warm>,
    /// The hyper-connection settings as [`crate::deepseek4`] takes them.
    mhc: DeepSeek4Config,
    /// Rotary inverse frequencies (`qk_rope_head_dim / 2`; empty without positions).
    inv_freq: Vec<f32>,
    /// GLM-5.4's MRoPE: the position axis (time, height, width) of each rotary pair.
    mrope_axis: Option<Vec<u8>>,
    /// Weight streaming: unit `l` is layer `l`, unit `num_hidden_layers` the LM head.
    stream: Option<crate::stream::StreamHook>,
    /// The routed experts repacked when routed to (MXFP4 and NVFP4 releases), if any.
    lazy: Option<Arc<lazy::LazyPool<'a>>>,
}

/// `model.language_model.` (a `glm5_next` checkpoint) or `model.`.
fn prefix_of(files: &ModelFiles) -> Result<&'static str> {
    if files.has("model.language_model.embed_tokens.weight") {
        Ok("model.language_model.")
    } else if files.has("model.embed_tokens.weight") {
        Ok("model.")
    } else {
        bail!("cannot find the token embedding (model.language_model.embed_tokens.weight) in the checkpoint")
    }
}

/// Whether layer `l` is an MLA layer with an indexer of its own (it has the tensors).
fn has_indexer(files: &ModelFiles, cfg: &Glm5Config, prefix: &str, l: usize) -> bool {
    !cfg.kda[l] && files.has(&format!("{prefix}layers.{l}.self_attn.indexer.wk.weight"))
}

struct Loader<'a, 'c> {
    files: &'a ModelFiles,
    cfg: &'c Glm5Config,
    quant: Quant,
    /// `model.language_model.` (a `glm5_next` checkpoint) or `model.`.
    prefix: &'static str,
    /// Where routed experts stored as MXFP4 / NVFP4 codes go (None: repacked at the load).
    lazy: Option<&'c Arc<lazy::LazyPool<'a>>>,
}

impl<'a> Loader<'a, '_> {
    fn getf(&self, full: &str, n: usize) -> Result<Vec<f32>> {
        let info = self.files.info(full).with_context(|| format!("missing tensor {full}"))?;
        if info.shape.iter().product::<usize>() != n {
            bail!("tensor {full} has shape {:?}, expected {n} values", info.shape);
        }
        self.files.f32(full)
    }
    /// A matrix: GGUF blocks and FP8 as stored, float32 tensors exactly, others through `load_lin`.
    fn lin(&self, full: &str, n_out: usize, n_in: usize) -> Result<Lin<'a>> {
        if let Some(info) = self.files.info(full)
            && info.dtype == "F32"
            && self.files.ggml(full).is_none()
        {
            if info.shape.iter().product::<usize>() != n_out * n_in {
                bail!("tensor {full} has shape {:?}, expected [{n_out}, {n_in}]", info.shape);
            }
            self.files.note_use(full, true, false);
            return Lin::from_gguf(crate::ggml::GgmlType::F32, self.files.bytes(full)?, n_out, n_in);
        }
        load_lin(self.files, full, n_out, n_in, self.quant)
    }
    /// A small projection the reference keeps in float precision (never quantized at load).
    fn lin_fp(&self, full: &str, n_out: usize, n_in: usize) -> Result<Lin<'a>> {
        Loader {
            quant: Quant::Bf16,
            ..*self
        }
        .lin(full, n_out, n_in)
    }
    fn mlp(&self, p: &str, inter: usize) -> Result<Mlp<'a>> {
        let h = self.cfg.hidden_size;
        Ok(Mlp {
            gate: self.lin(&format!("{p}gate_proj.weight"), inter, h)?,
            up: self.lin(&format!("{p}up_proj.weight"), inter, h)?,
            down: self.lin(&format!("{p}down_proj.weight"), h, inter)?,
            inter,
        })
    }
    /// GLM-5.4's damp gate of cycle `c`: the release's `loop_region_gate_1_{c}`, or
    /// transformers' module name.
    fn damp_gate(&self, c: usize) -> Result<looped::DampGate> {
        let h = self.cfg.hidden_size;
        let rel = format!("loop_region_gate_1_{c}.");
        let p = if self.files.has(&format!("{rel}weight")) {
            rel
        } else {
            format!("{}loop_damp_gates.{c}.", self.prefix)
        };
        Ok(looped::DampGate {
            w: self.getf(&format!("{p}weight"), h)?,
            b: self.getf(&format!("{p}bias"), 1)?[0],
        })
    }

    /// A hyper-connection mixer named `{p}fn` / `{p}base` / `{p}scale`.
    fn hc(&self, p: &str) -> Result<Hc> {
        let c = self.cfg;
        let rows = (2 + c.hc_mult) * c.hc_mult;
        Ok(Hc {
            f: self.getf(&format!("{p}fn"), rows * c.hc_mult * c.hidden_size)?,
            base: self.getf(&format!("{p}base"), rows)?,
            scale: self.getf(&format!("{p}scale"), 3)?,
        })
    }

    /// `kv_b` as per-head `k_b` (`[lat, dn]`) and `v_b` (`[v, lat]`): GGUF stores them so; a
    /// `kv_b_proj` (`[nh * (dn + v), lat]`) has its key rows transposed into a bf16 copy and its
    /// value rows borrowed.
    fn kv_b(&self, ap: &str) -> Result<(Vec<Lin<'a>>, Vec<Lin<'a>>)> {
        let c = self.cfg;
        let (nh, lat, v, dn) = (c.num_attention_heads, c.kv_lora_rank, c.v_head_dim, c.qk_nope_head_dim);
        let (kn, vn) = (format!("{ap}k_b"), format!("{ap}v_b"));
        if self.files.has(&kn) {
            let mut out = (Vec::with_capacity(nh), Vec::with_capacity(nh));
            for (name, n_out, n_in, dst) in [(&kn, lat, dn, &mut out.0), (&vn, v, lat, &mut out.1)] {
                let info = self.files.info(name).with_context(|| format!("missing tensor {name}"))?;
                if info.shape != [nh, n_out, n_in] {
                    bail!("tensor {name} has shape {:?}, expected [{nh}, {n_out}, {n_in}]", info.shape);
                }
                self.files.note_use(name, true, false);
                match self.files.ggml(name) {
                    Some(g) => {
                        let (kind, bytes) = g?;
                        for b in bytes.chunks(bytes.len() / nh) {
                            dst.push(Lin::from_gguf(kind, b, n_out, n_in)?);
                        }
                    }
                    None => {
                        let w = self.files.bf16(name)?;
                        dst.extend(w.chunks(n_out * n_in).map(Lin::bf16));
                    }
                }
            }
            return Ok(out);
        }
        let name = format!("{ap}kv_b_proj.weight");
        let info = self.files.info(&name).with_context(|| format!("missing tensor {name}"))?;
        if info.shape != [nh * (dn + v), lat] {
            bail!("tensor {name} has shape {:?}, expected [{}, {lat}]", info.shape, nh * (dn + v));
        }
        // A quantized `kv_b_proj` (GLM-5.4's MXFP8 release, the INT8 / MXFP4 / NVFP4 ones):
        // its values as bf16 (an FP8 value times a power of two is one), owned.
        let stored = matches!(info.dtype.as_str(), "BF16" | "F16" | "F32") && self.files.ggml(&name).is_none();
        let owned = if stored {
            None
        } else {
            let m = load_lin(self.files, &name, nh * (dn + v), lat, Quant::Bf16)?;
            let rows: Vec<u32> = (0..(nh * (dn + v)) as u32).collect();
            let mut f = vec![0f32; rows.len() * lat];
            if !m.rows(&rows, lat, &mut f) {
                bail!("{name}: cannot read the stored kv_b_proj back");
            }
            Some(f.iter().map(|&x| half::bf16::from_f32(x).to_bits()).collect::<Vec<u16>>())
        };
        let borrowed: &'a [u16] = if stored { self.files.bf16(&name)? } else { &[] };
        self.files.note_use(&name, true, false);
        let w: &[u16] = owned.as_deref().unwrap_or(borrowed);
        let (mut kb, mut vb) = (Vec::with_capacity(nh), Vec::with_capacity(nh));
        for h in 0..nh {
            let rows = &w[h * (dn + v) * lat..(h + 1) * (dn + v) * lat];
            let mut t = crate::quant::PageVec::<u16>::zeroed(lat * dn);
            for c in 0..dn {
                for r in 0..lat {
                    t[r * dn + c] = rows[c * lat + r];
                }
            }
            kb.push(Lin::bf16_owned(t));
            vb.push(if stored {
                Lin::bf16(&borrowed[h * (dn + v) * lat + dn * lat..(h + 1) * (dn + v) * lat])
            } else {
                let mut o = crate::quant::PageVec::<u16>::zeroed(v * lat);
                o.copy_from_slice(&rows[dn * lat..]);
                Lin::bf16_owned(o)
            });
        }
        Ok((kb, vb))
    }

    fn mla(&self, l: usize) -> Result<Mla<'a>> {
        let c = self.cfg;
        let (h, nh, lat, ql, dr) = (
            c.hidden_size,
            c.num_attention_heads,
            c.kv_lora_rank,
            c.q_lora_rank,
            c.qk_rope_head_dim,
        );
        let ap = format!("{}layers.{l}.self_attn.", self.prefix);
        let ip = format!("{ap}indexer.");
        // A layer with indexer weights runs it ("full"); one without reuses the previous choice.
        let indexer = if self.files.has(&format!("{ip}wk.weight")) {
            let (ni, d) = (c.index_n_heads, c.index_head_dim);
            let pool = if c.index_kpool > 1 {
                Some(Pool {
                    gate: self.lin_fp(&format!("{ip}index_kpool_compress_gate"), d, h)?,
                    ape: self.getf(&format!("{ip}index_kpool_compress_ape"), c.index_kpool * d)?,
                })
            } else {
                None
            };
            Some(Indexer {
                wq: self.lin(&format!("{ip}wq_b.weight"), ni * d, ql)?,
                wk: self.lin(&format!("{ip}wk.weight"), d, h)?,
                k_norm: (
                    self.getf(&format!("{ip}k_norm.weight"), d)?,
                    self.getf(&format!("{ip}k_norm.bias"), d)?,
                ),
                // (`self_attn.indexers_proj`: what transformers' `save_pretrained` writes for
                // GLM-5.4.)
                proj: match format!("{ap}indexers_proj.weight") {
                    alt if !self.files.has(&format!("{ip}weights_proj.weight")) && self.files.has(&alt) => self.lin_fp(&alt, ni, h)?,
                    _ => self.lin_fp(&format!("{ip}weights_proj.weight"), ni, h)?,
                },
                pool,
            })
        } else {
            None
        };
        let (k_b, v_b) = self.kv_b(&ap)?;
        Ok(Mla {
            q_a: self.lin(&format!("{ap}q_a_proj.weight"), ql, h)?,
            q_norm: self.getf(&format!("{ap}q_a_layernorm.weight"), ql)?,
            q_b: self.lin(&format!("{ap}q_b_proj.weight"), nh * c.qk_head_dim(), ql)?,
            kv_a: self.lin(&format!("{ap}kv_a_proj_with_mqa.weight"), lat + dr, h)?,
            kv_norm: self.getf(&format!("{ap}kv_a_layernorm.weight"), lat)?,
            k_b,
            v_b,
            o: self.lin(&format!("{ap}o_proj.weight"), h, nh * c.v_head_dim)?,
            indexer,
        })
    }

    fn kda(&self, l: usize) -> Result<Kda<'a>> {
        let c = self.cfg;
        let (h, nh, d, k) = (c.hidden_size, c.kda_heads, c.kda_head_dim, c.kda_kernel);
        let w = nh * d;
        let ap = format!("{}layers.{l}.self_attn.", self.prefix);
        // `[channels, 1, kernel]` per projection (the release) or for all three (transformers'
        // module), as `[kernel][channels]`.
        let rows: Vec<f32> = if self.files.has(&format!("{ap}conv1d.weight")) {
            self.getf(&format!("{ap}conv1d.weight"), 3 * w * k)?
        } else {
            let mut v = Vec::with_capacity(3 * w * k);
            for n in ["q", "k", "v"] {
                v.extend(self.getf(&format!("{ap}{n}_conv1d.weight"), w * k)?);
            }
            v
        };
        let mut conv = vec![0f32; 3 * w * k];
        for (ch, r) in rows.chunks(k).enumerate() {
            for (j, &x) in r.iter().enumerate() {
                conv[j * 3 * w + ch] = x;
            }
        }
        // transformers' module keeps the forget gate in a submodule.
        let fg = if self.files.has(&format!("{ap}forget_gate.f_a_proj.weight")) {
            format!("{ap}forget_gate.")
        } else {
            ap.clone()
        };
        Ok(Kda {
            q: self.lin(&format!("{ap}q_proj.weight"), w, h)?,
            k: self.lin(&format!("{ap}k_proj.weight"), w, h)?,
            v: self.lin(&format!("{ap}v_proj.weight"), w, h)?,
            conv,
            f_a: self.lin_fp(&format!("{fg}f_a_proj.weight"), d, h)?,
            f_b: self.lin_fp(&format!("{fg}f_b_proj.weight"), w, d)?,
            dt_bias: self.getf(&format!("{fg}dt_bias"), w)?,
            rate: if self.files.has(&format!("{ap}ssm_a")) {
                self.getf(&format!("{ap}ssm_a"), nh)?.iter().map(|a| -a).collect()
            } else {
                self.getf(&format!("{fg}A_log"), nh)?.iter().map(|a| a.exp()).collect()
            },
            b: self.lin_fp(&format!("{ap}b_proj.weight"), nh, h)?,
            g_a: self.lin_fp(&format!("{ap}g_a_proj.weight"), d, h)?,
            g_b: self.lin_fp(&format!("{ap}g_b_proj.weight"), w, d)?,
            o_norm: self.getf(&format!("{ap}o_norm.weight"), d)?,
            o: self.lin(&format!("{ap}o_proj.weight"), h, w)?,
        })
    }

    fn layer(&self, l: usize) -> Result<Layer<'a>> {
        let c = self.cfg;
        let h = c.hidden_size;
        let lp = format!("{}layers.{l}.", self.prefix);
        let hc = if c.hc_mult > 1 {
            // The release's names, or transformers' modules.
            let (a, f) = if self.files.has(&format!("{lp}attn_hc.fn")) {
                (format!("{lp}attn_hc."), format!("{lp}ffn_hc."))
            } else {
                (format!("{lp}hc_attn_"), format!("{lp}hc_ffn_"))
            };
            Some((self.hc(&a)?, self.hc(&f)?))
        } else {
            None
        };
        let attn = if c.kda[l] {
            Attn::Kda(self.kda(l)?)
        } else {
            Attn::Mla(self.mla(l)?)
        };
        let mp = format!("{lp}mlp.");
        let act = if c.swiglu_limit > 0.0 {
            Act::SiluClamp(c.swiglu_limit as f32)
        } else {
            Act::Silu
        };
        let ffn = if c.sparse[l] {
            let (ne, k, mi) = (c.n_routed_experts, c.num_experts_per_tok, c.moe_intermediate_size);
            let bn = format!("{mp}gate.e_score_correction_bias");
            let ep = format!("{mp}experts.");
            let (experts, lazy) = match self.lazy {
                Some(pool) => match pool.load(self.files, &ep, ne, k, mi, h, act)? {
                    Some((g, ex)) => (ex, Some((pool.clone(), g))),
                    None => (Experts::load(self.files, &ep, ne, k, mi, h, self.quant, act)?, None),
                },
                None => (Experts::load(self.files, &ep, ne, k, mi, h, self.quant, act)?, None),
            };
            Ffn::Moe(Moe {
                router: self.getf(&format!("{mp}gate.weight"), ne * h)?,
                bias: if self.files.has(&bn) { self.getf(&bn, ne)? } else { vec![0.0; ne] },
                experts,
                shared: self.mlp(&format!("{mp}shared_experts."), mi * c.n_shared_experts)?,
                lazy,
            })
        } else {
            Ffn::Dense(self.mlp(&mp, c.intermediate_size)?)
        };
        Ok(Layer {
            ln_in: self.getf(&format!("{lp}input_layernorm.weight"), h)?,
            ln_post: self.getf(&format!("{lp}post_attention_layernorm.weight"), h)?,
            hc,
            attn,
            ffn,
        })
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// LayerNorm with weight and bias over each row of `x` (`n` wide), in place.
fn layer_norm_rows(x: &mut [f32], n: usize, w: &[f32], b: &[f32], eps: f32) {
    for_chunks(x, n, x.len() > 64 * n, |_, r| {
        let mean = r.iter().sum::<f32>() / n as f32;
        let var = r.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n as f32;
        let inv = 1.0 / (var + eps).sqrt();
        for ((v, &wi), &bi) in r.iter_mut().zip(w).zip(b) {
            *v = (*v - mean) * inv * wi + bi;
        }
    });
}

/// The `k` largest of `scores` (ties to the lower position), sorted by position.
fn top_positions(scores: &[f32], k: usize) -> Vec<u32> {
    let mut idx: Vec<u32> = (0..scores.len() as u32).collect();
    if k < idx.len() {
        idx.select_nth_unstable_by(k, |&a, &b| scores[b as usize].total_cmp(&scores[a as usize]).then(a.cmp(&b)));
        idx.truncate(k);
    }
    idx.sort_unstable();
    idx
}

#[derive(Clone, Copy)]
struct SendPtr(*mut f32);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}
impl SendPtr {
    #[inline(always)]
    fn get(self) -> *mut f32 {
        self.0
    }
}

#[derive(Clone, Copy)]
struct SendSel(*mut Option<Vec<u32>>);
unsafe impl Send for SendSel {}
unsafe impl Sync for SendSel {}
impl SendSel {
    #[inline(always)]
    fn get(self) -> *mut Option<Vec<u32>> {
        self.0
    }
}

impl<'a> Glm5Model<'a> {
    pub fn load(cfg: Glm5Config, files: &'a ModelFiles, quant: Quant) -> Result<Self> {
        let n = cfg.num_hidden_layers;
        Self::load_part(cfg, files, quant, 0..n, None)
    }

    /// [`Self::load`] of layers `range` only, for one side of a model split across two machines
    /// ([`crate::split`]): with `front` (the worker that runs the rest) the embeddings and the
    /// first layers, without it the last layers, the final norm and the LM head. Only the
    /// tensors of that side are read.
    pub(crate) fn load_part(
        cfg: Glm5Config,
        files: &'a ModelFiles,
        quant: Quant,
        range: std::ops::Range<usize>,
        front: Option<Arc<crate::split::Client>>,
    ) -> Result<Self> {
        let total = cfg.num_hidden_layers;
        let whole = range == (0..total);
        if range.start >= range.end || range.end > total || (front.is_some() && range.start != 0) || (front.is_none() && range.end != total)
        {
            bail!(
                "split: layers {}..{} of {total} cannot be one side of a split",
                range.start,
                range.end
            );
        }
        if let Some(lp) = &cfg.looped {
            let r = lp.region();
            if [range.start, range.end].iter().any(|&k| k > r.start && k < r.end) {
                bail!(
                    "split: GLM-5.4 cannot be cut inside its looped region (layers {}..{})",
                    r.start,
                    r.end
                );
            }
        }
        let quant = Quant::stored(files).unwrap_or(quant);
        let prefix = prefix_of(files)?;
        let pool = lazy::LazyPool::new();
        let ld = Loader {
            files,
            cfg: &cfg,
            quant,
            prefix,
            lazy: pool.as_ref(),
        };
        let (h, v) = (cfg.hidden_size, cfg.vocab_size);
        let en = format!("{prefix}embed_tokens.weight");
        let tied = cfg.tie_word_embeddings || !files.has("lm_head.weight");
        let embed = match range.start {
            0 => Some(Table::load(files, &en, v, h, if tied { quant } else { table_quant(quant) })?),
            _ => None,
        };
        let (lm_head, final_norm) = if range.end == total {
            (
                Some(ld.lin(if tied { &en } else { "lm_head.weight" }, v, h)?),
                ld.getf(&format!("{prefix}norm.weight"), h)?,
            )
        } else {
            (None, Vec::new())
        };
        let mut layers = Vec::with_capacity(range.len());
        // (A layer before this side's has an indexer when its tensors are there.)
        let mut chosen = (0..range.start).any(|l| has_indexer(files, &cfg, prefix, l));
        for l in range.clone() {
            let layer = ld.layer(l).with_context(|| format!("layer {l}"))?;
            if let Attn::Mla(m) = &layer.attn {
                chosen |= m.indexer.is_some();
                if !chosen {
                    bail!("layer {l}: a shared indexer layer before any layer with an indexer");
                }
            }
            layers.push(layer);
        }
        // The indexer's choice crosses the cut when the first attention layer after it reuses
        // one made before it.
        let sel_crosses = |k: usize| {
            (k..total)
                .find(|&l| !cfg.kda[l])
                .is_some_and(|l| !has_indexer(files, &cfg, prefix, l))
        };
        let part = match front {
            _ if whole => Part::Whole,
            Some(client) => Part::Front {
                client,
                send_sel: sel_crosses(range.end),
            },
            None => Part::Tail {
                take_sel: sel_crosses(range.start),
            },
        };
        let schedule = cfg.schedule();
        let first_slot = schedule.iter().position(|s| s.0 >= range.start).unwrap_or(schedule.len());
        let slots: Vec<(usize, usize)> = schedule
            .iter()
            .filter(|s| range.contains(&s.0))
            .map(|&(l, c)| (l - range.start, c))
            .collect();
        let gates = match &cfg.looped {
            Some(lp) if range.contains(&lp.prelude) => (0..lp.cycles).map(|c| ld.damp_gate(c)).collect::<Result<Vec<_>>>()?,
            _ => Vec::new(),
        };
        let dr = cfg.qk_rope_head_dim;
        let inv_freq = rope_inv_freq(dr, cfg.rope_theta, 1.0);
        let cfg_mrope_axis = cfg.mrope_section.map(mrope_axes);
        // What this side holds: the whole checkpoint, or its share of it.
        let held = if whole {
            files.total_bytes()
        } else {
            let b = weight_bytes(files, &cfg)?;
            b.layers[range.clone()].iter().sum::<u64>() + if range.start == 0 { b.embed } else { b.head }
        };
        let mut m = Self {
            mhc: cfg.mhc()?,
            cfg,
            quant,
            part,
            embed,
            lm_head,
            final_norm,
            layers,
            first: range.start,
            slots,
            first_slot,
            gates,
            mtp: None,
            warm: None,
            inv_freq,
            mrope_axis: cfg_mrope_axis,
            stream: None,
            lazy: None,
        };
        // (Kept only when some layer's experts went to it.)
        if let Some(p) = pool.filter(|p| p.total_bytes() > 0) {
            p.finish();
            m.lazy = Some(p);
        }
        // Routed experts that cannot all stay in memory are read through the page cache as they
        // are routed: no accelerator mapping may pin them.
        if too_big(held) {
            for l in &m.layers {
                if let Ffn::Moe(moe) = &l.ffn {
                    for e in moe.experts.lins().into_iter().flatten() {
                        e.set_transient_device(true);
                    }
                }
            }
        }
        if !whole {
            m.warm = m.start_warm();
        }
        Ok(m)
    }

    /// Whether some layer of the whole model keeps a state that cannot be cut back (a KDA
    /// layer's, an indexer's pools).
    fn recurrent(&self) -> bool {
        let c = &self.cfg;
        c.index_kpool > 1 || c.kda[..c.num_hidden_layers].iter().any(|k| *k)
    }

    pub fn new_session(&self) -> Glm5Session {
        let c = &self.cfg;
        Glm5Session {
            free: !self.recurrent(),
            checkpoints: Vec::new(),
            split: match &self.part {
                Part::Front { client, .. } => Some(Box::new(crate::split::Sess::new(client, self.recurrent()))),
                _ => None,
            },
            layers: self
                .slots
                .iter()
                .map(|&(i, _)| match &self.layers[i].attn {
                    Attn::Kda(_) => LayerState::Kda {
                        conv: vec![0f32; (c.kda_kernel - 1) * 3 * c.kda_heads * c.kda_head_dim],
                        s: vec![0f32; c.kda_heads * c.kda_head_dim * c.kda_head_dim],
                    },
                    Attn::Mla(_) => LayerState::Mla(MlaState::default()),
                })
                .collect(),
            pos: 0,
            iv: Default::default(),
            mtp: self.mtp.as_ref().map(|_| mtp::MtpState::new(c)),
            spans: Vec::new(),
            shape: snap::shape(self),
        }
    }

    fn dense_lins<'s>(&'s self, l: &'s Layer<'a>) -> Vec<&'s Lin<'a>> {
        let mut v: Vec<&Lin<'a>> = match &l.attn {
            Attn::Kda(k) => vec![&k.q, &k.k, &k.v, &k.f_a, &k.f_b, &k.b, &k.g_a, &k.g_b, &k.o],
            Attn::Mla(a) => {
                let mut v = vec![&a.q_a, &a.q_b, &a.kv_a, &a.o];
                v.extend(a.k_b.iter().chain(&a.v_b));
                if let Some(ix) = &a.indexer {
                    v.extend([&ix.wq, &ix.wk, &ix.proj]);
                    v.extend(ix.pool.as_ref().map(|p| &p.gate));
                }
                v
            }
        };
        let m = match &l.ffn {
            Ffn::Dense(m) => m,
            Ffn::Moe(m) => &m.shared,
        };
        v.extend([&m.gate, &m.up, &m.down]);
        v
    }

    /// Weight bytes read per decoded token (the routed experts at top-k; GLM-5.4's looped
    /// layers once per cycle).
    pub fn streamed_bytes(&self) -> usize {
        let mut n = self.lm_head.as_ref().map_or(0, |w| w.bytes());
        for l in self.slots.iter().map(|s| &self.layers[s.0]) {
            n += self.dense_lins(l).iter().map(|w| w.bytes()).sum::<usize>();
            if let Ffn::Moe(m) = &l.ffn {
                n += m.experts.bytes_per_token();
            }
        }
        n
    }

    /// The streaming units in execution order (see `crate::stream`): the layers (routed experts
    /// read on demand), then the LM head.
    pub fn stream_units(&self) -> Vec<crate::stream::UnitSpec> {
        let mut v: Vec<crate::stream::UnitSpec> = self
            .layers
            .iter()
            .enumerate()
            .map(|(l, layer)| crate::stream::UnitSpec {
                name: format!("layer.{l}"),
                ranges: self.dense_lins(layer).iter().flat_map(|w| w.mem_ranges()).collect(),
                // (GLM-5.4's looped layers run once per cycle.)
                uses: self.slots.iter().filter(|s| s.0 == l).count() as f64,
                parts: match &layer.ffn {
                    // (Experts repacked when routed to: their stored bytes.)
                    Ffn::Moe(Moe { lazy: Some((pool, g)), .. }) => pool.source_ranges(*g),
                    Ffn::Moe(m) => m.experts.ranges(),
                    Ffn::Dense(_) => Vec::new(),
                },
            })
            .collect();
        if let Some(head) = &self.lm_head {
            v.push(crate::stream::UnitSpec {
                name: "lm_head".into(),
                ranges: head.mem_ranges(),
                uses: 1.0,
                parts: Vec::new(),
            });
        }
        v
    }

    /// The pool of routed experts repacked when routed to (MXFP4 and NVFP4 releases): its
    /// counters, None when the experts were read as stored.
    pub fn lazy_stats(&self) -> Option<LazyStats> {
        self.lazy.as_ref().map(|p| p.stats())
    }

    /// Marks the weights of the units with `streamed[i]` set as streamed (no accelerator state
    /// kept between calls), and every routed expert.
    pub fn mark_streamed(&self, streamed: &[bool]) {
        for (l, layer) in self.layers.iter().enumerate() {
            let s = streamed.get(l).copied().unwrap_or(false);
            for w in self.dense_lins(layer) {
                w.set_transient_device(s);
            }
            if let Ffn::Moe(m) = &layer.ffn {
                for e in m.experts.lins().into_iter().flatten() {
                    e.set_transient_device(true);
                }
            }
        }
        if let Some(head) = &self.lm_head {
            head.set_transient_device(streamed.get(self.layers.len()).copied().unwrap_or(false));
        }
    }

    /// Brackets every layer and the LM head with `hook`'s units (None stops streaming).
    pub fn set_stream(&mut self, hook: Option<crate::stream::StreamHook>) {
        self.stream = hook;
    }

    /// LM-head logits `[t, vocab]` for final-normed hidden states `[t, hidden]`.
    pub fn logits(&self, hidden: &[f32], t: usize) -> Vec<f32> {
        let c = &self.cfg;
        // (The worker of a split model holds the head.)
        let Some(head) = &self.lm_head else {
            return self.split_logits(hidden, t);
        };
        let _timer = prof::start(Cat::Head);
        let mut logits = vec![0f32; t * c.vocab_size];
        let _unit = crate::stream::enter(&self.stream, self.layers.len());
        linear(head, c.vocab_size, c.hidden_size, hidden, t, &mut logits);
        logits
    }

    fn embed(&self) -> &Table<'a> {
        self.embed.as_ref().expect("the last layers of a split model have no embeddings")
    }

    /// The input embedding of `token` (`[hidden]`).
    pub fn embed_row(&self, token: u32, out: &mut [f32]) {
        let h = self.cfg.hidden_size;
        if let Some(s) = &self.stream {
            s.need_ranges(&self.embed().row_ranges(token as usize, h));
        }
        self.embed().row(token as usize, out);
    }

    /// Runs `tokens` and returns the logits after the last one.
    pub fn forward(&self, sess: &mut Glm5Session, tokens: &[u32]) -> Vec<f32> {
        if self.is_front() {
            return self.split_pass(sess, tokens, true, crate::split::Rows::None).logits;
        }
        let h = self.cfg.hidden_size;
        let hs = self.forward_hidden(sess, tokens);
        self.logits(&hs[hs.len() - h..], 1)
    }

    /// Runs `tokens` from `sess.pos`, appending to the caches; returns the final-normed hidden
    /// states `[t, hidden]`.
    pub fn forward_hidden(&self, sess: &mut Glm5Session, tokens: &[u32]) -> Vec<f32> {
        self.forward_capture(sess, tokens, &[], &mut Vec::new())
    }

    /// Rotary tables for positions `start..start + t`: plain positions, or GLM-5.4's MRoPE
    /// positions when the sequence has images (the same as plain ones for text).
    pub(crate) fn rope_cs(&self, spans: &[crate::qwen::VisionSpan], start: usize, t: usize) -> (Vec<f32>, Vec<f32>) {
        let axis = match &self.mrope_axis {
            Some(a) if !spans.is_empty() => a,
            _ => {
                let positions: Vec<usize> = (start..start + t).collect();
                return rope_tables(&positions, &self.inv_freq);
            }
        };
        let half = self.inv_freq.len();
        let (mut cos, mut sin) = (vec![0f32; t * half], vec![0f32; t * half]);
        for (i, p) in crate::qwen::mrope_positions(spans, start, t).iter().enumerate() {
            for (j, (&f, &ax)) in self.inv_freq.iter().zip(axis).enumerate() {
                let a = p[ax as usize] as f32 * f;
                cos[i * half + j] = a.cos();
                sin[i * half + j] = a.sin();
            }
        }
        (cos, sin)
    }

    /// The held layer (`self.layers` index) slot `slot` of the whole model runs.
    fn slot_layer(&self, slot: usize) -> Option<usize> {
        let k = slot.checked_sub(self.first_slot)?;
        self.slots.get(k).map(|s| s.0)
    }

    /// [`Self::forward_hidden`] that also writes to `feats` (`[t, layers.len() * hidden]`) the
    /// residual stream (the mean of its copies) entering each of `layers` (slots: GLM-5.4's
    /// looped layers once per cycle), the slot count standing for the last layer's output
    /// before the final norm.
    pub fn forward_capture(&self, sess: &mut Glm5Session, tokens: &[u32], layers: &[usize], feats: &mut Vec<f32>) -> Vec<f32> {
        self.forward_mm(sess, tokens, &[], layers, feats)
    }

    /// [`Self::forward_capture`] with the embeddings of some tokens replaced (`mm`: index in
    /// `tokens`, row): GLM-5.4's image tokens.
    pub fn forward_mm(
        &self,
        sess: &mut Glm5Session,
        tokens: &[u32],
        mm: &[(usize, &[f32])],
        layers: &[usize],
        feats: &mut Vec<f32>,
    ) -> Vec<f32> {
        if self.is_front() {
            if !layers.is_empty() {
                panic!("split: captures are not supported for a split model");
            }
            if !mm.is_empty() || !sess.spans.is_empty() {
                panic!("split: images are not supported for a split model");
            }
            return self.split_pass(sess, tokens, false, crate::split::Rows::All).rows;
        }
        let t = tokens.len();
        let start = sess.pos;
        let mut x = self.embed_rows(tokens);
        let (h, n) = (self.cfg.hidden_size, self.cfg.hc_mult);
        for &(i, row) in mm {
            for k in 0..n {
                x[(i * n + k) * h..(i * n + k + 1) * h].copy_from_slice(&row[..h]);
            }
        }
        let mut sel: Selection = Vec::new();
        self.run_layers(sess, &mut x, t, &mut sel, layers, feats);
        let hs = self.collapse(&x, t);
        if self.mtp.is_some() {
            self.mtp_feed(sess, tokens, &hs, start);
        }
        hs
    }

    /// The residual stream `tokens` enter the first layer with: `hc_mult` copies of each
    /// embedding (`[t, hc_mult * hidden]`).
    fn embed_rows(&self, tokens: &[u32]) -> Vec<f32> {
        let t = tokens.len();
        assert!(t > 0);
        let (h, n) = (self.cfg.hidden_size, self.cfg.hc_mult);
        let embed = self.embed();
        let _timer = prof::start(Cat::Embed);
        if let Some(s) = &self.stream {
            let rows: Vec<(usize, usize)> = tokens.iter().flat_map(|&tk| embed.row_ranges(tk as usize, h)).collect();
            s.need_ranges(&rows);
        }
        let mut x = vec![0f32; t * n * h];
        for_chunks(&mut x, n * h, t > 1, |ti, row| {
            embed.row(tokens[ti] as usize, &mut row[..h]);
            for k in 1..n {
                row.copy_within(..h, k * h);
            }
        });
        x
    }

    /// The final collapse (the mean of the copies) and norm of the residual stream `x`:
    /// `[t, hidden]`.
    fn collapse(&self, x: &[f32], t: usize) -> Vec<f32> {
        let (h, n) = (self.cfg.hidden_size, self.cfg.hc_mult);
        let mut out = vec![0f32; t * h];
        for_chunks(&mut out, h, t > 1, |ti, row| mean_copies(&x[ti * n * h..(ti + 1) * n * h], row));
        rmsnorm_f32w_rows_inplace(&mut out, h, &self.final_norm, self.cfg.rms_norm_eps as f32);
        out
    }

    /// Runs the residual stream `x` (`[t, hc_mult * hidden]`, positions from `sess.pos`) through
    /// the layers this model holds, appending to the caches. `sel` is the indexer's choice the
    /// first layer may reuse (empty: none yet; the first layers of the whole model) and is left
    /// as the last layer leaves it. `layers` / `feats`: see [`Self::forward_capture`].
    fn run_layers(&self, sess: &mut Glm5Session, x: &mut [f32], t: usize, sel: &mut Selection, layers: &[usize], feats: &mut Vec<f32>) {
        let c = &self.cfg;
        let (h, n) = (c.hidden_size, c.hc_mult);
        let eps = c.rms_norm_eps as f32;
        let start = sess.pos;
        let (cos, sin) = self.rope_cs(&sess.spans, start, t);
        let iv = sess.iv.active().then(|| sess.iv.clone());
        let point = |p: usize, x: &mut [f32]| {
            if let Some(iv) = &iv {
                if n > 1 {
                    iv.point_copies(p, x, h, n, start);
                } else {
                    iv.point(p, x, h, start);
                }
            }
        };
        if self.first == 0 {
            point(0, x);
        }
        let nf = layers.len();
        feats.clear();
        feats.resize(t * nf * h, 0.0);
        let mut capture = |l: usize, x: &[f32]| {
            for (k, _) in layers.iter().enumerate().filter(|e| *e.1 == l) {
                for ti in 0..t {
                    mean_copies(
                        &x[ti * n * h..(ti + 1) * n * h],
                        &mut feats[(ti * nf + k) * h..(ti * nf + k + 1) * h],
                    );
                }
            }
        };
        let mut hn = vec![0f32; t * h];
        let lp = c.looped.as_ref();
        let gate_eps = lp.map_or(0.0, |lp| lp.gate_eps as f32);
        // GLM-5.4: the stream entering the running cycle and its damp factors, and cycle 0's
        // choice of each looped layer (what the later cycles attend with).
        let mut cycle_in: Option<(Vec<f32>, Vec<f32>)> = None;
        let mut loop_sel: Vec<Selection> = Vec::new();
        for (k, &(i, cycle)) in self.slots.iter().enumerate() {
            let layer = &self.layers[i];
            // The layer's index in the whole model, and the slot's.
            let l = self.first + i;
            let slot = self.first_slot + k;
            let region = lp.map(|lp| lp.region());
            if let Some(r) = &region
                && l == r.start
            {
                let beta = self.gates[cycle].beta(x, h, gate_eps);
                cycle_in = Some((x.to_vec(), beta));
            }
            capture(slot, x);
            let _unit = crate::stream::enter(&self.stream, i);
            // Before a block: the collapsed (or the only) stream, normed.
            let pre = |w: Option<&Hc>, norm: &[f32], x: &[f32], hn: &mut Vec<f32>| -> Option<(Vec<f32>, Vec<f32>)> {
                match w {
                    Some(w) => {
                        let (y, post, comb) = hc_pre(&self.mhc, w, norm, x, t);
                        *hn = y;
                        Some((post, comb))
                    }
                    None => {
                        rmsnorm_f32w_rows(x, h, norm, eps, hn);
                        None
                    }
                }
            };
            let post = |x: &mut [f32], o: &[f32], mix: Option<(Vec<f32>, Vec<f32>)>| match mix {
                Some((post, comb)) => hc_post(&self.mhc, x, o, &post, &comb, t),
                None => add_inplace(x, o),
            };
            let mix = pre(layer.hc.as_ref().map(|p| &p.0), &layer.ln_in, x, &mut hn);
            let mut o = vec![0f32; t * h];
            let looped_at = region.as_ref().filter(|r| r.contains(&l)).map(|r| l - r.start);
            if cycle > 0 {
                // A later cycle: cycle 0's choice over cycle 0's cache of this layer (the slot
                // `cycle * layers` before), and this slot's own keys in the window.
                let lp = lp.expect("cycles only in a loop");
                let back = cycle * lp.layers;
                let (before, own) = sess.layers.split_at_mut(k);
                let (Attn::Mla(a), LayerState::Mla(st), LayerState::Mla(prev)) = (&layer.attn, &mut own[0], &before[k - back]) else {
                    unreachable!("session of another model")
                };
                let mut csel = loop_sel[looped_at.expect("a looped layer")].clone();
                let later = Later {
                    prev: Some(prev),
                    window: lp.window,
                };
                self.mla_forward(a, &hn, t, start, st, &mut csel, Some(later), (&cos, &sin), &mut o);
            } else {
                match (&layer.attn, &mut sess.layers[k]) {
                    (Attn::Kda(k), LayerState::Kda { conv, s }) => self.kda_forward(k, &hn, t, conv, s, &mut o),
                    (Attn::Mla(a), LayerState::Mla(st)) => self.mla_forward(a, &hn, t, start, st, sel, None, (&cos, &sin), &mut o),
                    _ => unreachable!("session of another model"),
                }
                if looped_at.is_some() {
                    loop_sel.push(sel.clone());
                }
            }
            post(x, &o, mix);
            point(2 * slot + 1, x);
            let mix = pre(layer.hc.as_ref().map(|p| &p.1), &layer.ln_post, x, &mut hn);
            o.fill(0.0);
            let hook = iv.as_ref().and_then(|s| s.hook(slot, start));
            match &layer.ffn {
                Ffn::Dense(m) => self.mlp_forward(m, &hn, t, &mut o, hook.as_ref()),
                Ffn::Moe(m) => {
                    let need = |ids: &[usize]| {
                        if let Some(s) = &self.stream {
                            s.need_parts(i, ids)
                        }
                    };
                    let need: NeedExperts = self.stream.as_ref().map(|_| &need as &dyn Fn(&[usize]));
                    self.moe_forward(m, &hn, t, &mut o, need, hook.as_ref());
                }
            }
            post(x, &o, mix);
            point(2 * slot + 2, x);
            if let Some(r) = &region
                && l + 1 == r.end
            {
                // (After the layer's point: what a hook there sees is the layer's output.)
                let (x0, beta) = cycle_in.take().expect("a cycle's input");
                looped::damp(x, &x0, &beta, h);
            }
        }
        capture(self.first_slot + self.slots.len(), x);
        sess.pos += t;
    }

    fn act(&self) -> Act {
        if self.cfg.swiglu_limit > 0.0 {
            Act::SiluClamp(self.cfg.swiglu_limit as f32)
        } else {
            Act::Silu
        }
    }

    /// A dense MLP: `down(silu(gate x) * up x)` with the clamp.
    fn mlp_forward(&self, m: &Mlp, x: &[f32], t: usize, y: &mut [f32], hook: Option<&NeuronHook>) {
        let (h, mi) = (self.cfg.hidden_size, m.inter);
        let mut g = vec![0f32; t * mi];
        let mut u = vec![0f32; t * mi];
        linear_multi(&mut [(&m.gate, mi, &mut g[..]), (&m.up, mi, &mut u[..])], h, x, t);
        self.act().apply(&mut g, &mut u);
        if let Some(k) = hook.filter(|k| k.edits(Target::Mlp)) {
            k.apply(Target::Mlp, &mut g, mi);
        }
        linear(&m.down, h, mi, &g, t, y);
    }

    /// Routes each token (sigmoid scores, the top k of score plus bias, renormalized and scaled)
    /// and runs the routed and shared experts.
    fn moe_forward(&self, m: &Moe, x: &[f32], t: usize, y: &mut [f32], need: NeedExperts, hook: Option<&NeuronHook>) {
        let c = &self.cfg;
        let h = c.hidden_size;
        let shared = crate::moe::Shared {
            gate: &m.shared.gate,
            up: &m.shared.up,
            down: &m.shared.down,
            inter: m.shared.inter,
            act: self.act(),
            hook: hook.filter(|k| k.edits(Target::Shared)),
            scale: None,
        };
        let ne = m.experts.n_experts();
        let mut logits = vec![0f32; t * ne];
        crate::moe::router_logits(&m.router, x, h, t, &mut logits);
        let routes: Vec<_> = logits
            .chunks(ne)
            .map(|lg| route_sigmoid(lg, &m.bias, m.experts.top_k, c.routed_scaling_factor as f32))
            .collect();
        // Experts repacked when routed to: the pass holds those it routes to until it ends, and
        // the streamer reads the stored bytes of those to be repacked.
        let Some((pool, g)) = &m.lazy else {
            m.experts.forward(x, t, h, &routes, y, need, hook, Some(&shared));
            return;
        };
        let lease = pool.lease();
        let fetch = |missing: &[usize]| {
            if let Some(f) = need {
                f(missing)
            }
        };
        let ready = |ids: &[usize]| lease.ensure(*g, ids, &fetch);
        m.experts.forward(x, t, h, &routes, y, Some(&ready), hook, Some(&shared));
    }

    /// KDA linear attention over `xa` (`[t, H]`, the normed block input) into `out`, updating
    /// the convolution history `conv` and the heads' states `s`.
    fn kda_forward(&self, a: &Kda, xa: &[f32], t: usize, conv: &mut Vec<f32>, s: &mut [f32], out: &mut [f32]) {
        let c = &self.cfg;
        let (h, nh, d, kn) = (c.hidden_size, c.kda_heads, c.kda_head_dim, c.kda_kernel);
        let w = nh * d;
        let (mut q, mut k, mut v) = (vec![0f32; t * w], vec![0f32; t * w], vec![0f32; t * w]);
        let (mut fa, mut ga, mut beta) = (vec![0f32; t * d], vec![0f32; t * d], vec![0f32; t * nh]);
        linear_multi(
            &mut [
                (&a.q, w, &mut q[..]),
                (&a.k, w, &mut k[..]),
                (&a.v, w, &mut v[..]),
                (&a.f_a, d, &mut fa[..]),
                (&a.g_a, d, &mut ga[..]),
                (&a.b, nh, &mut beta[..]),
            ],
            h,
            xa,
            t,
        );
        let (mut g, mut gate) = (vec![0f32; t * w], vec![0f32; t * w]);
        linear(&a.f_b, w, d, &fa, t, &mut g);
        linear(&a.g_b, w, d, &ga, t, &mut gate);
        let _timer = prof::start(Cat::Attention);
        // The causal depthwise convolution over `q | k | v` (history first), then SiLU.
        let cw = 3 * w;
        let hist = kn - 1;
        let mut seq = std::mem::take(conv);
        seq.reserve(t * cw);
        for ti in 0..t {
            seq.extend_from_slice(&q[ti * w..(ti + 1) * w]);
            seq.extend_from_slice(&k[ti * w..(ti + 1) * w]);
            seq.extend_from_slice(&v[ti * w..(ti + 1) * w]);
        }
        let mut mixed = vec![0f32; t * cw];
        for_chunks(&mut mixed, cw, t > 1, |ti, row| {
            for j in 0..kn {
                let src = &seq[(ti + j) * cw..(ti + j + 1) * cw];
                let wj = &a.conv[j * cw..(j + 1) * cw];
                for ((o, &x), &wv) in row.iter_mut().zip(src).zip(wj) {
                    *o += wv * x;
                }
            }
            for o in row.iter_mut() {
                *o *= sigmoid(*o);
            }
        });
        *conv = seq[t * cw..].to_vec();
        debug_assert_eq!(conv.len(), hist * cw);
        // The decay (log space) per key channel and the write strength per head.
        let lower = c.kda_lower_bound.map(|b| b as f32);
        for_chunks(&mut g, w, t > 1, |_, row| {
            for (i, x) in row.iter_mut().enumerate() {
                let r = a.rate[i / d];
                let z = *x + a.dt_bias[i];
                *x = match lower {
                    Some(lb) => lb * sigmoid(r * z),
                    None => -r * if z > 20.0 { z } else { z.exp().ln_1p() },
                };
            }
        });
        beta.iter_mut().for_each(|b| *b = sigmoid(*b));
        // The delta rule, head by head over the tokens: `S <- S diag(decay) (rows = key
        // channels)`, `S += k (beta (v - S^T k))^T`, read `S^T q`.
        let scale = (d as f32).powf(-0.5);
        let eps = c.rms_norm_eps as f32;
        let mut att = vec![0f32; nh * t * d];
        let sp = SendPtr(s.as_mut_ptr());
        for_chunks(&mut att, t * d, nh > 1, |hh, oh| {
            // SAFETY: each head has its own state block.
            let st = unsafe { std::slice::from_raw_parts_mut(sp.get().add(hh * d * d), d * d) };
            let (mut qn, mut kk) = (vec![0f32; d], vec![0f32; d]);
            let mut delta = vec![0f32; d];
            for ti in 0..t {
                let at = ti * w + hh * d;
                let qr = &mixed[ti * cw + hh * d..ti * cw + (hh + 1) * d];
                let kr = &mixed[ti * cw + w + hh * d..ti * cw + w + (hh + 1) * d];
                let vr = &mixed[ti * cw + 2 * w + hh * d..ti * cw + 2 * w + (hh + 1) * d];
                let qs = scale / (dot(qr, qr) + 1e-6).sqrt();
                let ks = 1.0 / (dot(kr, kr) + 1e-6).sqrt();
                for i in 0..d {
                    qn[i] = qr[i] * qs;
                    kk[i] = kr[i] * ks;
                }
                // kv_mem = (decayed S)^T k
                delta.fill(0.0);
                for (i, row) in st.chunks_mut(d).enumerate() {
                    scale_inplace(row, g[at + i].exp());
                    axpy(&mut delta, kk[i], row);
                }
                let b = beta[ti * nh + hh];
                for (dv, &x) in delta.iter_mut().zip(vr) {
                    *dv = (x - *dv) * b;
                }
                let o = &mut oh[ti * d..(ti + 1) * d];
                for (i, row) in st.chunks_mut(d).enumerate() {
                    axpy(row, kk[i], &delta);
                    axpy(o, qn[i], row);
                }
                // The read, RMS-normed and gated.
                let gr = &gate[at..at + d];
                let r = 1.0 / (dot(o, o) / d as f32 + eps).sqrt();
                for ((x, &wn), &gv) in o.iter_mut().zip(&a.o_norm).zip(gr) {
                    *x = *x * r * wn * sigmoid(gv);
                }
            }
        });
        // [nh][t][d] -> [t][nh * d]
        let mut y = vec![0f32; t * w];
        for hh in 0..nh {
            for ti in 0..t {
                y[ti * w + hh * d..ti * w + (hh + 1) * d].copy_from_slice(&att[(hh * t + ti) * d..(hh * t + ti + 1) * d]);
            }
        }
        drop(_timer);
        linear(&a.o, h, w, &y, t, out);
    }

    /// MLA attention over `xa` (`[t, H]`, the normed block input) into `out`. `sel` holds the
    /// previous indexer layer's choice (replaced on layers with an indexer). With `later` (a
    /// later cycle of GLM-5.4's loop) no indexer runs: `sel` (cycle 0's choice) picks keys of
    /// cycle 0's cache, and the window of the slot's own keys joins them in one softmax.
    #[allow(clippy::too_many_arguments)]
    fn mla_forward(
        &self,
        a: &Mla,
        xa: &[f32],
        t: usize,
        start: usize,
        st: &mut MlaState,
        sel: &mut Selection,
        later: Option<Later>,
        rope: (&[f32], &[f32]),
        out: &mut [f32],
    ) {
        let c = &self.cfg;
        let (h, nh, lat, vd, ql) = (c.hidden_size, c.num_attention_heads, c.kv_lora_rank, c.v_head_dim, c.q_lora_rank);
        let (dn, dr) = (c.qk_nope_head_dim, c.qk_rope_head_dim);
        let qk = dn + dr;
        let eps = c.latent_norm_eps as f32;
        let (cos, sin) = rope;
        let half = dr / 2;
        let par = t > 1;
        let (ni, d, r) = (c.index_n_heads, c.index_head_dim, c.index_kpool);

        let mut qa = vec![0f32; t * ql];
        let mut kv = vec![0f32; t * (lat + dr)];
        let ix = a.indexer.as_ref().filter(|_| later.is_none());
        let mut ik = vec![0f32; if ix.is_some() { t * d } else { 0 }];
        let mut iw = vec![0f32; if ix.is_some() { t * ni } else { 0 }];
        let pool = ix.and_then(|i| i.pool.as_ref());
        let mut ig = vec![0f32; if pool.is_some() { t * d } else { 0 }];
        {
            let mut jobs: Vec<(&Lin, usize, &mut [f32])> = vec![(&a.q_a, ql, &mut qa[..]), (&a.kv_a, lat + dr, &mut kv[..])];
            if let Some(ix) = ix {
                jobs.push((&ix.wk, d, &mut ik[..]));
                jobs.push((&ix.proj, ni, &mut iw[..]));
            }
            if let Some(p) = pool {
                jobs.push((&p.gate, d, &mut ig[..]));
            }
            linear_multi(&mut jobs, h, xa, t);
        }
        rmsnorm_f32w_rows_inplace(&mut qa, ql, &a.q_norm, eps);
        let mut q = vec![0f32; t * nh * qk];
        linear(&a.q_b, nh * qk, ql, &qa, t, &mut q);
        if dr > 0 {
            for_chunks(&mut q, qk, par, |i, qh| {
                let ti = i / nh;
                apply_rope_interleaved(&mut qh[dn..], &cos[ti * half..(ti + 1) * half], &sin[ti * half..(ti + 1) * half]);
            });
        }

        // The latent cache: normed latent and rotated rotary key per token.
        for ti in 0..t {
            let row = &mut kv[ti * (lat + dr)..(ti + 1) * (lat + dr)];
            let (cl, kr) = row.split_at_mut(lat);
            rmsnorm_f32w_inplace(cl, &a.kv_norm, eps);
            if dr > 0 {
                apply_rope_interleaved(kr, &cos[ti * half..(ti + 1) * half], &sin[ti * half..(ti + 1) * half]);
            }
            st.lat.extend_from_slice(cl);
            st.rot.extend_from_slice(kr);
        }

        // The indexer: its keys (pooled for GLM-5.3-Flash) join its cache, and each query that
        // sees more than `index_topk / r` of them gets its best.
        // (GLM-5.4's indexer rotates its keys and queries: `hadamard`.)
        let rotate = c.looped.is_some();
        if let Some(ix) = ix {
            layer_norm_rows(&mut ik, d, &ix.k_norm.0, &ix.k_norm.1, INDEX_NORM_EPS);
            if dr > 0 || rotate {
                for_chunks(&mut ik, d, par, |ti, kh| {
                    apply_rope_interleaved(&mut kh[..dr], &cos[ti * half..(ti + 1) * half], &sin[ti * half..(ti + 1) * half]);
                    if rotate {
                        hadamard(kh);
                    }
                });
            }
            match pool {
                None => st.keys.extend_from_slice(&ik),
                Some(p) => {
                    for ti in 0..t {
                        st.pend_k.extend_from_slice(&ik[ti * d..(ti + 1) * d]);
                        st.pend_g.extend_from_slice(&ig[ti * d..(ti + 1) * d]);
                        if st.pend_k.len() == r * d {
                            // Per channel: a softmax over the pool's tokens of gate + bias.
                            let base = st.keys.len();
                            st.keys.resize(base + d, 0.0);
                            for ch in 0..d {
                                let lg = |j: usize| st.pend_g[j * d + ch] + p.ape[j * d + ch];
                                let m = (0..r).map(lg).fold(f32::NEG_INFINITY, f32::max);
                                let (mut tot, mut acc) = (0f32, 0f32);
                                for j in 0..r {
                                    let e = (lg(j) - m).exp();
                                    tot += e;
                                    acc += e * st.pend_k[j * d + ch];
                                }
                                st.keys[base + ch] = acc / tot;
                            }
                            st.pend_k.clear();
                            st.pend_g.clear();
                        }
                    }
                }
            }
            let units = c.index_topk / r;
            let rows: Vec<usize> = (0..t).filter(|&i| (start + i + 1) / r > units).collect();
            *sel = vec![None; t];
            if !rows.is_empty() {
                let _timer = prof::start(Cat::Attention);
                let mut iq = vec![0f32; t * ni * d];
                linear(&ix.wq, ni * d, ql, &qa, t, &mut iq);
                if dr > 0 || rotate {
                    for_chunks(&mut iq, d, par, |i, qh| {
                        let ti = i / ni;
                        apply_rope_interleaved(&mut qh[..dr], &cos[ti * half..(ti + 1) * half], &sin[ti * half..(ti + 1) * half]);
                        if rotate {
                            hadamard(qh);
                        }
                    });
                }
                let ws = (d as f32).powf(-0.5) * (ni as f32).powf(-0.5);
                let keys = &st.keys;
                let sp = SendSel(sel.as_mut_ptr());
                crate::pool::run(rows.len(), &|ri| {
                    let i = rows[ri];
                    let p = start + i;
                    let nv = (p + 1) / r;
                    let mut s = vec![0f32; nv];
                    for (u, o) in s.iter_mut().enumerate() {
                        let key = &keys[u * d..(u + 1) * d];
                        let mut acc = 0f32;
                        for hh in 0..ni {
                            acc += iw[i * ni + hh] * dot(&iq[(i * ni + hh) * d..(i * ni + hh + 1) * d], key).max(0.0);
                        }
                        *o = acc * ws;
                    }
                    let mut list: Vec<u32> = Vec::with_capacity(units * r + r);
                    for u in top_positions(&s, units) {
                        list.extend((u * r as u32)..((u + 1) * r as u32));
                    }
                    // The tokens of the incomplete pool at the query's end.
                    list.extend((nv * r) as u32..=p as u32);
                    // SAFETY: each task writes its own query's slot.
                    unsafe { *sp.get().add(i) = Some(list) };
                });
            }
        } else if sel.len() != t {
            // (Checked at load: a shared layer follows a layer with an indexer.)
            *sel = vec![None; t];
        }

        // Scores against the latent (`kv_b` absorbed): each head's non-rotary query mapped onto
        // the latent, the attended latent mapped onto the value.
        let _timer = prof::start(Cat::Attention);
        let mut qn = vec![0f32; t * dn];
        let mut qlat = vec![0f32; nh * t * lat];
        for hh in 0..nh {
            for ti in 0..t {
                qn[ti * dn..(ti + 1) * dn].copy_from_slice(&q[(ti * nh + hh) * qk..(ti * nh + hh) * qk + dn]);
            }
            linear(&a.k_b[hh], lat, dn, &qn, t, &mut qlat[hh * t * lat..(hh + 1) * t * lat]);
        }
        let scale = (qk as f32).powf(-0.5);
        let mut acc = vec![0f32; nh * t * lat];
        // The cache the selection is of (a later cycle's: cycle 0's), and a later cycle's own.
        let (clat, crot) = match later.as_ref().and_then(|l| l.prev) {
            Some(p) => (&p.lat, &p.rot),
            None => (&st.lat, &st.rot),
        };
        let own = later.as_ref().filter(|l| l.prev.is_some()).map(|l| (&st.lat, &st.rot, l.window));
        let sel = &*sel;
        for_chunks(&mut acc, lat, true, |task, o| {
            let (hh, i) = (task / t, task % t);
            let ql = &qlat[task * lat..(task + 1) * lat];
            let qr = &q[(i * nh + hh) * qk + dn..(i * nh + hh + 1) * qk];
            let score = |lats: &[f32], rots: &[f32], j: usize| {
                let mut s = dot(ql, &lats[j * lat..(j + 1) * lat]);
                if dr > 0 {
                    s += dot(qr, &rots[j * dr..(j + 1) * dr]);
                }
                s * scale
            };
            let p = start + i;
            let mut s: Vec<f32> = match &sel[i] {
                Some(list) => list.iter().map(|&j| score(clat, crot, j as usize)).collect(),
                None => (0..=p).map(|j| score(clat, crot, j)).collect(),
            };
            let n0 = s.len();
            let win = own.map_or(0..0, |(_, _, w)| (p + 1).saturating_sub(w)..p + 1);
            if let Some((olat, orot, _)) = own {
                s.extend(win.clone().map(|j| score(olat, orot, j)));
            }
            let m = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut tot = 0f32;
            for v in s.iter_mut() {
                *v = (*v - m).exp();
                tot += *v;
            }
            let inv = 1.0 / tot;
            match &sel[i] {
                Some(list) => {
                    for (&j, &w) in list.iter().zip(&s) {
                        axpy(o, w * inv, &clat[j as usize * lat..(j as usize + 1) * lat]);
                    }
                }
                None => {
                    for (j, &w) in s[..n0].iter().enumerate() {
                        axpy(o, w * inv, &clat[j * lat..(j + 1) * lat]);
                    }
                }
            }
            if let Some((olat, _, _)) = own {
                for (j, &w) in win.zip(&s[n0..]) {
                    axpy(o, w * inv, &olat[j * lat..(j + 1) * lat]);
                }
            }
        });
        let mut att = vec![0f32; t * nh * vd];
        let mut vh = vec![0f32; t * vd];
        for hh in 0..nh {
            linear(&a.v_b[hh], vd, lat, &acc[hh * t * lat..(hh + 1) * t * lat], t, &mut vh);
            for ti in 0..t {
                att[(ti * nh + hh) * vd..(ti * nh + hh + 1) * vd].copy_from_slice(&vh[ti * vd..(ti + 1) * vd]);
            }
        }
        drop(_timer);
        linear(&a.o, h, nh * vd, &att, t, out);
    }
}

/// GLM-5.4's MRoPE axes (`compute_mrope_axes`): rotary pair `j` takes axis `j % 3` (time,
/// height, width), skipping axes whose section is used up.
fn mrope_axes(sections: [usize; 3]) -> Vec<u8> {
    let mut rem = sections;
    let mut out = Vec::with_capacity(sections.iter().sum());
    for j in 0..sections.iter().sum::<usize>() {
        let mut ax = j % 3;
        while rem[ax] == 0 {
            ax = (ax + 1) % 3;
        }
        out.push(ax as u8);
        rem[ax] -= 1;
    }
    out
}

/// The mean of a token's residual copies `x` (`[n * H]`) into `y` (`[H]`).
fn mean_copies(x: &[f32], y: &mut [f32]) {
    let h = y.len();
    let n = x.len() / h;
    y.copy_from_slice(&x[..h]);
    for k in 1..n {
        add_inplace(y, &x[k * h..(k + 1) * h]);
    }
    if n > 1 {
        scale_inplace(y, 1.0 / n as f32);
    }
}

impl crate::generate::TextLm for Glm5Model<'_> {
    type Sess = Glm5Session;
    fn new_session(&self) -> Glm5Session {
        Glm5Model::new_session(self)
    }
    fn hidden_size(&self) -> usize {
        self.cfg.hidden_size
    }
    /// The layers run (GLM-5.4: its looped region once per cycle).
    fn n_layers(&self) -> usize {
        self.cfg.slots()
    }
    fn iv_state<'s>(&self, sess: &'s mut Glm5Session) -> Option<&'s mut crate::intervene::State> {
        Some(&mut sess.iv)
    }
    fn session_len(&self, sess: &Glm5Session) -> usize {
        sess.pos
    }
    /// No decode plan on any device: a prompt's long passes are what the device computes of
    /// this model (their matrix products and routed experts), and what its self-check compares
    /// ([`crate::devcheck`]; docs/platforms.md has each family's figures).
    fn products_checked(&self) -> bool {
        true
    }
    fn cuts_prompts(&self, sess: &Glm5Session) -> bool {
        sess.checkpointable()
    }
    fn forward_hidden_mm(&self, sess: &mut Glm5Session, tokens: &[u32], mm: &[(usize, &[f32])]) -> Vec<f32> {
        self.forward_mm(sess, tokens, mm, &[], &mut Vec::new())
    }
    fn add_vision_span(&self, sess: &mut Glm5Session, start: usize, gh: usize, gw: usize) {
        sess.add_vision_span(start, gh, gw)
    }
    /// A prompt chunk nothing reads the hidden states of: the front of a split model does not
    /// wait for the worker's half of it, and reads the last token's row alone of the last one.
    fn prefill_hidden(&self, sess: &mut Glm5Session, tokens: &[u32], mm: &[(usize, &[f32])], last: bool) -> Vec<f32> {
        if self.is_front() && mm.is_empty() {
            let want = if last { crate::split::Rows::Last } else { crate::split::Rows::None };
            return self.split_pass(sess, tokens, false, want).rows;
        }
        self.forward_mm(sess, tokens, mm, &[], &mut Vec::new())
    }
    fn logits(&self, hidden: &[f32], t: usize) -> Vec<f32> {
        Glm5Model::logits(self, hidden, t)
    }
    fn forward(&self, sess: &mut Glm5Session, tokens: &[u32]) -> Vec<f32> {
        Glm5Model::forward(self, sess, tokens)
    }
}

/// Runtime interventions (`crate::intervene`): the residual points around every layer (on the
/// copies for GLM-5.3-Flash), and as neurons the input of `down_proj` of each layer's dense MLP
/// (`Target::Mlp`), shared expert (`Target::Shared`) and routed experts (`Target::Expert`,
/// before the routing weight).
impl crate::intervene::Host for Glm5Model<'_> {
    /// The layers run: GLM-5.4's looped layers are one per cycle, with the same neurons.
    fn n_layers(&self) -> usize {
        self.cfg.slots()
    }
    fn hidden(&self) -> usize {
        self.cfg.hidden_size
    }
    fn mlp_inter(&self, layer: usize, target: Target) -> Option<usize> {
        let layer = self.slot_layer(layer)?;
        match (&self.layers.get(layer)?.ffn, target) {
            (Ffn::Dense(m), Target::Mlp) => Some(m.inter),
            (Ffn::Moe(m), Target::Shared) => Some(m.shared.inter),
            (Ffn::Moe(m), Target::Expert(e)) if e < m.experts.n_experts() => Some(m.experts.inter),
            _ => None,
        }
    }
    fn down_column(&self, layer: usize, target: Target, n: usize) -> Vec<f32> {
        let layer = self.slot_layer(layer).expect("a slot of the model's");
        let (down, inter) = match (&self.layers[layer].ffn, target) {
            (Ffn::Dense(m), _) => (&m.down, m.inter),
            (Ffn::Moe(m), Target::Expert(e)) => (&m.experts.down[e], m.experts.inter),
            (Ffn::Moe(m), _) => (&m.shared.down, m.shared.inter),
        };
        let mut one = vec![0f32; inter];
        one[n] = 1.0;
        let h = self.cfg.hidden_size;
        let mut y = vec![0f32; h];
        // A streamed checkpoint reads the layer (and the routed expert) as a pass would.
        let _unit = crate::stream::enter(&self.stream, layer);
        let fetch = |ids: &[usize]| {
            if let Some(s) = &self.stream {
                s.need_parts(layer, ids);
            }
        };
        let lease = match (&self.layers[layer].ffn, target) {
            (Ffn::Moe(Moe { lazy: Some((pool, g)), .. }), Target::Expert(e)) => {
                let l = pool.lease();
                l.ensure(*g, &[e], &fetch);
                Some(l)
            }
            (_, Target::Expert(e)) => {
                fetch(&[e]);
                None
            }
            _ => None,
        };
        linear(down, h, inter, &one, 1, &mut y);
        drop(lease);
        y
    }
}

/// What a speculative decoder needs of its target. GLM-5.3-Flash's recurrent layers cannot go
/// back to an earlier position, so no draft is offered for it (`truncate` then panics).
impl crate::dspark::Target for Glm5Model<'_> {
    fn forward_feats(
        &self,
        sess: &mut Glm5Session,
        tokens: &[u32],
        mm: &[(usize, &[f32])],
        layers: &[usize],
        feats: &mut Vec<f32>,
    ) -> Vec<f32> {
        self.forward_mm(sess, tokens, mm, layers, feats)
    }
    fn embed_row(&self, token: u32, out: &mut [f32]) {
        Glm5Model::embed_row(self, token, out)
    }
    fn head_raw(&self, hidden: &[f32], t: usize) -> Vec<f32> {
        self.logits(hidden, t)
    }
    fn vocab_size(&self) -> usize {
        self.cfg.vocab_size
    }
    fn truncate(&self, sess: &mut Glm5Session, len: usize) {
        assert!(
            sess.truncate(len),
            "GLM-5.3-Flash: the recurrent layers cannot go back to an earlier position"
        );
    }
}

/// Tiny random checkpoints of the family, for its tests and the device tests
/// (`tests/cuda_products_check.rs`, `tests/metal_products_check.rs`).
#[doc(hidden)]
pub mod tiny {
    use super::*;

    /// A deterministic uniform generator in [-1, 1).
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        }
    }

    /// Writes a tiny random checkpoint in the release's naming (float32): GLM-5.3-Flash (KDA and
    /// MLA layers, one of them sharing the previous layer's choice, hyper-connections, pools of
    /// 2) or GLM-5.3 (rotary MLA, a shared layer); returns its config.
    pub fn tiny_checkpoint(dir: &std::path::Path, flash: bool, topk: usize) -> Glm5Config {
        tiny_checkpoint_vocab(dir, flash, topk, 32)
    }

    /// [`tiny_checkpoint`] with a vocabulary of `vocab` tokens.
    pub fn tiny_checkpoint_vocab(dir: &std::path::Path, flash: bool, topk: usize, vocab: usize) -> Glm5Config {
        tiny_checkpoint_with(dir, flash, topk, vocab, serde_json::json!({}))
    }

    /// The special tokens of [`write_engine_model_with`]'s tokenizer, after its 256 bytes.
    pub const SPECIAL: [&str; 9] = [
        "<|endoftext|>",
        "[gMASK]",
        "<sop>",
        "<|system|>",
        "<|user|>",
        "<|assistant|>",
        "<|observation|>",
        "<think>",
        "</think>",
    ];

    /// The tiny model of the config with `over` (the widths a device's kernels take) as a
    /// folder the engine loads: its checkpoint, `config.json`, a byte tokenizer with the chat
    /// format's tokens and `generation_config.json`.
    pub fn write_engine_model_with(dir: &std::path::Path, flash: bool, over: serde_json::Value) -> Glm5Config {
        let c = tiny_checkpoint_with(dir, flash, 4, 256 + SPECIAL.len(), over);
        let tok = crate::inkling::tiny::byte_tokenizer(&SPECIAL, 256);
        std::fs::write(dir.join("tokenizer.json"), serde_json::to_vec(&tok).unwrap()).unwrap();
        std::fs::write(dir.join("generation_config.json"), r#"{"eos_token_id": 256}"#).unwrap();
        c
    }

    /// The config overrides of a tiny GLM-5.4 (for [`tiny_checkpoint_with`]): a layer before
    /// the loop, two looped layers run twice, a layer after, a window of 4, an MTP layer.
    pub fn tiny_loop_config() -> serde_json::Value {
        serde_json::json!({
            "model_type": "glm_loop_text", "num_hidden_layers": 4,
            "layer_types": ["indexed_attention", "indexed_attention", "indexed_attention", "indexed_attention"],
            "indexer_types": ["full", "shared", "full", "full"],
            "loop_prelude_layers": 1, "loop_layers": 2, "loop_cycles": 2, "loop_coda_layers": 1,
            "loop_swa_window": 4, "num_nextn_predict_layers": 1, "dtype": "float32",
            "qk_rope_head_dim": 6, "rope_parameters": {"rope_theta": 10000.0, "mrope_section": [1, 1, 1]},
        })
    }

    /// [`write_engine_model_with`] of a tiny GLM-5.4 ([`tiny_loop_config`], then `over`).
    pub fn write_engine_loop_model_with(dir: &std::path::Path, over: serde_json::Value) -> Glm5Config {
        let mut j = tiny_loop_config();
        for (k, v) in over.as_object().unwrap() {
            j[k.as_str()] = v.clone();
        }
        write_engine_model_with(dir, false, j)
    }

    /// [`tiny_checkpoint_vocab`] of the config with `over`.
    pub fn tiny_checkpoint_with(dir: &std::path::Path, flash: bool, topk: usize, vocab: usize, over: serde_json::Value) -> Glm5Config {
        let kinds: &[&str] = if flash {
            &["linear_attention", "indexed_attention", "indexed_attention", "linear_attention"]
        } else {
            &["indexed_attention"; 3]
        };
        let full: Vec<&str> = (0..kinds.len()).map(|l| if l == 2 { "shared" } else { "full" }).collect();
        let mut j = serde_json::json!({
            "model_type": if flash { "glm5_next_text" } else { "glm_moe_dsa" },
            "hidden_size": 16, "num_hidden_layers": kinds.len(), "num_attention_heads": 2, "vocab_size": vocab,
            "intermediate_size": 24, "moe_intermediate_size": 8, "n_routed_experts": 4, "num_experts_per_tok": 2,
            "routed_scaling_factor": 1.5, "kv_lora_rank": 6, "q_lora_rank": 8, "qk_nope_head_dim": 4,
            "qk_rope_head_dim": if flash { 0 } else { 4 }, "v_head_dim": 4, "index_topk": topk, "index_head_dim": 8,
            "index_n_heads": 4, "layer_types": kinds, "indexer_types": full, "first_k_dense_replace": 1,
        });
        if flash {
            let o = j.as_object_mut().unwrap();
            o.insert("index_kpool".into(), 2.into());
            o.insert("swiglu_limit".into(), 0.5.into());
            o.insert("linear_num_heads".into(), 2.into());
            o.insert("linear_head_dim".into(), 4.into());
        }
        for (k, v) in over.as_object().unwrap() {
            j[k.as_str()] = v.clone();
        }
        let c = Glm5Config::from_json(&j).unwrap();
        let (h, nh, v, ql, lat) = (c.hidden_size, c.num_attention_heads, c.vocab_size, c.q_lora_rank, c.kv_lora_rank);
        let (ne, mi, hc) = (c.n_routed_experts, c.moe_intermediate_size, c.hc_mult);
        let (ni, di) = (c.index_n_heads, c.index_head_dim);
        let mut rng = Rng(0x61e5);
        let mut tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        // `scale` times uniform noise, plus `bias`.
        let mut add = |name: String, shape: &[usize], scale: f32, bias: f32| {
            let n: usize = shape.iter().product();
            let bytes = (0..n).flat_map(|_| (bias + scale * rng.next()).to_le_bytes()).collect();
            tensors.push((name, shape.to_vec(), bytes));
        };
        let mat = |fan_in: usize, gain: f32| gain * (3.0 / fan_in as f32).sqrt();
        let m = if flash { "model.language_model." } else { "model." };
        add(format!("{m}embed_tokens.weight"), &[v, h], 1.7, 0.0);
        add("lm_head.weight".into(), &[v, h], mat(h, 4.0), 0.0);
        add(format!("{m}norm.weight"), &[h], 0.2, 1.0);
        // GLM-5.4: the damp gates (the release's names), and the MTP layer after the others.
        if let Some(lp) = &c.looped {
            for cy in 0..lp.cycles {
                add(format!("loop_region_gate_1_{cy}.weight"), &[1, h], 0.5, 0.0);
                add(format!("loop_region_gate_1_{cy}.bias"), &[1], 1.0, 0.0);
            }
        }
        let n = c.num_hidden_layers;
        let orig = c.clone();
        let mut c = c;
        for _ in 0..c.mtp_layers {
            c.kda.push(false);
            c.sparse.push(true);
            c.indexer_full.push(true);
        }
        for l in 0..n + c.mtp_layers {
            let p = format!("{m}layers.{l}.");
            if l >= n {
                add(format!("{p}enorm.weight"), &[h], 0.2, 1.0);
                add(format!("{p}hnorm.weight"), &[h], 0.2, 1.0);
                add(format!("{p}eh_proj.weight"), &[h, 2 * h], mat(2 * h, 2.0), 0.0);
                add(format!("{p}shared_head.norm.weight"), &[h], 0.2, 1.0);
            }
            add(format!("{p}input_layernorm.weight"), &[h], 0.2, 1.0);
            add(format!("{p}post_attention_layernorm.weight"), &[h], 0.2, 1.0);
            if hc > 1 {
                let mix = (2 + hc) * hc;
                for part in ["attn", "ffn"] {
                    add(format!("{p}hc_{part}_fn"), &[mix, hc * h], mat(hc * h, 4.0), 0.0);
                    add(format!("{p}hc_{part}_base"), &[mix], 0.5, 0.0);
                    add(format!("{p}hc_{part}_scale"), &[3], 0.25, 0.75);
                }
            }
            let a = format!("{p}self_attn.");
            if c.kda[l] {
                let (kh, kd, kk) = (c.kda_heads, c.kda_head_dim, c.kda_kernel);
                let w = kh * kd;
                for n in ["q", "k", "v"] {
                    add(format!("{a}{n}_proj.weight"), &[w, h], mat(h, 2.0), 0.0);
                    add(format!("{a}{n}_conv1d.weight"), &[w, 1, kk], 0.6, 0.0);
                }
                add(format!("{a}f_a_proj.weight"), &[kd, h], mat(h, 2.0), 0.0);
                add(format!("{a}f_b_proj.weight"), &[w, kd], mat(kd, 2.0), 0.0);
                add(format!("{a}dt_bias"), &[w], 0.5, 0.0);
                add(format!("{a}A_log"), &[kh], 1.0, 0.0);
                add(format!("{a}b_proj.weight"), &[kh, h], mat(h, 2.0), 0.0);
                add(format!("{a}g_a_proj.weight"), &[kd, h], mat(h, 2.0), 0.0);
                add(format!("{a}g_b_proj.weight"), &[w, kd], mat(kd, 2.0), 0.0);
                add(format!("{a}o_norm.weight"), &[kd], 0.2, 1.0);
                add(format!("{a}o_proj.weight"), &[h, w], mat(w, 1.0), 0.0);
            } else {
                let (dn, dr, vd) = (c.qk_nope_head_dim, c.qk_rope_head_dim, c.v_head_dim);
                add(format!("{a}q_a_proj.weight"), &[ql, h], mat(h, 2.0), 0.0);
                add(format!("{a}q_a_layernorm.weight"), &[ql], 0.2, 1.0);
                add(format!("{a}q_b_proj.weight"), &[nh * (dn + dr), ql], mat(ql, 3.0), 0.0);
                add(format!("{a}kv_a_proj_with_mqa.weight"), &[lat + dr, h], mat(h, 2.0), 0.0);
                add(format!("{a}kv_a_layernorm.weight"), &[lat], 0.2, 1.0);
                add(format!("{a}kv_b_proj.weight"), &[nh * (dn + vd), lat], mat(lat, 3.0), 0.0);
                add(format!("{a}o_proj.weight"), &[h, nh * vd], mat(nh * vd, 1.0), 0.0);
                if c.indexer_full[l] {
                    add(format!("{a}indexer.wq_b.weight"), &[ni * di, ql], mat(ql, 2.0), 0.0);
                    add(format!("{a}indexer.wk.weight"), &[di, h], mat(h, 2.0), 0.0);
                    add(format!("{a}indexer.k_norm.weight"), &[di], 0.2, 1.0);
                    add(format!("{a}indexer.k_norm.bias"), &[di], 0.2, 0.0);
                    add(format!("{a}indexer.weights_proj.weight"), &[ni, h], mat(h, 1.0), 0.0);
                    if c.index_kpool > 1 {
                        add(format!("{a}indexer.index_kpool_compress_ape"), &[c.index_kpool, di], 0.5, 0.0);
                        add(format!("{a}indexer.index_kpool_compress_gate"), &[di, h], mat(h, 2.0), 0.0);
                    }
                }
            }
            let mut mlp = |p: String, inter: usize| {
                add(format!("{p}gate_proj.weight"), &[inter, h], mat(h, 2.0), 0.0);
                add(format!("{p}up_proj.weight"), &[inter, h], mat(h, 2.0), 0.0);
                add(format!("{p}down_proj.weight"), &[h, inter], mat(inter, 1.0), 0.0);
            };
            if c.sparse[l] {
                for e in (0..ne).map(|e| format!("experts.{e}")).chain(["shared_experts".to_string()]) {
                    mlp(format!("{p}mlp.{e}."), mi);
                }
                add(format!("{p}mlp.gate.weight"), &[ne, h], mat(h, 3.0), 0.0);
                add(format!("{p}mlp.gate.e_score_correction_bias"), &[ne], 0.3, 0.0);
            } else {
                mlp(format!("{p}mlp."), c.intermediate_size);
            }
        }
        let mut head = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, shape, bytes) in tensors {
            let entry = serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [data.len(), data.len() + bytes.len()]});
            head.insert(name, entry);
            data.extend(bytes);
        }
        let mut head = serde_json::Value::Object(head).to_string();
        while !head.len().is_multiple_of(8) {
            head.push(' ');
        }
        let mut file = (head.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(head.as_bytes());
        file.extend(data);
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join("model.safetensors"), file).unwrap();
        std::fs::write(dir.join("config.json"), j.to_string()).unwrap();
        orig
    }
}

#[cfg(test)]
mod tests {
    use super::tiny::*;
    use super::*;

    #[test]
    fn names() {
        assert_eq!(
            gguf_name("blk.3.attn_k_b.weight", &[256, 512, 64], 45),
            Some(("model.layers.3.self_attn.k_b".into(), vec![64, 512, 256]))
        );
        assert_eq!(
            gguf_name("blk.0.ssm_conv1d_q.weight", &[4, 1, 8192], 45),
            Some(("model.layers.0.self_attn.q_conv1d.weight".into(), vec![8192, 1, 4]))
        );
        assert_eq!(
            gguf_name("blk.7.ffn_gate_exps.weight", &[4096, 2048, 288], 45),
            Some(("model.layers.7.mlp.experts.gate_proj".into(), vec![288, 2048, 4096]))
        );
        assert_eq!(
            gguf_name("blk.7.indexer_compressor_ape.weight", &[128, 4], 45)
                .map(|x| x.0)
                .as_deref(),
            Some("model.layers.7.self_attn.indexer.index_kpool_compress_ape")
        );
        assert_eq!(
            gguf_name("blk.0.ssm_a", &[64], 45).map(|x| x.0).as_deref(),
            Some("model.layers.0.self_attn.ssm_a")
        );
        // The MTP block of a file that carries one is not read.
        assert_eq!(gguf_name("blk.45.attn_q_a.weight", &[4096, 1536], 45), None);
        assert_eq!(
            gguf_name("output.weight", &[4096, 154880], 45).map(|x| x.1),
            Some(vec![154880, 4096])
        );
    }

    /// The fields of the releases' configs that decide the architecture.
    #[test]
    fn configs() {
        let n = 45;
        let types: Vec<&str> = (0..n)
            .map(|i| {
                if i % 4 == 3 {
                    "deepseek_sparse_attention"
                } else {
                    "linear_attention"
                }
            })
            .collect();
        let flash = serde_json::json!({
            "model_type": "glm5_next",
            "text_config": {
                "model_type": "glm5_next_text", "hidden_size": 4096, "num_hidden_layers": n, "num_attention_heads": 64,
                "vocab_size": 154880, "intermediate_size": 12288, "moe_intermediate_size": 2048, "n_routed_experts": 288,
                "num_experts_per_tok": 8, "kv_lora_rank": 512, "q_lora_rank": 1536, "qk_nope_head_dim": 256,
                "qk_rope_head_dim": 0, "v_head_dim": 256, "index_topk": 2048, "index_kpool": 4, "first_k_dense_replace": 3,
                "layer_types": types,
                "linear_attn_config": {"num_heads": 64, "head_dim": 128, "short_conv_kernel_size": 4, "gate_lower_bound": -5.0},
                "hc_mult": 4, "swiglu_limit": 10.0, "scoring_func": "sigmoid", "n_group": 1
            }
        });
        let c = Glm5Config::from_json(&flash).unwrap();
        assert_eq!((c.hc_mult, c.index_kpool, c.qk_head_dim(), c.kda_heads), (4, 4, 256, 64));
        assert_eq!(c.kda.iter().filter(|k| **k).count(), 34);
        assert_eq!(c.sparse.iter().filter(|s| **s).count(), 42);
        assert!(c.indexer_full.iter().all(|f| *f));
        assert_eq!(c.kda_lower_bound, Some(-5.0));
        assert_eq!(c.latent_norm_eps, c.rms_norm_eps);
        // GLM-5.3: no hyper-connections, no pools, an indexer every fourth layer after the first three.
        let dsa = serde_json::json!({
            "model_type": "glm_moe_dsa", "hidden_size": 6144, "num_hidden_layers": 78, "num_attention_heads": 64,
            "vocab_size": 154880, "intermediate_size": 12288, "n_routed_experts": 256, "kv_lora_rank": 512,
            "q_lora_rank": 2048, "qk_nope_head_dim": 192, "qk_rope_head_dim": 64, "v_head_dim": 256,
            "index_topk_freq": 4, "index_skip_topk_offset": 3, "rope_parameters": {"rope_theta": 8000000, "rope_type": "default"}
        });
        let c = Glm5Config::from_json(&dsa).unwrap();
        assert_eq!((c.hc_mult, c.index_kpool, c.qk_head_dim(), c.swiglu_limit), (1, 1, 256, 0.0));
        assert_eq!(c.indexer_full.iter().filter(|f| **f).count(), 21);
        assert!(c.kda.iter().all(|k| !*k));
        assert_eq!((c.rope_theta, c.latent_norm_eps), (8e6, 1e-6));
        // GLM-5.4 (the release's `text_config`, the lists left to their defaults).
        let g54 = serde_json::json!({
            "model_type": "glm_loop", "text_config": {
                "model_type": "glm_loop_text", "hidden_size": 6144, "num_hidden_layers": 78, "num_attention_heads": 64,
                "vocab_size": 154880, "intermediate_size": 12288, "n_routed_experts": 256, "kv_lora_rank": 512,
                "q_lora_rank": 2048, "qk_nope_head_dim": 192, "qk_rope_head_dim": 64, "v_head_dim": 256,
                "rms_norm_eps": 1e-5, "loop_prelude_layers": 26, "loop_layers": 28, "loop_cycles": 2,
                "loop_coda_layers": 24, "loop_swa_window": 128, "num_nextn_predict_layers": 1, "dtype": "bfloat16",
                "rope_parameters": {"mrope_section": [8, 12, 12], "rope_theta": 8000000, "rope_type": "default"}
            }
        });
        let c = Glm5Config::from_json(&g54).unwrap();
        assert_eq!(
            (c.slots(), c.mtp_layers, c.mrope_section, c.latent_norm_eps),
            (106, 1, Some([8, 12, 12]), 1e-5)
        );
        assert_eq!(c.indexer_full.iter().filter(|f| **f).count(), 21);
        assert!(Glm5Config::from_json(&serde_json::json!({"model_type": "llama"})).is_err());
    }

    /// Through the engine, with a tokenizer that has the chat format's tokens: a conversation of
    /// two turns and the second one again give the same tokens from the split model as from the
    /// whole one, and both go back to a checkpoint instead of reading the conversation again
    /// (the second turn's rendering of the first reply is not the tokens the model wrote).
    #[test]
    fn engine_chat_split_matches_whole() {
        use crate::engine::{Delta, Engine, EngineOptions, Flow, Message};
        use crate::split::{Worker, WorkerOptions};
        const KEY: &str = "link-key";
        let special = [
            "<|endoftext|>",
            "[gMASK]",
            "<sop>",
            "<|system|>",
            "<|user|>",
            "<|assistant|>",
            "<|observation|>",
            "<think>",
            "</think>",
        ];
        let dir = crate::testdir::path("glm5-engine");
        tiny_checkpoint_vocab(&dir, true, 4, 256 + special.len());
        let tok = crate::inkling::tiny::byte_tokenizer(&special, 256);
        std::fs::write(dir.join("tokenizer.json"), serde_json::to_vec(&tok).unwrap()).unwrap();
        std::fs::write(dir.join("generation_config.json"), r#"{"eos_token_id": 256}"#).unwrap();
        let mut o = WorkerOptions {
            listen: "127.0.0.1:0".into(),
            key: KEY.into(),
            log: false,
            ..Default::default()
        };
        // (Lib tests share one process-wide backend: the CPU.)
        o.engine.set("device", "cpu").unwrap();
        // (The cut by weight: wherever it falls, the tokens are the whole model's.)
        let w = Worker::start(dir.to_str().unwrap(), &o).unwrap();
        let mut quiet = |_: &Delta| Flow::Continue;
        let mut run = |split: bool| {
            let mut o = EngineOptions::default();
            o.set("device", "cpu").unwrap();
            if split {
                o.set("split", &w.addr().to_string()).unwrap();
                o.set("split_key", KEY).unwrap();
            }
            let mut e = Engine::load(dir.to_str().unwrap(), &o).unwrap();
            assert!(!split || e.info().layers == 4);
            e.config_mut().max_tokens = 24;
            let mut convo = vec![
                Message::system("You answer briefly. ".repeat(4)),
                Message::user("Hello there, what is the weather like today?"),
            ];
            let r1 = e.chat(&convo, &mut quiet).unwrap();
            convo.push(Message::assistant(r1.text.clone()));
            convo.push(Message::user("And tomorrow?"));
            let r2 = e.chat(&convo, &mut quiet).unwrap();
            // The same conversation again: back to the checkpoint before its last prompt token.
            let r3 = e.chat(&convo, &mut quiet).unwrap();
            (
                r1.tokens.clone(),
                r2.tokens.clone(),
                r3.tokens.clone(),
                [r1.stats.prompt_tokens, r2.stats.cached_tokens, r3.stats.cached_tokens],
            )
        };
        let (whole, split) = (run(false), run(true));
        assert_eq!(whole, split);
        assert!(!whole.0.is_empty() && !whole.1.is_empty());
        assert!(whole.3[1] > 0 && whole.3[2] > whole.3[1], "{:?}", whole.3);
        w.stop();
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A model split across two "machines" (a worker and a front in this process, over
    /// loopback) gives the bits of the whole one: the logits after a prompt read in chunks,
    /// after greedy steps, after a checkpoint and a cut back to it, the final hidden states of
    /// a pass, and two copies of a session going their own ways. GLM-5.3-Flash cut before a
    /// layer with an indexer, before one that reuses the choice made on the other side, and
    /// before a KDA layer; GLM-5.3 likewise. And going back to a checkpoint gives the bits of
    /// a session that never went further.
    #[test]
    fn split_matches_whole() {
        use crate::sampler::argmax;
        use crate::split::{Client, Worker, WorkerOptions};
        const KEY: &str = "link-key";
        let bits = |v: &[f32]| -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() };
        // (GLM-5.3-Flash, GLM-5.3, and GLM-5.4's loop: cut before or after its looped region.)
        for (flash, looped) in [(true, false), (false, false), (false, true)] {
            let dir = crate::testdir::path(&format!("glm5-split-{flash}-{looped}"));
            let cfg = if looped {
                tiny_checkpoint_with(&dir, false, 4, 32, tiny_loop_config())
            } else {
                tiny_checkpoint(&dir, flash, 4)
            };
            let files = ModelFiles::open(&dir, true).unwrap();
            let whole = Glm5Model::load(cfg.clone(), &files, Quant::Bf16).unwrap();
            let v = cfg.vocab_size as u32;
            let ids: Vec<u32> = (0..41).map(|i| (i * 7 + 3) % v).collect();
            // (Every output, the tokens the greedy steps chose.)
            let run = |m: &Glm5Model, rewind: bool| -> (Vec<Vec<u32>>, Vec<u32>) {
                let h = m.cfg.hidden_size;
                let (mut out, mut toks) = (Vec::new(), Vec::new());
                let mut s = m.new_session();
                let hs = crate::generate::prefill(m, &mut s, &ids, 16, &[]);
                let l = m.logits(&hs[hs.len() - h..], 1);
                out.push(bits(&l));
                let mut t = argmax(&l);
                for _ in 0..6 {
                    toks.push(t);
                    let l = m.forward(&mut s, &[t]);
                    t = argmax(&l);
                    out.push(bits(&l));
                }
                // A checkpoint, more tokens, back to it; then the greedy decode goes on.
                if rewind {
                    s.checkpoint(4);
                    let at = s.pos;
                    // (GLM-5.3 needs none: it goes back to any position.)
                    assert_eq!(s.has_checkpoint(at), flash);
                    for i in 0..5 {
                        m.forward(&mut s, &[(i * 5 + 1) % v]);
                    }
                    assert_eq!(
                        (s.reachable(at + 3), s.reachable(at - 1)),
                        if flash { (at, 0) } else { (at + 3, at - 1) }
                    );
                    s.cut_to(at).unwrap();
                    assert_eq!(s.pos, at);
                }
                for _ in 0..6 {
                    toks.push(t);
                    let l = m.forward(&mut s, &[t]);
                    t = argmax(&l);
                    out.push(bits(&l));
                }
                // Final hidden states of a few tokens at once.
                out.push(bits(&m.forward_hidden(&mut s, &[5, 17, 2])));
                // A copy of the session, each going its own way.
                let mut s2 = s.clone();
                out.push(bits(&m.forward(&mut s2, &[7])));
                out.push(bits(&m.forward(&mut s, &[9])));
                out.push(bits(&m.forward(&mut s2, &[11])));
                out.push(bits(&m.forward(&mut s, &[1])));
                (out, toks)
            };
            let base = run(&whole, true);
            // (The same passes without the tokens that were cut away.)
            assert!(base == run(&whole, false), "flash {flash}: a session that went back differs");
            let bytes = weight_bytes(&files, &cfg).unwrap();
            assert_eq!(bytes.layers.len(), cfg.num_hidden_layers);
            assert!(bytes.embed > 0 && bytes.head > 0 && bytes.layers.iter().all(|b| *b > 0));
            for from in 1..cfg.num_hidden_layers {
                if let Some(lp) = &cfg.looped
                    && from > lp.region().start
                    && from < lp.region().end
                {
                    // (Refused: the loop runs on one side.)
                    assert!(Glm5Model::load_part(cfg.clone(), &files, Quant::Bf16, from..cfg.num_hidden_layers, None).is_err());
                    continue;
                }
                let mut o = WorkerOptions {
                    listen: "127.0.0.1:0".into(),
                    key: KEY.into(),
                    from: Some(from),
                    log: false,
                    ..Default::default()
                };
                // (Lib tests share one process-wide backend: the CPU.)
                o.engine.set("device", "cpu").unwrap();
                let w = Worker::start(dir.to_str().unwrap(), &o).unwrap();
                let plan = w.plan();
                let before: u64 = bytes.layers[..from].iter().sum();
                let all: u64 = bytes.layers.iter().sum();
                assert_eq!(plan.bytes, Some((bytes.embed + before, bytes.head + all - before)));
                let client = Client::connect(&w.addr().to_string(), KEY, crate::split::glm5_meta(&dir, &cfg)).unwrap();
                assert_eq!(client.k(), from);
                let front = Glm5Model::load_part(cfg.clone(), &files, Quant::Bf16, 0..from, Some(client)).unwrap();
                assert_eq!(front.layer_range(), 0..from);
                let split = run(&front, true);
                assert_eq!(base.1, split.1, "flash {flash}, cut at {from}: the greedy tokens differ");
                for (i, (x, y)) in base.0.iter().zip(&split.0).enumerate() {
                    assert!(x == y, "flash {flash}, cut at {from}: output {i} of the split model differs");
                }
                assert_eq!(base.0.len(), split.0.len());
                // A Qwen-path front is refused: not the same rows.
                let other = crate::split::Meta {
                    row: cfg.hidden_size as u64 * 3,
                    ..crate::split::glm5_meta(&dir, &cfg)
                };
                let e = Client::connect(&w.addr().to_string(), KEY, other).err().unwrap().to_string();
                assert!(e.contains("not the same model"), "{e}");
                w.stop();
            }
            // Left to itself, the worker cuts where the two sides weigh the same, as near as
            // the layers allow (the planner does not know GLM-5.4's loop).
            if looped {
                std::fs::remove_dir_all(&dir).ok();
                continue;
            }
            let mut o = WorkerOptions::default();
            o.engine.set("device", "cpu").unwrap();
            let plan = crate::split::plan(dir.to_str().unwrap(), &o).unwrap();
            let (a, b) = plan.bytes.unwrap();
            let all: u64 = bytes.layers.iter().sum();
            assert_eq!(a + b, bytes.embed + bytes.head + all);
            for k in 1..cfg.num_hidden_layers {
                let before: u64 = bytes.layers[..k].iter().sum();
                assert!(a.max(b) <= (bytes.embed + before).max(bytes.head + all - before));
            }
            std::fs::remove_dir_all(&dir).ok();
        }
    }

    /// Without a reference (tools/glm5_tiny.py has it): on tiny random models of both kinds, the
    /// logits do not depend on how the tokens are split into passes (the recurrent state, the
    /// convolution history, the indexer's pools and the latent cache carry over), the indexer's
    /// choice changes them, only GLM-5.3 can go back to an earlier position, and a steered
    /// residual point changes them while a neutral spec does not.
    /// GLM-5.4: a loop (prelude, two cycles of two layers, coda) and the MTP layer, on a tiny
    /// random checkpoint: passes of any length give the same logits, greedy decoding through the
    /// MTP layer's drafts gives the plain greedy tokens, and a session that verified drafts and
    /// went back drafts as one that never went further.
    #[test]
    fn loop_and_mtp_on_tiny_model() {
        let dir = crate::testdir::path("glm-loop-mtp");
        let over = tiny_loop_config();
        let cfg = tiny_checkpoint_with(&dir, false, 6, 64, over);
        assert_eq!((cfg.slots(), cfg.mtp_layers), (6, 1));
        let files: &'static ModelFiles = Box::leak(Box::new(ModelFiles::open(&dir, true).unwrap()));
        std::fs::remove_dir_all(&dir).ok();
        let mut m = Glm5Model::load(cfg, files, Quant::Bf16).unwrap();
        m.load_mtp(files).unwrap();
        let v = m.cfg.vocab_size;
        let ids: Vec<u32> = (0..23).map(|i| (i * 7 + 3) % v as u32).collect();
        let diff = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        let logits_by = |chunk: usize| {
            let mut s = m.new_session();
            let hs = crate::generate::prefill(&m, &mut s, &ids, chunk, &[]);
            let mut out = m.logits(&hs[hs.len() - m.cfg.hidden_size..], 1);
            out.extend(m.forward(&mut s, &[5]));
            out
        };
        let whole = logits_by(ids.len());
        for chunk in [1, 5] {
            let d = diff(&whole, &logits_by(chunk));
            assert!(d < 2e-4, "passes of {chunk} differ by {d}");
        }
        // Plain greedy tokens.
        let argmax = crate::sampler::argmax;
        let mut s = m.new_session();
        let mut next = argmax(&m.forward(&mut s, &ids));
        let mut plain = vec![next];
        for _ in 0..12 {
            next = argmax(&m.forward(&mut s, &[next]));
            plain.push(next);
        }
        // Rounds: draft 3, verify, keep the agreeing prefix and the model's next token.
        let mut s = m.new_session();
        let mut out = vec![argmax(&m.forward(&mut s, &ids))];
        let mut drafted = 0;
        while out.len() < plain.len() {
            let next = *out.last().unwrap();
            let pos = s.pos;
            let d = m.mtp_draft(&mut s, next, 3, &[]);
            assert_eq!(s.pos, pos);
            drafted += d.len();
            let mut seq = vec![next];
            seq.extend(&d);
            let hs = m.forward_hidden(&mut s, &seq);
            let lg = m.logits(&hs, seq.len());
            let mut k = 0;
            while k < d.len() && argmax(&lg[k * v..(k + 1) * v]) == d[k] {
                out.push(d[k]);
                k += 1;
            }
            out.push(argmax(&lg[k * v..(k + 1) * v]));
            assert!(s.truncate(pos + k + 1));
        }
        assert!(drafted > 0);
        assert_eq!(&out[..plain.len()], &plain[..]);
        // The MTP layer's state after the rounds: as a fresh session's over the same tokens.
        let toks: Vec<u32> = ids.iter().chain(&out[..s.pos - ids.len()]).copied().collect();
        let mut f = m.new_session();
        m.forward_hidden(&mut f, &toks);
        let nx = out[s.pos - ids.len()];
        let d = diff(&m.mtp_draft_logits(&mut s, nx, 2), &m.mtp_draft_logits(&mut f, nx, 2));
        assert!(d < 2e-4, "MTP drafts after rounds differ by {d}");
    }

    /// A tiny GLM-5.4 whose routed experts are stored as RadixArk's releases store them
    /// (MXFP4 codes in a U8 `.weight` with E8M0 scales; ModelOpt's NVFP4), in `dir`.
    #[cfg(all(unix, not(target_arch = "wasm32")))]
    fn write_fp4_loop_model(dir: &std::path::Path, nvfp4: bool) -> Glm5Config {
        let mut over = tiny_loop_config();
        for (k, v) in [
            ("hidden_size", 64),
            ("intermediate_size", 128),
            ("moe_intermediate_size", 64),
            ("q_lora_rank", 64),
            ("kv_lora_rank", 32),
        ] {
            over[k] = v.into();
        }
        let cfg = tiny_checkpoint_with(dir, false, 6, 64, over);
        let path = dir.join("model.safetensors");
        let raw = std::fs::read(&path).unwrap();
        let n = u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
        let head: serde_json::Map<String, Value> = serde_json::from_slice(&raw[8..8 + n]).unwrap();
        let body = &raw[8 + n..];
        let mut out: Vec<(String, &str, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut seed = 0x9e37u64;
        let mut byte = |lo: u8, span: u8| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            lo + ((seed >> 33) % span as u64) as u8
        };
        for (name, info) in head {
            let shape: Vec<usize> = serde_json::from_value(info["shape"].clone()).unwrap();
            let o: Vec<usize> = serde_json::from_value(info["data_offsets"].clone()).unwrap();
            let routed = name.contains(".mlp.experts.") && name.ends_with(".weight");
            if !routed {
                out.push((name, "F32", shape, body[o[0]..o[1]].to_vec()));
                continue;
            }
            let (r, c) = (shape[0], shape[1]);
            let base = name.strip_suffix(".weight").unwrap();
            let codes = (0..r * c / 2).map(|_| byte(0, 255)).collect();
            out.push((name.clone(), "U8", vec![r, c / 2], codes));
            if nvfp4 {
                // E4M3 scales about 1 to 3.5, a factor of 0.02.
                let sc = (0..r * c / 16).map(|_| byte(0x38, 0x14)).collect();
                out.push((format!("{base}.weight_scale"), "F8_E4M3", vec![r, c / 16], sc));
                out.push((format!("{base}.weight_scale_2"), "F32", vec![], 0.02f32.to_le_bytes().to_vec()));
            } else {
                // 2^-6 to 2^-4.
                let sc = (0..r * c / 32).map(|_| byte(121, 3)).collect();
                out.push((format!("{base}.weight_scale"), "U8", vec![r, c / 32], sc));
            }
        }
        let mut head = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, dt, shape, bytes) in out {
            head.insert(
                name,
                serde_json::json!({"dtype": dt, "shape": shape, "data_offsets": [data.len(), data.len() + bytes.len()]}),
            );
            data.extend(bytes);
        }
        let mut head = Value::Object(head).to_string();
        while !head.len().is_multiple_of(8) {
            head.push(' ');
        }
        let mut file = (head.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(head.as_bytes());
        file.extend(data);
        std::fs::write(&path, file).unwrap();
        cfg
    }

    /// Routed experts stored as MXFP4 / NVFP4 codes are repacked when a pass routes to them
    /// (`glm_loop_lazy.rs`): the logits of a prompt (whole and token by token), greedy steps
    /// and MTP drafts are those of the experts repacked at the load, bit for bit, also when
    /// every expert gives its memory back after each pass, and streamed. Only where the pool
    /// can reserve memory lazily (elsewhere the loader repacks at the load, as before).
    #[test]
    #[cfg(all(unix, not(target_arch = "wasm32")))]
    fn fp4_experts_repacked_when_routed_match_the_load() {
        use crate::sampler::argmax;
        let bits = |v: &[f32]| -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() };
        for nvfp4 in [false, true] {
            let dir = crate::testdir::path(&format!("glm-lazy-fp4-{nvfp4}"));
            let cfg = write_fp4_loop_model(&dir, nvfp4);
            // (Mapped: the streamed load reads them in place.)
            let files: &'static ModelFiles = Box::leak(Box::new(ModelFiles::open(&dir, false).unwrap()));
            let load = |eager: bool| {
                lazy::EAGER.with(|e| e.set(eager));
                let mut m = Glm5Model::load(cfg.clone(), files, Quant::Bf16).unwrap();
                m.load_mtp(files).unwrap();
                lazy::EAGER.with(|e| e.set(false));
                m
            };
            let v = cfg.vocab_size as u32;
            let ids: Vec<u32> = (0..23).map(|i| (i * 7 + 3) % v).collect();
            let run = |m: &Glm5Model| -> Vec<Vec<u32>> {
                let h = m.cfg.hidden_size;
                let mut out = Vec::new();
                for chunk in [ids.len(), 1] {
                    let mut s = m.new_session();
                    let hs = crate::generate::prefill(m, &mut s, &ids, chunk, &[]);
                    let l = m.logits(&hs[hs.len() - h..], 1);
                    out.push(bits(&l));
                    let mut t = argmax(&l);
                    for _ in 0..4 {
                        let l = m.forward(&mut s, &[t]);
                        out.push(bits(&l));
                        t = argmax(&l);
                    }
                    out.push(bits(&m.mtp_draft_logits(&mut s, t, 2)));
                }
                out
            };
            let eager = load(true);
            assert!(eager.lazy_stats().is_none());
            let want = run(&eager);
            drop(eager);
            let m = load(false);
            let st = m.lazy_stats().expect("the experts went to the pool");
            assert_eq!(st.repacked, 0, "nothing repacked at the load");
            assert!(run(&m) == want, "nvfp4 {nvfp4}: repacked when routed");
            assert!(m.lazy_stats().unwrap().repacked > 0);
            // Every expert given back after each pass, repacked again on its next one.
            m.lazy.as_ref().unwrap().set_cap(1);
            assert!(run(&m) == want, "nvfp4 {nvfp4}: given back and repacked");
            let st = m.lazy_stats().unwrap();
            assert!(st.dropped > 0 && st.peak <= st.total, "{st:?}");
            drop(m);
            // Streamed, the streamer reading the stored codes and scales on demand.
            let mut m = load(false);
            let so = crate::stream::StreamOptions {
                cache_budget: Some(1 << 20),
                ..Default::default()
            };
            let s = crate::stream::attach_glm5(&mut m, files, so).unwrap();
            assert!(s.plan().part_bytes > 0);
            assert!(run(&m) == want, "nvfp4 {nvfp4}: streamed");
            m.set_stream(None);
            drop(m);
            drop(s);
            std::fs::remove_dir_all(&dir).ok();
        }
    }

    /// The matrix formats of RadixArk's GLM-5.4 releases: compressed-tensors int8 (`I8` rows,
    /// an F32 scale per row) and MXFP4 codes in a U8 `.weight` (E8M0 scale per 32), read as the
    /// values they stand for.
    #[test]
    fn radixark_matrix_formats() {
        let (n_out, n_in) = (3usize, 64usize);
        let q: Vec<u8> = (0..n_out * n_in).map(|i| ((i * 37 % 255) as i32 - 127) as i8 as u8).collect();
        let sc: Vec<f32> = vec![0.5, 0.25, 2.0];
        let codes: Vec<u8> = (0..n_out * n_in / 2).map(|i| (i * 29 % 256) as u8).collect();
        let e8: Vec<u8> = (0..n_out * n_in / 32).map(|i| 124 + (i % 5) as u8).collect();
        let mut tensors: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = vec![
            ("a.weight", "I8", vec![n_out, n_in], q.clone()),
            (
                "a.weight_scale",
                "F32",
                vec![n_out, 1],
                sc.iter().flat_map(|v| v.to_le_bytes()).collect(),
            ),
            ("b.weight", "U8", vec![n_out, n_in / 2], codes.clone()),
            ("b.weight_scale", "U8", vec![n_out, n_in / 32], e8.clone()),
        ];
        let mut head = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, dt, shape, bytes) in tensors.drain(..) {
            head.insert(
                name.into(),
                serde_json::json!({"dtype": dt, "shape": shape, "data_offsets": [data.len(), data.len() + bytes.len()]}),
            );
            data.extend(bytes);
        }
        let mut head = serde_json::Value::Object(head).to_string();
        while !head.len().is_multiple_of(8) {
            head.push(' ');
        }
        let dir = crate::testdir::path("glm-radixark-formats");
        std::fs::create_dir_all(&dir).unwrap();
        let mut file = (head.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(head.as_bytes());
        file.extend(data);
        std::fs::write(dir.join("model.safetensors"), file).unwrap();
        let files = ModelFiles::open(&dir, true).unwrap();
        std::fs::remove_dir_all(&dir).ok();
        let rows: Vec<u32> = (0..n_out as u32).collect();
        let mut got = vec![0f32; n_out * n_in];
        assert!(
            load_lin(&files, "a.weight", n_out, n_in, Quant::Bf16)
                .unwrap()
                .rows(&rows, n_in, &mut got)
        );
        for (i, &g) in got.iter().enumerate() {
            assert_eq!(g, q[i] as i8 as f32 * sc[i / n_in], "int8 value {i}");
        }
        assert!(
            load_lin(&files, "b.weight", n_out, n_in, Quant::Bf16)
                .unwrap()
                .rows(&rows, n_in, &mut got)
        );
        const E2M1: [f32; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        for (i, &g) in got.iter().enumerate() {
            let code = (codes[i / 2] >> (4 * (i % 2))) & 0xF;
            let scale = 2f32.powi(e8[i / 32] as i32 - 127);
            assert_eq!(g, E2M1[code as usize] * scale, "mxfp4 value {i}");
        }
    }

    #[test]
    fn passes_and_interventions_on_tiny_models() {
        use crate::intervene::{Compiled, Ctx, Point, Positions, Spec, Steer};
        use std::sync::Arc;
        for flash in [true, false] {
            let load = |topk: usize| {
                let dir = crate::testdir::path(&format!("glm5-test-{flash}-{topk}"));
                let cfg = tiny_checkpoint(&dir, flash, topk);
                // Read into memory and leaked: the model borrows the files.
                let files: &'static ModelFiles = Box::leak(Box::new(ModelFiles::open(&dir, true).unwrap()));
                std::fs::remove_dir_all(&dir).ok();
                Glm5Model::load(cfg, files, Quant::Bf16).unwrap()
            };
            let m = load(4);
            let (h, v) = (m.cfg.hidden_size, m.cfg.vocab_size);
            let ids: Vec<u32> = (0..41).map(|i| (i * 7 + 3) % v as u32).collect();
            let more = [5u32, 17, 2];
            // The logits after the prompt (in passes of `chunk`) and after each of `more`.
            let run = |m: &Glm5Model, iv: Option<Arc<Compiled>>, chunk: usize| -> Vec<f32> {
                let mut sess = m.new_session();
                sess.iv.iv = iv;
                let hs = crate::generate::prefill(m, &mut sess, &ids, chunk, &[]);
                let mut out = m.logits(&hs[hs.len() - h..], 1);
                for &t in &more {
                    out.extend(m.forward(&mut sess, &[t]));
                }
                out
            };
            let diff = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
            let base = run(&m, None, ids.len());
            assert!(base.iter().all(|x| x.is_finite()), "flash {flash}");
            for chunk in [1, 3, 16] {
                let d = diff(&base, &run(&m, None, chunk));
                assert!(d < 2e-4, "flash {flash}: passes of {chunk} differ by {d}");
            }
            // The same weights attending densely give other logits: the indexer chose.
            let dense = run(&load(1024), None, ids.len());
            assert!(diff(&base, &dense) > 1e-3, "flash {flash}: the indexer's choice changes nothing");
            let mut sess = m.new_session();
            m.forward(&mut sess, &ids);
            if flash {
                assert!(!sess.truncate(20));
            } else {
                assert!(sess.truncate(20));
                let a = m.forward(&mut sess, &ids[20..]);
                let b = m.forward(&mut m.new_session(), &ids);
                assert!(diff(&a, &b) < 2e-4);
            }
            let resolve = |s: &str| -> Result<std::path::PathBuf> { Ok(s.into()) };
            let compile = |spec: &Spec| {
                let ctx = Ctx {
                    resolve: &resolve,
                    calibration: None,
                    saes: None,
                };
                Arc::new(Compiled::new(spec, &m, &ctx).unwrap())
            };
            let neutral = run(&m, Some(compile(&Spec::default())), 16);
            assert!(diff(&base, &neutral) < 2e-4, "flash {flash}: a neutral spec changes the logits");
            let steer = Spec {
                steer: vec![Steer {
                    vector: Some((0..h).map(|i| if i % 2 == 0 { 1.0 } else { -1.0 }).collect()),
                    layer: Some(1),
                    alpha: 2.0,
                    point: Point::Mid,
                    positions: Positions::All,
                    ..Default::default()
                }],
                ..Default::default()
            };
            let steered = run(&m, Some(compile(&steer)), ids.len());
            assert!(diff(&base, &steered) > 1e-2, "flash {flash}: steering changes nothing");
            let d = diff(&steered, &run(&m, Some(compile(&steer)), 3));
            assert!(d < 2e-3, "flash {flash}: steered passes differ by {d}");
        }
    }
}
