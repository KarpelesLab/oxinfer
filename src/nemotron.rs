//! NVIDIA Nemotron-H text models, as transformers' `NemotronHForCausalLM` (`nemotron_h`:
//! nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16, nvidia/Nemotron-Labs-Cascade-3-30B-A3B and
//! the earlier Nemotron 3 / Nemotron-Cascade / Nemotron-H releases, whose own
//! `modeling_nemotron_h.py` defines the same model; llama.cpp `nemotron_h` / `nemotron_h_moe`),
//! and the language model of
//! nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B (`nemo_speechlm`; the audio side is
//! [`crate::nemotron_asr`]).
//!
//! A stack of single-mixer blocks, `x += mixer(rms_norm(x))`, the mixer of each block given by
//! `layers_block_type`:
//!
//! - Mamba-2 (`mamba` / `linear_attention`): one projection gives a gate, the convolution input
//!   `x | B | C` and a time step per head; a causal depthwise convolution (kernel 4, with bias)
//!   and SiLU; per head a `[head_dim, state]` matrix, `S <- exp(dt A) S + dt x B^T` with
//!   `dt = softplus(dt + bias)` and `A = -exp(A_log)`, read as
//!   `S C + D x` (`B` and `C` shared by the heads of a group); the read times `silu(gate)`,
//!   RMS-normed per group, projected out. The state does not grow with the context, and the
//!   recurrence here is the reference's chunked scan in closed form.
//! - Attention (`attention` / `full_attention`): grouped-query causal attention without any
//!   position encoding (the Mamba blocks carry the order).
//! - MoE (`moe`): a sigmoid router with a selection bias, the top k renormalized and scaled;
//!   experts and the shared expert are plain two-layer MLPs with a squared ReLU,
//!   `down(relu(up x)^2)` (no gate projection, unlike the experts of `crate::moe`).
//! - MLP (`mlp`): the same two-layer MLP, dense (the Nemotron-H 8B / 47B / 56B models).
//!
//! The time step is clamped to the config's `time_step_limit`, `[0, inf]` in the released
//! models: no clamp, as in NVIDIA's training and serving code (Megatron-LM's and vLLM's Mamba
//! mixers) and in llama.cpp. transformers' PyTorch scan over several tokens instead floors `dt`
//! at `time_step_min` (0.001, the lower end of the range `dt_bias` is initialized in) while its
//! cached one-token step does not, so its uncached forward and its cached decoding differ
//! wherever a head's `dt` is below that; [`NemotronSession::dt_min`] reproduces either.
//!
//! The heads of a group share `B` and `C`, head `h` being of group `h / (heads / groups)`: the
//! Mamba kernels (which the releases run on, `use_mamba_kernels`), transformers and the
//! one-token step of the releases' own `modeling_nemotron_h.py`. The PyTorch fallback of that
//! file for several tokens, in the version Nemotron-Cascade 2 and Nemotron-Labs Cascade 3
//! ship, tiles the groups instead (`B.repeat`, head `h` of group `h % groups`; Nemotron 3
//! Nano's version has `repeat_interleave`): a prompt run through it is another function than
//! its own cached steps, and is not reproduced here.
//!
//! Checkpoints, told apart by their tensor names:
//!
//! - the release (`backbone.layers.{l}.mixer.*`, one module per expert), and what transformers'
//!   `save_pretrained` writes (`model.layers.{l}.mixer.*`, experts stacked `[n, out, in]`);
//! - NeMo's speech LM export (`llm.model.layers.{l}.mixer.*`): Mamba's `A_log` / `D` /
//!   `dt_bias` under `_fp32_params`, and the experts stacked with the two matrix axes swapped
//!   (`gate_and_up_projs` `[n, in, out]`, `down_projs`), which are transposed into owned
//!   matrices at load (at the precision asked for);
//! - llama.cpp GGUF files, named onto transformers' tensors by `gguf_name`.
//!
//! Not here: the multi-token prediction head (`mtp.*`), which transformers does not run
//! either; expert groups (`n_group > 1`) and the MoE latent projection (`moe_latent_size`),
//! which no released checkpoint uses.
//!
//! Runtime interventions ([`crate::intervene`]): the residual stream after the embeddings
//! (point 0) and after block `l` (point `2 l + 2`); neurons are the input of `down_proj` of a
//! dense MLP, of the shared expert and of the routed experts.

use crate::intervene::{NeuronHook, Target};
use crate::kernels::*;
use crate::model::{LayerCache, Lin, Quant, Table, attention, attention_prefill, load_lin, load_lin_experts};
#[path = "nemotron_shim.rs"]
mod shim;
use crate::moe::route_sigmoid;
use crate::prof::{self, Cat};
use crate::quant::{PageVec, quantize_bf16, quantize_q4};
use crate::safetensors::ModelFiles;
use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use shim::{linear, linear_grouped, linear_multi};
use std::path::Path;

#[path = "nemotron_hybrid.rs"]
mod gpu_hybrid;
#[path = "nemotron_stream.rs"]
mod streaming;

/// Whether `model_type` is a Nemotron-H language model, alone or behind NeMo's speech front end.
pub fn is_model_type(mt: &str) -> bool {
    matches!(mt, "nemotron_h" | SPEECHLM)
}

/// `model_type` of NeMo's speech LM export (Nemotron 3.5 Transcribe).
pub const SPEECHLM: &str = "nemo_speechlm";

/// The mixer of a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Block {
    Mamba,
    Attention,
    Moe,
    Mlp,
}

/// The settings of a Nemotron-H model (`config.json`, the `text_config` / `llm_config` of a
/// speech LM, or a GGUF header through `gguf_config`).
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct NemotronConfig {
    pub hidden_size: usize,
    pub vocab_size: usize,
    /// The mixer of each block.
    pub blocks: Vec<Block>,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub mamba_num_heads: usize,
    pub mamba_head_dim: usize,
    /// Groups sharing `B` and `C`, and of the gated RMS norm.
    pub n_groups: usize,
    pub ssm_state_size: usize,
    pub conv_kernel: usize,
    /// Width of a dense MLP block.
    pub intermediate_size: usize,
    pub moe_intermediate_size: usize,
    pub moe_shared_expert_intermediate_size: usize,
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    pub routed_scaling_factor: f64,
    pub layer_norm_epsilon: f64,
    /// The range the Mamba time step is clamped to (`time_step_limit`; `[0, inf]`: no clamp).
    pub time_step_limit: (f64, f64),
    /// The lower end of the range `dt_bias` was initialized in, which transformers' scan uses
    /// as a floor of the time step.
    pub time_step_min: f64,
    /// The positions a session is made to hold (`max_position_embeddings`, a GGUF's
    /// `context_length`): the attention blocks' caches take no more room than that
    /// (`LayerCache::set_limit`) until a session goes past it. None: not given.
    pub context_length: Option<usize>,
}

impl NemotronConfig {
    /// The config of a checkpoint folder (`config.json`) or GGUF file.
    pub fn load(dir: &Path) -> Result<Self> {
        let raw: Value = if crate::gguf::is_gguf(dir) {
            crate::config::gguf_config(dir)?
        } else {
            serde_json::from_slice(&crate::fsx::read(&dir.join("config.json"))?)?
        };
        Self::from_json(&raw)
    }

    pub fn from_json(raw: &Value) -> Result<Self> {
        crate::config::check_sizes(raw)?;
        // A speech LM keeps the language model's config under `text_config` (transformers) and
        // `llm_config` (NeMo).
        let t = ["text_config", "llm_config"]
            .iter()
            .filter_map(|k| raw.get(*k))
            .find(|v| v.is_object())
            .unwrap_or(raw);
        let num = |k: &str| t.get(k).and_then(Value::as_u64).map(|v| v as usize);
        let need = |k: &str| num(k).with_context(|| format!("Nemotron-H config has no {k}"));
        let float = |k: &str| t.get(k).and_then(Value::as_f64);
        let blocks: Vec<Block> = match (t.get("layers_block_type"), t.get("hybrid_override_pattern")) {
            (Some(Value::Array(a)), _) => a
                .iter()
                .map(|v| match v.as_str() {
                    Some("mamba" | "linear_attention") => Ok(Block::Mamba),
                    Some("attention" | "full_attention") => Ok(Block::Attention),
                    Some("moe") => Ok(Block::Moe),
                    Some("mlp") => Ok(Block::Mlp),
                    other => bail!("Nemotron-H: unknown block type {other:?}"),
                })
                .collect::<Result<_>>()?,
            (_, Some(Value::String(p))) => p
                .chars()
                .map(|c| match c {
                    'M' => Ok(Block::Mamba),
                    '*' => Ok(Block::Attention),
                    'E' => Ok(Block::Moe),
                    '-' => Ok(Block::Mlp),
                    other => bail!("Nemotron-H: unknown block {other:?} in hybrid_override_pattern"),
                })
                .collect::<Result<_>>()?,
            _ => bail!("Nemotron-H config has neither layers_block_type nor hybrid_override_pattern"),
        };
        if blocks.is_empty() {
            bail!("Nemotron-H config has no layers");
        }
        let kinds = blocks.clone();
        let has = |b: Block| kinds.contains(&b);
        for (k, want) in [("mlp_hidden_act", "relu2"), ("mamba_hidden_act", "silu")] {
            if let Some(a) = t.get(k).and_then(Value::as_str)
                && a != want
            {
                bail!("Nemotron-H: {k} {a:?} is not supported ({want} is)");
            }
        }
        if has(Block::Moe) {
            if num("n_group").unwrap_or(1) != 1 || num("topk_group").unwrap_or(1) != 1 {
                bail!("Nemotron-H: expert groups (n_group, topk_group) are not supported");
            }
            if t.get("moe_latent_size").is_some_and(|v| !v.is_null()) {
                bail!("Nemotron-H: moe_latent_size is not supported");
            }
            if t.get("norm_topk_prob").and_then(Value::as_bool) == Some(false) {
                bail!("Nemotron-H: norm_topk_prob=false is not supported");
            }
        }
        for k in ["use_bias", "mlp_bias", "attention_bias", "mamba_proj_bias"] {
            if t.get(k).and_then(Value::as_bool) == Some(true) {
                bail!("Nemotron-H: {k}=true is not supported");
            }
        }
        if t.get("use_conv_bias").and_then(Value::as_bool) == Some(false) {
            bail!("Nemotron-H: use_conv_bias=false is not supported");
        }
        let nh = num("num_attention_heads").unwrap_or(32);
        let hidden = need("hidden_size")?;
        // NeMo writes an infinite bound as `{"__float__": "Infinity"}`.
        let bound = |i: usize, default: f64| match t.get("time_step_limit").or(t.get("mamba_dt_limit")).and_then(|v| v.get(i)) {
            Some(v) if v.is_object() => f64::INFINITY,
            Some(v) => v.as_f64().unwrap_or(default),
            None => default,
        };
        let c = Self {
            hidden_size: hidden,
            vocab_size: need("vocab_size")?,
            num_attention_heads: nh,
            num_key_value_heads: num("num_key_value_heads").unwrap_or(nh),
            head_dim: num("head_dim").unwrap_or(hidden / nh.max(1)),
            mamba_num_heads: num("mamba_num_heads").unwrap_or(128),
            mamba_head_dim: num("mamba_head_dim").unwrap_or(64),
            n_groups: num("n_groups").or(num("mamba_n_groups")).unwrap_or(8),
            ssm_state_size: num("ssm_state_size").unwrap_or(128),
            conv_kernel: num("conv_kernel").or(num("mamba_d_conv")).unwrap_or(4),
            intermediate_size: num("intermediate_size").unwrap_or(0),
            moe_intermediate_size: num("moe_intermediate_size").unwrap_or(0),
            moe_shared_expert_intermediate_size: num("moe_shared_expert_intermediate_size").unwrap_or(0),
            n_routed_experts: num("n_routed_experts").unwrap_or(0),
            num_experts_per_tok: num("num_experts_per_tok").unwrap_or(0),
            routed_scaling_factor: float("routed_scaling_factor").unwrap_or(1.0),
            layer_norm_epsilon: float("layer_norm_epsilon").unwrap_or(1e-5),
            time_step_limit: (bound(0, 0.0), bound(1, f64::INFINITY)),
            time_step_min: float("time_step_min").or(float("mamba_dt_min")).unwrap_or(0.001),
            context_length: num("max_position_embeddings").filter(|&n| n > 0).map(|n| n.min(1 << 30)),
            blocks,
        };
        if has(Block::Attention) && (c.num_key_value_heads == 0 || !c.num_attention_heads.is_multiple_of(c.num_key_value_heads)) {
            bail!(
                "Nemotron-H: {} attention heads over {} key-value heads",
                c.num_attention_heads,
                c.num_key_value_heads
            );
        }
        if has(Block::Mamba) && (c.n_groups == 0 || !c.mamba_num_heads.is_multiple_of(c.n_groups) || c.conv_kernel == 0) {
            bail!("Nemotron-H: {} Mamba heads over {} groups", c.mamba_num_heads, c.n_groups);
        }
        if has(Block::Moe) && (c.n_routed_experts == 0 || c.num_experts_per_tok == 0 || c.num_experts_per_tok > c.n_routed_experts) {
            bail!("Nemotron-H: {} experts per token of {}", c.num_experts_per_tok, c.n_routed_experts);
        }
        Ok(c)
    }

    pub fn num_hidden_layers(&self) -> usize {
        self.blocks.len()
    }

    /// Width of the Mamba inner stream.
    fn mamba_inner(&self) -> usize {
        self.mamba_num_heads * self.mamba_head_dim
    }

    /// Channels through the Mamba convolution: `x | B | C`.
    fn conv_dim(&self) -> usize {
        self.mamba_inner() + 2 * self.n_groups * self.ssm_state_size
    }

    fn count(&self, b: Block) -> usize {
        self.blocks.iter().filter(|x| **x == b).count()
    }

    /// "23 Mamba-2, 6 attention, 23 MoE" for the load line.
    pub fn describe(&self) -> String {
        [
            (Block::Mamba, "Mamba-2"),
            (Block::Attention, "attention"),
            (Block::Moe, "MoE"),
            (Block::Mlp, "MLP"),
        ]
        .iter()
        .filter(|(b, _)| self.count(*b) > 0)
        .map(|(b, n)| format!("{} {n}", self.count(*b)))
        .collect::<Vec<_>>()
        .join(", ")
    }
}

/// The Hugging Face config (the keys [`NemotronConfig::from_json`] reads) of a llama.cpp
/// `nemotron_h` / `nemotron_h_moe` header: a block with key-value heads is attention, one with a
/// feed-forward width is MoE (a dense MLP when it has no router), the others are Mamba-2.
pub(crate) fn gguf_config(h: &crate::gguf::Header) -> Result<Value> {
    let arch = h.arch();
    shim::validate(h)?;
    let get = |k: &str| h.get(&format!("{arch}.{k}"));
    let opt = |k: &str| get(k).and_then(crate::gguf::Value::as_u64);
    let need = |k: &str| opt(k).with_context(|| format!("GGUF metadata has no {arch}.{k}"));
    let optf = |k: &str| get(k).and_then(crate::gguf::Value::as_f64);
    let n = h.n_layers();
    let per_layer = |k: &str| -> Result<Vec<u64>> {
        match get(k) {
            Some(crate::gguf::Value::Array(a)) if a.len() >= n => Ok(a[..n].iter().map(|v| v.as_u64().unwrap_or(0)).collect()),
            Some(v) if v.as_u64().is_some() => Ok(vec![v.as_u64().unwrap(); n]),
            _ => bail!("GGUF {arch} has no per-layer {arch}.{k}"),
        }
    };
    let kv = per_layer("attention.head_count_kv")?;
    let ff = per_layer("feed_forward_length")?;
    let experts = opt("expert_count").unwrap_or(0);
    // A feed-forward block is routed when it has a router; where the header has neither it nor a
    // dense block's matrix (a split file's first part: the block's tensors are in a later one),
    // when its width is the experts'.
    let has = |l: usize, n: &str| h.tensors.iter().any(|t| t.name == format!("blk.{l}.{n}.weight"));
    let expert_ff = opt("expert_feed_forward_length").unwrap_or(0);
    let routed = |l: usize| has(l, "ffn_gate_inp") || (experts > 0 && !has(l, "ffn_up") && ff[l] == expert_ff);
    let blocks: Vec<&str> = (0..n)
        .map(|l| match (kv[l] > 0, ff[l] > 0) {
            (true, _) => "attention",
            (false, true) if routed(l) => "moe",
            (false, true) => "mlp",
            (false, false) => "mamba",
        })
        .collect();
    let inner = need("ssm.inner_size")?;
    let heads = need("ssm.time_step_rank")?;
    if heads == 0 || inner % heads != 0 {
        bail!("GGUF {arch}: ssm.inner_size {inner} over ssm.time_step_rank {heads}");
    }
    let nh = need("attention.head_count")?;
    let hidden = need("embedding_length")?;
    Ok(json!({
        "model_type": "nemotron_h",
        "hidden_size": hidden,
        "vocab_size": opt("vocab_size")
            .or_else(|| h.get("tokenizer.ggml.tokens").and_then(crate::gguf::Value::as_array).map(|a| a.len() as u64))
            .context("GGUF has no vocabulary size")?,
        "layers_block_type": blocks,
        "num_attention_heads": nh,
        "num_key_value_heads": kv.iter().copied().find(|k| *k > 0).unwrap_or(nh),
        "head_dim": opt("attention.key_length").unwrap_or(hidden / nh.max(1)),
        "mamba_num_heads": heads,
        "mamba_head_dim": inner / heads,
        "n_groups": need("ssm.group_count")?,
        "ssm_state_size": need("ssm.state_size")?,
        "conv_kernel": need("ssm.conv_kernel")?,
        "intermediate_size": (0..n).find(|l| ff[*l] > 0 && kv[*l] == 0 && !routed(*l)).map_or(0, |l| ff[l]),
        "moe_intermediate_size": opt("expert_feed_forward_length").unwrap_or(0),
        "moe_shared_expert_intermediate_size": opt("expert_shared_feed_forward_length").unwrap_or(0),
        "n_routed_experts": experts,
        "num_experts_per_tok": opt("expert_used_count").unwrap_or(0),
        "n_group": opt("expert_group_count").unwrap_or(1),
        "topk_group": opt("expert_group_used_count").unwrap_or(1),
        "routed_scaling_factor": optf("expert_weights_scale").unwrap_or(1.0),
        "layer_norm_epsilon": optf("attention.layer_norm_rms_epsilon").or(optf("attention.layer_norm_epsilon")).unwrap_or(1e-5),
    }))
}

/// transformers' name and PyTorch-order shape of a llama.cpp `nemotron_h` tensor (`ne`: ggml's
/// shape); None for tensors not read (the MTP blocks among them). Some converters write every
/// shape with four sizes, ones after the tensor's own (`[2688, 131072, 1, 1]`): those ones are
/// left out (no tensor of the family ends in a size of one otherwise).
pub(crate) fn gguf_name(name: &str, ne: &[usize], n_layers: usize) -> Option<(String, Vec<usize>)> {
    let own = ne.iter().rposition(|&n| n != 1).map_or(1, |i| i + 1).min(ne.len());
    let shape: Vec<usize> = ne[..own].iter().rev().copied().collect();
    let top = match name {
        "token_embd.weight" => Some("model.embeddings.weight"),
        "output.weight" => Some("lm_head.weight"),
        "output_norm.weight" => Some("model.norm_f.weight"),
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
        "attn_norm.weight" => "norm.weight",
        "ssm_in.weight" => "mixer.in_proj.weight",
        "ssm_conv1d.weight" => "mixer.conv1d.weight",
        "ssm_conv1d.bias" => "mixer.conv1d.bias",
        "ssm_dt.bias" => "mixer.dt_bias",
        // llama.cpp stores `-exp(A_log)`.
        "ssm_a" => "mixer.ssm_a",
        "ssm_d" => "mixer.D",
        "ssm_norm.weight" => "mixer.norm.weight",
        "ssm_out.weight" => "mixer.out_proj.weight",
        "attn_q.weight" => "mixer.q_proj.weight",
        "attn_k.weight" => "mixer.k_proj.weight",
        "attn_v.weight" => "mixer.v_proj.weight",
        "attn_output.weight" => "mixer.o_proj.weight",
        "ffn_gate_inp.weight" => "mixer.gate.weight",
        "exp_probs_b.bias" => "mixer.gate.e_score_correction_bias",
        "ffn_up_exps.weight" => "mixer.experts.up_proj",
        "ffn_down_exps.weight" => "mixer.experts.down_proj",
        "ffn_up_shexp.weight" => "mixer.shared_experts.up_proj.weight",
        "ffn_down_shexp.weight" => "mixer.shared_experts.down_proj.weight",
        "ffn_up.weight" => "mixer.up_proj.weight",
        "ffn_down.weight" => "mixer.down_proj.weight",
        _ => return None,
    };
    Some((format!("model.layers.{l}.{n}"), shape))
}

struct Mamba<'a> {
    /// `[inner + conv_dim + heads, H]`: gate, `x | B | C`, time step.
    in_proj: Lin<'a>,
    /// The depthwise kernels, `[kernel][conv_dim]` (the last multiplies the current token).
    conv_w: Vec<f32>,
    /// The same as stored, `[conv_dim][kernel]` (the GPU decode plan's layout).
    conv_rows: Vec<f32>,
    conv_b: Vec<f32>,
    dt_bias: Vec<f32>,
    /// `-exp(A_log)` per head.
    a: Vec<f32>,
    d: Vec<f32>,
    norm: Vec<f32>,
    out_proj: Lin<'a>,
}

struct Attn<'a> {
    q: Lin<'a>,
    k: Lin<'a>,
    v: Lin<'a>,
    o: Lin<'a>,
}

/// `down(relu(up x)^2)`.
struct Mlp<'a> {
    up: Lin<'a>,
    down: Lin<'a>,
    inter: usize,
}

struct Moe<'a> {
    router: Vec<f32>, // [n_exp, H]
    bias: Vec<f32>,   // [n_exp]
    up: Vec<Lin<'a>>, // per expert [inter, H]
    down: Vec<Lin<'a>>,
    shared: Mlp<'a>,
}

// One per block, built once.
#[allow(clippy::large_enum_variant)]
enum Mixer<'a> {
    Mamba(Mamba<'a>),
    Attn(Attn<'a>),
    Moe(Moe<'a>),
    Mlp(Mlp<'a>),
}

struct Layer<'a> {
    norm: Vec<f32>,
    mixer: Mixer<'a>,
}

/// The decoding state of one block.
#[derive(Clone)]
enum LayerState {
    /// The last `kernel - 1` rows of `x | B | C` before the convolution, and each head's
    /// `[head_dim, state]` matrix.
    Mamba {
        // Page-aligned and never reallocated: GPU decoding updates them in place.
        conv: PageVec<f32>,
        ssm: PageVec<f32>,
    },
    Attn(LayerCache),
    None,
}

#[derive(Clone)]
pub struct NemotronSession {
    layers: Vec<LayerState>,
    pub pos: usize,
    /// The range the Mamba time step is clamped to in the next passes: the config's
    /// `time_step_limit` (a floor of `time_step_min` is transformers' multi-token scan).
    pub dt_min: f32,
    pub dt_max: f32,
    /// Runtime interventions ([`crate::intervene`]).
    pub iv: crate::intervene::State,
    /// The GPU decode plan's device state, and whether the recurrent states are as its last
    /// step left them.
    gpu: crate::gpu::decode::Slot,
    gpu_kept: bool,
    /// The second set of buffers for the Mamba-2 states, where a device step writes the new
    /// ones beside the old ([`crate::gpu::decode::DecodePlan::step_aside`]).
    spare: crate::gpu::decode::SpareStates,
    /// Checkpoints of earlier positions, lowest first ([`NemotronSession::checkpoint`]; shared
    /// by the session's copies).
    checkpoints: Vec<std::sync::Arc<Checkpoint>>,
}

/// What a session cannot rebuild of an earlier position once it has gone further: every Mamba
/// block's convolution rows and state matrices as they were there. The attention blocks' KV
/// caches keep every position and are cut back. See [`NemotronSession::checkpoint`].
struct Checkpoint {
    pos: usize,
    /// The Mamba blocks' `(conv, ssm)`, in block order.
    mamba: Vec<(Vec<f32>, Vec<f32>)>,
}

impl NemotronSession {
    /// A copy of the Mamba-2 states of the layers from `first` (each layer's convolution
    /// window, then its state), for [`Self::put_mamba_states`].
    fn mamba_states(&self, first: usize) -> Vec<Vec<f32>> {
        let mut out = Vec::new();
        for l in &self.layers[first..] {
            if let LayerState::Mamba { conv, ssm } = l {
                out.push(conv.to_vec());
                out.push(ssm.to_vec());
            }
        }
        out
    }

    /// Puts back the states [`Self::mamba_states`] copied of the layers from `first`.
    fn put_mamba_states(&mut self, first: usize, from: &[Vec<f32>]) {
        let mut from = from.iter();
        for l in self.layers[first..].iter_mut() {
            if let LayerState::Mamba { conv, ssm } = l {
                for d in [&mut conv[..], &mut ssm[..]] {
                    if let Some(s) = from.next().filter(|s| s.len() == d.len()) {
                        d.copy_from_slice(s);
                    }
                }
            }
        }
        self.gpu_kept = false;
    }

    /// The sizes of the Mamba-2 states of the layers from `first` in the plan's order (each
    /// block's convolution inputs, then its state).
    fn mamba_sizes(&self, first: usize) -> Vec<usize> {
        self.layers[first..]
            .iter()
            .flat_map(|l| match l {
                LayerState::Mamba { conv, ssm } => vec![conv.len(), ssm.len()],
                _ => Vec::new(),
            })
            .collect()
    }

    /// After a device step that wrote the new Mamba-2 states of the layers from `first` to the
    /// spare set ([`crate::gpu::decode::DecodePlan::step_aside`]): the two sets change places.
    fn swap_spare(&mut self, first: usize) {
        let mut i = 0;
        for l in self.layers[first..].iter_mut() {
            if let LayerState::Mamba { conv, ssm } = l {
                self.spare.swap(i, conv);
                self.spare.swap(i + 1, ssm);
                i += 2;
            }
        }
    }

    /// After a one-token step on the device that returned false: when the device had started
    /// on it ([`crate::gpu::decode::Slot::take_failed`]: a command buffer in error) the
    /// Mamba-2 states, which it updates in place and of which a step keeps no copy (they are
    /// the larger part of a step's memory), may hold a part of the step. The request ends
    /// rather than go on from them ([`crate::gpu::pass_lost`]). A model without Mamba-2
    /// layers has nothing to lose: its caches get a step's row once it has completed.
    fn gpu_step_failed(&mut self) {
        if self.gpu.take_failed() && self.layers.iter().any(|l| matches!(l, LayerState::Mamba { .. })) {
            crate::gpu::pass_lost("left the Mamba-2 states of a conversation between two positions (a decode step)");
        }
    }

    /// Takes a checkpoint of the current position (none when there is one already or `max` is
    /// 0), keeping at most `max`: past that the lowest one (a shared prefix, say) and the
    /// newest stay, the second lowest goes. Each holds the Mamba blocks' states, read from the
    /// host's buffers, which GPU decoding updates in place: `(kernel - 1) * conv_dim + inner *
    /// state` floats per Mamba block.
    pub fn checkpoint(&mut self, max: usize) {
        let pos = self.pos;
        if max == 0 || pos == 0 || self.has_checkpoint(pos) {
            return;
        }
        let mamba: Vec<(Vec<f32>, Vec<f32>)> = self
            .layers
            .iter()
            .filter_map(|l| match l {
                LayerState::Mamba { conv, ssm } => Some((conv.to_vec(), ssm.to_vec())),
                _ => None,
            })
            .collect();
        if std::env::var_os("OXINFER_DEBUG").is_some() {
            let floats: usize = mamba.iter().map(|m| m.0.len() + m.1.len()).sum();
            eprintln!("[Nemotron: checkpoint of position {pos}, {:.1} MB]", floats as f64 * 4e-6);
        }
        let at = self.checkpoints.partition_point(|c| c.pos < pos);
        self.checkpoints.insert(at, std::sync::Arc::new(Checkpoint { pos, mamba }));
        while self.checkpoints.len() > max {
            self.checkpoints.remove(if max > 1 { 1 } else { 0 });
        }
    }

    /// Whether there is a checkpoint of position `pos`.
    pub fn has_checkpoint(&self, pos: usize) -> bool {
        self.checkpoints.iter().any(|c| c.pos == pos)
    }

    /// The positions of the checkpoints, lowest first.
    pub fn checkpoint_positions(&self) -> Vec<usize> {
        self.checkpoints.iter().map(|c| c.pos).collect()
    }

    /// The latest position up to `len` that the session can go back to ([`Self::cut_to`]):
    /// the current one when `len` is not below it, else the latest checkpoint up to `len` (0
    /// when none).
    pub fn reachable(&self, len: usize) -> usize {
        if len >= self.pos {
            return self.pos;
        }
        self.checkpoints.iter().map(|c| c.pos).filter(|&p| p <= len).max().unwrap_or(0)
    }

    /// Goes back to position `len`, a checkpoint's: the Mamba states are copied back into the
    /// session's own buffers (those GPU decoding reads in place; the device is told they
    /// changed) and the KV caches cut back (their device copies sync from there at the next
    /// pass). The logits from there are those of a session that ran the same tokens up to
    /// `len` in the same passes and nothing after, bit for bit.
    pub fn cut_to(&mut self, len: usize) -> Result<()> {
        if len >= self.pos {
            return Ok(());
        }
        let Some(cp) = self.checkpoints.iter().find(|c| c.pos == len).cloned() else {
            bail!("Nemotron: no checkpoint of position {len} to go back to (at {})", self.pos);
        };
        let mut from = cp.mamba.iter();
        for st in &mut self.layers {
            match st {
                LayerState::Mamba { conv, ssm } => {
                    let (c, s) = from.next().context("Nemotron: the checkpoint holds other states")?;
                    if c.len() != conv.len() || s.len() != ssm.len() {
                        bail!("Nemotron: the checkpoint of position {len} holds other states");
                    }
                    conv.copy_from_slice(c);
                    ssm.copy_from_slice(s);
                }
                LayerState::Attn(cache) => cache.truncate(len),
                LayerState::None => {}
            }
        }
        self.pos = len;
        self.gpu_kept = false;
        self.checkpoints.retain(|c| c.pos <= len);
        Ok(())
    }
}

/// The Mamba state at one position and all the attention rows up to it. The host buffers
/// are current after device steps too, just as for an in-memory checkpoint. The spare set,
/// device copies and earlier checkpoints can all be left out.
impl crate::snapshot::SessionState for NemotronSession {
    fn write_state<W: std::io::Write>(&self, w: &mut crate::snapshot::SnapWriter<W>) -> Result<()> {
        w.u64s("nemotron.pos", &[self.pos as u64])?;
        w.f32s("nemotron.dt", &[self.dt_min, self.dt_max])?;
        for (i, layer) in self.layers.iter().enumerate() {
            match layer {
                LayerState::Mamba { conv, ssm } => {
                    w.f32s(&format!("nemotron.{i}.conv"), conv)?;
                    w.f32s(&format!("nemotron.{i}.ssm"), ssm)?;
                }
                LayerState::Attn(c) => crate::snapshot::write_kv(w, &format!("nemotron.{i}"), c)?,
                LayerState::None => {}
            }
        }
        Ok(())
    }

    fn read_state(&mut self, r: &mut crate::snapshot::SnapReader) -> Result<()> {
        let pos = usize::try_from(r.u64s_exact("nemotron.pos", 1)?[0])?;
        let dt = r.f32s("nemotron.dt", 2)?;
        if !(dt[0] >= 0.0 && dt[0].is_finite() && dt[0] <= dt[1]) {
            bail!("snapshot: invalid Nemotron time step limits");
        }
        for (i, layer) in self.layers.iter_mut().enumerate() {
            match layer {
                LayerState::Mamba { conv, ssm } => {
                    r.f32s_into(&format!("nemotron.{i}.conv"), conv)?;
                    r.f32s_into(&format!("nemotron.{i}.ssm"), ssm)?;
                }
                LayerState::Attn(c) => crate::snapshot::read_kv(r, &format!("nemotron.{i}"), c, pos)?,
                LayerState::None => {}
            }
        }
        self.pos = pos;
        (self.dt_min, self.dt_max) = (dt[0], dt[1]);
        self.gpu_kept = false;
        self.checkpoints.clear();
        Ok(())
    }

    fn truncatable(&self) -> bool {
        false
    }
}

/// How a checkpoint names the language model's tensors.
struct Names {
    /// `backbone.layers.` and the like.
    layers: &'static str,
    embed: &'static str,
    norm: &'static str,
    head: &'static str,
}

const NAMES: [Names; 4] = [
    // transformers' save_pretrained, and GGUF files through `gguf_name`.
    Names {
        layers: "model.layers.",
        embed: "model.embeddings.weight",
        norm: "model.norm_f.weight",
        head: "lm_head.weight",
    },
    // The release.
    Names {
        layers: "backbone.layers.",
        embed: "backbone.embeddings.weight",
        norm: "backbone.norm_f.weight",
        head: "lm_head.weight",
    },
    // NeMo's speech LM export.
    Names {
        layers: "llm.model.layers.",
        embed: "llm.model.embed_tokens.weight",
        norm: "llm.model.norm.weight",
        head: "llm.lm_head.weight",
    },
    // A speech LM saved by transformers.
    Names {
        layers: "model.language_model.layers.",
        embed: "model.language_model.embeddings.weight",
        norm: "model.language_model.norm_f.weight",
        head: "lm_head.weight",
    },
];

/// Whether a device that keeps its copy of a model's weights (`device_bytes`) in the host's
/// own memory has room for it: of the `available` bytes the system can give without swapping
/// (the mapped checkpoint's pages count: they are given back), an eighth of the machine's
/// `total` must remain after the copy. Measured on a DGX Spark (131 GB) with Nemotron 3.5
/// Transcribe in bf16, its transposed experts the host's own memory: the device's 62 GB were
/// admitted weight by weight by the 2 GB reserve of every upload, the load took 263 s where
/// the CPU's takes 89, the process reached 118.7 GB and the machine's 15 GB of swap were
/// full with 1 GB free.
pub fn unified_room(device_bytes: u64, available: u64, total: u64) -> bool {
    available.checked_sub(device_bytes).is_some_and(|rest| rest >= total / 8)
}

/// The int8 planes a model's decode kernels round activations to
/// ([`crate::quant::ActPlanes`]: the CPU's kernels over quantized matrices, q8, q4 and GGUF
/// blocks, and a device's int8 matvecs, [`crate::gpu::decode::Graph::act_planes`]), and those
/// of the output head's input: [`DECODE_PLANES`] for every product and [`HEAD_PLANES`] at most
/// for the head, or `OXINFER_NEMOTRON_ACT_PLANES`: one digit for all (`1`: one plane, the
/// kernels' rounding before December 20) or five (the dense projections, the experts' up,
/// their down, a dense MLP's down, the head).
pub fn default_act_planes() -> (crate::quant::ActPlanes, usize) {
    static M: std::sync::OnceLock<(crate::quant::ActPlanes, usize)> = std::sync::OnceLock::new();
    *M.get_or_init(|| {
        let v = std::env::var("OXINFER_NEMOTRON_ACT_PLANES").ok();
        match v.as_deref().and_then(crate::quant::ActPlanes::parse) {
            Some((p, more)) => (p, more.first().copied().unwrap_or(p.dense)),
            None => (crate::quant::ActPlanes::all(DECODE_PLANES), DECODE_PLANES.min(HEAD_PLANES)),
        }
    })
}

/// The planes of [`default_act_planes`] without the environment's: three, as the other
/// routed models take. One plane (7 bits a value, the kernels' rounding until December 20)
/// is not a small rounding on this family. Nemotron-Labs Cascade 3 on an M3 Ultra's CPU,
/// the 161 positions of a text as one-token steps against the bf16 reference: 2.8e-2 nats
/// in mean as `q8` and 9.8e-2 as `q4` with one plane, 1.4e-2 and 6.5e-2 with three, which
/// is what the float products of the same matrices give (two planes: 1.4e-2 and 6.7e-2);
/// the rounding alone was as much as `q8`'s own. Nemotron-Labs-Image's Q4_0 file, whose
/// steps spread their probability over 196,560 visual tokens: 6.5e-3 nats a step from the
/// float products with one plane, 0.00000 with three, and on a DGX Spark its load's check
/// took the CUDA device out of use at 1.56 nats (the device's int8 matvecs round as the
/// CPU's kernels do, each its own way through the routed experts). Three planes cost the
/// CPU's steps 1 to 3% as `q8` / `q4` and 9% on a Q4_K_M GGUF file on the M3 Ultra, 6% as
/// `q4` on a DGX Spark, and nothing that shows on its CUDA device (docs/nemotron.md).
pub const DECODE_PLANES: usize = 3;

/// Most planes of the output head's input by default: its rounding moves the logits and
/// nothing after them, and its matrix is the largest a token reads.
pub const HEAD_PLANES: usize = 2;

pub struct NemotronModel<'a> {
    pub cfg: NemotronConfig,
    pub quant: Quant,
    embed: Table<'a>,
    lm_head: Lin<'a>,
    /// The checkpoint's name of the LM head.
    head_name: &'static str,
    /// The rows of the LM head [`Self::forward_rows`] gives, as a matrix of their own when the
    /// head can be cut ([`Self::load_head_rows`]).
    head_rows: Option<(std::ops::Range<usize>, Option<Lin<'a>>)>,
    final_norm: Vec<f32>,
    layers: Vec<Layer<'a>>,
    /// The int8 planes the decode kernels round activations to, and those of the output
    /// head's input: [`default_act_planes`] at load.
    pub act_planes: (crate::quant::ActPlanes, usize),
    /// Every pass on the CPU whatever device is active: set at load on a device that shares
    /// the host's memory when its copy of the weights does not fit beside the host's
    /// ([`unified_room`]). NeMo's speech LM export in bf16 is the case: its experts are
    /// transposed into the host's own memory (63 GB of the machine taken after the load), and a
    /// DGX Spark's 131 GB do not hold 62 GB more of them for the device.
    pub host_only: bool,
    /// New sessions' attention caches store half keys and values (`kv_cache=f16`; None: half
    /// where the device's copies are, [`crate::gpu::session_kv_half`], unless [`Self::host_only`]).
    pub kv_half: Option<bool>,
    /// Managed reads for mapped blocks, routed experts and the head.
    stream: Option<crate::stream::StreamHook>,
    /// The GPU decode plan (`crate::gpu::decode`), compiled on first use.
    gpu_plans: crate::gpu::decode::PlanCache,
    /// The split between host and device of a model too large for its CUDA card
    /// (`gpu_hybrid::Hybrid`), decided at the first plan asked for and looked at again while it
    /// runs.
    hybrid: crate::gpu::decode::HybridCell<gpu_hybrid::Hybrid>,
}

struct Loader<'a, 'c> {
    files: &'a ModelFiles,
    cfg: &'c NemotronConfig,
    quant: Quant,
    /// Float32 matrices used exactly as stored: the small reference checkpoints. A full-size
    /// float32 release (nvidia/Nemotron-Labs-Image-30B-A3B, 130 GB) is converted to the
    /// precision asked for instead.
    exact_f32: bool,
    shim: std::collections::HashMap<String, usize>,
}

/// Checkpoints up to this size keep their float32 matrices as float32.
const EXACT_F32_BYTES: u64 = 4 << 30;

impl<'a> Loader<'a, '_> {
    fn getf(&self, full: &str, n: usize) -> Result<Vec<f32>> {
        let info = self.files.info(full).with_context(|| format!("missing tensor {full}"))?;
        if info.shape.iter().product::<usize>() != n {
            bail!("tensor {full} has shape {:?}, expected {n} values", info.shape);
        }
        self.files.f32(full)
    }

    /// A matrix: GGUF blocks as stored, float32 tensors of a small checkpoint exactly, others
    /// through `load_lin`.
    fn lin(&self, full: &str, n_out: usize, n_in: usize) -> Result<Lin<'a>> {
        let n_in = self.input_width(full, n_in)?;
        if let Some(info) = self.files.info(full)
            && self.exact_f32
            && info.dtype == "F32"
            && self.files.ggml(full).is_none()
        {
            if info.shape.iter().product::<usize>() != n_out * n_in {
                bail!("tensor {full} has shape {:?}, expected [{n_out}, {n_in}]", info.shape);
            }
            self.files.note_use(full, true, false);
            return Lin::from_gguf(crate::ggml::GgmlType::F32, self.files.bytes(full)?, n_out, n_in);
        }
        load_lin(self.files, full, n_out, n_in, self.quant_of(full))
    }

    /// The precision matrix `full` is loaded in. Under `--quant q4` only the routed experts
    /// are 4-bit: the matrices every token goes through (Mamba-2's two projections, the
    /// attention's, the shared experts, the head) stay in q8. On Nemotron-Labs Cascade 3,
    /// 161 positions of text against the bf16 model: KL 0.34 and the same top token at 105
    /// with everything in q4 (the load until December 2026), 0.066 and 141 this way (q8
    /// throughout: 0.013 and 141), for 2.85 GB read a token instead of 1.81; the routed
    /// experts in q8 instead change nothing (0.32). `OXINFER_NEMOTRON_KEEP` overrides it by
    /// parts of tensor names (`part:q4,part:bf16`; `weight:q4` is the old load).
    fn quant_of(&self, full: &str) -> Quant {
        if let Ok(v) = std::env::var("OXINFER_NEMOTRON_KEEP") {
            for (part, q) in v.split(',').filter_map(|e| e.split_once(':')) {
                if full.contains(part)
                    && let Some(q) = Quant::parse(q)
                {
                    return q;
                }
            }
        }
        let routed = full.contains(".experts.") || full.ends_with("gate_and_up_projs") || full.ends_with("down_projs");
        if self.quant == Quant::Q4 && !routed {
            Quant::Q8
        } else {
            self.quant
        }
    }

    /// The matrices `[n_out, n_in]` of the `n` experts under `ep` (`...experts.`), `kind` being
    /// `up` or `down`: stacked (`up_proj`, `[n, n_out, n_in]`), one module per expert
    /// (`{e}.up_proj.weight`), or NeMo's stack with the matrix axes swapped (`gate_and_up_projs`
    /// / `down_projs`, `[n, n_in, n_out]`).
    fn experts(&self, ep: &str, kind: &str, n: usize, n_out: usize, n_in: usize) -> Result<Vec<Lin<'a>>> {
        let stacked = format!("{ep}{kind}_proj");
        if stored(self.files, &stacked) {
            let n_in = self.input_width(&stacked, n_in)?;
            // Stacked float32 experts (a tiny reference checkpoint): exact, one view per expert.
            if let Some(info) = self.files.info(&stacked)
                && self.exact_f32
                && info.dtype == "F32"
                && self.files.ggml(&stacked).is_none()
            {
                if info.shape != [n, n_out, n_in] {
                    bail!("tensor {stacked} has shape {:?}, expected [{n}, {n_out}, {n_in}]", info.shape);
                }
                self.files.note_use(&stacked, true, false);
                return self
                    .files
                    .bytes(&stacked)?
                    .chunks(n_out * n_in * 4)
                    .map(|b| Lin::from_gguf(crate::ggml::GgmlType::F32, b, n_out, n_in))
                    .collect();
            }
            return load_lin_experts(self.files, &stacked, n, n_out, n_in, self.quant_of(&stacked));
        }
        if stored(self.files, &format!("{ep}0.{kind}_proj.weight")) {
            return (0..n)
                .map(|e| self.lin(&format!("{ep}{e}.{kind}_proj.weight"), n_out, n_in))
                .collect();
        }
        let swapped = format!("{ep}{}", if kind == "up" { "gate_and_up_projs" } else { "down_projs" });
        let info = self
            .files
            .info(&swapped)
            .with_context(|| format!("missing the experts' {kind} projections ({stacked}, {ep}0.{kind}_proj.weight or {swapped})"))?;
        if info.shape != [n, n_in, n_out] {
            bail!("tensor {swapped} has shape {:?}, expected [{n}, {n_in}, {n_out}]", info.shape);
        }
        self.files.note_use(&swapped, true, false);
        // bf16 bits of the stored values (a float32 tensor is rounded, exactly so when its
        // values are bf16's, as a tiny reference checkpoint's are).
        let owned: Vec<u16>;
        let src: &[u16] = if info.dtype == "BF16" {
            self.files.bf16(&swapped)?
        } else {
            owned = self
                .files
                .f32(&swapped)?
                .iter()
                .map(|x| half::bf16::from_f32(*x).to_bits())
                .collect();
            &owned
        };
        let quant = self.quant;
        let mut out = Vec::with_capacity(n);
        for w in src.chunks(n_in * n_out) {
            let mut t = PageVec::<u16>::zeroed(n_out * n_in);
            transpose_bf16(w, n_in, n_out, &mut t);
            out.push(match quant {
                Quant::Bf16 => Lin::bf16_owned(t),
                Quant::Q8 => Lin::q8(quantize_bf16(&t, n_out, n_in)),
                Quant::Q4 => Lin::q4(quantize_q4(&t, n_out, n_in)),
            });
        }
        Ok(out)
    }

    fn mlp(&self, p: &str, inter: usize) -> Result<Mlp<'a>> {
        let h = self.cfg.hidden_size;
        Ok(Mlp {
            up: self.lin(&format!("{p}up_proj.weight"), inter, h)?,
            down: self.lin(&format!("{p}down_proj.weight"), h, inter)?,
            inter,
        })
    }

    fn mamba(&self, mp: &str) -> Result<Mamba<'a>> {
        let c = self.cfg;
        let (h, nh, k) = (c.hidden_size, c.mamba_num_heads, c.conv_kernel);
        let (inner, cd) = (c.mamba_inner(), c.conv_dim());
        // `[channels, 1, kernel]` as `[kernel][channels]`.
        let conv_rows = self.getf(&format!("{mp}conv1d.weight"), cd * k)?;
        let rows = &conv_rows;
        let mut conv_w = vec![0f32; cd * k];
        for (ch, r) in rows.chunks(k).enumerate() {
            for (j, &x) in r.iter().enumerate() {
                conv_w[j * cd + ch] = x;
            }
        }
        // NeMo keeps the float32 parameters in a module of their own.
        let fp = if self.files.has(&format!("{mp}_fp32_params.dt_bias")) {
            format!("{mp}_fp32_params.")
        } else {
            mp.to_string()
        };
        let a = if self.files.has(&format!("{mp}ssm_a")) {
            self.getf(&format!("{mp}ssm_a"), nh)?
        } else {
            self.getf(&format!("{fp}A_log"), nh)?.iter().map(|a| -a.exp()).collect()
        };
        Ok(Mamba {
            in_proj: self.lin(&format!("{mp}in_proj.weight"), inner + cd + nh, h)?,
            conv_w,
            conv_rows,
            conv_b: self.getf(&format!("{mp}conv1d.bias"), cd)?,
            dt_bias: self.getf(&format!("{fp}dt_bias"), nh)?,
            a,
            d: self.getf(&format!("{fp}D"), nh)?,
            norm: self.getf(&format!("{mp}norm.weight"), inner)?,
            out_proj: self.lin(&format!("{mp}out_proj.weight"), h, inner)?,
        })
    }

    fn layer(&self, names: &Names, l: usize) -> Result<Layer<'a>> {
        let c = self.cfg;
        let h = c.hidden_size;
        let lp = format!("{}{l}.", names.layers);
        let mp = format!("{lp}mixer.");
        let mixer = match c.blocks[l] {
            Block::Mamba => Mixer::Mamba(self.mamba(&mp)?),
            Block::Attention => {
                let (q, kv) = (c.num_attention_heads * c.head_dim, c.num_key_value_heads * c.head_dim);
                Mixer::Attn(Attn {
                    q: self.lin(&format!("{mp}q_proj.weight"), q, h)?,
                    k: self.lin(&format!("{mp}k_proj.weight"), kv, h)?,
                    v: self.lin(&format!("{mp}v_proj.weight"), kv, h)?,
                    o: self.lin(&format!("{mp}o_proj.weight"), h, q)?,
                })
            }
            Block::Moe => {
                let (ne, mi) = (c.n_routed_experts, c.moe_intermediate_size);
                let ep = format!("{mp}experts.");
                let bn = format!("{mp}gate.e_score_correction_bias");
                Mixer::Moe(Moe {
                    router: self.getf(&format!("{mp}gate.weight"), ne * h)?,
                    bias: if self.files.has(&bn) { self.getf(&bn, ne)? } else { vec![0.0; ne] },
                    up: self.experts(&ep, "up", ne, mi, h)?,
                    down: self.experts(&ep, "down", ne, h, mi)?,
                    shared: self.mlp(&format!("{mp}shared_experts."), c.moe_shared_expert_intermediate_size)?,
                })
            }
            Block::Mlp => Mixer::Mlp(self.mlp(&mp, c.intermediate_size)?),
        };
        Ok(Layer {
            norm: self.getf(&format!("{lp}norm.weight"), h)?,
            mixer,
        })
    }
}

/// `dst` (`[cols, rows]`) = the transpose of `src` (`[rows, cols]`), row by row of `dst`.
fn transpose_bf16(src: &[u16], rows: usize, cols: usize, dst: &mut [u16]) {
    debug_assert_eq!(src.len(), rows * cols);
    let sp = SendU16(dst.as_mut_ptr());
    crate::pool::run(cols, &|c| {
        // SAFETY: each task writes its own row of `dst`.
        let row = unsafe { std::slice::from_raw_parts_mut(sp.get().add(c * rows), rows) };
        for (r, o) in row.iter_mut().enumerate() {
            *o = src[r * cols + c];
        }
    });
}

#[derive(Clone, Copy)]
struct SendU16(*mut u16);
unsafe impl Send for SendU16 {}
unsafe impl Sync for SendU16 {}
impl SendU16 {
    #[inline(always)]
    fn get(self) -> *mut u16 {
        self.0
    }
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

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// `relu(x)^2` in place.
fn relu2(x: &mut [f32]) {
    for v in x.iter_mut() {
        let r = v.max(0.0);
        *v = r * r;
    }
}

/// One head's Mamba-2 update, including the readout and skip connection.
#[allow(clippy::too_many_arguments)]
fn mamba_state(s: &mut [f32], da: f32, dt: f32, d: f32, x: &[f32], b: &[f32], c: &[f32], y: &mut [f32]) {
    debug_assert_eq!(s.len(), b.len() * x.len());
    debug_assert_eq!(x.len(), y.len());
    debug_assert_eq!(b.len(), c.len());
    #[cfg(target_arch = "x86_64")]
    if b.len() == 128 && simd::avx2() {
        let rows = s.as_chunks_mut::<128>().0;
        let (b, c) = (b.try_into().unwrap(), c.try_into().unwrap());
        // SAFETY: both paths require AVX2. The wider one checks for AVX-512F as well.
        unsafe {
            if simd::avx512() && x.len().is_multiple_of(4) {
                return mamba_state_avx512(rows, da, dt, d, x, b, c, y);
            }
            return mamba_state_avx2(rows, da, dt, d, x, b, c, y);
        }
    }
    for ((r, &v), o) in s.chunks_mut(b.len()).zip(x).zip(y) {
        *o = mamba_state_row(r, da, dt * v, b, c) + d * v;
    }
}

/// Fixed bounds give the compiler eight lanes for the running sums.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn mamba_state_avx2(s: &mut [[f32; 128]], da: f32, dt: f32, d: f32, x: &[f32], b: &[f32; 128], c: &[f32; 128], y: &mut [f32]) {
    for ((r, &v), o) in s.iter_mut().zip(x).zip(y) {
        let dx = dt * v;
        let mut acc = [0f32; 8];
        for g in 0..16 {
            for (j, a) in acc.iter_mut().enumerate() {
                let i = g * 8 + j;
                r[i] = r[i] * da + dx * b[i];
                *a += r[i] * c[i];
            }
        }
        *o = acc.into_iter().sum::<f32>() + d * v;
    }
}

/// Update four rows at a time so each group of B and C gets four uses.
/// Keep the eight running sums of mamba_state_row in each row, adding
/// the low and then the high half of every vector of 16 products.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn mamba_state_avx512(s: &mut [[f32; 128]], da: f32, dt: f32, d: f32, x: &[f32], b: &[f32; 128], c: &[f32; 128], y: &mut [f32]) {
    use std::arch::x86_64::*;
    let da = _mm512_set1_ps(da);
    for ((rs, xs), out) in s
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(x.as_chunks::<4>().0)
        .zip(y.as_chunks_mut::<4>().0)
    {
        let mut acc = [_mm256_setzero_ps(); 4];
        let dx = xs.map(|v| _mm512_set1_ps(dt * v));
        for i in (0..128).step_by(16) {
            // SAFETY: b, c and each of the four disjoint rows have
            // 128 floats. The final unaligned vector spans 112..128.
            unsafe {
                let b = _mm512_loadu_ps(b.as_ptr().add(i));
                let c = _mm512_loadu_ps(c.as_ptr().add(i));
                for p in 0..4 {
                    let r = rs[p].as_mut_ptr().add(i);
                    let v = _mm512_add_ps(_mm512_mul_ps(_mm512_loadu_ps(r), da), _mm512_mul_ps(dx[p], b));
                    _mm512_storeu_ps(r, v);
                    let v = _mm512_mul_ps(v, c);
                    acc[p] = _mm256_add_ps(acc[p], _mm512_castps512_ps256(v));
                    acc[p] = _mm256_add_ps(acc[p], _mm256_castsi256_ps(_mm512_extracti64x4_epi64::<1>(_mm512_castps_si512(v))));
                }
            }
        }
        for p in 0..4 {
            let mut lanes = [0f32; 8];
            // SAFETY: the array has space for all eight lanes.
            unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), acc[p]) };
            out[p] = lanes.into_iter().sum::<f32>() + d * xs[p];
        }
    }
}

/// One Mamba state row and its readout in one pass. Preserve the separate
/// products of `scale_inplace` and `axpy` and the eight running sums of `dot`.
#[inline]
fn mamba_state_row(s: &mut [f32], da: f32, dx: f32, b: &[f32], c: &[f32]) -> f32 {
    debug_assert_eq!(s.len(), b.len());
    debug_assert_eq!(s.len(), c.len());
    let (rows, tail) = s.as_chunks_mut::<8>();
    let (bs, bt) = b.as_chunks::<8>();
    let (cs, ct) = c.as_chunks::<8>();
    let mut acc = [0f32; 8];
    for ((r, b), c) in rows.iter_mut().zip(bs).zip(cs) {
        for j in 0..8 {
            r[j] = r[j] * da + dx * b[j];
            acc[j] += r[j] * c[j];
        }
    }
    let mut out = acc.into_iter().sum::<f32>();
    for ((r, b), c) in tail.iter_mut().zip(bt).zip(ct) {
        *r = *r * da + dx * b;
        out += *r * c;
    }
    out
}

/// Whether the checkpoint holds tensor `name`, as released or as `--save-quantized` writes a
/// matrix (`{name}.q8` / `{name}.q4`).
fn stored(files: &ModelFiles, name: &str) -> bool {
    files.has(name) || files.has(&format!("{name}.q8")) || files.has(&format!("{name}.q4"))
}

/// The precision `--save-quantized` stores this family's embedding table in (`None`: not a
/// Nemotron-H checkpoint). Under `--quant q4` it is q8, as the matrices every token goes
/// through (`Loader::quant_of`): on Cascade 3 a copy with the table in 4 bits was 0.131 nats
/// from the bf16 model over 161 positions of text where the load from bf16 (whose table stays
/// in bf16) is at 0.066, for 0.18 GB of a file of 18. `OXINFER_TABLE_QUANT` overrides it as
/// for the other families.
pub fn saved_table_quant(files: &ModelFiles, quant: Quant) -> Option<Quant> {
    NAMES.iter().find(|n| stored(files, n.embed) && files.has(n.norm))?;
    let env = std::env::var("OXINFER_TABLE_QUANT").ok().and_then(|v| Quant::parse(&v));
    Some(env.unwrap_or(if quant == Quant::Q4 { Quant::Q8 } else { quant }))
}

impl<'a> NemotronModel<'a> {
    pub fn load(cfg: NemotronConfig, files: &'a ModelFiles, quant: Quant) -> Result<Self> {
        let quant = Quant::stored(files).unwrap_or(quant);
        let names = NAMES
            .iter()
            .find(|n| stored(files, n.embed))
            .context("cannot find the token embedding (backbone.embeddings.weight, model.embeddings.weight or llm.model.embed_tokens.weight) in the checkpoint")?;
        let ld = Loader {
            files,
            cfg: &cfg,
            quant,
            exact_f32: files.total_bytes() <= EXACT_F32_BYTES,
            shim: shim::widths(files, cfg.blocks.len())?,
        };
        let (h, v) = (cfg.hidden_size, cfg.vocab_size);
        let embed = Table::load(files, names.embed, v, h, saved_table_quant(files, quant).unwrap_or(quant))?;
        let lm_head = ld.lin(names.head, v, h)?;
        let final_norm = ld.getf(names.norm, h)?;
        let mut layers = Vec::with_capacity(cfg.blocks.len());
        for l in 0..cfg.blocks.len() {
            layers.push(ld.layer(names, l).with_context(|| format!("layer {l}"))?);
        }
        let padded = !ld.shim.is_empty();
        let mut model = Self {
            cfg,
            quant,
            embed,
            lm_head,
            head_name: names.head,
            head_rows: None,
            final_norm,
            layers,
            act_planes: default_act_planes(),
            host_only: false,
            stream: None,
            kv_half: None,
            gpu_plans: Default::default(),
            hybrid: Default::default(),
        };
        if padded && crate::gpu::active().is_some() {
            eprintln!("[device: cpu for this model: ShimQuant input padding requires the CPU kernels]");
        }
        model.host_only = padded || model.device_lacks_room();
        Ok(model)
    }

    /// Bytes of the model's matrices as loaded: about what a device's copy of them takes.
    pub fn weight_bytes(&self) -> usize {
        let mut n = self.lm_head.bytes();
        let all = |ws: &[Lin]| ws.iter().map(Lin::bytes).sum::<usize>();
        let mlp = |m: &Mlp| m.up.bytes() + m.down.bytes();
        for l in &self.layers {
            n += match &l.mixer {
                Mixer::Mamba(m) => m.in_proj.bytes() + m.out_proj.bytes(),
                Mixer::Attn(a) => a.q.bytes() + a.k.bytes() + a.v.bytes() + a.o.bytes(),
                Mixer::Moe(m) => mlp(&m.shared) + all(&m.up) + all(&m.down),
                Mixer::Mlp(m) => mlp(m),
            };
        }
        n
    }

    /// Whether the active device is one that keeps its copy of the weights in the host's own
    /// memory ([`crate::gpu::Backend::prefers_mapped_weights`]: a unified-memory CUDA device)
    /// and that copy does not fit beside what the host holds now ([`unified_room`]); the model
    /// then computes on the CPU, and says so once. `OXINFER_NEMOTRON_DEVICE_ROOM=0` skips the
    /// question (the device is taken whatever the memory).
    fn device_lacks_room(&self) -> bool {
        if std::env::var("OXINFER_NEMOTRON_DEVICE_ROOM").is_ok_and(|v| v == "0") {
            return false;
        }
        let Some(be) = crate::gpu::active().filter(|b| b.prefers_mapped_weights()) else {
            return false;
        };
        let (Some(available), Some(total)) = (crate::platform::available_memory(), crate::platform::total_memory()) else {
            return false;
        };
        let bytes = self.weight_bytes() as u64;
        if unified_room(bytes, available, total) {
            return false;
        }
        eprintln!(
            "[device: cpu for this model: the {}'s copy of its weights ({:.1} GB) would leave the machine {:.1} GB of its {:.0} GB ({:.1} GB are available beside what the host holds{})]",
            be.name(),
            bytes as f64 / 1e9,
            (available as f64 - bytes as f64) / 1e9,
            total as f64 / 1e9,
            available as f64 / 1e9,
            if self.quant == Quant::Bf16 {
                "; --quant q8 or q4 takes less of both"
            } else {
                ""
            },
        );
        true
    }

    pub fn new_session(&self) -> NemotronSession {
        let c = &self.cfg;
        NemotronSession {
            layers: self
                .layers
                .iter()
                .map(|l| match &l.mixer {
                    Mixer::Mamba(_) => LayerState::Mamba {
                        conv: PageVec::zeroed((c.conv_kernel - 1) * c.conv_dim()),
                        ssm: PageVec::zeroed_state(c.mamba_inner() * c.ssm_state_size),
                    },
                    Mixer::Attn(_) => {
                        // (Half where the device's copies are, `crate::gpu::session_kv_half`;
                        // not for a model kept off the device, whose passes are the CPU's.)
                        // (q8 where the device's are, `gpu_kv=q8`.)
                        let fmt = match self.kv_half {
                            Some(true) => crate::model::KvFmt::F16,
                            Some(false) => crate::model::KvFmt::F32,
                            None if self.host_only => crate::model::KvFmt::F32,
                            None => crate::gpu::session_kv_fmt(|| !self.gpu_plans.never(0)),
                        };
                        let mut kv = LayerCache::new_fmt(c.num_key_value_heads, c.head_dim, fmt);
                        if let Some(n) = c.context_length {
                            kv.set_limit(n);
                        }
                        LayerState::Attn(kv)
                    }
                    _ => LayerState::None,
                })
                .collect(),
            pos: 0,
            dt_min: c.time_step_limit.0 as f32,
            dt_max: c.time_step_limit.1 as f32,
            iv: Default::default(),
            gpu: Default::default(),
            gpu_kept: false,
            spare: Default::default(),
            checkpoints: Vec::new(),
        }
    }

    /// Weight bytes read per decoded token (the routed experts at top-k).
    pub fn streamed_bytes(&self) -> usize {
        let mut n = self.lm_head.bytes();
        let mlp = |m: &Mlp| m.up.bytes() + m.down.bytes();
        for l in &self.layers {
            n += match &l.mixer {
                Mixer::Mamba(m) => m.in_proj.bytes() + m.out_proj.bytes(),
                Mixer::Attn(a) => a.q.bytes() + a.k.bytes() + a.v.bytes() + a.o.bytes(),
                Mixer::Moe(m) => mlp(&m.shared) + self.cfg.num_experts_per_tok * (m.up[0].bytes() + m.down[0].bytes()),
                Mixer::Mlp(m) => mlp(m),
            };
        }
        n
    }

    /// Until the guard drops, this thread's decode kernels round activations to the model's
    /// planes ([`Self::act_planes`]), or to a caller's where those are more (the device
    /// check's exact reference runs a model inside three).
    fn planes(&self) -> impl Drop {
        crate::quant::act_planes_scope_at_least(self.act_planes.0)
    }

    /// [`Self::planes`] for the output head's input.
    fn head_planes(&self) -> impl Drop {
        crate::quant::act_planes_scope_at_least(crate::quant::ActPlanes::all(self.act_planes.1))
    }

    /// LM-head logits `[t, vocab]` for final-normed hidden states `[t, hidden]`.
    pub fn logits(&self, hidden: &[f32], t: usize) -> Vec<f32> {
        let _host = crate::gpu::cpu_scope(self.host_only);
        let c = &self.cfg;
        let _unit = crate::stream::enter(&self.stream, self.layers.len());
        let _timer = prof::start(Cat::Head);
        let _planes = self.head_planes();
        let mut logits = vec![0f32; t * c.vocab_size];
        linear(&self.lm_head, c.vocab_size, c.hidden_size, hidden, t, &mut logits);
        logits
    }

    /// Loads rows `rows` of the LM head as a matrix of their own, for passes whose logits only
    /// those rows matter in ([`Self::forward_rows`]: an image's visual tokens, 60% of the
    /// vocabulary). GGUF blocks are borrowed from the file; a float checkpoint's rows are
    /// converted at the model's precision (a copy of that part of the head). A GGUF head
    /// interleaved for the CPU kernels at load is not cut: the passes then compute all of it.
    pub fn load_head_rows(&mut self, files: &'a ModelFiles, rows: std::ops::Range<usize>) -> Result<()> {
        let (h, v) = (self.cfg.hidden_size, self.cfg.vocab_size);
        if rows.is_empty() || rows.end > v {
            bail!("head rows {rows:?} out of the vocabulary ({v})");
        }
        let n = rows.len();
        let name = self.head_name;
        let lin = if let Some(g) = files.ggml(name) {
            match g {
                Ok((kind, bytes)) => {
                    let rb = bytes.len() / v;
                    Some(Lin::from_gguf(kind, &bytes[rows.start * rb..rows.end * rb], n, h)?)
                }
                // Interleaved four rows at a time at load (CPU decoding).
                Err(_) => None,
            }
        } else {
            let info = files.info(name).with_context(|| format!("missing tensor {name}"))?;
            let float = info.dtype == "F32" || info.dtype == "F16";
            let w = &files.bf16(name)?[rows.start * h..rows.end * h];
            let l = match self.quant {
                Quant::Bf16 => Lin::bf16(w),
                Quant::Q8 => Lin::q8(quantize_bf16(w, n, h)),
                Quant::Q4 => Lin::q4(quantize_q4(w, n, h)),
            };
            if float && self.quant != Quant::Bf16 {
                // SAFETY: `w` is not used past this point; the quantized matrix owns its data.
                unsafe { files.forget_converted(name) };
            }
            Some(l)
        };
        self.head_rows = Some((rows, lin));
        // Plans compiled before have no such head.
        self.gpu_plans = Default::default();
        self.hybrid = Default::default();
        Ok(())
    }

    /// The logits of the rows of [`Self::load_head_rows`] after running `tokens` (all of them
    /// when none were set).
    pub fn forward_rows(&self, sess: &mut NemotronSession, tokens: &[u32]) -> Vec<f32> {
        let _host = crate::gpu::cpu_scope(self.host_only);
        let Some((rows, head)) = &self.head_rows else {
            return self.forward(sess, tokens);
        };
        if let [tok] = tokens
            && let Some((_, Some(logits))) = self.gpu_step_with(sess, *tok, true, head.is_some())
        {
            return if head.is_some() { logits } else { logits[rows.clone()].to_vec() };
        }
        let h = self.cfg.hidden_size;
        let hs = self.forward_hidden(sess, tokens);
        let last = &hs[hs.len() - h..];
        let Some(head) = head else {
            return self.logits(last, 1)[rows.clone()].to_vec();
        };
        let _unit = crate::stream::enter(&self.stream, self.layers.len());
        let _timer = prof::start(Cat::Head);
        let _planes = self.head_planes();
        let mut logits = vec![0f32; rows.len()];
        linear(head, rows.len(), h, last, 1, &mut logits);
        logits
    }

    /// The input embedding of `token` (`[hidden]`).
    pub fn embed_row(&self, token: u32, out: &mut [f32]) {
        self.embed.row(token as usize, out);
    }

    /// Runs `tokens` and returns the logits after the last one.
    pub fn forward(&self, sess: &mut NemotronSession, tokens: &[u32]) -> Vec<f32> {
        let _host = crate::gpu::cpu_scope(self.host_only);
        if let [tok] = tokens
            && let Some((_, Some(logits))) = self.gpu_step(sess, *tok, true)
        {
            return logits;
        }
        let h = self.cfg.hidden_size;
        let hs = self.forward_hidden(sess, tokens);
        self.logits(&hs[hs.len() - h..], 1)
    }

    /// Runs `tokens` from `sess.pos`, appending to the state; returns the final-normed hidden
    /// states `[t, hidden]`.
    pub fn forward_hidden(&self, sess: &mut NemotronSession, tokens: &[u32]) -> Vec<f32> {
        self.forward_capture(sess, tokens, &[], &[], &mut Vec::new())
    }

    /// [`Self::forward_hidden`] with the embeddings of some positions replaced (`(position in
    /// tokens, embedding)`: audio soft tokens).
    pub fn forward_hidden_mm(&self, sess: &mut NemotronSession, tokens: &[u32], mm: &[(usize, &[f32])]) -> Vec<f32> {
        self.forward_capture(sess, tokens, mm, &[], &mut Vec::new())
    }

    /// [`Self::forward_hidden_mm`] that also writes to `feats` (`[t, layers.len() * hidden]`)
    /// the residual stream entering each of `layers`, `num_hidden_layers` standing for the last
    /// block's output before the final norm.
    pub fn forward_capture(
        &self,
        sess: &mut NemotronSession,
        tokens: &[u32],
        mm: &[(usize, &[f32])],
        layers: &[usize],
        feats: &mut Vec<f32>,
    ) -> Vec<f32> {
        let _host = crate::gpu::cpu_scope(self.host_only);
        if layers.is_empty()
            && let Some(hs) = self.gpu_prefill(sess, tokens, mm)
        {
            feats.clear();
            return hs;
        }
        // One token: the device's decode plan, as a reply's steps (the device self-check feeds
        // its steps through here: until December 2026 they ran on the host on both sides, and
        // the check never saw the decode kernels).
        if let ([tok], true, true) = (tokens, layers.is_empty(), mm.is_empty())
            && let Some((hs, _)) = self.gpu_step(sess, *tok, false)
        {
            feats.clear();
            return hs;
        }
        self.forward_capture_host(sess, tokens, mm, layers, feats)
    }

    /// [`Self::forward_capture`] on the host (the matmuls on the GPU backend where it takes them).
    fn forward_capture_host(
        &self,
        sess: &mut NemotronSession,
        tokens: &[u32],
        mm: &[(usize, &[f32])],
        layers: &[usize],
        feats: &mut Vec<f32>,
    ) -> Vec<f32> {
        self.forward_host_part(sess, tokens, mm, layers, feats, None, self.layers.len())
    }

    /// [`Self::forward_capture_host`] of part of the layers, those of a split between host and
    /// device (`gpu_hybrid`): with `back` (the first layer and the residual stream entering
    /// it, `[t, hidden]`) from there instead of the embeddings; up to layer `upto`, whose
    /// entering residual stream it then gives (no final norm, the session's position where it
    /// was, the device's states as they were).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_host_part(
        &self,
        sess: &mut NemotronSession,
        tokens: &[u32],
        mm: &[(usize, &[f32])],
        layers: &[usize],
        feats: &mut Vec<f32>,
        back: Option<(usize, Vec<f32>)>,
        upto: usize,
    ) -> Vec<f32> {
        let t = tokens.len();
        assert!(t > 0);
        // (A split model's host passes: no product on the device, which would copy a host
        // layer's weights into the room its device layers need.)
        let _cpu = crate::gpu::cpu_scope(self.hybrid.is_split());
        let _planes = self.planes();
        let c = &self.cfg;
        let h = c.hidden_size;
        let eps = c.layer_norm_epsilon as f32;
        let start = sess.pos;
        let timer = prof::start(Cat::Embed);
        let from = back.as_ref().map_or(0, |b| b.0);
        let mut x = match back {
            Some((_, x)) => x,
            None => {
                let mut x = vec![0f32; t * h];
                self.need_embeddings(tokens);
                // A token past the vocabulary (the audio locator, replaced below) reads row 0.
                for_chunks(&mut x, h, t > 1, |ti, row| {
                    let tk = tokens[ti] as usize;
                    self.embed.row(if tk < c.vocab_size { tk } else { 0 }, row);
                });
                for (p, e) in mm {
                    x[p * h..(p + 1) * h].copy_from_slice(e);
                }
                x
            }
        };
        drop(timer);
        let iv = sess.iv.active().then(|| sess.iv.clone());
        let point = |p: usize, x: &mut [f32]| {
            if let Some(iv) = &iv {
                iv.point(p, x, h, start);
            }
        };
        point(0, &mut x);
        let nf = layers.len();
        feats.clear();
        feats.resize(t * nf * h, 0.0);
        let mut capture = |l: usize, x: &[f32]| {
            for (k, _) in layers.iter().enumerate().filter(|e| *e.1 == l) {
                for ti in 0..t {
                    feats[(ti * nf + k) * h..(ti * nf + k + 1) * h].copy_from_slice(&x[ti * h..(ti + 1) * h]);
                }
            }
        };
        let dt_limit = (sess.dt_min, sess.dt_max);
        // (The host layers of a split pass leave the device's states alone.)
        if upto == self.layers.len() {
            sess.gpu_kept = false;
        }
        let mut hn = vec![0f32; t * h];
        let mut o = vec![0f32; t * h];
        for (l, layer) in self.layers.iter().enumerate().take(upto).skip(from) {
            let _unit = crate::stream::enter(&self.stream, l);
            capture(l, &x);
            // A Nemotron-H router consumes the residual after the preceding
            // block. Use its input as an estimate while that block runs.
            if t == 1
                && l + 1 < upto
                && let Some(stream) = &self.stream
                && stream.options().predict_experts
                && let Mixer::Moe(m) = &self.layers[l + 1].mixer
            {
                rmsnorm_f32w_rows(&x, h, &self.layers[l + 1].norm, eps, &mut hn);
                let mut logits = vec![0.; m.up.len()];
                crate::moe::router_logits(&m.router, &hn, h, 1, &mut logits);
                let routes = route_sigmoid(&logits, &m.bias, c.num_experts_per_tok, c.routed_scaling_factor as f32);
                // Read only the stronger half of the predicted routes.
                let best = &routes[..routes.len().div_ceil(2)];
                stream.prefetch_parts(l + 1, &best.iter().map(|r| r.0).collect::<Vec<_>>());
            }
            rmsnorm_f32w_rows(&x, h, &layer.norm, eps, &mut hn);
            o.fill(0.0);
            let hook = iv.as_ref().and_then(|s| s.hook(l, start));
            match (&layer.mixer, &mut sess.layers[l]) {
                (Mixer::Mamba(m), LayerState::Mamba { conv, ssm }) => self.mamba_forward(m, &hn, t, dt_limit, conv, ssm, &mut o),
                (Mixer::Attn(a), LayerState::Attn(cache)) => self.attn_forward(a, &hn, t, start, cache, &mut o),
                (Mixer::Moe(m), _) => self.moe_forward(l, m, &hn, t, &mut o, hook.as_ref()),
                (Mixer::Mlp(m), _) => self.mlp_forward(m, &hn, t, &mut o, hook.as_ref().filter(|k| k.edits(Target::Mlp)), Target::Mlp),
                _ => unreachable!("session of another model"),
            }
            add_inplace(&mut x, &o);
            point(2 * l + 2, &mut x);
        }
        if upto < self.layers.len() {
            return x;
        }
        capture(self.layers.len(), &x);
        rmsnorm_f32w_rows_inplace(&mut x, h, &self.final_norm, eps);
        sess.pos += t;
        x
    }

    /// Most sessions [`Self::host_step_batch`] reads as rows of one pass: what the
    /// batch-invariant decode kernels take, so that each row keeps the bits of its one-token
    /// pass: 7 rows of bf16 or float32 matrices, 15 of quantized ones (under
    /// `kernels::decode_max_scope`).
    fn host_batch_width(&self) -> usize {
        let float = |l: &Lin| {
            !matches!(
                l.as_ref(),
                crate::gpu::WeightRef::Q8(_) | crate::gpu::WeightRef::Q4(_) | crate::gpu::WeightRef::Gguf(_)
            )
        };
        let mlp = |m: &Mlp| float(&m.up) || float(&m.down);
        let any = float(&self.lm_head)
            || self.layers.iter().any(|l| match &l.mixer {
                Mixer::Mamba(m) => float(&m.in_proj) || float(&m.out_proj),
                Mixer::Attn(a) => float(&a.q) || float(&a.k) || float(&a.v) || float(&a.o),
                Mixer::Moe(m) => mlp(&m.shared),
                Mixer::Mlp(m) => mlp(m),
            });
        if any { 7 } else { 15 }
    }

    /// One token of each of 2 to [`Self::host_batch_width`] sessions on the host, the weights read
    /// once for all of them: the final-normed hidden states `[sessions, hidden]`, each row the
    /// bits of [`Self::forward_hidden`] of its session's token alone. The matrices every row
    /// goes through (Mamba-2's projections, the attention's, the shared experts, the MLPs)
    /// take the rows together on the decode kernels, whose rows do not depend on the rows
    /// beside them. Quantized routed experts likewise take the rows that picked them together.
    /// The Mamba-2 convolution and states and each session's attention over its own cache run
    /// row by row. None, with nothing run, for sessions with interventions.
    fn host_step_batch(&self, sess: &mut [&mut NemotronSession], toks: &[u32]) -> Option<Vec<f32>> {
        let b = sess.len();
        if !(2..=self.host_batch_width()).contains(&b) || toks.len() != b || sess.iter().any(|s| s.iv.active()) {
            return None;
        }
        // (Quantized matrices: up to 15 rows on the int8 decode kernels for this thread's
        // passes, where their default is 7.)
        let _scope = (b > crate::kernels::decode_max_tokens()).then(|| crate::kernels::decode_max_scope(b));
        let _planes = self.planes();
        let c = &self.cfg;
        let h = c.hidden_size;
        let eps = c.layer_norm_epsilon as f32;
        let mut x = vec![0f32; b * h];
        {
            let _timer = prof::start(Cat::Embed);
            self.need_embeddings(toks);
            for (row, &tk) in x.chunks_mut(h).zip(toks) {
                let tk = tk as usize;
                self.embed.row(if tk < c.vocab_size { tk } else { 0 }, row);
            }
        }
        let mut hn = vec![0f32; b * h];
        let mut o = vec![0f32; b * h];
        for (l, layer) in self.layers.iter().enumerate() {
            let _unit = crate::stream::enter(&self.stream, l);
            // (Row by row, as a one-token pass norms its row.)
            for (xr, hr) in x.chunks(h).zip(hn.chunks_mut(h)) {
                rmsnorm_f32w_rows(xr, h, &layer.norm, eps, hr);
            }
            o.fill(0.0);
            match &layer.mixer {
                Mixer::Mamba(m) => {
                    let inner = c.mamba_inner();
                    let pw = inner + c.conv_dim() + c.mamba_num_heads;
                    let mut proj = scratch_local(b * pw);
                    linear(&m.in_proj, pw, h, &hn, b, &mut proj);
                    let mut z = scratch_local(b * inner);
                    for ((s, pr), zr) in sess.iter_mut().zip(proj.chunks(pw)).zip(z.chunks_mut(inner)) {
                        let dt_limit = (s.dt_min, s.dt_max);
                        let LayerState::Mamba { conv, ssm } = &mut s.layers[l] else {
                            unreachable!("session of another model")
                        };
                        self.mamba_core(m, pr, dt_limit, conv, ssm, zr);
                    }
                    linear(&m.out_proj, h, inner, &z, b, &mut o);
                    recycle_local(z);
                    recycle_local(proj);
                }
                Mixer::Attn(a) => {
                    let (nh, nkv, hd) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim);
                    let mut q = vec![0f32; b * nh * hd];
                    let mut k = vec![0f32; b * nkv * hd];
                    let mut v = vec![0f32; b * nkv * hd];
                    linear_multi(
                        &mut [
                            (&a.q, nh * hd, &mut q[..]),
                            (&a.k, nkv * hd, &mut k[..]),
                            (&a.v, nkv * hd, &mut v[..]),
                        ],
                        h,
                        &hn,
                        b,
                    );
                    scale_inplace(&mut q, (hd as f32).powf(-0.5));
                    let mut att = vec![0f32; b * nh * hd];
                    for (i, s) in sess.iter_mut().enumerate() {
                        let start = s.pos;
                        let LayerState::Attn(cache) = &mut s.layers[l] else {
                            unreachable!("session of another model")
                        };
                        cache.push(&k[i * nkv * hd..(i + 1) * nkv * hd], &v[i * nkv * hd..(i + 1) * nkv * hd], 1);
                        let (qr, ar) = (&q[i * nh * hd..(i + 1) * nh * hd], &mut att[i * nh * hd..(i + 1) * nh * hd]);
                        attention(qr, cache, nh, 1, start, None, ar);
                    }
                    linear(&a.o, h, nh * hd, &att, b, &mut o);
                }
                Mixer::Moe(m) => {
                    let ne = m.up.len();
                    self.mlp_forward(&m.shared, &hn, b, &mut o, None, Target::Shared);
                    let mut logits = vec![0f32; b * ne];
                    for (xr, lg) in hn.chunks(h).zip(logits.chunks_mut(ne)) {
                        crate::moe::router_logits(&m.router, xr, h, 1, lg);
                    }
                    let routes: Vec<_> = logits
                        .chunks(ne)
                        .map(|lg| route_sigmoid(lg, &m.bias, c.num_experts_per_tok, c.routed_scaling_factor as f32))
                        .collect();
                    self.need_experts(l, ne, &routes);
                    if !self.moe_routed_batch(m, &hn, &routes, &mut o) {
                        for ((xr, r), yr) in hn.chunks(h).zip(&routes).zip(o.chunks_mut(h)) {
                            self.moe_routed_row(m, xr, r, yr, None);
                        }
                    }
                }
                Mixer::Mlp(m) => self.mlp_forward(m, &hn, b, &mut o, None, Target::Mlp),
            }
            add_inplace(&mut x, &o);
        }
        for xr in x.chunks_mut(h) {
            rmsnorm_f32w_rows_inplace(xr, h, &self.final_norm, eps);
        }
        for s in sess.iter_mut() {
            s.pos += 1;
            s.gpu_kept = false;
        }
        Some(x)
    }

    /// `down(relu(up x)^2)` over `t` rows into `y`.
    fn mlp_forward(&self, m: &Mlp, x: &[f32], t: usize, y: &mut [f32], hook: Option<&NeuronHook>, target: Target) {
        let (h, mi) = (self.cfg.hidden_size, m.inter);
        let mut a = vec![0f32; t * mi];
        linear(&m.up, mi, h, x, t, &mut a);
        relu2(&mut a);
        if let Some(k) = hook {
            k.apply(target, &mut a, mi);
        }
        linear(&m.down, h, mi, &a, t, y);
    }

    /// The shared expert, then each token's routed experts (sigmoid scores, the top k of score
    /// plus bias, renormalized and scaled) added to it.
    fn moe_forward(&self, layer: usize, m: &Moe, x: &[f32], t: usize, y: &mut [f32], hook: Option<&NeuronHook>) {
        let c = &self.cfg;
        let (h, mi, ne) = (c.hidden_size, c.moe_intermediate_size, m.up.len());
        self.mlp_forward(&m.shared, x, t, y, hook.filter(|k| k.edits(Target::Shared)), Target::Shared);
        let mut logits = vec![0f32; t * ne];
        crate::moe::router_logits(&m.router, x, h, t, &mut logits);
        let routes: Vec<Vec<(usize, f32)>> = logits
            .chunks(ne)
            .map(|lg| route_sigmoid(lg, &m.bias, c.num_experts_per_tok, c.routed_scaling_factor as f32))
            .collect();
        self.need_experts(layer, ne, &routes);
        let hook = hook.filter(|k| k.experts());
        if t == 1 {
            if hook.is_some() || !self.moe_routed_batch(m, x, &routes, y) {
                self.moe_routed_row(m, x, &routes[0], y, hook);
            }
            return;
        }
        // Each expert's tokens gathered into one compact segment, all
        // experts as one grouped matmul per projection.
        let (segs, rows) = crate::moe::expert_segments(ne, routes.iter().flatten().map(|r| r.0));
        let mut fill: Vec<usize> = segs.iter().map(|s| s.0).collect();
        let mut src = vec![0usize; rows];
        let slot: Vec<Vec<(usize, f32)>> = routes
            .iter()
            .enumerate()
            .map(|(ti, r)| {
                r.iter()
                    .map(|&(e, w)| {
                        let i = fill[e];
                        fill[e] += 1;
                        src[i] = ti;
                        (i, w)
                    })
                    .collect()
            })
            .collect();
        let mut xs = vec![0f32; rows * h];
        for_chunks(&mut xs, h, true, |i, row| {
            row.copy_from_slice(&x[src[i] * h..(src[i] + 1) * h]);
        });
        let ups: Vec<&Lin> = m.up.iter().collect();
        let mut a = vec![0f32; rows * mi];
        linear_grouped(&ups, &segs, mi, h, &xs, &mut a);
        for_chunks(&mut a, mi, true, |_, r| relu2(r));
        if let Some(k) = hook {
            for (e, &(s0, len)) in segs.iter().enumerate() {
                if k.edits(Target::Expert(e)) {
                    k.apply_rows(Target::Expert(e), &mut a[s0 * mi..(s0 + len) * mi], mi, &src[s0..s0 + len]);
                }
            }
        }
        let downs: Vec<&Lin> = m.down.iter().collect();
        let mut o = vec![0f32; rows * h];
        linear_grouped(&downs, &segs, h, mi, &a, &mut o);
        for_chunks(y, h, true, |ti, yr| {
            for &(i, w) in &slot[ti] {
                axpy(yr, w, &o[i * h..(i + 1) * h]);
            }
        });
    }

    /// Decode the routes of one or more sessions. Give each expert all its rows in
    /// a single job, and the pool all the experts in one batch per projection. The
    /// shared expert has already written `y`. Return false before writing anything
    /// if a projection needs the regular one-row path.
    fn moe_routed_batch(&self, m: &Moe, x: &[f32], routes: &[Vec<(usize, f32)>], y: &mut [f32]) -> bool {
        use crate::model::{cpu_decode_kernels, linear_batch_q};
        use crate::quant::{ActUse, act_planes, quantize_act_n};
        if !moe_batched() {
            return false;
        }
        let (h, mi, t) = (self.cfg.hidden_size, self.cfg.moe_intermediate_size, routes.len());
        let up_cols = shim::width(&m.up[0], h);
        let down_cols = shim::width(&m.down[0], mi);
        let batch = crate::moe::ExpertRows::new(routes);
        let groups = || batch.used.iter().zip(&batch.tokens);
        for (e, rows) in groups() {
            for (l, n_out, n_in) in [(&m.up[*e], mi, up_cols), (&m.down[*e], h, down_cols)] {
                if l.active_lora().is_some() || !cpu_decode_kernels(l, n_out, n_in, rows.len()) {
                    return false;
                }
            }
        }
        // Both projections normally run as plain linear()s with the model's dense
        // activation precision. Keep that precision including any caller override.
        let np = act_planes(ActUse::Dense);
        let (mut xs, inputs) = batch.inputs(quantize_act_n(&shim::input(x, h, up_cols), t, up_cols, np));
        let mut a: Vec<_> = batch.tokens.iter().map(|rows| vec![0f32; rows.len() * mi]).collect();
        let mut jobs: Vec<_> = batch
            .used
            .iter()
            .zip(inputs)
            .zip(&mut a)
            .map(|((&e, i), out)| (&m.up[e], i, out.as_mut_slice()))
            .collect();
        linear_batch_q(&xs, &mut jobs);
        drop(jobs);
        xs.clear();
        let mut jobs = Vec::with_capacity(batch.used.len());
        let mut outs: Vec<_> = batch.tokens.iter().map(|rows| vec![0f32; rows.len() * h]).collect();
        for (((e, rows), v), out) in groups().zip(&mut a).zip(&mut outs) {
            relu2(v);
            jobs.push((&m.down[*e], xs.len(), out.as_mut_slice()));
            xs.push(quantize_act_n(&shim::input(v, mi, down_cols), rows.len(), down_cols, np));
        }
        linear_batch_q(&xs, &mut jobs);
        batch.add(&outs, y, h);
        true
    }

    /// One row's routed experts `r` added to `y` (a decode step: every chosen expert sees the
    /// same row, so the up matmuls run as one batch).
    fn moe_routed_row(&self, m: &Moe, x: &[f32], r: &[(usize, f32)], y: &mut [f32], hook: Option<&NeuronHook>) {
        let (h, mi) = (self.cfg.hidden_size, self.cfg.moe_intermediate_size);
        let mut a = vec![vec![0f32; mi]; r.len()];
        let mut jobs: Vec<(&Lin, usize, &mut [f32])> = r.iter().zip(a.iter_mut()).map(|(&(e, _), o)| (&m.up[e], mi, &mut o[..])).collect();
        linear_multi(&mut jobs, h, x, 1);
        let mut o = vec![0f32; h];
        for (&(e, w), a) in r.iter().zip(a.iter_mut()) {
            relu2(a);
            if let Some(k) = hook {
                k.apply(Target::Expert(e), a, mi);
            }
            linear(&m.down[e], h, mi, a, 1, &mut o);
            axpy(y, w, &o);
        }
    }

    /// Causal grouped-query attention without positions over `xa` (`[t, H]`) into `out`.
    fn attn_forward(&self, a: &Attn, xa: &[f32], t: usize, start: usize, cache: &mut LayerCache, out: &mut [f32]) {
        let c = &self.cfg;
        let (h, nh, nkv, hd) = (c.hidden_size, c.num_attention_heads, c.num_key_value_heads, c.head_dim);
        let mut q = vec![0f32; t * nh * hd];
        let mut k = vec![0f32; t * nkv * hd];
        let mut v = vec![0f32; t * nkv * hd];
        linear_multi(
            &mut [
                (&a.q, nh * hd, &mut q[..]),
                (&a.k, nkv * hd, &mut k[..]),
                (&a.v, nkv * hd, &mut v[..]),
            ],
            h,
            xa,
            t,
        );
        // The shared attention kernels score with scale 1.
        scale_inplace(&mut q, (hd as f32).powf(-0.5));
        cache.push(&k, &v, t);
        let mut att = vec![0f32; t * nh * hd];
        if t >= 32 {
            attention_prefill(&q, cache, nh, t, start, None, None, &mut att);
        } else {
            attention(&q, cache, nh, t, start, None, &mut att);
        }
        linear(&a.o, h, nh * hd, &att, t, out);
    }

    /// Mamba-2 over `xa` (`[t, H]`, the normed block input) into `out`, updating the convolution
    /// history `conv` and the heads' states `ssm`.
    #[allow(clippy::too_many_arguments)]
    fn mamba_forward(&self, m: &Mamba, xa: &[f32], t: usize, dt_limit: (f32, f32), conv: &mut [f32], ssm: &mut [f32], out: &mut [f32]) {
        let c = &self.cfg;
        let (h, inner) = (c.hidden_size, c.mamba_inner());
        let pw = inner + c.conv_dim() + c.mamba_num_heads;
        let mut proj = scratch_local(t * pw);
        linear(&m.in_proj, pw, h, xa, t, &mut proj);
        let mut z = scratch_local(t * inner);
        self.mamba_core(m, &proj, dt_limit, conv, ssm, &mut z);
        linear(&m.out_proj, h, inner, &z, t, out);
        recycle_local(z);
        recycle_local(proj);
    }

    /// Mamba-2 between its two projections: `proj` (`[t, inner + conv_dim + heads]`, the input
    /// projection of a session's next `t` tokens) to the gated, normed states `z` (`[t, inner]`)
    /// the output projection reads, updating `conv` and `ssm`.
    fn mamba_core(&self, m: &Mamba, proj: &[f32], dt_limit: (f32, f32), conv: &mut [f32], ssm: &mut [f32], z: &mut [f32]) {
        let c = &self.cfg;
        let (nh, hd, ng, ns, kn) = (c.mamba_num_heads, c.mamba_head_dim, c.n_groups, c.ssm_state_size, c.conv_kernel);
        let (inner, cd) = (c.mamba_inner(), c.conv_dim());
        let pw = inner + cd + nh;
        let _timer = prof::start(Cat::Attention);
        let t = z.len() / inner;
        let history = kn - 1;
        debug_assert_eq!(proj.len(), t * pw);
        debug_assert_eq!(conv.len(), history * cd);
        // Read x | B | C directly from the history and the projected rows.
        // Every token sees the history as it stood on entry to the pass.
        let projected = |ti: usize| &proj[ti * pw + inner..ti * pw + inner + cd];
        let mut xbc = scratch_local(t * cd);
        for_chunks(&mut xbc, cd, t > 1, |ti, row| {
            row.copy_from_slice(&m.conv_b);
            for j in 0..kn {
                let k = ti + j;
                let src = if k < history {
                    &conv[k * cd..(k + 1) * cd]
                } else {
                    projected(k - history)
                };
                let wj = &m.conv_w[j * cd..(j + 1) * cd];
                for ((o, &x), &w) in row.iter_mut().zip(src).zip(wj) {
                    *o += w * x;
                }
            }
            for o in row.iter_mut() {
                *o = silu(*o);
            }
        });
        // Keep any older rows still in range and append only the new tail.
        let keep = t.min(history);
        conv.copy_within(keep * cd.., 0);
        for (dst, ti) in conv[(history - keep) * cd..].chunks_mut(cd).zip(t - keep..t) {
            dst.copy_from_slice(projected(ti));
        }
        // The recurrence, head by head over the tokens: `S <- exp(dt A) S + dt x B^T`, read
        // `S C + D x`.
        let per_group = nh / ng;
        let mut y = scratch_local(nh * t * hd);
        let sp = SendPtr(ssm.as_mut_ptr());
        // Cascade 3 updates 2 MiB per layer even for one token. Distribute
        // independent heads for large states on single-token steps too.
        for_chunks(&mut y, t * hd, t > 1 || ssm.len() >= 64 * 1024, |hh, yh| {
            // SAFETY: each head has its own state block.
            let st = unsafe { std::slice::from_raw_parts_mut(sp.get().add(hh * hd * ns), hd * ns) };
            let g = hh / per_group;
            for ti in 0..t {
                let row = &xbc[ti * cd..(ti + 1) * cd];
                let xs = &row[hh * hd..(hh + 1) * hd];
                let b = &row[inner + g * ns..inner + (g + 1) * ns];
                let cc = &row[inner + (ng + g) * ns..inner + (ng + g + 1) * ns];
                let z = proj[ti * pw + inner + cd + hh] + m.dt_bias[hh];
                let dt = (if z > 20.0 { z } else { z.exp().ln_1p() }).max(dt_limit.0).min(dt_limit.1);
                let da = (dt * m.a[hh]).exp();
                mamba_state(st, da, dt, m.d[hh], xs, b, cc, &mut yh[ti * hd..(ti + 1) * hd]);
            }
        });
        recycle_local(xbc);
        // Gated, RMS-normed per group: [nh][t][hd] -> [t][inner].
        let gs = inner / ng;
        let eps = c.layer_norm_epsilon as f32;
        for_chunks(z, inner, t > 1, |ti, row| {
            let gate = &proj[ti * pw..ti * pw + inner];
            for hh in 0..nh {
                for p in 0..hd {
                    row[hh * hd + p] = y[(hh * t + ti) * hd + p] * silu(gate[hh * hd + p]);
                }
            }
            for (grp, w) in row.chunks_mut(gs).zip(m.norm.chunks(gs)) {
                let r = 1.0 / (dot(grp, grp) / gs as f32 + eps).sqrt();
                for (v, &wn) in grp.iter_mut().zip(w) {
                    *v = *v * r * wn;
                }
            }
        });
        recycle_local(y);
    }
}

/// Decoding on an accelerator (`crate::gpu::decode`): one token's pass as one submission.
impl NemotronModel<'_> {
    /// One token's forward pass as a device graph: Mamba-2 (the convolution with its bias, the
    /// state update, the grouped RMSNorm), attention without positions, the sigmoid-routed
    /// squared-ReLU experts and their shared expert, dense MLPs, the head. None when a weight
    /// cannot go to the device.
    fn gpu_graph<'s>(&'s self, rows: bool, head: bool) -> Option<crate::gpu::decode::Graph<'s>> {
        self.gpu_graph_from(rows, head, 0)
    }

    /// [`Self::gpu_graph`] of the layers from `from` (and the head): with `from > 0` the last
    /// layers of a split between host and device (`gpu_hybrid`), whose input is the residual
    /// stream entering layer `from` and whose caches and states are those of its own layers.
    fn gpu_graph_from<'s>(&'s self, rows: bool, head: bool, from: usize) -> Option<crate::gpu::decode::Graph<'s>> {
        self.gpu_graph_part(rows, head, from..self.layers.len())
    }

    /// [`Self::gpu_graph_from`] of `layers`: the first ones up to `layers.end` end with the
    /// residual stream entering that layer, no head (a prefill plan of a split's host layers,
    /// [`crate::gpu::decode::card_front`]: built under [`crate::gpu::decode::card_scope`], the
    /// weights the card's at each step).
    pub(super) fn gpu_graph_part<'s>(
        &'s self,
        rows: bool,
        head: bool,
        layers: std::ops::Range<usize>,
    ) -> Option<crate::gpu::decode::Graph<'s>> {
        let (from, upto) = (layers.start, layers.end.min(self.layers.len()));
        if self.host_only || (from > 0 && from >= self.layers.len()) {
            return None;
        }
        let first = upto < self.layers.len();
        if first && (from > 0 || upto == 0 || head) {
            return None;
        }
        let card = crate::gpu::decode::card_graph();
        use crate::gpu::decode::{Experts, Graph, LinMode, Mamba2, Op};
        use std::borrow::Cow;
        let c = &self.cfg;
        let h = c.hidden_size;
        let eps = c.layer_norm_epsilon as f32;
        let (nh, nkv, hd) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim);
        let (mh, mhd, ng, ns, kn) = (c.mamba_num_heads, c.mamba_head_dim, c.n_groups, c.ssm_state_size, c.conv_kernel);
        let (inner, cd) = (c.mamba_inner(), c.conv_dim());
        let dev = |l: &'s Lin, n_out: usize, n_in: usize| -> Option<&'s crate::gpu::DeviceWeight> {
            if l.fold.is_some() || l.is_transient() || l.has_lora() {
                return None;
            }
            if card {
                return Some(crate::gpu::decode::card_weight());
            }
            l.device_weight(n_out, n_in)
        };
        let mut g = Graph::new();
        // (A device's int8 matvecs in the planes of the CPU's kernels.)
        let p = self.act_planes.0;
        g.act_planes = p.dense.max(p.expert_in).max(p.expert_down).max(p.mlp_down);
        let x = g.buf(h);
        let hn = g.buf(h);
        let has_mamba = self.layers.iter().any(|l| matches!(l.mixer, Mixer::Mamba(_)));
        let mproj = g.buf(if has_mamba { inner + cd + mh } else { 1 });
        let xbc = g.buf(if has_mamba { cd } else { 1 });
        let my = g.buf(if has_mamba { inner } else { 1 });
        let myn = g.buf(if has_mamba { inner } else { 1 });
        let qkv = g.buf((nh + 2 * nkv) * hd);
        let qo = g.buf(nh * hd);
        let att = g.buf(nh * hd);
        let (mut ne, mut mi, mut si) = (1, 1, 1);
        for l in &self.layers {
            match &l.mixer {
                Mixer::Moe(m) => {
                    ne = ne.max(m.up.len());
                    mi = mi.max(c.moe_intermediate_size);
                    si = si.max(m.shared.inter);
                }
                Mixer::Mlp(m) => si = si.max(m.inter),
                _ => {}
            }
        }
        let k = c.num_experts_per_tok.max(1);
        let rlogits = g.buf(ne);
        let sel = g.buf(2 * k);
        let eact = g.buf(k * mi);
        let sact = g.buf(si);
        let hidden = g.buf(h);
        let want_head = head;
        let (head_w, n_logits) = match (&self.head_rows, rows) {
            (Some((r, Some(l))), true) => (l, r.len()),
            (_, true) => return None,
            _ => (&self.lm_head, c.vocab_size),
        };
        let logits = g.buf(if head { n_logits } else { 1 });
        g.input = x;
        g.hidden = hidden;
        g.n_hidden = h;
        g.embed = (from == 0).then_some((&self.embed, 1.0));
        g.rope_halves = vec![0];
        let lin = |l: &'s Lin, n_out: usize, n_in: usize, x, y, mode| -> Option<Op<'s>> {
            Some(Op::Linear {
                w: l.as_ref(),
                dev: dev(l, n_out, n_in)?,
                w2: None,
                n_out,
                n_in,
                x,
                y,
                mode,
            })
        };
        for layer in &self.layers[from..upto] {
            g.ops.push(Op::norm(x, hn, &layer.norm, h, eps));
            match &layer.mixer {
                Mixer::Mamba(m) => {
                    g.ops.push(lin(&m.in_proj, inner + cd + mh, h, hn, mproj, LinMode::Store)?);
                    let st = g.states.len();
                    g.states.push((kn - 1) * cd);
                    g.states.push(inner * ns);
                    g.ops.push(Op::GdnConv {
                        x: mproj.at(inner),
                        out: xbc,
                        state: st,
                        w: &m.conv_rows,
                        dim: cd,
                        kc: kn,
                        bias: Some(&m.conv_b),
                    });
                    g.ops.push(Op::Mamba2(Mamba2 {
                        xbc,
                        z: mproj,
                        dt: mproj.at(inner + cd),
                        out: my,
                        state: st + 1,
                        nh: mh,
                        hd: mhd,
                        ng,
                        ns,
                        a: &m.a,
                        d: &m.d,
                        dt_bias: &m.dt_bias,
                        dt_min: c.time_step_limit.0 as f32,
                        dt_max: c.time_step_limit.1 as f32,
                    }));
                    let gs = inner / ng;
                    g.ops.push(Op::Norm {
                        x: my,
                        out: myn,
                        w: Some(Cow::Borrowed(&m.norm)),
                        pre: 1.0,
                        n: gs,
                        rows: ng,
                        x_stride: gs,
                        out_stride: gs,
                        eps,
                        add: false,
                    });
                    g.ops.push(lin(&m.out_proj, h, inner, myn, x, LinMode::Add)?);
                }
                Mixer::Attn(a) => {
                    let kv = g.kv.len();
                    g.kv.push((nkv, hd));
                    g.ops.push(lin(&a.q, nh * hd, h, hn, qkv, LinMode::Store)?);
                    g.ops.push(lin(&a.k, nkv * hd, h, hn, qkv.at(nh * hd), LinMode::Store)?);
                    g.ops.push(lin(&a.v, nkv * hd, h, hn, qkv.at((nh + nkv) * hd), LinMode::Store)?);
                    g.ops.push(Op::QkRope {
                        qkv,
                        q_out: qo,
                        kv,
                        nh,
                        nkv,
                        hd,
                        half_rot: 0,
                        q_stride: hd,
                        k_off: nh * hd,
                        v_off: (nh + nkv) * hd,
                        interleaved: false,
                        q_norm: None,
                        k_norm: None,
                        eps,
                        rope: 0,
                        v_norm: false,
                        v_from_k: false,
                    });
                    g.ops.push(Op::Attend {
                        q: qo,
                        out: att,
                        kv,
                        nh,
                        nkv,
                        hd,
                        scale: (hd as f32).powf(-0.5),
                        window: None,
                        gate: None,
                        block: None,
                    });
                    g.ops.push(lin(&a.o, h, nh * hd, att, x, LinMode::Add)?);
                }
                Mixer::Moe(m) => {
                    let n = m.up.len();
                    g.ops.push(Op::Route {
                        x: hn,
                        router: &m.router,
                        gate: None,
                        n_exp: n,
                        h,
                        k: c.num_experts_per_tok,
                        logits: rlogits,
                        sel,
                        expert_scale: None,
                        sigmoid: Some((&m.bias, c.routed_scaling_factor as f32)),
                        renorm: true,
                    });
                    g.ops.push(lin(&m.shared.up, m.shared.inter, h, hn, sact, LinMode::Relu2)?);
                    g.ops.push(lin(&m.shared.down, h, m.shared.inter, sact, x, LinMode::Add)?);
                    if m.up.iter().chain(&m.down).any(|l| l.is_transient() || l.has_lora()) {
                        return None;
                    }
                    g.ops.push(Op::Experts(Experts {
                        gate: m.up.iter().map(|l| l.as_ref()).collect(),
                        up: None,
                        down: m.down.iter().map(|l| l.as_ref()).collect(),
                        h,
                        inter: c.moe_intermediate_size,
                        k: c.num_experts_per_tok,
                        x: hn,
                        sel,
                        act: eact,
                        y: x,
                        gelu: false,
                        relu2: true,
                        add: true,
                        edits: None,
                        lora: None,
                    }));
                }
                Mixer::Mlp(m) => {
                    g.ops.push(lin(&m.up, m.inter, h, hn, sact, LinMode::Relu2)?);
                    g.ops.push(lin(&m.down, h, m.inter, sact, x, LinMode::Add)?);
                }
            }
        }
        if first {
            // (A split's host layers: the residual out.)
            g.hidden = x;
            g.head_from = g.ops.len();
            return Some(g);
        }
        g.ops.push(Op::norm(x, hidden, &self.final_norm, h, eps));
        g.head_from = g.ops.len();
        if want_head {
            g.ops.push(lin(head_w, n_logits, h, hidden, logits, LinMode::Store)?);
            g.logits = Some((logits, n_logits));
        }
        Some(g)
    }

    /// Whether this session's passes can run on the GPU decode plan.
    fn gpu_ok(&self, sess: &NemotronSession) -> bool {
        crate::gpu::decode_enabled()
            && crate::gpu::active().is_some()
            && !sess.iv.active()
            && sess.dt_min == self.cfg.time_step_limit.0 as f32
            && sess.dt_max == self.cfg.time_step_limit.1 as f32
    }

    /// Whether the model's decode plans have room on the device ([`crate::gpu::decode::PlanRoom`]).
    pub(crate) fn plan_room(&self) -> std::sync::Arc<crate::gpu::decode::PlanRoom> {
        self.gpu_plans.room()
    }

    /// The GPU decode plan, compiled on first use; None when unavailable.
    fn gpu_plan(&self, rows: bool) -> Option<std::sync::Arc<dyn crate::gpu::decode::DecodePlan>> {
        if self.hybrid_whole_off() {
            return None;
        }
        self.gpu_plans.get(rows as u64, || {
            let be = crate::gpu::active()?;
            let g = self.gpu_graph(rows, true);
            if std::env::var_os("OXINFER_GPU_PLAN_DEBUG").is_some() {
                eprintln!(
                    "[nemotron gpu decode graph: {}]",
                    g.as_ref().map_or("none".into(), |g| format!("{} ops", g.ops.len()))
                );
            }
            let p = be.decode_plan(&g?);
            if std::env::var_os("OXINFER_GPU_PLAN_DEBUG").is_some() {
                eprintln!("[nemotron gpu decode plan: {}]", if p.is_some() { "built" } else { "none" });
            }
            p
        })
    }

    /// The GPU prefill plan (`Backend::decode_plan_prefill`: chunks of
    /// `crate::qwen::prefill_plan_tokens` tokens on the matrix-unit GEMMs, the activations on the
    /// device for the whole chunk), compiled on first use; None when unavailable.
    fn gpu_prefill_plan(&self) -> Option<std::sync::Arc<dyn crate::gpu::decode::DecodePlan>> {
        let tokens = crate::qwen::prefill_plan_tokens();
        if self.hybrid_whole_off() {
            return None;
        }
        self.gpu_plans.get((1 << 61) | tokens as u64, || {
            let be = crate::gpu::active()?;
            let t0 = crate::clock::Instant::now();
            let p = self.gpu_graph(false, false).and_then(|g| be.decode_plan_prefill(&g, tokens));
            if std::env::var_os("OXINFER_GPU_PLAN_DEBUG").is_some() {
                eprintln!(
                    "[nemotron gpu prefill plan: {} in {:.2}s]",
                    if p.is_some() { "built" } else { "none" },
                    t0.elapsed().as_secs_f64()
                );
            }
            p
        })
    }

    /// A pass of `tokens` (2 or more) on the GPU prefill plan, in chunks of the plan's size:
    /// the final-normed hidden states, as the host path gives them up to rounding
    /// (half-precision GEMM inputs). None (nothing changed) when it cannot run there; a failure
    /// past the first chunk finishes the pass on the host.
    ///
    /// A pass of fewer tokens than `crate::qwen::PREFILL_GPU_MIN` (a short next turn, a
    /// question after a system prompt the session holds, the end of a prompt after a cut) runs
    /// on the plan too, whose step takes any number of tokens (`crate::model::small_prompt_gpu`;
    /// until December 2026 such a pass ran on the host).
    fn gpu_prefill(&self, sess: &mut NemotronSession, tokens: &[u32], mm: &[(usize, &[f32])]) -> Option<Vec<f32>> {
        let t = tokens.len();
        let min = crate::qwen::PREFILL_GPU_MIN;
        let small = (2..min).contains(&t) && crate::model::small_prompt_gpu();
        if !crate::qwen::prefill_gpu(if small { min } else { t }, "plan") || !self.gpu_ok(sess) {
            return None;
        }
        // A model too large for the card: the host's blocks, then the device's (`gpu_hybrid`).
        if let Some(hy) = self.hybrid() {
            return self.hybrid_prefill(&hy, sess, tokens, mm);
        }
        let plan = self.gpu_prefill_plan()?;
        let (c, h) = (&self.cfg, self.cfg.hidden_size);
        let n = plan.tokens();
        let mut x = crate::kernels::zeros(t * h);
        for_chunks(&mut x, h, true, |ti, row| {
            let tk = tokens[ti] as usize;
            self.embed.row(if tk < c.vocab_size { tk } else { 0 }, row);
        });
        for (p, e) in mm {
            x[p * h..(p + 1) * h].copy_from_slice(e);
        }
        let mut hidden = crate::kernels::zeros(t * h);
        for l in sess.layers.iter_mut() {
            if let LayerState::Attn(cache) = l {
                cache.reserve(t);
            }
        }
        let mut done = 0;
        // (Whether the chunk is being run a second time.)
        let mut again = false;
        while done < t {
            let m = n.min(t - done);
            // (The states from before the chunk: the device updates them in place, and a
            // chunk it fails part of the way must leave them as they were.)
            let before = sess.mamba_states(0);
            let ok = {
                let _timer = prof::start(Cat::Matmul);
                let mut kv: Vec<&mut LayerCache> = Vec::new();
                let mut states: Vec<&mut [f32]> = Vec::new();
                for l in sess.layers.iter_mut() {
                    match l {
                        LayerState::Attn(cache) => kv.push(cache),
                        LayerState::Mamba { conv, ssm } => {
                            states.push(&mut conv[..]);
                            states.push(&mut ssm[..]);
                        }
                        LayerState::None => {}
                    }
                }
                plan.step(
                    &mut sess.gpu,
                    crate::gpu::decode::Step {
                        pos: sess.pos,
                        t: m,
                        rope_cs: &[],
                        x: &x[done * h..(done + m) * h],
                        x2: &[],
                        kv: &mut kv,
                        states: &mut states,
                        hidden: &mut hidden[done * h..(done + m) * h],
                        logits: None,
                        params: None,
                        capture: None,
                        scratch: false,
                        states_kept: false,
                    },
                )
            };
            if !ok {
                if std::env::var_os("OXINFER_GPU_PLAN_DEBUG").is_some() {
                    eprintln!("[nemotron gpu prefill step failed at {}]", sess.pos);
                }
                if sess.gpu.take_failed() {
                    // The states from before the chunk, and the chunk again on the device,
                    // once: the chunk that did not fail, bit for bit (the host's pass of it
                    // rounds otherwise); failing a second time, the request ends.
                    sess.put_mamba_states(0, &before);
                    if !again {
                        again = true;
                        continue;
                    }
                    crate::gpu::pass_lost("a prompt pass failed a second time when run again (the session is as before it)");
                }
                break;
            }
            again = false;
            sess.pos += m;
            done += m;
        }
        sess.gpu_kept = false;
        if done == 0 {
            return None;
        }
        if done < t {
            let rest: Vec<(usize, &[f32])> = mm.iter().filter(|m| m.0 >= done).map(|&(i, e)| (i - done, e)).collect();
            let hs = self.forward_capture_host(sess, &tokens[done..], &rest, &[], &mut Vec::new());
            hidden.truncate(done * h);
            hidden.extend_from_slice(&hs);
        }
        Some(hidden)
    }

    /// The GPU plan for one token of each of up to `tokens` sessions at once
    /// ([`crate::gpu::decode::DecodePlan::step_rows`]); `rows`: the head of
    /// [`Self::load_head_rows`].
    fn gpu_batch_plan(&self, tokens: usize, rows: bool) -> Option<std::sync::Arc<dyn crate::gpu::decode::DecodePlan>> {
        let tokens = *[8usize, 16].iter().find(|&&n| n >= tokens)?;
        // (A split model: its rows as one-token steps, one after the other.)
        if self.hybrid_whole_off() {
            return None;
        }
        self.gpu_plans.get((1 << 62) | ((rows as u64) << 32) | tokens as u64, || {
            let be = crate::gpu::active()?;
            let p = self.gpu_graph(rows, true).and_then(|g| be.decode_plan_multi(&g, tokens));
            if std::env::var_os("OXINFER_GPU_PLAN_DEBUG").is_some() {
                eprintln!(
                    "[nemotron gpu batch plan ({tokens}): {}]",
                    if p.is_some() { "built" } else { "none" }
                );
            }
            p
        })
    }

    /// One token of each session (`toks[i]` for `sessions[i]`, independent sequences) in one GPU
    /// step that reads the weights once for all: each session's logits (`[n, vocab]`, or the rows
    /// of [`Self::load_head_rows`] with `rows`) when `want_logits`, each row what a one-token
    /// step of its session gives. None (nothing changed) when it cannot run that way (no GPU
    /// plan, more sessions than a plan takes, interventions).
    pub fn gpu_step_batch<S: std::borrow::BorrowMut<NemotronSession>>(
        &self,
        sessions: &mut [S],
        toks: &[u32],
        want_logits: bool,
        rows: bool,
    ) -> Option<Vec<f32>> {
        let _host = crate::gpu::cpu_scope(self.host_only);
        let b = sessions.len();
        if b < 2 || toks.len() != b || !sessions.iter().all(|s| self.gpu_ok(s.borrow())) {
            return None;
        }
        let mut sessions: Vec<&mut NemotronSession> = sessions.iter_mut().map(|s| s.borrow_mut()).collect();
        let sessions = &mut sessions[..];
        let rows = rows && want_logits && matches!(self.head_rows, Some((_, Some(_))));
        let plan = self.gpu_batch_plan(b, rows)?;
        let n_logits = match (&self.head_rows, rows) {
            (Some((r, Some(_))), true) => r.len(),
            _ => self.cfg.vocab_size,
        };
        let check = (want_logits && crate::gpu::decode::check()).then(|| sessions.iter().map(|s| (**s).clone()).collect::<Vec<_>>());
        let h = self.cfg.hidden_size;
        let mut x = vec![0f32; b * h];
        for (row, &tk) in x.chunks_mut(h).zip(toks) {
            self.embed.row(tk as usize, row);
        }
        let mut hidden = vec![0f32; b * h];
        let mut logits = want_logits.then(|| vec![0f32; b * n_logits]);
        let _timer = prof::start(Cat::Matmul);
        let mut kvs: Vec<Vec<&mut LayerCache>> = Vec::with_capacity(b);
        let mut sts: Vec<Vec<&mut [f32]>> = Vec::with_capacity(b);
        let mut slots = Vec::with_capacity(b);
        let mut poss = Vec::with_capacity(b);
        let aside = plan.steps_aside();
        let mut spares: Vec<Vec<&mut [f32]>> = Vec::new();
        for s in sessions.iter_mut() {
            poss.push(s.pos);
            let mut kv: Vec<&mut LayerCache> = Vec::new();
            let mut st: Vec<&mut [f32]> = Vec::new();
            if aside {
                let sizes = s.mamba_sizes(0);
                spares.push(s.spare.slices(&sizes));
            }
            for l in s.layers.iter_mut() {
                match l {
                    LayerState::Attn(cache) => kv.push(cache),
                    LayerState::Mamba { conv, ssm } => {
                        st.push(&mut conv[..]);
                        st.push(&mut ssm[..]);
                    }
                    LayerState::None => {}
                }
            }
            kvs.push(kv);
            sts.push(st);
            slots.push(&mut s.gpu);
        }
        let mut brows: Vec<crate::gpu::decode::Row> = slots
            .into_iter()
            .zip(kvs.iter_mut())
            .zip(sts.iter_mut())
            .enumerate()
            .map(|(j, ((slot, kv), st))| crate::gpu::decode::Row {
                slot,
                pos: poss[j],
                rope_cs: &[],
                x: &x[j * h..(j + 1) * h],
                x2: &[],
                kv,
                states: st,
                states_kept: false,
                states_lazy: false,
            })
            .collect();
        let ok = if aside {
            plan.step_rows_aside(&mut brows, &mut spares, &mut hidden, logits.as_deref_mut())
        } else {
            plan.step_rows(&mut brows, &mut hidden, logits.as_deref_mut())
        };
        drop(brows);
        drop(kvs);
        drop(sts);
        drop(spares);
        if ok && aside {
            for s in sessions.iter_mut() {
                s.swap_spare(0);
            }
        }
        drop(_timer);
        for s in sessions.iter_mut() {
            // (The batch's slot copies of the states are the host's, updated in place.)
            s.gpu_kept = false;
        }
        if !ok {
            for s in sessions.iter_mut() {
                s.gpu_step_failed();
            }
            return None;
        }
        if let (Some(cl), Some(l)) = (check, &logits) {
            // `OXINFER_GPU_DECODE_CHECK`: each row against a one-token step of its session.
            for (j, mut s) in cl.into_iter().enumerate() {
                if let Some((_, Some(one))) = self.gpu_step_with(&mut s, toks[j], true, rows) {
                    crate::gpu::decode::report(poss[j], &one, &l[j * n_logits..(j + 1) * n_logits]);
                }
            }
        }
        for s in sessions.iter_mut() {
            s.pos += 1;
        }
        Some(logits.unwrap_or_default())
    }

    /// The device against the CPU on a few tokens, for a pipeline that holds this model itself
    /// (the image model, the speech model: an engine's load and the command line's text runs
    /// have their own, [`crate::devcheck`]): [`crate::devcheck::PROMPT`] as the active
    /// backend's loads compare it. A device that computes something else goes out of use for
    /// the process before the pipeline's first token, and the model computes on the CPU
    /// (false). Until December 20 these pipelines' loads compared nothing: with a device
    /// returning other values, an image came out as another image and nothing said so.
    /// `path`: the checkpoint, for the room its steps need on the device.
    pub fn check_at_load(&self, tok: &crate::tokenizer::Tokenizer, path: &Path) -> bool {
        let _host = crate::gpu::cpu_scope(self.host_only);
        let kept = crate::devcheck::at_load(&path.display().to_string(), || {
            let mut ids = tok.encode(crate::devcheck::PROMPT, false).ok()?.get_ids().to_vec();
            if let Some(bos) = tok.token_to_id("<s>") {
                ids.insert(0, bos);
            }
            ids.retain(|&t| (t as usize) < self.cfg.vocab_size);
            crate::devcheck::load_rows(self, &ids, 256, path, false)
        });
        if !kept {
            eprintln!("[device: cpu (the GPU failed its self-check)]");
        }
        kept
    }

    /// [`crate::generate::TextLm::forward_batch`]: one token of each session, the logits after
    /// each, every row the bits of [`Self::forward`] of its session's token alone. On a device,
    /// its plan for several conversations (up to 16 a step); on the host, the weights read
    /// once for up to 7 (bf16) or 15 (quantized) of them (`host_step_batch`); one after the
    /// other where neither takes them.
    pub fn forward_batch(&self, sess: &mut [&mut NemotronSession], tokens: &[u32]) -> Vec<Vec<f32>> {
        let _host = crate::gpu::cpu_scope(self.host_only);
        let b = sess.len();
        assert!(b > 0 && tokens.len() == b, "one token per session");
        let (h, v) = (self.cfg.hidden_size, self.cfg.vocab_size);
        let one_by_one = |ss: &mut [&mut NemotronSession], tt: &[u32]| -> Vec<Vec<f32>> {
            ss.iter_mut().zip(tt).map(|(s, &t)| self.forward(s, &[t])).collect()
        };
        if b == 1 {
            return one_by_one(sess, tokens);
        }
        let mut out = Vec::with_capacity(b);
        // (A session the device's plans take decodes on them alone too: `gpu_ok`.)
        if sess.iter().all(|s| self.gpu_ok(s)) {
            for (ss, tt) in sess.chunks_mut(16).zip(tokens.chunks(16)) {
                match self.gpu_step_batch(ss, tt, true, false) {
                    Some(all) => out.extend(all.chunks(v).map(<[f32]>::to_vec)),
                    None => out.extend(one_by_one(ss, tt)),
                }
            }
            return out;
        }
        // (With a device its matmuls may be the device's, whose rows are not the decode
        // kernels': the sessions it does not decode take turns.)
        if crate::gpu::active().is_some() {
            return one_by_one(sess, tokens);
        }
        // Rows of at most the kernels' width, split evenly (8 bf16 sessions as 4 and 4).
        let per = b.div_ceil(b.div_ceil(self.host_batch_width()));
        for (ss, tt) in sess.chunks_mut(per).zip(tokens.chunks(per)) {
            match self.host_step_batch(ss, tt) {
                Some(hs) => {
                    let _scope = (ss.len() > crate::kernels::decode_max_tokens()).then(|| crate::kernels::decode_max_scope(ss.len()));
                    let logits = self.logits(&hs, ss.len());
                    out.extend(logits.chunks(v).map(<[f32]>::to_vec));
                    debug_assert_eq!(hs.len(), ss.len() * h);
                }
                None => out.extend(one_by_one(ss, tt)),
            }
        }
        out
    }

    /// Whether [`Self::forward_rows_batch`] can take `n` sessions (a GPU plan for them builds).
    pub fn can_batch(&self, n: usize) -> bool {
        let _host = crate::gpu::cpu_scope(self.host_only);
        n > 1
            && crate::gpu::decode_enabled()
            && crate::gpu::active().is_some()
            && self.gpu_batch_plan(n, matches!(self.head_rows, Some((_, Some(_))))).is_some()
    }

    /// [`Self::forward_rows`] for one token of each of several sessions at once on the GPU
    /// ([`Self::gpu_step_batch`]): each session's logits of the rows of
    /// [`Self::load_head_rows`] (all of them when none were set). None (nothing changed) when the
    /// batch cannot run on the GPU.
    pub fn forward_rows_batch(&self, sessions: &mut [NemotronSession], toks: &[u32]) -> Option<Vec<Vec<f32>>> {
        let _host = crate::gpu::cpu_scope(self.host_only);
        let b = sessions.len();
        let all = self.gpu_step_batch(sessions, toks, true, true)?;
        let n = all.len() / b;
        Some(
            all.chunks(n)
                .map(|l| match &self.head_rows {
                    Some((r, None)) => l[r.clone()].to_vec(),
                    _ => l.to_vec(),
                })
                .collect(),
        )
    }

    /// Runs token `tok` through the GPU decode plan: the final-normed hidden state and, if
    /// wanted, the logits. None (nothing changed) when GPU decoding is off or unavailable.
    /// `OXINFER_GPU_DECODE_CHECK=1` compares each step's logits with the CPU's.
    pub fn gpu_step(&self, sess: &mut NemotronSession, tok: u32, want_logits: bool) -> Option<(Vec<f32>, Option<Vec<f32>>)> {
        let _host = crate::gpu::cpu_scope(self.host_only);
        self.gpu_step_with(sess, tok, want_logits, false)
    }

    /// [`Self::gpu_step`]; `rows`: the logits of the rows of [`Self::load_head_rows`] only.
    fn gpu_step_with(&self, sess: &mut NemotronSession, tok: u32, want_logits: bool, rows: bool) -> Option<(Vec<f32>, Option<Vec<f32>>)> {
        if !self.gpu_ok(sess) {
            return None;
        }
        // The full head's plan for a pass that wants no logits (either plan would do).
        let rows = rows && want_logits;
        // A model too large for the card: the host's blocks, then the device's (`gpu_hybrid`).
        if let Some(hy) = self.hybrid() {
            return self.hybrid_step(&hy, sess, tok, want_logits, rows);
        }
        let plan = self.gpu_plan(rows)?;
        let n_logits = match (&self.head_rows, rows) {
            (Some((r, Some(_))), true) => r.len(),
            _ => self.cfg.vocab_size,
        };
        let check = crate::gpu::decode::check().then(|| sess.clone());
        let c = &self.cfg;
        let h = c.hidden_size;
        let mut x = vec![0f32; h];
        self.embed.row(tok as usize, &mut x);
        let mut hidden = vec![0f32; h];
        let mut logits = (want_logits || check.is_some()).then(|| vec![0f32; n_logits]);
        let _timer = prof::start(Cat::Matmul);
        let mut kv: Vec<&mut LayerCache> = Vec::new();
        let mut states: Vec<&mut [f32]> = Vec::new();
        for l in sess.layers.iter_mut() {
            match l {
                LayerState::Attn(cache) => kv.push(cache),
                LayerState::Mamba { conv, ssm } => {
                    states.push(&mut conv[..]);
                    states.push(&mut ssm[..]);
                }
                LayerState::None => {}
            }
        }
        let step = crate::gpu::decode::Step {
            pos: sess.pos,
            t: 1,
            rope_cs: &[],
            x: &x,
            x2: &[],
            kv: &mut kv,
            states: &mut states,
            hidden: &mut hidden,
            logits: logits.as_deref_mut(),
            params: None,
            capture: None,
            scratch: false,
            states_kept: sess.gpu_kept,
        };
        // (The new Mamba-2 states beside the old ones where the plan can: a step the device
        // fails then runs again from states that are whole, and the two sets change places.)
        let aside = plan.steps_aside();
        let ok = if aside {
            let sizes: Vec<usize> = step.states.iter().map(|s| s.len()).collect();
            let mut spare = sess.spare.slices(&sizes);
            plan.step_aside(&mut sess.gpu, step, &mut spare)
        } else {
            plan.step(&mut sess.gpu, step)
        };
        drop(states);
        drop(kv);
        if ok && aside {
            sess.swap_spare(0);
        }
        drop(_timer);
        sess.gpu_kept = ok;
        if !ok {
            sess.gpu_step_failed();
            return None;
        }
        if let (Some(mut cpu), Some(l)) = (check, &logits) {
            let hs = self.forward_capture_host(&mut cpu, &[tok], &[], &[], &mut Vec::new());
            let mut want = self.logits(&hs, 1);
            if let (Some((r, Some(_))), true) = (&self.head_rows, rows) {
                want = want[r.clone()].to_vec();
            }
            crate::gpu::decode::report(sess.pos, &want, l);
        }
        sess.pos += 1;
        Some((hidden, logits.filter(|_| want_logits)))
    }
}

impl crate::generate::TextLm for NemotronModel<'_> {
    type Sess = NemotronSession;
    fn new_session(&self) -> NemotronSession {
        NemotronModel::new_session(self)
    }
    fn hidden_size(&self) -> usize {
        self.cfg.hidden_size
    }
    fn n_layers(&self) -> usize {
        self.cfg.blocks.len()
    }
    fn iv_state<'s>(&self, sess: &'s mut NemotronSession) -> Option<&'s mut crate::intervene::State> {
        Some(&mut sess.iv)
    }
    fn session_len(&self, sess: &NemotronSession) -> usize {
        sess.pos
    }
    fn forward_hidden_mm(&self, sess: &mut NemotronSession, tokens: &[u32], mm: &[(usize, &[f32])]) -> Vec<f32> {
        NemotronModel::forward_hidden_mm(self, sess, tokens, mm)
    }
    fn logits(&self, hidden: &[f32], t: usize) -> Vec<f32> {
        NemotronModel::logits(self, hidden, t)
    }
    fn forward(&self, sess: &mut NemotronSession, tokens: &[u32]) -> Vec<f32> {
        NemotronModel::forward(self, sess, tokens)
    }
    /// One token of each session in one step of the device's plan for several conversations
    /// (up to 16 a step; each row the bits of its session's one-token step), one after the
    /// other where there is none.
    fn forward_batch(&self, sess: &mut [&mut NemotronSession], tokens: &[u32]) -> Vec<Vec<f32>> {
        NemotronModel::forward_batch(self, sess, tokens)
    }
    fn cuts_prompts(&self, _sess: &NemotronSession) -> bool {
        true
    }
    /// GPU-sized chunks (1024 and up) take the prefill plan's size (as `QwenModel::prefill_chunk`).
    fn prefill_chunk(&self, chunk: usize) -> usize {
        let _host = crate::gpu::cpu_scope(self.host_only);
        let plan = chunk >= 1024
            && crate::gpu::decode_enabled()
            && crate::gpu::active().is_some()
            && crate::qwen::prefill_gpu(crate::qwen::PREFILL_GPU_MIN, "plan");
        if plan {
            chunk.max(crate::qwen::prefill_plan_tokens())
        } else {
            chunk
        }
    }
}

/// Runtime interventions (`crate::intervene`): the residual points after the embeddings and
/// after every block, and as neurons the input of `down_proj` of a dense MLP block
/// (`Target::Mlp`), of a MoE block's shared expert (`Target::Shared`) and of its routed experts
/// (`Target::Expert`, before the routing weight).
impl crate::intervene::Host for NemotronModel<'_> {
    fn n_layers(&self) -> usize {
        self.cfg.blocks.len()
    }
    fn hidden(&self) -> usize {
        self.cfg.hidden_size
    }
    fn mlp_inter(&self, layer: usize, target: Target) -> Option<usize> {
        match (&self.layers.get(layer)?.mixer, target) {
            (Mixer::Mlp(m), Target::Mlp) => Some(m.inter),
            (Mixer::Moe(m), Target::Shared) => Some(m.shared.inter),
            (Mixer::Moe(m), Target::Expert(e)) if e < m.up.len() => Some(self.cfg.moe_intermediate_size),
            _ => None,
        }
    }
    fn down_column(&self, layer: usize, target: Target, n: usize) -> Vec<f32> {
        let (down, inter) = match (&self.layers[layer].mixer, target) {
            (Mixer::Mlp(m), _) => (&m.down, m.inter),
            (Mixer::Moe(m), Target::Expert(e)) => (&m.down[e], self.cfg.moe_intermediate_size),
            (Mixer::Moe(m), _) => (&m.shared.down, m.shared.inter),
            _ => panic!("layer {layer} has no MLP"),
        };
        let mut one = vec![0f32; inter];
        one[n] = 1.0;
        let h = self.cfg.hidden_size;
        let mut y = vec![0f32; h];
        linear(down, h, inter, &one, 1, &mut y);
        y
    }
}

/// What the command line's text loop needs of a model. The Mamba state cannot go back to an
/// earlier position, so no draft is offered (`truncate` then panics).
impl crate::dspark::Target for NemotronModel<'_> {
    fn forward_feats(
        &self,
        sess: &mut NemotronSession,
        tokens: &[u32],
        mm: &[(usize, &[f32])],
        layers: &[usize],
        feats: &mut Vec<f32>,
    ) -> Vec<f32> {
        self.forward_capture(sess, tokens, mm, layers, feats)
    }
    fn embed_row(&self, token: u32, out: &mut [f32]) {
        NemotronModel::embed_row(self, token, out)
    }
    fn head_raw(&self, hidden: &[f32], t: usize) -> Vec<f32> {
        self.logits(hidden, t)
    }
    fn vocab_size(&self) -> usize {
        self.cfg.vocab_size
    }
    fn truncate(&self, sess: &mut NemotronSession, len: usize) {
        assert!(len >= sess.pos, "Nemotron-H: the Mamba state cannot go back to an earlier position");
    }
}

#[path = "nemotron_tiny.rs"]
pub mod tiny;

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn config_and_names() {
        let j = json!({
            "model_type": "nemotron_h", "hidden_size": 32, "vocab_size": 64,
            "hybrid_override_pattern": "ME*E-", "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
            "mamba_num_heads": 4, "mamba_head_dim": 8, "n_groups": 2, "ssm_state_size": 8,
            "intermediate_size": 48, "moe_intermediate_size": 16, "moe_shared_expert_intermediate_size": 24,
            "n_routed_experts": 4, "num_experts_per_tok": 2,
        });
        let c = NemotronConfig::from_json(&j).unwrap();
        assert_eq!(c.blocks, [Block::Mamba, Block::Moe, Block::Attention, Block::Moe, Block::Mlp]);
        assert_eq!(c.describe(), "1 Mamba-2, 1 attention, 2 MoE, 1 MLP");
        assert_eq!(c.conv_dim(), 32 + 2 * 2 * 8);
        assert_eq!(c.time_step_limit, (0.0, f64::INFINITY));
        let mut lim = j.clone();
        lim["time_step_limit"] = json!([0.0005, {"__float__": "Infinity"}]);
        assert_eq!(NemotronConfig::from_json(&lim).unwrap().time_step_limit, (0.0005, f64::INFINITY));
        // The speech LM's config nests it, with NeMo's or transformers' block names.
        let s = json!({"model_type": "nemo_speechlm", "llm_config": {
            "hidden_size": 32, "vocab_size": 64, "layers_block_type": ["mamba", "moe", "attention"],
            "n_routed_experts": 4, "num_experts_per_tok": 2,
        }, "text_config": {
            "hidden_size": 32, "vocab_size": 64, "layers_block_type": ["linear_attention", "moe", "full_attention"],
            "n_routed_experts": 4, "num_experts_per_tok": 2,
        }});
        assert_eq!(
            NemotronConfig::from_json(&s).unwrap().blocks,
            [Block::Mamba, Block::Moe, Block::Attention]
        );
        assert!(
            NemotronConfig::from_json(&json!({"hidden_size": 8, "vocab_size": 8, "layers_block_type": ["moe"],
            "n_routed_experts": 4, "num_experts_per_tok": 2, "n_group": 2}))
            .is_err()
        );
        assert_eq!(
            gguf_name("blk.1.ffn_up_exps.weight", &[2688, 1856, 128], 52),
            Some(("model.layers.1.mixer.experts.up_proj".into(), vec![128, 1856, 2688]))
        );
        assert_eq!(
            gguf_name("blk.0.ssm_conv1d.weight", &[4, 6144], 52).map(|x| x.0).as_deref(),
            Some("model.layers.0.mixer.conv1d.weight")
        );
        // The MTP block after the model's.
        assert_eq!(gguf_name("blk.52.attn_q.weight", &[2688, 4096], 52), None);
        // Shapes written with four sizes (a converter's; synthetic0x's BF16 files).
        for (name, ne, shape) in [
            ("output.weight", vec![2688, 131072, 1, 1], vec![131072, 2688]),
            ("blk.1.ffn_up_exps.weight", vec![2688, 1856, 128, 1], vec![128, 1856, 2688]),
            ("blk.0.ssm_a", vec![1, 64, 1, 1], vec![64, 1]),
            ("blk.0.ssm_dt.bias", vec![64, 1, 1, 1], vec![64]),
            ("blk.0.ssm_dt.bias", vec![1, 1, 1, 1], vec![1]),
        ] {
            assert_eq!(gguf_name(name, &ne, 52).map(|x| x.1), Some(shape), "{name} {ne:?}");
        }
    }

    /// The `config.json` of nvidia/Nemotron-Labs-Cascade-3-30B-A3B (the keys the model is built
    /// from; Nemotron-Cascade 2 and Nemotron 3 Nano have the same): its blocks, given as a
    /// pattern, are those Nemotron 3.5 Lightning lists by name, the sizes are Lightning's, and
    /// the time step is not clamped (the config names no limit; the release's own code takes
    /// `(0, inf)` then).
    #[test]
    fn cascade3_config() {
        let j = json!({
            "model_type": "nemotron_h", "hidden_size": 2688, "vocab_size": 131072,
            "hybrid_override_pattern": "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME",
            "num_attention_heads": 32, "num_key_value_heads": 2, "head_dim": 128, "mamba_num_heads": 64,
            "mamba_head_dim": 64, "n_groups": 8, "ssm_state_size": 128, "conv_kernel": 4, "intermediate_size": 1856,
            "moe_intermediate_size": 1856, "moe_shared_expert_intermediate_size": 3712, "n_routed_experts": 128,
            "n_shared_experts": 1, "num_experts_per_tok": 6, "n_group": 1, "topk_group": 1, "norm_topk_prob": true,
            "routed_scaling_factor": 2.5, "layer_norm_epsilon": 1e-05, "mlp_hidden_act": "relu2",
            "mamba_hidden_act": "silu", "mlp_bias": false, "use_bias": false, "use_conv_bias": true,
            "mamba_proj_bias": false, "attention_bias": false, "time_step_min": 0.001, "time_step_max": 0.1,
            "time_step_floor": 0.0001, "chunk_size": 128, "max_position_embeddings": 1048576,
            "num_hidden_layers": 52,
        });
        let c = NemotronConfig::from_json(&j).unwrap();
        assert_eq!(c.num_hidden_layers(), 52);
        assert_eq!(c.describe(), "23 Mamba-2, 6 attention, 23 MoE");
        // NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16's `layers_block_type`.
        let (m, e, a) = ("mamba", "moe", "attention");
        let lightning = [
            m, e, m, e, m, a, e, m, e, m, e, m, a, e, m, e, m, e, m, a, e, m, e, m, e, m, a, e, m, e, m, e, m, a, e, m, e, m, e, m, e, m,
            a, e, m, e, m, e, m, e, m, e,
        ];
        let mut l = j.clone();
        l.as_object_mut().unwrap().remove("hybrid_override_pattern");
        l["layers_block_type"] = json!(lightning.to_vec());
        assert_eq!(NemotronConfig::from_json(&l).unwrap().blocks, c.blocks);
        assert_eq!((c.hidden_size, c.vocab_size), (2688, 131072));
        assert_eq!(
            (c.mamba_num_heads, c.mamba_head_dim, c.n_groups, c.ssm_state_size, c.conv_kernel),
            (64, 64, 8, 128, 4)
        );
        assert_eq!((c.mamba_inner(), c.conv_dim()), (4096, 4096 + 2 * 8 * 128));
        assert_eq!((c.num_attention_heads, c.num_key_value_heads, c.head_dim), (32, 2, 128));
        assert_eq!((c.n_routed_experts, c.num_experts_per_tok, c.routed_scaling_factor), (128, 6, 2.5));
        assert_eq!((c.moe_intermediate_size, c.moe_shared_expert_intermediate_size), (1856, 3712));
        assert_eq!(c.time_step_limit, (0.0, f64::INFINITY));
        assert_eq!((c.time_step_min, c.layer_norm_epsilon), (0.001, 1e-5));
        assert_eq!(c.context_length, Some(1_048_576));
    }

    /// A tiny random checkpoint with every block type, in one of the layouts ([`tiny::write_tiny`]).
    fn tiny(dir: &Path, layout: usize) -> NemotronConfig {
        super::tiny::write_tiny(dir, layout, super::tiny::tiny_json(48, json!({}))).0
    }

    /// The tiny model as a folder the engine loads ([`tiny::write_engine_model`]).
    pub(crate) fn write_engine_model(dir: &Path) {
        super::tiny::write_engine_model(dir, json!({}));
    }

    /// [`write_engine_model`] with the chat template of Nemotron-Labs Cascade 3 (the lines of it
    /// that tell the releases' templates apart: `tests/data/nemotron_chat.json`).
    pub(crate) fn write_engine_model_cascade3(dir: &Path) {
        write_engine_model(dir);
        #[cfg(has_test_data)]
        let template = {
            let fixture: Value = serde_json::from_str(include_str!("../tests/data/nemotron_chat.json")).unwrap();
            fixture["cascade3"]["digest"].as_str().unwrap().to_owned()
        };
        // The packaged crate can still exercise Cascade 3 session handling
        // with just the format marker recognized by NemotronChat::for_template.
        #[cfg(not(has_test_data))]
        let template = "{%- macro render_tool_as_user() %}{%- endmacro %}";
        std::fs::write(dir.join("chat_template.jinja"), template).unwrap();
        // (With the releases' start-of-text token, which their tokenizer puts before plain
        // text and no chat template writes: in the place of `<|endoftext|>`, which they lack.)
        let mut special = crate::qwen::tiny::SPECIAL;
        special[0] = "<s>";
        let tok = crate::inkling::tiny::byte_tokenizer(&special, crate::qwen::tiny::SPECIAL_BASE);
        std::fs::write(dir.join("tokenizer.json"), serde_json::to_vec(&tok).unwrap()).unwrap();
    }

    /// The tiny model as llama.cpp's GGUF file is the model of the checkpoint it was written
    /// from (the names, the shapes and the config from the metadata), also with every shape
    /// written with four sizes, as synthetic0x's BF16 files of Nemotron-Labs Cascade 3; a
    /// bad ShimQuant declaration must fail before loading the matrices.
    #[test]
    fn gguf_files_are_the_checkpoint() {
        crate::pool::init(3);
        let dir = crate::testdir::path("nemotron-gguf");
        let cfg = tiny(&dir, 0);
        let ids: Vec<u32> = (0..23).map(|i| (i * 7 + 3) % 48).collect();
        let run = |path: &Path, cfg: Option<NemotronConfig>| {
            let cfg = cfg.unwrap_or_else(|| NemotronConfig::load(path).unwrap());
            let files = ModelFiles::open(path, true).unwrap();
            let m = NemotronModel::load(cfg, &files, Quant::Bf16).unwrap();
            let mut s = m.new_session();
            let hs = m.forward_hidden(&mut s, &ids);
            (m.cfg.describe(), m.logits(&hs, ids.len()))
        };
        let (blocks, want) = run(&dir, Some(cfg.clone()));
        for four in [false, true] {
            let path = dir.join(format!("four-{four}.gguf"));
            super::tiny::write_gguf(&dir, &path, &cfg, four).unwrap();
            let (b, got) = run(&path, None);
            assert_eq!(b, blocks);
            // The file's `context_length` as the context.
            let ctx = NemotronConfig::load(&path).unwrap().context_length;
            assert_eq!(ctx, Some(cfg.context_length.unwrap_or(8192)));
            let d = want.iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(d < 2e-4 && got.len() == want.len(), "four sizes {four}: max logit diff {d}");
        }
        let stock = crate::gguf::header(&dir.join("four-false.gguf")).unwrap();
        let mut h = crate::gguf::Header::default();
        (h.meta, h.tensors) = (stock.meta.clone(), stock.tensors.clone());
        // A split file's first part, the later blocks' tensors in another: the same blocks
        // (synthetic0x's BF16 file has block 38's router in its second part).
        h.tensors.retain(|t| !t.name.starts_with("blk.") || t.name.starts_with("blk.0."));
        let c = NemotronConfig::from_json(&gguf_config(&h).unwrap()).unwrap();
        assert_eq!((c.describe(), &c.blocks), (blocks.clone(), &cfg.blocks));
        h.meta
            .insert("lattice.pad.orig_ne0.blk.0.ssm_in.weight".into(), crate::gguf::Value::U(32));
        let e = gguf_config(&h).unwrap_err().to_string();
        assert!(e.contains("ShimQuant"), "{e}");
    }

    #[test]
    fn shimquant_padded_matrices_match_the_original_model() {
        let dir = crate::testdir::path("nemotron-shim");
        // Multiples of 32 let us compare the same Q8_0 blocks before
        // and after padding, including the routed decode kernels.
        let j = super::tiny::tiny_json(
            48,
            json!({
                "intermediate_size": 96, "moe_intermediate_size": 32, "moe_shared_expert_intermediate_size": 64
            }),
        );
        let cfg = super::tiny::write_tiny(&dir, 0, j).0;
        let run = |path: &Path, padded: bool| {
            let cfg = NemotronConfig::load(path).unwrap();
            let files = ModelFiles::open(path, false).unwrap();
            let model = NemotronModel::load(cfg, &files, Quant::Bf16).unwrap();
            if padded {
                assert!(model.host_only);
                assert!(model.gpu_graph(false, true).is_none());
            }
            let mut a = model.new_session();
            let mut b = model.new_session();
            let mut logits = model.forward(&mut a, &[3, 7, 11, 13, 17, 19, 22, 34, 26]);
            logits.extend(model.forward(&mut b, &[4, 10, 26]));
            logits.extend(model.forward(&mut a, &[5]));
            for t in 0..6 {
                for row in model.forward_batch(&mut [&mut a, &mut b], &[t, 2 * t + 4]) {
                    logits.extend(row);
                }
            }
            logits
        };
        crate::gpu::on_cpu(|| {
            for (four, q8) in [(true, false), (false, true), (true, true)] {
                let plain = dir.join(format!("plain-{four}-{q8}.gguf"));
                super::tiny::write_gguf_rows(&dir, &plain, &cfg, four, false, q8).unwrap();
                let want = run(&plain, false);
                let path = dir.join(format!("shim-{four}-{q8}.gguf"));
                super::tiny::write_gguf_rows(&dir, &path, &cfg, four, true, q8).unwrap();
                let got = run(&path, true);
                let d = want.iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                assert_eq!(got.len(), want.len());
                assert!(
                    d < 2e-4 && got.iter().all(|x| x.is_finite()),
                    "four dimensions {four}, Q8 {q8}: max logit difference {d}"
                );
            }
        });
        let _ = std::fs::remove_dir_all(dir);
    }

    /// A device that shares the host's memory takes a model when its copy leaves an eighth
    /// of the machine: on a DGX Spark, Cascade 3 in bf16 from its mapped files and Transcribe
    /// as q8, not Transcribe in bf16 beside its transposed experts.
    #[test]
    fn a_unified_device_takes_a_model_its_copy_leaves_room_for() {
        const GB: u64 = 1_000_000_000;
        let total = 131 * GB;
        assert!(unified_room(61 * GB, 117 * GB, total), "Cascade 3, bf16, mapped");
        assert!(unified_room(35 * GB, 88 * GB, total), "Transcribe, q8");
        assert!(!unified_room(62 * GB, 67 * GB, total), "Transcribe, bf16");
        // (The remainder, not the sum, is what counts; and no overflow at the ends.)
        assert!(unified_room(0, total / 8, total) && !unified_room(1, total / 8, total));
        assert!(!unified_room(u64::MAX, u64::MAX, total));
        // (No device active in these tests: a load asks nothing.)
        let dir = crate::testdir::path("nemotron-room");
        let cfg = tiny(&dir, 0);
        let files = ModelFiles::open(&dir, true).unwrap();
        let m = NemotronModel::load(cfg, &files, Quant::Bf16).unwrap();
        assert!(!m.host_only && m.weight_bytes() > m.streamed_bytes());
        drop(m);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The decode kernels' rounding of activations: over quantized matrices (q8, q4, GGUF
    /// blocks) a one-token step rounds its activations to int8, and with the model's planes
    /// ([`default_act_planes`]: three, two for the head) its hidden states and logits are
    /// those of the float products (the same tokens as one pass on the exact GEMM), where
    /// one plane, the kernels' rounding before, is far from them.
    #[test]
    fn decode_steps_round_activations_in_planes() {
        crate::pool::init(3);
        let base = crate::testdir::path("nemotron-planes");
        let sizes = serde_json::json!({
            "torch_dtype": "bfloat16", "hidden_size": 64, "head_dim": 16, "mamba_head_dim": 32, "ssm_state_size": 32,
            "intermediate_size": 64, "moe_intermediate_size": 32, "moe_shared_expert_intermediate_size": 64,
        });
        let (cfg, _) = tiny::write_tiny(&base, 0, tiny::tiny_json(48, sizes));
        let files = ModelFiles::open(&base, true).unwrap();
        let ids: Vec<u32> = (0..23).map(|i| (i * 7 + 3) % 48).collect();
        let far = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        for quant in [Quant::Q8, Quant::Q4] {
            let mut m = NemotronModel::load(cfg.clone(), &files, quant).unwrap();
            assert_eq!(m.act_planes.1, HEAD_PLANES.min(DECODE_PLANES), "the head's planes");
            // The float products: one pass of the tokens (the exact GEMM outside a prompt).
            let whole = {
                let mut s = m.new_session();
                let hs = m.forward_hidden(&mut s, &ids);
                (m.logits(&hs, ids.len()), hs)
            };
            let steps = |m: &NemotronModel| {
                let mut s = m.new_session();
                let (mut hs, mut lg) = (Vec::new(), Vec::new());
                for &t in &ids {
                    let h = m.forward_hidden(&mut s, &[t]);
                    lg.extend(m.logits(&h, 1));
                    hs.extend(h);
                }
                (far(&lg, &whole.0), far(&hs, &whole.1))
            };
            let with = steps(&m);
            m.act_planes = (crate::quant::ActPlanes::ONE, 1);
            let one = steps(&m);
            let q = quant.as_str();
            assert!(
                one.1 > 1e-4,
                "{q}: one plane is the float products ({:.1e}): nothing is rounded here",
                one.1
            );
            assert!(
                with.1 < one.1 / 100.0 && with.0 < one.0 / 20.0,
                "{q}: hidden states {:.1e} and logits {:.1e} from the float products with the model's planes, {:.1e} and {:.1e} with one",
                with.1,
                with.0,
                one.1,
                one.0
            );
        }
        std::fs::remove_dir_all(&base).ok();
    }

    #[test]
    fn fused_mamba_state_keeps_the_dot_order() {
        let mut seed = 251u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed as i32 as f32 / i32::MAX as f32
        };
        for n in [1, 7, 8, 15, 16, 31, 32, 64, 95, 128, 256] {
            let mut s: Vec<_> = (0..n).map(|_| next()).collect();
            let mut want = s.clone();
            for _ in 0..9 {
                let b: Vec<_> = (0..n).map(|_| next()).collect();
                let c: Vec<_> = (0..n).map(|_| next()).collect();
                let (da, dx) = (next().abs(), next());
                scale_inplace(&mut want, da);
                axpy(&mut want, dx, &b);
                let out = mamba_state_row(&mut s, da, dx, &b, &c);
                assert_eq!(out.to_bits(), dot(&want, &c).to_bits(), "state width {n}");
                assert_eq!(s, want);
            }
        }
    }

    #[test]
    fn mamba_heads_keep_every_state_and_readout_bit() {
        let mut seed = 85u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed as i32 as f32 / i32::MAX as f32
        };
        // A whole Cascade 3 head, shorter heads with and without a
        // remainder, and widths served by the generic loop.
        for (hd, ns) in [(64, 128), (4, 128), (7, 128), (1, 128), (12, 127), (8, 129), (64, 64)] {
            let mut state: Vec<_> = (0..hd * ns).map(|_| next()).collect();
            let mut reference = state.clone();
            let mut out = vec![0f32; hd];
            for _ in 0..9 {
                let b: Vec<_> = (0..ns).map(|_| next()).collect();
                let c: Vec<_> = (0..ns).map(|_| next()).collect();
                let x: Vec<_> = (0..hd).map(|_| next()).collect();
                let (da, dt, d) = (next().abs(), next(), next());
                mamba_state(&mut state, da, dt, d, &x, &b, &c, &mut out);
                for ((row, &input), &got) in reference.chunks_mut(ns).zip(&x).zip(&out) {
                    let want = mamba_state_row(row, da, dt * input, &b, &c) + d * input;
                    assert_eq!(got.to_bits(), want.to_bits(), "head {hd} state width {ns}");
                }
                assert!(
                    state.iter().zip(&reference).all(|(a, b)| a.to_bits() == b.to_bits()),
                    "head {hd} state width {ns}"
                );
            }
        }
    }

    /// Requests at once on the CPU: one token of each of several sessions read together
    /// ([`NemotronModel::forward_batch`], the weights once for up to 7 rows, 15 of quantized
    /// matrices) gives each
    /// session the logits of its own step, bit for bit, and leaves it the states of that
    /// step: in float32 (the tiny checkpoint as it is), bf16, q8, q4 and from a GGUF file,
    /// for 1 to 16 sessions of different lengths. Run the reference with one routed
    /// expert at a time, including in the single-session case.
    #[test]
    fn requests_at_once_read_the_weights_once_on_the_cpu() {
        crate::pool::init(3);
        let base = crate::testdir::path("nemotron-host-batch");
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let sizes = serde_json::json!({
            "torch_dtype": "bfloat16", "hidden_size": 64, "head_dim": 16, "mamba_head_dim": 32, "ssm_state_size": 32,
            "intermediate_size": 64, "moe_intermediate_size": 32, "moe_shared_expert_intermediate_size": 64,
        });
        let check = |what: &str, m: &NemotronModel| {
            for n in [1usize, 2, 3, 7, 8, 9, 15, 16] {
                let mut together: Vec<NemotronSession> = (0..n)
                    .map(|k| {
                        let mut s = m.new_session();
                        let ids: Vec<u32> = (0..3 + 2 * k as u32).map(|i| (i * 7 + 3 + k as u32) % 48).collect();
                        m.forward_hidden(&mut s, &ids);
                        s
                    })
                    .collect();
                let mut alone = together.clone();
                for step in 0..4u32 {
                    let t: Vec<u32> = (0..n as u32).map(|k| (k * 31 + step * 7 + 2) % 48).collect();
                    let mut refs: Vec<&mut NemotronSession> = together.iter_mut().collect();
                    let all = m.forward_batch(&mut refs, &t);
                    set_moe_batched(false);
                    for (k, s) in alone.iter_mut().enumerate() {
                        assert!(
                            bits(&m.forward(s, &[t[k]])) == bits(&all[k]),
                            "{what}, {n} together, step {step}: row {k} is not its step alone"
                        );
                    }
                    set_moe_batched(true);
                }
                for (a, b) in together.iter_mut().zip(alone.iter_mut()) {
                    assert_eq!(a.pos, b.pos);
                    assert!(
                        bits(&m.forward(a, &[9])) == bits(&m.forward(b, &[9])),
                        "{what}, {n}: the step after"
                    );
                }
            }
        };
        // (The rows went through one pass: a batch of two is not two passes.)
        let dir = base.join("f32");
        let cfg = tiny(&dir, 0);
        let files = ModelFiles::open(&dir, true).unwrap();
        let m = NemotronModel::load(cfg.clone(), &files, Quant::Bf16).unwrap();
        let mut two = [m.new_session(), m.new_session()];
        let mut refs: Vec<&mut NemotronSession> = two.iter_mut().collect();
        assert!(
            m.host_step_batch(&mut refs, &[1, 2]).is_some(),
            "two sessions are not read together"
        );
        check("float32", &m);
        let path = dir.join("tiny.gguf");
        super::tiny::write_gguf(&dir, &path, &cfg, false).unwrap();
        let gguf = ModelFiles::open(&path, true).unwrap();
        check(
            "GGUF",
            &NemotronModel::load(NemotronConfig::load(&path).unwrap(), &gguf, Quant::Bf16).unwrap(),
        );
        let dir = base.join("bf16");
        let (cfg, _) = tiny::write_tiny(&dir, 0, tiny::tiny_json(48, sizes));
        let files = ModelFiles::open(&dir, true).unwrap();
        for quant in [Quant::Bf16, Quant::Q8, Quant::Q4] {
            check(quant.as_str(), &NemotronModel::load(cfg.clone(), &files, quant).unwrap());
        }
        std::fs::remove_dir_all(&base).ok();
    }

    /// Without a reference (tools/nemotron_tiny.py has it): on a tiny random model the logits do
    /// not depend on how the tokens are split into passes (the Mamba state, the convolution
    /// history and the attention cache carry over), the three checkpoint layouts load the same
    /// model, an embedding override is the token whose embedding it is, and a steered residual
    /// point changes the logits.
    /// `--save-quantized`: a checkpoint written with its matrices quantized loads, in the
    /// three layouts (until December 2026 the copy of a release, one module per expert, did
    /// not load: "cannot find the token embedding", its embedding and experts being looked
    /// for under their float names only; nor did the two others' for the embedding), and computes
    /// what the quantization at load does, bit for bit, from the same embeddings (the copy's
    /// table is quantized too, which a load from bf16 leaves as it is).
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    #[test]
    fn saved_quantized_checkpoints_load() {
        crate::pool::init(3);
        let base = crate::testdir::path("nemotron-saved");
        let ids: Vec<u32> = (0..23).map(|i| (i * 7 + 3) % 48).collect();
        let sizes = serde_json::json!({
            "torch_dtype": "bfloat16", "hidden_size": 64, "head_dim": 16, "mamba_head_dim": 32, "ssm_state_size": 32,
            "intermediate_size": 64, "moe_intermediate_size": 32, "moe_shared_expert_intermediate_size": 64,
        });
        for layout in 0..3 {
            for quant in [Quant::Q8, Quant::Q4] {
                let src = base.join(format!("{layout}-{}", quant.as_str()));
                let (cfg, json) = tiny::write_tiny(&src, layout, tiny::tiny_json(48, sizes.clone()));
                std::fs::write(src.join("config.json"), json.to_string()).unwrap();
                let from = ModelFiles::open(&src, true).unwrap();
                let loaded = NemotronModel::load(cfg, &from, quant).unwrap();
                // (`--quant q4`: the routed experts in 4 bits, the matrices every token goes
                // through in 8, in the copy as at the load.)
                let dense_and_routed = |m: &NemotronModel| {
                    let (h, v, mi) = (m.cfg.hidden_size, m.cfg.vocab_size, m.cfg.moe_intermediate_size);
                    let routed = m.layers.iter().find_map(|l| match &l.mixer {
                        Mixer::Moe(e) => Some(e.up[0].bytes()),
                        _ => None,
                    });
                    (m.lm_head.bytes() >= v * h, routed.unwrap() >= mi * h)
                };
                assert_eq!(dense_and_routed(&loaded), (true, quant == Quant::Q8), "layout {layout}");
                let out = src.join("saved");
                crate::engine::save_quantized(&src, &out, &from, quant).unwrap();
                // A save-only load borrows BF16 views while marking the
                // same precision choices, including per-expert overrides.
                let planned = ModelFiles::open(&src, false)
                    .unwrap()
                    .plan_quantized(|f| {
                        let m = NemotronModel::load(NemotronConfig::load(&src)?, f, quant)?;
                        assert!(matches!(m.lm_head.w, crate::model::Weight::Bf16(..)));
                        Ok(())
                    })
                    .unwrap();
                let fast = src.join("planned");
                crate::engine::save_quantized(&src, &fast, &planned, quant).unwrap();
                for entry in std::fs::read_dir(&out).unwrap() {
                    let entry = entry.unwrap();
                    let path = entry.path();
                    if path.extension().is_some_and(|e| e == "safetensors") {
                        assert!(std::fs::read(path).unwrap() == std::fs::read(fast.join(entry.file_name())).unwrap());
                    }
                }
                let files = ModelFiles::open(&out, true).unwrap();
                assert!(!files.has(NAMES[layout].embed), "the copy holds the embedding as bf16");
                let saved = NemotronModel::load(NemotronConfig::load(&out).unwrap(), &files, Quant::Bf16).unwrap();
                assert_eq!(saved.quant, quant);
                assert_eq!(dense_and_routed(&saved), (true, quant == Quant::Q8), "layout {layout}, saved");
                // (The copy's table is in q8 for both: one row a token, nothing to save.)
                assert!(matches!(saved.embed, Table::Q8(_)), "layout {layout}, {quant:?}: the saved table");
                assert_eq!(saved_table_quant(&from, quant), Some(Quant::Q8));
                // The copy's embedding rows given to both.
                let h = saved.cfg.hidden_size;
                let rows: Vec<Vec<f32>> = ids
                    .iter()
                    .map(|&t| {
                        let mut e = vec![0f32; h];
                        saved.embed_row(t, &mut e);
                        e
                    })
                    .collect();
                let mm: Vec<(usize, &[f32])> = rows.iter().enumerate().map(|(i, e)| (i, &e[..])).collect();
                let run = |m: &NemotronModel| {
                    let hs = m.forward_hidden_mm(&mut m.new_session(), &ids, &mm);
                    m.logits(&hs, ids.len())
                };
                let (want, got) = (run(&loaded), run(&saved));
                assert!(want.iter().all(|x| x.is_finite()));
                assert!(
                    want.iter().zip(&got).all(|(a, b)| a.to_bits() == b.to_bits()),
                    "layout {layout}, {}: the saved checkpoint computes something else",
                    quant.as_str()
                );
                // And its own rows are the quantized table's: close to the release's.
                let own = saved.forward(&mut saved.new_session(), &ids);
                assert!(own.iter().all(|x| x.is_finite()));
            }
        }
    }

    #[test]
    fn passes_layouts_and_overrides_agree() {
        crate::pool::init(3);
        let base = crate::testdir::path("nemotron");
        let ids: Vec<u32> = (0..41).map(|i| (i * 7 + 3) % 48).collect();
        let mut reference: Option<Vec<f32>> = None;
        for layout in 0..3 {
            let dir = base.join(layout.to_string());
            let cfg = tiny(&dir, layout);
            let files = ModelFiles::open(&dir, true).unwrap();
            let m = NemotronModel::load(cfg, &files, Quant::Bf16).unwrap();
            let v = m.cfg.vocab_size;
            // Chunks longer and shorter than the convolution history, and single tokens.
            let mut s = m.new_session();
            let hs = m.forward_hidden(&mut s, &ids);
            let whole = m.logits(&hs, ids.len());
            for chunk in [5usize, 2, 1] {
                let mut s = m.new_session();
                let mut got = Vec::new();
                for c in ids.chunks(chunk) {
                    let hs = m.forward_hidden(&mut s, c);
                    got.extend(m.logits(&hs, c.len()));
                }
                let d = whole.iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                assert!(d < 2e-4, "layout {layout}, chunks of {chunk}: max logit diff {d}");
            }
            assert!(whole.iter().all(|x| x.is_finite()));
            match &reference {
                None => reference = Some(whole.clone()),
                Some(r) => {
                    let d = whole.iter().zip(r).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                    assert!(d < 2e-4, "layout {layout} differs from layout 0 by {d}");
                }
            }
            // An embedding override: token 5's own embedding in place of a token past the
            // vocabulary.
            let mut e = vec![0f32; m.cfg.hidden_size];
            m.embed_row(5, &mut e);
            let mut a = m.new_session();
            let ha = m.forward_hidden(&mut a, &[1, 5, 9]);
            let mut b = m.new_session();
            let hb = m.forward_hidden_mm(&mut b, &[1, v as u32, 9], &[(1, &e)]);
            assert_eq!(ha, hb);
            // No clamp by default; transformers' floor matters to this model, and a session
            // carries it.
            assert_eq!((s.dt_min, s.dt_max), (0.0, f32::INFINITY));
            let mut f = m.new_session();
            f.dt_min = m.cfg.time_step_min as f32;
            let hf = m.forward_hidden(&mut f, &ids);
            assert!(hs.iter().zip(&hf).any(|(a, b)| (a - b).abs() > 1e-6), "no head below the floor");
            // A steered residual point changes the logits.
            use crate::intervene::{Compiled, Ctx, Point, Positions, Spec, Steer};
            let resolve = |s: &str| -> Result<std::path::PathBuf> { Ok(s.into()) };
            let ctx = Ctx {
                resolve: &resolve,
                calibration: None,
                saes: None,
            };
            let steer = Spec {
                steer: vec![Steer {
                    vector: Some((0..m.cfg.hidden_size).map(|i| if i % 2 == 0 { 1.0 } else { -1.0 }).collect()),
                    layer: Some(1),
                    alpha: 2.0,
                    point: Point::Post,
                    positions: Positions::All,
                    ..Default::default()
                }],
                ..Default::default()
            };
            let mut st = m.new_session();
            st.iv.iv = Some(std::sync::Arc::new(Compiled::new(&steer, &m, &ctx).unwrap()));
            let hi = m.forward_hidden(&mut st, &ids);
            assert!(hs.iter().zip(&hi).any(|(a, b)| (a - b).abs() > 1e-3), "steering changes nothing");
            let mut neutral = m.new_session();
            neutral.iv.iv = Some(std::sync::Arc::new(Compiled::new(&Spec::default(), &m, &ctx).unwrap()));
            assert_eq!(hs, m.forward_hidden(&mut neutral, &ids));
            let _ = std::fs::remove_dir_all(&dir);
        }
        let _ = std::fs::remove_dir_all(&base);
    }

    /// A session goes back to a checkpoint as a session that never held the rest: after the
    /// same passes up to it, the logits of what follows have the same bits, also from an
    /// earlier checkpoint with the passes between read again; the cap keeps the lowest and the
    /// newest, and a position without a checkpoint is refused.
    #[test]
    fn checkpoint_cut_back_matches_fresh() {
        let dir = crate::testdir::path("nemotron-cp");
        crate::pool::init(3);
        let cfg = tiny(&dir, 0);
        let files = ModelFiles::open(&dir, true).unwrap();
        std::fs::remove_dir_all(&dir).ok();
        let m = NemotronModel::load(cfg, &files, Quant::Bf16).unwrap();
        let (h, v) = (m.cfg.hidden_size, m.cfg.vocab_size as u32);
        let ids: Vec<u32> = (0..40).map(|i| (i * 7 + 3) % v).collect();
        let other: Vec<u32> = (0..13).map(|i| (i * 5 + 1) % v).collect();
        let bits = |x: Vec<f32>| -> Vec<u32> { x.iter().map(|f| f.to_bits()).collect() };
        // What follows position 24: the rest of the prompt in passes of 7, then single tokens.
        let tail = |sess: &mut NemotronSession| -> Vec<u32> {
            assert_eq!(sess.pos, 24);
            let hs = crate::generate::prefill(&m, sess, &ids[24..], 7, &[]);
            let mut out = m.logits(&hs[hs.len() - h..], 1);
            for t in [5u32, 17, 2, 9] {
                out.extend(m.forward(sess, &[t]));
            }
            bits(out)
        };
        let mut fresh = m.new_session();
        crate::generate::prefill(&m, &mut fresh, &ids[..8], 8, &[]);
        crate::generate::prefill(&m, &mut fresh, &ids[8..24], 8, &[]);
        let want = tail(&mut fresh);
        let mut s = m.new_session();
        crate::generate::prefill(&m, &mut s, &ids[..8], 8, &[]);
        s.checkpoint(2);
        crate::generate::prefill(&m, &mut s, &ids[8..24], 8, &[]);
        s.checkpoint(2);
        assert_eq!(s.checkpoint_positions(), [8, 24]);
        // Further: another pass and single tokens.
        crate::generate::prefill(&m, &mut s, &other, 5, &[]);
        m.forward(&mut s, &[3]);
        assert_eq!((s.reachable(30), s.reachable(23), s.reachable(7)), (24, 8, 0));
        assert!(NemotronSession::cut_to(&mut s, 20).is_err());
        NemotronSession::cut_to(&mut s, 24).unwrap();
        assert!(tail(&mut s) == want, "after going back to the checkpoint of 24");
        // From the earlier one, the passes between read again.
        assert_eq!(s.checkpoint_positions(), [8, 24]);
        NemotronSession::cut_to(&mut s, 8).unwrap();
        assert_eq!(s.checkpoint_positions(), [8]);
        crate::generate::prefill(&m, &mut s, &ids[8..24], 8, &[]);
        assert!(tail(&mut s) == want, "after going back to the checkpoint of 8");
        // The cap: the lowest and the newest stay.
        let mut s = m.new_session();
        for (i, c) in ids.chunks(8).enumerate() {
            crate::generate::prefill(&m, &mut s, c, 8, &[]);
            s.checkpoint(if i < 3 { 3 } else { 2 });
        }
        assert_eq!(s.checkpoint_positions(), [8, 40]);
        s.checkpoint(0);
        assert_eq!(s.checkpoint_positions(), [8, 40]);
    }
}
