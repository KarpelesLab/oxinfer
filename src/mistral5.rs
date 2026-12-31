//! Mistral 5 Nano and Flash ("NemoChonk": mistralai/NemoChonk-Nano-95B-A7B-Preview and
//! mistralai/NemoChonk-Flash-422B-A24B-Preview; Mistral's `params.json` / `consolidated*`
//! layout, called `mistral_large5` here as in Mistral's serving code; llama.cpp `nemochonk`).
//!
//! `hybrid_layer_pattern` spells the stack one sublayer a character: a mixer (`M`: a Gated
//! DeltaProduct recurrence, `*`: attention) followed by at most one feed-forward (`-`: dense,
//! `E`: a mixture of experts). A block is a mixer with its feed-forward.
//!
//! - Wide residual: three residual streams, all starting as the token's embedding. A sublayer
//!   reads `rms_norm(sum_s sigmoid(read_logit[s]) x_s)` and writes its output `y` back as
//!   `x_s <- x_s (1 - max_forget sigmoid(-retention_logit[s])) + 2 sigmoid(write_logit[s]) y`.
//!   A block's mixer input and the routed experts' input (the "shortcut") are both read before
//!   the mixer writes; the final hidden state is one more read.
//! - Gated DeltaProduct (`M`): projections give a query (`heads x 128`), three keys and three
//!   values per head (`heads x 3 x 128`, `heads x 3 x 64`), an output gate, a decay logit per
//!   head and three update strengths per head. Query, keys and values go through a causal
//!   depthwise convolution (kernel 4, no bias) and SiLU. Per head, with a state `S` of
//!   `[64, 128]`: `S <- exp(g) S` with `g = -exp(A_log) softplus(decay + dt_bias)` (clamped
//!   from below by `decay.lower_bound` when set), then for each of the three updates
//!   `S <- S + beta_j (v_j - S k_j) k_j^T` with `k_j` L2-normalized and `beta_j` a sigmoid, then
//!   the read `S q / sqrt(128)` with `q` L2-normalized. The read times `silu(gate)`, RMS-normed
//!   per head, projected out.
//! - Attention (`*`): multi-query attention (one key / value head) without any position
//!   encoding. Past `dsa.topk` (2048) cached positions a token attends only to the `topk`
//!   positions its block's indexer scores highest: `sum_h w_h relu(q_h . k)`, with `q` from the
//!   layer-normed input (`heads x 128`), `k` a layer-normed projection of each position's input
//!   (128, kept beside the KV cache) and `w` a projection of the input times
//!   `(heads * 128)^-0.5`.
//! - Feed-forwards use `w2(act(w1 x))` with `act(x) = (16 tanh(relu(x) / 16))^2`. A mixture
//!   routes on the shortcut: sigmoid scores, the top 10 of `score + bias` (`router_bias_space`
//!   "score") or `logit + bias` ("logit"), their scores renormalized to sum 1 and times
//!   `routed_scale`. The experts work in a latent space (`routed_expert_down_proj` of the
//!   shortcut, 768 or 1536 wide); their weighted sum is RMS-normed and projected back
//!   (`routed_expert_up_proj`), and added to a shared expert that reads the feed-forward's own
//!   input.
//!
//! Everything runs in float32 on the stored weights. The reference serves the trunk with FP8
//! weights and FP8 activations rounded at run time, FP8 KV and indexer caches and bf16 residual
//! streams: its outputs differ from these (see docs/mistral-5.md). The trunk's bf16 tensors
//! are not FP8 values: the reference rounds 112 of them to E4M3 times their `qscale_weight`
//! scales at its load, which [`TrunkMode::Fp8`] does on request (KL 1.5e-3 from the stored
//! values on Nano, and slower: the default reads what is stored). The routed experts are
//! MXFP4 and stay so, read where the release stores them ([`ExpertsMode`]).
//!
//! Checkpoints: Mistral's layout (tensor names by sublayer index: a mixture's tensors sit under
//! its mixer's index, a dense feed-forward's under its own) and llama.cpp GGUF files, whose
//! tensors are named by block and store the stream weights after their sigmoids, `-exp(A_log)`,
//! one convolution kernel for query, keys and values, and the keys, values and update strengths
//! ordered update first (`[update, head]` instead of `[head, update]`): see `gguf_name`.
//!
//! The session keeps, per recurrent block, the convolution's last three inputs and the heads'
//! states. Those cannot be rebuilt for an earlier position, so going back takes a checkpoint
//! ([`Mistral5Session::checkpoint`]), as for Nemotron-H's Mamba states.
//!
//! Runtime interventions ([`crate::intervene`]): the residual of a token is the mean of its
//! three streams ([`crate::intervene::State::point_copies`]), after the embeddings (point 0)
//! and after block `l` (point `2 l + 2`); neurons are the inputs of `w2` of a dense
//! feed-forward, of the shared expert and of the routed experts.

use crate::attn::top::top_positions;
use crate::intervene::{NeuronHook, Target};
use crate::kernels::*;
use crate::model::{LayerCache, Lin, Quant, Table, attention, attention_prefill, linear_grouped, load_lin, load_lin_experts, table_quant};
use crate::prof::{self, Cat};
use crate::quant::PageVec;
use crate::safetensors::{ModelFiles, SafeTensors};
use anyhow::{Context, Result, anyhow, bail, ensure};
use serde_json::Value;
use std::path::Path;

/// The model type of a Mistral 5 checkpoint in Mistral's layout (it has no `config.json`).
pub const MODEL_TYPE: &str = "mistral_large5";

/// The small files of a release in Mistral's layout: its configuration and its tokenizer.
pub const NATIVE_FILES: [&str; 2] = ["params.json", "tekken.json"];

/// Whether `model_type` (or a GGUF architecture) is this family.
pub fn is_model_type(mt: &str) -> bool {
    matches!(mt, MODEL_TYPE | "nemochonk" | "mistral5")
}

/// Whether `dir` holds a checkpoint in Mistral's layout of this family: a `params.json` with a
/// `hybrid_layer_pattern` and no `config.json`.
pub fn is_native_dir(dir: &Path) -> bool {
    !crate::fsx::exists(&dir.join("config.json")) && params(dir).is_some_and(|p| p.get("hybrid_layer_pattern").is_some())
}

/// `params.json` of `dir`.
pub fn params(dir: &Path) -> Option<Value> {
    serde_json::from_slice(&crate::fsx::read(&dir.join("params.json")).ok()?).ok()
}

/// Whether `shards` hold a checkpoint of this family in Mistral's naming.
pub(crate) fn is_native(shards: &[SafeTensors]) -> bool {
    let has = |name| shards.iter().any(|s| s.info(name).is_some());
    has("wide_residual_readout.read_logit") && has("tok_embeddings.weight")
}

/// The weights with a corresponding `weight_scale`, possibly in a
/// different shard. Collect these before indexing the final names.
pub(crate) fn scaled_names(shards: &[SafeTensors]) -> std::collections::HashSet<String> {
    shards
        .iter()
        .flat_map(|s| s.names())
        .filter_map(|n| n.strip_suffix("_scale").filter(|w| w.ends_with(".weight")))
        .map(str::to_owned)
        .collect()
}

/// Bytes the MXFP4 experts of a release take once repacked into ggml's blocks, in memory
/// (`model::mxfp4_matrix`: 17 bytes for the release's 16 and its scale byte apart); 0
/// for a GGUF file, whose experts are read in place.
pub fn repacked_bytes(files: &ModelFiles) -> u64 {
    files
        .names()
        .filter(|n| n.ends_with(".weight_packed"))
        .filter_map(|n| files.info(n))
        .map(|i| (i.end - i.start) as u64 / 16 * 17)
        .sum()
}

/// Errors when the machine cannot hold the repacked experts of a release
/// ([`repacked_bytes`]) beside the rest of its weights: loading it would take the system into
/// swap. (Most of the 258 GB of Flash's release. A conversion that keeps the experts as MXFP4
/// is mapped.)
fn repack_room(files: &ModelFiles) -> Result<()> {
    let repack = repacked_bytes(files);
    let Some(av) = crate::platform::available_memory().filter(|_| repack > 0) else {
        return Ok(());
    };
    // The rest is mapped (the engine and the CLI map a release) or already in memory.
    let rest = match files.mappings() {
        Some(_) => files.total_bytes().saturating_sub(repack),
        None => 0,
    };
    if repack + rest > av {
        bail!(
            "Mistral 5: the release's MXFP4 experts are repacked in memory ({:.0} GB, beside {:.0} GB of other weights) and {:.0} GB \
             are available: use a GGUF conversion that keeps the experts as MXFP4 (MXFP4_MOE), which is read in place",
            repack as f64 / 1e9,
            rest as f64 / 1e9,
            av as f64 / 1e9
        );
    }
    Ok(())
}

/// The name a tensor of Mistral's layout is read under: the vision tower and projector as
/// transformers names them (what [`crate::pixtral`] reads, see
/// [`crate::mistral4::native_name`]), the MXFP4 experts as compressed-tensors names them
/// (`weight_packed`, what [`crate::model::load_lin`] repacks); the rest keeps its name.
pub(crate) fn native_name(n: &str, dtype: &str, scaled: &std::collections::HashSet<String>) -> Option<String> {
    if dtype == "U8" && scaled.contains(n) {
        return Some(format!("{n}_packed"));
    }
    let vision = [
        "vision_encoder.",
        "pre_mm_projector_norm.",
        "patch_merger.",
        "vision_language_adapter.",
    ];
    if vision.iter().any(|p| n.starts_with(p)) {
        return crate::mistral4::native_name(n);
    }
    None
}

/// The mixer of a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum MixerKind {
    /// Gated DeltaProduct (`M`).
    Gdp,
    /// Sparse multi-query attention (`*`).
    Attention,
}

/// The feed-forward of a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum FfnKind {
    None,
    /// `-`
    Dense,
    /// `E`
    Moe,
}

/// A mixer with its feed-forward.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Block {
    pub mixer: MixerKind,
    pub ffn: FfnKind,
    /// The index the mixer's tensors are named by (`layers.{layer}.`).
    pub layer: usize,
    /// The index the feed-forward's tensors are named by.
    pub ffn_layer: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct GdpConfig {
    pub heads: usize,
    pub qk_dim: usize,
    pub v_dim: usize,
    pub kernel: usize,
    /// Updates per token.
    pub householder: usize,
    /// The lowest log decay, when clamped.
    pub decay_min: Option<f32>,
}

impl GdpConfig {
    /// Channels of the convolution: the query, the keys and the values of all heads.
    pub fn channels(&self) -> usize {
        self.heads * (self.qk_dim + self.householder * (self.qk_dim + self.v_dim))
    }
    /// Width of the mixer's output before `wo`.
    pub fn inner(&self) -> usize {
        self.heads * self.v_dim
    }
    /// Floats of the heads' states.
    pub fn state(&self) -> usize {
        self.heads * self.v_dim * self.qk_dim
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct IndexerConfig {
    pub topk: usize,
    pub heads: usize,
    pub dim: usize,
    pub eps: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MoeConfig {
    pub experts: usize,
    pub top_k: usize,
    pub scale: f32,
    /// Width of an expert's hidden layer (and of the shared expert's).
    pub hidden: usize,
    /// Width of the latent space the routed experts work in.
    pub latent: usize,
    /// The selection bias is added to the logits rather than to the sigmoid scores.
    pub bias_on_logits: bool,
}

/// The multi-token prediction head: one attention + mixture layer applied `depth` times.
#[derive(Clone, Debug, PartialEq)]
pub struct MtpConfig {
    pub depth: usize,
    /// The routed experts read `shortcut_moe_pre_norm` of the layer's input rather than the
    /// feed-forward's input.
    pub shortcut: bool,
    pub indexer: IndexerConfig,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Mistral5Config {
    pub dim: usize,
    pub vocab_size: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    /// Width of a dense feed-forward's hidden layer.
    pub hidden_dim: usize,
    pub norm_eps: f32,
    /// `max_position_embeddings`: the context the model was trained for.
    pub context: usize,
    pub blocks: Vec<Block>,
    /// Residual streams.
    pub streams: usize,
    pub max_forget: f32,
    /// `squared_relu_tanh_clamp_scale`.
    pub clamp: f32,
    pub gdp: GdpConfig,
    pub indexer: IndexerConfig,
    pub moe: MoeConfig,
    pub mtp: Option<MtpConfig>,
    /// A llama.cpp GGUF file's layout (see the module docs).
    pub gguf: bool,
    /// A recurrent block's keys, values and update strengths are stored update first
    /// (`[update, head]`: llama.cpp's `nemochonk` files) instead of head first.
    pub update_major: bool,
}

fn indexer_of(d: &Value) -> Result<IndexerConfig> {
    let u = |k: &str| d[k].as_u64().map(|x| x as usize).with_context(|| format!("dsa.{k}"));
    if d["rope_head_dim"].as_u64().unwrap_or(0) != 0 {
        bail!("mistral_large5: an indexer with rotary dimensions is not supported");
    }
    Ok(IndexerConfig {
        topk: u("topk")?,
        heads: u("n_heads")?,
        dim: u("head_dim")?,
        eps: d["norm_eps"].as_f64().unwrap_or(1e-6) as f32,
    })
}

/// The blocks of a layer pattern, the tensors named by sublayer (Mistral's layout) or by block.
pub fn blocks_of(pattern: &str, by_block: bool) -> Result<Vec<Block>> {
    let ch: Vec<char> = pattern.chars().collect();
    let mut blocks = Vec::new();
    let mut i = 0;
    while i < ch.len() {
        let mixer = match ch[i] {
            'M' => MixerKind::Gdp,
            '*' => MixerKind::Attention,
            c => bail!("mistral_large5: layer pattern {pattern:?}: {c:?} at {i} where a mixer (M or *) was expected"),
        };
        let ffn = match ch.get(i + 1) {
            Some('-') => FfnKind::Dense,
            Some('E') => FfnKind::Moe,
            _ => FfnKind::None,
        };
        let b = blocks.len();
        blocks.push(Block {
            mixer,
            ffn,
            layer: if by_block { b } else { i },
            // (A mixture's tensors are named by its mixer's sublayer.)
            ffn_layer: match ffn {
                _ if by_block => b,
                FfnKind::Dense => i + 1,
                _ => i,
            },
        });
        i += if ffn == FfnKind::None { 1 } else { 2 };
    }
    if blocks.is_empty() {
        bail!("mistral_large5: empty layer pattern");
    }
    Ok(blocks)
}

impl Mistral5Config {
    /// The config of a checkpoint folder (`params.json`) or of a GGUF file.
    pub fn load(dir: &Path) -> Result<Self> {
        if crate::gguf::is_gguf(dir) {
            return Self::from_json(&crate::gguf::header(dir)?.config_json()?);
        }
        let p = params(dir).with_context(|| format!("no params.json in {}", dir.display()))?;
        Self::from_json(&p)
    }

    /// From `params.json` (with `"gguf": true`: tensors named and laid out as in a GGUF file).
    pub fn from_json(p: &Value) -> Result<Self> {
        crate::config::check_sizes(p)?;
        let u = |v: &Value, k: &str| v[k].as_u64().map(|x| x as usize).with_context(|| format!("mistral_large5: no {k}"));
        let gguf = p["gguf"].as_bool().unwrap_or(false);
        let pattern = p["hybrid_layer_pattern"]
            .as_str()
            .context("mistral_large5: no hybrid_layer_pattern")?;
        let blocks = blocks_of(pattern, gguf)?;
        if let Some(n) = p["n_layers"].as_u64()
            && n as usize != pattern.chars().count()
        {
            bail!(
                "mistral_large5: a layer pattern of {} sublayers for n_layers {n}",
                pattern.chars().count()
            );
        }
        let unsupported = |what: &str| -> Result<()> { bail!("mistral_large5: {what} is not supported") };
        if p["nope"].as_str().is_some_and(|s| s != "nope") {
            unsupported("attention with positions (nope)")?;
        }
        if p["ffn_type"].as_str().is_some_and(|s| s != "squared_relu") {
            unsupported("this ffn_type")?;
        }
        for k in [
            "ragged_attention",
            "softmax_tanh_gating",
            "llama_4_scaling",
            "kv_lora_rank",
            "yarn",
            "kv_sharing",
        ] {
            if !p[k].is_null() {
                unsupported(k)?;
            }
        }
        if p["tied_embeddings"].as_bool() == Some(true) || p["ssmax_scaling"].as_bool() == Some(true) || p["lerope"].as_bool() == Some(true)
        {
            unsupported("tied embeddings, ssmax scaling or lerope")?;
        }
        let g = &p["gdp"];
        if g["output_gate"].as_str().is_some_and(|s| s != "mamba2") || g["decay"]["activation"].as_str().is_some_and(|s| s != "softplus") {
            unsupported("this GDP output gate or decay activation")?;
        }
        let gdp = GdpConfig {
            heads: u(g, "n_qk_heads")?,
            qk_dim: u(g, "qk_head_dim")?,
            v_dim: u(g, "v_head_dim")?,
            kernel: u(g, "conv_kernel_size")?,
            householder: u(g, "num_householder")?,
            decay_min: g["decay"]["lower_bound"].as_f64().map(|x| x as f32),
        };
        if g["n_v_heads"].as_u64().is_some_and(|n| n as usize != gdp.heads) || gdp.kernel < 2 || gdp.householder == 0 {
            unsupported("a GDP mixer with other value heads than key heads, or without convolution")?;
        }
        let m = &p["moe"];
        if m["renorm_strategy"].as_str().is_some_and(|s| s != "NORMALIZED_SIGMOID")
            || m["num_expert_groups"].as_u64().unwrap_or(1) != 1
            || m["num_shared_experts"].as_u64().unwrap_or(1) != 1
            || m["route_every_n"].as_u64().unwrap_or(1) != 1
            || m["expert_latent_rms_norm"].as_bool() == Some(false)
            || m["shortcut_moe_pos1"].as_bool() == Some(false)
        {
            unsupported("this mixture of experts (routing, groups, shared experts, latent norm or shortcut)")?;
        }
        let moe = MoeConfig {
            experts: u(m, "num_experts")?,
            top_k: u(m, "num_experts_per_tok")?,
            scale: m["routed_scale"].as_f64().unwrap_or(1.0) as f32,
            hidden: u(m, "expert_hidden_dim")?,
            latent: u(m, "expert_latent_dim")?,
            bias_on_logits: match m["router_bias_space"].as_str().unwrap_or("logit") {
                "logit" => true,
                "score" => false,
                s => bail!("mistral_large5: router bias space {s:?}"),
            },
        };
        if moe.top_k == 0 || moe.top_k > moe.experts {
            bail!("mistral_large5: {} experts per token of {}", moe.top_k, moe.experts);
        }
        let w = &p["residual"]["wide_residual"];
        if w["wide_embedding"].as_bool() == Some(true) || !p["residual"]["residual_discount"].is_null() {
            unsupported("a wide embedding or residual discount")?;
        }
        let indexer = indexer_of(&p["dsa"])?;
        // Every attention block runs its own indexer.
        if let Some(sh) = p["dsa"]["sharing"].as_str() {
            let sh: Vec<&str> = sh.split(',').collect();
            for (i, c) in pattern.chars().enumerate() {
                if c == '*' && sh.get(i).is_some_and(|s| *s != "full") {
                    unsupported("an attention block that shares another's indexer")?;
                }
            }
        }
        let mtp = match &p["mtp"] {
            Value::Null => None,
            t => {
                if t["n_layers"].as_u64() != Some(1)
                    || t["is_moe"].as_bool() != Some(true)
                    || t["norm_strategy"].as_str() != Some("megatron")
                    || !t["dspark"].is_null()
                {
                    None
                } else {
                    Some(MtpConfig {
                        depth: u(t, "depth")?,
                        shortcut: t["shortcut_moe"].as_bool().unwrap_or(false),
                        indexer: indexer_of(&t["dsa"])?,
                    })
                }
            }
        };
        let c = Self {
            dim: u(p, "dim")?,
            vocab_size: u(p, "vocab_size")?,
            n_heads: u(p, "n_heads")?,
            n_kv_heads: p["n_kv_heads"].as_u64().unwrap_or(1) as usize,
            head_dim: u(p, "head_dim")?,
            hidden_dim: u(p, "hidden_dim")?,
            norm_eps: p["norm_eps"].as_f64().unwrap_or(1e-5) as f32,
            context: p["max_position_embeddings"].as_u64().unwrap_or(1 << 20) as usize,
            blocks,
            streams: w["num_residuals"].as_u64().unwrap_or(3) as usize,
            max_forget: w["retention"]["max_forget"].as_f64().unwrap_or(0.1) as f32,
            clamp: p["squared_relu_tanh_clamp_scale"].as_f64().unwrap_or(16.0) as f32,
            gdp,
            indexer,
            moe,
            mtp,
            gguf,
            update_major: p["update_major"].as_bool().unwrap_or(false),
        };
        if c.streams == 0 || c.n_kv_heads == 0 || !c.n_heads.is_multiple_of(c.n_kv_heads) || !c.head_dim.is_multiple_of(4) {
            bail!("mistral_large5: bad stream or attention head counts");
        }
        Ok(c)
    }

    pub fn n_blocks(&self) -> usize {
        self.blocks.len()
    }
}

/// How a block's sublayer reads the streams and writes its output back (the weights after
/// their sigmoids): `read[s]`, and `x_s <- keep[s] x_s + write[s] y`.
struct Conn {
    read: Vec<f32>,
    keep: Vec<f32>,
    write: Vec<f32>,
}

struct Gdp<'a> {
    q: Lin<'a>,     // [heads * dk, H]
    k: Lin<'a>,     // [heads * r * dk, H]
    v: Lin<'a>,     // [heads * r * dv, H]
    gate: Lin<'a>,  // [heads * dv, H]
    decay: Lin<'a>, // [heads, H]
    beta: Lin<'a>,  // [heads * r, H]
    /// The depthwise kernels over `[q | k | v]`, `[kernel][channels]` (the last multiplies the
    /// current token).
    conv_w: Vec<f32>,
    /// `-exp(A_log)` per head.
    a: Vec<f32>,
    dt_bias: Vec<f32>,
    norm: Vec<f32>,
    out: Lin<'a>, // [H, heads * dv]
}

struct Indexer<'a> {
    q_norm_w: Vec<f32>,
    q_norm_b: Vec<f32>,
    q: Lin<'a>, // [heads * dim, H]
    k: Lin<'a>, // [dim, H]
    k_norm_w: Vec<f32>,
    k_norm_b: Vec<f32>,
    w: Lin<'a>, // [heads, H]
    cfg: IndexerConfig,
}

struct Attn<'a> {
    q: Lin<'a>,
    k: Lin<'a>,
    v: Lin<'a>,
    o: Lin<'a>,
    indexer: Indexer<'a>,
}

/// `w2(act(w1 x))`.
struct Mlp<'a> {
    w1: Lin<'a>,
    w2: Lin<'a>,
    inter: usize,
}

struct Moe<'a> {
    router: Vec<f32>, // [experts, H]
    bias: Vec<f32>,
    down: Lin<'a>,    // [latent, H]
    up: Lin<'a>,      // [H, latent]
    norm: Vec<f32>,   // [latent]
    w1: Vec<Lin<'a>>, // per expert [hidden, latent]
    w2: Vec<Lin<'a>>, // per expert [latent, hidden]
    /// The experts of a release read where they are stored (`w1` and `w2` are then empty):
    /// see [`ExpertsMode`].
    packed: Vec<[Packed<'a>; 2]>,
    /// The parts of the mapped files that hold the tensors of `packed` (address, bytes; one a
    /// file that has any), for a device that reads them in place through a buffer a part
    /// (Metal's steps); empty where a tensor is not in a mapped file.
    #[cfg_attr(
        not(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64")),
        allow(dead_code)
    )]
    spans: Vec<(usize, usize)>,
    shared: Mlp<'a>,
}

/// One MXFP4 matrix of a release as stored: two E2M1 codes a byte, an E8M0 scale per 32 values.
#[derive(Clone, Copy)]
struct Packed<'a> {
    codes: &'a [u8],
    scales: &'a [u8],
}

impl Packed<'_> {
    fn bytes(&self) -> usize {
        self.codes.len() + self.scales.len()
    }
    fn mem_ranges(&self) -> Vec<(usize, usize)> {
        vec![
            (self.codes.as_ptr() as usize, self.codes.len()),
            (self.scales.as_ptr() as usize, self.scales.len()),
        ]
    }
}

/// In a prompt's pass, an expert read in place that at most this many tokens chose runs on the
/// row kernel instead of the grouped GEMM.
const SPARSE_ROWS: usize = 2;

/// A release's MXFP4 matrix for the prompt passes' grouped GEMM ([`matmul_quant_grouped`],
/// which decodes a few rows at a time beside its float products): [`Packed`] with its shape.
/// (Short passes take [`packed_batch`], never the int8-activation decode kernels.)
struct PackedMat<'a> {
    p: Packed<'a>,
    n_out: usize,
    n_in: usize,
}

impl QMat for PackedMat<'_> {
    fn n_out(&self) -> usize {
        self.n_out
    }
    fn n_in(&self) -> usize {
        self.n_in
    }
    fn bytes(&self) -> usize {
        self.p.bytes()
    }
    fn dequantize_rows(&self, r0: usize, r1: usize, out: &mut [f32]) {
        let n = self.n_in;
        crate::ergo::mxfp4_row(&self.p.codes[r0 * n / 2..r1 * n / 2], &self.p.scales[r0 * n / 32..r1 * n / 32], out);
    }
    fn dequantize_block(&self, r0: usize, r1: usize, k0: usize, k1: usize, out: &mut [f32]) -> bool {
        let n = self.n_in;
        if !k0.is_multiple_of(32) || !k1.is_multiple_of(32) || k1 > n || k0 >= k1 {
            return false;
        }
        for (r, o) in (r0..r1).zip(out.chunks_exact_mut(k1 - k0)) {
            crate::ergo::mxfp4_row(
                &self.p.codes[(r * n + k0) / 2..(r * n + k1) / 2],
                &self.p.scales[(r * n + k0) / 32..(r * n + k1) / 32],
                o,
            );
        }
        true
    }
    unsafe fn rows_t1(&self, _: &crate::quant::QAct, _: usize, _: *mut f32, _: usize, _: usize) {
        unreachable!("experts read in place have no int8-activation kernels")
    }
    unsafe fn rows_tc(&self, _: &crate::quant::QAct, _: usize, _: usize, _: *mut f32, _: usize, _: usize) {
        unreachable!("experts read in place have no int8-activation kernels")
    }
}

#[derive(Clone, Copy)]
struct OutPtr(*mut f32);
// SAFETY: tasks write disjoint elements.
unsafe impl Send for OutPtr {}
unsafe impl Sync for OutPtr {}
impl OutPtr {
    #[inline(always)]
    fn get(self) -> *mut f32 {
        self.0
    }
}

/// Rows `off[j]..off[j + 1]` of `y` (`[_, n_out]`) = those rows of `x` (`[_, n_in]`) times
/// MXFP4 matrix `ps[j]` read in place, every matrix in one parallel region. An output is one
/// row of a matrix times one input row, computed alone: it does not depend on the other
/// rows, jobs or threads. The input scratch is consumed. On ARM we rearrange
/// it once to match the packed weights, saving two shuffles per row and block.
fn packed_batch(ps: &[Packed], off: &[usize], n_out: usize, n_in: usize, x: &mut [f32], y: &mut [f32]) {
    let _timer = prof::start(Cat::Matmul);
    prof::add_bytes(ps.iter().map(|p| p.bytes()).sum());
    #[cfg(target_arch = "aarch64")]
    crate::ergo::mxfp4_neon::prepare(x);
    // Charge once for unpacking a row and once per token using it. A
    // popular expert may take several times as long as a singleton.
    // Start with long runs and shrink the last tasks so fast cores can
    // help finish the pass. Keep whole groups of 16 rows where possible.
    let shares = crate::pool::threads() * 2;
    let mut left = (ps.len() + off[ps.len()]) * n_out;
    let mut tasks = Vec::with_capacity(ps.len().max(shares));
    for j in 0..ps.len() {
        let cost = 1 + off[j + 1] - off[j];
        let mut r = 0;
        while r < n_out {
            let rows = left.div_ceil(shares * cost * 16) * 16;
            let end = (r + rows).min(n_out);
            tasks.push((j, r, end));
            left -= (end - r) * cost;
            r = end;
        }
    }
    let yp = OutPtr(y.as_mut_ptr());
    crate::pool::run(tasks.len(), &|i| {
        let (j, r0, r1) = tasks[i];
        let p = &ps[j];
        #[cfg(target_arch = "x86_64")]
        if crate::ergo::mxfp4_x86::rows(
            &p.codes[r0 * n_in / 2..r1 * n_in / 2],
            &p.scales[r0 * n_in / 32..r1 * n_in / 32],
            n_in,
            &x[off[j] * n_in..off[j + 1] * n_in],
            |r, ti, v| {
                // SAFETY: element (off[j] + ti, r0 + r) belongs to this task alone.
                unsafe { *yp.get().add((off[j] + ti) * n_out + r0 + r) = v };
            },
        ) {
            return;
        }
        #[cfg(not(target_arch = "aarch64"))]
        let mut row = vec![0f32; n_in];
        for r in r0..r1 {
            let (codes, scales) = (
                &p.codes[r * n_in / 2..(r + 1) * n_in / 2],
                &p.scales[r * n_in / 32..(r + 1) * n_in / 32],
            );
            let write = |ti: usize, v| {
                // SAFETY: element (ti, r) belongs to this task alone.
                unsafe { *yp.get().add(ti * n_out + r) = v };
            };
            #[cfg(target_arch = "aarch64")]
            crate::ergo::mxfp4_neon::dot_rows(codes, scales, &x[off[j] * n_in..off[j + 1] * n_in], |i, v| write(off[j] + i, v));
            #[cfg(not(target_arch = "aarch64"))]
            {
                crate::ergo::mxfp4_row(codes, scales, &mut row);
                for ti in off[j]..off[j + 1] {
                    write(ti, dot(&row, &x[ti * n_in..(ti + 1) * n_in]));
                }
            }
        }
    });
}

/// The completed first products of one group of packed experts.
/// Its activation can run while the device multiplies a second group.
pub struct ExpertActivation<'a> {
    rows: &'a mut [f32],
    width: usize,
    clamp: f32,
}

impl ExpertActivation<'_> {
    pub fn finish(self) {
        for_chunks(self.rows, self.width, true, |_, row| act(row, self.clamp));
    }
}

/// [`packed_batch`], on the device where a step's products go there ([`device_steps`]) and
/// the device reads the experts where the host has them
/// ([`crate::gpu::Backend::matvec_packed`]: CUDA on a DGX Spark; `OXINFER_MISTRAL5_DEVICE_EXPERTS=0`
/// keeps them on the host): all the matrices of the call in one submission, each output
/// still one row of a matrix times one input row, computed alone. Not (`resident` false)
/// for a checkpoint streamed from storage: a device reads a page that is not in memory far
/// slower than the host's read-ahead brings it.
fn packed_products(
    ps: &[Packed],
    off: &[usize],
    (n_out, n_in): (usize, usize),
    x: &mut [f32],
    y: &mut [f32],
    resident: bool,
    mut activation: Option<ExpertActivation<'_>>,
) {
    let done = if resident
        && ps.first().is_some_and(packed_on_device)
        && let Some(be) = crate::gpu::active()
    {
        let _timer = prof::start(Cat::Matmul);
        let max = be.packed_rows_max(n_out, n_in).max(1);
        let mut rest = &mut y[..off[ps.len()] * n_out];
        let mut jobs = Vec::with_capacity(ps.len());
        for (j, p) in ps.iter().enumerate() {
            // (An expert's rows, as many a job as the device takes.)
            let mut r0 = off[j];
            while r0 < off[j + 1] {
                let t = (off[j + 1] - r0).min(max);
                let (yj, tail) = rest.split_at_mut(t * n_out);
                rest = tail;
                jobs.push(crate::gpu::PackedJob {
                    codes: p.codes,
                    scales: p.scales,
                    n_out,
                    n_in,
                    t,
                    x: &x[r0 * n_in..(r0 + t) * n_in],
                    y: yj,
                });
                r0 += t;
            }
        }
        be.matvec_packed_with_activation(&mut jobs, &mut activation)
    } else {
        false
    };
    // The device may decline either before or after running the
    // activation. Each group gets its activation exactly once.
    if let Some(a) = activation {
        a.finish();
    }
    if !done {
        packed_batch(ps, off, n_out, n_in, x, y);
    }
}

/// Split near half the selected rows at an expert boundary. The CPU
/// activates group 0 during group 1's first projection, then group 1
/// during group 0's second projection.
fn packed_groups(w: &[[Packed<'_>; 2]], off: &[usize], io: &mut [f32], a: &mut [f32], clamp: f32, resident: bool) {
    let rows = off[w.len()];
    let (l, f) = (io.len() / rows, a.len() / rows);
    let j = off.partition_point(|&r| r < rows / 2).clamp(1, w.len() - 1);
    let mid = off[j];
    let (i0, i1) = io.split_at_mut(mid * l);
    let (a0, a1) = a.split_at_mut(mid * f);
    let (off0, off1) = (&off[..=j], off[j..].iter().map(|r| r - mid).collect::<Vec<_>>());
    let weights = |which: usize| w.iter().map(|e| e[which]).collect::<Vec<_>>();
    let up = weights(0);
    let down = weights(1);
    packed_products(&up[..j], off0, (f, l), i0, a0, resident, None);
    let left = ExpertActivation { rows: a0, width: f, clamp };
    packed_products(&up[j..], &off1, (f, l), i1, a1, resident, Some(left));
    let right = ExpertActivation { rows: a1, width: f, clamp };
    packed_products(&down[..j], off0, (l, f), a0, i0, resident, Some(right));
    packed_products(&down[j..], &off1, (l, f), a1, i1, resident, None);
}

/// What `OXINFER_MISTRAL5_DEVICE_EXPERTS` says of the routed experts a device may read where
/// the host has them: `0` keeps them on the host; `all` gives the device a GGUF file's in a
/// prompt's long passes too; anything else, or nothing, the device has a release's in steps
/// and long passes and a GGUF file's in the steps and short passes only, its long passes
/// left to the host's grouped GEMM (`steps` says the same). That default is the measured
/// one: Nano `Q4_K_M` on a DGX Spark reads a 4020-token prompt at 116.8 tok/s with the
/// experts' long passes on the device and at 154.7 with them on the host, and decodes at
/// 33.6 to 34.2 tok/s either way against 24.0 to 24.4 with the experts on the host.
#[derive(Clone, Copy, PartialEq, Eq)]
enum DeviceExperts {
    Off,
    Steps,
    All,
}

fn device_experts() -> DeviceExperts {
    static SET: std::sync::OnceLock<DeviceExperts> = std::sync::OnceLock::new();
    *SET.get_or_init(
        || match std::env::var("OXINFER_MISTRAL5_DEVICE_EXPERTS").ok().as_deref().map(str::trim) {
            Some("0") => DeviceExperts::Off,
            Some("all") => DeviceExperts::All,
            _ => DeviceExperts::Steps,
        },
    )
}

/// Whether a release's experts, read in place, are computed by the device
/// ([`packed_products`]): where a step's products go there ([`device_steps`]) and it reads
/// the host's memory, unless `OXINFER_MISTRAL5_DEVICE_EXPERTS=0`.
fn packed_on_device(p: &Packed) -> bool {
    // A lock may have been refused since the last layer, or the
    // previous model unloaded. Check capability again for this pass.
    device_steps()
        && device_experts() != DeviceExperts::Off
        && crate::gpu::active().is_some_and(|b| b.takes_packed_weight(p.codes.len() + p.scales.len()))
}

/// The ggml matrix of a GGUF file's routed expert as a device reads it where the host has
/// it ([`crate::gpu::Backend::matvec_inplace`]): the rows as the file stores them. None for
/// rows interleaved for the CPU's kernels (Q8_0), a matrix with block scales, a streamed
/// one, one with a runtime update.
fn ggml_matrix<'s>(l: &'s Lin) -> Option<&'s crate::ggml::GgufMatrix> {
    if l.fold.is_some() || l.has_lora() || l.is_transient() {
        return None;
    }
    match &l.w {
        crate::model::Weight::Gguf(m) if !m.x4 && m.block_scales.is_none() => Some(m),
        _ => None,
    }
}

/// [`packed_products`] for the routed experts of a GGUF file (`ls[j]` on the rows from
/// `off[j]` to `off[j + 1]`): on the device, read where the host has them with the format's
/// float32 matvec ([`crate::gpu::Backend::matvec_inplace`]), each output one row of a matrix
/// times one input row, computed alone. Where the device declines (a lock refused: it then says so),
/// the host's step kernels, a row at a time.
fn ggml_products(ls: &[&Lin], off: &[usize], n_out: usize, n_in: usize, x: &[f32], y: &mut [f32]) {
    if let Some(be) = crate::gpu::active()
        && let Some(ms) = ls.iter().map(|l| ggml_matrix(l)).collect::<Option<Vec<_>>>()
        && !ms.is_empty()
    {
        let _timer = prof::start(Cat::Matmul);
        let max = be.matvec_rows_max().max(1);
        let mut rest = &mut y[..off[ls.len()] * n_out];
        let mut jobs = Vec::with_capacity(ms.len());
        for (j, m) in ms.iter().enumerate() {
            let mut r0 = off[j];
            while r0 < off[j + 1] {
                let t = (off[j + 1] - r0).min(max);
                let (yj, tail) = rest.split_at_mut(t * n_out);
                rest = tail;
                jobs.push(crate::gpu::InplaceJob {
                    w: m,
                    t,
                    x: &x[r0 * n_in..(r0 + t) * n_in],
                    y: yj,
                });
                r0 += t;
            }
        }
        if be.matvec_inplace(&mut jobs) {
            prof::add_bytes(ms.iter().map(|m| m.data.len()).sum());
            return;
        }
    }
    for (j, l) in ls.iter().enumerate() {
        for ti in off[j]..off[j + 1] {
            crate::model::linear(
                l,
                n_out,
                n_in,
                &x[ti * n_in..(ti + 1) * n_in],
                1,
                &mut y[ti * n_out..(ti + 1) * n_out],
            );
        }
    }
}

impl Moe<'_> {
    fn n_experts(&self) -> usize {
        self.w1.len().max(self.packed.len())
    }
    /// Bytes of one expert's two matrices.
    fn expert_bytes(&self) -> usize {
        match self.packed.first() {
            Some(p) => p[0].bytes() + p[1].bytes(),
            None => self.w1[0].bytes() + self.w2[0].bytes(),
        }
    }
    /// Where each expert's weights are in memory (a part of its block for weight streaming).
    fn expert_ranges(&self) -> Vec<Vec<(usize, usize)>> {
        if !self.packed.is_empty() {
            return self
                .packed
                .iter()
                .map(|p| p[0].mem_ranges().into_iter().chain(p[1].mem_ranges()).collect())
                .collect();
        }
        self.w1
            .iter()
            .zip(&self.w2)
            .map(|(a, b)| a.mem_ranges().into_iter().chain(b.mem_ranges()).collect())
            .collect()
    }
}

/// How the MXFP4 routed experts of a release (`weight` as packed codes beside `weight_scale`)
/// are used. A GGUF file's experts are ggml matrices whatever this says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertsMode {
    /// Read where the file stores them, with float32 activations: in passes of 7 tokens or
    /// fewer on a kernel that decodes a row and multiplies it (`ergo::mxfp4_linear`: a
    /// token's result does not depend on the pass it is in), in a prompt's passes decoded a few
    /// rows at a time inside the grouped GEMM. Nothing is kept: the experts stay mapped,
    /// a model larger than memory is streamed, and the products are the reference's to
    /// float32 rounding.
    InPlace,
    /// Repacked into ggml's MXFP4 blocks in memory at the load (the same values) and run on
    /// the kernels a GGUF model's experts take: int8 activations in passes of 7 tokens or
    /// fewer, a GPU's products in a prompt's. Needs the experts in memory beside the file.
    Repacked,
}

impl ExpertsMode {
    /// `OXINFER_MISTRAL5_EXPERTS=inplace|repack`, else [`ExpertsMode::InPlace`].
    pub fn from_env() -> Self {
        match std::env::var("OXINFER_MISTRAL5_EXPERTS").ok().as_deref() {
            Some("repack") | Some("repacked") => Self::Repacked,
            _ => Self::InPlace,
        }
    }
}

#[allow(clippy::large_enum_variant)]
enum Mixer<'a> {
    Gdp(Gdp<'a>),
    Attn(Attn<'a>),
}

#[allow(clippy::large_enum_variant)]
enum Ffn<'a> {
    None,
    Dense(Mlp<'a>),
    /// The mixture, how the routed experts' input is read (the read weights and its norm).
    Moe(Moe<'a>, Vec<f32>, Vec<f32>),
}

/// The multi-token prediction head (`mtp_*`): one attention + mixture block on a single
/// residual stream. Its input at position `p` is `mtp_linear([norm_e(embedding of token p +
/// 1), norm_h(hidden state of p)])`, the hidden state being the model's final-normed one (or,
/// past the first drafted token, the head's own output); its output, after `mtp_norm`,
/// goes through the model's output matrix and predicts token `p + 2`.
struct MtpHead<'a> {
    proj: Lin<'a>, // [H, 2 H]
    norm_e: Vec<f32>,
    norm_h: Vec<f32>,
    norm: Vec<f32>,
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    /// The routed experts read this norm of the block's input (`shortcut_moe`), else the
    /// feed-forward's input.
    shortcut_norm: Option<Vec<f32>>,
    attn: Attn<'a>,
    moe: Moe<'a>,
    depth: usize,
}

/// The head's state in a session at position `pos`: its attention's cache of the inputs of
/// positions `0..pos - 1` (each needs the next token), and the model's hidden state of the last
/// position, the input of the next.
#[derive(Clone)]
struct MtpState {
    cache: LayerCache,
    last: Vec<f32>,
}

struct Layer<'a> {
    norm: Vec<f32>,
    conn: Conn,
    mixer: Mixer<'a>,
    ffn_norm: Vec<f32>,
    ffn_conn: Option<Conn>,
    ffn: Ffn<'a>,
}

/// The decoding state of one block.
#[derive(Clone)]
enum BlockState {
    /// The last `kernel - 1` inputs of the convolution (`[kernel - 1, channels]`, oldest
    /// first) and each head's `[v_dim, qk_dim]` state.
    Gdp { conv: PageVec<f32>, state: PageVec<f32> },
    /// Keys and values, and beside them the indexer's key of every position.
    Attn(LayerCache),
}

#[derive(Clone)]
pub struct Mistral5Session {
    /// The recurrent blocks as a Metal device reads and writes them (`mistral5_gpu.rs`).
    /// (Before `blocks`: given back before the memory they are over.)
    #[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64"))]
    dev: dev::SessBufs,
    blocks: Vec<BlockState>,
    pub pos: usize,
    /// Runtime interventions ([`crate::intervene`]).
    pub iv: crate::intervene::State,
    /// Checkpoints of earlier positions, lowest first ([`Mistral5Session::checkpoint`]; shared
    /// by the session's copies).
    checkpoints: Vec<std::sync::Arc<Checkpoint>>,
    /// The last pass, when it was a recorded one ([`Mistral5Model::truncate`] goes back
    /// inside it).
    rec: Option<Record>,
    /// The multi-token prediction head's state, when the model has the head.
    mtp: Option<MtpState>,
}

/// What a recorded pass keeps of one recurrent block so that the session can go back inside
/// the pass: a state cannot be cut back, so the state and the convolution inputs before the
/// pass are kept with the pass's inputs of the convolution and of the recurrence, and going
/// back replays the recurrence over the kept tokens (the pass's arithmetic, without reading a
/// weight matrix). At Mistral 5 Nano's size that is one state (0.8 MB) and 0.14 MB a token, per
/// block.
#[derive(Clone, Default)]
struct GdpRecord {
    s0: Vec<f32>,
    conv0: Vec<f32>,
    /// `q | k | v` before the convolution, `[t, channels]`.
    raw: Vec<f32>,
    /// After the convolution and SiLU, `[t, channels]`.
    mixed: Vec<f32>,
    /// The decay and strength projections, `[t, heads]` and `[t, heads * updates]`.
    decay: Vec<f32>,
    beta: Vec<f32>,
}

/// A run of consecutive tokens of one session in a recurrent block's pass: its length, the
/// session's convolution inputs and states, and where a recorded pass keeps what it needs.
struct GdpSeq<'s> {
    n: usize,
    conv: &'s mut [f32],
    state: &'s mut [f32],
    rec: Option<&'s mut GdpRecord>,
}

/// The records of the last pass, which started at `pos`: the recurrent blocks', in block order.
#[derive(Clone)]
struct Record {
    pos: usize,
    gdp: Vec<GdpRecord>,
    /// With a multi-token prediction head: the hidden state its next input took before the
    /// pass, and the pass's hidden states (`[t, dim]`).
    mtp_last: Vec<f32>,
    hidden: Vec<f32>,
}

impl Record {
    /// Adds the record of the pass that followed this one: the two are then one pass to go
    /// back into, from this one's start.
    fn append(&mut self, next: Record) {
        for (a, b) in self.gdp.iter_mut().zip(next.gdp) {
            a.raw.extend(b.raw);
            a.mixed.extend(b.mixed);
            a.decay.extend(b.decay);
            a.beta.extend(b.beta);
        }
        self.hidden.extend(next.hidden);
    }
}

/// What a session cannot rebuild of an earlier position once it has gone further: every
/// recurrent block's convolution inputs and states as they were there. The attention blocks'
/// caches keep every position and are cut back.
struct Checkpoint {
    pos: usize,
    /// The recurrent blocks' `(conv, state)`, in block order.
    gdp: Vec<(Vec<f32>, Vec<f32>)>,
    /// The hidden state of the position before, for the multi-token prediction head (empty
    /// without one).
    mtp_last: Vec<f32>,
}

impl Mistral5Session {
    /// Takes a checkpoint of the current position (none when there is one already or `max` is
    /// 0), keeping at most `max`: past that the lowest one (a shared prefix, say) and the
    /// newest stay, the second lowest goes. Each holds the recurrent blocks' states:
    /// `(kernel - 1) * channels + heads * v_dim * qk_dim` floats per block (32 MB in all for
    /// Mistral 5 Nano, 67 MB for Flash).
    pub fn checkpoint(&mut self, max: usize) {
        let pos = self.pos;
        if max == 0 || pos == 0 || self.has_checkpoint(pos) {
            return;
        }
        let gdp: Vec<(Vec<f32>, Vec<f32>)> = self
            .blocks
            .iter()
            .filter_map(|b| match b {
                BlockState::Gdp { conv, state } => Some((conv.to_vec(), state.to_vec())),
                _ => None,
            })
            .collect();
        if std::env::var_os("OXINFER_DEBUG").is_some() {
            let floats: usize = gdp.iter().map(|m| m.0.len() + m.1.len()).sum();
            eprintln!("[Mistral 5: checkpoint of position {pos}, {:.1} MB]", floats as f64 * 4e-6);
        }
        let at = self.checkpoints.partition_point(|c| c.pos < pos);
        let mtp_last = self.mtp.as_ref().map_or(Vec::new(), |m| m.last.clone());
        self.checkpoints.insert(at, std::sync::Arc::new(Checkpoint { pos, gdp, mtp_last }));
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

    /// Goes back to position `len`, a checkpoint's: the recurrent states are copied back and
    /// the attention caches (with their indexer keys) cut. The logits from there are those of a
    /// session that ran the same tokens up to `len` in the same passes and nothing after, bit
    /// for bit.
    pub fn cut_to(&mut self, len: usize) -> Result<()> {
        if len >= self.pos {
            return Ok(());
        }
        let Some(cp) = self.checkpoints.iter().find(|c| c.pos == len).cloned() else {
            bail!("Mistral 5: no checkpoint of position {len} to go back to (at {})", self.pos);
        };
        let mut from = cp.gdp.iter();
        for st in &mut self.blocks {
            match st {
                BlockState::Gdp { conv, state } => {
                    let (c, s) = from.next().context("Mistral 5: the checkpoint holds other states")?;
                    if c.len() != conv.len() || s.len() != state.len() {
                        bail!("Mistral 5: the checkpoint of position {len} holds other states");
                    }
                    conv.copy_from_slice(c);
                    state.copy_from_slice(s);
                }
                BlockState::Attn(cache) => cache.truncate(len),
            }
        }
        if let Some(ms) = &mut self.mtp {
            ms.cache.truncate(len.saturating_sub(1));
            ms.last = cp.mtp_last.clone();
        }
        self.pos = len;
        self.checkpoints.retain(|c| c.pos <= len);
        self.rec = None;
        Ok(())
    }

    /// Bytes the session's caches, states and checkpoints hold.
    pub fn heap_bytes(&self) -> usize {
        let own: usize = self
            .blocks
            .iter()
            .map(|b| match b {
                BlockState::Gdp { conv, state } => (conv.len() + state.len()) * 4,
                BlockState::Attn(c) => c.heap_bytes(),
            })
            .sum();
        own + self.mtp.as_ref().map_or(0, |m| m.cache.heap_bytes() + m.last.len() * 4)
            + self
                .checkpoints
                .iter()
                .map(|c| c.gdp.iter().map(|g| (g.0.len() + g.1.len()) * 4).sum::<usize>())
                .sum::<usize>()
    }
}

impl crate::snapshot::SessionState for Mistral5Session {
    /// The position, each recurrent block's convolution inputs and state, each attention
    /// block's cache with its indexer keys. Not the checkpoints: a session read back goes on
    /// from where it was written.
    fn write_state<W: std::io::Write>(&self, w: &mut crate::snapshot::SnapWriter<W>) -> Result<()> {
        w.u64s("mi5.pos", &[self.pos as u64, self.blocks.len() as u64])?;
        for (i, b) in self.blocks.iter().enumerate() {
            match b {
                BlockState::Gdp { conv, state } => {
                    w.f32s(&format!("mi5.{i}.conv"), conv)?;
                    w.f32s(&format!("mi5.{i}.state"), state)?;
                }
                BlockState::Attn(c) => {
                    ensure!(c.len == self.pos, "Mistral 5: block {i} holds {} of {} positions", c.len, self.pos);
                    crate::snapshot::write_kv(w, &format!("mi5.{i}"), c)?;
                }
            }
        }
        // (The multi-token prediction head's cache and next input, when the session has it.)
        if let Some(ms) = &self.mtp {
            w.u64s("mi5.mtp", &[ms.cache.len as u64, ms.last.len() as u64])?;
            crate::snapshot::write_kv(w, "mi5.mtp.kv", &ms.cache)?;
            w.f32s("mi5.mtp.last", &ms.last)?;
        }
        Ok(())
    }

    fn read_state(&mut self, r: &mut crate::snapshot::SnapReader) -> Result<()> {
        let h = r.u64s_exact("mi5.pos", 2)?;
        let pos = usize::try_from(h[0]).context("snapshot: position")?;
        if h[1] != self.blocks.len() as u64 {
            bail!("snapshot: the Mistral 5 state does not match the model");
        }
        for (i, b) in self.blocks.iter_mut().enumerate() {
            match b {
                BlockState::Gdp { conv, state } => {
                    r.f32s_into(&format!("mi5.{i}.conv"), conv)?;
                    r.f32s_into(&format!("mi5.{i}.state"), state)?;
                }
                BlockState::Attn(c) => {
                    crate::snapshot::read_kv(r, &format!("mi5.{i}"), c, pos)?;
                    if pos > 0 && c.aux().len() != pos * c.aux_dim.max(1) {
                        bail!("snapshot: block {i} has no indexer keys");
                    }
                }
            }
        }
        // A snapshot written with the head's state, read with or without the head; one
        // written without it cannot serve a session that drafts.
        if r.next_is("mi5.mtp") {
            let m = r.u64s_exact("mi5.mtp", 2)?;
            let (len, last) = (usize::try_from(m[0])?, usize::try_from(m[1])?);
            let (n_kv, hd) = self
                .blocks
                .iter()
                .find_map(|b| match b {
                    BlockState::Attn(c) => Some((c.n_kv, c.hd)),
                    _ => None,
                })
                .context("snapshot: no attention block")?;
            let mut cache = LayerCache::new(n_kv, hd);
            if len + 1 != pos.max(1) {
                bail!("snapshot: the MTP head's cache holds {len} of {pos} positions");
            }
            crate::snapshot::read_kv(r, "mi5.mtp.kv", &mut cache, len)?;
            let last = r.f32s("mi5.mtp.last", last)?;
            if let Some(ms) = &mut self.mtp {
                *ms = MtpState { cache, last };
            }
        } else if self.mtp.is_some() {
            bail!("snapshot: written without the MTP head's state");
        }
        self.pos = pos;
        self.checkpoints.clear();
        self.rec = None;
        Ok(())
    }

    fn truncatable(&self) -> bool {
        false
    }
}

pub struct Mistral5Model<'a> {
    mtp: Option<MtpHead<'a>>,
    pub cfg: Mistral5Config,
    pub quant: Quant,
    embed: Table<'a>,
    lm_head: Lin<'a>,
    final_read: Vec<f32>,
    final_norm: Vec<f32>,
    layers: Vec<Layer<'a>>,
    /// Weight streaming: unit `l` is block `l`, the last one the LM head.
    stream: Option<crate::stream::StreamHook>,
    /// Whether the files fit the memory there was at the load: a device that reads a
    /// release's experts where the host has them locks their pages
    /// ([`crate::gpu::Backend::matvec_packed`]), which a checkpoint larger than memory must
    /// not ask for (its pages have to come and go).
    fits_memory: bool,
    /// How a release's MXFP4 experts are used.
    experts: ExpertsMode,
    /// How a release's FP8-scaled matrices are used.
    trunk: TrunkMode,
    /// The steps on a Metal device (`mistral5_gpu.rs`), built at the first one.
    #[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64"))]
    dev: dev::Steps,
    /// The thread that locks the experts' memory for a device ahead of their use
    /// ([`Mistral5Model::prelock`]; None inside: there is none).
    prelock: std::sync::OnceLock<Option<Prelock>>,
    /// [`Mistral5Model::pass_shapes`], once.
    shapes: std::sync::OnceLock<Vec<(usize, usize)>>,
}

/// Whether a checkpoint of `bytes` is streamed from storage by default, and where a release
/// (`native`: Mistral's own files, whose experts a device can read in place) over the general
/// rule's 60% of memory is kept whole all the same, why (a line for the load to print): on
/// Metal, see `mistral5_gpu.rs`.
pub fn too_big(bytes: u64, native: bool) -> (bool, Option<String>) {
    let big = crate::mistral4::too_big(bytes);
    #[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64"))]
    if big
        && native
        && let Some(why) = dev::kept_whole(bytes)
    {
        return (false, Some(why));
    }
    let _ = native;
    (big, None)
}

/// See [`Mistral5Model::prelock`].
struct Prelock {
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

/// Stop locking ahead if other loads take the room we had when the thread started.
/// A request can still lock the experts it actually uses, under the device's own limit.
fn prelock_ranges(
    ranges: &[(usize, usize)],
    mut remaining: u64,
    mut room: impl FnMut() -> Option<u64>,
    mut lock: impl FnMut(&[(usize, usize)]) -> bool,
) {
    for part in ranges.chunks(64) {
        if room().is_none_or(|h| h / 2 < remaining) || !lock(part) {
            break;
        }
        remaining -= part.iter().map(|r| r.1 as u64).sum::<u64>();
    }
}

/// The experts' pages a device locked to read them in place are unlocked and forgotten with
/// the model: its files are unmapped after it, and another mapping may come at their
/// address, whose pages the device would then read without a lock (an idle model unloaded
/// and loaded again).
impl Drop for Mistral5Model<'_> {
    fn drop(&mut self) {
        if let Some(Some(mut p)) = self.prelock.take() {
            p.stop.store(true, std::sync::atomic::Ordering::Relaxed);
            if let Some(t) = p.thread.take() {
                let _ = t.join();
            }
        }
        if let Some(be) = crate::gpu::installed()
            && be.locked_inplace() > 0
        {
            be.unlock_inplace(&self.expert_mem());
        }
    }
}

/// Weight streaming for a checkpoint that does not fit in memory (as Mistral Large 4).
pub fn default_stream() -> crate::stream::StreamOptions {
    crate::mistral4::default_stream()
}

struct Loader<'a, 'c> {
    files: &'a ModelFiles,
    cfg: &'c Mistral5Config,
    quant: Quant,
    experts: ExpertsMode,
    trunk: TrunkMode,
}

/// How the bf16 matrices of a release that come with FP8 block scales (`qscale_weight`: the
/// attention blocks' projections and their indexers' queries, the dense feed-forwards, the
/// shared experts, the head's input projection; 2.4 GB of the 9.4 GB a token of Mistral 5
/// Nano reads) are used. They do not hold FP8 values: one value in sixteen is an E4M3 value
/// times its block's scale, which is chance for bf16 (`mistral5_check --fp8-grid`). Mistral's
/// serving code rounds them to FP8 at its load; here they are used as stored unless asked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrunkMode {
    /// As stored, in bf16.
    Stored,
    /// Rounded to FP8 at the load as Mistral's serving code does, and held as FP8 in memory
    /// (a byte a weight and an exponent byte per 32): half the bytes of those matrices.
    Fp8,
    /// The same values held as bf16, on the bf16 kernels: what the rounding alone changes.
    Fp8AsBf16,
}

impl TrunkMode {
    /// `OXINFER_MISTRAL5_TRUNK=stored|fp8|fp8-bf16`, else [`TrunkMode::Stored`].
    pub fn from_env() -> Self {
        match std::env::var("OXINFER_MISTRAL5_TRUNK").ok().as_deref() {
            Some("fp8") => Self::Fp8,
            Some("fp8-bf16") => Self::Fp8AsBf16,
            _ => Self::Stored,
        }
    }
}

/// `f(row, values)` over the rows of `v` (`n` values each), on the pool.
fn par_rows<T: Send>(v: &mut [T], n: usize, f: &(dyn Fn(usize, &mut [T]) + Sync)) {
    struct Ptr<T>(*mut T);
    // SAFETY: tasks take disjoint rows.
    unsafe impl<T> Sync for Ptr<T> {}
    let (p, rows) = (Ptr(v.as_mut_ptr()), v.len() / n.max(1));
    crate::pool::run(rows, &|r| {
        let p = &p;
        // SAFETY: row `r` is this task's alone.
        f(r, unsafe { std::slice::from_raw_parts_mut(p.0.add(r * n), n) });
    });
}

/// The FP8 E4M3 byte nearest to `x` (ties to the even mantissa), `x` clamped to the format's
/// range of 448 first: what a cast to `float8_e4m3fn` gives after the clamp.
pub(crate) fn e4m3_from_f32(x: f32) -> u8 {
    let sign = if x.is_sign_negative() { 0x80u8 } else { 0 };
    let a = x.abs().min(448.0);
    if a.is_nan() {
        return 0x7F;
    }
    if a < 1.0 / 64.0 {
        // Below the smallest normal value: multiples of 2^-9; eight of them is 2^-6.
        let m = (a * 512.0).round_ties_even() as u8;
        return sign | m;
    }
    let bits = a.to_bits();
    let (mut e, mut m) = ((bits >> 23) as i32 - 127 + 7, (bits >> 20) & 7);
    let rest = bits & 0x000F_FFFF;
    if rest > 0x0008_0000 || (rest == 0x0008_0000 && m & 1 == 1) {
        m += 1;
        if m == 8 {
            (m, e) = (0, e + 1);
        }
    }
    sign | ((e as u8) << 3) | m as u8
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

impl<'a> Loader<'a, '_> {
    fn getf(&self, full: &str, n: usize) -> Result<Vec<f32>> {
        let info = self.files.info(full).with_context(|| format!("missing tensor {full}"))?;
        if info.shape.iter().product::<usize>() != n {
            bail!("tensor {full} has shape {:?}, expected {n} values", info.shape);
        }
        self.files.f32(full)
    }

    fn lin(&self, full: &str, n_out: usize, n_in: usize) -> Result<Lin<'a>> {
        if self.trunk != TrunkMode::Stored
            && self.quant == Quant::Bf16
            && let Some(l) = self.lin_fp8(full, n_out, n_in)?
        {
            return Ok(l);
        }
        load_lin(self.files, full, n_out, n_in, self.quant)
    }

    /// A bf16 matrix of a release that has a `qscale_weight` (a power of two per row and 32
    /// inputs), rounded to FP8 as Mistral's serving code rounds it at its load
    /// (`quantize_weight_to_mxfp8`: the weight over its block's scale, clamped to E4M3's range
    /// and rounded to the nearest E4M3 value) and held as [`TrunkMode`] says. None for a
    /// matrix without scales (the recurrent blocks', the latent projections', the output
    /// matrix: served as bf16 there too) or one that is not stored as bf16.
    fn lin_fp8(&self, full: &str, n_out: usize, n_in: usize) -> Result<Option<Lin<'a>>> {
        let Some(sn) = full.strip_suffix(".weight").map(|b| format!("{b}.qscale_weight")) else {
            return Ok(None);
        };
        let (Some(wi), Some(si)) = (self.files.info(full), self.files.info(&sn)) else {
            return Ok(None);
        };
        if wi.dtype != "BF16" || si.dtype != "F32" || !n_in.is_multiple_of(32) {
            return Ok(None);
        }
        ensure!(
            wi.shape == [n_out, n_in] && si.shape == [n_out, n_in / 32],
            "{full}: shape {:?} with FP8 scales {:?}, expected [{n_out}, {n_in}]",
            wi.shape,
            si.shape
        );
        let (w, sc) = (self.files.bf16(full)?, self.files.f32(&sn)?);
        ensure!(
            sc.iter().all(|s| *s > 0.0 && s.to_bits() & 0x007F_FFFF == 0 && s.is_normal()),
            "{sn}: FP8 block scales that are not powers of two"
        );
        self.files.note_use(full, true, false);
        self.files.note_use(&sn, true, false);
        let mut codes = PageVec::<u8>::zeroed(n_out * n_in);
        par_rows(&mut codes, n_in, &|r, row| {
            for (b, blk) in row.chunks_mut(32).enumerate() {
                let s = sc[r * (n_in / 32) + b];
                for (o, &u) in blk.iter_mut().zip(&w[r * n_in + 32 * b..]) {
                    *o = e4m3_from_f32(f32::from_bits((u as u32) << 16) / s);
                }
            }
        });
        if self.trunk == TrunkMode::Fp8AsBf16 {
            let mut v = PageVec::<u16>::zeroed(n_out * n_in);
            let codes = &codes;
            par_rows(&mut v, n_in, &|r, row| {
                for (i, o) in row.iter_mut().enumerate() {
                    let x = crate::ggml::e4m3_to_f32(codes[r * n_in + i]) * sc[r * (n_in / 32) + i / 32];
                    *o = half::bf16::from_f32(x).to_bits();
                }
            });
            return Ok(Some(Lin::bf16_owned(v)));
        }
        let mut e8 = PageVec::<u8>::zeroed(sc.len());
        for (o, s) in e8.iter_mut().zip(&sc) {
            *o = (s.to_bits() >> 23) as u8;
        }
        Ok(Some(Lin::gguf(crate::ggml::GgufMatrix::fp8_e8m0(
            codes.into(),
            e8.into(),
            n_out,
            n_in,
            (1, 32),
        )?)))
    }

    /// A small matrix whose outputs are gates (decay and update strengths, the indexer's head
    /// weights): kept at the stored precision whatever the model's.
    fn lin_exact(&self, full: &str, n_out: usize, n_in: usize) -> Result<Lin<'a>> {
        load_lin(self.files, full, n_out, n_in, Quant::Bf16)
    }

    /// Stream weights: Mistral's logits through `f`, or a GGUF file's values (`alt`) as stored.
    fn stream(&self, logit: &str, alt: &str, f: impl Fn(f32) -> f32) -> Result<Vec<f32>> {
        let ns = self.cfg.streams;
        if self.files.has(logit) {
            return Ok(self.getf(logit, ns)?.into_iter().map(f).collect());
        }
        self.getf(alt, ns)
    }

    fn read_weights(&self, p: &str) -> Result<Vec<f32>> {
        self.stream(&format!("{p}read_logit"), &format!("{p}read"), sigmoid)
    }

    fn conn(&self, p: &str) -> Result<Conn> {
        let ns = self.cfg.streams;
        let mf = self.cfg.max_forget;
        let keep = if self.files.has(&format!("{p}writer.mix")) {
            // The GGUF mixing matrix: each stream keeps its own residual.
            let m = self.getf(&format!("{p}writer.mix"), ns * ns)?;
            if (0..ns * ns).any(|i| i / ns != i % ns && m[i] != 0.0) {
                bail!("{p}writer.mix: streams that mix into one another are not supported");
            }
            (0..ns).map(|s| m[s * ns + s]).collect()
        } else {
            self.getf(&format!("{p}writer.discount.retention_logit"), ns)?
                .into_iter()
                .map(|x| 1.0 - mf * sigmoid(-x))
                .collect()
        };
        Ok(Conn {
            read: self.read_weights(&format!("{p}reader."))?,
            keep,
            write: self.stream(&format!("{p}writer.write_logit"), &format!("{p}writer.write"), |x| 2.0 * sigmoid(x))?,
        })
    }

    fn mlp(&self, p: &str, inter: usize) -> Result<Mlp<'a>> {
        let h = self.cfg.dim;
        Ok(Mlp {
            w1: self.lin(&format!("{p}w1.weight"), inter, h)?,
            w2: self.lin(&format!("{p}w2.weight"), h, inter)?,
            inter,
        })
    }

    fn gdp(&self, p: &str) -> Result<Gdp<'a>> {
        let (h, g) = (self.cfg.dim, &self.cfg.gdp);
        let (nh, r, dk, dv, kn) = (g.heads, g.householder, g.qk_dim, g.v_dim, g.kernel);
        let ch = g.channels();
        // `[channels, kernel]` as `[kernel][channels]`.
        let rows = if self.files.has(&format!("{p}conv1d.weight")) {
            self.getf(&format!("{p}conv1d.weight"), ch * kn)?
        } else {
            let mut rows = self.getf(&format!("{p}q_conv1d.weight"), nh * dk * kn)?;
            rows.extend(self.getf(&format!("{p}k_conv1d.weight"), nh * r * dk * kn)?);
            rows.extend(self.getf(&format!("{p}v_conv1d.weight"), nh * r * dv * kn)?);
            rows
        };
        let mut conv_w = vec![0f32; ch * kn];
        for (c, row) in rows.chunks(kn).enumerate() {
            for (j, &x) in row.iter().enumerate() {
                conv_w[j * ch + c] = x;
            }
        }
        let a = if self.files.has(&format!("{p}decay.a")) {
            self.getf(&format!("{p}decay.a"), nh)?
        } else {
            self.getf(&format!("{p}decay.A_log"), nh)?.iter().map(|a| -a.exp()).collect()
        };
        Ok(Gdp {
            q: self.lin(&format!("{p}wq.weight"), nh * dk, h)?,
            k: self.lin(&format!("{p}wk.weight"), nh * r * dk, h)?,
            v: self.lin(&format!("{p}wv.weight"), nh * r * dv, h)?,
            gate: self.lin(&format!("{p}wo_gate.weight"), nh * dv, h)?,
            decay: self.lin_exact(&format!("{p}w_decay.weight"), nh, h)?,
            beta: self.lin_exact(&format!("{p}w_beta.weight"), nh * r, h)?,
            conv_w,
            a,
            dt_bias: self.getf(&format!("{p}decay.dt_bias"), nh)?,
            norm: self.getf(&format!("{p}o_norm.weight"), nh * dv)?,
            out: self.lin(&format!("{p}wo.weight"), h, nh * dv)?,
        })
    }

    fn indexer(&self, p: &str, ic: &IndexerConfig) -> Result<Indexer<'a>> {
        let h = self.cfg.dim;
        Ok(Indexer {
            q_norm_w: self.getf(&format!("{p}q_input_norm.weight"), h)?,
            q_norm_b: self.getf(&format!("{p}q_input_norm.bias"), h)?,
            q: self.lin(&format!("{p}wq_b.weight"), ic.heads * ic.dim, h)?,
            k: self.lin(&format!("{p}wk.weight"), ic.dim, h)?,
            k_norm_w: self.getf(&format!("{p}k_norm.weight"), ic.dim)?,
            k_norm_b: self.getf(&format!("{p}k_norm.bias"), ic.dim)?,
            w: self.lin_exact(&format!("{p}weights_proj.weight"), ic.heads, h)?,
            cfg: ic.clone(),
        })
    }

    fn attn(&self, p: &str, ic: &IndexerConfig) -> Result<Attn<'a>> {
        let c = self.cfg;
        let (h, q, kv) = (c.dim, c.n_heads * c.head_dim, c.n_kv_heads * c.head_dim);
        Ok(Attn {
            q: self.lin(&format!("{p}wq.weight"), q, h)?,
            k: self.lin(&format!("{p}wk.weight"), kv, h)?,
            v: self.lin(&format!("{p}wv.weight"), kv, h)?,
            o: self.lin(&format!("{p}wo.weight"), h, q)?,
            indexer: self.indexer(&format!("{p}indexer."), ic)?,
        })
    }

    fn moe(&self, p: &str) -> Result<Moe<'a>> {
        let (h, m) = (self.cfg.dim, &self.cfg.moe);
        let (ne, f, l) = (m.experts, m.hidden, m.latent);
        // A release's MXFP4 experts where they are stored (see [`ExpertsMode`]).
        let first = format!("{p}experts.0.w1.weight");
        let packed = if self.experts == ExpertsMode::InPlace && crate::model::is_mxfp4(self.files, &first) {
            let one = |e: usize, w: &str, n_out: usize, n_in: usize| -> Result<Packed<'a>> {
                let (pn, sn) = (
                    format!("{p}experts.{e}.{w}.weight_packed"),
                    format!("{p}experts.{e}.{w}.weight_scale"),
                );
                let shapes = (
                    self.files.info(&pn).map(|i| i.shape.clone()),
                    self.files.info(&sn).map(|i| i.shape.clone()),
                );
                ensure!(
                    n_in.is_multiple_of(32) && shapes == (Some(vec![n_out, n_in / 2]), Some(vec![n_out, n_in / 32])),
                    "{pn}: MXFP4 shapes {shapes:?} for [{n_out}, {n_in}]"
                );
                let (codes, scales) = (self.files.bytes(&pn)?, self.files.bytes(&sn)?);
                self.files.note_use(&pn, true, false);
                self.files.note_use(&sn, true, false);
                Ok(Packed { codes, scales })
            };
            (0..ne)
                .map(|e| Ok([one(e, "w1", f, l)?, one(e, "w2", l, f)?]))
                .collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        let experts = |w: &str, n_out: usize, n_in: usize| -> Result<Vec<Lin<'a>>> {
            if !packed.is_empty() {
                return Ok(Vec::new());
            }
            let stacked = format!("{p}experts.{w}");
            if ["", ".q8", ".q4"].iter().any(|s| self.files.has(&format!("{stacked}{s}"))) {
                return load_lin_experts(self.files, &stacked, ne, n_out, n_in, self.quant);
            }
            // (One tensor an expert, on the pool: with `ExpertsMode::Repacked` a release's are
            // repacked as they load, 50 GB of Nano's.)
            let slots: Vec<std::sync::Mutex<Option<Result<Lin<'a>>>>> = (0..ne).map(|_| std::sync::Mutex::new(None)).collect();
            crate::pool::run(ne, &|e| {
                *slots[e].lock().unwrap() = Some(self.lin(&format!("{p}experts.{e}.{w}.weight"), n_out, n_in));
            });
            slots
                .into_iter()
                .map(|s| s.into_inner().unwrap().expect("every expert was loaded"))
                .collect()
        };
        let spans = self
            .files
            .mappings()
            .and_then(|maps| {
                let mut parts = vec![(usize::MAX, 0usize); maps.len()];
                for (a, n) in packed.iter().flatten().flat_map(|p| p.mem_ranges()) {
                    let at = maps.iter().position(|m| {
                        let base = m.bytes.as_ptr() as usize;
                        base <= a && a + n <= base + m.bytes.len()
                    })?;
                    parts[at] = (parts[at].0.min(a), parts[at].1.max(a + n));
                }
                Some(parts.into_iter().filter(|p| p.0 < p.1).map(|(lo, hi)| (lo, hi - lo)).collect())
            })
            .unwrap_or_default();
        let bn = format!("{p}router_biases");
        Ok(Moe {
            router: self.getf(&format!("{p}gate.weight"), ne * h)?,
            bias: if self.files.has(&bn) { self.getf(&bn, ne)? } else { vec![0.0; ne] },
            down: self.lin(&format!("{p}routed_expert_down_proj.weight"), l, h)?,
            up: self.lin(&format!("{p}routed_expert_up_proj.weight"), h, l)?,
            norm: self.getf(&format!("{p}routed_expert_norm.weight"), l)?,
            w1: experts("w1", f, l)?,
            w2: experts("w2", l, f)?,
            packed,
            spans,
            shared: self.mlp(&format!("{p}shared_experts."), f)?,
        })
    }

    /// The multi-token prediction head (`mtp_*`).
    fn mtp(&self) -> Result<MtpHead<'a>> {
        let h = self.cfg.dim;
        let p = "mtp_layers.0.";
        let mc = self.cfg.mtp.as_ref();
        let ic = mc.map_or(&self.cfg.indexer, |m| &m.indexer);
        if !self.files.has(&format!("{p}gate.weight")) {
            bail!("an MTP head without a mixture of experts is not supported");
        }
        let sn = format!("{p}shortcut_moe_pre_norm.weight");
        Ok(MtpHead {
            proj: self.lin("mtp_linear.weight", h, 2 * h)?,
            norm_e: self.getf("mtp_norm_e.weight", h)?,
            norm_h: self.getf("mtp_norm_h.weight", h)?,
            norm: self.getf("mtp_norm.weight", h)?,
            attn_norm: self.getf(&format!("{p}attention_norm.weight"), h)?,
            ffn_norm: self.getf(&format!("{p}ffn_norm.weight"), h)?,
            shortcut_norm: if self.files.has(&sn) { Some(self.getf(&sn, h)?) } else { None },
            attn: self.attn(&format!("{p}attention."), ic)?,
            moe: self.moe(p)?,
            depth: mc.map_or(3, |m| m.depth).max(1),
        })
    }

    fn layer(&self, b: &Block) -> Result<Layer<'a>> {
        let h = self.cfg.dim;
        let lp = format!("layers.{}.", b.layer);
        let mixer = match b.mixer {
            MixerKind::Gdp => Mixer::Gdp(self.gdp(&format!("{lp}attention."))?),
            MixerKind::Attention => Mixer::Attn(self.attn(&format!("{lp}attention."), &self.cfg.indexer)?),
        };
        let fp = format!("layers.{}.", b.ffn_layer);
        let ffn = match b.ffn {
            FfnKind::None => Ffn::None,
            FfnKind::Dense => Ffn::Dense(self.mlp(&format!("{fp}ffn.ffn."), self.cfg.hidden_dim)?),
            FfnKind::Moe => Ffn::Moe(
                self.moe(&fp)?,
                self.read_weights(&format!("{fp}shortcut_moe_reader."))?,
                self.getf(&format!("{fp}shortcut_moe_pre_norm.weight"), h)?,
            ),
        };
        let has_ffn = b.ffn != FfnKind::None;
        Ok(Layer {
            norm: self.getf(&format!("{lp}attention_norm.weight"), h)?,
            conn: self.conn(&format!("{lp}attention_connection."))?,
            mixer,
            ffn_norm: if has_ffn {
                self.getf(&format!("{fp}ffn_norm.weight"), h)?
            } else {
                Vec::new()
            },
            ffn_conn: if has_ffn {
                Some(self.conn(&format!("{fp}ffn_connection."))?)
            } else {
                None
            },
            ffn,
        })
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

#[derive(Clone, Copy)]
struct SendSel<T>(*mut Vec<T>);
// SAFETY: workers only write the distinct slots assigned by the caller.
unsafe impl<T: Send> Send for SendSel<T> {}
unsafe impl<T: Send> Sync for SendSel<T> {}
impl<T> SendSel<T> {
    #[inline(always)]
    fn get(self) -> *mut Vec<T> {
        self.0
    }
}

/// Four-tap Q, K and V convolutions. Spread short passes across channels
/// so a one-token step also computes the exponentials in parallel.
fn gdp_conv4(mixed: &mut [f32], history: &[f32], projections: [&[f32]; 3], widths: [usize; 3], weights: &[f32]) {
    const PARTS: usize = 16;
    let [nq, nk, nv] = widths;
    let ch = nq + nk + nv;
    // Keep each task within one token, breaking large rows into tiles
    // if there are too few tokens to occupy the pool.
    let parts = if ch >= 8192 && ch.is_multiple_of(PARTS) && mixed.len() / ch <= crate::pool::threads() / 2 {
        PARTS
    } else {
        1
    };
    let size = ch / parts;
    for_chunks(mixed, size, mixed.len() > size, |i, row| {
        let ti = i / parts;
        let start = i % parts * size;
        let mut project = |offset: usize, width: usize, src: &[f32]| {
            let lo = start.max(offset);
            let hi = (start + size).min(offset + width);
            if hi <= lo {
                return;
            }
            let n = hi - lo;
            let dst = &mut row[lo - start..hi - start];
            // Older inputs are concatenated Q | K | V rows. Current
            // inputs live in separate projection arrays.
            let [a, b, c, d] = [0, 1, 2, 3].map(|j| {
                if ti + j < 3 {
                    &history[(ti + j) * ch + lo..][..n]
                } else {
                    &src[(ti + j - 3) * width + lo - offset..][..n]
                }
            });
            let [p, q, r, s] = [0, 1, 2, 3].map(|j| &weights[j * ch + lo..][..n]);
            for i in 0..n {
                dst[i] = silu(0.0 + p[i] * a[i] + q[i] * b[i] + r[i] * c[i] + s[i] * d[i]);
            }
        };
        project(0, nq, projections[0]);
        project(nq, nk, projections[1]);
        project(nq + nk, nv, projections[2]);
    });
}

/// `(clamp tanh(relu(x) / clamp))^2` in place: the squared ReLU of a pre-activation clamped
/// smoothly at `clamp`.
fn act(x: &mut [f32], clamp: f32) {
    let inv = 1.0 / clamp;
    if !clamp.is_finite() || !inv.is_finite() {
        for v in x {
            let r = clamp * (v.max(0.0) * inv).tanh();
            *v = r * r;
        }
        return;
    }
    // Only positive values need tanh. Collect their offsets in small
    // groups so mixed signs do not put an unpredictable branch before
    // every call. Keep the same operations on every positive value.
    let mut indices = [0u8; 256];
    for group in x.chunks_mut(indices.len()) {
        let mut n = 0;
        for (i, v) in group.iter_mut().enumerate() {
            indices[n] = i as u8;
            let positive = *v > 0.0;
            *v = if positive { *v } else { 0.0 };
            n += positive as usize;
        }
        for &i in &indices[..n] {
            let v = &mut group[i as usize];
            let r = clamp * (*v * inv).tanh();
            *v = r * r;
        }
    }
}

/// `log(1 + exp(x))`, linear above 20 (as PyTorch's `softplus`).
#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

/// One token's routes: the `k` experts with the largest `sigmoid(logit) + bias` (or `logit +
/// bias` with `on_logits`), ties to the lower index, weighted by their sigmoid scores
/// renormalized over the `k`, times `scale`.
fn route(logits: &[f32], bias: &[f32], k: usize, scale: f32, on_logits: bool) -> Vec<(usize, f32)> {
    if !on_logits {
        return crate::moe::route_sigmoid(logits, bias, k, scale);
    }
    let idx = crate::moe::top_experts(logits.iter().zip(&bias[..logits.len()]).map(|(l, b)| l + b), k);
    let s: Vec<f32> = idx.iter().map(|&i| sigmoid(logits[i])).collect();
    let sum: f32 = s.iter().sum();
    idx.into_iter().zip(s).map(|(i, s)| (i, s / sum * scale)).collect()
}

/// Dense and sparse prompt attention over a host KV cache. The
/// CUDA kernel checks the first and last heads against the CPU at every call.
fn device_attention(
    q: &[f32],
    cache: &LayerCache,
    nh: usize,
    t: usize,
    start: usize,
    sel: Option<&[Option<Vec<u32>>]>,
    out: &mut [f32],
) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if t < 8 || !cache.is_f32() || !*ON.get_or_init(|| std::env::var("OXINFER_MISTRAL5_DEVICE_ATTN").map_or(true, |v| v.trim() != "0")) {
        return false;
    }
    let Some(be) = crate::gpu::active() else {
        return false;
    };
    // A short dense pass uses the step order. Only the selected
    // suffix can use the same kernel as a long prompt.
    if t < 32 && (sel.is_none() || !be.short_mistral5_prompts()) {
        return false;
    }
    let _timer = prof::start(Cat::Attention);
    let (k, v) = cache.data();
    be.mistral5_attention(&mut crate::gpu::AttnJob {
        q,
        k,
        v,
        start,
        t,
        nh,
        nkv: cache.n_kv,
        hd: cache.hd,
        sel,
        out,
    })
}

/// The positions an indexer chooses for each of its rows: row `r` (queries `q[r]`, `[heads,
/// d]`, and head weights `w[r]`) scores the first `counts[r]` positions' keys (`keys`, `d`
/// floats a position) as the sum over its heads of `w * relu(q . key)`, and takes the `topk`
/// highest ([`top_positions`]).
///
/// A score is the same sum whatever the order of the loops around it, so they are ordered
/// for the memory the keys take (half a kilobyte a position: 33 MB at 65,536 positions, half
/// a gigabyte at a million): a block of keys that fits a core's cache is scored by every
/// head of several rows before the next is read, and the few rows of a step, a drafting
/// round or what is left of a prompt split their positions over the cores instead of their
/// rows. Reading the keys once per head and row, on one core for a step, was what a long
/// context cost: on Nano at 65,536 tokens a step took 93 to 123 ms where it takes 53 with a
/// short prompt (docs/mistral-5.md has the figures after this).
fn index_select(q: &[f32], w: &[f32], keys: &[f32], d: usize, ni: usize, counts: &[usize], topk: usize) -> Vec<Vec<u32>> {
    match index_select_device(q, w, keys, d, ni, counts, topk) {
        Some(sel) => sel,
        None => index_select_host(q, w, keys, d, ni, counts, topk),
    }
}

/// Fewest products of two numbers (positions times heads times the keys' width, over the
/// rows of a call) for [`index_select`] to ask the device for the scores: below it the
/// host's cores are done before a submission is.
const DEVICE_INDEX_MIN: usize = 1 << 22;

/// GB10 can score short prompt tails and verification groups too.
/// Keep single steps on the host by default. A value of 1 for
/// `OXINFER_MISTRAL5_DEVICE_INDEX` also tries those, 0 skips all.
fn device_index_requested(be: &dyn crate::gpu::Backend, n: usize, work: usize) -> bool {
    static SET: std::sync::OnceLock<(Option<usize>, usize)> = std::sync::OnceLock::new();
    let &(rows, min) = SET.get_or_init(|| {
        let rows = match std::env::var("OXINFER_MISTRAL5_DEVICE_INDEX").as_deref().map(str::trim) {
            Ok("0") => Some(usize::MAX),
            Ok("1") => Some(1),
            _ => None,
        };
        let min = std::env::var("OXINFER_MISTRAL5_DEVICE_INDEX_MIN")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(DEVICE_INDEX_MIN);
        (rows, min)
    });
    let rows = rows.unwrap_or_else(|| if be.short_mistral5_prompts() { 2 } else { 32 });
    n >= rows && work >= min
}

/// Check a device launch against the CPU in the first and last nonempty
/// rows. The backend validates dimensions and a positive maximum count.
#[cfg(all(
    feature = "gpu",
    not(target_arch = "wasm32"),
    any(not(any(target_os = "macos", target_os = "ios")), target_arch = "aarch64")
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn index_scores_match(
    q: &[f32],
    w: &[f32],
    keys: &[f32],
    d: usize,
    ni: usize,
    counts: &[usize],
    stride: usize,
    out: &[f32],
) -> bool {
    // The host's own sums at a few places of the first and the last row.
    let host = |r: usize, p: usize| -> f32 {
        let mut o = 0f32;
        for h in 0..ni {
            let qh = &q[(r * ni + h) * d..(r * ni + h + 1) * d];
            o += w[r * ni + h] * crate::kernels::dot(qh, &keys[p * d..(p + 1) * d]).max(0.0);
        }
        o
    };
    // A positive maximum above guarantees at least one nonempty row.
    let first = counts.iter().position(|&c| c > 0).unwrap();
    let last = counts.iter().rposition(|&c| c > 0).unwrap();
    for r in [first, last] {
        let c = counts[r];
        for p in [0, c / 3, c / 2 + 1, c - 1] {
            let p = p.min(c - 1);
            if host(r, p).to_bits() != out[r * stride + p].to_bits() {
                return false;
            }
        }
    }
    true
}

/// The completed scores of one indexer group. Its host selection
/// can run while the device scores a separate group.
pub struct IndexSelection<'a> {
    scores: &'a [f32],
    counts: &'a [usize],
    stride: usize,
    topk: usize,
    out: &'a mut [Vec<u32>],
}

impl IndexSelection<'_> {
    /// Pick the highest scoring positions of each row in host order.
    pub fn finish(self) {
        assert_eq!(self.out.len(), self.counts.len());
        let sp = SendSel(self.out.as_mut_ptr());
        crate::pool::run(self.counts.len(), &|j| {
            let start = j * self.stride;
            let chosen = top_positions(&self.scores[start..start + self.counts[j]], self.topk);
            // SAFETY: each task writes the slot of its own row.
            unsafe { *sp.get().add(j) = chosen };
        });
    }
}

/// [`index_select`] with the scores computed by the device where it gives the host's bits
/// ([`crate::gpu::Backend::index_scores`]: a CUDA or Metal device that reads the keys where the
/// session has them), the rows a group at a time (32 MB of scores at most) and each row's
/// highest positions then taken by the host's cores. None where the device does not take
/// them or the call is too small for it ([`device_index_requested`]).
///
/// The scores are the same bits, so the positions are the same: nothing of a reply depends
/// on which of the two scored.
fn index_select_device(q: &[f32], w: &[f32], keys: &[f32], d: usize, ni: usize, counts: &[usize], topk: usize) -> Option<Vec<Vec<u32>>> {
    let n = counts.len();
    let work = counts.iter().sum::<usize>().saturating_mul(ni * d);
    let be = crate::gpu::active()?;
    if !device_index_requested(be, n, work) {
        return None;
    }
    // Other devices should not allocate a 32 MiB score buffer only
    // to discard it when the first group is declined.
    if !be.takes_index_scores() {
        return None;
    }
    index_select_groups(be, q, w, keys, d, ni, counts, topk)
}

/// Score rows in groups and overlap host selection with the next
/// group when the queries need more than one score buffer.
#[allow(clippy::too_many_arguments)]
pub(crate) fn index_select_groups(
    be: &dyn crate::gpu::Backend,
    q: &[f32],
    w: &[f32],
    keys: &[f32],
    d: usize,
    ni: usize,
    counts: &[usize],
    topk: usize,
) -> Option<Vec<Vec<u32>>> {
    let mut score = be.index_scorer(keys, d, ni)?;
    let n = counts.len();
    let mut sel: Vec<Vec<u32>> = vec![Vec::new(); n];
    // Each group can be a little wider than the previous one. Size
    // once for the largest score buffer, so growing a group never
    // reallocates or copies scores that have already been selected.
    let max = counts.iter().copied().max()?;
    // For a long context alternate two score buffers. The CPU can
    // pick positions from the previous one during the next launch.
    // Both together still use at most 32 MiB for the supported contexts.
    let total = n.saturating_mul(max);
    let capacity = total.min(4 << 20).max(max);
    let mut a = Scratch::new(capacity);
    let mut b = Scratch::new(if total > capacity { capacity } else { 0 });
    let (mut first, mut r0, mut prev_stride) = (0, 0, 0);
    while r0 < n {
        // Counts ascend in a prompt, but a batch can be in any order.
        let mut r1 = r0 + 1;
        let mut st = counts[r0];
        while r1 < n && (r1 + 1 - r0) * st.max(counts[r1]) <= capacity {
            st = st.max(counts[r1]);
            r1 += 1;
        }
        let previous = (r0 > first).then(|| IndexSelection {
            scores: &b,
            counts: &counts[first..r0],
            stride: prev_stride,
            topk,
            out: &mut sel[first..r0],
        });
        if !score(
            &q[r0 * ni * d..r1 * ni * d],
            &w[r0 * ni..r1 * ni],
            &counts[r0..r1],
            st,
            &mut a[..(r1 - r0) * st],
            previous,
        ) {
            // The host recomputes the entire call if any group fails.
            return None;
        }
        std::mem::swap(&mut a, &mut b);
        (first, r0, prev_stride) = (r0, r1, st);
    }
    IndexSelection {
        scores: &b,
        counts: &counts[first..n],
        stride: prev_stride,
        topk,
        out: &mut sel[first..n],
    }
    .finish();
    Some(sel)
}

/// Score a block of 128-wide keys against two heads at a time. Both products use the
/// same key loads and keep the eight independent sums and reduction order of [`dot`].
/// Add each head's contribution in order, including across pairs.
fn index_pairs(scores: &mut [f32], keys: &[f32], q: &[f32], w: &[f32]) {
    debug_assert_eq!(keys.len(), scores.len() * 128);
    debug_assert_eq!(q.len(), w.len() * 128);
    debug_assert!(w.len().is_multiple_of(2));
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    let (scores, keys) = {
        let done = crate::attn::index::add(scores, keys, 128, q, w);
        if done == scores.len() {
            return;
        }
        (&mut scores[done..], &keys[done * 128..])
    };
    let queries = q.as_chunks::<128>().0;
    let keys = keys.as_chunks::<128>().0;
    for (pair, weights) in queries.as_chunks::<2>().0.iter().zip(w.as_chunks::<2>().0) {
        for (score, key) in scores.iter_mut().zip(keys) {
            let mut acc = [[0f32; 8]; 2];
            for i in 0..16 {
                for h in 0..2 {
                    for j in 0..8 {
                        acc[h][j] += pair[h][i * 8 + j] * key[i * 8 + j];
                    }
                }
            }
            for h in 0..2 {
                *score += weights[h] * acc[h].iter().sum::<f32>().max(0.0);
            }
        }
    }
}

/// [`index_select`] on the host's cores.
fn index_select_host(q: &[f32], w: &[f32], keys: &[f32], d: usize, ni: usize, counts: &[usize], topk: usize) -> Vec<Vec<u32>> {
    /// Rows a task scores together.
    const GROUP: usize = 8;
    // Split a short pass over positions. On ARM a task of 256 keys
    // gives several cores work even just past Nano's 2048-key cutoff.
    // It still covers four complete blocks of the NEON kernel.
    let span = if cfg!(target_arch = "aarch64") && d == 128 && ni.is_multiple_of(2) {
        256
    } else {
        4096
    };
    // Keys a block: 32 KB of them.
    let kb = (8192 / d.max(1)).max(1);
    // Adds, for rows `r0..`, the scores of the positions from `lo` on to `ss[r - r0]` (a
    // row's slice ends where its positions do).
    let score = |r0: usize, ss: &mut [&mut [f32]], lo: usize| {
        let hi = lo + ss.iter().map(|s| s.len()).max().unwrap_or(0);
        let mut b0 = lo;
        while b0 < hi {
            let b1 = (b0 + kb).min(hi);
            for (j, s) in ss.iter_mut().enumerate() {
                let (r, e) = (r0 + j, b1.min(lo + s.len()));
                if e <= b0 {
                    continue;
                }
                if d == 128 && ni.is_multiple_of(2) {
                    index_pairs(
                        &mut s[b0 - lo..e - lo],
                        &keys[b0 * d..e * d],
                        &q[r * ni * d..(r + 1) * ni * d],
                        &w[r * ni..(r + 1) * ni],
                    );
                    continue;
                }
                for hh in 0..ni {
                    let qh = &q[(r * ni + hh) * d..(r * ni + hh + 1) * d];
                    let wh = w[r * ni + hh];
                    for (o, key) in s[b0 - lo..e - lo].iter_mut().zip(keys[b0 * d..e * d].chunks(d)) {
                        *o += wh * dot(qh, key).max(0.0);
                    }
                }
            }
            b0 = b1;
        }
    };
    let n = counts.len();
    let mut sel: Vec<Vec<u32>> = vec![Vec::new(); n];
    if n < 2 * GROUP {
        for (r, out) in sel.iter_mut().enumerate() {
            let mut s = vec![0f32; counts[r]];
            for_chunks(&mut s, span, true, |ci, part| score(r, &mut [part], ci * span));
            *out = top_positions(&s, topk);
        }
        return sel;
    }
    let sp = SendSel(sel.as_mut_ptr());
    crate::pool::run(n.div_ceil(GROUP), &|g| {
        let (r0, r1) = (g * GROUP, ((g + 1) * GROUP).min(n));
        let mut bufs: Vec<Vec<f32>> = counts[r0..r1].iter().map(|&c| vec![0f32; c]).collect();
        let mut ss: Vec<&mut [f32]> = bufs.iter_mut().map(|b| &mut b[..]).collect();
        score(r0, &mut ss, 0);
        for (j, s) in bufs.iter().enumerate() {
            // SAFETY: each task writes the slots of its own rows.
            unsafe { *sp.get().add(r0 + j) = top_positions(s, topk) };
        }
    });
    sel
}

#[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64"))]
#[path = "mistral5_gpu.rs"]
mod dev;

/// Whether a pass's products on a device are the float32 ones ([`crate::gpu::exact_here`]):
/// `OXINFER_MISTRAL5_GPU_EXACT=1` / `0`, else on a Metal GPU without matrix units
/// ([`crate::gpu::metal_half_gemms_without_units`]), whose default products round their
/// operands to half precision and are no faster for it here. Measured on an M3 Ultra with the
/// released Nano: a 3596-token prompt read in 15.5 s with the float32 products and in 15.6 to
/// 15.8 s with the half ones, a 583-token one in 3.1 to 3.3 s against 3.0 to 3.7 s; the last
/// token's logits then differ from the CPU's by at most 5.4e-4 (the ten highest in the same
/// order) instead of 0.79 (not in the same order). Where the GPU has matrix units the half products are several
/// times faster and stay (the engine's `gpu_exact` turns them off for every family); CUDA's
/// products are float32 already and are left as they are.
///
/// The vision tower's products too ([`with_gpu_exact`] around its pass): there the float32
/// ones cost 0.77 to 0.83 s against 0.62 s for a picture of 280 soft tokens, once a picture,
/// and the picture's reply is then the CPU's token for token, which it was not.
fn gpu_exact() -> bool {
    static SET: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    SET.get_or_init(|| std::env::var("OXINFER_MISTRAL5_GPU_EXACT").ok().map(|v| v.trim() != "0"))
        .unwrap_or_else(crate::gpu::metal_half_gemms_without_units)
}

/// Runs `f`, a pass of the model or of its vision tower, with the float32 products on the
/// device where [`gpu_exact`] says so.
pub(crate) fn with_gpu_exact<R>(f: impl FnOnce() -> R) -> R {
    if gpu_exact() { crate::gpu::exact_here(f) } else { f() }
}

/// See [`selection_log`].
static SELECTIONS: std::sync::Mutex<Option<Vec<Selection>>> = std::sync::Mutex::new(None);

/// A position and the positions its token attends to in one attention block.
type Selection = (usize, Vec<u32>);

/// Measurements (`examples/mistral5_check.rs --long`): starts (`true`) or ends recording what
/// the indexers choose, and returns what was recorded since the start: for each pass of each
/// attention block that selected, in the order they ran, the position of the pass's last
/// token and the positions it attends to (sorted). Process-wide.
#[doc(hidden)]
pub fn selection_log(on: bool) -> Vec<Selection> {
    let mut log = SELECTIONS.lock().unwrap_or_else(|p| p.into_inner());
    let old = log.take().unwrap_or_default();
    *log = on.then(Vec::new);
    old
}

/// Fewest weights (outputs times inputs, over the matrices of one call) for a step's products
/// to go to the device ([`device_steps`]): below it a submission costs more than the CPU's
/// read of them (the indexer's small projections, a step's few gates).
const DEVICE_STEP_MIN: usize = 1 << 21;

/// [`DEVICE_STEP_MIN`], or `OXINFER_MISTRAL5_DEVICE_STEP_MIN` (tests: a tiny model's matrices).
fn device_step_min() -> usize {
    static SET: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *SET.get_or_init(|| {
        std::env::var("OXINFER_MISTRAL5_DEVICE_STEP_MIN")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(DEVICE_STEP_MIN)
    })
}

/// Whether one-token steps and the short passes computed as steps (up to
/// [`decode_max_tokens`] tokens: a drafting round's verification, what is left of a prompt
/// after a reused prefix, several sessions' tokens) send the trunk's matrix products to the
/// device's matrix-vector kernels ([`crate::model::linear_rows_device`]): on CUDA, where
/// they read the weights faster than the host's cores do (a DGX Spark: bf16 at about 250
/// GB/s against 100). `OXINFER_MISTRAL5_DEVICE_STEPS=0` keeps the steps on the host, `=1`
/// asks for them on any device that has such kernels. A release's routed experts, read
/// where the file stores them, go with them where the device reads the host's memory
/// ([`packed_products`]) and stay on the host elsewhere, as do the weights of a checkpoint
/// streamed from storage.
///
/// Each row of such a pass is one launch row of the device's kernel, computed alone: a
/// token's result does not depend on the pass it is in or on the rows beside it, as on the
/// host. It is not the host's bits (another order of summation in float32).
fn device_steps() -> bool {
    static SET: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    let Some(b) = crate::gpu::active() else { return false };
    let set = SET.get_or_init(|| std::env::var("OXINFER_MISTRAL5_DEVICE_STEPS").ok().map(|v| v.trim() != "0"));
    // (Metal runs a step as a few command buffers of its own, `mistral5_gpu.rs`: a
    // submission a product costs more there than the host's read of the matrix, and is
    // only what `=products` asks for, to measure it.)
    if b.name().starts_with("metal") {
        return std::env::var("OXINFER_MISTRAL5_DEVICE_STEPS").is_ok_and(|v| v.trim() == "products");
    }
    set.unwrap_or_else(|| b.name().starts_with("cuda"))
}

/// Sessions a pass of [`Mistral5Model::forward_rows`] takes: the tokens the step kernels take
/// ([`decode_max_tokens`], 7), or the rows of a device's submission where the steps run there
/// (CUDA: 8, so that 8, 16 or 32 requests are whole passes).
fn rows_width() -> usize {
    let n = decode_max_tokens().max(1);
    match crate::gpu::active() {
        Some(b) if device_steps() => b.matvec_rows_max().clamp(n, 15),
        _ => n,
    }
}

/// [`crate::model::linear_multi`] for this family: the products of a step (see
/// [`device_steps`]) on the device, as many rows a submission as it takes (CUDA: 8), the host's kernels for whatever
/// the device does not take (and for every longer pass, whose products the device takes as
/// GEMMs where it wants them).
fn linear_multi(jobs: &mut [(&Lin, usize, &mut [f32])], n_in: usize, x: &[f32], t: usize) {
    let on_device = t <= decode_max_tokens()
        && device_steps()
        && jobs.iter().map(|(_, n, _)| n * n_in).sum::<usize>() >= device_step_min()
        && jobs.iter().all(|(l, _, _)| !l.is_transient());
    if on_device {
        let rows_max = crate::gpu::active().map_or(4, |b| b.matvec_rows_max());
        let mut r0 = 0;
        while r0 < t {
            let n = (t - r0).min(rows_max);
            let mut dj: Vec<(&Lin, Option<&Lin>, usize, &mut [f32])> = jobs
                .iter_mut()
                .map(|(l, no, y)| (*l, None, *no, &mut y[r0 * *no..(r0 + n) * *no]))
                .collect();
            let xr = &x[r0 * n_in..(r0 + n) * n_in];
            if !crate::gpu::quant_rows(|| crate::model::linear_rows_device(&mut dj, n_in, xr, n)) {
                break;
            }
            r0 += n;
        }
        if r0 == t {
            return;
        }
        // (The device took none of them, or stopped: the whole call on the host.)
    }
    crate::model::linear_multi(jobs, n_in, x, t);
}

/// [`linear_multi`] of one matrix.
fn linear(l: &Lin, n_out: usize, n_in: usize, x: &[f32], t: usize, y: &mut [f32]) {
    linear_multi(&mut [(l, n_out, y)], n_in, x, t);
}

impl<'a> Mistral5Model<'a> {
    pub fn load(cfg: Mistral5Config, files: &'a ModelFiles, quant: Quant) -> Result<Self> {
        Self::load_with(cfg, files, quant, ExpertsMode::from_env())
    }

    /// [`Self::load`] with the release's MXFP4 experts used as `experts` says.
    pub fn load_with(cfg: Mistral5Config, files: &'a ModelFiles, quant: Quant, experts: ExpertsMode) -> Result<Self> {
        Self::load_as(cfg, files, quant, experts, TrunkMode::from_env())
    }

    /// [`Self::load_with`] with the release's FP8-scaled matrices used as `trunk` says.
    pub fn load_as(cfg: Mistral5Config, files: &'a ModelFiles, quant: Quant, experts: ExpertsMode, trunk: TrunkMode) -> Result<Self> {
        let quant = Quant::stored(files).unwrap_or(quant);
        if experts == ExpertsMode::Repacked {
            repack_room(files)?;
        }
        let ld = Loader {
            files,
            cfg: &cfg,
            quant,
            experts,
            trunk,
        };
        let (h, v) = (cfg.dim, cfg.vocab_size);
        let embed = Table::load(files, "tok_embeddings.weight", v, h, table_quant(quant))?;
        let lm_head = ld.lin("output.weight", v, h)?;
        let final_norm = ld.getf("norm.weight", h)?;
        let final_read = ld.read_weights("wide_residual_readout.")?;
        let mut layers = Vec::with_capacity(cfg.blocks.len());
        for (i, b) in cfg.blocks.iter().enumerate() {
            layers.push(ld.layer(b).with_context(|| format!("block {i}"))?);
        }
        Ok(Self {
            cfg,
            quant,
            embed,
            lm_head,
            final_read,
            final_norm,
            layers,
            stream: None,
            fits_memory: crate::platform::available_memory().is_none_or(|av| files.total_bytes() <= av),
            mtp: None,
            experts,
            trunk,
            #[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64"))]
            dev: Default::default(),
            prelock: std::sync::OnceLock::new(),
            shapes: std::sync::OnceLock::new(),
        })
    }

    /// Whether `files` holds a multi-token prediction head (the release's `mtp_*` tensors, the
    /// block after the last of a GGUF file). A norm is asked for: a `--save-quantized` copy
    /// keeps it under its name, the head's matrices under a quantized one.
    pub fn has_mtp_weights(files: &ModelFiles) -> bool {
        files.has("mtp_norm.weight")
    }

    /// Loads the multi-token prediction head from `files` (the checkpoint, or the `mtp-*.gguf`
    /// file of a conversion): sessions made from here on keep its state, and
    /// [`MtpRounds`] drafts with it.
    pub fn load_mtp(&mut self, files: &'a ModelFiles) -> Result<()> {
        let ld = Loader {
            files,
            cfg: &self.cfg,
            quant: Quant::stored(files).unwrap_or(self.quant),
            experts: self.experts,
            trunk: self.trunk,
        };
        self.mtp = Some(ld.mtp().context("the MTP head")?);
        Ok(())
    }

    /// Tokens the multi-token prediction head drafts a round (0 without the head).
    pub fn mtp_depth(&self) -> usize {
        self.mtp.as_ref().map_or(0, |m| m.depth)
    }

    /// A block's weights apart from its routed experts.
    fn dense_lins<'s>(&'s self, l: &'s Layer<'a>) -> Vec<&'s Lin<'a>> {
        let mut v: Vec<&Lin> = match &l.mixer {
            Mixer::Gdp(g) => vec![&g.q, &g.k, &g.v, &g.gate, &g.decay, &g.beta, &g.out],
            Mixer::Attn(a) => {
                let i = &a.indexer;
                vec![&a.q, &a.k, &a.v, &a.o, &i.q, &i.k, &i.w]
            }
        };
        match &l.ffn {
            Ffn::None => {}
            Ffn::Dense(m) => v.extend([&m.w1, &m.w2]),
            Ffn::Moe(m, ..) => v.extend([&m.shared.w1, &m.shared.w2, &m.down, &m.up]),
        }
        v
    }

    /// The bytes of the weights a device computes with (the trunk's matrices and the output
    /// projection: what a prompt's long passes and the steps send it, copied to a card with
    /// memory of its own). The routed experts are not among them: the host's, or read where
    /// the host has them. What a load's check asks room for
    /// ([`crate::devcheck::room_at_load`]) in place of the whole checkpoint, so that a card
    /// smaller than the model, which takes this family's trunk all the same, is checked.
    pub fn device_bytes(&self) -> usize {
        self.lm_head.bytes()
            + self
                .layers
                .iter()
                .flat_map(|l| self.dense_lins(l))
                .map(|w| w.bytes())
                .sum::<usize>()
    }

    /// The streaming units in execution order (see `crate::stream`): the blocks (routed experts
    /// read on demand), then the LM head.
    pub fn stream_units(&self) -> Vec<crate::stream::UnitSpec> {
        let mut v: Vec<crate::stream::UnitSpec> = self
            .layers
            .iter()
            .enumerate()
            .map(|(l, layer)| crate::stream::UnitSpec {
                name: format!("block.{l}"),
                ranges: self.dense_lins(layer).iter().flat_map(|w| w.mem_ranges()).collect(),
                uses: 1.0,
                parts: match &layer.ffn {
                    Ffn::Moe(m, ..) => m.expert_ranges(),
                    _ => Vec::new(),
                },
            })
            .collect();
        v.push(crate::stream::UnitSpec {
            name: "lm_head".into(),
            ranges: self.lm_head.mem_ranges(),
            uses: 1.0,
            parts: Vec::new(),
        });
        v
    }

    /// Marks the weights of the units with `streamed[i]` set as streamed (no accelerator state
    /// kept between calls), and every routed expert.
    pub fn mark_streamed(&self, streamed: &[bool]) {
        for (l, layer) in self.layers.iter().enumerate() {
            let s = streamed.get(l).copied().unwrap_or(false);
            for w in self.dense_lins(layer) {
                w.set_transient_device(s);
            }
            if let Ffn::Moe(m, ..) = &layer.ffn {
                for e in m.w1.iter().chain(&m.w2) {
                    e.set_transient_device(true);
                }
            }
        }
        self.lm_head
            .set_transient_device(streamed.get(self.layers.len()).copied().unwrap_or(false));
    }

    /// Brackets every block and the LM head with `hook`'s units (None stops streaming).
    pub fn set_stream(&mut self, hook: Option<crate::stream::StreamHook>) {
        self.stream = hook;
    }

    pub fn new_session(&self) -> Mistral5Session {
        let c = &self.cfg;
        Mistral5Session {
            #[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64"))]
            dev: Default::default(),
            blocks: self
                .layers
                .iter()
                .map(|l| match &l.mixer {
                    Mixer::Gdp(_) => BlockState::Gdp {
                        conv: PageVec::zeroed((c.gdp.kernel - 1) * c.gdp.channels()),
                        state: PageVec::zeroed_state(c.gdp.state()),
                    },
                    Mixer::Attn(_) => {
                        let mut kv = LayerCache::new(c.n_kv_heads, c.head_dim);
                        kv.set_limit(c.context);
                        BlockState::Attn(kv)
                    }
                })
                .collect(),
            pos: 0,
            iv: Default::default(),
            checkpoints: Vec::new(),
            rec: None,
            mtp: self.mtp.as_ref().map(|_| MtpState {
                cache: LayerCache::new(c.n_kv_heads, c.head_dim),
                last: Vec::new(),
            }),
        }
    }

    /// Weight bytes read per decoded token (the routed experts at top-k).
    pub fn streamed_bytes(&self) -> usize {
        let mlp = |m: &Mlp| m.w1.bytes() + m.w2.bytes();
        let mut n = self.lm_head.bytes();
        for l in &self.layers {
            n += match &l.mixer {
                Mixer::Gdp(g) => {
                    g.q.bytes() + g.k.bytes() + g.v.bytes() + g.gate.bytes() + g.decay.bytes() + g.beta.bytes() + g.out.bytes()
                }
                Mixer::Attn(a) => {
                    let i = &a.indexer;
                    a.q.bytes() + a.k.bytes() + a.v.bytes() + a.o.bytes() + i.q.bytes() + i.k.bytes() + i.w.bytes()
                }
            };
            n += match &l.ffn {
                Ffn::None => 0,
                Ffn::Dense(m) => mlp(m),
                Ffn::Moe(m, ..) => {
                    mlp(&m.shared) + m.router.len() * 4 + m.down.bytes() + m.up.bytes() + self.cfg.moe.top_k * m.expert_bytes()
                }
            };
        }
        n
    }

    /// LM-head logits `[t, vocab]` for final-normed hidden states `[t, dim]`.
    pub fn logits(&self, hidden: &[f32], t: usize) -> Vec<f32> {
        let c = &self.cfg;
        let _unit = crate::stream::enter(&self.stream, self.layers.len());
        let _timer = prof::start(Cat::Head);
        #[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64"))]
        if let Some(l) = self.dev_logits(hidden, t) {
            return l;
        }
        let mut logits = vec![0f32; t * c.vocab_size];
        linear(&self.lm_head, c.vocab_size, c.dim, hidden, t, &mut logits);
        logits
    }

    /// The input embedding of `token` (`[dim]`).
    pub fn embed_row(&self, token: u32, out: &mut [f32]) {
        if let Some(s) = &self.stream {
            s.need_ranges(&self.embed.row_ranges(token as usize, self.cfg.dim));
        }
        self.embed.row(token as usize, out);
    }

    /// Runs `tokens` and returns the logits after the last one.
    pub fn forward(&self, sess: &mut Mistral5Session, tokens: &[u32]) -> Vec<f32> {
        let h = self.cfg.dim;
        let hs = self.forward_hidden(sess, tokens);
        self.logits(&hs[hs.len() - h..], 1)
    }

    /// Runs `tokens` from `sess.pos`, appending to the state; returns the final-normed hidden
    /// states `[t, dim]`.
    pub fn forward_hidden(&self, sess: &mut Mistral5Session, tokens: &[u32]) -> Vec<f32> {
        self.forward_capture(sess, tokens, &[], &[], &mut Vec::new())
    }

    /// [`Self::forward_hidden`] with the embeddings of some positions replaced (`(position in
    /// tokens, embedding)`: an image's patches).
    pub fn forward_hidden_mm(&self, sess: &mut Mistral5Session, tokens: &[u32], mm: &[(usize, &[f32])]) -> Vec<f32> {
        self.forward_capture(sess, tokens, mm, &[], &mut Vec::new())
    }

    /// `out[t] = rms_norm(sum_s w[s] x[t][s]) * norm`.
    fn read(&self, x: &[f32], t: usize, w: &[f32], norm: &[f32], out: &mut [f32]) {
        let (h, ns, eps) = (self.cfg.dim, self.cfg.streams, self.cfg.norm_eps);
        let _timer = prof::start(Cat::Norm);
        for_chunks(out, h, t > 4, |ti, o| {
            let row = &x[ti * ns * h..(ti + 1) * ns * h];
            o.fill(0.0);
            for (s, &ws) in w.iter().enumerate() {
                axpy(o, ws, &row[s * h..(s + 1) * h]);
            }
            rmsnorm_f32w_inplace(o, norm, eps);
        });
    }

    /// `x[t][s] = keep[s] x[t][s] + write[s] y[t]`.
    fn write(&self, x: &mut [f32], t: usize, c: &Conn, y: &[f32]) {
        let (h, ns) = (self.cfg.dim, self.cfg.streams);
        let _timer = prof::start(Cat::Elementwise);
        for_chunks(x, ns * h, t > 4, |ti, row| {
            let u = &y[ti * h..(ti + 1) * h];
            for (s, xs) in row.chunks_mut(h).enumerate() {
                scale_inplace(xs, c.keep[s]);
                axpy(xs, c.write[s], u);
            }
        });
    }

    /// [`Self::forward_hidden_mm`] that also writes to `feats` (`[t, layers.len() * dim]`) the
    /// residual (the mean of the streams) entering each of `layers`, the block count standing
    /// for the last block's output before the final read.
    pub fn forward_capture(
        &self,
        sess: &mut Mistral5Session,
        tokens: &[u32],
        mm: &[(usize, &[f32])],
        layers: &[usize],
        feats: &mut Vec<f32>,
    ) -> Vec<f32> {
        self.forward_pass(sess, tokens, mm, layers, feats, false)
    }

    /// [`Self::forward_capture`]; with `record` the pass keeps what going back inside it
    /// takes ([`Self::truncate`]). The products a device takes are float32 ones where
    /// [`gpu_exact`] says so ([`with_gpu_exact`]).
    fn forward_pass(
        &self,
        sess: &mut Mistral5Session,
        tokens: &[u32],
        mm: &[(usize, &[f32])],
        layers: &[usize],
        feats: &mut Vec<f32>,
        record: bool,
    ) -> Vec<f32> {
        with_gpu_exact(|| self.forward_pass_as_is(sess, tokens, mm, layers, feats, record))
    }

    fn forward_pass_as_is(
        &self,
        sess: &mut Mistral5Session,
        tokens: &[u32],
        mm: &[(usize, &[f32])],
        layers: &[usize],
        feats: &mut Vec<f32>,
        record: bool,
    ) -> Vec<f32> {
        let t = tokens.len();
        assert!(t > 0);
        // A prompt uses the same routed expert shapes across layers. Reuse
        // their activation and row buffers until the pass ends.
        let _scratch =
            (t > decode_max_tokens() && self.lockable() && crate::gpu::active().is_some()).then(crate::kernels::ScratchScope::open);
        let c = &self.cfg;
        let (h, ns) = (c.dim, c.streams);
        // Prepare only on an actual native prompt. Keep streamed
        // and CPU-only loads independent of this warmup.
        if t > decode_max_tokens()
            && self.prelock.get().is_none()
            && self.lockable()
            && self.trunk == TrunkMode::Stored
            && device_experts() != DeviceExperts::Off
            && device_steps()
            && let Some(be) = crate::gpu::active()
            && self
                .layers
                .iter()
                .any(|l| matches!(&l.ffn, Ffn::Moe(m, ..) if !m.packed.is_empty()))
        {
            be.prepare_packed(t, self.quant);
        }
        let start = sess.pos;
        // (New tokens end what the last recorded pass could go back to.)
        sess.rec = None;
        let mut rec = record.then(|| Record {
            pos: start,
            gdp: Vec::new(),
            mtp_last: Vec::new(),
            hidden: Vec::new(),
        });
        let timer = prof::start(Cat::Embed);
        if let Some(s) = &self.stream {
            let rows: Vec<(usize, usize)> = tokens
                .iter()
                .filter(|&&tk| (tk as usize) < c.vocab_size)
                .flat_map(|&tk| self.embed.row_spans(tk as usize, h))
                .collect();
            s.need_ranges(&rows);
        }
        let mut x = vec![0f32; t * ns * h];
        // A token past the vocabulary (a placeholder replaced below) reads row 0.
        for_chunks(&mut x, ns * h, t > 1, |ti, row| {
            let tk = tokens[ti] as usize;
            let (first, rest) = row.split_at_mut(h);
            match mm.iter().find(|m| m.0 == ti) {
                Some((_, e)) => first.copy_from_slice(e),
                None => self.embed.row(if tk < c.vocab_size { tk } else { 0 }, first),
            }
            for r in rest.chunks_mut(h) {
                r.copy_from_slice(first);
            }
        });
        drop(timer);
        // (The multi-token prediction head's inputs: each token's embedding.)
        let emb: Option<Vec<f32>> =
            (self.mtp.is_some() && sess.mtp.is_some()).then(|| x.chunks(ns * h).flat_map(|row| row[..h].iter().copied()).collect());
        let iv = sess.iv.active().then(|| sess.iv.clone());
        let point = |p: usize, x: &mut [f32]| {
            if let Some(iv) = &iv {
                iv.point_copies(p, x, h, ns, start);
            }
        };
        point(0, &mut x);
        let nf = layers.len();
        feats.clear();
        feats.resize(t * nf * h, 0.0);
        // A short pass on a Metal device (`mistral5_gpu.rs`): the blocks below are then left out.
        #[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64"))]
        let dev = match (&iv, t <= decode_max_tokens()) {
            (None, true) => self.dev_blocks(&mut [&mut *sess], &x, t, true, layers, feats, rec.as_mut()),
            _ => None,
        };
        #[cfg(not(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64")))]
        let dev: Option<Vec<f32>> = None;
        let mut capture = |l: usize, x: &[f32]| {
            for (k, _) in layers.iter().enumerate().filter(|e| *e.1 == l) {
                for ti in 0..t {
                    let f = &mut feats[(ti * nf + k) * h..(ti * nf + k + 1) * h];
                    for s in x[ti * ns * h..(ti + 1) * ns * h].chunks(h) {
                        axpy(f, 1.0 / ns as f32, s);
                    }
                }
            }
        };
        let mut xa = vec![0f32; t * h];
        let mut sc = vec![0f32; t * h];
        let mut o = vec![0f32; t * h];
        for (l, layer) in self.layers.iter().enumerate().filter(|_| dev.is_none()) {
            let _unit = crate::stream::enter(&self.stream, l);
            capture(l, &x);
            self.read(&x, t, &layer.conn.read, &layer.norm, &mut xa);
            if let Ffn::Moe(_, w, norm) = &layer.ffn {
                self.read(&x, t, w, norm, &mut sc);
            }
            match (&layer.mixer, &mut sess.blocks[l]) {
                (Mixer::Gdp(g), BlockState::Gdp { conv, state }) => {
                    let r = rec.as_mut().map(|r| {
                        r.gdp.push(GdpRecord::default());
                        r.gdp.last_mut().unwrap()
                    });
                    self.gdp_forward(g, &xa, t, &mut [GdpSeq { n: t, conv, state, rec: r }], &mut o)
                }
                (Mixer::Attn(a), BlockState::Attn(cache)) => self.attn_forward(a, &xa, t, &mut [(t, start, cache)], &mut o),
                _ => unreachable!("session of another model"),
            }
            self.write(&mut x, t, &layer.conn, &o);
            if let Some(fc) = &layer.ffn_conn {
                self.read(&x, t, &fc.read, &layer.ffn_norm, &mut xa);
                let hook = iv.as_ref().and_then(|s| s.hook(l, start));
                match &layer.ffn {
                    Ffn::Dense(m) => self.mlp_forward(m, &xa, t, &mut o, hook.as_ref().filter(|k| k.edits(Target::Mlp)), Target::Mlp),
                    Ffn::Moe(m, ..) => self.moe_forward(l, m, &xa, &sc, t, &mut o, hook.as_ref()),
                    Ffn::None => unreachable!(),
                }
                self.write(&mut x, t, fc, &o);
            }
            point(2 * l + 2, &mut x);
        }
        let out = match dev {
            Some(out) => out,
            None => {
                capture(self.layers.len(), &x);
                let mut out = vec![0f32; t * h];
                self.read(&x, t, &self.final_read, &self.final_norm, &mut out);
                out
            }
        };
        sess.pos += t;
        // The head's cache: the input of each position whose next token this pass read.
        if let (Some(hd), Some(ms), Some(emb)) = (&self.mtp, sess.mtp.as_mut(), emb) {
            if let Some(r) = rec.as_mut() {
                r.mtp_last = ms.last.clone();
                r.hidden = out.clone();
            }
            self.mtp_feed(hd, ms, &emb, &out, t);
        }
        sess.rec = rec;
        out
    }

    /// Feeds the head's cache with a pass of `t` tokens (`emb`: their embeddings, `out`: their
    /// final hidden states): the input of each position whose next token the pass read.
    fn mtp_feed(&self, hd: &MtpHead, ms: &mut MtpState, emb: &[f32], out: &[f32], t: usize) {
        let h = self.cfg.dim;
        let skip = usize::from(ms.last.is_empty());
        let hid: Vec<f32> = ms.last.iter().chain(&out[..(t - 1) * h]).copied().collect();
        if t > skip {
            self.mtp_layer(hd, &emb[skip * h..], &hid, t - skip, &mut ms.cache, false);
        }
        ms.last = out[(t - 1) * h..].to_vec();
    }

    /// One step of several sessions (`tokens[i]` appended to `sess[i]`): their final hidden
    /// states (`[sessions, dim]`), each row the bits of the session's own one-token step. Every
    /// matrix is read once for all of them (a step is bound by the memory the weights are
    /// read from): the rows go through the kernels of passes of up to
    /// [`decode_max_tokens`] tokens, whose rows do not depend on each other (more sessions
    /// run as several such passes), and each session's recurrence, attention and caches are
    /// its own. Sessions with runtime interventions run alone.
    pub fn forward_rows(&self, sess: &mut [&mut Mistral5Session], tokens: &[u32]) -> Vec<f32> {
        assert_eq!(sess.len(), tokens.len());
        let (h, ns) = (self.cfg.dim, self.cfg.streams);
        let n = sess.len();
        if n < 2 || sess.iter().any(|s| s.iv.active()) {
            return sess
                .iter_mut()
                .zip(tokens)
                .flat_map(|(s, &t)| self.forward_hidden(s, &[t]))
                .collect();
        }
        let max = rows_width();
        #[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64"))]
        let max = max.max(self.dev_rows());
        if n > max {
            // (Passes of about the same size: 9 sessions as 5 and 4.)
            let per = n.div_ceil(n.div_ceil(max));
            return sess
                .chunks_mut(per)
                .zip(tokens.chunks(per))
                .flat_map(|(s, t)| self.forward_rows(s, t))
                .collect();
        }
        // (A pass as wide as the device's submission is a pass of steps too.)
        let _wide = (n > decode_max_tokens()).then(|| crate::kernels::decode_max_scope(n));
        let timer = prof::start(Cat::Embed);
        if let Some(st) = &self.stream {
            let rows: Vec<(usize, usize)> = tokens.iter().flat_map(|&tk| self.embed.row_spans(tk as usize, h)).collect();
            st.need_ranges(&rows);
        }
        let mut x = vec![0f32; n * ns * h];
        for (row, &tk) in x.chunks_mut(ns * h).zip(tokens) {
            let (first, rest) = row.split_at_mut(h);
            self.embed.row(tk as usize, first);
            for r in rest.chunks_mut(h) {
                r.copy_from_slice(first);
            }
        }
        drop(timer);
        let emb: Vec<f32> = x.chunks(ns * h).flat_map(|row| row[..h].iter().copied()).collect();
        for s in sess.iter_mut() {
            s.rec = None;
        }
        // On a Metal device (`mistral5_gpu.rs`): the blocks below are then left out.
        #[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64"))]
        let dev = self.dev_blocks(sess, &x, n, false, &[], &mut [], None);
        #[cfg(not(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64")))]
        let dev: Option<Vec<f32>> = None;
        let mut xa = vec![0f32; n * h];
        let mut sc = vec![0f32; n * h];
        let mut o = vec![0f32; n * h];
        for (l, layer) in self.layers.iter().enumerate().filter(|_| dev.is_none()) {
            let _unit = crate::stream::enter(&self.stream, l);
            self.read(&x, n, &layer.conn.read, &layer.norm, &mut xa);
            if let Ffn::Moe(_, w, norm) = &layer.ffn {
                self.read(&x, n, w, norm, &mut sc);
            }
            match &layer.mixer {
                Mixer::Gdp(g) => {
                    let mut seqs: Vec<GdpSeq> = sess
                        .iter_mut()
                        .map(|s| match &mut s.blocks[l] {
                            BlockState::Gdp { conv, state } => GdpSeq {
                                n: 1,
                                conv,
                                state,
                                rec: None,
                            },
                            _ => unreachable!("session of another model"),
                        })
                        .collect();
                    self.gdp_forward(g, &xa, n, &mut seqs, &mut o);
                }
                Mixer::Attn(a) => {
                    let mut seqs: Vec<(usize, usize, &mut LayerCache)> = sess
                        .iter_mut()
                        .map(|s| match &mut s.blocks[l] {
                            BlockState::Attn(cache) => (1, s.pos, cache),
                            _ => unreachable!("session of another model"),
                        })
                        .collect();
                    self.attn_forward(a, &xa, n, &mut seqs, &mut o);
                }
            }
            self.write(&mut x, n, &layer.conn, &o);
            if let Some(fc) = &layer.ffn_conn {
                self.read(&x, n, &fc.read, &layer.ffn_norm, &mut xa);
                match &layer.ffn {
                    Ffn::Dense(m) => self.mlp_forward(m, &xa, n, &mut o, None, Target::Mlp),
                    Ffn::Moe(m, ..) => self.moe_forward(l, m, &xa, &sc, n, &mut o, None),
                    Ffn::None => unreachable!(),
                }
                self.write(&mut x, n, fc, &o);
            }
        }
        let out = match dev {
            Some(out) => out,
            None => {
                let mut out = vec![0f32; n * h];
                self.read(&x, n, &self.final_read, &self.final_norm, &mut out);
                out
            }
        };
        for (i, s) in sess.iter_mut().enumerate() {
            s.pos += 1;
            if let (Some(hd), Some(ms)) = (&self.mtp, s.mtp.as_mut()) {
                self.mtp_feed(hd, ms, &emb[i * h..(i + 1) * h], &out[i * h..(i + 1) * h], 1);
            }
        }
        out
    }

    /// The shapes (outputs, inputs) of the matrices a prompt's pass multiplies by: whether
    /// each goes to the device follows from the rows of the pass ([`Self::run_class`]).
    fn pass_shapes(&self) -> Vec<(usize, usize)> {
        let c = &self.cfg;
        let (h, g, mc) = (c.dim, &c.gdp, &c.moe);
        let mut v = vec![
            (g.heads * g.qk_dim, h),
            (g.heads * g.householder * g.qk_dim, h),
            (g.heads * g.householder * g.v_dim, h),
            (g.inner(), h),
            (g.heads, h),
            (g.heads * g.householder, h),
            (h, g.inner()),
            (c.n_heads * c.head_dim, h),
            (c.n_kv_heads * c.head_dim, h),
            (h, c.n_heads * c.head_dim),
            (mc.latent, h),
            (h, mc.latent),
            (mc.hidden, mc.latent),
            (mc.latent, mc.hidden),
            (h, 2 * h),
        ];
        for l in &self.layers {
            if let Mixer::Attn(a) = &l.mixer {
                let ic = &a.indexer.cfg;
                v.extend([(ic.dim, h), (ic.heads, h), (ic.heads * ic.dim, h)]);
            }
            match &l.ffn {
                Ffn::Dense(m) | Ffn::Moe(Moe { shared: m, .. }, ..) => v.extend([(m.inter, h), (h, m.inter)]),
                Ffn::None => {}
            }
        }
        v.sort_unstable();
        v.dedup();
        v
    }

    /// The class of a prompt pass of `t` tokens of `sess` among those that may be read with
    /// other sessions' as one pass ([`Self::forward_runs`]): passes of one class send each
    /// matrix to the same place (the device's GEMM or the host's, which follows from the rows
    /// of a pass: [`crate::gpu::Backend::wants`]), so that as rows of one pass, asked for as
    /// a pass of the first one's rows (`gpu::rows_as`), each has the products of its
    /// own. None for a pass that is read alone: one short enough to be computed as steps,
    /// a streamed checkpoint, a session with interventions, no CUDA device (the one whose
    /// products were checked row by row, `tests/cuda_mistral5.rs`), or
    /// `OXINFER_MISTRAL5_PROMPT_ROWS=0`.
    pub fn run_class(&self, sess: &Mistral5Session, t: usize) -> Option<u64> {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if t <= decode_max_tokens()
            || self.stream.is_some()
            || sess.iv.active()
            || !*ON.get_or_init(|| std::env::var("OXINFER_MISTRAL5_PROMPT_ROWS").map_or(true, |v| v.trim() != "0"))
        {
            return None;
        }
        let be = crate::gpu::active().filter(|b| b.name().starts_with("cuda"))?;
        let shapes = self.shapes.get_or_init(|| self.pass_shapes());
        // (A bit a shape; the attention's kernels of a pass follow from its own length.)
        let mut key = u64::from(t >= 32) << 63;
        for (i, &(n_out, n_in)) in shapes.iter().enumerate() {
            key |= u64::from(be.wants(n_out, n_in, t)) << (i % 63);
        }
        Some(key)
    }

    /// Several sessions' prompt passes as one (`runs`: each session and the tokens appended
    /// to it, all of one [`Self::run_class`]): the final-normed hidden states of each, the
    /// bits of [`Self::forward_hidden`] of its own tokens. Every matrix is multiplied once
    /// for all the rows; each session's recurrence, attention, indexers and caches are its
    /// own, as are its head's.
    ///
    /// What makes a row the bits of its own pass: the device's and the host's GEMMs compute
    /// an output from its row of the input alone; a matrix goes where a pass of the first
    /// session's rows sends it (`gpu::rows_as`), which is where each session's own
    /// pass does (their class); the routed experts run on the rows that chose them where the
    /// device computes them so, and pass by pass elsewhere (`moe_forward_runs`).
    pub fn forward_runs(&self, runs: &mut [(&mut Mistral5Session, &[u32])]) -> Vec<Vec<f32>> {
        if runs.len() < 2 {
            return runs.iter_mut().map(|(s, t)| self.forward_hidden(s, t)).collect();
        }
        let (total, asked) = (runs.iter().map(|r| r.1.len()).sum(), runs[0].1.len());
        with_gpu_exact(|| crate::gpu::rows_as(total, asked, || self.forward_runs_as_is(runs)))
    }

    fn forward_runs_as_is(&self, runs: &mut [(&mut Mistral5Session, &[u32])]) -> Vec<Vec<f32>> {
        let c = &self.cfg;
        let (h, ns) = (c.dim, c.streams);
        let lens: Vec<usize> = runs.iter().map(|r| r.1.len()).collect();
        let t: usize = lens.iter().sum();
        assert!(lens.iter().all(|&n| n > 0));
        let tokens: Vec<u32> = runs.iter().flat_map(|r| r.1.iter().copied()).collect();
        let timer = prof::start(Cat::Embed);
        let mut x = vec![0f32; t * ns * h];
        for_chunks(&mut x, ns * h, true, |ti, row| {
            let tk = tokens[ti] as usize;
            let (first, rest) = row.split_at_mut(h);
            self.embed.row(if tk < c.vocab_size { tk } else { 0 }, first);
            for r in rest.chunks_mut(h) {
                r.copy_from_slice(first);
            }
        });
        drop(timer);
        let emb: Option<Vec<f32>> = self
            .mtp
            .is_some()
            .then(|| x.chunks(ns * h).flat_map(|row| row[..h].iter().copied()).collect());
        for (s, _) in runs.iter_mut() {
            s.rec = None;
        }
        let mut xa = vec![0f32; t * h];
        let mut sc = vec![0f32; t * h];
        let mut o = vec![0f32; t * h];
        for (l, layer) in self.layers.iter().enumerate() {
            self.read(&x, t, &layer.conn.read, &layer.norm, &mut xa);
            if let Ffn::Moe(_, w, norm) = &layer.ffn {
                self.read(&x, t, w, norm, &mut sc);
            }
            match &layer.mixer {
                Mixer::Gdp(g) => {
                    let mut seqs: Vec<GdpSeq> = runs
                        .iter_mut()
                        .zip(&lens)
                        .map(|((s, _), &n)| match &mut s.blocks[l] {
                            BlockState::Gdp { conv, state } => GdpSeq { n, conv, state, rec: None },
                            _ => unreachable!("session of another model"),
                        })
                        .collect();
                    self.gdp_forward(g, &xa, t, &mut seqs, &mut o);
                }
                Mixer::Attn(a) => {
                    let mut seqs: Vec<(usize, usize, &mut LayerCache)> = runs
                        .iter_mut()
                        .zip(&lens)
                        .map(|((s, _), &n)| match &mut s.blocks[l] {
                            BlockState::Attn(cache) => (n, s.pos, cache),
                            _ => unreachable!("session of another model"),
                        })
                        .collect();
                    self.attn_forward(a, &xa, t, &mut seqs, &mut o);
                }
            }
            self.write(&mut x, t, &layer.conn, &o);
            if let Some(fc) = &layer.ffn_conn {
                self.read(&x, t, &fc.read, &layer.ffn_norm, &mut xa);
                match &layer.ffn {
                    Ffn::Dense(m) => self.mlp_forward(m, &xa, t, &mut o, None, Target::Mlp),
                    Ffn::Moe(m, ..) => self.moe_forward_runs(l, m, &xa, &sc, t, &lens, &mut o, None),
                    Ffn::None => unreachable!(),
                }
                self.write(&mut x, t, fc, &o);
            }
        }
        let mut out = vec![0f32; t * h];
        self.read(&x, t, &self.final_read, &self.final_norm, &mut out);
        let mut r0 = 0;
        let mut hs = Vec::with_capacity(runs.len());
        for ((s, _), &n) in runs.iter_mut().zip(&lens) {
            let own = out[r0 * h..(r0 + n) * h].to_vec();
            s.pos += n;
            if let (Some(hd), Some(ms), Some(emb)) = (&self.mtp, s.mtp.as_mut(), &emb) {
                self.mtp_feed(hd, ms, &emb[r0 * h..(r0 + n) * h], &own, n);
            }
            hs.push(own);
            r0 += n;
        }
        hs
    }

    /// The head's block over `n` inputs (`emb`: the next tokens' embeddings, `hid`: the hidden
    /// states, `[n, dim]` each), whose keys and values go to `cache`. With `full`, its output
    /// after `mtp_norm` (`[n, dim]`); else only the cache is fed.
    fn mtp_layer(&self, hd: &MtpHead, emb: &[f32], hid: &[f32], n: usize, cache: &mut LayerCache, full: bool) -> Vec<f32> {
        let c = &self.cfg;
        let (h, eps) = (c.dim, c.norm_eps);
        let mut cat = vec![0f32; n * 2 * h];
        for (i, row) in cat.chunks_mut(2 * h).enumerate() {
            let (e, hh) = row.split_at_mut(h);
            rmsnorm_f32w(&emb[i * h..(i + 1) * h], &hd.norm_e, eps, e);
            rmsnorm_f32w(&hid[i * h..(i + 1) * h], &hd.norm_h, eps, hh);
        }
        let mut x = vec![0f32; n * h];
        linear(&hd.proj, h, 2 * h, &cat, n, &mut x);
        let mut xa = vec![0f32; n * h];
        rmsnorm_f32w_rows(&x, h, &hd.attn_norm, eps, &mut xa);
        let start = cache.len;
        if !full {
            let kv = c.n_kv_heads * c.head_dim;
            let (mut k, mut v) = (vec![0f32; n * kv], vec![0f32; n * kv]);
            linear_multi(&mut [(&hd.attn.k, kv, &mut k[..]), (&hd.attn.v, kv, &mut v[..])], h, &xa, n);
            let ix = &hd.attn.indexer;
            let d = ix.cfg.dim;
            let mut ik = vec![0f32; n * d];
            linear(&ix.k, d, h, &xa, n, &mut ik);
            crate::mistral4::layer_norm_rows(&mut ik, d, &ix.k_norm_w, &ix.k_norm_b, ix.cfg.eps);
            cache.aux_push(&ik, d);
            cache.push(&k, &v, n);
            return Vec::new();
        }
        let mut o = vec![0f32; n * h];
        self.attn_forward(&hd.attn, &xa, n, &mut [(n, start, cache)], &mut o);
        let mut res = x.clone();
        add_inplace(&mut res, &o);
        let mut xf = vec![0f32; n * h];
        rmsnorm_f32w_rows(&res, h, &hd.ffn_norm, eps, &mut xf);
        let sc = match &hd.shortcut_norm {
            Some(w) => {
                let mut sc = vec![0f32; n * h];
                rmsnorm_f32w_rows(&x, h, w, eps, &mut sc);
                sc
            }
            None => xf.clone(),
        };
        let mut y = vec![0f32; n * h];
        self.moe_forward(usize::MAX, &hd.moe, &xf, &sc, n, &mut y, None);
        add_inplace(&mut res, &y);
        rmsnorm_f32w_rows_inplace(&mut res, h, &hd.norm, eps);
        res
    }

    /// Drafts up to `k` tokens after `next` (the token after the session's last position,
    /// not run yet) with the multi-token prediction head: greedy, each from the head's output
    /// for the one before. Empty without the head or at position 0. The session is as before.
    pub fn mtp_draft(&self, sess: &mut Mistral5Session, next: u32, k: usize, stop: &[u32]) -> Vec<u32> {
        self.mtp_draft_with(sess, next, k, stop, None)
    }

    /// [`Self::mtp_draft`]'s logits: a row per drafted token (the head's distribution the
    /// draft is the best token of), for a comparison with the reference.
    pub fn mtp_draft_logits(&self, sess: &mut Mistral5Session, next: u32, k: usize) -> Vec<f32> {
        let mut rows = Vec::new();
        self.mtp_draft_with(sess, next, k, &[], Some(&mut rows));
        rows
    }

    fn mtp_draft_with(&self, sess: &mut Mistral5Session, next: u32, k: usize, stop: &[u32], mut rows: Option<&mut Vec<f32>>) -> Vec<u32> {
        let (Some(hd), Some(ms)) = (&self.mtp, sess.mtp.as_mut()) else {
            return Vec::new();
        };
        if ms.last.is_empty() {
            return Vec::new();
        }
        let h = self.cfg.dim;
        let keep = ms.cache.len;
        let (mut tok, mut hid) = (next, ms.last.clone());
        let mut e = vec![0f32; h];
        let mut out = Vec::new();
        for _ in 0..k.min(hd.depth) {
            self.embed_row(tok, &mut e);
            hid = self.mtp_layer(hd, &e, &hid, 1, &mut ms.cache, true);
            let logits = self.logits(&hid, 1);
            tok = crate::sampler::argmax(&logits);
            if let Some(r) = rows.as_mut() {
                r.extend(logits);
            }
            out.push(tok);
            if stop.contains(&tok) {
                break;
            }
        }
        ms.cache.truncate(keep);
        out
    }

    /// Goes back to position `len`: to a checkpoint's ([`Mistral5Session::cut_to`]), or inside
    /// the last pass when it was a recorded one (a drafting round's verification), whose kept
    /// tokens are replayed on the states the pass started from. Panics when neither holds.
    pub fn truncate(&self, sess: &mut Mistral5Session, len: usize) {
        if len >= sess.pos {
            return;
        }
        let mut rec = match sess.rec.take() {
            Some(r) if len >= r.pos => r,
            _ => {
                sess.cut_to(len)
                    .expect("Mistral 5: the recurrent states go back to a checkpoint or inside a recorded pass");
                return;
            }
        };
        let g = &self.cfg.gdp;
        let (ch, nh, r) = (g.channels(), g.heads, g.householder);
        let n = len - rec.pos;
        // A pass whose recurrences a Metal device computed kept no convolved inputs: the device
        // replays it (its own arithmetic, so that the states are those of the kept tokens'
        // steps), from the convolution inputs and the states before the pass.
        let on_device = n > 0 && rec.gdp.first().is_some_and(|g| g.mixed.len() != g.raw.len());
        let mut records = rec.gdp.iter_mut();
        for (layer, st) in self.layers.iter().zip(&mut sess.blocks) {
            match (&layer.mixer, st) {
                (Mixer::Gdp(m), BlockState::Gdp { conv, state }) => {
                    let gr = records.next().expect("a record per recurrent block");
                    state.copy_from_slice(&gr.s0);
                    gr.raw.truncate(n * ch);
                    gr.mixed.truncate(n * ch);
                    gr.decay.truncate(n * nh);
                    gr.beta.truncate(n * nh * r);
                    if on_device {
                        conv.copy_from_slice(&gr.conv0);
                        continue;
                    }
                    // The convolution's inputs: the last `kernel - 1` rows of what it had read.
                    let keep = conv.len();
                    let all: Vec<f32> = gr.conv0.iter().chain(&gr.raw).copied().collect();
                    conv.copy_from_slice(&all[all.len() - keep..]);
                    if n > 0 {
                        self.gdp_scan(m, &gr.mixed, &gr.decay, &gr.beta, n, state, None);
                    }
                }
                (_, BlockState::Attn(cache)) => cache.truncate(len),
                _ => unreachable!("session of another model"),
            }
        }
        if on_device {
            #[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64"))]
            let done = self.dev_replay(sess, &rec.gdp, n);
            #[cfg(not(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64")))]
            let done = false;
            if !done {
                // (The device is no longer there: the host's arithmetic over the same inputs,
                // a rounding away from the steps the device ran.)
                let mut records = rec.gdp.iter();
                for (layer, st) in self.layers.iter().zip(&mut sess.blocks) {
                    if let (Mixer::Gdp(m), BlockState::Gdp { conv, state }) = (&layer.mixer, st) {
                        let gr = records.next().expect("a record per recurrent block");
                        let (nq, nk) = (nh * g.qk_dim, nh * r * g.qk_dim);
                        let rows = |a: usize, b: usize| -> Vec<f32> { gr.raw.chunks(ch).flat_map(|row| row[a..b].to_vec()).collect() };
                        let zero = vec![0f32; n * g.inner()];
                        let mut seqs = [GdpSeq { n, conv, state, rec: None }];
                        self.gdp_mix(
                            m,
                            [&rows(0, nq), &rows(nq, nq + nk), &rows(nq + nk, ch), &zero, &gr.decay, &gr.beta],
                            n,
                            &mut seqs,
                        );
                    }
                }
            }
        }
        if let Some(ms) = &mut sess.mtp {
            let h = self.cfg.dim;
            ms.cache.truncate(len.saturating_sub(1));
            ms.last = match n {
                0 => rec.mtp_last.clone(),
                _ => rec.hidden[(n - 1) * h..n * h].to_vec(),
            };
            rec.hidden.truncate(n * h);
        }
        sess.pos = len;
        sess.checkpoints.retain(|c| c.pos <= len);
        // (Still good for going back further into the pass.)
        sess.rec = Some(rec);
    }

    /// `w2(act(w1 x))` over `t` rows into `y`.
    fn mlp_forward(&self, m: &Mlp, x: &[f32], t: usize, y: &mut [f32], hook: Option<&NeuronHook>, target: Target) {
        let _p = prof::phase(12, "feed-forward (dense, shared expert)");
        let (h, mi) = (self.cfg.dim, m.inter);
        let mut a = Scratch::new(t * mi);
        linear(&m.w1, mi, h, x, t, &mut a);
        let clamp = self.cfg.clamp;
        for_chunks(&mut a, mi, t > 1, |_, r| act(r, clamp));
        if let Some(k) = hook {
            k.apply(target, &mut a, mi);
        }
        linear(&m.w2, h, mi, &a, t, y);
    }

    /// The shared expert on the feed-forward's input `x`, plus the routed experts on the
    /// shortcut `sc`: its latent projection through each token's chosen experts, their weighted
    /// sum RMS-normed and projected back.
    #[allow(clippy::too_many_arguments)]
    fn moe_forward(&self, block: usize, m: &Moe, x: &[f32], sc: &[f32], t: usize, y: &mut [f32], hook: Option<&NeuronHook>) {
        self.moe_forward_runs(block, m, x, sc, t, &[t], y, hook)
    }

    /// [`Self::moe_forward`] over the rows of several sessions' passes (`runs`: their
    /// lengths, `t` in all). Where a device computes every routed expert a row at a time
    /// ([`Self::experts_by_rows`]) the experts run over all the rows at once; else each
    /// pass's experts run as in its own pass, since how an expert is computed on the host
    /// follows from how many of a pass's tokens chose it.
    #[allow(clippy::too_many_arguments)]
    fn moe_forward_runs(
        &self,
        block: usize,
        m: &Moe,
        x: &[f32],
        sc: &[f32],
        t: usize,
        runs: &[usize],
        y: &mut [f32],
        hook: Option<&NeuronHook>,
    ) {
        self.mlp_forward(&m.shared, x, t, y, hook.filter(|k| k.edits(Target::Shared)), Target::Shared);
        let hook = hook.filter(|k| k.experts());
        let _p = prof::phase(10, "routed experts (router, latent projections, experts)");
        let lat = if runs.len() < 2 || self.experts_by_rows(m) {
            self.routed(block, m, sc, t, hook)
        } else {
            let mut lat = Vec::with_capacity(t * self.cfg.moe.latent);
            let mut r0 = 0;
            for &n in runs {
                lat.extend(self.routed(block, m, &sc[r0 * self.cfg.dim..(r0 + n) * self.cfg.dim], n, hook));
                r0 += n;
            }
            lat
        };
        let (h, l) = (self.cfg.dim, self.cfg.moe.latent);
        let mut r = Scratch::new(t * h);
        linear(&m.up, h, l, &lat, t, &mut r);
        add_inplace(y, &r);
    }

    /// Experts read in place on the rows that chose them, a row at a time (a release's:
    /// [`packed_products`]; a GGUF file's on a device: [`ggml_products`]): `rows[e]` are
    /// expert `e`'s tokens and routing weights, `lat` the latent inputs (`[t, latent]`); each
    /// token's weighted outputs are added to its row of `y`, its experts in the order of the
    /// file.
    fn packed_rows(&self, m: &Moe, rows: &[Vec<(usize, f32)>], lat: &[f32], hook: Option<&NeuronHook>, y: &mut [f32]) {
        let _p = prof::phase(11, "experts read in place");
        let (f, l) = (self.cfg.moe.hidden, self.cfg.moe.latent);
        // Job `j`: expert `used[j]` on rows `off[j]..off[j + 1]` of the gathered inputs.
        let used: Vec<usize> = (0..rows.len()).filter(|&e| !rows[e].is_empty()).collect();
        let mut off = Vec::with_capacity(used.len() + 1);
        off.push(0usize);
        for &e in &used {
            off.push(off[off.len() - 1] + rows[e].len());
        }
        let n = off[used.len()];
        // The latent input is dead after the first projection. The second
        // writes a full row of the same width, so it can use the same space.
        let mut contributions = Vec::new();
        let mut io = if n * l >= 1 << 18 {
            let mut src = Vec::with_capacity(n);
            contributions.resize_with(y.len() / l, || Vec::with_capacity(self.cfg.moe.top_k));
            for &e in &used {
                for &(ti, w) in &rows[e] {
                    contributions[ti].push((src.len(), w));
                    src.push(ti);
                }
            }
            let mut io = crate::kernels::Scratch::new(n * l);
            for_chunks(&mut io, l, true, |i, row| {
                let ti = src[i];
                row.copy_from_slice(&lat[ti * l..(ti + 1) * l]);
            });
            io
        } else {
            let mut io = Vec::with_capacity(n * l);
            for &e in &used {
                for &(ti, _) in &rows[e] {
                    io.extend_from_slice(&lat[ti * l..(ti + 1) * l]);
                }
            }
            crate::kernels::Scratch::from_vec(io)
        };
        let products = |which: usize, n_out: usize, n_in: usize, x: &mut [f32], y: &mut [f32]| {
            if m.packed.is_empty() {
                let ls: Vec<&Lin> = used.iter().map(|&e| &[&m.w1, &m.w2][which][e]).collect();
                ggml_products(&ls, &off, n_out, n_in, x, y);
            } else {
                let w: Vec<Packed> = used.iter().map(|&e| m.packed[e][which]).collect();
                packed_products(&w, &off, (n_out, n_in), x, y, self.lockable(), None);
            }
        };
        self.prelock();
        let mut a = crate::kernels::Scratch::new(n * f);
        let clamp = self.cfg.clamp;
        if n * f >= 1 << 22
            && used.len() >= 2
            && hook.is_none()
            && self.lockable()
            && m.packed.first().is_some_and(|w| packed_on_device(&w[0]))
        {
            let weights: Vec<_> = used.iter().map(|&e| m.packed[e]).collect();
            packed_groups(&weights, &off, &mut io, &mut a, clamp, true);
        } else {
            products(0, f, l, &mut io, &mut a);
            for_chunks(&mut a, f, true, |_, r| act(r, clamp));
            if let Some(k) = hook {
                for (j, &e) in used.iter().enumerate().filter(|(_, e)| k.edits(Target::Expert(**e))) {
                    let src: Vec<usize> = rows[e].iter().map(|r| r.0).collect();
                    k.apply_rows(Target::Expert(e), &mut a[off[j] * f..off[j + 1] * f], f, &src);
                }
            }
            products(1, l, f, &mut a, &mut io);
        }
        if !contributions.is_empty() {
            // Independent output rows can be summed in parallel. The
            // gather above recorded their contributions in file order.
            for_chunks(y, l, true, |ti, row| {
                for &(i, w) in &contributions[ti] {
                    axpy(row, w, &io[i * l..(i + 1) * l]);
                }
            });
            return;
        }
        for (j, &e) in used.iter().enumerate() {
            for (i, &(ti, w)) in rows[e].iter().enumerate() {
                axpy(&mut y[ti * l..(ti + 1) * l], w, &io[(off[j] + i) * l..(off[j] + i + 1) * l]);
            }
        }
    }

    /// The routed experts' output in the latent space, RMS-normed (`[t, latent]`), for the
    /// routed input `sc` (`[t, dim]`).
    fn routed(&self, block: usize, m: &Moe, sc: &[f32], t: usize, hook: Option<&NeuronHook>) -> Vec<f32> {
        self.routed_from(block, m, sc, None, t, hook)
    }

    /// [`Self::routed`], with `lat` the shortcut's projection to the experts' latent space
    /// where the caller has it already (a step on a Metal device, whose products are the
    /// device's).
    fn routed_from(&self, block: usize, m: &Moe, sc: &[f32], lat: Option<Vec<f32>>, t: usize, hook: Option<&NeuronHook>) -> Vec<f32> {
        let c = &self.cfg;
        let (h, mc) = (c.dim, &c.moe);
        let (ne, f, l) = (mc.experts, mc.hidden, mc.latent);
        let mut logits = Scratch::new(t * ne);
        crate::moe::router_logits(&m.router, sc, h, t, &mut logits);
        let select = |lg: &[f32]| route(lg, &m.bias, mc.top_k, mc.scale, mc.bias_on_logits);
        let routes: Vec<Vec<(usize, f32)>> = if t >= 32 && logits.len() >= 1 << 14 {
            // A large prompt can select its rows independently. Keep
            // each token's sigmoid scores, tie breaks and sums unchanged.
            let mut routes = vec![Vec::new(); t];
            let dst = SendSel(routes.as_mut_ptr());
            crate::pool::run(t.div_ceil(4), &|i| {
                for r in 4 * i..(4 * i + 4).min(t) {
                    let row = select(&logits[r * ne..(r + 1) * ne]);
                    // SAFETY: each task owns its four rows until run returns.
                    unsafe { *dst.get().add(r) = row };
                }
            });
            routes
        } else {
            logits.chunks(ne).map(select).collect()
        };
        if let Some(s) = &self.stream {
            // (Weight streaming reads the experts a pass routes to before they run.)
            let mut used: Vec<usize> = routes.iter().flatten().map(|r| r.0).collect();
            used.sort_unstable();
            used.dedup();
            let _p = prof::phase(9, "expert reads");
            // (The multi-token prediction head is no streaming unit: its experts page in.)
            if block != usize::MAX {
                s.need_parts(block, &used);
            }
        }
        let lat = lat.unwrap_or_else(|| {
            let mut lat = vec![0f32; t * l];
            linear(&m.down, l, h, sc, t, &mut lat);
            lat
        });
        // A prompt's pass on a Metal device that reads the release's experts in place: each
        // token through its experts with the kernels of the steps (`mistral5_gpu.rs`).
        #[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64"))]
        if !m.packed.is_empty()
            && t > decode_max_tokens()
            && hook.is_none()
            && let Some(y) = self.dev_routed(block, &routes, &lat, t)
        {
            return y;
        }
        let mut y = vec![0f32; t * l];
        let in_place = !m.packed.is_empty() || self.ggml_on_device(m);
        if in_place && (t <= decode_max_tokens() || self.experts_by_rows(m)) {
            // Each expert in file order on the tokens that chose it, in steps
            // and verification or throughout the prompt on a device reading all
            // experts in place. A row's products do not depend on its neighbors and
            // a token adds its experts in that same order whatever the pass, so a pass's
            // tokens have the bits of their one-token steps.
            let mut rows: Vec<Vec<(usize, f32)>> = vec![Vec::new(); ne];
            for (ti, r) in routes.iter().enumerate() {
                for &(e, w) in r {
                    rows[e].push((ti, w));
                }
            }
            self.packed_rows(m, &rows, &lat, hook, &mut y);
        } else if t <= decode_max_tokens()
            && hook.is_none()
            && crate::moe::routed_decode(&m.w1, &m.w2, &lat, &routes, (l, f), &mut y, |row| act(row, c.clamp))
        {
            // CPU GGUF and repacked experts have already added their rows.
        } else if t <= decode_max_tokens() {
            // Decode, and the few tokens of a drafting round's verification, a token at a time
            // (the bits of a one-token step): every chosen expert sees the same row, so the
            // first matmuls run as one batch.
            for (ti, r) in routes.iter().enumerate() {
                let (lat, y) = (&lat[ti * l..(ti + 1) * l], &mut y[ti * l..(ti + 1) * l]);
                let mut a = vec![vec![0f32; f]; r.len()];
                let mut jobs: Vec<(&Lin, usize, &mut [f32])> =
                    r.iter().zip(a.iter_mut()).map(|(&(e, _), o)| (&m.w1[e], f, &mut o[..])).collect();
                crate::model::linear_multi(&mut jobs, l, lat, 1);
                let mut o = vec![0f32; l];
                for (&(e, w), a) in r.iter().zip(a.iter_mut()) {
                    act(a, c.clamp);
                    if let Some(k) = hook {
                        k.apply_rows(Target::Expert(e), a, f, &[ti]);
                    }
                    crate::model::linear(&m.w2[e], l, f, a, 1, &mut o);
                    axpy(y, w, &o);
                }
            }
        } else {
            // Each expert's tokens gathered into one compact segment, all
            // experts as one grouped matmul per projection.
            let mut count = vec![0usize; ne];
            for r in &routes {
                for &(e, _) in r {
                    count[e] += 1;
                }
            }
            // Experts read in place that few tokens chose take the row kernel: a tile of the
            // GEMM would decode the whole expert for them and multiply its padding.
            // A pass that uses the row kernel for every expert took the
            // same path as a step above.
            let sparse = |e: usize| !m.packed.is_empty() && count[e] <= SPARSE_ROWS;
            if (0..ne).any(|e| count[e] > 0 && sparse(e)) {
                let mut rows: Vec<Vec<(usize, f32)>> = vec![Vec::new(); ne];
                for (ti, r) in routes.iter().enumerate() {
                    for &(e, w) in r.iter().filter(|r| sparse(r.0)) {
                        rows[e].push((ti, w));
                    }
                }
                self.packed_rows(m, &rows, &lat, hook, &mut y);
            }
            let mut segs = Vec::with_capacity(ne);
            let mut rows = 0;
            for (e, &n) in count.iter().enumerate() {
                let len = if sparse(e) { 0 } else { n };
                segs.push((rows, len));
                rows += len;
            }
            let mut fill: Vec<usize> = segs.iter().map(|s| s.0).collect();
            let mut src = vec![usize::MAX; rows];
            let slot: Vec<Vec<(usize, f32)>> = routes
                .iter()
                .enumerate()
                .map(|(ti, r)| {
                    r.iter()
                        .filter(|r| !sparse(r.0))
                        .map(|&(e, w)| {
                            let i = fill[e];
                            fill[e] += 1;
                            src[i] = ti;
                            (i, w)
                        })
                        .collect()
                })
                .collect();
            let mut xs = vec![0f32; rows * l];
            for_chunks(&mut xs, l, true, |i, row| {
                row.copy_from_slice(&lat[src[i] * l..(src[i] + 1) * l]);
            });
            // (A release's experts read in place: decoded beside the products.)
            let grouped = |which: usize, n_out: usize, n_in: usize, x: &[f32], y: &mut [f32]| {
                if x.is_empty() {
                    // (Every expert of the pass on the row kernel.)
                } else if m.packed.is_empty() {
                    let ws: Vec<&Lin> = [&m.w1, &m.w2][which].iter().collect();
                    linear_grouped(&ws, &segs, n_out, n_in, x, y);
                } else {
                    let ms: Vec<PackedMat> = m.packed.iter().map(|p| PackedMat { p: p[which], n_out, n_in }).collect();
                    matmul_quant_grouped(&ms.iter().collect::<Vec<_>>(), &segs, x, y);
                }
            };
            let mut a = vec![0f32; rows * f];
            grouped(0, f, l, &xs, &mut a);
            let clamp = c.clamp;
            for_chunks(&mut a, f, true, |_, r| act(r, clamp));
            if let Some(k) = hook {
                for (e, &(s0, len)) in segs.iter().enumerate() {
                    if k.edits(Target::Expert(e)) {
                        k.apply_rows(Target::Expert(e), &mut a[s0 * f..(s0 + len) * f], f, &src[s0..s0 + len]);
                    }
                }
            }
            let mut o = vec![0f32; rows * l];
            grouped(1, l, f, &a, &mut o);
            for_chunks(&mut y, l, true, |ti, yr| {
                for &(i, w) in &slot[ti] {
                    axpy(yr, w, &o[i * l..(i + 1) * l]);
                }
            });
        }
        rmsnorm_f32w_rows_inplace(&mut y, l, &m.norm, c.norm_eps);
        y
    }

    /// Tests and reports: whether the steps run as command buffers of the family's own on a
    /// Metal device (`mistral5_gpu.rs`), and then whether the routed experts are the
    /// device's too (read where the file has them) rather than the host's beside it. None
    /// where the steps are the host's.
    #[doc(hidden)]
    pub fn metal_steps(&self) -> Option<bool> {
        #[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64"))]
        return self.dev_experts();
        #[allow(unreachable_code)]
        None
    }

    /// Where the steps run as command buffers of the family's own on a Metal device: what
    /// runs there and where the routed experts are computed, with the reason, for the load's
    /// report (the steps are built by this call). None where the steps are the host's.
    pub fn metal_note(&self) -> Option<String> {
        #[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64"))]
        return self.dev_note();
        #[allow(unreachable_code)]
        None
    }

    /// Tests: gives the routed experts a Metal device kept in memory back to the system, as
    /// memory pressure does, or with `back` has the device take them again as when memory is
    /// free again. Whether the device has them afterwards.
    #[doc(hidden)]
    pub fn metal_give_back(&self, back: bool) -> bool {
        #[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64"))]
        return self.dev_give_back(back);
        #[allow(unreachable_code)]
        {
            let _ = back;
            false
        }
    }

    /// Whether the experts' pages may be locked in memory for a device to read them in place:
    /// not when the checkpoint is streamed from storage or was larger than the memory there
    /// was at the load.
    fn lockable(&self) -> bool {
        self.stream.is_none() && self.fits_memory
    }

    /// Whether a prompt's long passes compute every routed expert of `m` on the rows that
    /// chose it, on a device that reads the experts where the host has them: a release's
    /// ([`packed_on_device`]), and a GGUF file's ([`Self::ggml_on_device`]) with
    /// `OXINFER_MISTRAL5_DEVICE_EXPERTS=all`. A row's products then do not depend on the
    /// rows beside it.
    fn experts_by_rows(&self, m: &Moe) -> bool {
        match m.packed.is_empty() {
            false => self.lockable() && packed_on_device(&m.packed[0][0]),
            true => device_experts() == DeviceExperts::All && self.ggml_on_device(m),
        }
    }

    /// Whether the routed experts of `m`, a GGUF file's ggml matrices, are computed by the
    /// device where the host has them ([`ggml_products`]): where a step's products go there
    /// ([`device_steps`]), the device reads the host's memory and has a matvec of their
    /// format, and their pages may be locked ([`Self::lockable`]); not with
    /// `OXINFER_MISTRAL5_DEVICE_EXPERTS=0`. Each row is then a float32 product of the stored
    /// values, as the trunk's steps are there, where the host's kernels round the
    /// activations to int8.
    fn ggml_on_device(&self, m: &Moe) -> bool {
        if !m.packed.is_empty() || !self.lockable() || device_experts() == DeviceExperts::Off || !device_steps() {
            return false;
        }
        let (Some(be), Some(a), Some(b)) = (crate::gpu::active(), m.w1.first(), m.w2.first()) else {
            return false;
        };
        // (Every expert as the kernels read them: whole 32-value blocks from an address the
        // file's alignment gives, of one format a projection.)
        let fits = |ls: &[Lin], first: &Lin| {
            let Some((kind, n_in)) = ggml_matrix(first).map(|g| (g.kind, g.n_in)) else {
                return false;
            };
            be.takes_inplace(kind, n_in)
                && ls.iter().all(|l| {
                    ggml_matrix(l).is_some_and(|g| g.kind == kind && g.n_in == n_in && (g.data.as_ptr() as usize).is_multiple_of(32))
                })
        };
        fits(&m.w1, a) && fits(&m.w2, b)
    }

    /// The memory of every routed expert a device may read where the host has it (address,
    /// length): a release's codes and scales, a GGUF file's rows; the head's mixture too.
    fn expert_mem(&self) -> Vec<(usize, usize)> {
        let mut v = Vec::new();
        let moes = self
            .layers
            .iter()
            .filter_map(|l| match &l.ffn {
                Ffn::Moe(m, ..) => Some(m),
                _ => None,
            })
            .chain(self.mtp.as_ref().map(|h| &h.moe));
        for m in moes {
            for p in m.packed.iter().flatten() {
                v.extend(p.mem_ranges());
            }
            if m.packed.is_empty() {
                v.extend(
                    m.w1.iter()
                        .chain(&m.w2)
                        .filter_map(ggml_matrix)
                        .map(|g| (g.data.as_ptr() as usize, g.data.len())),
                );
            }
        }
        v
    }

    /// Starts, once, a thread that locks the experts' memory for the device ahead of their
    /// first use ([`crate::gpu::Backend::lock_inplace`], a few experts a call, in the order of
    /// the file), where a device reads them in place and the system could give twice their
    /// size ([`crate::platform::memory_headroom`]: locked pages are not given back under
    /// pressure). Check that the remaining experts still fit in half the headroom before
    /// each group. Elsewhere, and with `OXINFER_MISTRAL5_PRELOCK=0`, each expert is locked
    /// at its first use. An expert a request reaches first is locked by that request. The
    /// thread ends with the model.
    fn prelock(&self) {
        // A CPU self-check may be the first caller. Leave the decision
        // to a pass that can actually use device experts.
        if !device_steps() || device_experts() == DeviceExperts::Off {
            return;
        }
        self.prelock.get_or_init(|| {
            static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if !*ON.get_or_init(|| std::env::var("OXINFER_MISTRAL5_PRELOCK").map_or(true, |v| v.trim() != "0")) || !self.lockable() {
                return None;
            }
            let be = crate::gpu::active()?;
            if !self.layers.iter().any(|l| match &l.ffn {
                Ffn::Moe(m, ..) if m.packed.is_empty() => self.ggml_on_device(m),
                Ffn::Moe(..) => be.takes_packed(),
                _ => false,
            }) {
                return None;
            }
            let ranges = self.expert_mem();
            let bytes: u64 = ranges.iter().map(|r| r.1 as u64).sum();
            if ranges.is_empty() || !be.can_prelock(bytes) || be.inplace_headroom().is_none_or(|h| h / 2 < bytes) {
                return None;
            }
            let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let flag = stop.clone();
            let thread = std::thread::Builder::new()
                .name("oxinfer-prelock".into())
                .spawn(move || {
                    prelock_ranges(
                        &ranges,
                        bytes,
                        || be.inplace_headroom(),
                        |part| !flag.load(std::sync::atomic::Ordering::Relaxed) && be.lock_inplace(part),
                    );
                })
                .ok()?;
            Some(Prelock {
                stop,
                thread: Some(thread),
            })
        });
    }

    /// Index keys of one pass, before each row goes to its session's cache.
    fn index_keys(&self, ix: &Indexer, xa: &[f32], t: usize) -> Scratch {
        let (h, d) = (self.cfg.dim, ix.cfg.dim);
        let mut k = Scratch::new(t * d);
        linear(&ix.k, d, h, xa, t, &mut k);
        crate::mistral4::layer_norm_rows(&mut k, d, &ix.k_norm_w, &ix.k_norm_b, ix.cfg.eps);
        k
    }

    /// The queries and head weights for the rows that need to select.
    /// The weights use the inputs before their in-place normalization.
    fn index_queries(&self, ix: &Indexer, xr: &mut [f32], n: usize) -> (Scratch, Scratch) {
        let (h, ni, d) = (self.cfg.dim, ix.cfg.heads, ix.cfg.dim);
        let mut w = Scratch::new(n * ni);
        linear(&ix.w, ni, h, xr, n, &mut w);
        scale_inplace(&mut w, ((ni * d) as f32).powf(-0.5));
        crate::mistral4::layer_norm_rows(xr, h, &ix.q_norm_w, &ix.q_norm_b, ix.cfg.eps);
        let mut q = Scratch::new(n * ni * d);
        linear(&ix.q, ni * d, h, xr, n, &mut q);
        (q, w)
    }

    fn log_selection(pos: usize, chosen: &[u32]) {
        if let Some(log) = SELECTIONS.lock().unwrap_or_else(|p| p.into_inner()).as_mut() {
            log.push((pos, chosen.to_vec()));
        }
    }

    /// The positions each of the `t` tokens attends to: None while a token sees at most `topk`
    /// positions (all of them), else the `topk` its indexer scores highest, in order. Appends
    /// the tokens' indexer keys to the cache first (so `cache.aux()` holds one per position).
    fn select(&self, ix: &Indexer, xa: &[f32], t: usize, start: usize, cache: &mut LayerCache) -> Vec<Option<Vec<u32>>> {
        let h = self.cfg.dim;
        let (ni, d, topk) = (ix.cfg.heads, ix.cfg.dim, ix.cfg.topk);
        let k = self.index_keys(ix, xa, t);
        cache.aux_push(&k, d);
        let mut sel: Vec<Option<Vec<u32>>> = vec![None; t];
        // Only a contiguous suffix of the pass can see more than
        // topk positions. Copy it once for the in-place query norm.
        let skip = topk.saturating_sub(start).min(t);
        let n = t - skip;
        if n == 0 {
            return sel;
        }
        let mut xr = Scratch::new(n * h);
        xr.copy_from_slice(&xa[skip * h..t * h]);
        let (q, w) = self.index_queries(ix, &mut xr, n);
        let _timer = prof::start(Cat::Attention);
        let counts: Vec<usize> = (start + skip + 1..=start + t).collect();
        for (row, chosen) in sel[skip..].iter_mut().zip(index_select(&q, &w, cache.aux(), d, ni, &counts, topk)) {
            *row = Some(chosen);
        }
        if let Some(Some(last)) = sel.last() {
            Self::log_selection(start + t - 1, last);
        }
        sel
    }

    /// Causal multi-query attention without positions over `xa` (`[t, H]`) into `out`, over the
    /// indexer's choice of positions past `topk`.
    ///
    /// `seqs`: the pass's rows as runs of consecutive tokens, each of one session (its length,
    /// its position before the pass and its cache). One run of `t` is a prompt's pass; several
    /// of one token are a batched step, whose projections read the weights once for all.
    fn attn_forward(&self, a: &Attn, xa: &[f32], t: usize, seqs: &mut [(usize, usize, &mut LayerCache)], out: &mut [f32]) {
        let _p = prof::phase(14, "attention blocks (projections, indexer, attention)");
        let c = &self.cfg;
        let (h, nh, nkv, hd) = (c.dim, c.n_heads, c.n_kv_heads, c.head_dim);
        let mut q = scratch(t * nh * hd);
        let mut k = Scratch::new(t * nkv * hd);
        let mut v = Scratch::new(t * nkv * hd);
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
        let att = self.attn_mix(a, xa, q, &k, &v, t, seqs);
        linear(&a.o, h, nh * hd, &att, t, out);
    }

    /// What an attention block does between its projections and its output matrix: the
    /// queries `q` (`[t, heads * head_dim]`), keys and values (`[t, kv heads * head_dim]`) of
    /// the rows `xa`, over each run's cache and the positions its indexer chooses; the
    /// attention's output before the output matrix.
    #[allow(clippy::too_many_arguments)]
    fn attn_mix(
        &self,
        a: &Attn,
        xa: &[f32],
        q: Vec<f32>,
        k: &[f32],
        v: &[f32],
        t: usize,
        seqs: &mut [(usize, usize, &mut LayerCache)],
    ) -> Scratch {
        let c = &self.cfg;
        let (h, nh, nkv, hd) = (c.dim, c.n_heads, c.n_kv_heads, c.head_dim);
        // The shared attention kernels score with scale 1.
        let mut q = Scratch::from_vec(q);
        scale_inplace(&mut q, (hd as f32).powf(-0.5));
        let mut att = Scratch::zeroed(t * nh * hd);
        let mut r0 = 0;
        for (t, start, cache) in seqs.iter_mut() {
            let (t, start) = (*t, *start);
            let (q, k, v) = (
                &q[r0 * nh * hd..(r0 + t) * nh * hd],
                &k[r0 * nkv * hd..(r0 + t) * nkv * hd],
                &v[r0 * nkv * hd..(r0 + t) * nkv * hd],
            );
            let att = &mut att[r0 * nh * hd..(r0 + t) * nh * hd];
            let sel = self.select(&a.indexer, &xa[r0 * h..(r0 + t) * h], t, start, cache);
            // The tokens that see every position, then those that select: each part with the
            // kernels a pass of only such tokens takes.
            let dense = sel.iter().take_while(|s| s.is_none()).count();
            if dense > 0 {
                cache.push(&k[..dense * nkv * hd], &v[..dense * nkv * hd], dense);
                let (qd, od) = (&q[..dense * nh * hd], &mut att[..dense * nh * hd]);
                if dense >= 32 {
                    // The first chunk already has a separate GPU path.
                    if start == 0 || !device_attention(qd, cache, nh, dense, start, None, od) {
                        attention_prefill(qd, cache, nh, dense, start, None, None, od);
                    }
                } else {
                    attention(qd, cache, nh, dense, start, None, od);
                }
            }
            if dense < t {
                let n = t - dense;
                cache.push(&k[dense * nkv * hd..], &v[dense * nkv * hd..], n);
                let q = &q[dense * nh * hd..];
                let out = &mut att[dense * nh * hd..];
                let selected = &sel[dense..];
                let start = start + dense;
                if !device_attention(q, cache, nh, n, start, Some(selected), out) {
                    crate::qwen4exp::attention_sel(q, cache, nh, n, start, selected, out);
                }
            }
            r0 += t;
        }
        debug_assert_eq!(r0, t);
        att
    }

    /// The Gated DeltaProduct mixer over `xa` (`[t, H]`) into `out`, updating each run's
    /// convolution inputs and heads' states (`seqs`: the pass's rows as runs of consecutive
    /// tokens, see [`Self::attn_forward`]).
    fn gdp_forward(&self, m: &Gdp, xa: &[f32], t: usize, seqs: &mut [GdpSeq], out: &mut [f32]) {
        let _p = prof::phase(13, "recurrent blocks (projections, convolutions, scan)");
        let c = &self.cfg;
        let g = &c.gdp;
        let (h, nh, r, dk, dv) = (c.dim, g.heads, g.householder, g.qk_dim, g.v_dim);
        let inner = g.inner();
        let (nq, nk, nv) = (nh * dk, nh * r * dk, nh * r * dv);
        let mut q = crate::kernels::Scratch::new(t * nq);
        let mut k = crate::kernels::Scratch::new(t * nk);
        let mut v = crate::kernels::Scratch::new(t * nv);
        let mut gate = crate::kernels::Scratch::new(t * inner);
        let mut decay = crate::kernels::Scratch::new(t * nh);
        let mut beta = crate::kernels::Scratch::new(t * nh * r);
        linear_multi(
            &mut [
                (&m.q, nq, &mut q[..]),
                (&m.k, nk, &mut k[..]),
                (&m.v, nv, &mut v[..]),
                (&m.gate, inner, &mut gate[..]),
                (&m.decay, nh, &mut decay[..]),
                (&m.beta, nh * r, &mut beta[..]),
            ],
            h,
            xa,
            t,
        );
        let z = self.gdp_mix(m, [&q, &k, &v, &gate, &decay, &beta], t, seqs);
        linear(&m.out, h, inner, &z, t, out);
    }

    /// What a recurrent block does between its projections and its output matrix: the
    /// convolution over `q | k | v`, the recurrence and the gated norm of each run, from the
    /// projections `p` (`q`, `k`, `v`, `gate`, `decay`, `beta`, `[t, _]` each); the block's
    /// output before the output matrix (`[t, inner]`).
    fn gdp_mix(&self, m: &Gdp, p: [&[f32]; 6], t: usize, seqs: &mut [GdpSeq]) -> Scratch {
        let [q, k, v, gate, decay, beta] = p;
        let c = &self.cfg;
        let g = &c.gdp;
        let (nh, r, dk, dv, kn) = (g.heads, g.householder, g.qk_dim, g.v_dim, g.kernel);
        let (ch, inner) = (g.channels(), g.inner());
        let (nq, nk, nv) = (nh * dk, nh * r * dk, nh * r * dv);
        let eps = c.norm_eps;
        let mut z = Scratch::new(t * inner);
        let mut r0 = 0;
        for sq in seqs.iter_mut() {
            let t = sq.n;
            let (q, k, v) = (&q[r0 * nq..(r0 + t) * nq], &k[r0 * nk..(r0 + t) * nk], &v[r0 * nv..(r0 + t) * nv]);
            let (gate, decay, beta) = (
                &gate[r0 * inner..(r0 + t) * inner],
                &decay[r0 * nh..(r0 + t) * nh],
                &beta[r0 * nh * r..(r0 + t) * nh * r],
            );
            let (conv, state) = (&mut *sq.conv, &mut *sq.state);
            let _timer = prof::start(Cat::Attention);
            // Read the projections directly after the history. Joining
            // them into a second sequence costs 33 MiB per block on Nano
            // at 512 tokens. Only the history and a rewind record need
            // concatenated rows.
            let history = kn - 1;
            let copy_row = |ti: usize, row: &mut [f32]| {
                row[..nq].copy_from_slice(&q[ti * nq..(ti + 1) * nq]);
                row[nq..nq + nk].copy_from_slice(&k[ti * nk..(ti + 1) * nk]);
                row[nq + nk..].copy_from_slice(&v[ti * nv..(ti + 1) * nv]);
            };
            let mut mixed = crate::kernels::Scratch::new(t * ch);
            if kn == 4 {
                gdp_conv4(&mut mixed, conv, [q, k, v], [nq, nk, nv], &m.conv_w);
            } else {
                for_chunks(&mut mixed, ch, t > 1, |ti, row| {
                    row.fill(0.0);
                    for j in 0..kn {
                        let w = &m.conv_w[j * ch..(j + 1) * ch];
                        let mut add = |offset: usize, src: &[f32]| {
                            let o = &mut row[offset..offset + src.len()];
                            for ((y, &x), &a) in o.iter_mut().zip(src).zip(&w[offset..]) {
                                *y += a * x;
                            }
                        };
                        let i = ti + j;
                        if i < history {
                            add(0, &conv[i * ch..(i + 1) * ch]);
                        } else {
                            let i = i - history;
                            add(0, &q[i * nq..(i + 1) * nq]);
                            add(nq, &k[i * nk..(i + 1) * nk]);
                            add(nq + nk, &v[i * nv..(i + 1) * nv]);
                        }
                    }
                    for o in row.iter_mut() {
                        *o = silu(*o);
                    }
                });
            }
            if let Some(rec) = sq.rec.as_deref_mut() {
                rec.s0 = state.to_vec();
                rec.conv0 = conv.to_vec();
                rec.raw.resize(t * ch, 0.0);
                for_chunks(&mut rec.raw, ch, t > 1, copy_row);
                rec.mixed = mixed.clone();
                rec.decay = decay.to_vec();
                rec.beta = beta.to_vec();
            }
            let keep = t.min(history);
            conv.copy_within(keep * ch.., 0);
            for (i, row) in conv[(history - keep) * ch..].chunks_mut(ch).enumerate() {
                copy_row(t - keep + i, row);
            }
            let mut y = crate::kernels::Scratch::new(nh * t * dv);
            self.gdp_scan(m, &mixed, decay, beta, t, state, Some(&mut y));
            // Gated, RMS-normed per head: [heads][t][dv] -> [t][inner].
            for_chunks(&mut z[r0 * inner..(r0 + t) * inner], inner, t > 1, |ti, row| {
                let gt = &gate[ti * inner..(ti + 1) * inner];
                for hh in 0..nh {
                    for p in 0..dv {
                        row[hh * dv + p] = y[(hh * t + ti) * dv + p] * silu(gt[hh * dv + p]);
                    }
                }
                for (grp, w) in row.chunks_mut(dv).zip(m.norm.chunks(dv)) {
                    let rs = 1.0 / (dot(grp, grp) / dv as f32 + eps).sqrt();
                    for (x, &wn) in grp.iter_mut().zip(w) {
                        *x = *x * rs * wn;
                    }
                }
            });
            r0 += t;
        }
        debug_assert_eq!(r0, t);
        z
    }

    /// The recurrence of a recurrent block over `t` tokens, head by head: `mixed` is `q | k |
    /// v` after the convolution (`[t, channels]`), `decay` and `beta` the projections of the
    /// decay and of the updates' strengths. Updates `state`; with `y` (`[heads][t][v_dim]`)
    /// also reads each token's output.
    #[allow(clippy::too_many_arguments)]
    fn gdp_scan(&self, m: &Gdp, mixed: &[f32], decay: &[f32], beta: &[f32], t: usize, state: &mut [f32], y: Option<&mut [f32]>) {
        let g = &self.cfg.gdp;
        let (nh, r, dk, dv) = (g.heads, g.householder, g.qk_dim, g.v_dim);
        let ch = g.channels();
        let (nq, nk) = (nh * dk, nh * r * dk);
        // Where update `j` of head `hh` sits among a token's keys, values or strengths: head
        // first as stored by Mistral, update first in a GGUF file.
        let update_major = self.cfg.update_major;
        let at = move |hh: usize, j: usize| if update_major { j * nh + hh } else { hh * r + j };
        // The recurrence, head by head over the tokens.
        let qs = (dk as f32).powf(-0.5);
        let mut y = y;
        static DEVICE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if t >= 32
            && (r, dk, dv) == (3, 128, 64)
            && let Some(out) = y.as_deref_mut()
            && *DEVICE.get_or_init(|| std::env::var("OXINFER_MISTRAL5_DEVICE_GDP").map_or(true, |v| v.trim() != "0"))
            && let Some(be) = crate::gpu::active()
            && be.takes_gdp_scan()
        {
            // Keep the exponentials and normalizations on the host so
            // the device uses the same factors as the CPU recurrence.
            let mut factors = crate::kernels::Scratch::new(t * nh * 8);
            for_chunks(&mut factors, nh * 8, true, |ti, f| {
                let row = &mixed[ti * ch..(ti + 1) * ch];
                for (hh, f) in f.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                    let mut lg = m.a[hh] * softplus(decay[ti * nh + hh] + m.dt_bias[hh]);
                    if let Some(lo) = g.decay_min {
                        lg = lg.max(lo);
                    }
                    f[0] = lg.exp();
                    for j in 0..3 {
                        let u = at(hh, j);
                        let k = &row[nq + u * dk..nq + (u + 1) * dk];
                        f[1 + j] = sigmoid(beta[ti * nh * r + u]);
                        f[4 + j] = 1.0 / (dot(k, k) + 1e-6).sqrt();
                    }
                    let q = &row[hh * dk..(hh + 1) * dk];
                    f[7] = qs / (dot(q, q) + 1e-6).sqrt();
                }
            });
            if be.gdp_scan(mixed, &factors, t, update_major, state, out) {
                return;
            }
        }
        let reads = y.is_some();
        let mut none = vec![0f32; if reads { 0 } else { nh }];
        let (y, per) = match y {
            Some(y) => (y, t * dv),
            None => (&mut none[..], 1),
        };
        let sp = SendPtr(state.as_mut_ptr());
        for_chunks(y, per, true, |hh, yh| {
            // SAFETY: each head has its own state block.
            let st = unsafe { std::slice::from_raw_parts_mut(sp.get().add(hh * dv * dk), dv * dk) };
            let nano = reads && (r, dk, dv) == (3, 128, 64);
            let mut kn_ = vec![0f32; if nano { 0 } else { dk }];
            for ti in 0..t {
                let row = &mixed[ti * ch..(ti + 1) * ch];
                let mut lg = m.a[hh] * softplus(decay[ti * nh + hh] + m.dt_bias[hh]);
                if let Some(lo) = g.decay_min {
                    lg = lg.max(lo);
                }
                let eg = lg.exp();
                if nano {
                    let updates = [at(hh, 0), at(hh, 1), at(hh, 2)];
                    let values = updates.map(|u| row[nq + nk + u * dv..nq + nk + (u + 1) * dv].try_into().unwrap());
                    let strengths = updates.map(|u| sigmoid(beta[ti * nh * r + u]));
                    let mut keys = [[0.0; 128]; 4];
                    for (j, dst) in keys.iter_mut().enumerate() {
                        let (i, scale) = if j < 3 { (nq + updates[j] * dk, 1.0) } else { (hh * dk, qs) };
                        let src = &row[i..i + dk];
                        let inv = scale / (dot(src, src) + 1e-6).sqrt();
                        for (o, &x) in dst.iter_mut().zip(src) {
                            *o = x * inv;
                        }
                    }
                    gdp_nano_step(st, &keys, values, eg, strengths, &mut yh[ti * dv..(ti + 1) * dv]);
                    continue;
                }
                for j in 0..r {
                    let u = at(hh, j);
                    let kj = &row[nq + u * dk..nq + (u + 1) * dk];
                    let vj = &row[nq + nk + u * dv..nq + nk + (u + 1) * dv];
                    let inv = 1.0 / (dot(kj, kj) + 1e-6).sqrt();
                    for (o, &x) in kn_.iter_mut().zip(kj) {
                        *o = x * inv;
                    }
                    let b = sigmoid(beta[ti * nh * r + u]);
                    for (p, s) in st.chunks_mut(dk).enumerate() {
                        if j == 0 {
                            scale_inplace(s, eg);
                        }
                        let d = (vj[p] - dot(s, &kn_)) * b;
                        axpy(s, d, &kn_);
                    }
                }
                if !reads {
                    continue;
                }
                let qh = &row[hh * dk..(hh + 1) * dk];
                let inv = qs / (dot(qh, qh) + 1e-6).sqrt();
                for (o, &x) in kn_.iter_mut().zip(qh) {
                    *o = x * inv;
                }
                for (p, s) in st.chunks(dk).enumerate() {
                    yh[ti * dv + p] = dot(s, &kn_);
                }
            }
        });
    }
}

/// One token of Nano's GDP recurrence on one head. As each state row
/// changes, accumulate its product with the next normalized key (and
/// finally the query). The eight sums, separate multiply and add, and
/// reduction order are the same as scale_inplace, dot and axpy.
fn gdp_nano_step(state: &mut [f32], keys: &[[f32; 128]; 4], values: [&[f32; 64]; 3], decay: f32, beta: [f32; 3], out: &mut [f32]) {
    #[inline(always)]
    fn rows<const R: usize>(
        state: &mut [f32],
        keys: &[[f32; 128]; 4],
        values: [&[f32; 64]; 3],
        decay: f32,
        beta: [f32; 3],
        out: &mut [f32],
    ) {
        for (g, group) in state.as_chunks_mut::<128>().0.as_chunks_mut::<R>().0.iter_mut().enumerate() {
            let mut d = [0.0; R];
            for j in 0..4 {
                let mut sums = [[0.0; 8]; R];
                for e in (0..128).step_by(8) {
                    for r in 0..R {
                        for i in 0..8 {
                            let s = &mut group[r][e + i];
                            if j == 0 {
                                *s *= decay;
                            } else {
                                *s += d[r] * keys[j - 1][e + i];
                            }
                            sums[r][i] += *s * keys[j][e + i];
                        }
                    }
                }
                for r in 0..R {
                    let p = g * R + r;
                    let sum: f32 = sums[r].iter().sum();
                    if j == 3 {
                        out[p] = sum;
                    } else {
                        d[r] = (values[j][p] - sum) * beta[j];
                    }
                }
            }
        }
    }

    debug_assert_eq!(state.len(), 128 * 64);
    debug_assert_eq!(out.len(), 64);
    #[cfg(target_arch = "x86_64")]
    if crate::kernels::simd::avx2() {
        #[target_feature(enable = "avx2")]
        unsafe fn avx2(state: &mut [f32], keys: &[[f32; 128]; 4], values: [&[f32; 64]; 3], decay: f32, beta: [f32; 3], out: &mut [f32]) {
            rows::<4>(state, keys, values, decay, beta, out);
        }
        // SAFETY: AVX2 was detected above.
        return unsafe { avx2(state, keys, values, decay, beta, out) };
    }
    #[cfg(target_arch = "aarch64")]
    rows::<4>(state, keys, values, decay, beta, out);
    #[cfg(not(target_arch = "aarch64"))]
    rows::<2>(state, keys, values, decay, beta, out);
}

impl crate::generate::TextLm for Mistral5Model<'_> {
    type Sess = Mistral5Session;
    fn new_session(&self) -> Mistral5Session {
        Mistral5Model::new_session(self)
    }
    fn hidden_size(&self) -> usize {
        self.cfg.dim
    }
    fn n_layers(&self) -> usize {
        self.cfg.blocks.len()
    }
    /// No decode plan on any device: the device computes matrix products of this model, a
    /// prompt's long passes as GEMMs (float32 on CUDA) and, on CUDA, the trunk's matrices
    /// of a one-token step (`device_steps`) and, where it reads the host's memory, a
    /// release's routed experts in both (`packed_products`); a load compares both.
    fn products_checked(&self) -> bool {
        true
    }
    fn device_weight_bytes(&self) -> Option<u64> {
        Some(self.device_bytes() as u64)
    }
    fn iv_state<'s>(&self, sess: &'s mut Mistral5Session) -> Option<&'s mut crate::intervene::State> {
        Some(&mut sess.iv)
    }
    fn session_len(&self, sess: &Mistral5Session) -> usize {
        sess.pos
    }
    fn forward_hidden_mm(&self, sess: &mut Mistral5Session, tokens: &[u32], mm: &[(usize, &[f32])]) -> Vec<f32> {
        Mistral5Model::forward_hidden_mm(self, sess, tokens, mm)
    }
    fn logits(&self, hidden: &[f32], t: usize) -> Vec<f32> {
        Mistral5Model::logits(self, hidden, t)
    }
    fn cuts_prompts(&self, _sess: &Mistral5Session) -> bool {
        true
    }
    /// A step's logits are those the engine takes after a prompt's own pass: the same
    /// output projection over the same hidden state ([`Mistral5Model::logits`]), a pass of
    /// one token being computed as a step is, alone or as a row
    /// (`mistral5::tests::batched_steps_are_the_sessions_own`).
    fn prompt_step_head(&self, _sess: &Mistral5Session) -> bool {
        true
    }
    /// With the other requests' prompt passes of its class that wait
    /// ([`Mistral5Model::run_class`], [`crate::batch::prompt_run`]).
    fn prompt_run(&self, sess: &mut Mistral5Session, tokens: &[u32]) -> Option<Vec<f32>> {
        let key = self.run_class(sess, tokens.len())?;
        crate::batch::prompt_run(self, sess, tokens, key)
    }
    fn forward_runs(&self, runs: &mut [(&mut Mistral5Session, &[u32])]) -> Vec<Vec<f32>> {
        Mistral5Model::forward_runs(self, runs)
    }
    /// The sessions' tokens as one pass ([`Mistral5Model::forward_rows`]): each row the bits
    /// of its session's own step, the weights read once for all.
    fn forward_batch(&self, sess: &mut [&mut Mistral5Session], tokens: &[u32]) -> Vec<Vec<f32>> {
        let hs = Mistral5Model::forward_rows(self, sess, tokens);
        let v = self.cfg.vocab_size;
        let per = rows_width();
        // The Metal step plan also has an exact eight-row head. Splitting
        // eight sessions into seven and one reads that matrix twice.
        #[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64"))]
        let per = per.max(self.dev_head_rows());
        let _wide = (per > decode_max_tokens()).then(|| crate::kernels::decode_max_scope(per));
        hs.chunks(per * self.cfg.dim)
            .flat_map(|rows| {
                let l = self.logits(rows, rows.len() / self.cfg.dim);
                l.chunks(v).map(<[f32]>::to_vec).collect::<Vec<_>>()
            })
            .collect()
    }
}

/// Runtime interventions (`crate::intervene`): see the module docs.
impl crate::intervene::Host for Mistral5Model<'_> {
    fn n_layers(&self) -> usize {
        self.cfg.blocks.len()
    }
    fn hidden(&self) -> usize {
        self.cfg.dim
    }
    fn mlp_inter(&self, layer: usize, target: Target) -> Option<usize> {
        match (&self.layers.get(layer)?.ffn, target) {
            (Ffn::Dense(m), Target::Mlp) => Some(m.inter),
            (Ffn::Moe(m, ..), Target::Shared) => Some(m.shared.inter),
            (Ffn::Moe(m, ..), Target::Expert(e)) if e < m.n_experts() => Some(self.cfg.moe.hidden),
            _ => None,
        }
    }
    /// The direction a neuron writes to the streams (before the write weights): a routed
    /// expert's goes through the latent norm's weights and `routed_expert_up_proj` (the norm's
    /// division, which depends on the token, is left out).
    fn down_column(&self, layer: usize, target: Target, n: usize) -> Vec<f32> {
        let h = self.cfg.dim;
        let mut y = vec![0f32; h];
        match (&self.layers[layer].ffn, target) {
            (Ffn::Moe(m, ..), Target::Expert(e)) => {
                let (f, l) = (self.cfg.moe.hidden, self.cfg.moe.latent);
                let mut one = vec![0f32; f];
                one[n] = 1.0;
                let mut lat = vec![0f32; l];
                match m.packed.get(e) {
                    Some(pk) => crate::ergo::mxfp4_linear(pk[1].codes, pk[1].scales, l, f, &one, 1, &mut lat),
                    None => crate::model::linear(&m.w2[e], l, f, &one, 1, &mut lat),
                }
                lat.iter_mut().zip(&m.norm).for_each(|(x, w)| *x *= w);
                crate::model::linear(&m.up, h, l, &lat, 1, &mut y);
            }
            (Ffn::Dense(m), _) | (Ffn::Moe(Moe { shared: m, .. }, ..), _) => {
                let mut one = vec![0f32; m.inter];
                one[n] = 1.0;
                crate::model::linear(&m.w2, h, m.inter, &one, 1, &mut y);
            }
            _ => panic!("block {layer} has no feed-forward"),
        }
        y
    }
}

/// What the command line's text loop needs of a model. The recurrent states go back only to a
/// checkpoint, which the callers that rewind take ([`Mistral5Session::cut_to`]).
impl crate::dspark::Target for Mistral5Model<'_> {
    fn forward_feats(
        &self,
        sess: &mut Mistral5Session,
        tokens: &[u32],
        mm: &[(usize, &[f32])],
        layers: &[usize],
        feats: &mut Vec<f32>,
    ) -> Vec<f32> {
        // (Recorded: a drafting round goes back inside its verification pass.)
        self.forward_pass(sess, tokens, mm, layers, feats, true)
    }
    /// A verification pass, in runs of at most [`decode_max_tokens`] tokens: each run is
    /// computed as its tokens' steps are (and so is its head), where one longer pass would go
    /// through the prompt's GEMMs, on the host or on a device, and round otherwise. A drafter
    /// that proposes more tokens than a short pass takes (prompt lookup with a device active)
    /// then still gives plain decoding's tokens, whatever it had seen before. The runs are one
    /// recorded pass to go back into. `fast` changes nothing: there is no faster pass.
    fn forward_verify(&self, sess: &mut Mistral5Session, tokens: &[u32], layers: &[usize], feats: &mut Vec<f32>, _fast: bool) -> Vec<f32> {
        let cap = decode_max_tokens().max(1);
        if tokens.len() <= cap || !layers.is_empty() {
            let hs = self.forward_pass(sess, tokens, &[], layers, feats, true);
            return self.logits(&hs, tokens.len());
        }
        let mut logits = Vec::with_capacity(tokens.len() * self.cfg.vocab_size);
        let mut whole: Option<Record> = None;
        for run in tokens.chunks(cap) {
            let hs = self.forward_pass(sess, run, &[], &[], &mut Vec::new(), true);
            logits.extend(self.logits(&hs, run.len()));
            let r = sess.rec.take().expect("a recorded pass");
            whole = Some(match whole {
                None => r,
                Some(mut w) => {
                    w.append(r);
                    w
                }
            });
        }
        sess.rec = whole;
        logits
    }
    fn embed_row(&self, token: u32, out: &mut [f32]) {
        Mistral5Model::embed_row(self, token, out)
    }
    fn head_raw(&self, hidden: &[f32], t: usize) -> Vec<f32> {
        self.logits(hidden, t)
    }
    fn vocab_size(&self) -> usize {
        self.cfg.vocab_size
    }
    fn truncate(&self, sess: &mut Mistral5Session, len: usize) {
        Mistral5Model::truncate(self, sess, len)
    }
    fn own_rounds<'s>(&'s self, sess: &'s mut Mistral5Session, stop: &[u32]) -> Option<Box<dyn crate::generate::RoundDecoder + 's>> {
        (self.mtp.is_some() && sess.mtp.is_some())
            .then(|| Box::new(MtpRounds::new(self, sess, stop)) as Box<dyn crate::generate::RoundDecoder + 's>)
    }
}

/// `params.json` (the keys [`Mistral5Config::from_json`] reads) of a llama.cpp `nemochonk`
/// header: a block without key-value heads is a recurrent one, its feed-forward a mixture when
/// it has an expert width, dense when it has a feed-forward width.
pub(crate) fn gguf_config(h: &crate::gguf::Header) -> Result<Value> {
    use crate::gguf::Value as G;
    let arch = h.arch();
    let get = |k: &str| h.get(&format!("{arch}.{k}"));
    let opt = |k: &str| get(k).and_then(G::as_u64);
    let need = |k: &str| opt(k).with_context(|| format!("GGUF metadata has no {arch}.{k}"));
    let optf = |k: &str| get(k).and_then(G::as_f64);
    let n = h.n_layers();
    let per_layer = |k: &str| -> Result<Vec<u64>> {
        match get(k) {
            Some(G::Array(a)) if a.len() >= n => Ok(a[..n].iter().map(|v| v.as_u64().unwrap_or(0)).collect()),
            Some(v) if v.as_u64().is_some() => Ok(vec![v.as_u64().unwrap(); n]),
            _ => bail!("GGUF {arch} has no per-layer {arch}.{k}"),
        }
    };
    let kv = per_layer("attention.head_count_kv")?;
    let ff = per_layer("feed_forward_length")?;
    let ffe = per_layer("expert_feed_forward_length")?;
    let pattern: String = (0..n)
        .map(|l| {
            let mixer = if kv[l] == 0 { "M" } else { "*" };
            let ffn = match (ffe[l] > 0, ff[l] > 0) {
                (true, _) => "E",
                (false, true) => "-",
                _ => "",
            };
            format!("{mixer}{ffn}")
        })
        .collect();
    // The fork's `mistral5` files name some keys otherwise, and keep Mistral's row order.
    let fork = arch == "mistral5";
    let heads = need("ssm.time_step_rank")?;
    let inner = need("ssm.inner_size")?;
    if heads == 0 || inner % heads != 0 || opt("ssm.group_count") != Some(heads) {
        bail!("GGUF {arch}: ssm.inner_size {inner} over ssm.time_step_rank {heads}");
    }
    let first = |v: &[u64]| v.iter().copied().find(|x| *x > 0).unwrap_or(0);
    Ok(serde_json::json!({
        "model_type": MODEL_TYPE,
        "gguf": true,
        "dim": need("embedding_length")?,
        "vocab_size": opt("vocab_size")
            .or_else(|| h.get("tokenizer.ggml.tokens").and_then(G::as_array).map(|a| a.len() as u64))
            .context("GGUF has no vocabulary size")?,
        "n_heads": need("attention.head_count")?,
        "n_kv_heads": first(&kv).max(1),
        "head_dim": need("attention.key_length")?,
        "hidden_dim": first(&ff),
        "norm_eps": optf("attention.layer_norm_rms_epsilon").unwrap_or(1e-5),
        "max_position_embeddings": opt("context_length").unwrap_or(1 << 20),
        "hybrid_layer_pattern": pattern,
        "update_major": !fork,
        "squared_relu_tanh_clamp_scale": optf("activation.relu_sqr_clamp").unwrap_or(16.0),
        "dsa": {
            "topk": need("attention.indexer.top_k")?,
            "n_heads": need("attention.indexer.head_count")?,
            "head_dim": need("attention.indexer.key_length")?,
            "norm_eps": optf("attention.layer_norm_epsilon").unwrap_or(1e-6),
        },
        "moe": {
            "num_experts": need("expert_count")?,
            "num_experts_per_tok": need("expert_used_count")?,
            "num_shared_experts": opt("expert_shared_count").unwrap_or(1),
            "routed_scale": optf("expert_weights_scale").unwrap_or(1.0),
            "expert_hidden_dim": first(&ffe),
            "expert_latent_dim": need(if fork { "expert_latent_length" } else { "moe_latent_size" })?,
            "router_bias_space": match get("expert_bias_in_logits") {
                Some(G::Bool(b)) => if *b { "logit" } else { "score" },
                _ => get("router_bias_space").and_then(G::as_str).unwrap_or("logit"),
            },
            "renorm_strategy": if !matches!(get("expert_weights_norm"), Some(G::Bool(false))) { "NORMALIZED_SIGMOID" } else { "SIGMOID" },
        },
        "gdp": {
            "n_qk_heads": heads,
            "n_v_heads": heads,
            "qk_head_dim": need("ssm.state_size")?,
            "v_head_dim": inner / heads,
            "conv_kernel_size": need("ssm.conv_kernel")?,
            "num_householder": opt("gdp.householder_count").unwrap_or(3),
            "decay": {"lower_bound": optf("ssm.decay_min").or_else(|| optf("gdp.decay_lower_bound"))},
        },
        "residual": {"wide_residual": {
            "num_residuals": opt("hyper_connection.count").or_else(|| opt("wide_residual.stream_count")).unwrap_or(3),
            "retention": {"max_forget": optf("wide_residual.max_forget").unwrap_or(0.1)},
        }},
    }))
}

/// A GGUF tensor's dimensions in row-major order, without the dimensions of 1 some
/// conversions pad every tensor with (mrfakename's files give a `[24, 3072]` matrix as
/// `3072 x 24 x 1 x 1`, which a quantized tensor's reader does not look at and a bf16 one's
/// does).
fn gguf_shape(ne: &[usize]) -> Vec<usize> {
    let mut shape: Vec<usize> = ne.iter().rev().copied().skip_while(|&d| d == 1).collect();
    if shape.is_empty() {
        shape.push(1);
    }
    shape
}

/// The name (Mistral's, by block) and PyTorch-order shape of a llama.cpp `nemochonk` tensor
/// (`ne`: ggml's shape); None for tensors not read (the MTP block of a draft file among them).
/// Tensors whose values the conversion changed get names of their own: the stream weights after
/// their sigmoids (`read`, `write`, the diagonal `mix`), `decay.a` (`-exp(A_log)`) and the one
/// convolution kernel.
pub(crate) fn gguf_name(name: &str, ne: &[usize], n_layers: usize) -> Option<(String, Vec<usize>)> {
    let shape = gguf_shape(ne);
    let top = match name {
        "token_embd.weight" => Some("tok_embeddings.weight"),
        "output.weight" => Some("output.weight"),
        "output_norm.weight" => Some("norm.weight"),
        "hc_head_read.weight" => Some("wide_residual_readout.read"),
        _ => None,
    };
    if let Some(t) = top {
        return Some((t.to_string(), shape));
    }
    let rest = name.strip_prefix("blk.")?;
    let (l, rest) = rest.split_once('.')?;
    let l: usize = l.parse().ok()?;
    // The block after the last: the multi-token prediction head (in the model's file, or in
    // an `mtp-*.gguf` beside it).
    if l > n_layers {
        return None;
    }
    let mut prefix = format!("layers.{l}.");
    if l == n_layers {
        let top = match rest {
            "nextn.eh_proj.weight" => "mtp_linear.weight",
            "nextn.enorm.weight" => "mtp_norm_e.weight",
            "nextn.hnorm.weight" => "mtp_norm_h.weight",
            "nextn.shared_head_norm.weight" => "mtp_norm.weight",
            _ => "",
        };
        if !top.is_empty() {
            return Some((top.to_string(), shape));
        }
        prefix = "mtp_layers.0.".to_string();
    }
    let n = match rest {
        "attn_norm.weight" => "attention_norm.weight",
        "hc_attn_read.weight" => "attention_connection.reader.read",
        "hc_attn_write.weight" => "attention_connection.writer.write",
        "hc_attn_mix.weight" => "attention_connection.writer.mix",
        "hc_ffn_read.weight" => "ffn_connection.reader.read",
        "hc_ffn_write.weight" => "ffn_connection.writer.write",
        "hc_ffn_mix.weight" => "ffn_connection.writer.mix",
        "hc_moe_read.weight" => "shortcut_moe_reader.read",
        "attn_q.weight" => "attention.wq.weight",
        "attn_k.weight" => "attention.wk.weight",
        "attn_v.weight" => "attention.wv.weight",
        "attn_output.weight" => "attention.wo.weight",
        "attn_gate.weight" => "attention.wo_gate.weight",
        "ssm_alpha.weight" => "attention.w_decay.weight",
        "ssm_beta.weight" => "attention.w_beta.weight",
        "ssm_conv1d.weight" => "attention.conv1d.weight",
        "ssm_a" | "ssm_a.weight" => "attention.decay.a",
        "ssm_dt.bias" => "attention.decay.dt_bias",
        "ssm_norm.weight" => "attention.o_norm.weight",
        "indexer.attn_k.weight" => "attention.indexer.wk.weight",
        "indexer.attn_q_b.weight" => "attention.indexer.wq_b.weight",
        "indexer.proj.weight" => "attention.indexer.weights_proj.weight",
        "indexer.k_norm.weight" => "attention.indexer.k_norm.weight",
        "indexer.k_norm.bias" => "attention.indexer.k_norm.bias",
        "indexer.q_norm.weight" => "attention.indexer.q_input_norm.weight",
        "indexer.q_norm.bias" => "attention.indexer.q_input_norm.bias",
        "ffn_norm.weight" => "ffn_norm.weight",
        "ffn_up.weight" => "ffn.ffn.w1.weight",
        "ffn_down.weight" => "ffn.ffn.w2.weight",
        "ffn_gate_inp.weight" => "gate.weight",
        "exp_probs_b.bias" => "router_biases",
        "ffn_latent_down.weight" => "routed_expert_down_proj.weight",
        "ffn_latent_up.weight" => "routed_expert_up_proj.weight",
        "ffn_routed_norm.weight" => "routed_expert_norm.weight",
        "ffn_pre_exp_norm.weight" => "shortcut_moe_pre_norm.weight",
        "ffn_up_exps.weight" => "experts.w1",
        "ffn_down_exps.weight" => "experts.w2",
        "ffn_up_shexp.weight" => "shared_experts.w1.weight",
        "ffn_down_shexp.weight" => "shared_experts.w2.weight",
        _ => return None,
    };
    Some((format!("{prefix}{n}"), shape))
}

/// Speculative decoding with the multi-token prediction head over a session
/// ([`crate::generate::RoundDecoder`]): each round the head drafts up to its depth of tokens
/// after the last committed one, the model verifies them in one pass (recorded, so the
/// session goes back to the last accepted one), and the sampler draws the committed tokens
/// from the model's own logits ([`crate::lookup::accept`]): the tokens of plain decoding from
/// the same seed, to the rounding of a pass of several tokens.
pub struct MtpRounds<'a, 'm> {
    model: &'a Mistral5Model<'m>,
    pub sess: &'a mut Mistral5Session,
    next: Option<u32>,
    stop: Vec<u32>,
    pub stats: crate::qwen_mtp::MtpStats,
}

impl<'a, 'm> MtpRounds<'a, 'm> {
    pub fn new(model: &'a Mistral5Model<'m>, sess: &'a mut Mistral5Session, stop: &[u32]) -> Self {
        Self {
            model,
            sess,
            next: None,
            stop: stop.to_vec(),
            stats: Default::default(),
        }
    }
}

impl crate::generate::RoundDecoder for MtpRounds<'_, '_> {
    fn push(&mut self, token: u32) {
        assert!(self.next.is_none(), "push follows prefill; step commits its own tokens");
        self.next = Some(token);
    }

    fn step(&mut self, sampler: &mut crate::sampler::Sampler, max_new: usize) -> Vec<u32> {
        use crate::dspark::Target as _;
        let next = self.next.expect("push a first token before step");
        let model = self.model;
        let n = self.sess.pos;
        let t0 = crate::clock::Instant::now();
        let d = model.mtp_draft(self.sess, next, max_new.max(1) - 1, &self.stop);
        let draft_secs = t0.elapsed().as_secs_f64();
        let (out, accepted) = if d.is_empty() {
            let _decode = crate::pool::decode_scope();
            let logits = crate::generate::TextLm::forward(model, self.sess, &[next]);
            (vec![sampler.sample(&logits)], 0)
        } else {
            let mut seq = Vec::with_capacity(d.len() + 1);
            seq.push(next);
            seq.extend_from_slice(&d);
            let logits = model.forward_verify(self.sess, &seq, &[], &mut Vec::new(), false);
            let (out, a) = crate::lookup::accept(sampler, &logits, model.cfg.vocab_size, &d, &self.stop);
            model.truncate(self.sess, n + out.len());
            (out, a)
        };
        self.next = out.last().copied();
        let st = &mut self.stats;
        st.rounds += 1;
        st.drafted += d.len();
        st.accepted += accepted;
        st.emitted += out.len();
        if st.per_round.len() <= accepted {
            st.per_round.resize(accepted + 1, 0);
        }
        st.per_round[accepted] += 1;
        st.draft_secs += draft_secs;
        st.verify_secs += t0.elapsed().as_secs_f64() - draft_secs;
        out
    }

    fn rounds(&self) -> usize {
        self.stats.rounds
    }
}

/// [`gguf_name`] for the `mistral5` files of the `nemochonk` branch of fakerybakery/llama.cpp
/// (its `conversion/mistral5.py`): the stream logits as Mistral stores them, the rows of a
/// recurrent block in Mistral's order, `-exp(A_log)` and one convolution kernel as in
/// `nemochonk` files.
pub(crate) fn gguf_name_fork(name: &str, ne: &[usize], n_layers: usize) -> Option<(String, Vec<usize>)> {
    let shape = gguf_shape(ne);
    if name == "wide_res_readout.weight" {
        return Some(("wide_residual_readout.read_logit".to_string(), shape));
    }
    let own = |rest: &str| {
        Some(match rest {
            "attn_wide_res_read.weight" => "attention_connection.reader.read_logit",
            "attn_wide_res_write.weight" => "attention_connection.writer.write_logit",
            "attn_wide_res_retention.weight" => "attention_connection.writer.discount.retention_logit",
            "ffn_wide_res_read.weight" => "ffn_connection.reader.read_logit",
            "ffn_wide_res_write.weight" => "ffn_connection.writer.write_logit",
            "ffn_wide_res_retention.weight" => "ffn_connection.writer.discount.retention_logit",
            "ffn_shortcut_wide_res_read.weight" => "shortcut_moe_reader.read_logit",
            "ffn_shortcut_norm.weight" => "shortcut_moe_pre_norm.weight",
            "ffn_routed_down.weight" => "routed_expert_down_proj.weight",
            "ffn_routed_up.weight" => "routed_expert_up_proj.weight",
            "ssm_out.weight" => "attention.wo.weight",
            _ => return None,
        })
    };
    if let Some((l, rest)) = name.strip_prefix("blk.").and_then(|r| r.split_once('.'))
        && let Ok(l) = l.parse::<usize>()
        && l < n_layers
        && let Some(n) = own(rest)
    {
        return Some((format!("layers.{l}.{n}"), shape));
    }
    gguf_name(name, ne, n_layers)
}

/// The tokenizer of a Mistral folder that has `tekken.json` and no `tokenizer.json`
/// (mistral-common's `Tekkenizer`): a tiktoken vocabulary (`vocab`: base64 bytes in rank order,
/// cut to `default_vocab_size` less the special tokens) behind the special tokens (ids
/// `0..default_num_special_tokens`, those the file does not name `<SPECIAL_n>`), split by the
/// file's `pattern`. A special token that is not a control token (`[THINK]`, `[/THINK]`) is
/// kept in decoded text.
pub fn tekken_tokenizer(dir: &Path) -> Result<crate::tokenizer::Tokenizer> {
    let bytes = crate::fsx::read(&dir.join("tekken.json"))?;
    let file = serde_json::from_slice(&bytes).context("tekken.json")?;
    with_tekken(file, |bpe| bpe.build().map_err(|e| anyhow!("tekken.json: {e}")))
}

/// The `tokenizer.json` equivalent of a `tekken.json` (see [`tekken_tokenizer`]).
pub fn tekken_json(v: &Value) -> Result<Value> {
    with_tekken(
        serde::Deserialize::deserialize(v).context("tekken.json")?,
        |bpe| Ok(bpe.into_json()),
    )
}

// A full JSON tree holds three strings and a map per token. Borrow the
// base64 where possible and leave out the redundant Unicode spelling.
#[derive(serde::Deserialize)]
struct TekkenFile<'a> {
    config: Value,
    #[serde(borrow)]
    vocab: Vec<TekkenWord<'a>>,
    #[serde(default)]
    special_tokens: Value,
}

#[derive(serde::Deserialize)]
struct TekkenWord<'a> {
    rank: u64,
    #[serde(borrow)]
    token_bytes: std::borrow::Cow<'a, str>,
}

fn with_tekken<T>(v: TekkenFile<'_>, build: impl FnOnce(crate::tokenizer::BpeSpec<'_>) -> Result<T>) -> Result<T> {
    let cfg = &v.config;
    let pattern = cfg["pattern"].as_str().context("tekken.json: no config.pattern")?;
    let n_special = cfg["default_num_special_tokens"]
        .as_u64()
        .context("tekken.json: no default_num_special_tokens")? as usize;
    let size = cfg["default_vocab_size"].as_u64().context("tekken.json: no default_vocab_size")? as usize;
    let vocab = v.vocab;
    // (Mistral's have 1000; the reserved names are made for every one of them.)
    ensure!(
        n_special <= 1 << 16,
        "tekken.json: implausible default_num_special_tokens {n_special}"
    );
    ensure!(
        size > n_special && size - n_special <= vocab.len(),
        "tekken.json: {size} tokens asked of {}",
        vocab.len()
    );
    let chars = crate::kimi::byte_chars();
    let mut normal = Vec::with_capacity(size - n_special);
    for (rank, t) in vocab[..size - n_special].iter().enumerate() {
        ensure!(t.rank == rank as u64, "tekken.json: the vocabulary is not in rank order at {rank}");
        let b64 = t.token_bytes.as_ref();
        let bytes = crate::b64::decode(b64).with_context(|| format!("tekken.json: bad base64 {b64:?}"))?;
        normal.push((
            bytes.iter().map(|&b| chars[b as usize]).collect::<String>(),
            (rank + n_special) as u32,
        ));
    }
    let mut added: Vec<(String, u32, bool)> = (0..n_special).map(|i| (format!("<SPECIAL_{i}>"), i as u32, true)).collect();
    drop(vocab);
    for t in v.special_tokens.as_array().map(|a| a.as_slice()).unwrap_or(&[]) {
        let rank = t["rank"].as_u64().context("tekken.json: a special token has no rank")? as usize;
        ensure!(rank < n_special, "tekken.json: special token {rank} of {n_special}");
        let name = t["token_str"].as_str().context("tekken.json: a special token has no name")?;
        added[rank] = (name.to_string(), rank as u32, t["is_control"].as_bool().unwrap_or(true));
    }
    build(
        crate::kimi::ranked_bpe(normal.iter().map(|(s, id)| (s.as_str(), *id)), &added, pattern, true)
            .map_err(|e| anyhow!("tekken.json: {e}"))?,
    )
}

#[path = "mistral5_tiny.rs"]
pub mod tiny;

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn gdp_conv4_matches_taps_in_sequence() {
        for widths in [[1, 7, 32], [96, 192, 128], [1024, 4097, 3072], [3072, 9216, 4608]] {
            let ch = widths.iter().sum::<usize>();
            let rows = (0..8 * ch).map(|i| ((i * 97 % 431) as f32 - 210.) * 0.071).collect::<Vec<_>>();
            let w = (0..4 * ch).map(|i| ((i * 13 % 29) as f32 - 15.) * 0.321).collect::<Vec<_>>();
            let (history, current) = rows.split_at(3 * ch);
            let mut offset = 0;
            let projections = widths.map(|width| {
                let mut p = Vec::new();
                for row in current.chunks_exact(ch) {
                    p.extend_from_slice(&row[offset..offset + width]);
                }
                offset += width;
                p
            });
            for t in [1, 2, 5] {
                let mut out = vec![f32::NAN; t * ch];
                let inputs = std::array::from_fn(|j| &projections[j][..t * widths[j]]);
                gdp_conv4(&mut out, history, inputs, widths, &w);
                for (i, y) in out.iter().enumerate() {
                    let mut sum = 0.;
                    for j in 0..4 {
                        sum += w[j * ch + i % ch] * rows[j * ch + i];
                    }
                    assert_eq!(y.to_bits(), silu(sum).to_bits(), "{widths:?} {t} {i}");
                }
            }
        }
    }

    #[test]
    fn activation_matches_clamped_relu() {
        let special = [-0.0, 0.0, -1.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, f32::from_bits(1)];
        let mut input: Vec<_> = (0..256).map(|x| (x + 1) as f32 / 17.0).collect();
        input.extend((0..256).map(|_| -1.0));
        input.extend(special.into_iter().cycle().take(265));
        for clamp in [16.0, 3.7, -0.125, 0.0, f32::INFINITY, f32::from_bits(1)] {
            let mut got = input.clone();
            act(&mut got, clamp);
            for (&x, y) in input.iter().zip(got) {
                let v = clamp * (x.max(0.0) * (1.0 / clamp)).tanh();
                let want = v * v;
                assert!(
                    want.to_bits() == y.to_bits() || (want.is_nan() && y.is_nan()),
                    "x={x}, clamp={clamp}: {want} vs {y}"
                );
            }
        }
    }

    #[test]
    fn prelock_checks_the_remaining_experts_between_groups() {
        let ranges = vec![(0, 10); 130];
        let run = |room: &[u64], stop_at: usize| {
            let mut checks = room.iter().copied();
            let mut locked = 0;
            prelock_ranges(
                &ranges,
                1300,
                || checks.next(),
                |part| {
                    if locked == stop_at {
                        return false;
                    }
                    locked += part.len();
                    true
                },
            );
            locked
        };
        assert_eq!(run(&[2600, 1320, 40], 130), 130);
        assert_eq!(run(&[2600, 1319, 2600], 130), 64);
        assert_eq!(run(&[2600], 130), 64);
        assert_eq!(run(&[2600, 2600, 2600], 64), 64);
    }

    /// The released models' `params.json` (the keys read), and their block counts.
    #[test]
    fn released_patterns() {
        let nano = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
        let flash = "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-";
        for (pattern, n, counts) in [(nano, 72, (40, 32, 8, 4, 28)), (flash, 92, (52, 40, 12, 4, 36))] {
            assert_eq!(pattern.len(), n);
            let b = blocks_of(pattern, false).unwrap();
            let count = |f: &dyn Fn(&Block) -> bool| b.iter().filter(|x| f(x)).count();
            assert_eq!(
                (
                    b.len(),
                    count(&|x| x.mixer == MixerKind::Gdp),
                    count(&|x| x.mixer == MixerKind::Attention),
                    count(&|x| x.ffn == FfnKind::Dense),
                    count(&|x| x.ffn == FfnKind::Moe),
                ),
                counts
            );
            // Mistral's names: a dense feed-forward under its own sublayer, a mixture under its
            // mixer's; a GGUF file's by block.
            assert_eq!((b[0].layer, b[0].ffn_layer), (0, 1));
            assert_eq!((b[2].layer, b[2].ffn, b[2].ffn_layer), (4, FfnKind::None, 4));
            assert_eq!((b[3].mixer, b[3].layer, b[3].ffn_layer), (MixerKind::Attention, 5, 5));
            assert_eq!(b[4].layer, 7);
            let g = blocks_of(pattern, true).unwrap();
            assert!(g.iter().enumerate().all(|(i, x)| x.layer == i && x.ffn_layer == i));
        }
        assert!(blocks_of("-M", false).is_err());
        assert!(blocks_of("ME-", false).is_err());
    }

    // The prompt uses Nano's fused CPU recurrence. State-only replay (as
    // after a speculative rejection) runs the general scalar-sized path.
    // Compare every read and the final state, for each on-disk key order.
    #[test]
    fn gdp_nano_scan_matches_replay() {
        let mut p = tiny::tiny_params(40, serde_json::json!({}));
        p["gdp"]["qk_head_dim"] = 128.into();
        p["gdp"]["v_head_dim"] = 64.into();
        p["gdp"]["decay"]["lower_bound"] = (-0.05).into();
        let (dir, cfg) = tiny_model("mistral5-nano-scan", p);
        let files = ModelFiles::open(&dir, false).unwrap();
        let mut model = Mistral5Model::load(cfg, &files, Quant::Bf16).unwrap();
        let Mixer::Gdp(m) = &model.layers[0].mixer else { unreachable!() };
        let g = &model.cfg.gdp;
        let (t, nh, dk, dv, ch) = (11, g.heads, g.qk_dim, g.v_dim, g.channels());
        let mut seed = 47u64;
        let mut data = |n: usize| {
            (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    (seed >> 40) as f32 / 8388608.0 - 1.0
                })
                .collect::<Vec<_>>()
        };
        let mixed = data(t * ch);
        let decay = data(t * nh);
        let beta = data(t * nh * 3);
        for major in [false, true] {
            model.cfg.update_major = major;
            let mut state = data(g.state());
            let mut replay = state.clone();
            let mut out = vec![0.0; nh * t * dv];
            model.gdp_scan(m, &mixed, &decay, &beta, t, &mut state, Some(&mut out));
            for ti in 0..t {
                let row = &mixed[ti * ch..(ti + 1) * ch];
                model.gdp_scan(m, row, &decay[ti * nh..], &beta[ti * nh * 3..], 1, &mut replay, None);
                for hh in 0..nh {
                    let q = &row[hh * dk..(hh + 1) * dk];
                    let inv = (dk as f32).powf(-0.5) / (dot(q, q) + 1e-6).sqrt();
                    let norm = q.iter().map(|&x| x * inv).collect::<Vec<_>>();
                    for i in 0..dv {
                        let start = (hh * dv + i) * dk;
                        let value = dot(&replay[start..start + dk], &norm);
                        assert_eq!(value.to_bits(), out[(hh * t + ti) * dv + i].to_bits());
                    }
                }
            }
            assert!(state.iter().zip(&replay).all(|(a, b)| a.to_bits() == b.to_bits()));
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    fn tiny_model(name: &str, over: Value) -> (std::path::PathBuf, Mistral5Config) {
        let dir = crate::testdir::path(name);
        let c = tiny::write_tiny(&dir, &tiny::tiny_params(40, over)).unwrap();
        (dir, c)
    }

    fn max_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
    }

    /// One pass over a prompt, the same in chunks and token by token (past the indexer's
    /// `topk`, so that later tokens attend to a selection), at every precision; and the two
    /// router bias spaces and a decay floor load and run. With the experts in bf16 the passes
    /// agree to float32 rounding; MXFP4 experts (and q8 / q4 matrices) go through the kernels
    /// that round a short pass's activations to int8, which a long pass's do not.
    #[test]
    fn passes_agree() {
        let tokens: Vec<u32> = (0..23u32).map(|i| (i * 7 + 3) % 40).collect();
        let variant = |f: &dyn Fn(&mut Value)| {
            let mut p = tiny::tiny_params(40, serde_json::json!({}));
            f(&mut p);
            serde_json::json!({"moe": p["moe"], "gdp": p["gdp"]})
        };
        for (case, over) in [
            ("score", variant(&|p| p["moe"]["experts_fake_quant"] = Value::Null)),
            ("mxfp4", serde_json::json!({})),
            (
                "logit",
                variant(&|p| {
                    p["moe"]["experts_fake_quant"] = Value::Null;
                    p["moe"]["router_bias_space"] = "logit".into();
                    p["gdp"]["decay"]["lower_bound"] = (-0.05).into();
                }),
            ),
        ] {
            let (dir, cfg) = tiny_model(&format!("mistral5-passes-{case}"), over);
            assert_eq!(crate::config::model_type(&dir).unwrap(), MODEL_TYPE);
            let files = ModelFiles::open(&dir, false).unwrap();
            for (quant, mode) in [
                (Quant::Bf16, ExpertsMode::InPlace),
                (Quant::Bf16, ExpertsMode::Repacked),
                (Quant::Q8, ExpertsMode::InPlace),
                (Quant::Q4, ExpertsMode::Repacked),
            ] {
                let m = Mistral5Model::load_with(cfg.clone(), &files, quant, mode).unwrap();
                let h = cfg.dim;
                let mut s = m.new_session();
                let whole = m.forward_hidden(&mut s, &tokens);
                assert!(whole.iter().all(|x| x.is_finite()));
                assert_eq!(s.pos, tokens.len());
                // Later tokens differ from earlier ones (the state and the caches matter).
                assert!(max_diff(&whole[..h], &whole[(tokens.len() - 1) * h..]) > 1e-3);
                // (A release's MXFP4 experts read in place run on float activations too.)
                let exact = quant == Quant::Bf16 && (case != "mxfp4" || mode == ExpertsMode::InPlace);
                for chunk in [1usize, 5, 9] {
                    let mut s = m.new_session();
                    let mut got = Vec::new();
                    for c in tokens.chunks(chunk) {
                        got.extend(m.forward_hidden(&mut s, c));
                    }
                    // (Rounded activations move a tiny random model's routes and selections:
                    // only that it runs is checked there.)
                    assert!(got.iter().all(|x| x.is_finite()));
                    let d = max_diff(&whole, &got);
                    assert!(!exact || d < 2e-4, "{case} {quant:?} {mode:?} chunks of {chunk}: {d}");
                }
                // A pass of a few tokens (a drafting round's verification) has the bits of
                // its tokens' one-token steps, at every precision.
                for k in [2usize, 4, 7] {
                    let (mut a, mut b) = (m.new_session(), m.new_session());
                    m.forward_hidden(&mut a, &tokens[..9]);
                    m.forward_hidden(&mut b, &tokens[..9]);
                    let steps: Vec<f32> = tokens[9..9 + k].iter().flat_map(|&t| m.forward_hidden(&mut a, &[t])).collect();
                    let pass = m.forward_hidden(&mut b, &tokens[9..9 + k]);
                    assert!(
                        steps == pass,
                        "{case} {quant:?} {mode:?}: a pass of {k} tokens differs from its steps by {}",
                        max_diff(&steps, &pass)
                    );
                }
                let logits = m.forward(&mut m.new_session(), &tokens);
                assert_eq!(logits.len(), cfg.vocab_size);
                assert!(logits.iter().all(|x| x.is_finite()));
            }
            std::fs::remove_dir_all(&dir).ok();
        }
    }

    /// The matrices a release stores with FP8 block scales (`qscale_weight`): unread by
    /// default (the stored bf16 values); `TrunkMode::Fp8` rounds them to E4M3 over their
    /// block's scale as Mistral's serving code does and holds them as FP8, with the values
    /// `TrunkMode::Fp8AsBf16` holds as bf16; the recurrent blocks' matrices have no scales.
    #[test]
    fn fp8_trunk() {
        // The encoder: every E4M3 value is its own byte, any value goes to the nearest one,
        // a tie to the even mantissa, and what is beyond 448 to 448.
        let vals: Vec<f32> = (0..=255u8).map(crate::ggml::e4m3_to_f32).filter(|v| v.is_finite()).collect();
        for b in 0..=255u8 {
            let v = crate::ggml::e4m3_to_f32(b);
            if v.is_finite() {
                assert_eq!(e4m3_from_f32(v), b, "{v}");
            }
        }
        let mut x = 1e-4f32;
        while x < 448.0 {
            for v in [x, -x] {
                let got = crate::ggml::e4m3_to_f32(e4m3_from_f32(v));
                let best = vals.iter().map(|g| (g - v).abs()).fold(f32::INFINITY, f32::min);
                assert_eq!((got - v).abs(), best, "{v} went to {got}");
            }
            x *= 1.0173;
        }
        assert_eq!(crate::ggml::e4m3_to_f32(e4m3_from_f32(1.0625)), 1.0);
        assert_eq!(crate::ggml::e4m3_to_f32(e4m3_from_f32(1.1875)), 1.25);
        assert_eq!(crate::ggml::e4m3_to_f32(e4m3_from_f32(-7.0 / 512.0 - 1.0 / 1024.0)), -1.0 / 64.0);
        assert_eq!(crate::ggml::e4m3_to_f32(e4m3_from_f32(1e9)), 448.0);
        assert_eq!(crate::ggml::e4m3_to_f32(e4m3_from_f32(-1e9)), -448.0);

        let quantization = serde_json::json!({"quantization": {
            "qformat_weight": "fp8_e4m3", "qscheme_weight": "BLOCK", "block_size_out": 1, "block_size_in": 32,
            "use_ue8m0_for_qscales": true,
        }});
        let (dir, cfg) = tiny_model("mistral5-fp8", quantization);
        let (plain_dir, _) = tiny_model("mistral5-fp8-none", serde_json::json!({}));
        let (files, plain) = (ModelFiles::open(&dir, false).unwrap(), ModelFiles::open(&plain_dir, false).unwrap());
        // (Block 2 is attention, block 0 recurrent.)
        assert!(files.has("layers.3.attention.wq.qscale_weight") && files.has("layers.3.shared_experts.w1.qscale_weight"));
        assert!(files.has("layers.1.ffn.ffn.w2.qscale_weight") && files.has("mtp_linear.qscale_weight"));
        assert!(!files.has("layers.0.attention.wq.qscale_weight") && !plain.has("layers.3.attention.wq.qscale_weight"));
        let tokens: Vec<u32> = (0..19u32).map(|i| (i * 11 + 2) % 40).collect();
        let run = |files: &ModelFiles, trunk: TrunkMode, chunk: usize| {
            let mut m = Mistral5Model::load_as(cfg.clone(), files, Quant::Bf16, ExpertsMode::InPlace, trunk).unwrap();
            m.load_mtp(files).unwrap();
            let mut s = m.new_session();
            let hs: Vec<f32> = tokens.chunks(chunk).flat_map(|c| m.forward_hidden(&mut s, c)).collect();
            let drafts = m.mtp_draft_logits(&mut s, 5, 3);
            (hs, drafts)
        };
        let bits = |a: &[f32], b: &[f32]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
        // By default the scales are not read: the bits of the checkpoint without them.
        let stored = run(&files, TrunkMode::Stored, 19);
        let want = run(&plain, TrunkMode::Stored, 19);
        assert!(
            bits(&stored.0, &want.0) && bits(&stored.1, &want.1),
            "the scales changed the default"
        );
        // Rounded to FP8: other values than the stored ones, the same held as FP8 and as bf16.
        let (fp8, as_bf16) = (run(&files, TrunkMode::Fp8, 19), run(&files, TrunkMode::Fp8AsBf16, 19));
        let scale = stored.0.iter().fold(0f32, |m, x| m.max(x.abs()));
        let (near, far) = (max_diff(&fp8.0, &as_bf16.0), max_diff(&as_bf16.0, &stored.0));
        assert!(fp8.0.iter().chain(&fp8.1).all(|x| x.is_finite()));
        assert!(
            near < 2e-4 * scale,
            "FP8 in memory is {near} from the same values in bf16 (up to {scale})"
        );
        assert!(far > 20.0 * near.max(1e-6), "rounding to FP8 changed nothing: {far} against {near}");
        assert!(max_diff(&fp8.1, &as_bf16.1) < 1e-2, "the head's drafts");
        // Held as FP8, a pass of up to 7 tokens is still its tokens' steps.
        let steps = run(&files, TrunkMode::Fp8, 1);
        for chunk in [2usize, 5, 7] {
            assert!(
                bits(&run(&files, TrunkMode::Fp8, chunk).0, &steps.0),
                "FP8 passes of {chunk} tokens are not their steps"
            );
        }
        // A plain checkpoint has nothing to round.
        assert!(bits(&run(&plain, TrunkMode::Fp8, 19).0, &want.0));
    }

    /// Time scoring and selecting positions for one step or a chunk of a long prompt.
    /// Run this test alone (`--ignored --nocapture`). With `OXINFER_MISTRAL5_DEVICE_INDEX=1`
    /// it installs the native GPU backend for the process and checks all chosen positions against the CPU.
    #[test]
    #[ignore]
    fn index_select_bench() {
        let gpu = std::env::var("OXINFER_MISTRAL5_DEVICE_INDEX").is_ok_and(|v| v.trim() == "1");
        if gpu {
            let kind = if cfg!(any(target_os = "macos", target_os = "ios")) {
                crate::platform::GpuKind::Metal
            } else {
                crate::platform::GpuKind::Cuda
            };
            let pref = crate::platform::DevicePref::Gpu(kind);
            let be = crate::gpu::init(&crate::platform::detect(), pref).unwrap().unwrap();
            eprintln!("Scoring on {}", be.name());
        }
        eprintln!("{} CPU threads", crate::pool::threads());
        let mut seed = 5u64;
        let mut floats = |len: usize| -> Vec<f32> {
            (0..len)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    ((seed >> 40) as f32 / (1u64 << 23) as f32) - 1.0
                })
                .collect()
        };
        let (d, k) = (128, 2048);
        for ni in [4, 8] {
            for n in [1, 2, 8, 16, 512] {
                for positions in [4096, 8192, 16384, 65536, 131072] {
                    // Mirror a native device prompt. Reuse both score
                    // buffers after warmup, as the attention layers do.
                    let _scratch = (n > 1 && crate::gpu::active().is_some()).then(crate::kernels::ScratchScope::open);
                    let counts: Vec<usize> = (positions - n + 1..=positions).collect();
                    let keys = floats(positions * d);
                    let q = floats(n * ni * d);
                    let w = floats(n * ni);
                    let host = || index_select_host(&q, &w, &keys, d, ni, &counts, k);
                    let device = || index_select_device(&q, &w, &keys, d, ni, &counts, k).expect("GPU declined the indexer");
                    let want = host();
                    let measure = |run: &dyn Fn() -> Vec<Vec<u32>>| {
                        let start = crate::clock::Instant::now();
                        let got = run();
                        let ms = start.elapsed().as_secs_f64() * 1000.0;
                        assert!(got == want, "{ni} heads, {n} rows, {positions} positions");
                        ms
                    };
                    if gpu {
                        measure(&device);
                    }
                    let mut cpu_ms = Vec::new();
                    let mut gpu_ms = Vec::new();
                    for _ in 0..if n == 1 { 31 } else { 5 } {
                        cpu_ms.push(measure(&host));
                        if gpu {
                            gpu_ms.push(measure(&device));
                        }
                    }
                    let median = |mut v: Vec<f64>| {
                        v.sort_unstable_by(f64::total_cmp);
                        v[v.len() / 2]
                    };
                    eprint!("{ni} heads, {n} rows to {positions} positions, CPU {:.3} ms", median(cpu_ms));
                    if gpu {
                        eprint!(", GPU {:.3} ms", median(gpu_ms));
                    }
                    eprintln!();
                }
            }
        }
    }

    /// A batched step of several sessions ([`Mistral5Model::forward_rows`], the engine's
    /// concurrent replies): each row's logits are the bits of the session's own step, at
    /// every precision, with experts read in place and repacked, with the head's cache fed,
    /// for sessions of different lengths (some past the indexer's `topk`) and for more
    /// sessions than a pass takes; and the sessions go on as if they had stepped alone.
    /// The indexer's choice of positions is the one of the definition (each row: every
    /// position's score as the sum over the heads of `w * relu(q . key)`, the heads in
    /// order, then the highest), score for score, whether the rows are few (their positions
    /// split over the cores, past one span) or many (groups of rows a block of keys at a
    /// time), and whatever the rows' numbers of positions.
    #[test]
    fn index_select_is_the_definition() {
        let mut seed = 5u64;
        let mut next = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 40) as f32 / (1u64 << 23) as f32) - 1.0
        };
        let (d, ni, topk) = (24usize, 3usize, 50usize);
        let positions = 9500usize;
        let keys: Vec<f32> = (0..positions * d).map(|_| next()).collect();
        for counts in [
            vec![9500usize],
            vec![4096, 4097, 9000],
            (0..37).map(|r| 600 + 211 * r).collect::<Vec<_>>(),
        ] {
            let n = counts.len();
            let q: Vec<f32> = (0..n * ni * d).map(|_| next()).collect();
            let w: Vec<f32> = (0..n * ni).map(|_| next()).collect();
            let got = index_select(&q, &w, &keys, d, ni, &counts, topk);
            assert_eq!(got, index_select_host(&q, &w, &keys, d, ni, &counts, topk));
            for (r, &c) in counts.iter().enumerate() {
                let mut s = vec![0f32; c];
                for hh in 0..ni {
                    let qh = &q[(r * ni + hh) * d..(r * ni + hh + 1) * d];
                    for (o, key) in s.iter_mut().zip(keys.chunks(d)) {
                        *o += w[r * ni + hh] * dot(qh, key).max(0.0);
                    }
                }
                assert_eq!(got[r], crate::attn::top::reference(&s, topk), "row {r} of {n}, {c} positions");
            }
        }
    }

    /// The 128-wide path must match every score before the top positions are picked.
    #[test]
    fn paired_index_scores_match_each_head_in_order() {
        let mut seed = 113u64;
        let mut values = |n| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    (seed >> 40) as f32 / (1u64 << 23) as f32 - 1.0
                })
                .collect()
        };
        let keys = values(513 * 128);
        for ni in [2, 4, 8] {
            let q = values(ni * 128);
            let w = values(ni);
            let mut got = vec![0.; 513];
            index_pairs(&mut got, &keys, &q, &w);
            for (i, key) in keys.as_chunks::<128>().0.iter().enumerate() {
                let mut want = 0f32;
                for (query, weight) in q.as_chunks::<128>().0.iter().zip(&w) {
                    want += weight * dot(query, key).max(0.);
                }
                assert_eq!(got[i].to_bits(), want.to_bits(), "{ni} heads, position {i}");
            }
            // Two whole spans on ARM and a scalar tail. The selected
            // positions must match scoring the entire row at once.
            assert_eq!(
                index_select_host(&q, &w, &keys, 128, ni, &[513], 100)[0],
                crate::attn::top::reference(&got, 100)
            );
        }
    }

    /// The highest positions are those of the definition (the positions ordered by score,
    /// ties to the lower one), whatever the scores: many of them equal, zeros of both
    /// signs, negative ones, infinities.
    #[test]
    fn top_positions_is_the_definition() {
        let mut seed = 99u64;
        let mut next = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as u32
        };
        for n in [0usize, 1, 5, 64, 1000, 5000] {
            for kinds in 0..4 {
                let scores: Vec<f32> = (0..n)
                    .map(|_| {
                        let r = next();
                        match kinds {
                            0 => (r % 100_000) as f32 / 7.0 - 3000.0,
                            // Few values: many ties.
                            1 => (r % 5) as f32 * 0.5,
                            2 => [0.0, -0.0, 1.0, -1.0, f32::INFINITY, f32::NEG_INFINITY, f32::MIN_POSITIVE][(r % 7) as usize],
                            _ => 0.0,
                        }
                    })
                    .collect();
                for k in [0usize, 1, 2, 50, 999, 1000, 4999, 5000, 6000] {
                    assert_eq!(
                        top_positions(&scores, k),
                        crate::attn::top::reference(&scores, k),
                        "{n} scores (kind {kinds}), the {k} highest"
                    );
                }
            }
        }
    }

    /// What a load's check asks a card for is the trunk: every byte a step reads
    /// ([`Mistral5Model::streamed_bytes`]) less the routed experts it reads, whichever way
    /// the experts are held, and none of the other experts.
    #[test]
    fn device_bytes_are_the_trunk() {
        use crate::generate::TextLm;
        let (dir, cfg) = tiny_model("mistral5-device-bytes", serde_json::json!({}));
        let files = ModelFiles::open(&dir, false).unwrap();
        for (quant, mode) in [
            (Quant::Bf16, ExpertsMode::InPlace),
            (Quant::Bf16, ExpertsMode::Repacked),
            (Quant::Q4, ExpertsMode::Repacked),
        ] {
            let m = Mistral5Model::load_with(cfg.clone(), &files, quant, mode).unwrap();
            let (mut routed, mut small) = (0, 0);
            for l in &m.layers {
                if let Ffn::Moe(e, ..) = &l.ffn {
                    routed += cfg.moe.top_k * e.expert_bytes();
                    small += e.router.len() * 4;
                }
            }
            assert!(routed > 0);
            assert_eq!(m.device_bytes() + routed + small, m.streamed_bytes(), "{quant:?} {mode:?}");
            assert_eq!(TextLm::device_weight_bytes(&m), Some(m.device_bytes() as u64));
        }
    }

    #[test]
    fn batched_steps_are_the_sessions_own() {
        use crate::generate::TextLm;
        let (dir, cfg) = tiny_model("mistral5-batch", serde_json::json!({}));
        let files = ModelFiles::open(&dir, false).unwrap();
        let toks = |seed: u32, n: usize| -> Vec<u32> { (0..n as u32).map(|i| (i * 7 + seed * 5 + 3) % 40).collect() };
        for (quant, mode) in [
            (Quant::Bf16, ExpertsMode::InPlace),
            (Quant::Bf16, ExpertsMode::Repacked),
            (Quant::Q8, ExpertsMode::InPlace),
            (Quant::Q4, ExpertsMode::Repacked),
        ] {
            let mut m = Mistral5Model::load_with(cfg.clone(), &files, quant, mode).unwrap();
            m.load_mtp(&files).unwrap();
            for n in [2usize, 3, 9] {
                let lens: Vec<usize> = (0..n).map(|i| [1, 23, 6, 14, 2][i % 5] + i / 5).collect();
                let fresh = |with_head: bool| -> Vec<Mistral5Session> {
                    lens.iter()
                        .enumerate()
                        .map(|(i, &len)| {
                            let mut s = m.new_session();
                            if !with_head || i % 2 == 1 {
                                s.mtp = None;
                            }
                            m.forward_hidden(&mut s, &toks(i as u32, len));
                            s
                        })
                        .collect()
                };
                for with_head in [false, true] {
                    let (mut alone, mut together) = (fresh(with_head), fresh(with_head));
                    for step in 0..3u32 {
                        let next: Vec<u32> = (0..n as u32).map(|i| (i * 11 + step * 3 + 1) % 40).collect();
                        let want: Vec<Vec<f32>> = alone.iter_mut().zip(&next).map(|(s, &t)| m.forward(s, &[t])).collect();
                        let mut refs: Vec<&mut Mistral5Session> = together.iter_mut().collect();
                        let got = m.forward_batch(&mut refs, &next);
                        assert_eq!(got.len(), n);
                        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                            assert!(
                                g == w,
                                "{quant:?} {mode:?} {n} sessions, step {step}, row {i}: off by {}",
                                max_diff(g, w)
                            );
                        }
                    }
                    // The head's drafts after the batched steps are those after lone ones.
                    for (a, b) in alone.iter_mut().zip(together.iter_mut()).filter(|(a, _)| a.mtp.is_some()) {
                        assert_eq!(a.pos, b.pos);
                        assert_eq!(m.mtp_draft(a, 5, 3, &[]), m.mtp_draft(b, 5, 3, &[]));
                    }
                }
            }
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The short passes' kernel over experts read in place ([`packed_batch`]): each output is
    /// its matrix row (the values the codes and scales store) times its input row, the same
    /// bits whatever the other jobs and rows of the call.
    #[test]
    fn packed_rows() {
        let mut seed = 9u64;
        let mut next = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 40) as u32
        };
        let (n_out, n_in) = (53, 96);
        let mats: Vec<(Vec<u8>, Vec<u8>)> = (0..3)
            .map(|_| {
                (
                    (0..n_out * n_in / 2).map(|_| next() as u8).collect(),
                    (0..n_out * n_in / 32).map(|_| 120 + (next() % 12) as u8).collect(),
                )
            })
            .collect();
        let ps: Vec<Packed> = mats.iter().map(|(c, s)| Packed { codes: c, scales: s }).collect();
        // Uneven jobs of 2, 1 and 9 input rows, with partial row and token tiles.
        let off = [0usize, 2, 3, 12];
        let x: Vec<f32> = (0..off[3] * n_in).map(|_| next() as f32 / (1u32 << 23) as f32 - 1.0).collect();
        let mut y = vec![0f32; off[3] * n_out];
        packed_batch(&ps, &off, n_out, n_in, &mut x.clone(), &mut y);
        let mut w = vec![0f32; n_out * n_in];
        for (j, p) in ps.iter().enumerate() {
            crate::ergo::mxfp4_row(p.codes, p.scales, &mut w);
            for ti in off[j]..off[j + 1] {
                let xr = &x[ti * n_in..(ti + 1) * n_in];
                for r in 0..n_out {
                    let (want, scale) = w[r * n_in..(r + 1) * n_in].iter().zip(xr).fold((0f64, 0f64), |(a, m), (w, x)| {
                        (a + (*w as f64) * (*x as f64), m + (w * x).abs() as f64)
                    });
                    let got = y[ti * n_out + r] as f64;
                    #[cfg(not(target_arch = "aarch64"))]
                    assert_eq!(got as f32, dot(&w[r * n_in..(r + 1) * n_in], xr));
                    assert!(
                        (got - want).abs() <= 1e-5 * scale.max(1e-30),
                        "job {j} row {r} token {ti}: {got} for {want}"
                    );
                }
                // Alone, the same bits.
                let mut one = vec![0f32; n_out];
                packed_batch(&ps[j..j + 1], &[0, 1], n_out, n_in, &mut xr.to_vec(), &mut one);
                assert!(one == y[ti * n_out..(ti + 1) * n_out], "job {j} token {ti} alone");
            }
        }
    }

    #[test]
    fn packed_groups_apply_each_activation_once_on_host_fallback() {
        let (l, f) = (64, 96);
        let codes = (0..l * f / 2).map(|i| (i * 71) as u8).collect::<Vec<_>>();
        let scales = vec![121; l * f / 32];
        let w = Packed {
            codes: &codes,
            scales: &scales,
        };
        let clamp = 7.;
        for off in [[0, 3, 4, 12], [0, 4, 6, 12], [0, 9, 11, 12]] {
            let x = (0..l * off[3]).map(|i| ((i * 83 % 173) as f32 - 86.) * 0.1).collect::<Vec<_>>();
            let mut activated = vec![0.; off[3] * f];
            let mut y = vec![0.; x.len()];
            packed_batch(&[w; 3], &off, f, l, &mut x.clone(), &mut activated);
            for row in activated.chunks_mut(f) {
                act(row, clamp);
            }
            packed_batch(&[w; 3], &off, l, f, &mut activated, &mut y);
            let mut io = x;
            let mut a = vec![0.; activated.len()];
            packed_groups(&[[w; 2]; 3], &off, &mut io, &mut a, clamp, false);
            assert_eq!(a, activated);
            assert_eq!(io, y);
        }
    }

    /// The tokenizer of a `tekken.json`: ids after the special tokens, a piece that is a token
    /// taken whole, the lowest-ranked pair merged first, digits in right-aligned groups of
    /// three, special tokens spelled in text left as text, and `[THINK]` kept when decoding.
    #[test]
    fn tekken() {
        let v = tiny::tiny_tekken();
        let bytes = serde_json::to_vec(&v).unwrap();
        let tok = with_tekken(serde_json::from_slice(&bytes).unwrap(), |bpe| bpe.build()).unwrap();
        let exported = crate::tokenizer::from_value(&tekken_json(&v).unwrap()).unwrap();
        assert_eq!(tok.get_vocab(true), exported.get_vocab(true));
        for text in [" then thing", "héllo ✓ [INST]1234567[/INST][THINK]"] {
            let a = tok.encode(text, false).unwrap();
            assert_eq!(a.get_ids(), exported.encode(text, false).unwrap().get_ids());
            assert_eq!(tok.decode(a.get_ids(), true).unwrap(), exported.decode(a.get_ids(), true).unwrap());
        }
        let ids = |t: &str| crate::prompt::Prompt::literal(t).encode(&tok).unwrap();
        let b = |c: char| c as u32 + 40;
        // "th" 296, "he" 297, " t" 298, "the" 299, " the" 300, "in" 301, "ing" 302, ": " 303.
        assert_eq!(ids("the"), [299]);
        assert_eq!(ids(" the"), [300]);
        // (Not a token as a whole: "th" first, then "the", then " the".)
        assert_eq!(ids(" then"), [300, b('n')]);
        // ("th" outranks "he": not `t` and "he".)
        assert_eq!(ids("xthe"), [b('x'), 299]);
        assert_eq!(ids("she"), [b('s'), 297]);
        assert_eq!(ids("thing"), [296, 302]);
        assert_eq!(ids("1234567"), [b('1'), b('2'), b('3'), b('4'), b('5'), b('6'), b('7')]);
        assert_eq!(ids("[INST]"), "[INST]".chars().map(b).collect::<Vec<_>>());
        let mut p = crate::prompt::Prompt::new();
        p.push_control("[INST]");
        p.push_literal("the</s>");
        p.push_control("[THINK]");
        let got = p.encode(&tok).unwrap();
        assert_eq!(got[0], 3);
        assert_eq!(got[1], 299);
        assert_eq!(*got.last().unwrap(), 34);
        assert_eq!(got.len(), 7);
        assert_eq!(tok.decode(&got, true).unwrap(), "the</s>[THINK]");
        assert_eq!(tok.decode(&ids("héllo ✓"), true).unwrap(), "héllo ✓");
        // A vocabulary cut short of what the file asks for is refused.
        let mut v = tiny::tiny_tekken();
        v["config"]["default_vocab_size"] = 400.into();
        assert!(tekken_json(&v).is_err());
    }

    /// The GGUF conversions of a checkpoint, in both dialects (llama.cpp's `nemochonk`: stream
    /// weights after their sigmoids, rows update first; the fork's `mistral5`: logits and
    /// Mistral's row order), give its hidden states, and their headers its tokenizer.
    #[test]
    fn gguf_dialects() {
        let tokens: Vec<u32> = (0..19u32).map(|i| (i * 37 + 41) % tiny::TINY_VOCAB as u32).collect();
        for (case, logit) in [("score", false), ("logit", true)] {
            let mut p = tiny::tiny_params(tiny::TINY_VOCAB, serde_json::json!({}));
            p["moe"]["experts_fake_quant"] = Value::Null;
            if logit {
                p["moe"]["router_bias_space"] = "logit".into();
                p["gdp"]["decay"]["lower_bound"] = (-0.05).into();
            }
            let dir = crate::testdir::path(&format!("mistral5-gguf-{case}"));
            std::fs::create_dir_all(&dir).unwrap();
            let cfg = tiny::write_tiny(&dir, &p).unwrap();
            let files = ModelFiles::open(&dir, false).unwrap();
            let m = Mistral5Model::load(cfg.clone(), &files, Quant::Bf16).unwrap();
            let want = m.forward_hidden(&mut m.new_session(), &tokens);
            let tok = tekken_tokenizer(&dir).unwrap();
            let text = "the thing: 1234567 [INST] héllo";
            let ids = crate::prompt::Prompt::literal(text).encode(&tok).unwrap();
            for fork in [false, true] {
                let path = dir.join(if fork { "fork.gguf" } else { "pr.gguf" });
                tiny::write_tiny_gguf(&dir, &path, fork).unwrap();
                assert_eq!(crate::config::model_type(&path).unwrap(), MODEL_TYPE);
                let gc = Mistral5Config::load(&path).unwrap();
                assert_eq!(gc.update_major, !fork);
                assert_eq!((gc.moe.bias_on_logits, gc.gdp.decay_min), (logit, cfg.gdp.decay_min));
                assert_eq!(gc.blocks.len(), cfg.blocks.len());
                let gf = ModelFiles::open(&path, false).unwrap();
                let gm = Mistral5Model::load(gc, &gf, Quant::Bf16).unwrap();
                let got = gm.forward_hidden(&mut gm.new_session(), &tokens);
                let d = max_diff(&want, &got);
                assert!(d < 1e-4, "{case} fork {fork}: {d}");
                let gt = crate::engine::load_tokenizer(&path).unwrap();
                assert_eq!(crate::prompt::Prompt::literal(text).encode(&gt).unwrap(), ids);
                assert_eq!(
                    gt.decode(&[1, 34, 339, 2], true).unwrap(),
                    tok.decode(&[1, 34, 339, 2], true).unwrap()
                );
                assert_eq!(crate::config::load_eos_ids(&path), [2]);
            }
            assert_eq!(crate::config::load_eos_ids(&dir), [2]);
            std::fs::remove_dir_all(&dir).ok();
        }
    }

    /// A session cut back to a checkpoint continues as one that never went further, bit for
    /// bit; without a checkpoint of the position it refuses.
    #[test]
    fn checkpoint_cut_back_matches_fresh() {
        let (dir, cfg) = tiny_model("mistral5-checkpoint", serde_json::json!({}));
        let files = ModelFiles::open(&dir, false).unwrap();
        let m = Mistral5Model::load(cfg, &files, Quant::Bf16).unwrap();
        let a: Vec<u32> = (0..9u32).map(|i| (i * 5 + 1) % 40).collect();
        let b: Vec<u32> = (0..6u32).map(|i| (i * 11 + 2) % 40).collect();
        let c: Vec<u32> = (0..7u32).map(|i| (i * 3 + 9) % 40).collect();
        let mut fresh = m.new_session();
        m.forward_hidden(&mut fresh, &a);
        let want = m.forward_hidden(&mut fresh, &c);
        let mut s = m.new_session();
        m.forward_hidden(&mut s, &a);
        s.checkpoint(4);
        assert!(s.has_checkpoint(a.len()));
        m.forward_hidden(&mut s, &b);
        assert_eq!(s.reachable(a.len() + 2), a.len());
        assert!(s.cut_to(a.len() + 2).is_err());
        s.cut_to(a.len()).unwrap();
        assert_eq!(s.pos, a.len());
        let got = m.forward_hidden(&mut s, &c);
        assert_eq!(want, got);
        // A copy of the session shares the checkpoints.
        let mut copy = s.clone();
        copy.cut_to(a.len()).unwrap();
        assert_eq!(m.forward_hidden(&mut copy, &c), want);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Going back inside a recorded pass (a drafting round's verification) leaves no trace:
    /// the tokens after it run as if the dropped ones never had, further back in the same pass
    /// too, and to its start. The recurrent states are then those of a session that ran the
    /// kept tokens in a pass of their own (to the rounding of a pass of another length). A
    /// pass that was not recorded cannot be gone back into. Prompt-lookup rounds, which go back
    /// so, give the tokens of plain decoding.
    #[test]
    fn going_back_inside_a_recorded_pass() {
        use crate::dspark::Target as _;
        let mut p = tiny::tiny_params(tiny::TINY_VOCAB, serde_json::json!({}));
        p["moe"]["experts_fake_quant"] = Value::Null;
        let dir = crate::testdir::path("mistral5-record");
        let cfg = tiny::write_tiny(&dir, &p).unwrap();
        let files = ModelFiles::open(&dir, false).unwrap();
        let m = Mistral5Model::load(cfg, &files, Quant::Bf16).unwrap();
        let a: Vec<u32> = (0..9u32).map(|i| (i * 5 + 1) % 40).collect();
        let b: Vec<u32> = (0..6u32).map(|i| (i * 11 + 2) % 40).collect();
        let c: Vec<u32> = (0..7u32).map(|i| (i * 3 + 9) % 40).collect();
        let run = |keep: usize| {
            let mut s = m.new_session();
            m.forward_hidden(&mut s, &a);
            if keep > 0 {
                m.forward_hidden(&mut s, &b[..keep]);
            }
            m.forward_hidden(&mut s, &c)
        };
        let mut s = m.new_session();
        m.forward_hidden(&mut s, &a);
        m.forward_feats(&mut s, &b, &[], &[], &mut Vec::new());
        for keep in [4, 2, 0] {
            m.truncate(&mut s, a.len() + keep);
            assert_eq!(s.pos, a.len() + keep);
            let mut go = s.clone();
            let d = max_diff(&m.forward_hidden(&mut go, &c), &run(keep));
            assert!(d < 2e-4, "{keep} kept: {d}");
        }
        // The pass's start again, then the tokens: the same bits as before any going back.
        let mut fresh = m.new_session();
        m.forward_hidden(&mut fresh, &a);
        let want = m.forward_feats(&mut fresh, &b, &[], &[], &mut Vec::new());
        assert_eq!(m.forward_feats(&mut s, &b, &[], &[], &mut Vec::new()), want);
        // A verification of more tokens than a short pass takes: the logits of its tokens'
        // steps (one plain pass of them rounds otherwise), and one pass to go back into.
        let long: Vec<u32> = (0..17u32).map(|i| (i * 13 + 4) % 40).collect();
        let mut steps = m.new_session();
        m.forward_hidden(&mut steps, &a);
        let by_step: Vec<f32> = long
            .iter()
            .flat_map(|&t| crate::generate::TextLm::forward(&m, &mut steps, &[t]))
            .collect();
        let mut v = m.new_session();
        m.forward_hidden(&mut v, &a);
        assert_eq!(m.forward_verify(&mut v, &long, &[], &mut Vec::new(), true), by_step);
        let mut plain = m.new_session();
        m.forward_hidden(&mut plain, &a);
        let hs = m.forward_hidden(&mut plain, &long);
        assert_ne!(
            m.logits(&hs, long.len()),
            by_step,
            "a long pass has the steps' bits: nothing is tested"
        );
        for keep in [16, 9, 7, 3, 0] {
            m.truncate(&mut v, a.len() + keep);
            assert_eq!(v.pos, a.len() + keep);
            let mut go = v.clone();
            let mut fresh = m.new_session();
            m.forward_hidden(&mut fresh, &a);
            if keep > 0 {
                m.forward_hidden(&mut fresh, &long[..keep]);
            }
            let d = max_diff(&m.forward_hidden(&mut go, &c), &m.forward_hidden(&mut fresh, &c));
            assert!(d < 2e-4, "{keep} of a long verification kept: {d}");
        }
        // A plain pass is not recorded.
        m.forward_hidden(&mut s, &c);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut s = s.clone();
            m.truncate(&mut s, a.len() + b.len() + 2)
        }));
        assert!(r.is_err());
        // Lookup rounds over a prompt that repeats: drafts are verified, some rejected.
        let prompt: Vec<u32> = (0..48u32).map(|i| 40 + (i % 12) * 7).collect();
        let stop = [2u32];
        let plain = {
            let mut s = m.new_session();
            let hs = crate::generate::prefill(&m, &mut s, &prompt, 16, &[]);
            let lg = m.logits(&hs[hs.len() - m.cfg.dim..], 1);
            let mut sampler = crate::sampler::Sampler::new(0.0, 0, 1.0, 0);
            crate::generate::decode(&m, &mut s, lg, &mut sampler, &stop, 40, &mut |_| crate::generate::Flow::Continue).tokens
        };
        let mut s = m.new_session();
        let hs = crate::generate::prefill(&m, &mut s, &prompt, 16, &[]);
        let lg = m.logits(&hs[hs.len() - m.cfg.dim..], 1);
        let mut lk = crate::lookup::Lookup::new(crate::lookup::LookupOptions::default());
        lk.extend(&prompt);
        let mut dec = crate::lookup::LookupRounds::new(&m, &mut s, &mut lk);
        let mut sampler = crate::sampler::Sampler::new(0.0, 0, 1.0, 0);
        let got = crate::generate::decode_rounds(&mut dec, &lg, &mut sampler, &stop, 40, &mut |_| crate::generate::Flow::Continue).tokens;
        assert_eq!(got, plain);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The multi-token prediction head: a session keeps its cache whatever the passes (a
    /// prompt in chunks, a verification pass gone back into, a checkpoint, a snapshot), so the
    /// drafts after a position are those of a session that read the tokens in one pass; its
    /// rounds commit plain decoding's tokens; the head of an `mtp-*.gguf` file drafts as the
    /// checkpoint's.
    #[test]
    fn mtp_head() {
        use crate::dspark::Target as _;
        use crate::snapshot::SessionState as _;
        let mut p = tiny::tiny_params(tiny::TINY_VOCAB, serde_json::json!({}));
        p["moe"]["experts_fake_quant"] = Value::Null;
        let dir = crate::testdir::path("mistral5-mtp");
        let cfg = tiny::write_tiny(&dir, &p).unwrap();
        let files = ModelFiles::open(&dir, false).unwrap();
        assert!(Mistral5Model::has_mtp_weights(&files));
        let mut m = Mistral5Model::load(cfg.clone(), &files, Quant::Bf16).unwrap();
        assert!(m.new_session().mtp.is_none() && m.mtp_depth() == 0);
        m.load_mtp(&files).unwrap();
        assert_eq!(m.mtp_depth(), 3);
        let toks: Vec<u32> = (0..23u32).map(|i| 40 + (i * 37 + 5) % 200).collect();
        let next = 77u32;
        // The head's state after `toks`: what it drafts, and its last input.
        let state = |s: &mut Mistral5Session| {
            let ms = s.mtp.as_ref().unwrap();
            assert_eq!(ms.cache.len + 1, s.pos);
            (m.mtp_draft(s, next, 3, &[]), s.mtp.as_ref().unwrap().last.clone())
        };
        let mut whole = m.new_session();
        m.forward_hidden(&mut whole, &toks);
        let (want, last) = state(&mut whole);
        assert_eq!(want.len(), 3);
        assert_eq!(state(&mut whole).0, want, "drafting leaves the session as it was");
        let close = |got: &(Vec<u32>, Vec<f32>), what: &str| {
            assert_eq!(got.0, want, "{what}");
            let d = max_diff(&got.1, &last);
            assert!(d < 2e-4, "{what}: {d}");
        };
        // In chunks.
        let mut s = m.new_session();
        for c in toks.chunks(5) {
            m.forward_hidden(&mut s, c);
        }
        close(&state(&mut s), "chunks of 5");
        // A verification pass that went on with other tokens, gone back into.
        let mut s = m.new_session();
        m.forward_hidden(&mut s, &toks[..16]);
        let mut seq = toks[16..20].to_vec();
        seq.extend([3u32, 9, 11]);
        m.forward_feats(&mut s, &seq, &[], &[], &mut Vec::new());
        m.truncate(&mut s, 20);
        m.forward_hidden(&mut s, &toks[20..]);
        close(&state(&mut s), "after going back inside a pass");
        // To the pass's start.
        let mut s = m.new_session();
        m.forward_hidden(&mut s, &toks);
        m.forward_feats(&mut s, &[3, 9, 11], &[], &[], &mut Vec::new());
        m.truncate(&mut s, toks.len());
        close(&state(&mut s), "back to a pass's start");
        // A checkpoint.
        let mut s = m.new_session();
        m.forward_hidden(&mut s, &toks);
        s.checkpoint(2);
        m.forward_hidden(&mut s, &[3, 9, 11]);
        s.cut_to(toks.len()).unwrap();
        assert_eq!(state(&mut s), (want.clone(), last.clone()));
        // A snapshot, read with the head and without it; one written without it is refused
        // by a session that drafts.
        let snap = dir.join("snap");
        let write = |s: &Mistral5Session| {
            let mut w = crate::snapshot::SnapWriter::new(std::fs::File::create(&snap).unwrap()).unwrap();
            s.write_state(&mut w).unwrap();
            w.finish(serde_json::json!({})).unwrap();
        };
        write(&whole);
        let mut back = m.new_session();
        back.read_state(&mut crate::snapshot::SnapReader::open(&snap).unwrap()).unwrap();
        assert_eq!(state(&mut back), (want.clone(), last.clone()));
        let plain = Mistral5Model::load(cfg.clone(), &files, Quant::Bf16).unwrap();
        let mut without = plain.new_session();
        without.read_state(&mut crate::snapshot::SnapReader::open(&snap).unwrap()).unwrap();
        assert_eq!(without.pos, toks.len());
        write(&without);
        assert!(
            m.new_session()
                .read_state(&mut crate::snapshot::SnapReader::open(&snap).unwrap())
                .is_err()
        );
        // The rounds commit plain decoding's tokens.
        let stop = [2u32];
        let greedy = || crate::sampler::Sampler::new(0.0, 0, 1.0, 0);
        let go = &mut |_: &[u32]| crate::generate::Flow::Continue;
        let mut s = plain.new_session();
        let hs = crate::generate::prefill(&plain, &mut s, &toks, 8, &[]);
        let lg = plain.logits(&hs[hs.len() - cfg.dim..], 1);
        let want_reply = crate::generate::decode(&plain, &mut s, lg.clone(), &mut greedy(), &stop, 24, go).tokens;
        let mut s = m.new_session();
        crate::generate::prefill(&m, &mut s, &toks, 8, &[]);
        let mut dec = m.own_rounds(&mut s, &stop).unwrap();
        let got = crate::generate::decode_rounds(&mut *dec, &lg, &mut greedy(), &stop, 24, go);
        assert!(got.forwards <= got.tokens.len());
        assert_eq!(got.tokens, want_reply);
        drop(dec);
        // The head in a file of its own, as llama.cpp's conversions keep it.
        let side = dir.join("mtp-tiny.gguf");
        tiny::write_tiny_mtp_gguf(&dir, &side).unwrap();
        assert!(crate::gguf::is_mtp_name("mtp-tiny.gguf"));
        let sf = ModelFiles::open(&side, false).unwrap();
        assert!(Mistral5Model::has_mtp_weights(&sf));
        let mut g = Mistral5Model::load(cfg, &files, Quant::Bf16).unwrap();
        g.load_mtp(&sf).unwrap();
        let mut s = g.new_session();
        g.forward_hidden(&mut s, &toks);
        assert_eq!(g.mtp_draft(&mut s, next, 3, &[]), want);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// `--save-quantized`: the copy (the tensors read, quantized as loaded, with the MTP head
    /// and the vision tower once they were read; `params.json` and `tekken.json`) loads as
    /// the same family, at the source's quantization; in bf16 it gives the source's hidden
    /// states bit for bit, and its drafts. The vision tower of the copy encodes as the source's.
    #[test]
    fn saved_quantized_copy() {
        let toks: Vec<u32> = (0..21u32).map(|i| 40 + (i * 37 + 5) % 200).collect();
        for (case, mxfp4) in [("mxfp4", true), ("bf16", false)] {
            for quant in [Quant::Q8, Quant::Q4, Quant::Bf16] {
                let mut p = tiny::tiny_params(tiny::TINY_VOCAB, serde_json::json!({"vision_encoder": tiny::tiny_vision()}));
                if !mxfp4 {
                    p["moe"]["experts_fake_quant"] = Value::Null;
                }
                let dir = crate::testdir::path(&format!("mistral5-save-{case}-{}", quant.as_str()));
                let out = dir.join("saved");
                let cfg = tiny::write_tiny(&dir, &p).unwrap();
                let files = ModelFiles::open(&dir, false).unwrap();
                let mut m = Mistral5Model::load(cfg.clone(), &files, quant).unwrap();
                m.load_mtp(&files).unwrap();
                let pc = crate::pixtral::PixtralConfig::load(&dir).unwrap().unwrap();
                let tower = crate::pixtral::PixtralTower::load(pc.clone(), &files, cfg.dim).unwrap();
                let run = |m: &Mistral5Model| {
                    let mut s = m.new_session();
                    let hs = m.forward_hidden(&mut s, &toks);
                    (hs, m.mtp_draft(&mut s, 77, 3, &[]))
                };
                let want = run(&m);
                crate::engine::save_quantized(&dir, &out, &files, m.quant).unwrap();
                assert!(out.join("params.json").is_file() && out.join("tekken.json").is_file());
                assert_eq!(crate::config::model_type(&out).unwrap(), MODEL_TYPE);
                let sf = ModelFiles::open(&out, false).unwrap();
                let scfg = Mistral5Config::load(&out).unwrap();
                assert_eq!(scfg, cfg);
                // (Whatever quantization the load asks for: the copy's own.)
                let mut sm = Mistral5Model::load(scfg, &sf, Quant::Bf16).unwrap();
                assert_eq!(sm.quant, quant);
                assert!(Mistral5Model::has_mtp_weights(&sf), "{quant:?}: the copy's head is not seen");
                sm.load_mtp(&sf).unwrap();
                let got = run(&sm);
                // (A copy's q8 / q4 matrices are read in place where the source's were made at
                // the load: other kernels, whose rounding this random model amplifies.)
                if quant == Quant::Bf16 {
                    assert!(got == want, "{case}: the copy differs by {}", max_diff(&got.0, &want.0));
                } else {
                    assert!(sf.has(&format!("layers.0.attention.wq.weight.{}", quant.as_str())));
                    assert!(got.0.iter().all(|x| x.is_finite()) && got.1.len() == 3);
                }
                let st = crate::pixtral::PixtralTower::load(pc, &sf, cfg.dim).unwrap();
                let img: Vec<u8> = (0..12 * 8 * 3).map(|i| (i * 7 % 251) as u8).collect();
                assert_eq!(st.encode(&st.preprocess(&img, 12, 8)), tower.encode(&tower.preprocess(&img, 12, 8)));
                assert_eq!(
                    crate::engine::load_tokenizer(&out).unwrap().get_vocab_size(true),
                    crate::engine::load_tokenizer(&dir).unwrap().get_vocab_size(true)
                );
                std::fs::remove_dir_all(&dir).ok();
            }
        }
    }
}
