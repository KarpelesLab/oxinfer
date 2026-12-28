//! DSpark speculative decoding (DeepSeek's DeepSpec, llama.cpp `--spec-type draft-dspark`, vLLM
//! `dspark`): a small draft model that reads the target model's hidden states and proposes a
//! whole block of tokens per forward pass.
//!
//! A draft is a DFlash block-diffusion backbone plus a semi-autoregressive "Markov" head:
//!
//! - Context: for every position the target model has processed, the residual streams entering
//!   a few target layers ([`DsparkConfig::target_layers`]; the layer count stands for the last
//!   layer's output) are concatenated, projected by `fc`, RMS-normed (`hidden_norm`), and each
//!   draft layer turns that into its own key / value cache entry (no attention norm on this
//!   path).
//! - Block: the last committed token (the "anchor", not yet run by the target) at position `n`,
//!   followed by mask embeddings at `n + 1..` (a learned table, or the embedding of a mask
//!   token), goes through the draft layers attending to the cached context of the positions
//!   before `n` (within a window on sliding layers) and to the block (all of it, or the rows up
//!   to its own on causal layers). The final-normed states go through the LM head (the draft's
//!   own or the target's, soft-capped with the draft's own cap); with `sample_from_anchor` slot
//!   `i` predicts the token at `n + i + 1`, otherwise the anchor row is unused and mask row `i`
//!   predicts the token at its own position (z-lab's DFlash layout).
//! - Markov head: each slot's logits get a low-rank bias keyed on the previous token
//!   (`markov_w2 * f(markov_w1[prev])`), chained across the block; the "rnn" variant carries a
//!   gated state through a joint projection of `[state, markov_w1[prev], hidden]`. The chain uses
//!   the drafted tokens, so the draft distribution of each slot is exactly what it was drawn from.
//! - Confidence head (optional): `sigmoid(w . [hidden, markov_w1[prev]] + b)` estimates the
//!   probability that a slot is accepted; [`DsparkOptions::conf_min`] cuts the block there.
//!
//! Backbones: the dense MLA layers of the Mistral Large 4 draft (latent K = V cache, llama.cpp's
//! `graph_mistral_large4`), and grouped-query attention layers: Qwen3 (DeepSpec
//! `Qwen3DSparkModel`, SpecForge / RadixArk `DSparkDraftModel`, NVIDIA Model Optimizer, z-lab
//! `DFlashDraftModel` with a Markov head, vLLM speculators `DSparkDraftModel`) and Gemma 4
//! (DeepSpec `Gemma4DSparkModel`: K = V attention, sandwich norms, proportional RoPE, GELU).
//! Drafts load from a Hugging Face folder (`config.json` + safetensors) or a llama.cpp `dflash`
//! GGUF.
//!
//! DSpine drafts (Tencent, `DFlashDraftModel` with `dflash_config.selected_prefix_code_bridge`)
//! are a causal DFlash backbone with a "code bridge" in place of the Markov head, see `Bridge`.
//!
//! The target verifies `[anchor, drafts..]` in one pass and keeps the drafts that are the tokens
//! it chooses itself (greedy or sampled: [`crate::lookup::accept`], as [`crate::qwen_mtp`]); the
//! features of the committed positions then join the draft's cache.
//! The target side is the [`Target`] trait.

use crate::generate::TextLm;
use crate::gguf::{Header, Value};
use crate::kernels::*;
use crate::model::{LayerCache, Lin, Quant, Table, linear, linear_multi, linear_rows_device, load_lin};
use crate::qwen_mtp::MtpStats;
use crate::safetensors::ModelFiles;
use crate::sampler::{Dist, Sampler};
use anyhow::{Context, Result, bail};
use serde_json::Value as Json;
use std::path::{Path, PathBuf};

/// What a DSpark draft needs from its target model.
pub trait Target: TextLm {
    /// Runs `tokens` like [`TextLm::forward_hidden_mm`] (final-normed hidden states `[t,
    /// hidden]`) and writes to `feats` the residual stream entering each of `layers` (`[t,
    /// layers.len() * hidden]`; the layer count stands for the last layer's output before the
    /// final norm). Must allow [`Target::truncate`] back to any position inside `tokens`.
    fn forward_feats(
        &self,
        sess: &mut Self::Sess,
        tokens: &[u32],
        mm: &[(usize, &[f32])],
        layers: &[usize],
        feats: &mut Vec<f32>,
    ) -> Vec<f32>;
    /// [`Target::forward_feats`] for a chunk of a prompt (the prefill passes, not verification:
    /// where the model has faster kernels for a few prompt tokens whose rounding differs from
    /// one-token steps, it may use them).
    fn prefill_feats(
        &self,
        sess: &mut Self::Sess,
        tokens: &[u32],
        mm: &[(usize, &[f32])],
        layers: &[usize],
        feats: &mut Vec<f32>,
    ) -> Vec<f32> {
        self.forward_feats(sess, tokens, mm, layers, feats)
    }
    /// The verification pass: [`Target::forward_feats`] without multimodal inputs, returning the
    /// logits `[t, vocab]` of every token (a GPU pass where the model has one). With `fast`, a
    /// GPU pass may use batched kernels whose rounding differs from one-token steps
    /// ([`DsparkOptions::fast_verify`]).
    fn forward_verify(&self, sess: &mut Self::Sess, tokens: &[u32], layers: &[usize], feats: &mut Vec<f32>, fast: bool) -> Vec<f32> {
        let _ = fast;
        let hs = self.forward_feats(sess, tokens, &[], layers, feats);
        self.logits(&hs, tokens.len())
    }
    /// The logits of a reply's first token from the hidden state of the prompt's last token,
    /// as the target's plain decoding computes them (Qwen and Gemma: the head on the device's
    /// matrix-vector kernels where there is one, whose rounding is not the host head's), so
    /// that a decoder's first step has plain decoding's bits. By default [`TextLm::logits`].
    fn first_logits(&self, hidden: &[f32]) -> Vec<f32> {
        self.logits(hidden, 1)
    }
    /// The LM head matrix (`[vocab, hidden]`) for a draft that runs on the GPU, if the target
    /// has one in a form the GPU plans take.
    fn lm_head(&self) -> Option<&Lin<'_>> {
        None
    }
    /// The session's slot of GPU decoding, where it holds a device copy of its KV caches that
    /// may be freed between two passes ([`crate::gpu::decode::Slot::release_kv`]: Qwen and
    /// Gemma). A decoder's draft passes run [`crate::gpu::decode::beside`] it.
    fn device_kv_slot<'s>(&self, _sess: &'s mut Self::Sess) -> Option<&'s mut crate::gpu::decode::Slot> {
        None
    }
    /// The rows of the LM head matrix for `tokens` (`[tokens.len(), hidden]`, so that a logit is
    /// the row's dot product with a final-normed state); false, with `out` untouched, when the
    /// target cannot read single rows (the caller then runs the whole head).
    fn head_rows(&self, _tokens: &[u32], _out: &mut [f32]) -> bool {
        false
    }
    /// The row of `token` in the input embedding table (`[hidden]`, before
    /// [`Target::embed_scale`]).
    fn embed_row(&self, token: u32, out: &mut [f32]);
    /// The factor the target applies to its input embeddings (Gemma: `sqrt(hidden)`).
    fn embed_scale(&self) -> f32 {
        1.0
    }
    /// LM-head logits `[t, vocab]` without the target's own soft-capping.
    fn head_raw(&self, hidden: &[f32], t: usize) -> Vec<f32>;
    /// [`Target::head_raw`] for a draft's few rows (1 to 4) on the accelerator's matrix-vector
    /// kernels ([`crate::gpu::Backend::matvec_rows`]); None when it cannot (the caller then uses
    /// `head_raw`).
    fn head_raw_device(&self, _hidden: &[f32], _t: usize) -> Option<Vec<f32>> {
        None
    }
    fn vocab_size(&self) -> usize;
    /// Drops cached positions at or beyond `len`.
    fn truncate(&self, sess: &mut Self::Sess, len: usize);
    /// Speculative decoding with a drafting head the model itself holds, over `sess` (Mistral
    /// 5's multi-token prediction head, [`crate::mistral5::MtpRounds`]): the rounds a reply
    /// decodes with instead of plain steps, committing tokens up to one of `stop`. None (the
    /// default) when the model has no such head loaded.
    fn own_rounds<'s>(&'s self, _sess: &'s mut Self::Sess, _stop: &[u32]) -> Option<Box<dyn crate::generate::RoundDecoder + 's>> {
        None
    }
    /// Goes back to `len`, further than [`Target::truncate`] goes where the target keeps a
    /// checkpoint there ([`DsparkDecoder::plain_turn_checkpointed`]); by default `truncate`.
    fn cut_back(&self, sess: &mut Self::Sess, len: usize) {
        self.truncate(sess, len)
    }
    /// Greedy decoding with the passes chained on the device ([`TextLm::decode_greedy`]) that
    /// also appends to `feats` the features of each kept pass (as [`Target::forward_feats`]):
    /// a DSpark decoder's plain rounds back to back. None (nothing run) when the model does not.
    fn decode_greedy_feats(
        &self,
        _sess: &mut Self::Sess,
        _first: u32,
        _max: usize,
        _layers: &[usize],
        _feats: &mut Vec<f32>,
        _on: &mut dyn FnMut(u32) -> crate::generate::Chain,
    ) -> Option<usize> {
        None
    }
    /// [`Target::decode_greedy_feats`] for the device's sampling `samp`
    /// ([`TextLm::decode_sampled`]: `draw(j)` gives pass `j`'s uniform).
    #[allow(clippy::too_many_arguments)]
    fn decode_sampled_feats(
        &self,
        _sess: &mut Self::Sess,
        _first: u32,
        _max: usize,
        _layers: &[usize],
        _feats: &mut Vec<f32>,
        _samp: &crate::sampler::DeviceSampling,
        _draw: &mut dyn FnMut(usize) -> f32,
        _on: &mut dyn FnMut(u32) -> crate::generate::Chain,
    ) -> Option<usize> {
        None
    }
}

/// A target whose sessions keep checkpoints of earlier positions to go back to beyond what
/// [`Target::truncate`] reaches (Inkling-2's convolutions and sliding windows, DeepSeek V4's
/// windows and compressors): what [`DsparkDecoder::checkpoint`] and [`DsparkDecoder::cut_to`]
/// build on.
pub trait CheckpointTarget: Target {
    /// Takes a checkpoint of the session's current position, keeping at most `max`.
    fn checkpoint(&self, sess: &mut Self::Sess, max: usize);
    /// Whether the session has a checkpoint of position `pos`.
    fn has_checkpoint(&self, sess: &Self::Sess, pos: usize) -> bool;
    /// The latest position up to `len` (below the current one) the session can go back to; 0
    /// when none.
    fn reachable(&self, sess: &Self::Sess, len: usize) -> usize;
    /// Goes back to `len`, a position [`CheckpointTarget::reachable`] gave.
    fn cut_to(&self, sess: &mut Self::Sess, len: usize) -> Result<()>;
}

/// The draft's decoder layers.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum Backbone {
    /// Mistral Large 4's dense MLA layers: latent (`kv_lora_rank`), non-rotary / rotary
    /// query-key and value head sizes.
    Mla { lat: usize, dn: usize, dr: usize, vd: usize },
    /// Grouped-query attention layers (Qwen3 or Gemma 4 style).
    Gqa(GqaConfig),
    /// Full DeepSeek V4 or V4.1 (`v41`) stages (hyper-connections, window-only attention, MoE;
    /// `crate::deepseek4`).
    Ds4(Box<crate::config::DeepSeek4Config>),
}

/// Shapes and variants of grouped-query attention draft layers.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct GqaConfig {
    pub n_kv: usize,
    pub head_dim: usize,
    /// No value projection: the values are the raw keys (Gemma 4 `attention_k_eq_v`).
    pub k_eq_v: bool,
    /// Values get a weightless RMSNorm (Gemma 4).
    pub v_norm: bool,
    /// Gemma 4's sandwich norms (post-attention, pre- and post-feed-forward) and layer scalars.
    pub sandwich: bool,
    /// GELU (tanh) feed-forward instead of SiLU.
    pub gelu: bool,
    /// MiniMax M3's clamped "swigluoai" feed-forward (alpha 1.702, limit 7) instead of SiLU.
    pub oai: bool,
    pub attn_scale: f32,
    /// Leading dims of each head rotated (rotate-half pairs `(i, i + rope_dims / 2)`).
    pub rope_dims: usize,
    /// Gemma 4's "proportional" RoPE: of the `rope_dims / 2` frequencies (computed over
    /// `rope_dims`), only this fraction is non-zero.
    pub rope_proportion: f64,
}

/// How the block's mask rows are embedded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum MaskEmbed {
    /// A learned table of `block_size - 1` rows (`mask_embd`).
    Learned,
    /// The embedding of this token id.
    Token(u32),
}

/// The draft's hyperparameters.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct DsparkConfig {
    pub hidden: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub inter: usize,
    pub eps: f32,
    pub backbone: Backbone,
    /// Per layer: context positions the block attends to (0: all).
    pub windows: Vec<usize>,
    /// Per layer: whether block row `i` sees only rows `..=i` of the block.
    pub causal: Vec<bool>,
    /// Trained block: drafts per pass with `sample_from_anchor`, else one more slot than drafts.
    pub block_size: usize,
    pub sample_from_anchor: bool,
    /// Target layers whose input residual is read (the target layer count = its last output).
    pub target_layers: Vec<usize>,
    pub softcap: Option<f32>,
    pub rope: crate::config::YarnParams,
    pub mask: MaskEmbed,
    /// Factor on the block's token embeddings (None: the target's, [`Target::embed_scale`]).
    pub embed_scale: Option<f32>,
    /// DSpine's code bridge between the layers and its refinement of the drafts.
    pub bridge: Option<BridgeConfig>,
    /// DFlash-2's block convolutions and candidate selector (Muse Glimmer's drafters).
    pub dflash2: Option<Dflash2Config>,
}

/// What DFlash-2 (z-lab, `DFlash2DraftModel`; llama.cpp's `dflash` files with
/// `dflash.conv_kernel_size`) adds to a DFlash backbone whose mask rows predict their own
/// positions:
///
/// - **Convolutions over the block.** Around the attention and around the MLP of every layer,
///   the sublayer's normed input `x` (`[rows, H]`) gives per row the coefficients
///   `kernel_projection(x)` (`[2, taps, H / group]`); the sublayer then reads `conv(x, side
///   0)` and its output `y` becomes `conv(y, side 1)`, where `conv(v, side)[r] = sum over taps
///   t of (base_kernel[side][t] + coefficient[side][t] of the channel's group) * v[r - t]`
///   (rows before the block's first are zeros; the base kernel has a weight per channel).
/// - **A candidate selector** in place of a Markov head: of each mask row's logits the
///   `top_k` largest stay candidates, and a candidate `c` scores `logit[c] +
///   (predecessor_codebook[prev] * hidden_projection(h_row)) . successor_codebook[c]`, `prev`
///   the token chosen for the row before (the anchor for the first). The other tokens are out.
/// - Every row sees the context positions within the window of its own position (keys at a
///   distance below `sliding_window`), not those of the anchor's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Dflash2Config {
    pub taps: usize,
    pub group: usize,
    pub rank: usize,
    pub top_k: usize,
}

impl Dflash2Config {
    fn of(taps: Option<usize>, group: Option<usize>, rank: Option<usize>, top_k: Option<usize>, hidden: usize) -> Result<Option<Self>> {
        let (Some(taps), Some(group)) = (taps, group) else {
            if rank.is_some_and(|r| r > 0) || top_k.is_some_and(|k| k > 0) {
                bail!("a DFlash draft with a candidate selector and no block convolutions is not supported");
            }
            return Ok(None);
        };
        let (rank, top_k) = (rank.unwrap_or(0), top_k.unwrap_or(0));
        if taps == 0 || group == 0 || !hidden.is_multiple_of(group) || rank == 0 || top_k == 0 {
            bail!("bad DFlash-2 sizes: {taps} taps, groups of {group}, selector rank {rank}, top {top_k}");
        }
        Ok(Some(Self { taps, group, rank, top_k }))
    }
}

/// The sizes of a DSpine code bridge (`dflash_config.selected_prefix_code_bridge`).
#[derive(Clone, Debug, PartialEq, Default)]
#[non_exhaustive]
pub struct BridgeConfig {
    /// Width of a position's code (and of the per-token codebook rows).
    pub code: usize,
    /// Width of the gated message a position receives from its predecessor.
    pub rank: usize,
    pub eps: f32,
    /// Candidates per slot the refinement chooses among (the top of the backbone's logits).
    pub top_k: usize,
}

fn default_rope(theta: f64) -> crate::config::YarnParams {
    crate::config::YarnParams {
        rope_theta: theta,
        rope_type: Some("default".into()),
        factor: None,
        original_max_position_embeddings: None,
        beta_fast: None,
        beta_slow: None,
        attention_factor: None,
        mscale: None,
        mscale_all_dim: None,
        truncate: None,
    }
}

impl DsparkConfig {
    /// A llama.cpp `dflash` GGUF's metadata (or a `dspark` one, from llama.cpp's DSpark branch:
    /// the same keys under `dspark.`, without the Gemma 4 scales, which are then Gemma's).
    pub fn from_header(h: &Header) -> Result<Self> {
        let arch = h.arch();
        if !matches!(arch, "dflash" | "dspark") {
            bail!("not a DFlash / DSpark draft (GGUF architecture {arch:?})");
        }
        let get = |k: &str| h.get(&format!("{arch}.{k}"));
        // Per-layer arrays (`head_count_kv` in the DSpark branch's Gemma files) must be uniform.
        let u = |k: &str| match get(k) {
            Some(Value::Array(a)) => {
                let v: Vec<u64> = a.iter().filter_map(Value::as_u64).collect();
                (v.len() == a.len() && v.first().is_some_and(|f| v.iter().all(|x| x == f))).then(|| v[0] as usize)
            }
            v => v.and_then(Value::as_u64).map(|v| v as usize),
        };
        let need = |k: &str| u(k).with_context(|| format!("DSpark GGUF has no (uniform) {arch}.{k}"));
        let f = |k: &str| get(k).and_then(Value::as_f64);
        let b = |k: &str| match get(k) {
            Some(Value::Bool(v)) => Some(*v),
            _ => None,
        };
        let target_layers: Vec<usize> = get("target_layers")
            .and_then(Value::as_array)
            .context("DSpark GGUF has no dflash.target_layers")?
            .iter()
            .map(|v| v.as_u64().map(|x| x as usize).context("bad dflash.target_layers"))
            .collect::<Result<_>>()?;
        // DeepSeek V4: full DeepSeek V4 stages (hyper-connections, MoE), `crate::deepseek4`.
        if get("hyper_connection.count").is_some() {
            let mut json = h.deepseek4_config()?;
            // DeepSeek V4.1's stages: one-pass hyper-connections without an `hc_head`, no norm on
            // the query heads ([`crate::deepseek4::Ds4Draft`]).
            if b("hyper_connection.single_pass") == Some(true) {
                json["v41"] = true.into();
            }
            let ds = crate::config::DeepSeek4Config::from_json(json)?;
            let Some(noise) = h.get("tokenizer.ggml.mask_token_id").and_then(Value::as_u64) else {
                bail!("bad DeepSeek V4 DSpark metadata (no mask token)");
            };
            let n_layers = ds.num_hidden_layers;
            let c = Self {
                hidden: ds.hidden_size,
                n_layers,
                n_heads: ds.num_attention_heads,
                inter: ds.moe_intermediate_size,
                eps: ds.rms_norm_eps as f32,
                windows: vec![ds.sliding_window; n_layers],
                causal: vec![false; n_layers],
                block_size: need("block_size")?,
                sample_from_anchor: !matches!(get("sample_from_anchor"), Some(Value::Bool(false))),
                target_layers,
                softcap: None,
                rope: default_rope(ds.rope_theta),
                mask: MaskEmbed::Token(noise as u32),
                embed_scale: None,
                bridge: None,
                dflash2: None,
                backbone: Backbone::Ds4(Box::new(ds)),
            };
            if c.block_size < 2 || c.target_layers.is_empty() {
                bail!("bad DeepSeek V4 DSpark metadata (block size, target layers)");
            }
            return Ok(c);
        }
        let theta = f("rope.freq_base").unwrap_or(10_000.0);
        let mla = u("attention.kv_lora_rank");
        let rope = match get("rope.scaling.type").and_then(Value::as_str) {
            Some("yarn") => {
                // llama.cpp's magnitude: mscale(factor, 1) / mscale(factor, yarn_log_multiplier),
                // or mscale(factor, 1) without the multiplier; queries keep 1/sqrt(head dim).
                let log_mul = f("rope.scaling.yarn_log_multiplier").filter(|&m| m != 0.0);
                crate::config::YarnParams {
                    rope_theta: theta,
                    rope_type: Some("yarn".into()),
                    factor: f("rope.scaling.factor"),
                    original_max_position_embeddings: u("rope.scaling.original_context_length"),
                    beta_fast: f("rope.scaling.yarn_beta_fast"),
                    beta_slow: f("rope.scaling.yarn_beta_slow"),
                    attention_factor: f("rope.scaling.yarn_attn_factor").filter(|_| mla.is_none()),
                    mscale: log_mul.map(|_| 1.0),
                    mscale_all_dim: log_mul,
                    truncate: None,
                }
            }
            None | Some("none") => default_rope(theta),
            Some(t) => bail!("DSpark draft RoPE scaling {t:?} is not supported"),
        };
        let n_layers = need("block_count")?;
        let n_heads = need("attention.head_count")?;
        let hidden = need("embedding_length")?;
        let window = u("attention.sliding_window").unwrap_or(0);
        let (backbone, windows, causal) = match mla {
            Some(lat) => {
                let dr = need("rope.dimension_count")?;
                let qk = need("attention.key_length_mla")?;
                let bb = Backbone::Mla {
                    lat,
                    dn: qk.checked_sub(dr).context("dflash.attention.key_length_mla < rope dims")?,
                    dr,
                    vd: need("attention.value_length_mla")?,
                };
                (bb, vec![window; n_layers], vec![false; n_layers])
            }
            None => {
                let hd = u("attention.key_length").unwrap_or(hidden / n_heads.max(1));
                let rot = u("rope.dimension_count").unwrap_or(hd);
                let pattern: Option<Vec<bool>> = get("attention.sliding_window_pattern").and_then(Value::as_array).map(|a| {
                    a.iter()
                        .map(|v| matches!(v, Value::Bool(true)) || v.as_u64().is_some_and(|x| x != 0))
                        .collect()
                });
                let swa = |l: usize| window > 0 && pattern.as_ref().is_none_or(|p| p.get(l).copied().unwrap_or(false));
                let windows = (0..n_layers).map(|l| if swa(l) { window } else { 0 }).collect();
                // llama.cpp: one causal flag for every layer (default non-causal).
                let causal = vec![b("attention.causal").unwrap_or(false); n_layers];
                let shared_kv = !h.tensors.iter().any(|t| t.name == "blk.0.attn_v.weight");
                // Gemma 4's sandwich norms (the DSpark branch names Qwen's feed-forward input
                // norm `post_attention_norm` too, so the post-feed-forward norm tells them apart).
                let gemma = h.tensors.iter().any(|t| t.name == "blk.0.post_ffw_norm.weight");
                let bb = Backbone::Gqa(GqaConfig {
                    n_kv: need("attention.head_count_kv")?,
                    head_dim: hd,
                    k_eq_v: shared_kv,
                    v_norm: shared_kv || gemma,
                    sandwich: gemma,
                    gelu: match get("hidden_act").or_else(|| get("hidden_activation")).and_then(Value::as_str) {
                        Some(a) => matches!(a, "gelu" | "gelu_pytorch_tanh"),
                        None => gemma,
                    },
                    oai: get("hidden_activation").or_else(|| get("hidden_act")).and_then(Value::as_str) == Some("swigluoai"),
                    attn_scale: f("attention.scale")
                        .filter(|&s| s != 0.0)
                        .map_or(if gemma { 1.0 } else { (hd as f32).powf(-0.5) }, |s| s as f32),
                    rope_dims: rot,
                    rope_proportion: 1.0,
                });
                (bb, windows, causal)
            }
        };
        let mask = match mla {
            Some(_) => MaskEmbed::Learned,
            None => MaskEmbed::Token(
                h.get("tokenizer.ggml.mask_token_id")
                    .and_then(Value::as_u64)
                    .context("DSpark GGUF has no tokenizer.ggml.mask_token_id")? as u32,
            ),
        };
        // Without `embedding_scale`, a Gemma 4 draft scales its embeddings as its target does.
        let gemma = matches!(&backbone, Backbone::Gqa(g) if g.sandwich);
        let embed_scale = match f("embedding_scale").filter(|&s| s != 0.0) {
            Some(s) => Some(s as f32),
            None => (!gemma).then_some(1.0),
        };
        let dflash2 = Dflash2Config::of(
            u("conv_kernel_size"),
            u("conv_group_size"),
            u("selector_rank"),
            u("selector_top_k"),
            hidden,
        )?;
        if dflash2.is_some() && f("logit_scale").is_some_and(|s| s != 1.0) {
            bail!("a DFlash-2 draft with a logit scale is not supported");
        }
        let c = Self {
            hidden,
            n_layers,
            n_heads,
            inter: need("feed_forward_length")?,
            eps: f("attention.layer_norm_rms_epsilon").unwrap_or(1e-5) as f32,
            backbone,
            windows,
            causal,
            block_size: need("block_size")?,
            // (A DFlash-2 block's mask rows predict their own positions.)
            sample_from_anchor: dflash2.is_none() && !matches!(get("sample_from_anchor"), Some(Value::Bool(false))),
            target_layers,
            softcap: f("final_logit_softcapping").filter(|&c| c > 0.0).map(|c| c as f32),
            rope,
            mask,
            embed_scale,
            bridge: None,
            dflash2,
        };
        c.check()?;
        Ok(c)
    }

    /// A Hugging Face draft's `config.json`: DeepSpec (`Qwen3DSparkModel`, `Gemma4DSparkModel`),
    /// SpecForge / RadixArk (`DSparkDraftModel` with a `dflash_config`), NVIDIA Model Optimizer,
    /// z-lab `DFlashDraftModel` checkpoints with a Markov head, and vLLM speculators
    /// (`transformer_layer_config`).
    pub fn from_hf(raw: &Json) -> Result<Self> {
        let archs: Vec<&str> = raw
            .get("architectures")
            .and_then(Json::as_array)
            .map(|a| a.iter().filter_map(Json::as_str).collect())
            .unwrap_or_default();
        // Speculators keep the decoder layers' config apart.
        let speculators = raw.get("transformer_layer_config").is_some();
        let mut c = raw.clone();
        if let (Some(m), Some(Json::Object(t))) = (c.as_object_mut(), raw.get("transformer_layer_config")) {
            for (k, v) in t {
                m.insert(k.clone(), v.clone());
            }
        }
        let dfl = c
            .get("dflash_config")
            .or_else(|| c.get("dspark_config"))
            .cloned()
            .unwrap_or(Json::Null);
        let get = |k: &str| dfl.get(k).filter(|v| !v.is_null()).or_else(|| c.get(k).filter(|v| !v.is_null()));
        let u = |k: &str| get(k).and_then(Json::as_u64).map(|v| v as usize);
        let need = |k: &str| u(k).with_context(|| format!("DSpark config has no {k}"));
        let f = |k: &str| get(k).and_then(Json::as_f64);
        let b = |k: &str| get(k).and_then(Json::as_bool);
        let gemma = archs.iter().any(|a| a.starts_with("Gemma4"))
            || c.get("model_type").and_then(Json::as_str).is_some_and(|m| m.starts_with("gemma4"));
        let hidden = need("hidden_size")?;
        let n_heads = need("num_attention_heads")?;
        let n_layers = need("num_hidden_layers")?;
        // The target layers read: speculators name the layer whose input is read, the others
        // transformers' `hidden_states` index minus one (-1: the embeddings).
        let target_layers: Vec<usize> = if let Some(a) = c.get("aux_hidden_state_layer_ids").and_then(Json::as_array) {
            a.iter()
                .map(|v| v.as_u64().map(|x| x as usize).context("bad aux_hidden_state_layer_ids"))
                .collect::<Result<_>>()?
        } else {
            get("target_layer_ids")
                .and_then(Json::as_array)
                .context("DSpark config has no target_layer_ids")?
                .iter()
                .map(|v| {
                    v.as_i64()
                        .filter(|&x| x >= -1)
                        .map(|x| (x + 1) as usize)
                        .context("bad target_layer_ids")
                })
                .collect::<Result<_>>()?
        };
        let markov_type = get("markov_head_type").and_then(Json::as_str).unwrap_or("vanilla");
        if !matches!(markov_type, "vanilla" | "rnn") {
            bail!("DSpark Markov head type {markov_type:?} is not supported");
        }
        let (head_dim, n_kv, k_eq_v) = if gemma && b("attention_k_eq_v") == Some(true) {
            (need("global_head_dim")?, need("num_global_key_value_heads")?, true)
        } else {
            let hd = u("head_dim").unwrap_or(hidden / n_heads.max(1));
            (
                if gemma { u("global_head_dim").unwrap_or(hd) } else { hd },
                need("num_key_value_heads")?,
                false,
            )
        };
        // RoPE: `rope_parameters` (transformers 5; Gemma 4 nests it per attention type) or the
        // older `rope_theta` + `rope_scaling`.
        let mut rp = c.get("rope_parameters").cloned().unwrap_or(Json::Null);
        if let Some(full) = rp.get("full_attention") {
            rp = full.clone();
        }
        if rp.is_null() || rp.get("rope_theta").and_then(Json::as_f64).is_none() {
            let mut m = c
                .get("rope_scaling")
                .filter(|v| v.is_object())
                .cloned()
                .unwrap_or(serde_json::json!({}));
            let theta = c.get("rope_theta").and_then(Json::as_f64).unwrap_or(10_000.0);
            if let Some(o) = m.as_object_mut() {
                o.insert("rope_theta".into(), theta.into());
                if let Some(t) = o.remove("type") {
                    o.entry("rope_type").or_insert(t);
                }
            }
            rp = m;
        }
        let partial = rp
            .get("partial_rotary_factor")
            .or_else(|| c.get("partial_rotary_factor"))
            .and_then(Json::as_f64)
            .unwrap_or(1.0);
        let (rope_dims, proportion) = match rp.get("rope_type").and_then(Json::as_str) {
            Some("proportional") => (head_dim, partial),
            _ => ((head_dim as f64 * partial) as usize, 1.0),
        };
        if let Some(o) = rp.as_object_mut()
            && matches!(o.get("rope_type").and_then(Json::as_str), Some("proportional") | None)
        {
            o.insert("rope_type".into(), "default".into());
        }
        let rope: crate::config::YarnParams = serde_json::from_value(rp).context("DSpark RoPE parameters")?;
        if !matches!(rope.rope_type.as_deref(), Some("default" | "yarn")) {
            bail!("DSpark draft RoPE type {:?} is not supported", rope.rope_type);
        }
        // Sliding windows and causality per layer, as vLLM resolves them: `use_swa` makes every
        // layer sliding, else `layer_types`; sliding layers are causal within the block unless
        // `causal` (or speculators' `sliding_window_non_causal`) says otherwise.
        let layer_types: Vec<String> = c
            .get("layer_types")
            .and_then(Json::as_array)
            .map(|a| a.iter().map(|v| v.as_str().unwrap_or("").to_string()).collect())
            .unwrap_or_default();
        let use_swa = dfl.get("use_swa").and_then(Json::as_bool).unwrap_or(false);
        let any_sliding = layer_types.iter().any(|t| t == "sliding_attention");
        let window = dfl
            .get("swa_window_size")
            .and_then(Json::as_u64)
            .or_else(|| c.get("sliding_window").and_then(Json::as_u64))
            .unwrap_or(0) as usize;
        let causal_all = c
            .get("is_causal")
            .and_then(Json::as_bool)
            .or_else(|| dfl.get("causal").and_then(Json::as_bool));
        let mut windows = Vec::with_capacity(n_layers);
        let mut causal = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let lt = layer_types.get(l).map(String::as_str);
            let sliding = if layer_types.is_empty() || (use_swa && !any_sliding) {
                use_swa
            } else {
                lt == Some("sliding_attention")
            };
            if sliding && window == 0 {
                bail!("DSpark sliding attention without a window size");
            }
            windows.push(if sliding { window } else { 0 });
            let sl_causal = if speculators {
                !c.get("sliding_window_non_causal").and_then(Json::as_bool).unwrap_or(false)
            } else {
                true
            };
            causal.push(causal_all.unwrap_or(lt == Some("sliding_attention") && sl_causal));
        }
        // DeepSpec / SpecForge / speculators drafts predict from the anchor row; z-lab's DFlash
        // layout (`DFlashDraftModel`) has the mask rows predict their own positions.
        let sample_from_anchor = c
            .get("sample_from_anchor")
            .and_then(Json::as_bool)
            .unwrap_or(!archs.contains(&"DFlashDraftModel") && !archs.contains(&"DFlash2DraftModel"));
        let dflash2 = Dflash2Config::of(
            u("conv_kernel_size"),
            u("conv_group_size"),
            u("selector_rank"),
            u("selector_top_k"),
            hidden,
        )?;
        if dflash2.is_some() && (sample_from_anchor || f("output_multiplier").is_some_and(|m| m != 1.0)) {
            bail!("this DFlash-2 draft's variant is not supported (drafts read from the anchor row, or a logit multiplier)");
        }
        let mask = MaskEmbed::Token(need("mask_token_id")? as u32);
        // DSpine: a code bridge written after every layer, the last write redone per slot with
        // the token actually drafted before it. Other bridge variants are trained differently
        // (and would draft noise through this path), so they are refused.
        let bridge = match dfl.get("selected_prefix_code_bridge").filter(|v| v.is_object()) {
            Some(br) => {
                let flag = |k: &str| dfl.get(k).and_then(Json::as_bool);
                let text = |k: &str| dfl.get(k).and_then(Json::as_str);
                let every_layer = dfl
                    .get("selected_prefix_feature_layers")
                    .and_then(Json::as_array)
                    .is_some_and(|a| a.iter().map(Json::as_u64).eq((1..=n_layers as u64).map(Some)));
                let second = c.get("code_bridge_second_pass").filter(|v| v.is_object());
                let refine = dfl.get("selected_prefix_last_write_refine").filter(|v| v.is_object());
                let serial = second.is_none_or(|s| {
                    s.get("mode").and_then(Json::as_str) == Some("serial_table")
                        && s.get("first_exact").and_then(Json::as_u64) == Some(n_layers as u64 - 1)
                }) && refine.is_none_or(|r| r.get("kind").and_then(Json::as_str) == Some("exact_sender"));
                if flag("selected_prefix_feature_writes") != Some(true)
                    || text("selected_prefix_feature_write_mode") != Some("independent")
                    || flag("selected_prefix_terminal") != Some(false)
                    || text("selected_prefix_decode_mode") != Some("serial")
                    || flag("draft_block_causal") != Some(true)
                    || !every_layer
                    || !serial
                    || causal.iter().any(|c| !c)
                    || sample_from_anchor
                {
                    bail!(
                        "this DSpine draft's code bridge variant is not supported (independent writes after every layer, serial \
                         exact-sender refinement and a causal block are)"
                    );
                }
                let top_k = second
                    .and_then(|s| s.get("head_topk"))
                    .or_else(|| refine.and_then(|r| r.get("head_topk")))
                    .and_then(Json::as_u64)
                    .context("DSpine config names no refinement width (head_topk)")? as usize;
                let size = |k: &str| br.get(k).and_then(Json::as_u64).map(|v| v as usize);
                let (Some(code), Some(rank)) = (size("code_size"), size("rank")) else {
                    bail!("DSpine config has no bridge code_size / rank");
                };
                if code == 0 || rank == 0 || top_k == 0 {
                    bail!("bad DSpine bridge sizes");
                }
                Some(BridgeConfig {
                    code,
                    rank,
                    eps: br.get("eps").and_then(Json::as_f64).unwrap_or(1e-6) as f32,
                    top_k,
                })
            }
            None => None,
        };
        let cfg = Self {
            hidden,
            n_layers,
            n_heads,
            inter: need("intermediate_size")?,
            eps: f("rms_norm_eps").unwrap_or(1e-6) as f32,
            backbone: Backbone::Gqa(GqaConfig {
                n_kv,
                head_dim,
                k_eq_v,
                v_norm: gemma,
                sandwich: gemma,
                gelu: gemma
                    || matches!(
                        get("hidden_act").or_else(|| get("hidden_activation")).and_then(Json::as_str),
                        Some("gelu" | "gelu_pytorch_tanh")
                    ),
                oai: get("hidden_act").or_else(|| get("hidden_activation")).and_then(Json::as_str) == Some("swigluoai"),
                attn_scale: if gemma { 1.0 } else { (head_dim as f32).powf(-0.5) },
                rope_dims,
                rope_proportion: proportion,
            }),
            windows,
            causal,
            block_size: need("block_size")?,
            sample_from_anchor,
            target_layers,
            softcap: f("final_logit_softcapping").filter(|&c| c > 0.0).map(|c| c as f32),
            rope,
            mask,
            // Speculators embed with the verifier's raw table; the others like the target.
            embed_scale: speculators.then_some(1.0),
            bridge,
            dflash2,
        };
        cfg.check()?;
        Ok(cfg)
    }

    fn check(&self) -> Result<()> {
        let rot_ok = match &self.backbone {
            Backbone::Mla { dr, .. } => dr.is_multiple_of(2),
            Backbone::Gqa(g) => {
                g.rope_dims.is_multiple_of(2) && g.rope_dims <= g.head_dim && g.n_kv > 0 && self.n_heads.is_multiple_of(g.n_kv)
            }
            Backbone::Ds4(_) => true,
        };
        if self.block_size < 2 || self.target_layers.is_empty() || !rot_ok {
            bail!("bad DSpark metadata: {self:?}");
        }
        Ok(())
    }

    /// The most tokens one pass drafts.
    pub fn max_draft(&self) -> usize {
        if self.sample_from_anchor {
            self.block_size
        } else {
            self.block_size - 1
        }
    }

    /// Rows of one pass: the anchor and the mask rows.
    fn block_rows(&self) -> usize {
        self.max_draft() + usize::from(!self.sample_from_anchor)
    }
}

/// One dense MLA draft layer (llama.cpp `graph_mistral_large4`): absorbed latent attention, the
/// latent doubling as the value, then a SwiGLU MLP.
struct MlaLayer<'a> {
    attn_norm: Vec<f32>,
    q: Lin<'a>,    // [nh * (dn + dr), H]
    kv_a: Lin<'a>, // [lat + dr, H]
    kv_norm: Vec<f32>,
    /// Per head `[lat, dn]` (query onto the latent) and `[vd, lat]` (attended latent onto value).
    k_b: Vec<Lin<'a>>,
    v_b: Vec<Lin<'a>>,
    o: Lin<'a>, // [H, nh * vd]
}

/// One grouped-query attention draft layer (Qwen3 / Gemma 4).
struct GqaLayer<'a> {
    attn_norm: Vec<f32>,
    q: Lin<'a>,
    k: Lin<'a>,
    v: Option<Lin<'a>>,
    o: Lin<'a>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    post_attn: Option<Vec<f32>>,
    post_ffn: Option<Vec<f32>>,
    scalar: f32,
}

#[allow(clippy::large_enum_variant)] // a handful of layers
enum Attn<'a> {
    Mla(MlaLayer<'a>),
    Gqa(GqaLayer<'a>),
}

struct Layer<'a> {
    attn: Attn<'a>,
    ffn_norm: Vec<f32>,
    gate: Lin<'a>,
    up: Lin<'a>,
    down: Lin<'a>,
    /// DFlash-2: the convolutions around the attention and around the MLP.
    conv: Option<(Conv<'a>, Conv<'a>)>,
}

/// One of DFlash-2's block convolutions ([`Dflash2Config`]): the base kernel `[2, taps, H]`
/// and the projection of a row onto its coefficients `[2 * taps * H / group, H]`.
struct Conv<'a> {
    base: Vec<f32>,
    proj: Lin<'a>,
}

/// DFlash-2's candidate selector ([`Dflash2Config`]): the codebooks `[vocab, rank]` and the
/// projection of a row `[rank, H]`.
struct Selector<'a> {
    pred: Table<'a>,
    succ: Table<'a>,
    hidden: Lin<'a>,
}

/// The Markov head: `markov_w1` `[V, R]` embeds the previous token, `markov_w2` `[V, R]` maps the
/// (tanh'd) state onto a logit bias; the rnn variant's joint projection `[3R, 2R + H]`.
struct Markov<'a> {
    w1: Table<'a>,
    w2: Lin<'a>,
    joint: Option<(Lin<'a>, Vec<f32>)>,
    rank: usize,
    /// The vanilla head's greedy chain on the device ([`Dspark::markov_device`]).
    dev: std::sync::Mutex<MarkovDev>,
}

/// The device form of a Markov head's chain: not tried yet, `markov_w1` as bf16 rows with its
/// device state, or unavailable (the backend has no such chain).
#[derive(Default)]
enum MarkovDev {
    #[default]
    Untried,
    Ready(Vec<u16>, crate::gpu::DeviceWeight),
    Off,
}

/// DSpine's code bridge (Tencent, "Draft in Parallel, Condition Through Depth", arXiv
/// 2609.36173; `selected_prefix_bridge.*`), which carries the dependency of a slot on the token
/// before it through the depth of a parallel draft.
///
/// After every layer `l` each block row reads a unit-direction code from its residual stream
/// (`read[l]`, scaled to norm `sqrt(code)`; the anchor row's code is its token's `codebook` row)
/// and row `t > 0` receives a gated message from row `t - 1`,
/// `sigmoid(gate c_t + pred_gate c_{t-1} + bias) * (prev c_{t-1})`, written back through
/// `write[l]` times the row's RMS ([`Dspark::bridge_write`]). Inside the block the predecessor's
/// code is a prediction (the row holds a mask token); once the tokens are drafted one after the
/// other, the last layer's write is redone for each slot with the codebook row of the token
/// actually chosen before it, and the slot's token is drawn among the `top_k` candidates of the
/// parallel pass under the refined state ([`Dspark::refine`]; the reference's "serial last-write
/// refinement", which tabulates the same products over the vocabulary).
struct Bridge<'a> {
    cfg: BridgeConfig,
    read: Vec<Lin<'a>>,  // per layer [code, H]
    write: Vec<Lin<'a>>, // per layer [H, rank]
    gate: Lin<'a>,       // [rank, code], on the row's own code
    gate_bias: Vec<f32>, // [rank]
    pred_gate: Lin<'a>,  // [rank, code], on the predecessor's code
    prev: Lin<'a>,       // [rank, code], the predecessor's message
    codebook: Table<'a>, // [vocab, code]
}

/// What the last layer's bridge write leaves for the refinement, per block row: the residual
/// stream before the write (`[nb, H]`), its RMS and the row's own gate term (`[nb, rank]`).
#[derive(Default)]
struct BridgeState {
    raw: Vec<f32>,
    rms: Vec<f32>,
    q: Vec<f32>,
    /// DeepSeek V4 / V4.1 stages: the block's collapsed states before the final norm (`[nb, H]`),
    /// which their confidence head reads.
    pre_norm: Vec<f32>,
}

/// The confidence head: weights over `[hidden]` or `[hidden, markov_w1[prev]]`, and a bias.
struct Confidence {
    w: Vec<f32>,
    b: f32,
}

/// A loaded DSpark draft (weights borrowed from its files).
pub struct Dspark<'a> {
    pub cfg: DsparkConfig,
    /// The backbone: dense MLA or grouped-query attention layers, or DeepSeek V4 stages.
    dense: Option<Dense<'a>>,
    ds4: Option<crate::deepseek4::Ds4Draft<'a>>,
    /// Inkling-2-Mini's own block drafter (`crate::inkling_draft`).
    ink: Option<crate::inkling_draft::InkDraft<'a>>,
    /// See [`Dspark::verify_cap`] (0: the default).
    verify_cap: std::sync::atomic::AtomicUsize,
    markov: Option<Markov<'a>>,
    bridge: Option<Bridge<'a>>,
    selector: Option<Selector<'a>>,
    conf: Option<Confidence>,
    /// The draft's own embeddings / LM head, when it needs them (else the target's are used).
    embed: Option<Table<'a>>,
    head: Option<Lin<'a>>,
    target_hidden: usize,
    /// Run the matmuls of the draft's few rows on the accelerator (see [`Dspark::set_device`]).
    device: std::sync::atomic::AtomicBool,
    /// The GPU plans, once [`Dspark::init_gpu`] ran (None inside: the draft runs on the CPU).
    /// Plans that found no room on the device are built again later
    /// ([`crate::gpu::decode::RoomCell`]): the sessions made from then on run on them.
    gpu: crate::gpu::decode::RoomCell<GpuDraft>,
    /// The same on the fast (batched, not batch-invariant) kernels, for sessions with
    /// [`DsparkOptions::fast_verify`].
    gpu_fast: crate::gpu::decode::RoomCell<GpuDraft>,
    /// The context pass as a GPU prefill plan (`Backend::decode_plan_prefill`), for the
    /// features of a prompt; built on first use.
    gpu_ctx_pf: crate::gpu::decode::RoomCell<std::sync::Arc<dyn crate::gpu::decode::DecodePlan>>,
}

/// The dense backbones: MLA (llama.cpp `graph_mistral_large4`) or grouped-query attention
/// layers behind the context projection.
struct Dense<'a> {
    fc: Lin<'a>, // [H, n_feat * target hidden]
    enc_norm: Vec<f32>,
    out_norm: Vec<f32>,
    mask: Option<Table<'a>>, // [block_size - 1, H] (MaskEmbed::Learned)
    layers: Vec<Layer<'a>>,
    inv_freq: Vec<f32>,
    rope_mag: f32,
}

/// Positions the draft's context cache keeps beyond the window it attends to: a truncation by up
/// to this many positions leaves the cache exact (the dropped positions come back as the target
/// runs them again). The cache holds between `window + SLACK` and `window + 2 * SLACK`
/// positions once it is full; the oldest are dropped `SLACK` at a time.
pub const SLACK: usize = 256;

/// The draft's context cache: per layer and position, MLA's normed latent `[lat]` and rotated
/// rotary key `[dr]`, GQA's normed, rotated keys and (normed) values `[n_kv * hd]` each, or
/// DeepSeek V4's window keys `[head_dim]`, for positions `start..len` of what the target has
/// processed. When every layer attends to the last `window` positions only, the older ones are
/// dropped (see [`SLACK`]); otherwise all are kept. With the GPU draft plans, GQA keys and values
/// live in `kv` instead, all kept (the device copies index positions from 0).
#[derive(Clone, Default)]
pub struct DsparkSession {
    a: Vec<Vec<f32>>,
    b: Vec<Vec<f32>>,
    wa: usize,
    wb: usize,
    /// Positions kept beyond `slack` (the draft's window; 0: all), and the slack.
    keep: usize,
    slack: usize,
    /// The first cached position.
    start: usize,
    /// GQA with the GPU plans: per layer keys and values.
    kv: Vec<LayerCache>,
    /// Device state of the GPU context and block plans (KV cache copies).
    gpu_ctx: crate::gpu::decode::Slot,
    gpu_block: crate::gpu::decode::Slot,
    gpu_head: crate::gpu::decode::Slot,
    /// Run the GPU passes on the fast plans ([`DsparkOptions::fast_verify`]).
    pub fast: bool,
    pub len: usize,
    /// Inkling-2's drafter: the head's context rows (`[H]` each) of positions `rnn_start..len`.
    rnn: Vec<f32>,
    rnn_start: usize,
    rnn_w: usize,
    /// Inkling-2's drafter on the accelerator: the device copy of the cache, and how many
    /// positions of it match the host's.
    ink_dev: crate::gpu::decode::Slot,
    ink_sync: usize,
}

impl DsparkSession {
    /// Drops cached positions at or beyond `len`. Going back more than [`SLACK`] positions may
    /// leave less than the window before `len` cached (positions dropped earlier do not come
    /// back): the block then attends to what is left until new positions fill the window, which
    /// changes the drafts but not the output (the target verifies them).
    pub fn truncate(&mut self, len: usize) {
        if len < self.len {
            let n = len.saturating_sub(self.start);
            for c in &mut self.a {
                c.truncate(n * self.wa);
            }
            for r in &mut self.b {
                r.truncate(n * self.wb);
            }
            for c in &mut self.kv {
                c.truncate(len);
            }
            self.ink_sync = self.ink_sync.min(len);
            if self.rnn_w > 0 {
                self.rnn.truncate(len.saturating_sub(self.rnn_start) * self.rnn_w);
                self.rnn_start = self.rnn_start.min(len);
            }
            self.start = self.start.min(len);
            self.len = len;
        }
    }

    /// The first position still cached (positions before it were dropped).
    pub fn start(&self) -> usize {
        self.start
    }

    /// Bytes of the cached context.
    pub fn bytes(&self) -> usize {
        let kv: usize = self.kv.iter().map(|c| c.len * c.n_kv * c.hd * 8).sum();
        self.a.iter().chain(&self.b).map(|v| v.len() * 4).sum::<usize>() + kv
    }

    /// Appends one layer's entries for new positions (the caller then advances `len`).
    fn push(&mut self, layer: usize, a: &[f32], b: &[f32]) {
        self.a[layer].extend_from_slice(a);
        self.b[layer].extend_from_slice(b);
    }

    /// Drops the oldest positions once more than `keep + 2 * slack` are cached, down to
    /// `keep + slack` (moving the rest down once per `slack` positions).
    fn trim(&mut self) {
        if self.keep == 0 || self.len - self.start < self.keep + 2 * self.slack {
            return;
        }
        let drop = self.len - self.start - (self.keep + self.slack);
        for c in &mut self.a {
            c.drain(..drop * self.wa);
        }
        for r in &mut self.b {
            r.drain(..drop * self.wb);
        }
        self.start += drop;
    }

    /// Cached entries of `layer` for positions `lo..hi` (within `start..len`).
    fn range(&self, layer: usize, lo: usize, hi: usize) -> (&[f32], &[f32]) {
        if let Some(c) = self.kv.get(layer) {
            let (k, v) = c.data();
            let w = c.n_kv * c.hd;
            return (&k[lo * w..hi * w], &v[lo * w..hi * w]);
        }
        let (a, b) = (lo - self.start, hi - self.start);
        (&self.a[layer][a * self.wa..b * self.wa], &self.b[layer][a * self.wb..b * self.wb])
    }
}

/// The draft's GPU plans (multi-token decode plans, see `crate::gpu::decode`): the context
/// (features to keys and values) and the block (to logits).
struct GpuDraft {
    ctx: std::sync::Arc<dyn crate::gpu::decode::DecodePlan>,
    block: std::sync::Arc<dyn crate::gpu::decode::DecodePlan>,
    /// DFlash-2: the head over the slots a pass drafts, the block plan running without it
    /// ([`Dspark::head_graph`]).
    head: Option<std::sync::Arc<dyn crate::gpu::decode::DecodePlan>>,
}

/// Whether a model uses a DSpark draft found beside it unless told otherwise (CLI
/// `--no-draft`, engine `draft=none`); which drafts that is, is [`default_draft`]'s choice.
pub const BY_DEFAULT: bool = true;

/// Whether the draft runs on the accelerator when one is active unless told otherwise
/// ([`DsparkOptions::device`]): measured faster on an M5 Max (see the README).
pub const DEVICE_BY_DEFAULT: bool = true;

/// The default `p_min` ([`DsparkOptions::p_min`]) when the target streams its weights. There a
/// verification pass reads the routed experts of every token it holds (experts shared by
/// consecutive tokens were page-cache hits anyway), so a rejected draft costs about one token's
/// reads: only drafts that are nearly always accepted pay. Measured on Mistral Large 4: drafts
/// the draft model gives at least 0.95 are accepted 98% of the time, 0.7-0.95 75%, 0.3-0.7 40%.
pub const STREAM_P_MIN: f32 = 0.85;

/// Default drafts per round with a DeepSeek V4 draft (its block holds 5): see the README.
pub const DS4_DRAFT_TOKENS: usize = 3;

/// The least share of a streamed DeepSeek V4.1 target's routed experts its part cache must hold
/// for a draft nobody asked for to be used when decoding runs on the GPU
/// ([`ds4_default_draft_pays`]).
pub const DS4_DRAFT_MIN_CACHED: f64 = 0.5;

/// Whether the draft beside a DeepSeek V4 / V4.1 model is worth using when nobody asked for it:
/// not where the target streams most of its routed experts from storage (`plan`: its streaming
/// plan, None in memory) and decodes on the GPU (`gpu_decode`,
/// [`crate::deepseek4::DeepSeek4Model::gpu_decode`]). Every token of a verification pass reads
/// the experts of its own that the part cache misses, so where storage bounds a step a pass of
/// `n` tokens costs about `n` plain steps and a rejected draft is a step lost; the CPU path
/// still saves on the dense weights, which it reads once per pass, the GPU path does not.
/// DeepSeek-V4.1-Flash-1214 AD-MXFP4 on a 96 GB M3 Ultra (22% of the experts cached, 0.57 GB
/// read per token; docs/deepseek-v4.md): Metal 5.5-6.3 tok/s plain and 4.7-4.8 with the
/// draft, CPU 5.5-5.6 and 5.8. The share is the plan's, known at load, and not the share of a
/// step's experts found in the cache while decoding: on that machine the draft gains only where
/// nothing is read (43.4-43.7 against 38.8-38.9 tok/s on text that repeats one word, every
/// expert found), ties at 97% found (16.8 and 16.6-16.9) and loses at the 83-90% of ordinary
/// text (7.2-7.3 against 7.5-7.6, 6.3-6.8 against 7.6-7.8 over a long reply), which a part
/// cache of 22% does not leave.
pub fn ds4_default_draft_pays(plan: Option<&crate::stream::StreamPlan>, gpu_decode: bool) -> bool {
    !gpu_decode || plan.is_none_or(|p| p.part_cache_share() >= DS4_DRAFT_MIN_CACHED)
}

/// Whether a [`KNOWN`] draft is used when none is asked for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ByDefault {
    /// Only when asked for (`draft=auto`, `--draft auto`).
    No,
    /// Always.
    Yes,
    /// With fast verification ([`DsparkOptions::fast_verify`], the default) only: with exact
    /// verification it measured slower than plain decoding.
    Fast,
    /// Only where the model's whole passes run on a device ([`Decodes::passes`]) that runs a
    /// pass of several tokens for much less than as many steps (not [`Decodes::steps`]):
    /// Inkling-2, whose verification pass costs nearly its tokens in one-token steps on the CPU
    /// and most of them on an M1 to M3 class Apple GPU and on CUDA (every token reads 8 experts
    /// of its own).
    Device,
}

impl ByDefault {
    /// Whether the draft is a default with fast verification on (`fast`) or off, where this
    /// process decodes ([`Decodes::here`]).
    pub fn applies(self, fast: bool) -> bool {
        self.applies_on(fast, Decodes::here())
    }

    /// [`Self::applies`] for a run that decodes as `on` says: never where plain decoding is
    /// preferred.
    pub fn applies_on(self, fast: bool, on: Decodes) -> bool {
        on.drafts()
            && match self {
                ByDefault::No => false,
                ByDefault::Yes => true,
                ByDefault::Fast => fast,
                ByDefault::Device => on.passes && !on.steps,
            }
    }
}

/// Where a run decodes, as far as a draft nobody asked for goes: what decides, with the model
/// and the draft themselves, whether such a draft is used ([`default_draft_on`]) and therefore
/// whether a download brings it ([`Fetch::DefaultOn`]). A draft that is asked for is used and
/// fetched whatever this says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Decodes {
    /// Plain decoding outruns speculative decoding there
    /// ([`crate::gpu::plain_decode_preferred`]: a discrete CUDA card): no draft is a default.
    pub plain: bool,
    /// Whole decode passes run on the device (Metal, CUDA; not Vulkan, not the CPU): what a
    /// [`ByDefault::Device`] draft asks for.
    pub passes: bool,
    /// A pass of several tokens costs there most of its tokens in one-token steps
    /// ([`crate::gpu::passes_cost_steps`]: an M1 to M3 class Apple GPU and a CUDA device, where
    /// Inkling-2-Mini's drafter measured slower than plain decoding): a [`ByDefault::Device`]
    /// draft is not a default there.
    pub steps: bool,
}

impl Decodes {
    /// On the CPU (or a device that runs matmuls only): drafts are used, but not those that
    /// ask for a device's passes.
    pub const CPU: Decodes = Decodes {
        plain: false,
        passes: false,
        steps: false,
    };

    /// On a device that runs the model's passes for much less than their tokens in steps and
    /// does not prefer plain decoding (Metal on an M4 / M5 class GPU): every default draft is
    /// used.
    pub const DEVICE: Decodes = Decodes {
        plain: false,
        passes: true,
        steps: false,
    };

    /// On a device that prefers plain decoding (a discrete CUDA card): no draft is a default.
    pub const PLAIN: Decodes = Decodes {
        plain: true,
        passes: true,
        steps: false,
    };

    /// On a device that runs the model's passes, where a pass of several tokens costs most of
    /// its tokens in steps (Metal on an M1 to M3 class GPU, a unified-memory CUDA device): the
    /// default drafts but those that ask for cheap passes ([`ByDefault::Device`]).
    pub const STEPS: Decodes = Decodes {
        plain: false,
        passes: true,
        steps: true,
    };

    /// On a device of this kind (None: the CPU) whose memory is the host's or not (`unified`),
    /// with whole decode steps on it (`--gpu-decode`, the default) or not. A Metal device is
    /// taken for one with cheap passes: [`Self::on_gpu`] tells by its name. A CUDA device that
    /// does not prefer plain decoding is one whose passes cost steps (a DGX Spark's GB10:
    /// Inkling-2-Mini at 4 bits verifies 4 tokens in 58 ms, 2.4 one-token steps, and decoded 6
    /// to 12% slower with its drafter in the default rounds than plainly; docs/inkling.md).
    pub fn on(kind: Option<crate::platform::GpuKind>, unified: bool, decode: bool) -> Decodes {
        use crate::platform::GpuKind;
        match kind {
            Some(GpuKind::Metal) if decode => Decodes::DEVICE,
            Some(GpuKind::Cuda) if decode && crate::gpu::cuda_prefers_plain_decode(unified) => Decodes::PLAIN,
            Some(GpuKind::Cuda) if decode => Decodes::STEPS,
            _ => Decodes::CPU,
        }
    }

    /// [`Self::on`] for the device `g` as the platform lists it: a Metal device whose passes
    /// cost steps ([`crate::gpu::metal_passes_cost_steps`] of its name) is [`Self::STEPS`].
    pub fn on_gpu(g: &crate::platform::GpuInfo, decode: bool) -> Decodes {
        let on = Decodes::on(Some(g.kind), g.unified_memory, decode);
        let steps = on.steps || (on.passes && g.kind == crate::platform::GpuKind::Metal && crate::gpu::metal_passes_cost_steps(&g.name));
        Decodes { steps, ..on }
    }

    /// Where this process decodes: by its backend ([`crate::gpu::active`]; the CPU when none
    /// is installed).
    pub fn here() -> Decodes {
        let passes = crate::gpu::decode_enabled() && crate::gpu::active().is_some_and(|b| b.decodes());
        Decodes {
            plain: crate::gpu::plain_decode_preferred(),
            passes,
            steps: crate::gpu::passes_cost_steps(),
        }
    }

    /// Where a run asking for device `pref` will decode: [`Self::here`] once the process has
    /// its backend, else what the platform's devices say ([`crate::platform::detected`], the
    /// one [`crate::gpu::init`] tries first; should that one fail to start the run falls back
    /// to another, and a draft it then uses is one a later load fetches).
    pub fn expected(pref: crate::platform::DevicePref) -> Decodes {
        if crate::gpu::initialized() {
            return Decodes::here();
        }
        match crate::platform::detected().pick(pref) {
            Some(g) => Decodes::on_gpu(g, crate::gpu::decode_enabled()),
            None => Decodes::CPU,
        }
    }

    /// Whether drafts nobody asked for are used there at all.
    pub fn drafts(self) -> bool {
        !self.plain
    }

    /// Where a model decodes whose steps run as `steps` says in a process that decodes as
    /// `self` says: on the CPU for a family whose steps run there with any backend
    /// ([`Steps::Cpu`]), so that a device's preference for plain decoding, which is about steps
    /// that run on it, does not take such a model's default draft away; else `self`.
    pub fn at(self, steps: Steps) -> Decodes {
        match steps {
            Steps::Cpu => Decodes::CPU,
            Steps::Device => self,
            // (Plain decoding is preferred on CUDA devices only, where these steps are the
            // CPU's.)
            Steps::Metal if self.plain => Decodes::CPU,
            Steps::Metal => self,
        }
    }

    /// [`Self::at`] for the model at `model` ([`Steps::of_model`]; a model whose type cannot be
    /// read follows the device).
    pub fn for_model(self, model: &Path) -> Decodes {
        self.at(Steps::of_model(model).unwrap_or(Steps::Device))
    }
}

/// Where the decode steps of a model family run, as far as a draft nobody asked for goes: the
/// one table of it ([`Steps::of_model_type`]), which the load ([`default_draft_on`], through
/// [`Decodes::at`]) and the download (`crate::hf`, by the names or by the draft's metadata)
/// both read, so that a draft a load uses unasked is one its download brings, and the
/// reverse.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Steps {
    /// On the CPU with any backend: the family has no whole decode pass on a device, which
    /// takes its prompt's matmuls (and its draft's pass) only. Mistral Large 4, DeepSeek V4,
    /// ERNIE 5.5. Where a run decodes ([`Decodes`]) decides nothing for these.
    Cpu,
    /// Where the process decodes ([`Decodes::here`]): every other family (the Qwen and Gemma
    /// models, Inkling-2).
    Device,
    /// On the device with Metal only, on the CPU with any other backend: DeepSeek V4.1, whose
    /// whole decode steps exist on Metal alone. Where plain decoding is preferred (a discrete
    /// CUDA card) its steps are the CPU's, so its default draft stays: on a DGX Spark made to
    /// prefer plain decoding (`OXINFER_CUDA_PLAIN_DECODE=1`), unsloth's 1214 UD-IQ1_S decoded
    /// at 8.7 to 8.9 tok/s without its draft and 10.3, 12.3 and 8.6 with it on three texts
    /// (docs/deepseek-v4.md); not measured on a discrete card.
    Metal,
}

impl Steps {
    /// Of a model of this `model_type` ([`crate::config::model_type`]): the table.
    pub fn of_model_type(model_type: &str) -> Steps {
        match model_type {
            "mistral_large4" | "mistral_large4_text" | "deepseek_v4" | "ernie5_5_moe" => Steps::Cpu,
            "deepseek_v41" => Steps::Metal,
            _ => Steps::Device,
        }
    }

    /// Of the model at `model` (a folder, a GGUF file or a folder of GGUF parts); None when
    /// its type cannot be read.
    pub fn of_model(model: &Path) -> Option<Steps> {
        let gguf = if model.is_dir() && !model.join("config.json").is_file() {
            crate::gguf::model_in_dir(model)
        } else {
            None
        };
        let t = crate::config::model_type(gguf.as_deref().unwrap_or(model)).ok()?;
        Some(Steps::of_model_type(&t))
    }

    /// Of the model a name tells (a repository's, a model file's or a draft file's), before
    /// any file is there: None when the name says none of the families whose draft is a
    /// default by its kind (Mistral Large 4, DeepSeek V4 / V4.1).
    pub fn of_name(name: &str) -> Option<Steps> {
        let n = name.to_ascii_lowercase();
        let t = if n.contains("mistral-large-4") {
            "mistral_large4"
        } else if n.contains("deepseek-v4.1") || n.contains("deepseek-v4_1") {
            "deepseek_v41"
        } else if n.contains("deepseek-v4") {
            "deepseek_v4"
        } else {
            return None;
        };
        Some(Steps::of_model_type(t))
    }

    /// Of the target of the draft whose GGUF metadata is `h`, whatever the names: None when
    /// it is not a draft a model uses unasked by its kind ([`default_by_header`]): a Mistral
    /// Large 4 draft (dense MLA layers), a DeepSeek V4 one (its stages) or a V4.1 one (stages
    /// with one-pass hyper-connections). The metadata alone decides, so a draft not fetched
    /// yet can be asked ([`crate::gguf::parse_meta_prefix`] of the file's first bytes).
    pub fn of_draft(h: &Header) -> Option<Steps> {
        let arch = h.arch();
        if !matches!(arch, "dflash" | "dspark") {
            return None;
        }
        let get = |k: &str| h.get(&format!("{arch}.{k}"));
        let t = if get("hyper_connection.count").is_some() {
            match get("hyper_connection.single_pass") {
                Some(Value::Bool(true)) => "deepseek_v41",
                _ => "deepseek_v4",
            }
        } else if get("attention.kv_lora_rank").is_some() {
            "mistral_large4"
        } else {
            return None;
        };
        Some(Steps::of_model_type(t))
    }

    /// [`Self::of_draft`] of a draft's whole config ([`load_config`]: a draft on disk).
    fn of_draft_config(c: &DsparkConfig) -> Option<Steps> {
        let t = match &c.backbone {
            Backbone::Mla { .. } => "mistral_large4",
            Backbone::Ds4(d) if d.v41 => "deepseek_v41",
            Backbone::Ds4(_) => "deepseek_v4",
            Backbone::Gqa(_) => return None,
        };
        Some(Steps::of_model_type(t))
    }
}

/// Published DSpark drafts and their targets (Hugging Face repo ids), and whether that pair is
/// used by default: where it measured faster than plain decoding on average over code, prose,
/// chat and math prompts (Metal, M5 Max; the README has the numbers). The Q4 targets (Qwen3.8-27B,
/// Gemma 4 31B) are faster only with fast verification; Qwen3.5-35B-A3B (3B active: a plain step
/// takes 8 ms) and the pure-Q4_0 Gemma 4 draft were not faster.
/// A draft is found in the download cache (`org--name` folders beside the target's), or fetched
/// by `draft=auto` (CLI `--draft auto`) when it is not there; GGUF draft repositories (llama.cpp
/// conversions) are found but not fetched.
pub const KNOWN: &[(&str, &str, ByDefault)] = &[
    ("Qwen/Qwen3-4B", "deepseek-ai/dspark_qwen3_4b_block7", ByDefault::Yes),
    ("Qwen/Qwen3-8B", "deepseek-ai/dspark_qwen3_8b_block7", ByDefault::Yes),
    ("Qwen/Qwen3-8B", "ankk98/dspark-qwen3-8b-block7-Q4_K_M-GGUF", ByDefault::Yes),
    ("Qwen/Qwen3-14B", "deepseek-ai/dspark_qwen3_14b_block7", ByDefault::Yes),
    ("Qwen/Qwen3-14B", "Anbeeld/Qwen3-14B-DSpark-GGUF", ByDefault::Yes),
    ("Qwen/Qwen3.8-27B", "RadixArk/Qwen3.8-27B-DSpark", ByDefault::Fast),
    ("Qwen/Qwen3.8-27B", "jialinyyzz/Qwen3.8-27B-DSpark-drafter", ByDefault::No),
    ("Qwen/Qwen3.8-27B", "tencent/Qwen3.8-27B-DSpine-b16", ByDefault::No),
    ("Qwen/Qwen3.5-35B-A3B", "jinzex/Qwen3.5-35B-A3B-DSpark", ByDefault::No),
    ("google/gemma-4-12B-it", "deepseek-ai/dspark_gemma4_12b_block7", ByDefault::Yes),
    ("google/gemma-4-12B-it", "ankk98/dspark-gemma4-12b-block7-Q4_0-GGUF", ByDefault::No),
    (
        "google/gemma-4-31B-it",
        "RedHatAI/gemma-4-31B-it-speculator.dspark",
        ByDefault::Fast,
    ),
    ("google/gemma-4-31B-it", "Hikari07jp/DSpark-Gemma-4-31B-draft", ByDefault::No),
    // Inkling-2-Mini's own drafter (`mtp.safetensors` of the release) as unsloth converted it.
    // A default where the passes run on a device that verifies cheaply (`ByDefault::Device`:
    // not the CPU, not an M1 to M3 class Apple GPU).
    ("thinkingmachines/Inkling-2-Mini", "unsloth/Inkling-2-Mini-GGUF", ByDefault::Device),
    // Muse Glimmer's DFlash-2 drafters, one per release of the model (the GGUF repository
    // keeps its own beside the model, `dflash-*.gguf`).
    (
        "meta-models/Muse-Glimmer-1.5-30B",
        "meta-models/Muse-Glimmer-1.5-30B-assistant",
        ByDefault::No,
    ),
    (
        "meta-models/Muse-Glimmer-1.5-30B-INT4",
        "meta-models/Muse-Glimmer-1.5-30B-INT4-assistant",
        ByDefault::No,
    ),
    (
        "meta-models/Muse-Glimmer-1.5-30B-NVFP4",
        "meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant",
        ByDefault::No,
    ),
    // Inferact's DFlash-2 draft of GLM-5.4 (trained on zai-org/GLM-5.4-OPD-MXFP8), for every
    // release of the model; only when asked for (`draft=auto`): not measured here.
    ("zai-org/GLM-5.4", "Inferact/GLM-5.4-DFlash2", ByDefault::No),
    ("zai-org/GLM-5.4-OPD-MXFP8", "Inferact/GLM-5.4-DFlash2", ByDefault::No),
    ("zai-org/GLM-5.4-BF16", "Inferact/GLM-5.4-DFlash2", ByDefault::No),
    ("RadixArk/GLM-5.4-INT8", "Inferact/GLM-5.4-DFlash2", ByDefault::No),
    ("RadixArk/GLM-5.4-MXFP4-FP8", "Inferact/GLM-5.4-DFlash2", ByDefault::No),
    ("RadixArk/GLM-5.4-NVFP4", "Inferact/GLM-5.4-DFlash2", ByDefault::No),
];

/// Whether a `-`-separated part of a GGUF file name is its quantization (`Q8_0`, `IQ4_XS`,
/// `BF16`, unsloth's `UD-...`).
fn is_quant_tag(p: &str) -> bool {
    let u = p.to_ascii_uppercase();
    let digit_at = |i: usize| u.as_bytes().get(i).is_some_and(u8::is_ascii_digit);
    matches!(u.as_str(), "UD" | "BF16" | "F16" | "F32") || (u.starts_with("IQ") && digit_at(2)) || (u.starts_with('Q') && digit_at(1))
}

/// The names (without the organization) the model at `model` may have on Hugging Face: its
/// folder's (`org--name` in the download cache, a converted copy's `name-oxinfer-q4`, a GGUF
/// repository's `name-GGUF`) and, for a GGUF file, its file name up to the quantization.
pub(crate) fn model_names(model: &Path) -> Vec<String> {
    model_names_of(model, crate::gguf::is_gguf(model))
}

/// [`model_names`] of a path that is (`gguf`) or is not a GGUF file, without reading it: also
/// for a file not fetched yet.
fn model_names_of(model: &Path, gguf: bool) -> Vec<String> {
    let mut v = Vec::new();
    let folder = if gguf { model.parent() } else { Some(model) };
    if let Some(n) = folder.and_then(Path::file_name).and_then(|n| n.to_str()) {
        let n = n.rsplit("--").next().unwrap_or(n);
        let n = ["-oxinfer-q4", "-oxinfer-q8", "-GGUF", "-gguf"]
            .iter()
            .fold(n, |n, s| n.strip_suffix(s).unwrap_or(n));
        v.push(n.to_string());
    }
    if gguf && let Some(stem) = model.file_stem().and_then(|s| s.to_str()) {
        let parts: Vec<&str> = stem.split('-').collect();
        if let Some(i) = parts.iter().position(|p| is_quant_tag(p)).filter(|&i| i > 0) {
            v.push(parts[..i].join("-"));
        }
    }
    v
}

/// The [`KNOWN`] drafts of the model at `model` (repo id, used by default with fast
/// verification, the default), the default ones first.
pub fn known_drafts(model: &Path) -> Vec<(&'static str, bool)> {
    known_drafts_by(model).into_iter().map(|(d, b)| (d, b.applies(true))).collect()
}

/// [`known_drafts`] with when each is a default.
fn known_drafts_by(model: &Path) -> Vec<(&'static str, ByDefault)> {
    known_drafts_named(&model_names(model))
}

/// The [`KNOWN`] drafts of a model of these names ([`model_names`]), the default ones first.
fn known_drafts_named(names: &[String]) -> Vec<(&'static str, ByDefault)> {
    let mut v: Vec<(&'static str, ByDefault)> = KNOWN
        .iter()
        .filter(|(t, _, _)| {
            t.rsplit('/')
                .next()
                .is_some_and(|t| names.iter().any(|n| n.eq_ignore_ascii_case(t)))
        })
        .map(|&(_, d, def)| (d, def))
        .collect();
    v.sort_by_key(|d| d.1 == ByDefault::No);
    v
}

/// The draft a folder holds: the folder itself (a Hugging Face draft), or its DFlash / DSpark
/// GGUF (the `Q8_0` one when a repository has several quantizations). A draft file is itself.
pub fn draft_in(path: &Path) -> Option<PathBuf> {
    if crate::gguf::is_gguf(path) || hf_config(path).is_some() {
        return is_draft(path).then(|| path.to_path_buf());
    }
    let mut v: Vec<PathBuf> = std::fs::read_dir(path)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| crate::gguf::is_gguf(p) && is_draft(p))
        .collect();
    v.sort();
    let q8 = v.iter().position(|p| p.to_string_lossy().to_ascii_uppercase().contains("Q8_0"));
    match q8 {
        Some(i) => Some(v.swap_remove(i)),
        None => v.into_iter().next(),
    }
}

/// The DSpark draft beside model `model`, and whether it is used by default:
///
/// - a `dspark*.gguf` or `*-DSpark.gguf` file in a GGUF model's folder or the folder above (as
///   unsloth and AtomicChat lay them out), or a `dspark*` draft folder or GGUF inside a model
///   folder: by default for the Mistral Large 4 and DeepSeek V4 / V4.1 drafts, and for a model
///   with a default [`KNOWN`] draft;
/// - else a [`KNOWN`] draft of this model in the download cache (the folder holding the model's
///   folder), default or not as the table says (`fast`: with fast verification; `on`: where
///   the run decodes).
fn find_draft(model: &Path, fast: bool, on: Decodes) -> Option<(PathBuf, bool)> {
    let known: Vec<(&str, bool)> = known_drafts_by(model)
        .into_iter()
        .map(|(d, b)| (d, b.applies_on(fast, on)))
        .collect();
    let pick = |d: &Path| -> Option<PathBuf> {
        let mut v: Vec<PathBuf> = std::fs::read_dir(d)
            .ok()?
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                let n = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                let folder = n.to_ascii_lowercase().starts_with("dspark") && p.is_dir();
                (folder || crate::gguf::is_dspark_name(n)) && is_draft(p)
            })
            .collect();
        v.sort();
        if v.len() == 1 { v.pop() } else { None }
    };
    // (Where the model's steps run decides with `on`: by the model's type, else, for a model
    // whose type cannot be read, by the kind of the draft.)
    let beside_default = |p: &Path| {
        let kind = load_config(p).ok().and_then(|c| Steps::of_draft_config(&c));
        let steps = Steps::of_model(model).or(kind).unwrap_or(Steps::Device);
        on.at(steps).drafts() && (kind.is_some() || known.iter().any(|d| d.1))
    };
    let gguf = crate::gguf::is_gguf(model);
    let folder = if gguf {
        model.parent()?
    } else if model.is_dir() {
        model
    } else {
        return None;
    };
    // (A folder of GGUF parts, as `AD-MXFP4/` of AtomicChat's repositories: the draft is above it.)
    let beside = if gguf || crate::gguf::model_in_dir(folder).is_some() {
        vec![Some(folder), folder.parent()]
    } else {
        vec![Some(folder)]
    };
    for d in beside.into_iter().flatten() {
        if let Some(p) = pick(d) {
            let def = beside_default(&p);
            return Some((p, def));
        }
    }
    // Inkling-2's release: its own drafter (`mtp.safetensors`).
    if !gguf && let Some(p) = crate::inkling_draft::mtp_file(folder) {
        return Some((p, known.iter().any(|d| d.1)));
    }
    let cache = folder.parent()?;
    known
        .iter()
        .find_map(|&(d, def)| draft_in(&cache.join(d.replace('/', "--"))).map(|p| (p, def)))
}

/// Which of a GGUF repository's own draft files (`dspark*.gguf`, `*-DSpark.gguf`: the names
/// [`draft_for`] finds beside a model) a fetch of `org/name:QUANT` brings along
/// (`crate::hf::resolve_for`, `crate::engine::resolve_model_for`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum Fetch {
    /// None: the model alone (`draft=none`, a given draft, MTP, or a file that is not a model
    /// to generate with).
    None,
    /// The draft the model then uses when none is asked for ([`default_draft`]), if the
    /// repository has it, on the device the process runs on or would pick by itself
    /// ([`Decodes::expected`] of [`DevicePref::Auto`](crate::platform::DevicePref::Auto)).
    #[default]
    Default,
    /// The repository's draft beside the model whether it is a default or not (`draft=auto`).
    Any,
    /// As [`Fetch::Default`] for a run that decodes as this says ([`default_draft_on`]): none
    /// where the run would not use it (a discrete CUDA card that decodes plainly, Inkling-2's
    /// drafter off a device or on an M1 to M3 class Apple GPU).
    DefaultOn(Decodes),
}

impl Fetch {
    /// What a load with these `draft` ([`crate::engine::EngineOptions::draft`]) and `mtp`
    /// options brings: the default draft when no draft is named, the repository's with `auto`,
    /// none with `none`, a draft given by path or repo id, or MTP.
    pub fn for_options(draft: Option<&str>, mtp: bool) -> Fetch {
        match draft {
            _ if mtp => Fetch::None,
            None => Fetch::Default,
            Some("auto") => Fetch::Any,
            Some(_) => Fetch::None,
        }
    }

    /// [`Self::for_options`] for a load asking for device `device`
    /// ([`crate::engine::EngineOptions::device`], `--device`): the default draft only where
    /// that load uses it ([`Decodes::expected`], asked of the platform only when it decides).
    pub fn for_load(draft: Option<&str>, mtp: bool, device: crate::platform::DevicePref) -> Fetch {
        match Fetch::for_options(draft, mtp) {
            Fetch::Default => Fetch::DefaultOn(Decodes::expected(device)),
            f => f,
        }
    }

    /// For a load that fetched with `self` and whose backend has started since, decoding as
    /// `here` says ([`Decodes::here`]): the fetch to make again when that is not where
    /// [`Fetch::DefaultOn`] expected it to decode (the expected device failed to start and the
    /// run fell back to another, which may use a draft the first fetch left out). None when
    /// the fetch stands: the expectation held, or the device decided nothing.
    pub fn after_start(self, here: Decodes) -> Option<Fetch> {
        match self {
            Fetch::DefaultOn(expected) if expected != here => Some(Fetch::DefaultOn(here)),
            _ => None,
        }
    }

    /// Where the load this fetch is for decodes, when that decides what comes along: None for
    /// [`Fetch::None`] and [`Fetch::Any`].
    pub fn decodes(self) -> Option<Decodes> {
        match self {
            Fetch::Default => Some(Decodes::expected(crate::platform::DevicePref::Auto)),
            Fetch::DefaultOn(d) => Some(d),
            Fetch::None | Fetch::Any => None,
        }
    }
}

/// Whether the draft file `draft` of GGUF repository `repo` is one its model `model` (the path
/// the model has once fetched: the repository's cache folder and the file's path in it) uses
/// by default, told from the names alone, before any file is there. [`find_draft`] reads the
/// draft's header for this (a Mistral Large 4 or DeepSeek V4 / V4.1 draft is a default); here
/// those two families are known by a name saying so (the draft's, the model's or the
/// repository's: [`Steps::of_name`], which also says where the family's steps run), and a
/// model with a default [`KNOWN`] draft as there (for a run that decodes as `on` says). When
/// no name says so the downloader reads the start of the draft ([`Steps::of_draft`]). Never
/// where the model uses no draft unasked ([`Decodes::drafts`] of [`Decodes::at`]).
#[cfg(feature = "hf")]
pub(crate) fn default_by_name(repo: &str, model: &Path, draft: &str, on: Decodes) -> bool {
    let file = model.file_name().and_then(|n| n.to_str()).unwrap_or("");
    match [repo, file, draft].iter().find_map(|n| Steps::of_name(n)) {
        Some(steps) => on.at(steps).drafts(),
        None => known_drafts_named(&model_names_of(model, true))
            .iter()
            .any(|d| d.1.applies_on(true, on)),
    }
}

/// Runs `load`, which loads the draft at `path` that nobody asked for (one found beside the
/// model or fetched with it, [`default_draft`]): when it fails (a file the loader does not
/// read, a draft that does not fit the target; an error or a panic), a one-line note says so
/// and the result is None, for the model to decode without a draft. A draft the user names
/// is loaded without this, and its failure is the load's.
pub fn load_default<T>(path: &Path, load: impl FnOnce() -> Result<T>) -> Option<T> {
    let why = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(load)) {
        Ok(Ok(v)) => return Some(v),
        Ok(Err(e)) => format!("{e:#}"),
        Err(p) => match (p.downcast_ref::<String>(), p.downcast_ref::<&str>()) {
            (Some(s), _) => s.clone(),
            (_, Some(s)) => s.to_string(),
            _ => "the loader panicked".to_string(),
        },
    };
    let name = path.file_name().map(|n| n.to_string_lossy()).unwrap_or_default();
    // (One line, whatever the error's own line breaks.)
    let why = why.split_whitespace().collect::<Vec<_>>().join(" ");
    eprintln!("note: the DSpark draft {name} beside the model was not loaded ({why}); decoding without a draft");
    None
}

/// Whether the draft whose GGUF metadata is `h` is one a model uses when none is asked for,
/// whatever the names: a Mistral Large 4 draft (dense MLA layers) or a DeepSeek V4 / V4.1 one
/// (their stages), as [`default_draft`] tells them from the whole config of a draft on disk.
/// The metadata alone decides ([`crate::gguf::parse_meta_prefix`] of the file's first bytes
/// will do), so a draft not fetched yet can be asked.
pub fn default_by_header(h: &Header) -> bool {
    Steps::of_draft(h).is_some()
}

/// The DSpark draft beside `model` (see `find_draft`), if any: what `draft=auto` uses before
/// fetching one ([`auto_repo`]).
pub fn draft_for(model: &Path) -> Option<PathBuf> {
    find_draft(model, true, Decodes::here()).map(|d| d.0)
}

/// The draft used when none is asked for, with fast verification (the default): one beside the
/// model or in the download cache that measured faster ([`KNOWN`]; nothing is fetched).
pub fn default_draft(model: &Path) -> Option<PathBuf> {
    default_draft_for(model, true)
}

/// [`default_draft`] for fast (`fast`) or exact verification ([`DsparkOptions::fast_verify`]).
pub fn default_draft_for(model: &Path, fast: bool) -> Option<PathBuf> {
    default_draft_on(model, fast, Decodes::here())
}

/// [`default_draft_for`] for a run that decodes as `on` says: the one rule for the draft a run
/// uses unasked, which a download follows too ([`Fetch::DefaultOn`]). None where plain
/// decoding is preferred, unless the model's steps run on the CPU with any backend
/// ([`Steps::Cpu`]: `on` then decides nothing); a [`ByDefault::Device`] draft only where the
/// passes run on a device that verifies cheaply.
pub fn default_draft_on(model: &Path, fast: bool, on: Decodes) -> Option<PathBuf> {
    find_draft(model, fast, on).filter(|d| d.1).map(|d| d.0)
}

/// The repository `draft=auto` fetches when no draft is beside `model`: its default [`KNOWN`]
/// draft, else its first known Hugging Face (safetensors) draft.
pub fn auto_repo(model: &Path) -> Option<&'static str> {
    known_drafts(model)
        .into_iter()
        .map(|d| d.0)
        .find(|d| !d.to_ascii_uppercase().ends_with("GGUF"))
}

/// The `config.json` of a Hugging Face DSpark / DFlash draft folder, if `path` is one.
fn hf_config(path: &Path) -> Option<Json> {
    if !path.is_dir() {
        return None;
    }
    let raw: Json = serde_json::from_slice(&std::fs::read(path.join("config.json")).ok()?).ok()?;
    let archs = raw.get("architectures").and_then(Json::as_array)?;
    let draft = archs
        .iter()
        .filter_map(Json::as_str)
        .any(|a| a.contains("DSpark") || a.contains("DFlash"))
        || raw.get("speculators_model_type").and_then(Json::as_str) == Some("dspark");
    draft.then_some(raw)
}

/// Whether `path` is a DSpark draft: a DFlash / DSpark GGUF, or a Hugging Face DSpark (or DFlash
/// with a Markov head) folder.
pub fn is_draft(path: &Path) -> bool {
    if crate::gguf::is_gguf(path) {
        return crate::gguf::header(path).is_ok_and(|h| matches!(h.arch(), "dflash" | "dspark"));
    }
    hf_config(path).is_some() || crate::inkling_draft::mtp_config(path).is_some()
}

/// The draft's config: a GGUF header or a Hugging Face `config.json`.
pub fn load_config(path: &Path) -> Result<DsparkConfig> {
    if crate::gguf::is_gguf(path) {
        let h = crate::gguf::header(path)?;
        if crate::inkling_draft::GgufLayout::of(|n| h.tensors.iter().any(|t| t.name == n)).is_some() {
            return Ok(crate::inkling_draft::InkDraftConfig::from_header(&h)?.dspark());
        }
        return DsparkConfig::from_header(&h);
    }
    if let Some(m) = crate::inkling_draft::mtp_config(path) {
        return Ok(crate::inkling_draft::InkDraftConfig::from_hf(&m)?.dspark());
    }
    let raw = hf_config(path).with_context(|| format!("{}: not a DSpark draft", path.display()))?;
    DsparkConfig::from_hf(&raw)
}

/// Tensor names of a llama.cpp GGUF or a Hugging Face checkpoint (with or without `model.`).
struct Names {
    gguf: bool,
    prefix: &'static str,
}

impl Names {
    fn top(&self, gguf: &str, hf: &str) -> String {
        if self.gguf {
            gguf.to_string()
        } else {
            format!("{}{hf}", self.prefix)
        }
    }
    fn layer(&self, l: usize, gguf: &str, hf: &str) -> String {
        if self.gguf {
            format!("blk.{l}.{gguf}")
        } else {
            format!("{}layers.{l}.{hf}", self.prefix)
        }
    }
}

impl<'a> Dspark<'a> {
    /// Loads the draft in `files` (opened from `path`: a `dflash` GGUF or a Hugging Face draft
    /// folder) for a target whose hidden size is `target_hidden` and vocabulary `vocab`.
    /// Unquantized weights become `quant` (the engine and the CLI pass the target's weight
    /// format: a Q4 draft of Qwen3.8-27B at Q4 accepted as many drafts as the bf16 one and ran
    /// its passes in 23-27 ms instead of 31-34).
    pub fn load(path: &Path, files: &'a ModelFiles, target_hidden: usize, vocab: usize, quant: Quant) -> Result<Self> {
        let gguf = crate::gguf::is_gguf(path);
        let mut cfg = load_config(path)?;
        let has = |n: &str| files.has(n);
        if crate::inkling_draft::is_ink_draft(has) {
            let icfg = match crate::inkling_draft::mtp_config(path) {
                Some(m) => crate::inkling_draft::InkDraftConfig::from_hf(&m)?,
                None => crate::inkling_draft::InkDraftConfig::from_header(&*crate::gguf::header(path)?)?,
            };
            if icfg.hidden != target_hidden {
                bail!(
                    "the Inkling-2 draft (hidden {}) is for a target of hidden size {}",
                    icfg.hidden,
                    target_hidden
                );
            }
            // Its last target layer is the target's final-normed output, which
            // `Inkling2Model::forward_capture` reports one index after the stream leaving the
            // last layer application.
            if let Some(l) = cfg.target_layers.last_mut() {
                *l += 1;
            }
            let mut ink = crate::inkling_draft::InkDraft::load(files, icfg, gguf, quant)?;
            // (The target's LM head has a row per entry of its padded vocabulary; the draft's
            // token table may hold the tokens alone.)
            ink.head_rows = vocab.max(ink.w1_rows);
            return Ok(Self {
                dense: None,
                ds4: None,
                ink: Some(ink),
                verify_cap: Default::default(),
                markov: None,
                bridge: None,
                selector: None,
                conf: None,
                embed: None,
                head: None,
                target_hidden,
                device: std::sync::atomic::AtomicBool::new(false),
                gpu: Default::default(),
                gpu_fast: Default::default(),
                gpu_ctx_pf: Default::default(),
                cfg,
            });
        }
        let other_selector = cfg.dflash2.is_none() && files.names().any(|n| n.starts_with("selector_"));
        if has("d2t") || has("model.d2t") || other_selector || files.names().any(|n| n.starts_with("lilicorr")) {
            bail!("this DFlash draft needs a reduced vocabulary, selector or LiLiCorr head (not supported)");
        }
        let nm = Names {
            gguf,
            prefix: if !gguf && has("model.fc.weight") { "model." } else { "" },
        };
        let c = &cfg;
        let (h, nh) = (c.hidden, c.n_heads);
        let shape = |n: &str, s: &[usize]| -> Result<()> {
            let info = files.info(n).with_context(|| format!("DSpark draft: missing tensor {n}"))?;
            if info.shape != s {
                bail!("DSpark draft: tensor {n} has shape {:?}, expected {s:?}", info.shape);
            }
            Ok(())
        };
        let lin = |n: &str, n_out: usize, n_in: usize| -> Result<Lin<'a>> {
            // (Packed 4-bit codes and NVFP4, Muse Glimmer's INT4 and NVFP4 drafters, are read
            // as stored: their loaders check their shapes.)
            if !has(&format!("{n}_packed")) && !crate::model::is_nvfp4(files, n) {
                shape(n, &[n_out, n_in])?;
            }
            load_lin(files, n, n_out, n_in, quant)
        };
        let vecf = |n: &str, len: usize| -> Result<Vec<f32>> {
            shape(n, &[len])?;
            files.f32(n)
        };
        // Per-head matrices `[nh, n_out, n_in]`, one Lin each (GGUF bytes split, or bf16 rows).
        let heads = |n: &str, n_out: usize, n_in: usize| -> Result<Vec<Lin<'a>>> {
            shape(n, &[nh, n_out, n_in])?;
            match files.ggml(n) {
                Some(g) => {
                    let (kind, bytes) = g?;
                    bytes
                        .chunks(bytes.len() / nh)
                        .map(|b| Lin::from_gguf(kind, b, n_out, n_in))
                        .collect()
                }
                None => Ok(files.bf16(n)?.chunks(n_out * n_in).map(Lin::bf16).collect()),
            }
        };
        let n_feat = c.target_layers.len() * target_hidden;
        // DeepSeek V4 stages load in `crate::deepseek4`.
        let n_dense = if matches!(c.backbone, Backbone::Ds4(_)) { 0 } else { c.n_layers };
        let mut layers = Vec::with_capacity(n_dense);
        for l in 0..n_dense {
            let ln = |g: &str, hf: &str| nm.layer(l, g, hf);
            let attn = match &c.backbone {
                Backbone::Mla { lat, dn, dr, vd } => {
                    if !gguf {
                        bail!("MLA DSpark drafts load from GGUF only");
                    }
                    let p = format!("blk.{l}.");
                    Attn::Mla(MlaLayer {
                        attn_norm: vecf(&format!("{p}attn_norm.weight"), h)?,
                        q: lin(&format!("{p}attn_q.weight"), nh * (dn + dr), h)?,
                        kv_a: lin(&format!("{p}attn_kv_a_mqa.weight"), lat + dr, h)?,
                        kv_norm: vecf(&format!("{p}attn_kv_a_norm.weight"), *lat)?,
                        k_b: heads(&format!("{p}attn_k_b.weight"), *lat, *dn)?,
                        v_b: heads(&format!("{p}attn_v_b.weight"), *vd, *lat)?,
                        o: lin(&format!("{p}attn_output.weight"), h, nh * vd)?,
                    })
                }
                Backbone::Gqa(g) => {
                    let (hd, kvw) = (g.head_dim, g.n_kv * g.head_dim);
                    // Gemma's `post_attention_layernorm` follows the attention; Qwen's is the
                    // feed-forward input norm.
                    let opt_vec =
                        |n: String, len: usize| -> Result<Option<Vec<f32>>> { if has(&n) { vecf(&n, len).map(Some) } else { Ok(None) } };
                    let (post_attn, post_ffn) = if g.sandwich {
                        (
                            Some(vecf(&ln("post_attention_norm.weight", "post_attention_layernorm.weight"), h)?),
                            Some(vecf(&ln("post_ffw_norm.weight", "post_feedforward_layernorm.weight"), h)?),
                        )
                    } else {
                        (None, None)
                    };
                    let scalar = {
                        let n = ln("layer_output_scale.weight", "layer_scalar");
                        match opt_vec(n, 1)? {
                            Some(v) => v[0],
                            None => 1.0,
                        }
                    };
                    Attn::Gqa(GqaLayer {
                        attn_norm: vecf(&ln("attn_norm.weight", "input_layernorm.weight"), h)?,
                        q: lin(&ln("attn_q.weight", "self_attn.q_proj.weight"), nh * hd, h)?,
                        k: lin(&ln("attn_k.weight", "self_attn.k_proj.weight"), kvw, h)?,
                        v: if g.k_eq_v {
                            None
                        } else {
                            Some(lin(&ln("attn_v.weight", "self_attn.v_proj.weight"), kvw, h)?)
                        },
                        o: lin(&ln("attn_output.weight", "self_attn.o_proj.weight"), h, nh * hd)?,
                        q_norm: vecf(&ln("attn_q_norm.weight", "self_attn.q_norm.weight"), hd)?,
                        k_norm: vecf(&ln("attn_k_norm.weight", "self_attn.k_norm.weight"), hd)?,
                        post_attn,
                        post_ffn,
                        scalar,
                    })
                }
                Backbone::Ds4(_) => unreachable!(),
            };
            let sandwich = matches!(&c.backbone, Backbone::Gqa(g) if g.sandwich);
            let ffn_norm = if sandwich {
                ln("ffn_norm.weight", "pre_feedforward_layernorm.weight")
            } else {
                // llama.cpp's DSpark branch keeps Qwen's name for it.
                let n = ln("ffn_norm.weight", "post_attention_layernorm.weight");
                if gguf && !has(&n) {
                    ln("post_attention_norm.weight", "")
                } else {
                    n
                }
            };
            // DFlash-2's convolutions stay as stored (bf16 in every release).
            let conv = match &c.dflash2 {
                Some(d) => {
                    let one = |g: &str, hf: &str| -> Result<Conv<'a>> {
                        let (bn, pn) = if gguf {
                            (ln(&format!("{g}_conv_base"), ""), ln(&format!("{g}_conv_proj.weight"), ""))
                        } else {
                            (
                                ln("", &format!("{hf}.base_kernel")),
                                ln("", &format!("{hf}.kernel_projection.weight")),
                            )
                        };
                        shape(&bn, &[2, d.taps, h])?;
                        let n_out = 2 * d.taps * (h / d.group);
                        shape(&pn, &[n_out, h])?;
                        Ok(Conv {
                            base: files.f32(&bn)?,
                            proj: load_lin(files, &pn, n_out, h, Quant::Bf16)?,
                        })
                    };
                    Some((one("attn", "attention_conv")?, one("ffn", "mlp_conv")?))
                }
                None => None,
            };
            layers.push(Layer {
                conv,
                attn,
                ffn_norm: vecf(&ffn_norm, h)?,
                gate: lin(&ln("ffn_gate.weight", "mlp.gate_proj.weight"), c.inter, h)?,
                up: lin(&ln("ffn_up.weight", "mlp.up_proj.weight"), c.inter, h)?,
                down: lin(&ln("ffn_down.weight", "mlp.down_proj.weight"), h, c.inter)?,
            });
        }
        // llama.cpp's DSpark branch: `markov.w1`, `confidence.proj` (mainline: `markov_w1`,
        // `conf_proj`).
        let alt = |n: String| if gguf && !has(&n) { n.replacen('_', ".", 1) } else { n };
        let (w1n, w2n) = (
            alt(nm.top("markov_w1.weight", "markov_head.markov_w1.weight")),
            alt(nm.top("markov_w2.weight", "markov_head.markov_w2.weight")),
        );
        let markov = if has(&w1n) {
            let rank = files.info(&w1n).unwrap().shape.last().copied().unwrap_or(0);
            shape(&w1n, &[vocab, rank])?;
            let jn = nm.top("joint_proj.weight", "markov_head.joint_proj.weight");
            let joint = if has(&jn) {
                Some((
                    lin(&jn, 3 * rank, 2 * rank + h)?,
                    vecf(&nm.top("joint_proj.bias", "markov_head.joint_proj.bias"), 3 * rank)?,
                ))
            } else {
                None
            };
            Some(Markov {
                w1: Table::load(files, &w1n, vocab, rank, quant)?,
                w2: lin(&w2n, vocab, rank)?,
                joint,
                rank,
                dev: Default::default(),
            })
        } else {
            None
        };
        let selector = match &c.dflash2 {
            Some(d) => {
                if markov.is_some() || !matches!(c.backbone, Backbone::Gqa(_)) {
                    bail!("a DFlash-2 draft has grouped-query attention layers and no Markov head");
                }
                // (The codebooks are embeddings: some releases name them without `.weight`.)
                let book = |g: &str, hf: &str| -> Result<Table<'a>> {
                    let mut n = nm.top(g, &format!("candidate_selector.{hf}.weight"));
                    if !has(&n) {
                        n = nm.top(g, &format!("candidate_selector.{hf}"));
                    }
                    shape(&n, &[vocab, d.rank])?;
                    Table::load(files, &n, vocab, d.rank, Quant::Bf16)
                };
                let hn = nm.top("selector_hidden.weight", "candidate_selector.hidden_projection.weight");
                shape(&hn, &[d.rank, h])?;
                Some(Selector {
                    pred: book("selector_predecessor.weight", "predecessor_codebook")?,
                    succ: book("selector_successor.weight", "successor_codebook")?,
                    hidden: load_lin(files, &hn, d.rank, h, Quant::Bf16)?,
                })
            }
            None => None,
        };
        let bridge = match &c.bridge {
            Some(b) => {
                if gguf || markov.is_some() {
                    bail!("DSpine drafts load from their Hugging Face folder, without a Markov head");
                }
                let n = |t: &str| format!("{}selected_prefix_bridge.{t}", nm.prefix);
                // The format version of each part, and no terminal projection (`out`, trained
                // away in the variant served here).
                for v in [n("independent_write_version"), n("terminal_disabled_version")] {
                    let one = files
                        .bytes(&v)
                        .ok()
                        .is_some_and(|b| b.len() == 8 && b[0] == 1 && b[1..].iter().all(|x| *x == 0));
                    if !one {
                        bail!("DSpine draft: unsupported {v}");
                    }
                }
                if has(&n("out.weight")) && files.bytes(&n("out.weight"))?.iter().any(|x| *x != 0) {
                    bail!("DSpine draft with a terminal projection (not supported)");
                }
                // The bridge stays bf16 whatever the draft's weight format (as the reference).
                let bl = |t: &str, n_out: usize, n_in: usize| -> Result<Lin<'a>> {
                    shape(&n(t), &[n_out, n_in])?;
                    load_lin(files, &n(t), n_out, n_in, Quant::Bf16)
                };
                let nl = c.n_layers;
                shape(&n("early_read_weights"), &[nl - 1, b.code, h])?;
                shape(&n("feature_write_weights"), &[nl, h, b.rank])?;
                shape(&n("codebook"), &[vocab, b.code])?;
                let mut read = crate::model::load_lin_experts(files, &n("early_read_weights"), nl - 1, b.code, h, Quant::Bf16)?;
                read.push(bl("read_weight", b.code, h)?);
                Some(Bridge {
                    cfg: b.clone(),
                    read,
                    write: crate::model::load_lin_experts(files, &n("feature_write_weights"), nl, h, b.rank, Quant::Bf16)?,
                    gate: bl("gate.weight", b.rank, b.code)?,
                    gate_bias: vecf(&n("gate.bias"), b.rank)?,
                    pred_gate: bl("predecessor_gate.weight", b.rank, b.code)?,
                    prev: bl("prev.weight", b.rank, b.code)?,
                    codebook: Table::load(files, &n("codebook"), vocab, b.code, Quant::Bf16)?,
                })
            }
            None => None,
        };
        let conf_alt = |n: String| {
            if gguf && !has(&n) {
                n.replacen("conf_proj", "confidence.proj", 1)
            } else {
                n
            }
        };
        let cn = conf_alt(nm.top("conf_proj.weight", "confidence_head.proj.weight"));
        let conf = if has(&cn) {
            let n_in = files.info(&cn).unwrap().shape.last().copied().unwrap_or(0);
            let rank = markov.as_ref().map_or(0, |m| m.rank);
            if n_in != h && n_in != h + rank {
                bail!("DSpark confidence head of width {n_in} (hidden {h}, Markov rank {rank})");
            }
            if files.info(&cn).unwrap().shape.len() > 1 {
                shape(&cn, &[1, n_in])?;
            }
            let bn = conf_alt(nm.top("conf_proj.bias", "confidence_head.proj.bias"));
            Some(Confidence {
                w: files.f32(&cn)?,
                b: if has(&bn) { files.f32(&bn)?[0] } else { 0.0 },
            })
        } else {
            None
        };
        let mask = if c.mask == MaskEmbed::Learned {
            let n = nm.top("mask_embd.weight", "mask_embedding.weight");
            shape(&n, &[c.block_size - 1, h])?;
            Some(Table::load(files, &n, c.block_size - 1, h, quant)?)
        } else {
            None
        };
        // A draft as wide as its target shares the target's embeddings and LM head (DeepSpec
        // drafts ship frozen copies of them, which GGUF conversions may quantize further: a Q4_0
        // copy of Gemma 4's head moved the draft logits by 18%); a narrower one needs its own.
        // The MLA and DeepSeek V4 GGUF drafts use theirs, as llama.cpp does.
        let own = h != target_hidden
            || (gguf && !matches!(c.backbone, Backbone::Gqa(_)))
            || std::env::var_os("OXINFER_DSPARK_OWN_HEAD").is_some();
        let en = nm.top("token_embd.weight", "embed_tokens.weight");
        let embed = if has(&en) && own {
            shape(&en, &[vocab, h])?;
            Some(Table::load(files, &en, vocab, h, quant)?)
        } else {
            if h != target_hidden {
                bail!("the DSpark draft (hidden {h}) has no embeddings of its own for a target of hidden size {target_hidden}");
            }
            None
        };
        let hn = nm.top("output.weight", "lm_head.weight");
        let head = if has(&hn) && own {
            Some(lin(&hn, vocab, h)?)
        } else {
            if h != target_hidden {
                bail!("the DSpark draft (hidden {h}) has no LM head of its own for a target of hidden size {target_hidden}");
            }
            None
        };
        if let Backbone::Ds4(ds) = &c.backbone {
            let ds4 = crate::deepseek4::Ds4Draft::load(files, (**ds).clone(), quant, n_feat)?;
            return Ok(Self {
                dense: None,
                ds4: Some(ds4),
                ink: None,
                verify_cap: Default::default(),
                markov,
                bridge: None,
                selector: None,
                conf,
                embed,
                head,
                target_hidden,
                device: std::sync::atomic::AtomicBool::new(false),
                gpu: Default::default(),
                gpu_fast: Default::default(),
                gpu_ctx_pf: Default::default(),
                cfg,
            });
        }
        let (mut inv_freq, rope_mag) = match &c.backbone {
            Backbone::Mla { dr, .. } => cfg.rope.inv_freq(*dr),
            Backbone::Gqa(g) if g.rope_proportion < 1.0 => (rope_inv_freq(g.rope_dims, cfg.rope.rope_theta, g.rope_proportion), 1.0),
            Backbone::Gqa(g) => cfg.rope.inv_freq(g.rope_dims),
            Backbone::Ds4(_) => unreachable!(),
        };
        // llama.cpp's `rope_freqs` divide the frequencies (proportional RoPE: huge factors for
        // the pairs left unrotated).
        if gguf && has("rope_freqs.weight") {
            let ff = files.f32("rope_freqs.weight")?;
            if ff.len() != inv_freq.len() {
                bail!("DSpark draft: rope_freqs has {} entries, expected {}", ff.len(), inv_freq.len());
            }
            inv_freq = inv_freq.iter().zip(&ff).map(|(b, f)| if *f > 1e6 { 0.0 } else { b / f }).collect();
        }
        let dense = Dense {
            fc: lin(&nm.top("fc.weight", "fc.weight"), h, n_feat)?,
            enc_norm: vecf(&nm.top("enc.output_norm.weight", "hidden_norm.weight"), h)?,
            out_norm: vecf(&nm.top("output_norm.weight", "norm.weight"), h)?,
            mask,
            layers,
            inv_freq,
            rope_mag,
        };
        Ok(Self {
            dense: Some(dense),
            ds4: None,
            ink: None,
            verify_cap: Default::default(),
            markov,
            bridge,
            selector,
            conf,
            embed,
            head,
            target_hidden,
            device: std::sync::atomic::AtomicBool::new(false),
            gpu: Default::default(),
            gpu_fast: Default::default(),
            gpu_ctx_pf: Default::default(),
            cfg,
        })
    }

    /// Checks that the draft reads streams a target of `layers` layers has (`layers` itself
    /// stands for the last layer's output, see [`Target::forward_feats`]): a draft made for
    /// another model of the same width would otherwise read streams that are not there.
    pub fn check_layers(&self, layers: usize) -> Result<()> {
        let tl = &self.cfg.target_layers;
        if tl.iter().any(|&l| l > layers) {
            bail!("the draft reads target layers {tl:?}; this model has {layers}");
        }
        Ok(())
    }

    /// Runs the matmuls of a draft pass and of the injection of a round's committed tokens (the
    /// weights, the target's LM head) on the active accelerator's matrix-vector kernels
    /// (`Backend::matvec_rows`) instead of the CPU's; the attention and the small per-head
    /// matrices stay on the CPU. Without an accelerator that takes them, the CPU runs them.
    /// The drafts may differ in the last bits (the target's verification keeps the output
    /// exact). Off by default; [`DsparkDecoder::new`] sets it from [`DsparkOptions::device`].
    pub fn set_device(&self, on: bool) {
        self.device.store(on, std::sync::atomic::Ordering::Relaxed);
        if let Some(d) = &self.ink {
            d.set_device(on);
        }
    }

    /// The most draft tokens a round with this draft (or prompt lookup beside it) may verify,
    /// when the target needs a bound (Inkling-2: [`crate::inkling::MAX_DRAFT`] unless
    /// [`Dspark::set_verify_cap`] says otherwise).
    pub fn verify_cap(&self) -> Option<usize> {
        self.ink.as_ref().map(|_| {
            let c = self.verify_cap.load(std::sync::atomic::Ordering::Relaxed);
            if c == 0 { crate::inkling::MAX_DRAFT } else { c }
        })
    }

    /// Sets [`Dspark::verify_cap`] (Inkling-2's drafter: `Inkling2Model::max_draft`).
    pub fn set_verify_cap(&self, n: usize) {
        self.verify_cap.store(n, std::sync::atomic::Ordering::Relaxed);
    }

    /// Whether Inkling-2's drafter has its whole draft pass on the accelerator
    /// (`crate::inkling_draft`; made by its first draft pass): false before that pass, for
    /// other drafts, with the draft kept on the CPU, and when the kernels do not take it.
    pub fn ink_on_device(&self) -> bool {
        self.ink.as_ref().is_some_and(|d| d.device_ready().is_some())
    }

    /// Whether the draft runs its matmuls on the accelerator (see [`Dspark::set_device`]).
    pub fn device(&self) -> bool {
        self.device.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// `linear_multi` of the draft: for a few rows on the accelerator's matrix-vector kernels
    /// when the draft runs there, else (or when they decline) as usual.
    fn lin(&self, jobs: &mut [(&Lin, usize, &mut [f32])], n_in: usize, x: &[f32], t: usize) {
        if t <= 4 && self.device() {
            let mut dj: Vec<(&Lin, Option<&Lin>, usize, &mut [f32])> = jobs.iter_mut().map(|(l, n, y)| (*l, None, *n, &mut **y)).collect();
            if linear_rows_device(&mut dj, n_in, x, t) {
                return;
            }
        }
        linear_multi(jobs, n_in, x, t);
    }

    /// The MLP's `act(gate x) * up x` (`[t, inter]`, SiLU or GELU), as [`Dspark::lin`].
    fn glu(&self, l: &Layer, x: &[f32], t: usize) -> Vec<f32> {
        let (h, inter) = (self.cfg.hidden, self.cfg.inter);
        let gelu = matches!(&self.cfg.backbone, Backbone::Gqa(g) if g.gelu);
        let oai = matches!(&self.cfg.backbone, Backbone::Gqa(g) if g.oai);
        let mut g = vec![0f32; t * inter];
        if !gelu && !oai && t <= 4 && self.device() && linear_rows_device(&mut [(&l.gate, Some(&l.up), inter, &mut g[..])], h, x, t) {
            return g;
        }
        let mut u = vec![0f32; t * inter];
        self.lin(&mut [(&l.gate, inter, &mut g[..]), (&l.up, inter, &mut u[..])], h, x, t);
        if oai {
            crate::moe::Act::SwigluOai { alpha: 1.702, limit: 7.0 }.apply(&mut g, &mut u);
        } else if gelu {
            gelu_mul(&mut g, &u);
        } else {
            silu_mul(&mut g, &u);
        }
        g
    }

    fn dense(&self) -> &Dense<'a> {
        self.dense.as_ref().expect("a dense DSpark backbone")
    }

    pub fn new_session(&self) -> DsparkSession {
        let gpu = self.gpu_built();
        let (n, wa, wb, keep) = match (&self.cfg.backbone, &self.ds4) {
            // DeepSeek V4: per stage its window keys, `head_dim` per position, indexed from
            // position 0 (no trimming).
            (_, Some(d)) => (d.n_stages(), d.cfg.head_dim, 0, 0),
            (Backbone::Mla { lat, dr, .. }, _) => (self.cfg.n_layers, *lat, *dr, 0),
            (Backbone::Gqa(g), _) => (self.cfg.n_layers, g.n_kv * g.head_dim, g.n_kv * g.head_dim, 0),
            (Backbone::Ds4(_), None) => unreachable!(),
        };
        // Bounded when every layer has a window (the GPU plans keep every position).
        let keep = match self.cfg.windows.iter().min() {
            Some(&w) if w > 0 && self.ds4.is_none() && !gpu => self.cfg.windows.iter().copied().max().unwrap_or(0),
            _ => keep,
        };
        let kv = match &self.cfg.backbone {
            Backbone::Gqa(g) if gpu => (0..n).map(|_| LayerCache::new(g.n_kv, g.head_dim)).collect(),
            _ => Vec::new(),
        };
        DsparkSession {
            a: vec![Vec::new(); n],
            b: vec![Vec::new(); n],
            wa,
            wb,
            keep,
            slack: SLACK,
            start: 0,
            kv,
            gpu_ctx: Default::default(),
            gpu_block: Default::default(),
            gpu_head: Default::default(),
            fast: false,
            len: 0,
            rnn: Vec::new(),
            rnn_start: 0,
            rnn_w: 0,
            ink_dev: Default::default(),
            ink_sync: 0,
        }
    }

    /// Weight bytes one draft pass reads (without the target's LM head).
    pub fn pass_bytes(&self) -> usize {
        let markov = self
            .markov
            .as_ref()
            .map_or(0, |m| m.w2.bytes() + m.joint.as_ref().map_or(0, |j| j.0.bytes()));
        if let Some(d) = &self.ds4 {
            return d.pass_bytes(self.cfg.block_size) + markov;
        }
        if let Some(d) = &self.ink {
            return d.pass_bytes();
        }
        let m = self.dense();
        let mut n = m.fc.bytes();
        for l in &m.layers {
            n += [&l.gate, &l.up, &l.down].iter().map(|w| w.bytes()).sum::<usize>();
            n += match &l.attn {
                Attn::Mla(a) => {
                    [&a.q, &a.kv_a, &a.o].iter().map(|w| w.bytes()).sum::<usize>()
                        + a.k_b.iter().chain(&a.v_b).map(|w| w.bytes()).sum::<usize>()
                }
                Attn::Gqa(a) => [Some(&a.q), Some(&a.k), a.v.as_ref(), Some(&a.o)]
                    .iter()
                    .flatten()
                    .map(|w| w.bytes())
                    .sum(),
            };
        }
        n + markov + self.head.as_ref().map_or(0, |h| h.bytes())
    }

    /// Cos / sin tables (scaled by the YaRN magnitude) for `positions`.
    fn rope(&self, positions: &[usize]) -> (Vec<f32>, Vec<f32>) {
        let m = self.dense();
        let (mut cos, mut sin) = rope_tables(positions, &m.inv_freq);
        if m.rope_mag != 1.0 {
            cos.iter_mut().chain(sin.iter_mut()).for_each(|v| *v *= m.rope_mag);
        }
        (cos, sin)
    }

    /// An MLA layer's latent and rotated rotary key for `t` rows of its `kv_a` projection (`kv`,
    /// `[t, lat + dr]`) at positions `start..`: `([t, lat], [t, dr])`.
    fn latent(&self, l: &MlaLayer, kv: &[f32], t: usize, start: usize) -> (Vec<f32>, Vec<f32>) {
        let c = &self.cfg;
        let Backbone::Mla { lat, dr, .. } = c.backbone else {
            unreachable!()
        };
        let positions: Vec<usize> = (start..start + t).collect();
        let (cos, sin) = self.rope(&positions);
        let half = dr / 2;
        let (mut cl, mut kr) = (vec![0f32; t * lat], vec![0f32; t * dr]);
        for ti in 0..t {
            let row = &kv[ti * (lat + dr)..(ti + 1) * (lat + dr)];
            rmsnorm_f32w(&row[..lat], &l.kv_norm, c.eps, &mut cl[ti * lat..(ti + 1) * lat]);
            let k = &mut kr[ti * dr..(ti + 1) * dr];
            k.copy_from_slice(&row[lat..]);
            apply_rope_interleaved(k, &cos[ti * half..(ti + 1) * half], &sin[ti * half..(ti + 1) * half]);
        }
        (cl, kr)
    }

    /// A GQA layer's keys and values from its projections of `t` rows at positions `start..`
    /// (`k` `[t, n_kv * hd]`; `v` the same, or None when the values are the raw keys): normed
    /// and rotated keys, (normed) values.
    fn keys_values(
        &self,
        l: &GqaLayer,
        g: &GqaConfig,
        mut k: Vec<f32>,
        v: Option<Vec<f32>>,
        t: usize,
        start: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let c = &self.cfg;
        let hd = g.head_dim;
        let mut v = v.unwrap_or_else(|| k.clone());
        if g.v_norm {
            for_chunks(&mut v, hd, t > 1, |_, vh| rmsnorm_inplace(vh, None, c.eps));
        }
        let positions: Vec<usize> = (start..start + t).collect();
        let (cos, sin) = self.rope(&positions);
        let half = g.rope_dims / 2;
        for_chunks(&mut k, hd, t > 1, |i, kh| {
            let ti = i / g.n_kv;
            rmsnorm_f32w_inplace(kh, &l.k_norm, c.eps);
            apply_rope(
                &mut kh[..2 * half],
                &cos[ti * half..(ti + 1) * half],
                &sin[ti * half..(ti + 1) * half],
            );
        });
        (k, v)
    }

    /// Every layer's key-side projections of the same rows `x` (`[t, H]`), in one batch: MLA's
    /// `kv_a` (`[t, lat + dr]`, second None), GQA's keys and values (None: the keys double as
    /// values).
    fn kv_projections(&self, x: &[f32], t: usize) -> Vec<(Vec<f32>, Option<Vec<f32>>)> {
        let m = self.dense();
        let h = self.cfg.hidden;
        let mut out: Vec<(Vec<f32>, Option<Vec<f32>>)> = m
            .layers
            .iter()
            .map(|l| match (&l.attn, &self.cfg.backbone) {
                (Attn::Mla(_), Backbone::Mla { lat, dr, .. }) => (vec![0f32; t * (lat + dr)], None),
                (Attn::Gqa(a), Backbone::Gqa(g)) => {
                    let w = g.n_kv * g.head_dim;
                    (vec![0f32; t * w], a.v.as_ref().map(|_| vec![0f32; t * w]))
                }
                _ => unreachable!(),
            })
            .collect();
        let mut jobs: Vec<(&Lin, usize, &mut [f32])> = Vec::new();
        for (l, (k, v)) in m.layers.iter().zip(out.iter_mut()) {
            match &l.attn {
                Attn::Mla(a) => jobs.push((&a.kv_a, k.len() / t, &mut k[..])),
                Attn::Gqa(a) => {
                    jobs.push((&a.k, k.len() / t, &mut k[..]));
                    if let (Some(wv), Some(v)) = (&a.v, v.as_mut()) {
                        jobs.push((wv, v.len() / t, &mut v[..]));
                    }
                }
            }
        }
        self.lin(&mut jobs, h, x, t);
        out
    }

    /// Adds the target features of the next `t` positions (`feats` `[t, n_feat]`, as
    /// [`Target::forward_feats`] returns them) to the draft's context cache.
    pub fn inject(&self, sess: &mut DsparkSession, feats: &[f32], t: usize) {
        if t == 0 {
            return;
        }
        let _timer = crate::prof::start(crate::prof::Cat::Other);
        let h = self.cfg.hidden;
        let n_feat = self.cfg.target_layers.len() * self.target_hidden;
        assert_eq!(feats.len(), t * n_feat);
        if let Some(d) = &self.ds4 {
            for (li, kv) in d.context(feats, t, sess.len).into_iter().enumerate() {
                sess.a[li].extend_from_slice(&kv);
            }
            sess.len += t;
            return;
        }
        if let Some(d) = &self.ink {
            // On the accelerator once a draft pass made the drafter there (the device copy of the
            // cache brought up to date first).
            let on_dev = d
                .device_ready()
                .filter(|dv| Self::ink_sync(*dv, sess))
                .and_then(|dv| dv.context(&mut sess.ink_dev, feats, t, sess.len));
            let synced = on_dev.is_some();
            let (kv, rnn) = on_dev.unwrap_or_else(|| d.context(feats, t, sess.len));
            if synced {
                sess.ink_sync = sess.len + t;
            }
            for (li, (k, v)) in kv.into_iter().enumerate() {
                sess.push(li, &k, &v);
            }
            if sess.rnn.is_empty() {
                sess.rnn_start = sess.len;
            }
            sess.rnn_w = h;
            sess.rnn.extend_from_slice(&rnn);
            sess.len += t;
            // The head reads the row before the anchor: keep a few beyond the rollback depth.
            let kept = (sess.len - sess.rnn_start).saturating_sub(2 * SLACK);
            if kept > 0 {
                sess.rnn.drain(..kept * h);
                sess.rnn_start += kept;
            }
            sess.trim();
            return;
        }
        let done = self.gpu_inject(sess, feats, t);
        if done == t {
            return;
        }
        let (feats, t) = (&feats[done * n_feat..], t - done);
        let m = self.dense();
        let mut x = vec![0f32; t * h];
        self.lin(&mut [(&m.fc, h, &mut x[..])], n_feat, feats, t);
        rmsnorm_f32w_rows_inplace(&mut x, h, &m.enc_norm, self.cfg.eps);
        let kvs = self.kv_projections(&x, t);
        for (li, (l, (k, v))) in m.layers.iter().zip(kvs).enumerate() {
            match (&l.attn, &self.cfg.backbone) {
                (Attn::Mla(a), _) => {
                    let (cl, kr) = self.latent(a, &k, t, sess.len);
                    sess.push(li, &cl, &kr);
                }
                (Attn::Gqa(q), Backbone::Gqa(g)) => {
                    let (k, v) = self.keys_values(q, g, k, v, t, sess.len);
                    match sess.kv.get_mut(li) {
                        Some(c) => c.push(&k, &v, t),
                        None => sess.push(li, &k, &v),
                    }
                }
                _ => unreachable!(),
            }
        }
        sess.len += t;
        sess.trim();
    }

    /// The token embedding rows of the block: `anchor`, then the mask rows (`[nb, H]`).
    fn block_input<M: Target + ?Sized>(&self, target: &M, anchor: u32, nb: usize) -> Vec<f32> {
        let c = &self.cfg;
        let h = c.hidden;
        let mut x = vec![0f32; nb * h];
        let emb = |tok: u32, out: &mut [f32]| match &self.embed {
            Some(e) => e.row(tok as usize, out),
            None => target.embed_row(tok, out),
        };
        emb(anchor, &mut x[..h]);
        for i in 1..nb {
            let row = &mut x[i * h..(i + 1) * h];
            match (c.mask, self.dense.as_ref().and_then(|d| d.mask.as_ref())) {
                (MaskEmbed::Learned, Some(m)) => m.row(i - 1, row),
                (MaskEmbed::Token(id), _) => emb(id, row),
                _ => unreachable!(),
            }
        }
        // The learned mask rows are used as they are; token embeddings get the input scale.
        let scale = c.embed_scale.unwrap_or_else(|| target.embed_scale());
        if scale != 1.0 {
            let rows = if c.mask == MaskEmbed::Learned { 1 } else { nb };
            x[..rows * h].iter_mut().for_each(|v| *v *= scale);
        }
        x
    }

    /// Runs the block `[anchor, mask_1, ..]` of `nb` rows at positions `sess.len..` through the
    /// draft layers; returns the final-normed states `[nb, H]`.
    fn block<M: Target + ?Sized>(
        &self,
        target: &M,
        sess: &DsparkSession,
        anchor: u32,
        nb: usize,
        mut stash: Option<&mut BridgeState>,
    ) -> Vec<f32> {
        let c = &self.cfg;
        let h = c.hidden;
        let pos = sess.len;
        let mut x = self.block_input(target, anchor, nb);
        if let Some(d) = &self.ds4 {
            // The window of the last `window` positions.
            let hd = d.cfg.head_dim;
            let lo = pos.saturating_sub(c.windows.first().copied().unwrap_or(0));
            let ctx: Vec<&[f32]> = sess.a.iter().map(|kv| &kv[lo * hd..pos * hd]).collect();
            let (hid, raw) = d.block(&x, nb, pos, &ctx);
            if let Some(st) = stash.as_deref_mut() {
                st.pre_norm = raw;
            }
            return hid;
        }
        let m = self.dense();
        let positions: Vec<usize> = (pos..pos + nb).collect();
        let (cos, sin) = self.rope(&positions);
        let mut hn = vec![0f32; nb * h];
        let mut o = vec![0f32; nb * h];
        for (li, l) in m.layers.iter().enumerate() {
            // The context the block sees: the last `window` positions, whatever the slot (fewer
            // after a deep truncation, see `DsparkSession::truncate`).
            let lo = match c.windows[li] {
                0 => 0,
                w => pos.saturating_sub(w),
            };
            let lo = lo.max(sess.start);
            let (att_norm, post_attn) = match &l.attn {
                Attn::Mla(m) => (&m.attn_norm, None),
                Attn::Gqa(q) => (&q.attn_norm, q.post_attn.as_ref()),
            };
            rmsnorm_f32w_rows(&x, h, att_norm, c.eps, &mut hn);
            let after = l.conv.as_ref().map(|(a, _)| self.conv_in(a, &mut hn, nb));
            match (&l.attn, &c.backbone) {
                (Attn::Mla(m), _) => self.mla_attention(m, sess, li, &hn, nb, lo, &cos, &sin, &mut o),
                (Attn::Gqa(q), Backbone::Gqa(g)) => self.gqa_attention(q, g, sess, li, &hn, nb, lo, &mut o),
                _ => unreachable!(),
            }
            if let (Some((a, _)), Some(k)) = (&l.conv, &after) {
                self.conv(a, 1, k, &mut o, nb);
            }
            if let Some(w) = post_attn {
                rmsnorm_f32w_rows_inplace(&mut o, h, w, c.eps);
            }
            add_inplace(&mut x, &o);
            rmsnorm_f32w_rows(&x, h, &l.ffn_norm, c.eps, &mut hn);
            let after = l.conv.as_ref().map(|(_, m)| self.conv_in(m, &mut hn, nb));
            let g = self.glu(l, &hn, nb);
            self.lin(&mut [(&l.down, h, &mut o[..])], c.inter, &g, nb);
            if let (Some((_, m)), Some(k)) = (&l.conv, &after) {
                self.conv(m, 1, k, &mut o, nb);
            }
            if let Attn::Gqa(q) = &l.attn {
                if let Some(w) = &q.post_ffn {
                    rmsnorm_f32w_rows_inplace(&mut o, h, w, c.eps);
                }
                add_inplace(&mut x, &o);
                if q.scalar != 1.0 {
                    scale_inplace(&mut x, q.scalar);
                }
            } else {
                add_inplace(&mut x, &o);
            }
            if let Some(b) = &self.bridge {
                let last = li + 1 == m.layers.len();
                self.bridge_write(b, li, anchor, &mut x, nb, stash.as_deref_mut().filter(|_| last));
            }
        }
        rmsnorm_f32w_rows_inplace(&mut x, h, &m.out_norm, c.eps);
        x
    }

    /// A DFlash-2 convolution before its sublayer ([`Dflash2Config`]): `x` (`[nb, H]`, the
    /// sublayer's normed input) becomes what the sublayer reads; returns the coefficients of
    /// the convolution after it (`[nb, taps, groups]`).
    fn conv_in(&self, cv: &Conv, x: &mut [f32], nb: usize) -> Vec<f32> {
        let d = self.cfg.dflash2.as_ref().expect("a convolution without its sizes");
        let h = self.cfg.hidden;
        let per = d.taps * (h / d.group);
        let mut k = vec![0f32; nb * 2 * per];
        self.lin(&mut [(&cv.proj, 2 * per, &mut k[..])], h, x, nb);
        let (mut before, mut after) = (Vec::with_capacity(nb * per), Vec::with_capacity(nb * per));
        for row in k.chunks(2 * per) {
            before.extend_from_slice(&row[..per]);
            after.extend_from_slice(&row[per..]);
        }
        self.conv(cv, 0, &before, x, nb);
        after
    }

    /// `x[r] = sum over taps t of (base[side][t] + k[r][t] of the channel's group) * x[r - t]`
    /// over the block's rows (`x` `[nb, H]`, `k` `[nb, taps, groups]`), see [`Dflash2Config`].
    fn conv(&self, cv: &Conv, side: usize, k: &[f32], x: &mut [f32], nb: usize) {
        let d = self.cfg.dflash2.as_ref().expect("a convolution without its sizes");
        let h = self.cfg.hidden;
        let (taps, gs) = (d.taps, d.group);
        let groups = h / gs;
        let base = &cv.base[side * taps * h..(side + 1) * taps * h];
        let src = x.to_vec();
        for_chunks(x, h, nb > 1, |r, out| {
            let kr = &k[r * taps * groups..(r + 1) * taps * groups];
            for (t, (bt, kt)) in base.chunks(h).zip(kr.chunks(groups)).enumerate() {
                if t == 0 {
                    for ((o, b), g) in out.chunks_mut(gs).zip(bt.chunks(gs)).zip(kt) {
                        for (v, b) in o.iter_mut().zip(b) {
                            *v *= b + g;
                        }
                    }
                } else if r >= t {
                    let prev = &src[(r - t) * h..(r - t + 1) * h];
                    for (((o, b), g), p) in out.chunks_mut(gs).zip(bt.chunks(gs)).zip(kt).zip(prev.chunks(gs)) {
                        for ((v, b), p) in o.iter_mut().zip(b).zip(p) {
                            *v += (b + g) * p;
                        }
                    }
                }
            }
        });
    }

    /// DFlash-2's candidates of each of the `k` rows of `logits` (`[k, vocab]`: the `top_k`
    /// largest of a row, of equals the lower ids) and the rows `hid` (`[k, H]`) projected for the
    /// pair scores (`[k, rank]`), the rows in parallel.
    fn select_rows(&self, s: &Selector, hid: &[f32], logits: &[f32], k: usize) -> (Vec<Vec<(f32, u32)>>, Vec<f32>) {
        let d = self.cfg.dflash2.as_ref().expect("a selector without its sizes");
        let v = logits.len() / k;
        let top_k = d.top_k;
        let mut tops: Vec<Vec<(f32, u32)>> = vec![Vec::new(); k];
        let tp = SendPtrTop(tops.as_mut_ptr());
        crate::pool::run(k, &|i| {
            let mut top: Vec<(f32, u32)> = Vec::with_capacity(top_k + 1);
            for (j, &x) in logits[i * v..(i + 1) * v].iter().enumerate() {
                if top.len() == top_k && x <= top[top_k - 1].0 {
                    continue;
                }
                let at = top.partition_point(|&(t, _)| t >= x);
                top.insert(at, (x, j as u32));
                top.truncate(top_k);
            }
            // SAFETY: each job writes its own row's entry.
            unsafe { *tp.get().add(i) = top };
        });
        let mut hp = vec![0f32; k * d.rank];
        linear(&s.hidden, d.rank, self.cfg.hidden, hid, k, &mut hp);
        (tops, hp)
    }

    /// DFlash-2's candidate selector on one row's logits ([`Dflash2Config`]): of its candidates
    /// `top` and projected row `hp` ([`Self::select_rows`]), the candidates keep their logit plus
    /// the pair score with `prev`, the others are out. Returns the candidates' ids in increasing
    /// order.
    fn select(&self, s: &Selector, top: &[(f32, u32)], hp: &[f32], prev: u32, logits: &mut [f32]) -> Vec<u32> {
        let d = self.cfg.dflash2.as_ref().expect("a selector without its sizes");
        let r = d.rank;
        let mut p = vec![0f32; r];
        s.pred.row(prev as usize, &mut p);
        for (a, b) in p.iter_mut().zip(hp) {
            *a *= b;
        }
        let mut sc = vec![0f32; r];
        logits.fill(f32::NEG_INFINITY);
        for &(v, c) in top {
            s.succ.row(c as usize, &mut sc);
            logits[c as usize] = v + dot(&p, &sc);
        }
        let mut ids: Vec<u32> = top.iter().map(|e| e.1).collect();
        ids.sort_unstable();
        ids
    }

    /// The bridge write after layer `li` on the block's residual streams `x` (`[nb, H]`, updated
    /// in place; the anchor row is left as it is), see [`Bridge`]. `stash` receives the state
    /// before the write.
    fn bridge_write(&self, b: &Bridge, li: usize, anchor: u32, x: &mut [f32], nb: usize, stash: Option<&mut BridgeState>) {
        let h = self.cfg.hidden;
        let (cs, r, eps) = (b.cfg.code, b.cfg.rank, b.cfg.eps);
        let sqrt_c = (cs as f32).sqrt();
        let rms: Vec<f32> = x
            .chunks_exact(h)
            .map(|row| (dot(row, row) / h as f32).max(f32::MIN_POSITIVE).sqrt())
            .collect();
        let mut normed = x.to_vec();
        for (row, &s) in normed.chunks_exact_mut(h).zip(&rms) {
            scale_inplace(row, 1.0 / (s + eps));
        }
        let mut codes = vec![0f32; nb * cs];
        self.lin(&mut [(&b.read[li], cs, &mut codes[..])], h, &normed, nb);
        for row in codes.chunks_exact_mut(cs) {
            let n = dot(row, row).sqrt();
            scale_inplace(row, sqrt_c / (n + eps));
        }
        b.codebook.row(anchor as usize, &mut codes[..cs]);
        scale_inplace(&mut codes[..cs], sqrt_c);
        let (mut q, mut s, mut v) = (vec![0f32; nb * r], vec![0f32; nb * r], vec![0f32; nb * r]);
        self.lin(
            &mut [(&b.gate, r, &mut q[..]), (&b.pred_gate, r, &mut s[..]), (&b.prev, r, &mut v[..])],
            cs,
            &codes,
            nb,
        );
        let mut msg = vec![0f32; nb * r];
        for t in 1..nb {
            for e in 0..r {
                let g = 1.0 / (1.0 + (-(q[t * r + e] + s[(t - 1) * r + e] + b.gate_bias[e])).exp());
                msg[t * r + e] = g * v[(t - 1) * r + e];
            }
        }
        let mut delta = vec![0f32; nb * h];
        self.lin(&mut [(&b.write[li], h, &mut delta[..])], r, &msg, nb);
        if let Some(st) = stash {
            st.raw = x.to_vec();
            st.rms = rms.clone();
            st.q = q;
        }
        for t in 1..nb {
            axpy(&mut x[t * h..(t + 1) * h], rms[t], &delta[t * h..(t + 1) * h]);
        }
    }

    /// The refined scores of block row `row` (a draft slot) once the token before it, `sender`,
    /// is known: the last write redone with `sender`'s codebook row, the final norm, and the LM
    /// head on the `top_k` candidates of `scores` (the slot's output of the parallel pass, ties
    /// to the lower id). Rewrites `scores`: the candidates' refined values, everything else
    /// excluded.
    fn refine<M: Target + ?Sized>(&self, target: &M, b: &Bridge, st: &BridgeState, row: usize, sender: u32, scores: &mut [f32]) {
        let c = &self.cfg;
        let h = c.hidden;
        let (cs, r) = (b.cfg.code, b.cfg.rank);
        let mut idx: Vec<u32> = (0..scores.len() as u32).collect();
        let k = b.cfg.top_k.min(idx.len());
        if k < idx.len() {
            idx.select_nth_unstable_by(k - 1, |a, z| scores[*z as usize].total_cmp(&scores[*a as usize]).then(a.cmp(z)));
            idx.truncate(k);
        }
        idx.sort_unstable();
        let mut e = vec![0f32; cs];
        b.codebook.row(sender as usize, &mut e);
        scale_inplace(&mut e, (cs as f32).sqrt());
        let (mut s, mut v) = (vec![0f32; r], vec![0f32; r]);
        self.lin(&mut [(&b.pred_gate, r, &mut s[..]), (&b.prev, r, &mut v[..])], cs, &e, 1);
        let msg: Vec<f32> = (0..r)
            .map(|i| v[i] / (1.0 + (-(st.q[row * r + i] + s[i] + b.gate_bias[i])).exp()))
            .collect();
        let mut x = vec![0f32; h];
        self.lin(&mut [(b.write.last().unwrap(), h, &mut x[..])], r, &msg, 1);
        scale_inplace(&mut x, st.rms[row]);
        add_inplace(&mut x, &st.raw[row * h..(row + 1) * h]);
        rmsnorm_f32w_inplace(&mut x, &self.dense().out_norm, c.eps);
        // The candidates' head rows where they can be read; the whole head otherwise.
        let mut rows = vec![0f32; k * h];
        let mut cand: Vec<f32> = match &self.head {
            Some(hd) if hd.rows(&idx, h, &mut rows) => rows.chunks_exact(h).map(|w| dot(w, &x)).collect(),
            Some(hd) => {
                let mut y = vec![0f32; scores.len()];
                self.lin(&mut [(hd, scores.len(), &mut y[..])], h, &x, 1);
                idx.iter().map(|&t| y[t as usize]).collect()
            }
            None if target.head_rows(&idx, &mut rows) => rows.chunks_exact(h).map(|w| dot(w, &x)).collect(),
            None => {
                let y = target.head_raw(&x, 1);
                idx.iter().map(|&t| y[t as usize]).collect()
            }
        };
        if let Some(cap) = c.softcap {
            cand.iter_mut().for_each(|v| *v = (*v / cap).tanh() * cap);
        }
        scores.fill(f32::NEG_INFINITY);
        for (&t, &l) in idx.iter().zip(&cand) {
            scores[t as usize] = l;
        }
    }

    /// MLA attention of the block rows `hn` (`[nb, H]`) over context positions `lo..` and the
    /// whole block; writes the output projection to `o` (`[nb, H]`).
    #[allow(clippy::too_many_arguments)]
    fn mla_attention(
        &self,
        l: &MlaLayer,
        sess: &DsparkSession,
        li: usize,
        hn: &[f32],
        nb: usize,
        lo: usize,
        cos: &[f32],
        sin: &[f32],
        o: &mut [f32],
    ) {
        let c = &self.cfg;
        let Backbone::Mla { lat, dn, dr, vd } = c.backbone else {
            unreachable!()
        };
        let (h, nh) = (c.hidden, c.n_heads);
        let qk = dn + dr;
        let pos = sess.len;
        let half = dr / 2;
        let n_ctx = pos - lo;
        let scale = (qk as f32).powf(-0.5);
        let mut q = vec![0f32; nb * nh * qk];
        let mut kv = vec![0f32; nb * (lat + dr)];
        self.lin(&mut [(&l.q, nh * qk, &mut q[..]), (&l.kv_a, lat + dr, &mut kv[..])], h, hn, nb);
        let (bc, br) = self.latent(l, &kv, nb, pos);
        // Non-rotary queries per head [nh][nb][dn] onto the latent; rotary parts rotated.
        let mut qn = vec![0f32; nh * nb * dn];
        for i in 0..nb {
            for hh in 0..nh {
                let qh = &mut q[(i * nh + hh) * qk..(i * nh + hh + 1) * qk];
                qn[(hh * nb + i) * dn..(hh * nb + i + 1) * dn].copy_from_slice(&qh[..dn]);
                apply_rope_interleaved(&mut qh[dn..], &cos[i * half..(i + 1) * half], &sin[i * half..(i + 1) * half]);
            }
        }
        let ql = crate::mistral4::per_head(&l.k_b, &qn, nb, dn, lat);
        let (cc, cr) = sess.range(li, lo, pos);
        let mut ol = vec![0f32; nh * nb * lat];
        let op = SendPtr(ol.as_mut_ptr());
        crate::pool::run(nb * nh, &|task| {
            let (i, hh) = (task / nh, task % nh);
            let qlh = &ql[(hh * nb + i) * lat..(hh * nb + i + 1) * lat];
            let qr = &q[(i * nh + hh) * qk + dn..(i * nh + hh + 1) * qk];
            let key = |j: usize| -> (&[f32], &[f32]) {
                if j < n_ctx {
                    (&cc[j * lat..(j + 1) * lat], &cr[j * dr..(j + 1) * dr])
                } else {
                    let b = j - n_ctx;
                    (&bc[b * lat..(b + 1) * lat], &br[b * dr..(b + 1) * dr])
                }
            };
            let mut s: Vec<f32> = (0..n_ctx + nb)
                .map(|j| {
                    let (kc, kr) = key(j);
                    (dot(qlh, kc) + dot(qr, kr)) * scale
                })
                .collect();
            softmax_inplace(&mut s);
            // SAFETY: each (row, head) task writes its own latent row.
            let o = unsafe { std::slice::from_raw_parts_mut(op.get().add((hh * nb + i) * lat), lat) };
            for (j, &p) in s.iter().enumerate() {
                axpy(o, p, key(j).0);
            }
        });
        let v = crate::mistral4::per_head(&l.v_b, &ol, nb, lat, vd);
        let mut att = vec![0f32; nb * nh * vd];
        for i in 0..nb {
            for hh in 0..nh {
                att[(i * nh + hh) * vd..(i * nh + hh + 1) * vd].copy_from_slice(&v[(hh * nb + i) * vd..(hh * nb + i + 1) * vd]);
            }
        }
        self.lin(&mut [(&l.o, h, o)], nh * vd, &att, nb);
    }

    /// Grouped-query attention of the block rows `hn` (`[nb, H]`) over context positions `lo..`
    /// and the block (causal or not); writes the output projection to `o` (`[nb, H]`).
    #[allow(clippy::too_many_arguments)]
    fn gqa_attention(&self, l: &GqaLayer, g: &GqaConfig, sess: &DsparkSession, li: usize, hn: &[f32], nb: usize, lo: usize, o: &mut [f32]) {
        let c = &self.cfg;
        let (h, nh, hd, nkv) = (c.hidden, c.n_heads, g.head_dim, g.n_kv);
        let kvw = nkv * hd;
        let pos = sess.len;
        let n_ctx = pos - lo;
        let causal = c.causal[li];
        let mut q = vec![0f32; nb * nh * hd];
        let mut k = vec![0f32; nb * kvw];
        let mut v = l.v.as_ref().map(|_| vec![0f32; nb * kvw]);
        {
            let mut jobs: Vec<(&Lin, usize, &mut [f32])> = vec![(&l.q, nh * hd, &mut q[..]), (&l.k, kvw, &mut k[..])];
            if let (Some(wv), Some(v)) = (&l.v, v.as_mut()) {
                jobs.push((wv, kvw, &mut v[..]));
            }
            self.lin(&mut jobs, h, hn, nb);
        }
        let positions: Vec<usize> = (pos..pos + nb).collect();
        let (cos, sin) = self.rope(&positions);
        let half = g.rope_dims / 2;
        for_chunks(&mut q, hd, true, |i, qh| {
            let ti = i / nh;
            rmsnorm_f32w_inplace(qh, &l.q_norm, c.eps);
            apply_rope(
                &mut qh[..2 * half],
                &cos[ti * half..(ti + 1) * half],
                &sin[ti * half..(ti + 1) * half],
            );
        });
        let (bk, bv) = self.keys_values(l, g, k, v, nb, pos);
        let (ck, cv) = sess.range(li, lo, pos);
        let mut att = vec![0f32; nb * nh * hd];
        let ap = SendPtr(att.as_mut_ptr());
        let group = nh / nkv;
        crate::pool::run(nb * nh, &|task| {
            let (i, hh) = (task / nh, task % nh);
            let kvh = hh / group;
            let qh = &q[(i * nh + hh) * hd..(i * nh + hh + 1) * hd];
            let rows = if causal { i + 1 } else { nb };
            let kv = |j: usize| -> (&[f32], &[f32]) {
                if j < n_ctx {
                    let o = j * kvw + kvh * hd;
                    (&ck[o..o + hd], &cv[o..o + hd])
                } else {
                    let o = (j - n_ctx) * kvw + kvh * hd;
                    (&bk[o..o + hd], &bv[o..o + hd])
                }
            };
            // (DFlash-2: the context within the window of the row's own position.)
            let skip = match c.windows[li] {
                w if w > 0 && c.dflash2.is_some() => (pos + i + 1).saturating_sub(lo + w).min(n_ctx),
                _ => 0,
            };
            let mut s: Vec<f32> = (skip..n_ctx + rows).map(|j| dot(qh, kv(j).0) * g.attn_scale).collect();
            softmax_inplace(&mut s);
            // SAFETY: each (row, head) task writes its own output slice.
            let out = unsafe { std::slice::from_raw_parts_mut(ap.get().add((i * nh + hh) * hd), hd) };
            for (j, &p) in s.iter().enumerate() {
                axpy(out, p, kv(skip + j).1);
            }
        });
        self.lin(&mut [(&l.o, h, o)], nh * hd, &att, nb);
    }

    /// Drafts up to `k` tokens (1 to [`DsparkConfig::max_draft`]) after `anchor`, the committed
    /// token at position `sess.len` the target has not run yet. The block is cut before the
    /// first draft whose probability under the draft's own softmax is below `p_min`, or whose
    /// confidence (the confidence head's estimate that it is accepted) is below `conf_min` (0:
    /// never), which leaves the output distribution unchanged.
    ///
    /// Above temperature 0 each draft is drawn from the draft's distribution with the uniform
    /// the sampler's generator will give the target's draw at that position
    /// ([`Sampler::peek_uniform`]; the generator is not advanced): where the draft's distribution
    /// is the target's, the draft is the token the target's draw gives, which is the test of
    /// [`DsparkDecoder::step`].
    #[allow(clippy::too_many_arguments)]
    pub fn propose<M: Target + ?Sized>(
        &self,
        target: &M,
        sess: &mut DsparkSession,
        anchor: u32,
        k: usize,
        p_min: f32,
        conf_min: f32,
        sampler: &mut Sampler,
    ) -> Proposal {
        let mut p = Proposal::default();
        let greedy = sampler.plain_greedy();
        p.tokens = self.slots(target, sess, anchor, k, greedy, &mut |_, logits, conf, cands| {
            if conf.is_some_and(|c| c < conf_min) {
                return None;
            }
            // (Greedy over a selector's candidates: the argmax and softmax of the row, read
            // over them alone, the rest of the row being minus infinity.)
            let (q, d, pd) = match cands.filter(|c| greedy && !c.is_empty()) {
                Some(c) => {
                    let d = c
                        .iter()
                        .copied()
                        .fold(c[0], |a, t| if logits[t as usize] > logits[a as usize] { t } else { a });
                    (Dist::point(d), d, softmax_among(logits, c, d))
                }
                None => {
                    let q = sampler.dist_of(logits, true);
                    let d = if sampler.greedy() {
                        q.first()
                    } else {
                        Sampler::draw_dist(&q, sampler.peek_uniform(p.dists.len()))
                    };
                    let pd = softmax_at(logits, d);
                    (q, d, pd)
                }
            };
            if pd < p_min {
                return None;
            }
            sampler.draft_commit(d);
            p.dists.push(q);
            p.probs.push(pd);
            p.conf.push(conf.unwrap_or(f32::NAN));
            Some(d)
        });
        p
    }

    /// The final logits of each of `k` slots (`[k, vocab]`) with the chain following the
    /// argmax, and those greedy drafts (for checks against a reference).
    pub fn draft_logits<M: Target + ?Sized>(&self, target: &M, sess: &mut DsparkSession, anchor: u32, k: usize) -> (Vec<f32>, Vec<u32>) {
        let (out, drafts, _) = self.draft_logits_conf(target, sess, anchor, k);
        (out, drafts)
    }

    /// [`Self::draft_logits`] with each slot's confidence (the confidence head's estimate that
    /// the draft is accepted; empty without that head).
    pub fn draft_logits_conf<M: Target + ?Sized>(
        &self,
        target: &M,
        sess: &mut DsparkSession,
        anchor: u32,
        k: usize,
    ) -> (Vec<f32>, Vec<u32>, Vec<f32>) {
        let mut out = Vec::new();
        let mut confs = Vec::new();
        let drafts = self.slots(target, sess, anchor, k, false, &mut |_, logits, conf, _| {
            out.extend_from_slice(logits);
            confs.extend(conf);
            Some(crate::sampler::argmax(logits))
        });
        (out, drafts, confs)
    }

    /// One draft pass: the whole block, the (soft-capped) logits of the first `k` draft slots,
    /// and the Markov chain, `choose(slot, logits, confidence)` picking each slot's token (the
    /// next slot's "previous token"; None ends the block). Returns the chosen tokens.
    ///
    /// With `greedy` (`choose` takes the argmax) and the block on the GPU plans, a vanilla
    /// Markov head runs its whole chain in one submission ([`Dspark::markov_device`]): its
    /// drafts are the device's argmax ones, and a slot where `choose` picks another token ends
    /// the block after it.
    #[allow(clippy::too_many_arguments)]
    fn slots<M: Target + ?Sized>(
        &self,
        target: &M,
        sess: &mut DsparkSession,
        anchor: u32,
        k: usize,
        greedy: bool,
        choose: &mut ChooseSlot,
    ) -> Vec<u32> {
        let _timer = crate::prof::start(crate::prof::Cat::Other);
        let c = &self.cfg;
        let k = k.clamp(1, c.max_draft());
        if let Some(d) = &self.ink {
            return self.ink_slots(d, target, sess, anchor, k, choose);
        }
        let first = usize::from(!c.sample_from_anchor);
        // The trained block runs whole (its rows attend to each other), except on the MLA
        // backbone (Mistral Large 4), which runs the anchor and the `k` slots.
        let h = c.hidden;
        let nb = if matches!(c.backbone, Backbone::Mla { .. }) {
            k + first
        } else {
            c.block_rows()
        };
        let mut stash = BridgeState::default();
        let mut chained = None;
        let (hid, mut logits) = match self.gpu_block(target, sess, anchor, first, k) {
            Some((hid, mut l)) => {
                let v = target.vocab_size();
                if l.len() > k * v {
                    l.drain(..first * v);
                    l.truncate(k * v);
                }
                if greedy {
                    chained = self.markov_device(v, anchor, &mut l, k);
                }
                (hid, l)
            }
            None => {
                let hid = self.block(target, sess, anchor, nb, Some(&mut stash));
                let rows = &hid[first * h..(first + k) * h];
                let mut logits = match &self.head {
                    Some(hd) => {
                        let v = target.vocab_size();
                        let mut y = vec![0f32; k * v];
                        self.lin(&mut [(hd, v, &mut y[..])], h, rows, k);
                        y
                    }
                    None => match self.device().then(|| target.head_raw_device(rows, k)).flatten() {
                        Some(y) => y,
                        None => target.head_raw(rows, k),
                    },
                };
                // The cap applies to the backbone's logits, not to the Markov bias.
                if let Some(cap) = c.softcap {
                    for_chunks(&mut logits, 8192, true, |_, ch| {
                        for v in ch.iter_mut() {
                            *v = (*v / cap).tanh() * cap;
                        }
                    });
                }
                (hid, logits)
            }
        };
        let rows = &hid[first * h..(first + k) * h];
        let v = logits.len() / k;
        let mut out = Vec::with_capacity(k);
        let mut prev = anchor;
        let mut state = self.markov.as_ref().map(|m| vec![0f32; m.rank]);
        // DFlash-2: every slot's candidates and projected row at once (they do not depend on
        // the tokens chosen before it).
        let sel = self.selector.as_ref().map(|s| self.select_rows(s, rows, &logits, k));
        let mut cands: Vec<u32> = Vec::new();
        for i in 0..k {
            let li = &mut logits[i * v..(i + 1) * v];
            let hid_i = &rows[i * h..(i + 1) * h];
            if let Some(b) = &self.bridge {
                self.refine(target, b, &stash, first + i, prev, li);
            }
            if let (Some(s), Some((top, hp))) = (&self.selector, &sel) {
                let r = hp.len() / k;
                cands = self.select(s, &top[i], &hp[i * r..(i + 1) * r], prev, li);
            }
            let mut w1 = Vec::new();
            if let Some(m) = &self.markov {
                let r = m.rank;
                w1 = vec![0f32; r];
                m.w1.row(prev as usize, &mut w1);
            }
            if let Some(m) = self.markov.as_ref().filter(|_| chained.is_none()) {
                let r = m.rank;
                // Vanilla head: the previous token's embedding; rnn head: gated state update,
                // `state = gate * state + (1 - gate) * cand`, output tanh(third chunk).
                let feat = match (&m.joint, state.as_mut()) {
                    (Some((jp, b)), Some(st)) => {
                        let mut inp = Vec::with_capacity(2 * r + h);
                        inp.extend_from_slice(st);
                        inp.extend_from_slice(&w1);
                        inp.extend_from_slice(hid_i);
                        let mut j = vec![0f32; 3 * r];
                        // Small (11 MB on Mistral Large 4's draft): not worth a submission.
                        linear(jp, 3 * r, 2 * r + h, &inp, 1, &mut j);
                        add_inplace(&mut j, b);
                        for e in 0..r {
                            let gate = 1.0 / (1.0 + (-j[e]).exp());
                            let cand = j[r + e].tanh();
                            st[e] = cand + gate * (st[e] - cand);
                        }
                        j[2 * r..].iter().map(|v| v.tanh()).collect()
                    }
                    _ => w1.clone(),
                };
                let mut bias = vec![0f32; v];
                self.lin(&mut [(&m.w2, v, &mut bias[..])], r, &feat, 1);
                add_inplace(li, &bias);
            }
            // Confidence: sigmoid(w . [hidden, markov_w1[prev]] + b), the hidden state before
            // the final norm for DeepSeek V4 / V4.1 stages.
            let conf = self.conf.as_ref().map(|cf| {
                let hid_c = match stash.pre_norm.get((first + i) * h..(first + i + 1) * h) {
                    Some(raw) => raw,
                    None => hid_i,
                };
                let mut z = cf.b + dot(&cf.w[..h], hid_c);
                if cf.w.len() > h {
                    z += dot(&cf.w[h..], &w1);
                }
                1.0 / (1.0 + (-z).exp())
            });
            let Some(t) = choose(i, li, conf, sel.as_ref().map(|_| &cands[..])) else {
                break;
            };
            prev = t;
            out.push(t);
            // The next slot's bias came from the device's choice.
            if chained.as_ref().is_some_and(|d: &Vec<u32>| d[i] != t) {
                break;
            }
        }
        out
    }

    /// The greedy chain of a vanilla Markov head on the device ([`crate::gpu::MarkovJob`]):
    /// `logits` (`[k, vocab]`, the block's) get each slot's bias, and the slots' argmax tokens
    /// come back; None (nothing changed) when the device does not run it. The first call makes a
    /// bf16 copy of `markov_w1` for the device (Qwen3-8B's draft: 78 MB).
    fn markov_device(&self, vocab: usize, first: u32, logits: &mut [f32], k: usize) -> Option<Vec<u32>> {
        let m = self.markov.as_ref()?;
        let be = crate::gpu::active()?;
        let w2_dev = Self::dev(&m.w2, vocab, m.rank)?;
        let mut st = self.markov_table(vocab)?;
        let MarkovDev::Ready(w1, w1_dev) = &*st else { return None };
        let mut tokens = vec![0u32; k];
        let ok = be.markov_greedy(&mut crate::gpu::MarkovJob {
            w1,
            w1_dev,
            w2: m.w2.as_ref(),
            w2_dev,
            rank: m.rank,
            vocab,
            first,
            logits,
            tokens: &mut tokens,
        });
        if !ok {
            *st = MarkovDev::Off;
            return None;
        }
        Some(tokens)
    }

    /// The device copy of a vanilla Markov head's `markov_w1` ([`Dspark::markov_device`]), made
    /// on the first call (in parallel: 152k rows of 256 in about 20 ms); None without a head or
    /// an accelerator.
    fn markov_table(&self, vocab: usize) -> Option<std::sync::MutexGuard<'_, MarkovDev>> {
        // `OXINFER_DSPARK_MARKOV_HOST`: the chain on the host, one submission per slot.
        static HOST: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *HOST.get_or_init(|| std::env::var_os("OXINFER_DSPARK_MARKOV_HOST").is_some()) {
            return None;
        }
        let m = self.markov.as_ref().filter(|m| m.joint.is_none() && self.bridge.is_none())?;
        let be = crate::gpu::active().filter(|b| b.has_markov_greedy())?;
        let mut st = m.dev.lock().unwrap_or_else(|p| p.into_inner());
        if matches!(*st, MarkovDev::Untried) {
            let r = m.rank;
            let mut w1 = vec![0u16; vocab * r];
            let p = SendPtr16(w1.as_mut_ptr());
            crate::pool::run(vocab.div_ceil(1024), &|c| {
                let mut row = vec![0f32; r];
                for i in c * 1024..((c + 1) * 1024).min(vocab) {
                    m.w1.row(i, &mut row);
                    for (j, &x) in row.iter().enumerate() {
                        let b = x.to_bits();
                        // SAFETY: each job writes its own rows.
                        unsafe { *p.get().add(i * r + j) = ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16 };
                    }
                }
            });
            *st = match be.upload(&crate::gpu::WeightRef::Bf16(&w1), vocab, r) {
                Some(d) => MarkovDev::Ready(w1, d),
                None => MarkovDev::Off,
            };
        }
        Some(st)
    }
}

impl Dspark<'_> {
    /// [`Dspark::slots`] for Inkling-2's drafter (`crate::inkling_draft`): the whole block, the
    /// target's LM head over its draft rows, then the head slot by slot.
    fn ink_slots<M: Target + ?Sized>(
        &self,
        d: &crate::inkling_draft::InkDraft,
        target: &M,
        sess: &mut DsparkSession,
        anchor: u32,
        k: usize,
        choose: &mut ChooseSlot,
    ) -> Vec<u32> {
        let h = self.cfg.hidden;
        let pos = sess.len;
        // The head's context: the features of the position before the anchor.
        let context = match pos.checked_sub(1).filter(|&p| p >= sess.rnn_start && sess.rnn_w > 0) {
            Some(p) => sess.rnn[(p - sess.rnn_start) * h..(p - sess.rnn_start + 1) * h].to_vec(),
            None => vec![0f32; h],
        };
        // The whole pass on the accelerator (greedy chain; a choice other than the slot's first
        // maximum ends the block there).
        if let Some(dv) = d.device_for(target).filter(|dv| Self::ink_sync(*dv, sess)) {
            let x0 = d.block_input(target, anchor);
            if let Some((mut lg, toks)) = dv.draft(&mut sess.ink_dev, &x0, &context, pos, anchor, k) {
                let v = lg.len() / k;
                let mut out = Vec::with_capacity(k);
                for (i, &want) in toks.iter().enumerate() {
                    let Some(t) = choose(i, &mut lg[i * v..(i + 1) * v], None, None) else {
                        break;
                    };
                    out.push(t);
                    if t != want {
                        break;
                    }
                }
                return out;
            }
        }
        let s: &DsparkSession = sess;
        let ctx = |li: usize, lo: usize| s.range(li, lo.max(s.start), pos);
        let hid = d.block(target, anchor, pos, &ctx);
        let rows = &hid[h..(1 + k) * h];
        let mut logits = match self.device().then(|| target.head_raw_device(rows, k)).flatten() {
            Some(y) => y,
            None => target.head_raw(rows, k),
        };
        let v = logits.len() / k;
        let mut state = vec![0f32; d.rank()];
        let mut prev = anchor;
        let mut out = Vec::with_capacity(k);
        for i in 0..k {
            let li = &mut logits[i * v..(i + 1) * v];
            d.slot(target, prev, &mut state, &rows[i * h..(i + 1) * h], &context, li);
            let Some(t) = choose(i, li, None, None) else { break };
            prev = t;
            out.push(t);
        }
        out
    }

    /// Brings the device copy of Inkling-2's drafter cache up to the host's positions; false
    /// when the device cannot.
    fn ink_sync(dv: &dyn crate::inkling_draft::InkDraftDevice, sess: &mut DsparkSession) -> bool {
        let (from, to) = (sess.ink_sync.max(sess.start), sess.len);
        if from < to {
            let mut slot = std::mem::take(&mut sess.ink_dev);
            let rows: Vec<(&[f32], &[f32])> = (0..sess.a.len()).map(|li| sess.range(li, from, to)).collect();
            let ok = dv.upload(&mut slot, from, to, &rows);
            sess.ink_dev = slot;
            if !ok {
                return false;
            }
        }
        sess.ink_sync = to;
        true
    }
}

/// The GPU side of a GQA draft: the context and block passes as multi-token decode plans
/// (`crate::gpu::decode`), so a round runs the draft and the verification without CPU matmuls.
impl Dspark<'_> {
    /// Compiles the GPU plans for a target whose LM head is `head` (the draft's own if it has
    /// one), once; later calls do nothing. Without a GPU decode backend, or for the MLA backbone,
    /// the draft runs on the CPU.
    ///
    /// With `fast`, the plans on the fast batched kernels are compiled too (sessions with
    /// [`DsparkSession::fast`] use them; the drafts change in rounding only, the output not at
    /// all since the target verifies them).
    pub fn init_gpu(&self, head: Option<&Lin>, vocab: usize, fast: bool) {
        let build = |fast: bool| {
            if !crate::gpu::decode_enabled() || std::env::var_os("OXINFER_DSPARK_CPU").is_some() {
                return None;
            }
            let Backbone::Gqa(g) = &self.cfg.backbone else { return None };
            // (DFlash-2's convolutions are the block plan's [`crate::gpu::decode::Op::BlockConv`],
            // its selector the host's, over the block's logits.)
            if self.ink.is_some() {
                return None;
            }
            let be = crate::gpu::active()?;
            let head = self.head.as_ref().or(head)?;
            let rows = self.cfg.block_rows();
            let plan = |gr: &crate::gpu::decode::Graph, t: usize| {
                if fast {
                    be.decode_plan_multi_fast(gr, t)
                } else {
                    be.decode_plan_multi(gr, t)
                }
            };
            // (DFlash-2's block of 16 rows: on the backend's fastest kernels for it, which read
            // each weight once for all of them where verification's take 8 rows a sweep,
            // [`crate::gpu::Backend::decode_plan_multi_draft`]; measured on CUDA for Muse
            // Glimmer's drafters only.)
            let block = match self.cfg.dflash2 {
                Some(_) if fast => be.decode_plan_multi_draft(&self.block_graph(g, head, vocab)?, rows),
                _ => plan(&self.block_graph(g, head, vocab)?, rows),
            }?;
            let ctx = plan(&self.ctx_graph(g)?, 16)?;
            let head = match self.cfg.dflash2 {
                Some(_) => self.head_graph(head, vocab).and_then(|gr| plan(&gr, rows)),
                None => None,
            };
            Some(GpuDraft {
                ctx: std::sync::Arc::from(ctx),
                block: std::sync::Arc::from(block),
                head: head.map(std::sync::Arc::from),
            })
        };
        // (A build that found the device full is tried again by the next decoder made, a
        // while later: a session is shaped for the plans or for the host when it is made, so
        // the sessions of before stay on the host.)
        self.gpu.get(|| build(false));
        if fast && self.gpu_built() {
            self.gpu_fast.get(|| build(true));
        }
        // The Markov chain's device table, and a first pass of the plans the sessions use, now
        // rather than in the first round.
        if self.gpu_built() {
            drop(self.markov_table(vocab));
            self.warm_gpu(vocab, fast);
        }
    }

    /// Runs the GPU plans of sessions with [`DsparkSession::fast`] = `fast` once, on a throwaway
    /// session and zeros: a plan's first pass over the draft's weights costs about 20 ms more
    /// than the next ones on an M5 Max (as the target's first decode step does), which the first
    /// draft round would pay otherwise.
    fn warm_gpu(&self, vocab: usize, fast: bool) {
        let Some(gp) = self.gpu_plans(fast) else { return };
        let mut s = self.new_session();
        s.fast = fast;
        let nf = self.cfg.target_layers.len() * self.target_hidden;
        if self.gpu_inject(&mut s, &vec![0f32; nf], 1) != 1 || self.bridge.is_some() {
            return;
        }
        let (nb, h) = (self.cfg.block_rows(), self.cfg.hidden);
        let x = vec![0f32; nb * h];
        let cs = self.rope_rows(s.len, nb);
        let mut hidden = vec![0f32; nb * h];
        let mut logits = vec![0f32; nb * vocab];
        let mut kv: Vec<&mut LayerCache> = s.kv.iter_mut().collect();
        let ok = gp.block.step(
            &mut s.gpu_block,
            crate::gpu::decode::Step {
                pos: s.len,
                t: nb,
                rope_cs: &cs,
                x: &x,
                x2: &[],
                kv: &mut kv,
                states: &mut [],
                hidden: &mut hidden,
                logits: Some(&mut logits),
                params: None,
                capture: None,
                scratch: true,
                states_kept: false,
            },
        );
        if ok {
            let k = self.cfg.max_draft();
            self.markov_device(vocab, 0, &mut logits[..k * vocab], k);
        }
        // (And the head's plan, at the most slots a pass drafts.)
        if let (true, Some(hp)) = (ok, &gp.head) {
            let k = self.cfg.max_draft().min(nb);
            let mut out = vec![0f32; k * h];
            hp.step(
                &mut s.gpu_head,
                crate::gpu::decode::Step {
                    pos: 0,
                    t: k,
                    rope_cs: &[],
                    x: &hidden[..k * h],
                    x2: &[],
                    kv: &mut [],
                    states: &mut [],
                    hidden: &mut out,
                    logits: Some(&mut logits[..k * vocab]),
                    params: None,
                    capture: None,
                    scratch: true,
                    states_kept: false,
                },
            );
        }
    }

    /// The GPU plans a session runs on (the fast ones when it asks for them and they exist).
    fn gpu_plans(&self, fast: bool) -> Option<&GpuDraft> {
        // (Not where this thread's passes are the CPU's, nor on a device that failed its
        // check: the plans were built before either was known.)
        if crate::gpu::withheld() {
            return None;
        }
        if fast && let Some(Some(g)) = self.gpu_fast.peek() {
            return Some(g);
        }
        self.gpu.peek().flatten()
    }

    /// Whether the GPU plans are built ([`Self::init_gpu`]): the draft passes of sessions made
    /// since run on them.
    pub fn gpu_built(&self) -> bool {
        self.gpu.peek().flatten().is_some()
    }

    /// Whether the draft's plans have room on the device
    /// ([`crate::gpu::decode::PlanRoom`]): the block and context plans, and the prompt's.
    pub(crate) fn plan_rooms(&self) -> [std::sync::Arc<crate::gpu::decode::PlanRoom>; 3] {
        [self.gpu.room(), self.gpu_fast.room(), self.gpu_ctx_pf.room()]
    }

    /// The device weight of a matrix (None: the plan cannot use it).
    fn dev<'s>(l: &'s Lin, n_out: usize, n_in: usize) -> Option<&'s crate::gpu::DeviceWeight> {
        if l.has_lora() || l.is_transient() {
            return None;
        }
        l.device_weight(n_out, n_in)
    }

    /// Cos / sin rows of the draft's RoPE for `t` positions from `pos`, one token after the
    /// other (as `gpu::decode::Step::rope_cs`).
    fn rope_rows(&self, pos: usize, t: usize) -> Vec<f32> {
        let positions: Vec<usize> = (pos..pos + t).collect();
        let (cos, sin) = self.rope(&positions);
        let half = self.dense().inv_freq.len();
        let mut cs = Vec::with_capacity(2 * t * half);
        for j in 0..t {
            cs.extend_from_slice(&cos[j * half..(j + 1) * half]);
            cs.extend_from_slice(&sin[j * half..(j + 1) * half]);
        }
        cs
    }

    /// The context pass: features to every layer's keys and values at the step's positions.
    fn ctx_graph<'s>(&'s self, g: &GqaConfig) -> Option<crate::gpu::decode::Graph<'s>> {
        use crate::gpu::decode::{Graph, LinMode, Op};
        let c = &self.cfg;
        let (h, hd, nkv) = (c.hidden, g.head_dim, g.n_kv);
        let n_feat = c.target_layers.len() * self.target_hidden;
        let mut gr = Graph::new();
        let x = gr.buf(n_feat);
        let fx = gr.buf(h);
        let hn = gr.buf(h);
        let kv = gr.buf(2 * nkv * hd);
        let qo = gr.buf(1);
        gr.input = x;
        gr.n_input = n_feat;
        gr.hidden = hn;
        gr.n_hidden = h;
        gr.rope_halves = vec![g.rope_dims / 2];
        let lin = |l: &'s Lin, n_out: usize, n_in: usize, x, y| -> Option<Op<'s>> {
            Some(Op::Linear {
                w: l.as_ref(),
                dev: Self::dev(l, n_out, n_in)?,
                w2: None,
                n_out,
                n_in,
                x,
                y,
                mode: LinMode::Store,
            })
        };
        gr.ops.push(lin(&self.dense().fc, h, n_feat, x, fx)?);
        gr.ops.push(Op::norm(fx, hn, &self.dense().enc_norm, h, c.eps));
        for (li, l) in self.dense().layers.iter().enumerate() {
            let Attn::Gqa(a) = &l.attn else { return None };
            gr.kv.push((nkv, hd));
            gr.ops.push(lin(&a.k, nkv * hd, h, hn, kv)?);
            if let Some(v) = &a.v {
                gr.ops.push(lin(v, nkv * hd, h, hn, kv.at(nkv * hd))?);
            }
            gr.ops.push(Op::QkRope {
                qkv: kv,
                q_out: qo,
                kv: li,
                nh: 0,
                nkv,
                hd,
                half_rot: g.rope_dims / 2,
                q_stride: hd,
                k_off: 0,
                v_off: nkv * hd,
                interleaved: false,
                q_norm: None,
                k_norm: Some(&a.k_norm),
                eps: c.eps,
                rope: 0,
                v_norm: g.v_norm,
                v_from_k: a.v.is_none(),
            });
        }
        gr.head_from = gr.ops.len();
        Some(gr)
    }

    /// The block pass: the block's embeddings to the logits of every row (soft-capped, before
    /// the Markov bias).
    fn block_graph<'s>(&'s self, g: &GqaConfig, head: &'s Lin, vocab: usize) -> Option<crate::gpu::decode::Graph<'s>> {
        if g.oai {
            return None;
        }
        use crate::gpu::decode::{Ew, Graph, LinMode, Op, pairable};
        use std::borrow::Cow;
        let c = &self.cfg;
        let (h, nh, hd, nkv) = (c.hidden, c.n_heads, g.head_dim, g.n_kv);
        let mut gr = Graph::new();
        let x = gr.buf(h);
        let hn = gr.buf(h);
        let qkv = gr.buf((nh + 2 * nkv) * hd);
        let qo = gr.buf(nh * hd);
        let att = gr.buf(nh * hd);
        let ob = gr.buf(h);
        let act = gr.buf(c.inter);
        let act2 = gr.buf(c.inter);
        let hidden = gr.buf(h);
        let logits = gr.buf(vocab);
        // DFlash-2: a layer's coefficients of its convolutions, a sublayer's input and output
        // after them ([`Op::BlockConv`]).
        let conv = c.dflash2.map(|d| {
            let per = d.taps * (h / d.group);
            (d, per, gr.buf(2 * per), gr.buf(h), gr.buf(h))
        });
        gr.input = x;
        gr.hidden = hidden;
        gr.n_hidden = h;
        gr.rope_halves = vec![g.rope_dims / 2];
        let lin = |l: &'s Lin, n_out: usize, n_in: usize, x, y, mode| -> Option<Op<'s>> {
            Some(Op::Linear {
                w: l.as_ref(),
                dev: Self::dev(l, n_out, n_in)?,
                w2: None,
                n_out,
                n_in,
                x,
                y,
                mode,
            })
        };
        // `x += y`, as the host's `add_inplace`.
        let add = |x, y| Op::Ew {
            kind: Ew::Combine { sa: 1.0, sb: 1.0, s: 1.0 },
            a: x,
            b: Some(y),
            out: x,
            n: h,
        };
        for (li, l) in self.dense().layers.iter().enumerate() {
            let Attn::Gqa(a) = &l.attn else { return None };
            if !g.sandwich && a.scalar != 1.0 {
                return None;
            }
            if c.dflash2.is_some() && l.conv.is_none() {
                return None;
            }
            gr.kv.push((nkv, hd));
            gr.ops.push(Op::norm(x, hn, &a.attn_norm, h, c.eps));
            // (DFlash-2: the convolution before the sublayer, its coefficients from the normed
            // input; the one after it reads the rest of them.)
            let conv_in = |gr: &mut Graph<'s>, cv: &'s Conv, src| -> Option<_> {
                let (d, per, kc, xin, _) = conv?;
                gr.ops.push(lin(&cv.proj, 2 * per, h, src, kc, LinMode::Store)?);
                gr.ops.push(Op::BlockConv {
                    x: src,
                    k: kc,
                    out: xin,
                    base: &cv.base[..d.taps * h],
                    n: h,
                    taps: d.taps,
                    group: d.group,
                });
                Some(xin)
            };
            let conv_out = |gr: &mut Graph<'s>, cv: &'s Conv, src| -> Option<_> {
                let (d, per, kc, _, xout) = conv?;
                gr.ops.push(Op::BlockConv {
                    x: src,
                    k: kc.at(per),
                    out: xout,
                    base: &cv.base[d.taps * h..],
                    n: h,
                    taps: d.taps,
                    group: d.group,
                });
                Some(xout)
            };
            let ain = match &l.conv {
                Some((cv, _)) => conv_in(&mut gr, cv, hn)?,
                None => hn,
            };
            gr.ops.push(lin(&a.q, nh * hd, h, ain, qkv, LinMode::Store)?);
            gr.ops.push(lin(&a.k, nkv * hd, h, ain, qkv.at(nh * hd), LinMode::Store)?);
            if let Some(v) = &a.v {
                gr.ops.push(lin(v, nkv * hd, h, ain, qkv.at((nh + nkv) * hd), LinMode::Store)?);
            }
            gr.ops.push(Op::QkRope {
                qkv,
                q_out: qo,
                kv: li,
                nh,
                nkv,
                hd,
                half_rot: g.rope_dims / 2,
                q_stride: hd,
                k_off: nh * hd,
                v_off: (nh + nkv) * hd,
                interleaved: false,
                q_norm: Some(&a.q_norm),
                k_norm: Some(&a.k_norm),
                eps: c.eps,
                rope: 0,
                v_norm: g.v_norm,
                v_from_k: a.v.is_none(),
            });
            gr.ops.push(Op::Attend {
                q: qo,
                out: att,
                kv: li,
                nh,
                nkv,
                hd,
                scale: g.attn_scale,
                window: None,
                gate: None,
                block: Some((c.causal[li], c.windows[li], c.dflash2.is_some())),
            });
            match (&a.post_attn, &l.conv) {
                (Some(w), cv) => {
                    gr.ops.push(lin(&a.o, h, nh * hd, att, ob, LinMode::Store)?);
                    let y = match cv {
                        Some((cv, _)) => conv_out(&mut gr, cv, ob)?,
                        None => ob,
                    };
                    gr.ops.push(Op::AddNorm {
                        y,
                        x,
                        wy: Cow::Borrowed(w),
                        scale: 1.0,
                        next: Some((hn, &l.ffn_norm[..])),
                        n: h,
                        eps: c.eps,
                    });
                }
                (None, Some((cv, _))) => {
                    gr.ops.push(lin(&a.o, h, nh * hd, att, ob, LinMode::Store)?);
                    let y = conv_out(&mut gr, cv, ob)?;
                    gr.ops.push(add(x, y));
                    gr.ops.push(Op::norm(x, hn, &l.ffn_norm, h, c.eps));
                }
                (None, None) => {
                    gr.ops.push(lin(&a.o, h, nh * hd, att, x, LinMode::Add)?);
                    gr.ops.push(Op::norm(x, hn, &l.ffn_norm, h, c.eps));
                }
            }
            let fin = match &l.conv {
                Some((_, cv)) => conv_in(&mut gr, cv, hn)?,
                None => hn,
            };
            let (gw, uw) = (l.gate.as_ref(), l.up.as_ref());
            if pairable(&gw, &uw) {
                gr.ops.push(Op::Linear {
                    w: gw,
                    dev: Self::dev(&l.gate, c.inter, h)?,
                    w2: Some((uw, Self::dev(&l.up, c.inter, h)?)),
                    n_out: c.inter,
                    n_in: h,
                    x: fin,
                    y: act,
                    mode: if g.gelu { LinMode::GeluPair } else { LinMode::SiluPair },
                });
            } else {
                gr.ops.push(lin(&l.gate, c.inter, h, fin, act2, LinMode::Store)?);
                gr.ops.push(lin(&l.up, c.inter, h, fin, act, LinMode::Store)?);
                gr.ops.push(Op::Glu {
                    g: act2,
                    u: act,
                    out: act,
                    n: c.inter,
                    gelu: g.gelu,
                });
            }
            match (&a.post_ffn, &l.conv) {
                (Some(w), cv) => {
                    gr.ops.push(lin(&l.down, h, c.inter, act, ob, LinMode::Store)?);
                    let y = match cv {
                        Some((_, cv)) => conv_out(&mut gr, cv, ob)?,
                        None => ob,
                    };
                    gr.ops.push(Op::AddNorm {
                        y,
                        x,
                        wy: Cow::Borrowed(w),
                        scale: a.scalar,
                        next: None,
                        n: h,
                        eps: c.eps,
                    });
                }
                (None, Some((_, cv))) => {
                    gr.ops.push(lin(&l.down, h, c.inter, act, ob, LinMode::Store)?);
                    let y = conv_out(&mut gr, cv, ob)?;
                    gr.ops.push(add(x, y));
                }
                (None, None) => gr.ops.push(lin(&l.down, h, c.inter, act, x, LinMode::Add)?),
            }
        }
        gr.ops.push(Op::norm(x, hidden, &self.dense().out_norm, h, c.eps));
        gr.head_from = gr.ops.len();
        gr.ops.push(lin(head, vocab, h, hidden, logits, LinMode::Store)?);
        if let Some(cap) = c.softcap {
            gr.ops.push(Op::Ew {
                kind: Ew::Softcap(cap),
                a: logits,
                b: None,
                out: logits,
                n: vocab,
            });
        }
        gr.logits = Some((logits, vocab));
        Some(gr)
    }

    /// The draft's head alone, on the final-normed rows (`[t, H]`) it gets: the logits of the
    /// slots a DFlash-2 pass drafts, where the block's would be all of its 16 rows' (the head
    /// is the target's, as wide as its vocabulary: on Metal's NVFP4 kernels its rows cost
    /// nearly one each).
    fn head_graph<'s>(&'s self, head: &'s Lin, vocab: usize) -> Option<crate::gpu::decode::Graph<'s>> {
        use crate::gpu::decode::{Ew, Graph, LinMode, Op};
        let h = self.cfg.hidden;
        let mut gr = Graph::new();
        let x = gr.buf(h);
        let logits = gr.buf(vocab);
        gr.input = x;
        gr.hidden = x;
        gr.n_hidden = h;
        gr.head_from = 0;
        gr.ops.push(Op::Linear {
            w: head.as_ref(),
            dev: Self::dev(head, vocab, h)?,
            w2: None,
            n_out: vocab,
            n_in: h,
            x,
            y: logits,
            mode: LinMode::Store,
        });
        if let Some(cap) = self.cfg.softcap {
            gr.ops.push(Op::Ew {
                kind: Ew::Softcap(cap),
                a: logits,
                b: None,
                out: logits,
                n: vocab,
            });
        }
        gr.logits = Some((logits, vocab));
        Some(gr)
    }

    /// The context pass on the GPU, when the plans exist: the positions done (from the first;
    /// the rest is left to the host). Up to 16 positions run on the context plan, more (a
    /// prompt's) on its prefill version, a chunk at a time.
    fn gpu_inject(&self, sess: &mut DsparkSession, feats: &[f32], t: usize) -> usize {
        let Some(gp) = self.gpu_plans(sess.fast) else { return 0 };
        if sess.kv.len() != self.dense().layers.len() {
            return 0;
        }
        let pf = (t > gp.ctx.tokens()).then(|| self.gpu_ctx_pf()).flatten();
        let plan = pf.as_ref().unwrap_or(&gp.ctx);
        let (h, n) = (self.cfg.hidden, plan.tokens());
        let nf = feats.len() / t;
        let mut hidden = vec![0f32; n.min(t) * h];
        let mut c = 0;
        while c < t {
            let m = n.min(t - c);
            let cs = self.rope_rows(sess.len, m);
            let mut kv: Vec<&mut LayerCache> = sess.kv.iter_mut().collect();
            let ok = plan.step(
                &mut sess.gpu_ctx,
                crate::gpu::decode::Step {
                    pos: sess.len,
                    t: m,
                    rope_cs: &cs,
                    x: &feats[c * nf..(c + m) * nf],
                    x2: &[],
                    kv: &mut kv,
                    states: &mut [],
                    hidden: &mut hidden[..m * h],
                    logits: None,
                    params: None,
                    capture: None,
                    scratch: false,
                    states_kept: false,
                },
            );
            if !ok {
                break;
            }
            sess.len += m;
            c += m;
        }
        c
    }

    /// The prefill version of the context plan ([`Self::gpu_inject`]), built on first use.
    fn gpu_ctx_pf(&self) -> Option<std::sync::Arc<dyn crate::gpu::decode::DecodePlan>> {
        self.gpu_ctx_pf
            .get(|| {
                let Backbone::Gqa(g) = &self.cfg.backbone else { return None };
                let be = crate::gpu::active()?;
                let plan = be.decode_plan_prefill(&self.ctx_graph(g)?, crate::qwen::prefill_plan_tokens())?;
                Some(std::sync::Arc::from(plan))
            })
            .cloned()
    }

    /// The block pass on the GPU: the final-normed rows and their (soft-capped) logits, all
    /// `block_rows` of them; the session is left as it was. None when the plans are missing or
    /// the device failed.
    /// With a head plan ([`GpuDraft::head`]), the logits are those of the `k` slots from `first`
    /// alone; else of every row of the block.
    fn gpu_block<M: Target + ?Sized>(
        &self,
        target: &M,
        sess: &mut DsparkSession,
        anchor: u32,
        first: usize,
        k: usize,
    ) -> Option<(Vec<f32>, Vec<f32>)> {
        // The block plan has no bridge writes (the context plan is the same with or without).
        if self.bridge.is_some() {
            return None;
        }
        let gp = self.gpu_plans(sess.fast)?;
        // (A session made while the plans had no room on the device is the host's.)
        if sess.kv.len() != self.dense().layers.len() {
            return None;
        }
        let _timer = crate::prof::start(crate::prof::Cat::Matmul);
        let nb = self.cfg.block_rows();
        let h = self.cfg.hidden;
        let pos = sess.len;
        let x = self.block_input(target, anchor, nb);
        let cs = self.rope_rows(pos, nb);
        let vocab = target.vocab_size();
        let mut hidden = vec![0f32; nb * h];
        let head = gp.head.as_ref().filter(|_| first + k <= nb);
        let mut logits = vec![0f32; if head.is_some() { k } else { nb } * vocab];
        let mut kv: Vec<&mut LayerCache> = sess.kv.iter_mut().collect();
        let ok = gp.block.step(
            &mut sess.gpu_block,
            crate::gpu::decode::Step {
                pos,
                t: nb,
                rope_cs: &cs,
                x: &x,
                x2: &[],
                kv: &mut kv,
                states: &mut [],
                hidden: &mut hidden,
                logits: if head.is_some() { None } else { Some(&mut logits) },
                params: None,
                capture: None,
                scratch: true,
                states_kept: false,
            },
        );
        if !ok {
            return None;
        }
        if let Some(hp) = head {
            let rows = &hidden[first * h..(first + k) * h];
            let mut out = vec![0f32; k * h];
            let ok = hp.step(
                &mut sess.gpu_head,
                crate::gpu::decode::Step {
                    pos: 0,
                    t: k,
                    rope_cs: &[],
                    x: rows,
                    x2: &[],
                    kv: &mut [],
                    states: &mut [],
                    hidden: &mut out,
                    logits: Some(&mut logits),
                    params: None,
                    capture: None,
                    scratch: true,
                    states_kept: false,
                },
            );
            if !ok {
                return None;
            }
        }
        Some((hidden, logits))
    }
}

/// Picks a slot's token from `(slot, logits, confidence)`; None ends the block.
/// The slot's candidates, when its logits are minus infinity but for them (DFlash-2's selector):
/// their ids in increasing order.
type ChooseSlot<'c> = dyn FnMut(usize, &[f32], Option<f32>, Option<&[u32]>) -> Option<u32> + 'c;

/// The drafts of one pass.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct Proposal {
    pub tokens: Vec<u32>,
    /// The distribution each draft was drawn from (the sampler's temperature / top-k / top-p
    /// over the draft logits; one token with probability 1 when greedy).
    pub dists: Vec<Dist>,
    /// Each draft's probability under the draft's own softmax (temperature 1).
    pub probs: Vec<f32>,
    /// Each draft's confidence-head estimate (NaN without one).
    pub conf: Vec<f32>,
}

/// DSpark decoding settings.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct DsparkOptions {
    /// Draft tokens per round (at most the draft's block, [`DsparkConfig::max_draft`]; the
    /// default is the whole block).
    pub draft_tokens: usize,
    /// Tokens that end generation: nothing after one is committed within a round.
    pub stop: Vec<u32>,
    /// Choose each round between a draft pass and a plain step by their recently measured tokens
    /// per second, and verify the part of each block with the most expected tokens per second,
    /// from the measured cost of verifying each length and each draft's calibrated chance of
    /// being accepted ([`Adaptive`]); where the draft is rarely right, decoding stays near plain
    /// speed.
    pub cost_aware: bool,
    /// Cut each block before the first draft the draft model itself gives less than this
    /// probability (llama.cpp's `--spec-draft-p-min`; 0 = off): an unlikely draft costs a
    /// verification row, and its routed experts when they stream from storage.
    pub p_min: f32,
    /// Where the draft runs its matmuls ([`Dspark::set_device`]): the accelerator
    /// (`Some(true)`), the CPU (`Some(false)`), or by default [`DEVICE_BY_DEFAULT`] when an
    /// accelerator is active (None). A GQA draft with GPU decode plans ([`Dspark::init_gpu`])
    /// runs whole passes there instead, unless this is `Some(false)`.
    pub device: Option<bool>,
    /// Cut each block before the first draft whose confidence-head estimate of being accepted is
    /// below this (DeepSpec's `confidence_threshold`; 0 = off, and ignored by drafts without
    /// the head).
    pub conf_min: f32,
    /// "Fast verification": verify (and draft) on the GPU with batched matrix kernels that read
    /// the weights once for all the tokens but sum in another order than one-token decoding, so
    /// a token's logits differ from plain decoding's in rounding (greedy output can then drift
    /// from plain greedy output at near-ties; sampling stays a correct sample of the model up to
    /// that rounding). On by default; off, verification reproduces one-token decoding bit for
    /// bit. Only GPU decode plans have fast kernels (Metal); elsewhere this changes nothing.
    pub fast_verify: bool,
    /// Run the draft's GPU passes on the fast batched kernels also when verification is exact
    /// (`fast_verify` off): the drafts change in rounding only and the output not at all, since
    /// the target verifies them, and a draft pass of a whole block costs much less (Qwen3-8B's
    /// Q4_K_M draft: 9.6 -> 6.8 ms on an M5 Max). Default true; false drafts on the exact
    /// kernels too (draft checks against a reference).
    pub fast_draft: bool,
}

impl Default for DsparkOptions {
    fn default() -> Self {
        Self {
            draft_tokens: usize::MAX,
            stop: Vec::new(),
            cost_aware: true,
            p_min: 0.0,
            device: None,
            conf_min: 0.0,
            fast_verify: true,
            fast_draft: true,
        }
    }
}

/// Speculative generation with a DSpark draft: the tokens of plain decoding, greedy or sampled
/// (the verification computes the same logits as one-token forwards, and each position's token
/// is the one the sampler draws from them, a draft being accepted when it is that token:
/// [`crate::lookup::accept`]). A seed gives the tokens it gives without the draft, whatever
/// the rounds drafted; with fast verification on a GPU the logits may round differently.
///
/// Usage: `prefill` the prompt, choose the first token from the returned logits and `push` it,
/// then call `step` until a stop token or the length limit; `prefill` again for a later turn.
pub struct DsparkDecoder<'m, M: Target> {
    model: &'m M,
    draft: &'m Dspark<'m>,
    pub sess: M::Sess,
    dsess: DsparkSession,
    pub opts: DsparkOptions,
    /// The committed token the target has not processed yet.
    next: Option<u32>,
    k_cur: usize,
    pub stats: MtpStats,
    adapt: Adaptive,
    /// Features of committed positions not yet in the draft's context (`pending.1` positions):
    /// they join it before the next draft pass, so rounds without a draft cost no context pass
    /// and consecutive ones share one.
    pending: (Vec<f32>, usize),
    /// The passes of a prompt read beside other requests among the pending features
    /// ([`Self::prefill_plain`]: `(first, count)`, positions within `pending`): each joins the
    /// context in one pass, as the prompt read with the draft adds it; the others in passes of
    /// [`Self::FLUSH`].
    pend_whole: Vec<(usize, usize)>,
    /// Prompt lookup ([`crate::lookup`]): when its context holds the target's tokens, a long
    /// context match supplies a round's drafts instead of the draft model when it promises more
    /// tokens per second. The caller keeps its context in step through `prefill` (it appends the
    /// tokens fed); rounds append what they commit.
    pub lookup: Option<crate::lookup::Lookup>,
    /// The draft's side of the target's checkpoints ([`DsparkDecoder::checkpoint`]), lowest
    /// first.
    marks: Vec<DraftMark>,
    /// A lookup draft chosen for the round at a position (by [`Self::step_emit`] before it
    /// leaves the round to [`Self::step`]).
    planned: Option<(usize, LookupPick)>,
    /// Positions the target ran without the draft's features (a plain turn,
    /// [`Self::plain_turn`]; a prompt's last token read as a row, [`Self::prompt_row_plain`]); the
    /// next prefill that computes them runs these tokens again, from where they start.
    stale: Option<Stale>,
}

/// Tokens the target ran that the draft has not seen ([`DsparkDecoder::plain_turn`],
/// [`DsparkDecoder::prompt_row_plain`]): from position `at`, in `parts` of `(length, whole)`. A
/// whole part is a pass of a prompt, which runs again as that one pass (the same lengths, so
/// the same keys and values as the plain read); the others (a plain turn's steps) run again
/// with the next prompt, in its chunks. (Qwen's MTP decoder keeps its own,
/// `crate::qwen_mtp::MtpDecoder`.)
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Stale {
    pub(crate) at: usize,
    pub(crate) tokens: Vec<u32>,
    pub(crate) parts: Vec<(usize, bool)>,
}

impl Stale {
    /// Appends `tokens`, the target's next positions, as a part (`whole`: one pass).
    pub(crate) fn push(stale: &mut Option<Stale>, at: usize, tokens: &[u32], whole: bool) {
        if tokens.is_empty() {
            return;
        }
        let st = stale.get_or_insert_with(|| Stale { at, ..Stale::default() });
        debug_assert_eq!(st.at + st.tokens.len(), at, "stale tokens follow each other");
        st.tokens.extend_from_slice(tokens);
        match st.parts.last_mut() {
            Some((n, false)) if !whole => *n += tokens.len(),
            _ => st.parts.push((tokens.len(), whole)),
        }
    }

    /// Keeps the first `n` tokens.
    pub(crate) fn truncate(&mut self, n: usize) {
        self.tokens.truncate(n);
        let mut left = n;
        self.parts.retain_mut(|(len, _)| {
            let keep = left > 0;
            *len = (*len).min(left);
            left -= *len;
            keep
        });
    }
}

/// A prompt-lookup draft chosen for a round: its tokens and their calibration classes.
pub type LookupPick = (Vec<u32>, Vec<usize>);

/// The draft's state at a checkpoint of the target ([`DsparkDecoder::checkpoint`]): what a later
/// [`DsparkDecoder::cut_to`] cannot get back by cutting the draft's session back. The context
/// cache's entries depend on their own position's features only, so the cache cut back to `dlen`
/// is the cache as it was, but for the rows it dropped since: the oldest of a cache bounded by
/// its windows (kept here from `lo`, the window and [`SLACK`] before `dlen`) and Inkling-2's head
/// rows (those it held, at most `2 * SLACK`). The features of positions not yet in the cache are
/// kept too.
#[derive(Clone)]
struct DraftMark {
    /// The target's position, and the draft cache's length then.
    pos: usize,
    dlen: usize,
    /// Rows `lo..dlen` of each layer (none, `lo == dlen`, for a cache that drops nothing).
    lo: usize,
    a: Vec<Vec<f32>>,
    b: Vec<Vec<f32>>,
    rnn: Vec<f32>,
    rnn_start: usize,
    pending: (Vec<f32>, usize),
    pend_whole: Vec<(usize, usize)>,
}

/// The cost-aware draft length policy ([`DsparkOptions::cost_aware`]), in two steps per round:
///
/// - Whether to draft: a draft pass costs about the same whatever the number of drafts used, so a
///   round either drafts or not. It drafts when draft rounds have recently given more tokens per
///   second than plain steps; otherwise it decodes plainly and drafts again now and then to
///   follow the text, as rarely as keeps the probes' expected loss (a draft round's recent time
///   beyond the plain time of the tokens it gave) within 2% of the plain steps' time
///   ([`crate::spec_cost::probe_due`]).
/// - How many drafts to verify ([`Adaptive::cut`]): with the drafts in hand, the length that
///   gives the most expected tokens per second of the round, from the cost of verifying each
///   length (measured, else estimated from the measured ones through the backend's prior,
///   [`crate::spec_cost::CostPrior`]) and each draft's chance of being accepted, estimated from
///   its probability under the draft model (calibrated online: drafts by probability bin,
///   accepted or not).
/// - How many to draft ([`Adaptive::best_k`]), where a draft pass costs more for more drafts (an
///   Inkling-2 pass runs its head once per draft, the Markov head of a GQA draft once per slot):
///   the length with the most expected tokens per second from each slot's recent acceptance rate
///   (given the slots before it were accepted) and the measured cost of drafting and verifying
///   each length; one round in 8 drafts one more, so the next slot's rate stays measured.
#[derive(Clone, Debug)]
pub struct Adaptive {
    /// Recent cost of a draft pass, and of verifying (and committing) `t` drafts, with the number
    /// of measurements.
    pub draft: (f64, usize),
    pub verify: Vec<(f64, usize)>,
    /// Decayed counts of verified drafts and of those accepted, by the draft model's probability
    /// (tenths).
    pub bins: [(f64, f64); 10],
    /// Recent tokens and seconds per round with a draft pass.
    pub gain: (f64, f64, usize),
    /// Rounds in a row without a draft.
    pub plain_run: usize,
    /// Recent cost of a draft pass by its number of drafts.
    pub draft_k: Vec<(f64, usize)>,
    /// Decayed counts per slot of drafts verified after an accepted one (or first), and of
    /// those accepted.
    pub slots: Vec<(f64, f64)>,
    /// Draft rounds so far (one in 8 explores a longer draft).
    rounds: usize,
    /// The shape of verification costs by length where they are not measured.
    pub prior: crate::spec_cost::CostPrior,
    /// Whether the reply is copying its context (prompt lookup found a long match since the last
    /// draft round): where draft rounds lose, a probe comes sooner then (copied text is where a
    /// draft model's blocks are accepted whole).
    pub hint: bool,
    /// The last draft round's tokens and seconds (its draft pass and verification).
    last: (f64, f64),
    /// The plain step's cost, `verify[0]`: a median, and measured again now and then while
    /// every round drafts ([`crate::spec_cost::PlainCost`]).
    plain: crate::spec_cost::PlainCost,
}

impl Default for Adaptive {
    fn default() -> Self {
        Self {
            draft: (0.0, 0),
            verify: Vec::new(),
            bins: [(0.0, 0.0); 10],
            gain: (0.0, 0.0, 0),
            plain_run: 0,
            draft_k: Vec::new(),
            slots: Vec::new(),
            rounds: 0,
            prior: crate::spec_cost::CostPrior::default(),
            hint: false,
            last: (0.0, 0.0),
            plain: crate::spec_cost::PlainCost::default(),
        }
    }
}

impl Adaptive {
    const DECAY: f64 = 0.8;
    /// Weight of the draft model's own probability against the calibration counts of its bin.
    const PRIOR: f64 = 2.0;
    /// Decay of the calibration counts per verified draft (a window of about 500 drafts).
    const BIN_DECAY: f64 = 0.998;
    /// Decay of the per-slot acceptance counts per draft round (a window of about 30 rounds).
    const SLOT_DECAY: f64 = 0.97;
    /// Draft rounds averaged evenly before [`Adaptive::gain`] becomes a moving average.
    const GAIN_MEAN: usize = 4;
    /// Where draft rounds lose, a probe at least every this many plain steps per draft round
    /// measured (at most 256; [`crate::spec_cost::probe_due_every`]): a probe pays a whole draft
    /// pass, and a short reply probed every 4 per sample (the lookup's rate) lost 4-5% on
    /// Inkling-2.
    const PROBE_PER_SAMPLE: usize = 16;
    /// Plain steps before a probe once prompt lookup suggests the reply copies its context.
    const HINT_STEPS: usize = 4;
    /// The most drafts of a probe (and of the first two draft rounds): a block rejected early
    /// costs its whole verification (7 drafts: about 4 plain steps on Inkling-2 at 3 bits, 3
    /// drafts 2); where drafts are accepted, the next rounds draft the whole block.
    const PROBE_K: usize = 3;
    /// A longer probe's verification against [`Self::PROBE_K`]'s, at most ([`Self::probe_k`]).
    const PROBE_SLACK: f64 = 1.05;
    /// How much faster per token draft rounds must have been than plain steps to go on drafting:
    /// a round also breaks the chain of plain steps (the next pass then starts cold), which its
    /// measured time does not hold; drafting at a measured 0-5% gain lost 2-4% end to end on
    /// Inkling-2 (short prompts; 4 requests of a code prompt drafted at 9.5 ms a token against
    /// 9.48 for plain steps).
    const MARGIN: f64 = 0.12;
    /// The acceptance rate of each draft [`Self::could_win`] assumes (also where the reply
    /// copies its context: prompt lookup's own drafts take that text in plain rounds).
    const HOPE: f64 = 0.9;

    /// A moving average whose second sample replaces the first (which may include compiling a
    /// GPU plan or warming caches).
    fn ema(e: &mut (f64, usize), v: f64) {
        *e = (if e.1 < 2 { v } else { Self::DECAY * e.0 + (1.0 - Self::DECAY) * v }, e.1 + 1);
    }

    /// Records a round: `probs` the probabilities of the drafts proposed (empty: no draft pass),
    /// `verified` of them verified, `accepted` of those accepted, `emitted` tokens committed.
    fn record(&mut self, probs: &[f32], verified: usize, accepted: usize, emitted: usize, draft: f64, verify: f64) {
        if self.verify.len() <= verified {
            self.verify.resize(verified + 1, (0.0, 0));
        }
        // The first pass of a length may build its plan and allocate what a rewind needs (a DGX
        // Spark, Qwen3.8-27B: 200-248 ms where the later ones take 95-110), which says nothing of
        // the rounds to come: it counts as the prior prices it from the lengths measured, when
        // that is less, for the draft rounds' gain and as the length's cost. (Kept as measured,
        // it priced that length out of every later round, so that it was never measured again:
        // the same reply verified 2 drafts a round in some runs, at 15.0-16.6 tok/s, and 3 to 7
        // in others, at 18.5-19.4.) An estimate too low is corrected by the next round taking that
        // length, which it makes likelier.
        let priced = match self.verify[verified].1 {
            0 => self.verify_time(verified).map_or(verify, |e| e.min(verify)),
            _ => verify,
        };
        if probs.is_empty() {
            // A plain step (no draft pass, so nothing verified).
            self.record_plain(verify);
            return;
        }
        Self::ema(&mut self.verify[verified], priced);
        self.plain.drafted();
        Self::ema(&mut self.draft, draft);
        self.hint = false;
        if self.draft_k.len() <= probs.len() {
            self.draft_k.resize(probs.len() + 1, (0.0, 0));
        }
        Self::ema(&mut self.draft_k[probs.len()], draft);
        self.rounds += 1;
        if self.slots.len() < verified {
            self.slots.resize(verified, (0.0, 0.0));
        }
        for (j, s) in self.slots.iter_mut().enumerate() {
            s.0 *= Self::SLOT_DECAY;
            s.1 *= Self::SLOT_DECAY;
            if j < verified.min(accepted + 1) {
                s.0 += f64::from(u8::from(j < accepted));
                s.1 += 1.0;
            }
        }
        for (j, &p) in probs.iter().enumerate().take(verified.min(accepted + 1)) {
            for b in &mut self.bins {
                b.0 *= Self::BIN_DECAY;
                b.1 *= Self::BIN_DECAY;
            }
            let b = &mut self.bins[Self::bin(p)];
            b.0 += f64::from(u8::from(j < accepted));
            b.1 += 1.0;
        }
        let (t, s) = (emitted as f64, draft + priced);
        self.last = (t, s);
        // The mean of the first few draft rounds, then a moving average: one unlucky round among
        // the first two (a block rejected early, or the first pass of a length) would otherwise
        // decide alone, and stop drafting where drafts win (the CPU's code: 8 plain rounds before
        // the next probe).
        self.gain = match self.gain.2 {
            n if n < Self::GAIN_MEAN => {
                let w = n as f64;
                ((self.gain.0 * w + t) / (w + 1.0), (self.gain.1 * w + s) / (w + 1.0), n + 1)
            }
            n => (
                Self::DECAY * self.gain.0 + (1.0 - Self::DECAY) * t,
                Self::DECAY * self.gain.1 + (1.0 - Self::DECAY) * s,
                n + 1,
            ),
        };
        self.plain_run = 0;
    }

    fn bin(p: f32) -> usize {
        ((p.max(0.0) * 10.0) as usize).min(9)
    }

    /// Records a plain step of `secs` taken in a chain of them ([`DsparkDecoder::step_emit`]).
    fn record_plain(&mut self, secs: f64) {
        if self.verify.is_empty() {
            self.verify.push((0.0, 0));
        }
        // (A median: one step that something held up does not price plain decoding out.)
        self.verify[0] = (self.plain.push(secs), self.verify[0].1 + 1);
        self.plain_run += 1;
    }

    /// The chance that a draft of probability `p` (under the draft model) is accepted when the
    /// drafts before it were.
    pub fn accept_chance(&self, p: f32) -> f64 {
        let (a, n) = self.bins[Self::bin(p)];
        (a + Self::PRIOR * f64::from(p)) / (n + Self::PRIOR)
    }

    /// Verifying `k` drafts: measured, else estimated from the measured lengths through the
    /// prior's shape ([`crate::spec_cost::CostPrior::verify_time`]).
    fn verify_time(&self, k: usize) -> Option<f64> {
        self.prior.verify_time(&self.verify, k)
    }

    /// The next round's draft length: `k_max` (a draft pass) or 0 (a plain step).
    pub fn choose(&mut self, k_max: usize) -> usize {
        // First two plain rounds, then two draft rounds, to measure both (the first of each may
        // pay a plan's first pass); the plain step's cost prices the first draft rounds'
        // verification lengths through the prior.
        let Some(plain) = self.verify.first().filter(|e| e.1 >= 2).map(|e| e.0) else {
            return 0;
        };
        if self.draft.1 < 2 {
            return self.probe_k(k_max);
        }
        // The plain step measured again: every so many draft rounds in a row (none is run
        // while every round drafts, and a cost from before the machine's load changed would
        // stay), and at once when such a step was not near what the policy holds.
        if self.plain.due() || self.plain.recheck() {
            return 0;
        }
        // The time a draft round takes beyond the plain time of the tokens it gives (less the
        // margin).
        let loss = self.gain.1 - self.gain.0 * plain * (1.0 - Self::MARGIN);
        if loss <= 0.0 {
            return self.best_k(k_max);
        }
        // The round before drafted and won by itself (a probe where the text turned predictable):
        // drafting goes on while rounds win, without waiting for the average of the losing rounds
        // before to turn and a whole further probe interval (a DGX Spark, Qwen3.8-27B, 8 runs of
        // 400 tokens: 17.4-20.6 tok/s on prose and 22.8-29.8 on code without, 19.2-21.1 and
        // 24.8-29.1 with).
        if self.plain_run == 0 && self.last.0 > 0.0 && self.last.1 < self.last.0 * plain * (1.0 - Self::MARGIN) {
            return self.best_k(k_max);
        }
        // Draft rounds lose: a probe once the plain steps since the last one have earned its
        // expected loss, or soon when the reply copies its context; none where no round could
        // win at the costs measured.
        let due = crate::spec_cost::probe_due_every(self.plain_run, loss, plain, self.gain.2, Self::PROBE_PER_SAMPLE);
        let hinted = self.hint && self.plain_run >= Self::HINT_STEPS;
        if (due || hinted) && self.could_win(k_max, plain, Self::HOPE) {
            return self.best_k(k_max).min(self.probe_k(k_max));
        }
        0
    }

    /// Whether a draft round of up to `k_max` drafts could beat plain steps of `plain` seconds
    /// (by [`Self::MARGIN`]) with each draft accepted at `rate` (given those before it), at the
    /// measured costs of the draft pass and of verifying. Where a pass of several rows costs
    /// nearly a step a row none can, and a probe only loses: an M3 Ultra verifies 1 to 7 drafts
    /// of Muse Glimmer's NVFP4 release in 45 to 129 ms for 26.6 a step, after a draft pass of
    /// 32 to 35 ms, and its probes cost the reply 2 to 7% (docs/muse-glimmer.md).
    fn could_win(&self, k_max: usize, plain: f64, rate: f64) -> bool {
        let want = 1.0 / (plain * (1.0 - Self::MARGIN)).max(1e-12);
        let (mut e, mut p) = (1.0, 1.0);
        for k in 1..=k_max {
            p *= rate;
            e += p;
            match self.verify_time(k) {
                Some(v) if e / (self.draft.0 + v).max(1e-12) <= want => {}
                // (A length not priced yet: no reason to stop looking.)
                _ => return true,
            }
        }
        false
    }

    /// The drafts of a probe (and of the first two draft rounds): [`Self::PROBE_K`], or more
    /// where verifying more is estimated to cost no more than 5% beyond it, so that a probe
    /// that finds the text predictable gives what a block can. (Metal's fast kernels verify 4
    /// to 8 tokens in about the time of 4: an M3 Ultra, Muse Glimmer's GGUF, 54.0 to 55.8 ms
    /// for 26.1 a step; a probe of 3 drafts gave at most 4 tokens for that time, and the
    /// policy decoded plainly for most of a reply its drafts doubled.)
    fn probe_k(&self, k_max: usize) -> usize {
        let base = k_max.min(Self::PROBE_K);
        let Some(c) = self.verify_time(base) else { return base };
        (base + 1..=k_max)
            .take_while(|&k| self.verify_time(k).is_some_and(|v| v <= c * Self::PROBE_SLACK))
            .last()
            .unwrap_or(base)
    }

    /// The number of drafts (1 to `k_max`) with the most expected tokens per second (see the
    /// type's docs); `k_max` until the first slot's rate and some lengths are measured.
    pub fn best_k(&self, k_max: usize) -> usize {
        if k_max <= 1 || self.slots.first().is_none_or(|s| s.1 < 4.0) {
            return k_max;
        }
        let mut best = (k_max, 0.0);
        let (mut e, mut p, mut rate_prev) = (1.0, 1.0, 0.5);
        for k in 1..=k_max {
            // A slot's rate given the ones before it were accepted (one pseudo-count at the
            // previous slot's rate: a slot rarely reached keeps a rate near it).
            let (a, n) = self.slots.get(k - 1).copied().unwrap_or((0.0, 0.0));
            rate_prev = (a + rate_prev) / (n + 1.0);
            p *= rate_prev;
            e += p;
            let (Some(d), Some(v)) = (Self::interp(&self.draft_k, k), self.verify_time(k)) else {
                return k_max;
            };
            let rate = e / (d + v).max(1e-9);
            if rate > best.1 {
                best = (k, rate);
            }
        }
        if self.rounds % 8 == 7 {
            return (best.0 + 1).min(k_max);
        }
        best.0
    }

    /// A cost measured by length (`(ema, count)` per length): measured, else linear between the
    /// nearest measured lengths, else extended from the two last (or flat from one).
    fn interp(m: &[(f64, usize)], k: usize) -> Option<f64> {
        let pts: Vec<(usize, f64)> = m.iter().enumerate().filter(|e| e.1.1 > 0).map(|(j, e)| (j, e.0)).collect();
        let lo = pts.iter().rev().find(|e| e.0 <= k);
        let hi = pts.iter().find(|e| e.0 >= k);
        match (lo, hi) {
            (Some(a), Some(b)) if a.0 == b.0 => Some(a.1),
            (Some(a), Some(b)) => Some(a.1 + (b.1 - a.1) * (k - a.0) as f64 / (b.0 - a.0) as f64),
            (Some(a), None) => {
                let prev = pts.iter().rev().find(|e| e.0 < a.0);
                Some(match prev {
                    Some(b) => a.1 + (a.1 - b.1).max(0.0) * (k - a.0) as f64 / (a.0 - b.0) as f64,
                    None => a.1,
                })
            }
            (None, Some(a)) => Some(a.1),
            (None, None) => None,
        }
    }

    /// How many of the proposed drafts (probabilities `probs`) to verify, given the draft pass
    /// that made them took `draft_secs`: the length with the most expected tokens per second.
    pub fn cut(&self, probs: &[f32], draft_secs: f64) -> usize {
        let mut best = (probs.len(), 0.0);
        let (mut e, mut p) = (1.0, 1.0);
        for k in 0..=probs.len() {
            if k > 0 {
                p *= self.accept_chance(probs[k - 1]);
                e += p;
            }
            let Some(v) = self.verify_time(k) else { return probs.len() };
            let rate = e / (draft_secs + v).max(1e-9);
            if rate > best.1 {
                best = (k, rate);
            }
        }
        best.0
    }
}

impl<'m, M: Target> DsparkDecoder<'m, M> {
    pub fn new(model: &'m M, draft: &'m Dspark<'m>, opts: DsparkOptions) -> Self {
        // At most the block, and at most what the batch-invariant decode kernels verify (15
        // tokens: a 16-token block drafts 14).
        let opts = DsparkOptions {
            draft_tokens: opts.draft_tokens.min(draft.cfg.max_draft()).min(crate::qwen_mtp::MAX_DRAFT),
            ..opts
        };
        // The verification of up to `draft + 1` tokens must stay on the decode kernels.
        if opts.draft_tokens + 1 > crate::kernels::decode_max_tokens() {
            crate::kernels::set_decode_max_tokens(opts.draft_tokens + 1);
        }
        draft.set_device(opts.device.unwrap_or(DEVICE_BY_DEFAULT && crate::gpu::active().is_some()));
        if opts.device != Some(false) {
            draft.init_gpu(model.lm_head(), model.vocab_size(), opts.fast_verify || opts.fast_draft);
        }
        let mut dsess = draft.new_session();
        dsess.fast = opts.fast_verify || opts.fast_draft;
        let prior = crate::spec_cost::CostPrior::detect(opts.fast_verify);
        Self {
            model,
            draft,
            sess: model.new_session(),
            dsess,
            // The cost-aware policy starts with plain rounds ([`Adaptive::choose`]).
            k_cur: if opts.cost_aware && !sweep() { 0 } else { opts.draft_tokens },
            opts,
            next: None,
            stats: MtpStats::default(),
            adapt: Adaptive {
                prior,
                ..Adaptive::default()
            },
            pending: (Vec::new(), 0),
            pend_whole: Vec::new(),
            lookup: None,
            marks: Vec::new(),
            planned: None,
            stale: None,
        }
    }

    pub fn model(&self) -> &'m M {
        self.model
    }

    pub fn draft(&self) -> &'m Dspark<'m> {
        self.draft
    }

    /// Current draft length.
    pub fn draft_len(&self) -> usize {
        self.k_cur
    }

    /// The cost-aware policy's state.
    pub fn adaptive(&self) -> &Adaptive {
        &self.adapt
    }

    /// The draft's context cache (for checks).
    pub fn draft_session(&mut self) -> &DsparkSession {
        self.flush();
        &self.dsess
    }

    /// The draft's context cache, for drafting outside a round (checks).
    pub fn draft_session_mut(&mut self) -> &mut DsparkSession {
        self.flush();
        &mut self.dsess
    }

    /// Frees the copies of KV caches the decoder's sessions hold in a device's own memory:
    /// the target's and the draft's (its context and block plans each have one). The host
    /// holds the caches, and the next pass of each copies them up again. True when it held
    /// any. ([`crate::engine::Engine::release_kv_copy`]: an idle session's.)
    pub fn release_kv_copies(&mut self) -> bool {
        let target = self.model.device_kv_slot(&mut self.sess).map_or(0, |s| s.release_kv());
        target + self.dsess.gpu_ctx.release_kv() + self.dsess.gpu_block.release_kv() > 0
    }

    /// Runs `pass`, passes on the target's session alone (a verification, a prompt's chunk, a
    /// plain turn's steps), [`crate::gpu::decode::beside`] the draft's slots: a pass that
    /// waits for room in the device's memory then holds none of the request's copies.
    pub fn beside_draft<R>(&mut self, pass: impl FnOnce(&mut Self) -> R) -> R {
        let mut ctx = std::mem::take(&mut self.dsess.gpu_ctx);
        let mut block = std::mem::take(&mut self.dsess.gpu_block);
        let r = crate::gpu::decode::beside(&mut [&mut ctx, &mut block], || pass(self));
        (self.dsess.gpu_ctx, self.dsess.gpu_block) = (ctx, block);
        r
    }

    /// [`Self::beside_draft`] for passes on the draft's session alone, beside the target's slot.
    fn beside_target<R>(&mut self, pass: impl FnOnce(&mut Self) -> R) -> R {
        let Some(mut slot) = self.model.device_kv_slot(&mut self.sess).map(std::mem::take) else {
            return pass(self);
        };
        let r = crate::gpu::decode::beside(&mut [&mut slot], || pass(self));
        if let Some(at) = self.model.device_kv_slot(&mut self.sess) {
            *at = slot;
        }
        r
    }

    /// Adds the pending features to the draft's context, at most [`Self::FLUSH`] positions per
    /// pass.
    fn flush(&mut self) {
        if self.pending.1 == 0 {
            self.pending.0.clear();
            self.pend_whole.clear();
            return;
        }
        // (Inkling-2's drafter on the accelerator, as [`Self::run`] makes it, before a prompt's
        // features read beside other requests join the context: the target ran them.)
        if !self.pend_whole.is_empty()
            && let Some(d) = &self.draft.ink
        {
            d.warm(self.model);
        }
        self.beside_target(Self::flush_passes);
    }

    /// [`Self::flush`]'s passes: a prompt's passes read beside other requests one each, as
    /// [`Self::run`] adds them, the rest in passes of [`Self::FLUSH`] positions.
    fn flush_passes(&mut self) {
        let (feats, n) = std::mem::take(&mut self.pending);
        let whole = std::mem::take(&mut self.pend_whole);
        if let Some(nf) = feats.len().checked_div(n) {
            let mut at = 0;
            for (first, count) in whole.into_iter().chain([(n, 0)]) {
                for c in feats[at * nf..first * nf].chunks(Self::FLUSH * nf) {
                    self.draft.inject(&mut self.dsess, c, c.len() / nf);
                }
                if count > 0 {
                    self.draft.inject(&mut self.dsess, &feats[first * nf..(first + count) * nf], count);
                }
                at = first + count;
            }
        }
        self.pending = (feats, 0);
        self.pending.0.clear();
    }

    /// Cuts the pending features back to `n` positions.
    fn cut_pending(&mut self, n: usize) {
        let nf = self.pending.0.len() / self.pending.1.max(1);
        self.pending.1 = n;
        self.pending.0.truncate(n * nf);
        self.pend_whole.retain_mut(|(first, count)| {
            *count = (*count).min(n.saturating_sub(*first));
            *count > 0
        });
    }

    /// A pass of a prompt read beside other requests ([`Self::prefill_plain`]): the target's
    /// pass of [`Self::run`], its features captured (the same kernels, so the same state), but
    /// left among the pending ones, which the next draft pass or prompt that drafts adds to
    /// the context; past [`DEFER_BYTES`] of them, they join it now.
    fn run_deferred(&mut self, tokens: &[u32]) -> Vec<f32> {
        let mut feats = Vec::new();
        let hs = self.beside_draft(|d| {
            d.model
                .prefill_feats(&mut d.sess, tokens, &[], &d.draft.cfg.target_layers, &mut feats)
        });
        self.pend_whole.push((self.pending.1, tokens.len()));
        self.pending.0.extend_from_slice(&feats);
        self.pending.1 += tokens.len();
        count_plain_pass();
        if self.pending.0.len() * std::mem::size_of::<f32>() > DEFER_BYTES {
            self.flush();
        }
        hs
    }

    /// Positions of one context pass when the pending features are added (the GPU context
    /// plan's capacity).
    const FLUSH: usize = 16;

    /// Runs `tokens` through the target and adds their features to the draft's cache; returns
    /// the target's final-normed hidden states.
    fn run(&mut self, tokens: &[u32], mm: &[(usize, &[f32])]) -> Vec<f32> {
        self.flush();
        let mut feats = Vec::new();
        let t0 = crate::clock::Instant::now();
        let hs = self.beside_draft(|d| {
            d.model
                .prefill_feats(&mut d.sess, tokens, mm, &d.draft.cfg.target_layers, &mut feats)
        });
        let t1 = t0.elapsed().as_secs_f64();
        // Inkling-2's drafter on the accelerator (made once, after the target's first pass made
        // its device state: the head product runs there), so that the context goes in there.
        if let Some(d) = &self.draft.ink {
            d.warm(self.model);
        }
        self.beside_target(|d| d.draft.inject(&mut d.dsess, &feats, tokens.len()));
        if std::env::var_os("OXINFER_DEBUG_DRAFT").is_some() {
            eprintln!(
                "[draft: prefill {} tokens: target {:.1} ms, draft context {:.1} ms]",
                tokens.len(),
                t1 * 1e3,
                (t0.elapsed().as_secs_f64() - t1) * 1e3
            );
        }
        hs
    }

    /// Appends `tokens` (a prompt, or the next turn of a conversation) in chunks of `chunk` and
    /// returns the logits after the last one. A committed token that was never processed (the
    /// stop token ending the previous reply; a reply cut short has its last token put back in
    /// front of `tokens` by the caller) is dropped.
    pub fn prefill(&mut self, tokens: &[u32], chunk: usize) -> Vec<f32> {
        self.prefill_mm(tokens, chunk, &[])
    }

    /// `prefill` with multimodal soft tokens replacing the embeddings at some positions of
    /// `tokens` (`(index in tokens, embedding)`).
    pub fn prefill_mm(&mut self, tokens: &[u32], chunk: usize, overrides: &[(usize, Vec<f32>)]) -> Vec<f32> {
        crate::kernels::lm_prefill(|| self.prefill_mm_inner(tokens, chunk, overrides, false))
    }

    /// [`Self::prefill_mm`]; `defer`: the features left pending ([`Self::run_deferred`]).
    fn prefill_mm_inner(&mut self, tokens: &[u32], chunk: usize, overrides: &[(usize, Vec<f32>)], defer: bool) -> Vec<f32> {
        assert!(!tokens.is_empty());
        // After a plain turn or a prompt's last token read as a row of a batched step: those
        // tokens again, from where they start, for the draft's features (a prompt's passes as
        // they were read).
        if let Some(st) = self.stale.take() {
            self.model.cut_back(&mut self.sess, st.at);
            self.next = None;
            let (mut again, mut off) = (Vec::new(), 0);
            for (n, whole) in st.parts {
                let part = &st.tokens[off..off + n];
                off += n;
                if !whole {
                    again.extend_from_slice(part);
                    continue;
                }
                if !again.is_empty() {
                    drop(self.prefill_mm_inner(&std::mem::take(&mut again), chunk, &[], defer));
                }
                crate::batch::yield_now();
                if let Some(lk) = &mut self.lookup {
                    lk.truncate(self.model.session_len(&self.sess));
                    lk.extend(part);
                }
                drop(if defer { self.run_deferred(part) } else { self.run(part, &[]) });
            }
            let shift = again.len();
            again.extend_from_slice(tokens);
            let over: Vec<(usize, Vec<f32>)> = overrides.iter().map(|(p, e)| (p + shift, e.clone())).collect();
            return self.prefill_mm_inner(&again, chunk, &over, defer);
        }
        self.next = None;
        if let Some(lk) = &mut self.lookup {
            lk.truncate(self.model.session_len(&self.sess));
            lk.extend(tokens);
        }
        let h = self.model.hidden_size();
        let mut last = Vec::new();
        let mut start = 0;
        let chunk = self.model.prefill_chunk(chunk).max(1);
        while start < tokens.len() {
            // Other requests on the model ([`crate::batch`]) go between the chunks.
            let tw = crate::clock::Instant::now();
            if start > 0 {
                crate::batch::set_remaining(tokens.len() - start);
                crate::batch::yield_now();
            }
            let waited = tw.elapsed();
            let end = (start + crate::batch::chunk_for(chunk).max(1)).min(tokens.len());
            let c = &tokens[start..end];
            let local: Vec<(usize, &[f32])> = overrides
                .iter()
                .filter(|(p, _)| *p >= start && *p < end)
                .map(|(p, e)| (p - start, e.as_slice()))
                .collect();
            let tr = crate::clock::Instant::now();
            let hs = if defer { self.run_deferred(c) } else { self.run(c, &local) };
            if crate::batch::trace() {
                eprintln!(
                    "[prompt chunk (dspark{}): {} tokens at {start} of {}, waited {:.2} ms, ran in {:.2} ms]",
                    if defer { ", its features left pending" } else { "" },
                    c.len(),
                    tokens.len(),
                    waited.as_secs_f64() * 1e3,
                    tr.elapsed().as_secs_f64() * 1e3
                );
            }
            start = end;
            last = hs[hs.len() - h..].to_vec();
        }
        self.model.first_logits(&last)
    }

    /// Commits the token chosen from `prefill`'s logits (the first token of a reply).
    pub fn push(&mut self, token: u32) {
        assert!(self.next.is_none(), "push follows prefill; step commits its own tokens");
        self.next = Some(token);
        if let Some(lk) = &mut self.lookup {
            lk.extend(&[token]);
        }
    }

    /// One speculative round: drafts up to the current draft length (and at most
    /// `max_new - 1`), verifies them with one target forward and returns the committed tokens
    /// (1 to `draft + 1` of them, ending at the first stop token if any).
    pub fn step(&mut self, sampler: &mut Sampler, max_new: usize) -> Vec<u32>
    where
        M::Sess: Clone,
    {
        let next = self.next.expect("push a first token before step");
        let (model, draft) = (self.model, self.draft);
        let v = model.vocab_size();
        let n = model.session_len(&self.sess); // position of `next`
        debug_assert_eq!(self.dsess.len + self.pending.1, n);
        let k = self.k_cur.min(max_new.max(1) - 1);

        let t_round = crate::clock::Instant::now();
        // A long prompt-lookup match that promises more than this round's draft pass would (at
        // the recent rate of draft rounds) replaces it; in a plain round, any lookup draft the
        // lookup's own policy verifies (as plain lookup decoding would).
        let adapt = &mut self.adapt;
        let planned = self.planned.take().filter(|p| p.0 == n).map(|p| p.1);
        let looked = planned.or_else(|| {
            let lk = self.lookup.as_mut()?;
            if k == 0 {
                let (d, matched) = lk.draft_plain(max_new.max(1) - 1);
                adapt.hint |= matched >= crate::lookup::LONG_MATCH;
                return d;
            }
            let other = if adapt.gain.2 > 0 {
                (adapt.gain.0, adapt.gain.1)
            } else {
                (1.0, adapt.verify.first().map_or(0.0, |v| v.0))
            };
            lk.draft_over(max_new.max(1) - 1, other.0, other.1)
        });
        let lookup_class = looked.as_ref().map(|l| l.1.clone()).unwrap_or_default();
        // The committed positions the draft pass first added to the draft's context, and the time
        // that took.
        let mut catch_up = (0usize, 0.0f64);
        let mut prop = if let Some((tokens, _)) = looked {
            Proposal {
                dists: tokens.iter().map(|&t| Dist::point(t)).collect(),
                tokens,
                ..Proposal::default()
            }
        } else if k > 0 {
            let t = crate::clock::Instant::now();
            catch_up = (self.pending.1, 0.0);
            self.flush();
            catch_up.1 = t.elapsed().as_secs_f64();
            let (p_min, conf_min) = (self.opts.p_min, self.opts.conf_min);
            self.beside_target(|d| draft.propose(model, &mut d.dsess, next, k, p_min, conf_min, sampler))
        } else {
            Proposal::default()
        };
        let draft_secs = t_round.elapsed().as_secs_f64();
        // `p_min` may have cut the block; the cost-aware policy verifies the most profitable part.
        let probs = prop.probs.clone();
        if self.opts.cost_aware && !prop.tokens.is_empty() && lookup_class.is_empty() && !sweep() {
            let m = self.adapt.cut(&prop.probs, draft_secs);
            prop.tokens.truncate(m);
            prop.dists.truncate(m);
        }
        let drafts = &prop.tokens;
        let kd = drafts.len();

        let mut seq = Vec::with_capacity(kd + 1);
        seq.push(next);
        seq.extend_from_slice(drafts);
        let check = std::env::var_os("OXINFER_CHECK_SPEC").is_some().then(|| self.sess.clone());
        let mut feats = Vec::new();
        let fast = self.opts.fast_verify;
        // (A round without a draft is a one-token step, on the threads of one:
        // `pool::decode_scope`, as in `lookup::LookupRounds`.)
        let one = (kd == 0).then(crate::pool::decode_scope);
        let logits = self.beside_draft(|d| model.forward_verify(&mut d.sess, &seq, &draft.cfg.target_layers, &mut feats, fast));
        drop(one);
        let verify_secs = t_round.elapsed().as_secs_f64() - draft_secs;
        if let Some(mut s1) = check {
            // Debug: the batched verification must match one-token forwards exactly.
            for (i, &tk) in seq.iter().enumerate() {
                let l1 = model.forward(&mut s1, &[tk]);
                let lk = &logits[i * v..(i + 1) * v];
                let diff = l1.iter().zip(lk).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                if diff > 0.0 {
                    eprintln!("[check: pos {} of {}: max logit diff {diff:e}]", n + i, seq.len());
                }
            }
        }

        // Each position's token is the one plain decoding draws there, and a draft is accepted
        // when it is that token ([`crate::lookup::accept`]): one draw of the generator per
        // token, whatever was drafted and however many drafts were verified.
        let (out, accepted) = crate::lookup::accept(sampler, &logits, v, drafts, &self.opts.stop);

        // Commit: the target keeps [next, out[..c-1]] (positions n..n+c), whose features join
        // the draft's context; out[c-1] is the new `next`.
        let c = out.len();
        let t_acc = t_round.elapsed().as_secs_f64();
        model.truncate(&mut self.sess, n + c);
        let t_trunc = t_round.elapsed().as_secs_f64();
        let nf = feats.len() / seq.len();
        self.pending.0.extend_from_slice(&feats[..c * nf]);
        self.pending.1 += c;
        self.next = out.last().copied();
        let tail_secs = t_round.elapsed().as_secs_f64() - draft_secs;
        if std::env::var_os("OXINFER_DEBUG_DRAFT").is_some() {
            eprintln!(
                "[draft: p {:?} conf {:?} verified {kd} accepted {accepted}; ms: draft {:.1} verify {:.1} accept {:.1} rewind {:.1} inject {:.1}]",
                prop.probs,
                prop.conf,
                draft_secs * 1e3,
                verify_secs * 1e3,
                (t_acc - draft_secs - verify_secs) * 1e3,
                (t_trunc - t_acc) * 1e3,
                (draft_secs + tail_secs - t_trunc) * 1e3
            );
        }

        if let Some(lk) = &mut self.lookup {
            // A verification costs the same whoever drafted.
            lk.policy.record_time(kd, tail_secs);
            lk.commit(drafts, &lookup_class, &out, accepted);
        }
        let st = &mut self.stats;
        st.rounds += 1;
        st.drafted += kd;
        st.accepted += accepted;
        st.emitted += c;
        if st.per_round.len() <= accepted {
            st.per_round.resize(accepted + 1, 0);
        }
        st.per_round[accepted] += 1;
        st.draft_secs += draft_secs;
        st.verify_secs += verify_secs;
        if k == self.k_cur && lookup_class.is_empty() {
            // After plain rounds the draft pass first adds their positions to the draft's
            // context; drafting every round would add a round's tokens each time, so the policy
            // counts that share of the catch-up only (else a probe after a long plain stretch
            // looks dear, and the stretch grows).
            let (n, secs) = catch_up;
            let share = if n > 0 {
                secs * (self.adapt.gain.0.max(1.0) / n as f64).min(1.0)
            } else {
                secs
            };
            self.adapt.record(&probs, kd, accepted, c, draft_secs - secs + share, tail_secs);
        }
        if sweep() {
            self.k_cur = st.rounds % (self.opts.draft_tokens + 1);
        } else if self.opts.cost_aware {
            self.k_cur = self.adapt.choose(self.opts.draft_tokens);
        }
        if std::env::var_os("OXINFER_DEBUG_DRAFT").is_some() {
            let a = &self.adapt;
            eprintln!(
                "[draft policy: next {} drafts; plain run {}, verify ms {:?}, draft rounds {:.2} tokens in {:.1} ms ({} of them), draft pass {:.1} ms]",
                self.k_cur,
                a.plain_run,
                a.verify.iter().map(|v| (v.0 * 1e3).round()).collect::<Vec<_>>(),
                a.gain.0,
                a.gain.1 * 1e3,
                a.gain.2,
                a.draft.0 * 1e3
            );
        }
        out
    }
}

/// Whether a server's prompt read beside other requests skips the draft's features
/// ([`DsparkDecoder::prefill_plain`]); `OXINFER_DRAFT_PLAIN_PROMPTS=0` computes them as before
/// (for comparisons).
pub fn plain_prompts() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OXINFER_DRAFT_PLAIN_PROMPTS").map_or(true, |v| v != "0"))
}

/// The most bytes of a decoder's features (Qwen's MTP decoder: main hidden states) a prompt read
/// beside other requests leaves pending ([`DsparkDecoder::prefill_plain`]); past them they join
/// the draft's context (the layer's cache) at once, as when read with the draft.
pub(crate) const DEFER_BYTES: usize = 32 << 20;

/// The prompt passes read without a drafter's features so far in this process (DSpark's
/// [`DsparkDecoder::prefill_plain`], [`DsparkDecoder::prompt_row_plain`], Qwen's MTP
/// decoder's), for the tests that check a server took that path.
pub fn plain_prompt_passes() -> usize {
    PLAIN_PASSES.load(std::sync::atomic::Ordering::Relaxed)
}

static PLAIN_PASSES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Counts a pass of [`plain_prompt_passes`].
pub(crate) fn count_plain_pass() {
    PLAIN_PASSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Debug (`OXINFER_SPEC_SWEEP`): rounds verify 0, 1, ... up to the most drafts in turn, every
/// draft of a round verified, to measure verification costs by length (with
/// `OXINFER_DEBUG_DRAFT`, which prints each round's).
fn sweep() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var_os("OXINFER_SPEC_SWEEP").is_some())
}

/// Snapshots ([`crate::snapshot`]): the target's session, the draft's context cache and the
/// features waiting to join it. The policy's measurements are not part of the state.
impl<M: Target> DsparkDecoder<'_, M>
where
    M::Sess: crate::snapshot::SessionState,
{
    pub fn write_state<W: std::io::Write>(&self, w: &mut crate::snapshot::SnapWriter<W>) -> Result<()> {
        use crate::snapshot::SessionState;
        self.sess.write_state(w)?;
        let d = &self.dsess;
        w.u64s("dspark.pos", &[d.start as u64, d.len as u64, self.pending.1 as u64])?;
        if d.kv.is_empty() {
            for (l, (a, b)) in d.a.iter().zip(&d.b).enumerate() {
                w.f32s(&format!("dspark.a.{l}"), a)?;
                w.f32s(&format!("dspark.b.{l}"), b)?;
            }
        } else {
            for (l, c) in d.kv.iter().enumerate() {
                crate::snapshot::write_kv(w, &format!("dspark.kv.{l}"), c)?;
            }
        }
        w.f32s("dspark.pending", &self.pending.0)?;
        // (The passes of a prompt read beside other requests among them: where each starts and
        // its length.)
        if !self.pend_whole.is_empty() {
            let v: Vec<u64> = self.pend_whole.iter().flat_map(|&(f, c)| [f as u64, c as u64]).collect();
            w.u64s("dspark.pending_whole", &v)?;
        }
        // Inkling-2's drafter: its head's context rows.
        if self.draft.ink.is_some() {
            w.u64s("dspark.rnn_pos", &[d.rnn_start as u64, d.rnn_w as u64])?;
            w.f32s("dspark.rnn", &d.rnn)?;
        }
        // The tokens the draft has not seen (a plain turn, a prompt's last token read as a
        // row): where they start, then each part's length and kind, then the tokens.
        if let Some(st) = &self.stale {
            let mut v = vec![st.at as u64, st.parts.len() as u64];
            v.extend(st.parts.iter().map(|&(n, whole)| ((n as u64) << 1) | u64::from(whole)));
            w.u64s("dspark.stale", &v)?;
            w.u32s("dspark.stale_tokens", &st.tokens)?;
        }
        Ok(())
    }

    /// Reads a state written by [`DsparkDecoder::write_state`] into a fresh decoder.
    pub fn read_state(&mut self, r: &mut crate::snapshot::SnapReader) -> Result<()> {
        use crate::snapshot::SessionState;
        self.sess.read_state(r)?;
        let n = self.model.session_len(&self.sess);
        let p = r.u64s_exact("dspark.pos", 3)?;
        let (start, len, pend) = (p[0] as usize, p[1] as usize, p[2] as usize);
        if start > len || len.checked_add(pend).is_none_or(|l| l > n) {
            bail!("snapshot: the draft's context does not match the target's session");
        }
        let d = &mut self.dsess;
        if d.kv.is_empty() {
            for l in 0..d.a.len() {
                d.a[l] = r.f32s(&format!("dspark.a.{l}"), (len - start) * d.wa)?;
                d.b[l] = r.f32s(&format!("dspark.b.{l}"), (len - start) * d.wb)?;
            }
        } else {
            if start != 0 {
                bail!("snapshot: bad draft context");
            }
            for (l, c) in d.kv.iter_mut().enumerate() {
                crate::snapshot::read_kv(r, &format!("dspark.kv.{l}"), c, len)?;
            }
        }
        d.start = start;
        d.len = len;
        let nf = self.draft.cfg.target_layers.len() * self.model.hidden_size();
        self.pending = (r.f32s("dspark.pending", pend * nf)?, pend);
        self.pend_whole.clear();
        if r.next_is("dspark.pending_whole") {
            let v = r.u64s("dspark.pending_whole", 2 * pend)?;
            let mut at = 0;
            for p in v.chunks(2) {
                let &[f, c] = p else { bail!("snapshot: bad pending passes") };
                let (f, c) = (f as usize, c as usize);
                if f < at || c == 0 || f.checked_add(c).is_none_or(|e| e > pend) {
                    bail!("snapshot: bad pending passes");
                }
                self.pend_whole.push((f, c));
                at = f + c;
            }
        }
        if self.draft.ink.is_some() {
            let p = r.u64s_exact("dspark.rnn_pos", 2)?;
            let (rs, rw) = (p[0] as usize, p[1] as usize);
            if rs > len || (rw != 0 && rw != self.draft.cfg.hidden) {
                bail!("snapshot: bad draft head rows");
            }
            let d = &mut self.dsess;
            d.rnn = r.f32s("dspark.rnn", (len - rs) * rw)?;
            d.rnn_start = rs;
            d.rnn_w = rw;
        }
        self.stale = None;
        if r.next_is("dspark.stale") {
            let v = r.u64s("dspark.stale", n + 2)?;
            let (&at, rest) = v.split_first().context("snapshot: bad stale tokens")?;
            let (&k, parts) = rest.split_first().context("snapshot: bad stale tokens")?;
            let tokens = r.u32s("dspark.stale_tokens", n)?;
            let parts: Vec<(usize, bool)> = parts.iter().map(|&p| ((p >> 1) as usize, p & 1 == 1)).collect();
            if at as usize != len + pend
                || k as usize != parts.len()
                || parts.iter().map(|p| p.0).sum::<usize>() != tokens.len()
                || at as usize + tokens.len() != n
            {
                bail!("snapshot: the draft's stale tokens do not match the target's session");
            }
            self.stale = Some(Stale {
                at: at as usize,
                tokens,
                parts,
            });
        } else if len + pend != n {
            bail!("snapshot: the draft's context does not match the target's session");
        }
        self.next = None;
        self.marks.clear();
        Ok(())
    }
}

impl<M: Target> DsparkDecoder<'_, M> {
    /// Cuts the state back to `len` positions (a target without recurrent state).
    pub fn truncate_to(&mut self, len: usize) {
        let n = self.model.session_len(&self.sess);
        if len >= n {
            return;
        }
        if cut_stale(&mut self.stale, len) {
            self.next = None;
            self.model.truncate(&mut self.sess, len);
            return;
        }
        self.model.truncate(&mut self.sess, len);
        let dl = self.dsess.len;
        if len >= dl {
            self.cut_pending(len - dl);
        } else {
            self.cut_pending(0);
            self.dsess.truncate(len);
        }
        self.next = None;
    }

    /// Starts a turn decoded without the draft (plain steps on [`Self::sess`] by the caller,
    /// right after [`Self::prefill`]; the server's concurrent requests decode so, in batched
    /// steps, see [`crate::batch`]); [`Self::end_plain_turn`] gives the tokens it ran. The
    /// position it starts at.
    pub fn plain_turn(&mut self) -> usize {
        self.next = None;
        self.planned = None;
        self.model.session_len(&self.sess)
    }

    /// Ends a plain turn started at `at` that ran `fed` on the target: the next prefill runs them
    /// again with the draft's features (a cut back into them keeps the part before the cut).
    pub fn end_plain_turn(&mut self, at: usize, fed: &[u32]) {
        // (After a prompt's last token read as a row, the turn's tokens follow it.)
        if self.stale.as_ref().is_some_and(|st| st.at + st.tokens.len() != at) {
            self.stale = None;
        }
        Stale::push(&mut self.stale, at, fed, false);
    }

    /// Whether the draft has seen every position the target ran, so that a round can draft:
    /// false after a prompt's last token read as a row ([`Self::prompt_row_plain`]) or a plain
    /// turn, until a prefill computes them.
    pub fn drafting(&self) -> bool {
        self.stale.is_none()
    }

    /// [`Self::prefill`] for a prompt that will not draft (one read while other requests decode,
    /// whose reply decodes plainly with theirs, see [`crate::batch`]): the target runs the
    /// passes it runs in [`Self::prefill`], so its state is the same, and its features are
    /// captured, but the draft's context pass waits: they stay pending
    /// ([`Self::run_deferred`]) until the next draft pass or prompt that drafts, which adds them
    /// without running the target again. The session's position is the target's, so prompt
    /// checkpoints and snapshots are taken over them as over any prompt.
    pub fn prefill_plain(&mut self, tokens: &[u32], chunk: usize) -> Vec<f32> {
        self.planned = None;
        crate::kernels::lm_prefill(|| self.prefill_mm_inner(tokens, chunk, &[], true))
    }

    /// A prompt's last token as a row of the other requests' next step
    /// ([`crate::generate::prompt_row`]) on the target alone, without the draft's features (a
    /// batched step captures none): the token joins those the next prefill that computes the
    /// features runs again, from where it is ([`Self::drafting`] is false until then). None
    /// (nothing run) where it is not one.
    pub fn prompt_row_plain(&mut self, ids: &[u32]) -> Option<(Vec<f32>, Option<crate::batch::Decoding>)> {
        let at = self.model.session_len(&self.sess);
        let lk_len = self.lookup.as_ref().map(|_| at);
        let r = self.beside_draft(|d| crate::generate::prompt_row(d.model, &mut d.sess, ids, &[]))?;
        self.next = None;
        self.planned = None;
        if let (Some(lk), Some(n)) = (&mut self.lookup, lk_len) {
            lk.truncate(n);
            lk.extend(ids);
        }
        Stale::push(&mut self.stale, at, ids, true);
        count_plain_pass();
        Some(r)
    }
}

/// A cut back to `len` within a plain turn's tokens (`stale`, see [`DsparkDecoder::plain_turn`]:
/// true, the part before the cut kept, the target still to cut), or before them (the turn is
/// forgotten; false).
pub(crate) fn cut_stale(stale: &mut Option<Stale>, len: usize) -> bool {
    match stale {
        Some(st) if len >= st.at => {
            st.truncate(len - st.at);
            if st.tokens.is_empty() {
                *stale = None;
            }
            true
        }
        _ => {
            *stale = None;
            false
        }
    }
}

/// Checkpoints of a target that keeps them ([`CheckpointTarget`]): the target's and, beside it,
/// the draft's state at the same position, so that the decoder goes back to it as a whole and
/// drafts from there as a decoder that ran the same tokens would (the same drafts, so the same
/// acceptance; the output is the target's anyway).
impl<M: CheckpointTarget> DsparkDecoder<'_, M> {
    /// Takes a checkpoint of the current position (target and draft), keeping at most `max`.
    pub fn checkpoint(&mut self, max: usize) {
        // (Not over a plain turn's tokens, which the draft has not seen: its state is the one of
        // the turn's start, and a mark of it here would bring that back at another position.)
        if self.stale.is_some() {
            return;
        }
        let pos = self.model.session_len(&self.sess);
        self.model.checkpoint(&mut self.sess, max);
        if self.model.has_checkpoint(&self.sess, pos) && !self.marks.iter().any(|m| m.pos == pos) {
            let d = &self.dsess;
            let dlen = d.len;
            // Rows a cache bounded by its windows may drop later (all positions are kept
            // otherwise, and come back by cutting the cache).
            let lo = if d.keep == 0 {
                dlen
            } else {
                d.start.max(dlen.saturating_sub(d.keep + d.slack))
            };
            // (None to keep, `lo == dlen`: nothing is read, also from the empty rows of a draft
            // whose keys and values are in `kv`, the GPU plans' caches, which panicked here.)
            let rows = |v: &[Vec<f32>], w: usize| -> Vec<Vec<f32>> {
                v.iter()
                    .map(|c| {
                        if lo < dlen {
                            c[(lo - d.start) * w..(dlen - d.start) * w].to_vec()
                        } else {
                            Vec::new()
                        }
                    })
                    .collect()
            };
            let mark = DraftMark {
                pos,
                dlen,
                lo,
                a: rows(&d.a, d.wa),
                b: rows(&d.b, d.wb),
                rnn: d.rnn.clone(),
                rnn_start: d.rnn_start,
                pending: self.pending.clone(),
                pend_whole: self.pend_whole.clone(),
            };
            let at = self.marks.partition_point(|m| m.pos < pos);
            self.marks.insert(at, mark);
        }
        // The target's cap decides which go.
        let (model, sess) = (self.model, &self.sess);
        self.marks.retain(|m| model.has_checkpoint(sess, m.pos));
    }

    /// [`Self::plain_turn`] for a target that cannot cut back to the turn's start (Inkling-2;
    /// Qwen3.5 / 3.6 / 3.8, whose recurrent layers' states do not go back): a checkpoint of it
    /// first (keeping at most `max`, at least 1), which the next prefill goes back to
    /// ([`Target::cut_back`]) to run the turn's tokens again with the draft's features. A
    /// target that takes no checkpoint of the position (a Qwen session without recurrent
    /// layers) is cut back as by [`Self::plain_turn`].
    pub fn plain_turn_checkpointed(&mut self, max: usize) -> usize {
        self.checkpoint(max.max(1));
        self.plain_turn()
    }

    /// [`Self::prompt_row_plain`] for a target that cannot cut back to any position (Inkling-2;
    /// Qwen3.5 / 3.6 / 3.8's recurrent layers): the prefill that computes the token's features
    /// goes back to where it is, through a checkpoint there (one taken now when `max` is above
    /// 0 and none is, keeping at most `max`), unless it follows other tokens the draft has not
    /// seen, or the session cuts back to any position (`back`). None (nothing run) when it could
    /// not go back there: the caller reads it with [`Self::prefill_plain`].
    pub fn prompt_row_plain_checkpointed(
        &mut self,
        ids: &[u32],
        max: usize,
        back: bool,
    ) -> Option<(Vec<f32>, Option<crate::batch::Decoding>)> {
        if !self.plain_way_back(max, back) {
            return None;
        }
        self.prompt_row_plain(ids)
    }

    /// Whether the prefill that computes the features can go back to the current position
    /// (see [`Self::prompt_row_plain_checkpointed`]), after a checkpoint of it.
    fn plain_way_back(&mut self, max: usize, back: bool) -> bool {
        if self.stale.is_some() || back {
            return true;
        }
        let at = self.model.session_len(&self.sess);
        if max > 0 {
            self.checkpoint(max);
        }
        at > 0 && self.has_checkpoint(at)
    }

    /// Whether there is a checkpoint of position `pos`.
    pub fn has_checkpoint(&self, pos: usize) -> bool {
        self.model.has_checkpoint(&self.sess, pos) && self.marks.iter().any(|m| m.pos == pos)
    }

    /// The latest position up to `len` the decoder can go back to ([`Self::cut_to`]); 0 when
    /// none.
    pub fn reachable(&self, len: usize) -> usize {
        let n = self.model.session_len(&self.sess);
        let r = self.model.reachable(&self.sess, len);
        if r >= n || self.marks.iter().any(|m| m.pos == r) || self.draft_keeps(r) {
            return r;
        }
        // A position the target reaches without a checkpoint that the draft does not: its
        // latest checkpoint before.
        self.marks.iter().map(|m| m.pos).filter(|&p| p <= len).max().unwrap_or(0)
    }

    /// Whether the draft's state at `len` comes back by cutting it back (the cache's rows and
    /// Inkling-2's head row before `len` are still there).
    fn draft_keeps(&self, len: usize) -> bool {
        let d = &self.dsess;
        let dl = len.min(d.len);
        let rows = d.keep == 0 || d.start <= dl.saturating_sub(d.keep);
        let rnn = d.rnn_w == 0 || dl == 0 || d.rnn_start < dl;
        rows && rnn
    }

    /// Goes back to `len`, a position [`Self::reachable`] gave: the target to its checkpoint (or
    /// within what it cuts back), the draft to its state there.
    pub fn cut_to(&mut self, len: usize) -> Result<()> {
        let n = self.model.session_len(&self.sess);
        if len >= n {
            return Ok(());
        }
        let mark = self.marks.iter().find(|m| m.pos == len).cloned();
        if mark.is_none() && !self.draft_keeps(len) {
            bail!("DSpark: the draft cannot go back to position {len} (at {n})");
        }
        if cut_stale(&mut self.stale, len) {
            self.next = None;
            return self.model.cut_to(&mut self.sess, len);
        }
        if let Some(m) = &mark
            && (self.dsess.len < m.dlen || (m.lo == m.dlen && self.dsess.start > m.lo))
        {
            bail!("DSpark: the draft's cache lost the checkpoint of position {len}");
        }
        self.model.cut_to(&mut self.sess, len)?;
        self.next = None;
        self.marks.retain(|m| m.pos <= len);
        let Some(m) = mark else {
            // Within what the draft's cache cuts back (as `truncate_to`).
            let dl = self.dsess.len;
            if len >= dl {
                self.cut_pending(len - dl);
            } else {
                self.cut_pending(0);
                self.dsess.truncate(len);
            }
            return Ok(());
        };
        let d = &mut self.dsess;
        d.truncate(m.dlen);
        if m.lo < m.dlen && d.start > m.lo {
            d.a = m.a;
            d.b = m.b;
            d.start = m.lo;
            d.ink_sync = d.ink_sync.min(m.lo);
        }
        if d.rnn_w > 0 {
            d.rnn = m.rnn;
            d.rnn_start = m.rnn_start;
        }
        self.pending = m.pending;
        self.pend_whole = m.pend_whole;
        Ok(())
    }
}

impl<M: Target> DsparkDecoder<'_, M>
where
    M::Sess: Clone,
{
    /// [`Self::step`] handing each committed token to `emit` as it comes (false: stop there).
    /// A plain round of greedy decoding on a target that chains its passes on the device
    /// ([`Target::decode_greedy_feats`]) runs plain steps back to back, as plain decoding does,
    /// each pass capturing the draft's features (read back once it completed) and each token
    /// streamed, until the policy wants a draft round (or prompt lookup has a long match).
    pub fn step_emit(&mut self, sampler: &mut Sampler, max_new: usize, emit: &mut dyn FnMut(u32) -> bool) -> Vec<u32> {
        if let Some(out) = self.chain_plain(sampler, max_new, emit) {
            return out;
        }
        let out = self.step(sampler, max_new);
        for &t in &out {
            emit(t);
        }
        out
    }

    /// The chained plain rounds of [`Self::step_emit`]; None (nothing done) when this round is
    /// not a plain greedy one or the target does not chain.
    fn chain_plain(&mut self, sampler: &mut Sampler, max_new: usize, emit: &mut dyn FnMut(u32) -> bool) -> Option<Vec<u32>> {
        static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let next = self.next?;
        if self.k_cur != 0
            || !self.opts.cost_aware
            || !sampler.chainable()
            || max_new < 2
            || sweep()
            || *OFF.get_or_init(|| std::env::var_os("OXINFER_DSPARK_CHAIN").is_some_and(|v| v == "0"))
        {
            return None;
        }
        // A lookup draft worth verifying: `step` verifies it.
        if let Some(lk) = &mut self.lookup {
            let (d, matched) = lk.draft_plain(max_new - 1);
            self.adapt.hint |= matched >= crate::lookup::LONG_MATCH;
            if let Some(d) = d {
                self.planned = Some((self.model.session_len(&self.sess), d));
                return None;
            }
        }
        let t0 = crate::clock::Instant::now();
        let model = self.model;
        let k_max = self.opts.draft_tokens;
        let (sess, adapt, lookup, stop) = (&mut self.sess, &mut self.adapt, &mut self.lookup, &self.opts.stop);
        let mut out: Vec<u32> = Vec::new();
        let mut feats = Vec::new();
        let mut last = t0;
        let taken = std::cell::Cell::new(0usize);
        let mut on = |t: u32| -> crate::generate::Chain {
            use crate::generate::Chain;
            let now = crate::clock::Instant::now();
            let dt = now.duration_since(last).as_secs_f64();
            last = now;
            adapt.record_plain(dt);
            out.push(t);
            taken.set(out.len());
            if let Some(lk) = lookup.as_mut() {
                lk.policy.record_time(0, dt);
                lk.extend(&[t]);
            }
            if !emit(t) || stop.contains(&t) || out.len() >= max_new {
                return Chain::Stop;
            }
            // A draft round next, or a lookup draft (the pass already queued still runs: its
            // token comes too).
            let rest = max_new - out.len();
            if let Some(lk) = lookup.as_mut()
                && rest > 1
            {
                let (d, matched) = lk.draft_plain(rest - 1);
                adapt.hint |= matched >= crate::lookup::LONG_MATCH;
                if d.is_some() {
                    return Chain::Last;
                }
            }
            if adapt.choose(k_max) > 0 {
                return Chain::Last;
            }
            Chain::Go
        };
        let layers = &self.draft.cfg.target_layers;
        let kept = if sampler.plain_greedy() {
            model.decode_greedy_feats(sess, next, max_new, layers, &mut feats, &mut on)?
        } else {
            // (The generator and the repetition penalty left as if the host had chosen the
            // tokens taken only.)
            crate::generate::chain_sampled(sampler, &mut on, &|| taken.get(), &mut |ds, draw, on| {
                model.decode_sampled_feats(sess, next, max_new, layers, &mut feats, ds, draw, on)
            })?
        };
        let secs = t0.elapsed().as_secs_f64();
        self.pending.0.extend_from_slice(&feats);
        self.pending.1 += kept;
        if let Some(&t) = out.last() {
            self.next = Some(t);
        }
        let st = &mut self.stats;
        st.rounds += kept;
        st.emitted += out.len();
        if st.per_round.is_empty() {
            st.per_round.push(0);
        }
        st.per_round[0] += kept;
        st.verify_secs += secs;
        if std::env::var_os("OXINFER_DEBUG_DRAFT").is_some() {
            eprintln!("[draft: chained {kept} plain steps; ms: {:.1}]", secs * 1e3);
        }
        self.k_cur = self.adapt.choose(k_max);
        Some(out)
    }
}

impl<M: Target> crate::generate::RoundDecoder for DsparkDecoder<'_, M>
where
    M::Sess: Clone,
{
    fn push(&mut self, token: u32) {
        DsparkDecoder::push(self, token)
    }
    fn step(&mut self, sampler: &mut Sampler, max_new: usize) -> Vec<u32> {
        DsparkDecoder::step(self, sampler, max_new)
    }
    fn step_emit(&mut self, sampler: &mut Sampler, max_new: usize, emit: &mut dyn FnMut(u32) -> bool) -> Vec<u32> {
        DsparkDecoder::step_emit(self, sampler, max_new, emit)
    }
    fn rounds(&self) -> usize {
        self.stats.rounds
    }
}

/// `softmax(logits)[t]`.
/// (Eight lanes, so the passes vectorize: a draft's vocabulary takes 0.05 ms instead of 0.2.)
/// [`softmax_at`] of a row that is minus infinity but at `ids`.
fn softmax_among(logits: &[f32], ids: &[u32], t: u32) -> f32 {
    let m = ids.iter().map(|&i| logits[i as usize]).fold(f32::NEG_INFINITY, f32::max);
    if m == f32::NEG_INFINITY {
        return 0.0;
    }
    let total: f32 = ids.iter().map(|&i| fast_exp(logits[i as usize] - m)).sum();
    fast_exp(logits[t as usize] - m) / total
}

fn softmax_at(logits: &[f32], t: u32) -> f32 {
    let (ch, rest) = logits.as_chunks::<8>();
    let mut mx = [f32::NEG_INFINITY; 8];
    for c in ch {
        for (m, &v) in mx.iter_mut().zip(c) {
            *m = m.max(v);
        }
    }
    let m = mx.iter().chain(rest).copied().fold(f32::NEG_INFINITY, f32::max);
    if m == f32::NEG_INFINITY {
        return 0.0;
    }
    let mut acc = [0f32; 8];
    for c in ch {
        for (a, &v) in acc.iter_mut().zip(c) {
            *a += fast_exp(v - m);
        }
    }
    let s = acc.iter().sum::<f32>() + rest.iter().map(|&v| fast_exp(v - m)).sum::<f32>();
    fast_exp(logits[t as usize] - m) / s
}

#[derive(Clone, Copy)]
struct SendPtr16(*mut u16);
unsafe impl Send for SendPtr16 {}
unsafe impl Sync for SendPtr16 {}
impl SendPtr16 {
    fn get(self) -> *mut u16 {
        self.0
    }
}

#[derive(Clone, Copy)]
struct SendPtrTop(*mut Vec<(f32, u32)>);
unsafe impl Send for SendPtrTop {}
unsafe impl Sync for SendPtrTop {}
impl SendPtrTop {
    #[inline(always)]
    fn get(self) -> *mut Vec<(f32, u32)> {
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

/// Tiny random drafts in published layouts, for the tests of the families that take them.
#[cfg(test)]
pub(crate) mod tiny {
    use std::path::Path;

    /// Writes a DFlash-2 draft in the layout of Inferact/GLM-5.4-DFlash2 (vLLM Speculators:
    /// `config.json` with `transformer_layer_config`, `aux_hidden_state_layer_ids` counted in the
    /// target's slots, and bf16 `model.safetensors` without embeddings or head): two sliding
    /// layers of 4 heads of 16 on 2 key / value heads over a target of width `hidden`, blocks of
    /// `block` (a mask token of `vocab - 7`), random weights from `seed` (`tools/
    /// glm_loop_dflash2_tiny.py` writes the same layout from the reference's modules).
    pub(crate) fn write_speculators_dflash2(
        dir: &Path,
        hidden: usize,
        vocab: usize,
        aux: &[usize],
        block: usize,
        window: usize,
        seed: u64,
    ) {
        let (nh, nkv, hd, inter, layers, rank, taps, group) = (4usize, 2usize, 16usize, 2 * hidden, 2usize, 16usize, 2usize, 16usize);
        std::fs::create_dir_all(dir).unwrap();
        let tl = serde_json::json!({
            "architectures": ["Qwen3ForCausalLM"], "attention_bias": false, "head_dim": hd, "hidden_act": "silu",
            "hidden_size": hidden, "intermediate_size": inter, "layer_types": vec!["sliding_attention"; layers],
            "model_type": "qwen3", "num_attention_heads": nh, "num_hidden_layers": layers, "num_key_value_heads": nkv,
            "rms_norm_eps": 1e-5, "rope_parameters": {"rope_theta": 8000000.0, "rope_type": "default"},
            "sliding_window": window, "use_sliding_window": true, "vocab_size": vocab, "tie_word_embeddings": false,
        });
        let cfg = serde_json::json!({
            "architectures": ["DFlash2DraftModel"], "aux_hidden_state_layer_ids": aux, "block_size": block,
            "conv_group_size": group, "conv_kernel_size": taps, "draft_vocab_size": vocab, "dtype": "bfloat16",
            "mask_token_id": vocab - 7, "sample_from_anchor": false, "selector_rank": rank, "selector_top_k": 4,
            "sliding_window_non_causal": true, "speculators_model_type": "dflash2", "target_hidden_size": null,
            "tie_word_embeddings": false, "transformer_layer_config": tl,
        });
        std::fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
        let mut st = seed;
        let mut rnd = || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (st >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        };
        let bf = |x: f32| (x.to_bits() >> 16) as u16;
        let mut t: Vec<(String, Vec<usize>, Vec<u16>)> = Vec::new();
        let mut add = |name: String, shape: Vec<usize>, f: &mut dyn FnMut(usize) -> f32| {
            let len: usize = shape.iter().product();
            t.push((name, shape, (0..len).map(|i| bf(f(i))).collect()));
        };
        let (h, groups) = (hidden, hidden / group);
        let mut push = |name: String, shape: Vec<usize>, kind: u8, rnd: &mut dyn FnMut() -> f32| {
            let fan_in = *shape.last().unwrap();
            add(name, shape, &mut |i| match kind {
                // A norm's weight about 1, a matrix by its fan-in, a convolution's base kernel
                // about the identity (tap 0 = 1), its projection small, a codebook of 0.5.
                0 => 1.0 + 0.2 * rnd(),
                1 => rnd() * (3.0 / fan_in as f32).sqrt(),
                2 => (if i % (taps * h) < h { 1.0 } else { 0.0 }) + 0.3 * rnd(),
                3 => 0.1 * rnd(),
                _ => 0.5 * rnd(),
            });
        };
        push("fc.weight".into(), vec![h, aux.len() * h], 1, &mut rnd);
        push("hidden_norm.weight".into(), vec![h], 0, &mut rnd);
        push("norm.weight".into(), vec![h], 0, &mut rnd);
        push("candidate_selector.hidden_projection.weight".into(), vec![rank, h], 1, &mut rnd);
        push("candidate_selector.predecessor_codebook".into(), vec![vocab, rank], 4, &mut rnd);
        push("candidate_selector.successor_codebook".into(), vec![vocab, rank], 4, &mut rnd);
        for l in 0..layers {
            let p = |n: &str| format!("layers.{l}.{n}");
            for (n, shape, kind) in [
                ("input_layernorm.weight", vec![h], 0),
                ("post_attention_layernorm.weight", vec![h], 0),
                ("self_attn.q_norm.weight", vec![hd], 0),
                ("self_attn.k_norm.weight", vec![hd], 0),
                ("self_attn.q_proj.weight", vec![nh * hd, h], 1),
                ("self_attn.k_proj.weight", vec![nkv * hd, h], 1),
                ("self_attn.v_proj.weight", vec![nkv * hd, h], 1),
                ("self_attn.o_proj.weight", vec![h, nh * hd], 1),
                ("mlp.gate_proj.weight", vec![inter, h], 1),
                ("mlp.up_proj.weight", vec![inter, h], 1),
                ("mlp.down_proj.weight", vec![h, inter], 1),
                ("attention_conv.base_kernel", vec![2, taps, h], 2),
                ("attention_conv.kernel_projection.weight", vec![2 * taps * groups, h], 3),
                ("mlp_conv.base_kernel", vec![2, taps, h], 2),
                ("mlp_conv.kernel_projection.weight", vec![2 * taps * groups, h], 3),
            ] {
                push(p(n), shape, kind, &mut rnd);
            }
        }
        let mut header = serde_json::Map::new();
        let mut off = 0usize;
        for (name, shape, v) in &t {
            header.insert(
                name.clone(),
                serde_json::json!({"dtype": "BF16", "shape": shape, "data_offsets": [off, off + 2 * v.len()]}),
            );
            off += 2 * v.len();
        }
        let hj = serde_json::to_vec(&header).unwrap();
        let mut b = (hj.len() as u64).to_le_bytes().to_vec();
        b.extend(hj);
        for (_, _, v) in &t {
            b.extend(v.iter().flat_map(|x| x.to_le_bytes()));
        }
        std::fs::write(dir.join("model.safetensors"), b).unwrap();
    }
}

/// Checks of a decoder going back to a checkpoint, for the targets that keep them (their tests
/// call [`checks::checkpoint_matches_fresh`] on tiny random models and drafts).
#[cfg(test)]
pub(crate) mod checks {
    use super::*;
    use crate::generate::Flow;
    use crate::snapshot::{SessionState, SnapReader, SnapWriter};

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// Fixed draft lengths on the CPU.
    fn opts() -> DsparkOptions {
        DsparkOptions {
            draft_tokens: 3,
            cost_aware: false,
            fast_verify: false,
            device: Some(false),
            ..Default::default()
        }
    }

    /// A block's draft logits and tokens from the decoder's state, with `anchor`.
    fn drafts<M: Target>(dec: &mut DsparkDecoder<M>, anchor: u32) -> (Vec<u32>, Vec<u32>) {
        let (m, d) = (dec.model, dec.draft);
        let (lg, toks) = d.draft_logits(m, dec.draft_session_mut(), anchor, 3);
        (bits(&lg), toks)
    }

    /// Prefills `toks`, then decodes `n` tokens greedily: the tokens, drafts and accepted drafts.
    fn decode<M: Target>(dec: &mut DsparkDecoder<M>, toks: &[u32], chunk: usize, n: usize) -> (Vec<u32>, usize, usize)
    where
        M::Sess: Clone,
    {
        let (d0, a0) = (dec.stats.drafted, dec.stats.accepted);
        let lg = dec.prefill(toks, chunk);
        let mut s = Sampler::new(0.0, 0, 1.0, 1);
        let out = crate::generate::decode_rounds(dec, &lg, &mut s, &[], n, &mut |_| Flow::Continue);
        (out.tokens, dec.stats.drafted - d0, dec.stats.accepted - a0)
    }

    /// A decoder that took a checkpoint after `first[..c]`, ran the rest of `first` and a reply
    /// (further than it goes back otherwise), then went back to the checkpoint, drafts as a
    /// fresh decoder that ran `first[..c]` (the same draft logits, bit for bit) and decodes
    /// `next` as it does (the same tokens, drafts and accepted drafts). A snapshot of it, read
    /// into a fresh decoder, then continues as it does.
    pub(crate) fn checkpoint_matches_fresh<M: CheckpointTarget>(
        model: &M,
        draft: &Dspark,
        first: &[u32],
        c: usize,
        next: &[u32],
        chunk: usize,
        tag: &str,
    ) where
        M::Sess: Clone + SessionState,
    {
        let mut a = DsparkDecoder::new(model, draft, opts());
        drop(a.prefill(&first[..c], chunk));
        a.checkpoint(2);
        assert!(a.has_checkpoint(c), "{tag}");
        decode(&mut a, &first[c..], chunk, 40);
        let d = &a.dsess;
        eprintln!(
            "[{tag}: at {}, the draft's cache from {} (head rows from {}), checkpoint at {c}]",
            model.session_len(&a.sess),
            d.start,
            d.rnn_start
        );
        assert_eq!(a.reachable(c), c, "{tag}");
        a.cut_to(c).unwrap();
        assert_eq!(model.session_len(&a.sess), c);
        let mut b = DsparkDecoder::new(model, draft, opts());
        drop(b.prefill(&first[..c], chunk));
        assert!(
            drafts(&mut a, next[0]) == drafts(&mut b, next[0]),
            "{tag}: the drafts after the checkpoint"
        );
        let got = decode(&mut a, next, chunk, 48);
        let want = decode(&mut b, next, chunk, 48);
        assert_eq!(got, want, "{tag}: decoding after the checkpoint");
        eprintln!("[{tag}: {} drafts, {} accepted]", got.1, got.2);
        // A snapshot (with features waiting to join the draft's cache, if any).
        let path = crate::testdir::path(&format!("dspark-cp-{tag}.oxsnap"));
        let mut w = SnapWriter::new(std::fs::File::create(&path).unwrap()).unwrap();
        a.write_state(&mut w).unwrap();
        w.finish(serde_json::json!({})).unwrap();
        let mut r = SnapReader::open(&path).unwrap();
        let mut s = DsparkDecoder::new(model, draft, opts());
        s.read_state(&mut r).unwrap();
        r.finish().unwrap();
        std::fs::remove_file(&path).ok();
        let more = &first[..24];
        assert_eq!(
            decode(&mut s, more, chunk, 32),
            decode(&mut a, more, chunk, 32),
            "{tag}: after a snapshot"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Where each family's decode steps run ([`Steps`]), by the three things that can tell: a
    /// model's type, the names of a repository's files, and a draft's own metadata. They
    /// agree, so the download (names, else the draft's first bytes) and the load (the model's
    /// type, else the draft's config) decide alike: Mistral Large 4 and DeepSeek V4 (and
    /// ERNIE 5.5) keep their default draft on a device that prefers plain decoding, DeepSeek
    /// V4.1 too (its steps run on a device with Metal only); every other family follows the
    /// device.
    #[test]
    fn steps_of_the_families() {
        use crate::deepseek4::tiny;
        use Steps::{Cpu, Device, Metal};
        // The table, by model type (the types the loaders dispatch on).
        for (t, steps) in [
            ("mistral_large4", Cpu),
            ("mistral_large4_text", Cpu),
            ("deepseek_v4", Cpu),
            ("ernie5_5_moe", Cpu),
            ("deepseek_v41", Metal),
            ("qwen3", Device),
            ("qwen3_5_moe", Device),
            ("gemma4", Device),
            ("inkling2", Device),
            ("glm5", Device),
            ("kimi_k3", Device),
            ("llama", Device),
        ] {
            assert_eq!(Steps::of_model_type(t), steps, "{t}");
            assert_eq!(Decodes::PLAIN.at(steps).drafts(), steps != Device, "{t}");
            assert!(Decodes::CPU.at(steps).drafts() && Decodes::STEPS.at(steps).drafts(), "{t}");
        }
        // By the names of the repositories and of their files.
        for (name, steps) in [
            ("unsloth/Mistral-Large-4-1T-A52B-GGUF", Some(Cpu)),
            ("dspark-Mistral-Large-4-1T-A52B-Q8_0.gguf", Some(Cpu)),
            ("unsloth/DeepSeek-V4-Flash-GGUF", Some(Cpu)),
            ("dspark-DeepSeek-V4-Flash.gguf", Some(Cpu)),
            ("DeepSeek-V4-Pro-UD-Q2_K_XL-00001-of-00009.gguf", Some(Cpu)),
            ("AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF", Some(Metal)),
            ("DeepSeek-V4.1-Flash-1214-DSpark.gguf", Some(Metal)),
            ("unsloth/deepseek-v4.1-flash-1017-gguf", Some(Metal)),
            ("unsloth/Inkling-2-Mini-GGUF", None),
            ("unsloth/Qwen4-35B-A3B-GGUF", None),
            ("dspark-x.gguf", None),
        ] {
            assert_eq!(Steps::of_name(name), steps, "{name}");
        }
        // By a draft's metadata and by its config, and by the model on disk.
        let dir = crate::testdir::path("dspark-steps");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for (v41, steps) in [(false, Cpu), (true, Metal)] {
            let model = dir.join(format!("m{v41}"));
            let cfg = match v41 {
                true => tiny::write_v41(&model, serde_json::json!({})).unwrap(),
                false => tiny::write_v4(&model, serde_json::json!({})).unwrap(),
            };
            assert_eq!(Steps::of_model(&model), Some(steps), "v41 {v41}");
            assert!(Decodes::PLAIN.for_model(&model).drafts(), "v41 {v41}");
            assert_eq!(
                Decodes::DEVICE.for_model(&model),
                if v41 { Decodes::DEVICE } else { Decodes::CPU },
                "v41 {v41}"
            );
            let draft = model.join("dspark-draft.gguf");
            tiny::write_draft(&draft, &cfg, 3, 5).unwrap();
            let h = crate::gguf::header(&draft).unwrap();
            assert_eq!(Steps::of_draft(&h), Some(steps), "v41 {v41}");
            assert_eq!(Steps::of_draft_config(&load_config(&draft).unwrap()), Some(steps), "v41 {v41}");
            assert!(default_by_header(&h));
            // The load: the draft beside the model, where plain decoding is preferred too
            // for V4, and the same answer when the model's type cannot be read (the draft's
            // kind then says).
            for on in [Decodes::CPU, Decodes::DEVICE, Decodes::STEPS, Decodes::PLAIN] {
                let want = Some(draft.clone());
                assert_eq!(default_draft_on(&model, true, on), want, "v41 {v41} {on:?}");
                let config = model.join("config.json");
                let held = std::fs::read(&config).unwrap();
                std::fs::write(&config, b"{}").unwrap();
                assert_eq!(Steps::of_model(&model), None);
                assert_eq!(default_draft_on(&model, true, on), want, "v41 {v41} {on:?}: by the draft");
                std::fs::write(&config, held).unwrap();
            }
        }
        // Mistral Large 4's draft (dense MLA layers).
        let mla = dir.join("dspark-mla.gguf");
        tiny::write_mla_draft_stub(&mla, 16).unwrap();
        let h = crate::gguf::header(&mla).unwrap();
        assert_eq!(Steps::of_draft(&h), Some(Cpu));
        assert_eq!(Steps::of_draft_config(&load_config(&mla).unwrap()), Some(Cpu));
        // A model that cannot be read, and a file that is no draft.
        assert_eq!(Steps::of_model(&dir.join("none")), None);
        assert_eq!(Decodes::PLAIN.for_model(&dir.join("none")), Decodes::PLAIN);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Where a run decodes decides which drafts it uses unasked: none on a discrete CUDA card
    /// (plain decoding preferred), Inkling-2's only where the passes run on a device that
    /// verifies cheaply (not a unified-memory CUDA device either).
    #[test]
    fn decodes_decide_default_drafts() {
        use crate::platform::GpuKind;
        // (A unified-memory CUDA device unless the environment says otherwise.)
        let env = std::env::var("OXINFER_CUDA_PLAIN_DECODE").ok();
        let (spark, card) = match env.as_deref() {
            Some("1") => (Decodes::PLAIN, Decodes::PLAIN),
            Some("0") => (Decodes::STEPS, Decodes::STEPS),
            _ => (Decodes::STEPS, Decodes::PLAIN),
        };
        assert_eq!(Decodes::on(None, false, true), Decodes::CPU);
        assert_eq!(Decodes::on(Some(GpuKind::Vulkan), false, true), Decodes::CPU);
        assert_eq!(Decodes::on(Some(GpuKind::Metal), true, true), Decodes::DEVICE);
        assert_eq!(Decodes::on(Some(GpuKind::Cuda), true, true), spark);
        assert_eq!(Decodes::on(Some(GpuKind::Cuda), false, true), card);
        // `--gpu-decode off`: the device runs matmuls only.
        for k in [GpuKind::Metal, GpuKind::Cuda, GpuKind::Vulkan] {
            assert_eq!(Decodes::on(Some(k), false, false), Decodes::CPU);
        }
        assert!(Decodes::CPU.drafts() && Decodes::DEVICE.drafts() && Decodes::STEPS.drafts() && !Decodes::PLAIN.drafts());
        // A family that decodes on the CPU whatever the device keeps its default draft on a
        // device that prefers plain decoding.
        for on in [Decodes::CPU, Decodes::DEVICE, Decodes::STEPS, Decodes::PLAIN] {
            assert_eq!(on.at(Steps::Cpu), Decodes::CPU);
            assert_eq!(on.at(Steps::Device), on);
            assert!(on.at(Steps::Cpu).drafts());
            // V4.1: the device's with Metal, the CPU's where plain decoding is preferred.
            assert_eq!(on.at(Steps::Metal), if on == Decodes::PLAIN { Decodes::CPU } else { on });
        }
        for (by, cpu, device, steps) in [
            (ByDefault::No, false, false, false),
            (ByDefault::Yes, true, true, true),
            (ByDefault::Fast, true, true, true),
            (ByDefault::Device, false, true, false),
        ] {
            assert_eq!(by.applies_on(true, Decodes::CPU), cpu, "{by:?}");
            assert_eq!(by.applies_on(true, Decodes::DEVICE), device, "{by:?}");
            assert_eq!(by.applies_on(true, Decodes::STEPS), steps, "{by:?}");
            assert!(!by.applies_on(true, Decodes::PLAIN), "{by:?}");
        }
        // A Metal device by its name: the first generations' passes cost steps (unless
        // `OXINFER_METAL_TUNE` says which class it is).
        if std::env::var_os("OXINFER_METAL_TUNE").is_none() {
            let metal = |name: &str| crate::platform::GpuInfo {
                kind: GpuKind::Metal,
                index: 0,
                name: name.to_string(),
                memory_bytes: None,
                driver: String::new(),
                unified_memory: true,
            };
            for (name, on) in [
                ("Apple M1", Decodes::STEPS),
                ("Apple M3 Ultra", Decodes::STEPS),
                ("Apple A17 Pro GPU", Decodes::STEPS),
                ("Apple M4 Max", Decodes::DEVICE),
                ("Apple M5 Max", Decodes::DEVICE),
                ("Apple A19 Pro GPU", Decodes::DEVICE),
                ("Apple Paravirtual device", Decodes::DEVICE),
            ] {
                assert_eq!(Decodes::on_gpu(&metal(name), true), on, "{name}");
                assert_eq!(Decodes::on_gpu(&metal(name), false), Decodes::CPU, "{name}, --gpu-decode off");
            }
            let cuda = crate::platform::GpuInfo {
                kind: GpuKind::Cuda,
                ..metal("Apple M3 Ultra")
            };
            assert_eq!(Decodes::on_gpu(&cuda, true), spark);
        }
        assert!(!ByDefault::Fast.applies_on(false, Decodes::DEVICE));
        // A fetch that follows the run's device carries it; one that is asked for does not.
        assert_eq!(Fetch::DefaultOn(Decodes::PLAIN).decodes(), Some(Decodes::PLAIN));
        assert_eq!(Fetch::Any.decodes(), None);
        // A load whose device is not the expected one fetches again for the one that runs.
        assert_eq!(
            Fetch::DefaultOn(Decodes::PLAIN).after_start(Decodes::CPU),
            Some(Fetch::DefaultOn(Decodes::CPU))
        );
        assert_eq!(Fetch::DefaultOn(Decodes::CPU).after_start(Decodes::CPU), None);
        for f in [Fetch::None, Fetch::Any, Fetch::Default] {
            assert_eq!(f.after_start(Decodes::CPU), None);
        }
        assert_eq!(Fetch::None.decodes(), None);
        let cpu = crate::platform::DevicePref::Cpu;
        assert_eq!(Fetch::for_load(Some("auto"), false, cpu), Fetch::Any);
        assert_eq!(Fetch::for_load(Some("org/draft"), false, cpu), Fetch::None);
        assert_eq!(Fetch::for_load(None, true, cpu), Fetch::None);
        assert!(matches!(Fetch::for_load(None, false, cpu), Fetch::DefaultOn(_)));
    }
    use crate::generate::Flow;

    const V: usize = 64;
    const H: usize = 32;

    /// A deterministic toy target: the hidden state carries the token and its position, the next
    /// token is `token + 1` except after every fourth position (`token + 2`), with some spread
    /// for sampling.
    struct Toy;

    #[derive(Clone, Default)]
    struct ToySess(Vec<u32>);

    impl TextLm for Toy {
        type Sess = ToySess;
        fn new_session(&self) -> ToySess {
            ToySess::default()
        }
        fn hidden_size(&self) -> usize {
            H
        }
        fn n_layers(&self) -> usize {
            2
        }
        fn session_len(&self, s: &ToySess) -> usize {
            s.0.len()
        }
        fn forward_hidden_mm(&self, s: &mut ToySess, tokens: &[u32], _mm: &[(usize, &[f32])]) -> Vec<f32> {
            let mut out = vec![0f32; tokens.len() * H];
            for (i, &t) in tokens.iter().enumerate() {
                out[i * H] = t as f32;
                out[i * H + 1] = s.0.len() as f32;
                s.0.push(t);
            }
            out
        }
        fn logits(&self, hidden: &[f32], t: usize) -> Vec<f32> {
            let mut l = vec![0f32; t * V];
            for i in 0..t {
                let (tok, pos) = (hidden[i * H] as usize, hidden[i * H + 1] as usize);
                let next = (tok + if pos % 4 == 3 { 2 } else { 1 }) % V;
                for (j, x) in l[i * V..(i + 1) * V].iter_mut().enumerate() {
                    *x = ((j * 7 + pos * 3) % 11) as f32 * 0.1;
                }
                l[i * V + next] += 3.0;
            }
            l
        }
    }

    impl Target for Toy {
        fn forward_feats(
            &self,
            s: &mut ToySess,
            tokens: &[u32],
            mm: &[(usize, &[f32])],
            layers: &[usize],
            feats: &mut Vec<f32>,
        ) -> Vec<f32> {
            let hs = self.forward_hidden_mm(s, tokens, mm);
            feats.clear();
            for row in hs.chunks(H) {
                for _ in layers {
                    feats.extend(row.iter().map(|v| v * 0.01));
                }
            }
            hs
        }
        fn embed_row(&self, token: u32, out: &mut [f32]) {
            out.fill(0.0);
            out[token as usize % H] = 1.0;
        }
        fn head_raw(&self, _hidden: &[f32], t: usize) -> Vec<f32> {
            vec![0.0; t * V]
        }
        fn vocab_size(&self) -> usize {
            V
        }
        fn truncate(&self, s: &mut ToySess, len: usize) {
            s.0.truncate(len);
        }
    }

    fn put_str(b: &mut Vec<u8>, s: &str) {
        b.extend((s.len() as u64).to_le_bytes());
        b.extend(s.as_bytes());
    }

    /// A one-layer MLA draft with zero backbone weights and a vanilla Markov head that maps the
    /// previous token `p` onto `p + 1` (bias 10): it always drafts `p + 1, p + 2, ..`. With
    /// `seed`, the backbone weights are random instead and the draft has its own LM head, so its
    /// logits depend on the attended context.
    fn toy_draft(path: &Path, seed: Option<u64>) {
        let mut st = seed.unwrap_or(0);
        let mut fill = |len: usize| -> Vec<f32> {
            match seed {
                None => vec![0.0; len],
                Some(_) => (0..len)
                    .map(|_| {
                        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        ((st >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.6
                    })
                    .collect(),
            }
        };
        let (lat, dn, dr, vd, inter) = (32usize, 32usize, 32usize, 32usize, 32usize);
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        let mut kv: Vec<u8> = Vec::new();
        let mut n_kv = 0u64;
        let mut u32kv = |kv: &mut Vec<u8>, k: &str, v: u32| {
            put_str(kv, &format!("dflash.{k}"));
            kv.extend(4u32.to_le_bytes());
            kv.extend(v.to_le_bytes());
            n_kv += 1;
        };
        for (k, v) in [
            ("block_count", 1),
            ("embedding_length", H as u32),
            ("feed_forward_length", inter as u32),
            ("attention.head_count", 1),
            ("attention.kv_lora_rank", lat as u32),
            ("attention.key_length_mla", (dn + dr) as u32),
            ("attention.value_length_mla", vd as u32),
            ("rope.dimension_count", dr as u32),
            ("attention.sliding_window", 4),
            ("block_size", 3),
        ] {
            u32kv(&mut kv, k, v);
        }
        put_str(&mut kv, "dflash.target_layers");
        kv.extend(9u32.to_le_bytes());
        kv.extend(4u32.to_le_bytes());
        kv.extend(2u64.to_le_bytes());
        kv.extend(1u32.to_le_bytes());
        kv.extend(2u32.to_le_bytes());
        put_str(&mut kv, "general.architecture");
        kv.extend(8u32.to_le_bytes());
        put_str(&mut kv, "dflash");
        n_kv += 2;
        // Tensors: (name, ggml ne, values).
        let ones = |n: usize| vec![1f32; n];
        let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
            ("fc.weight".into(), vec![2 * H, H], fill(2 * H * H)),
            ("enc.output_norm.weight".into(), vec![H], ones(H)),
            ("output_norm.weight".into(), vec![H], ones(H)),
            ("mask_embd.weight".into(), vec![H, 2], fill(2 * H)),
        ];
        if seed.is_some() {
            tensors.push(("output.weight".into(), vec![H, V], fill(H * V)));
        }
        let mut w1 = vec![0f32; V * V];
        let mut w2 = vec![0f32; V * V];
        for p in 0..V {
            w1[p * V + p] = 1.0;
            w2[((p + 1) % V) * V + p] = 10.0;
        }
        tensors.push(("markov_w1.weight".into(), vec![V, V], w1));
        tensors.push(("markov_w2.weight".into(), vec![V, V], w2));
        for (n, ne) in [
            ("attn_norm.weight", vec![H]),
            ("attn_q.weight", vec![H, dn + dr]),
            ("attn_kv_a_mqa.weight", vec![H, lat + dr]),
            ("attn_kv_a_norm.weight", vec![lat]),
            ("attn_k_b.weight", vec![dn, lat, 1]),
            ("attn_v_b.weight", vec![lat, vd, 1]),
            ("attn_output.weight", vec![vd, H]),
            ("ffn_norm.weight", vec![H]),
            ("ffn_gate.weight", vec![H, inter]),
            ("ffn_up.weight", vec![H, inter]),
            ("ffn_down.weight", vec![inter, H]),
        ] {
            let len: usize = ne.iter().product();
            let v = if n.contains("norm") { ones(len) } else { fill(len) };
            tensors.push((format!("blk.0.{n}"), ne, v));
        }
        b.extend((tensors.len() as u64).to_le_bytes());
        b.extend(n_kv.to_le_bytes());
        b.extend(kv);
        let mut off = 0u64;
        for (name, ne, v) in &tensors {
            put_str(&mut b, name);
            b.extend((ne.len() as u32).to_le_bytes());
            for &d in ne {
                b.extend((d as u64).to_le_bytes());
            }
            b.extend(0u32.to_le_bytes());
            b.extend(off.to_le_bytes());
            off += (v.len() as u64 * 4).next_multiple_of(32);
        }
        b.resize(b.len().next_multiple_of(32), 0);
        for (_, _, v) in &tensors {
            let start = b.len();
            b.extend(v.iter().flat_map(|x| x.to_le_bytes()));
            b.resize(start + (v.len() * 4).next_multiple_of(32), 0);
        }
        std::fs::write(path, b).unwrap();
    }

    /// Greedy DSpark decoding commits exactly the plain greedy tokens, through rounds that accept
    /// every draft, some or none, and keeps the draft's context in step with the target.
    #[test]
    fn greedy_dspark_matches_plain_decoding() {
        let path = crate::testdir::path("dspark-test.gguf");
        toy_draft(&path, None);
        assert!(is_draft(&path));
        let files = ModelFiles::open(&path, true).unwrap();
        let d = Dspark::load(&path, &files, H, V, Quant::Bf16).unwrap();
        std::fs::remove_file(&path).ok();
        assert_eq!(d.cfg.max_draft(), 3);
        let toy = Toy;
        let prompt = [5u32, 9, 13];
        let mut plain_s = toy.new_session();
        let hs = crate::generate::prefill(&toy, &mut plain_s, &prompt, 2, &[]);
        let lg = toy.logits(&hs[hs.len() - H..], 1);
        let mut s = Sampler::new(0.0, 0, 1.0, 1);
        let plain = crate::generate::decode(&toy, &mut plain_s, lg, &mut s, &[], 40, &mut |_| Flow::Continue);
        for k in 1..=3 {
            let mut dec = DsparkDecoder::new(
                &toy,
                &d,
                DsparkOptions {
                    draft_tokens: k,
                    cost_aware: false,
                    fast_verify: false,
                    ..Default::default()
                },
            );
            let lg = dec.prefill(&prompt, 2);
            let spec = crate::generate::decode_rounds(&mut dec, &lg, &mut s, &[], 40, &mut |_| Flow::Continue);
            assert_eq!(spec.tokens, plain.tokens, "k = {k}");
            let dlen = dec.draft_session().len;
            assert_eq!(dlen, dec.sess.0.len());
            let st = &dec.stats;
            assert!(st.accepted > 0 && st.accepted < st.drafted, "k = {k}: {st:?}");
            assert!(st.per_round[k] > 0, "k = {k}: no fully accepted round: {:?}", st.per_round);
        }
    }

    /// A prompt read without the draft's context pass ([`DsparkDecoder::prefill_plain`], in two
    /// parts: its features left pending, each pass a part) and a plain turn after it: the next
    /// prefill runs the turn's tokens again, from the prompt's end (not the prompt: the target
    /// keeps it), adds the prompt's features to the context in its passes, and the decoder then
    /// drafts as one that read it with the draft (the same draft context, the same rounds, the
    /// same tokens).
    #[test]
    fn prompt_read_plainly_gets_its_features_later() {
        let path = crate::testdir::path("dspark-plain-prompt.gguf");
        toy_draft(&path, None);
        let files = ModelFiles::open(&path, true).unwrap();
        let d = Dspark::load(&path, &files, H, V, Quant::Bf16).unwrap();
        std::fs::remove_file(&path).ok();
        let toy = Toy;
        let opts = DsparkOptions {
            draft_tokens: 3,
            cost_aware: false,
            fast_verify: false,
            ..Default::default()
        };
        let run = |plain: bool| {
            let mut dec = DsparkDecoder::new(&toy, &d, opts.clone());
            let mut s = Sampler::new(0.0, 0, 1.0, 1);
            let lg = if plain {
                dec.prefill_plain(&[5, 9], 2);
                let lg = dec.prefill_plain(&[13, 2, 7], 2);
                assert!(dec.drafting() && dec.stale.is_none());
                assert_eq!((dec.dsess.len, dec.pending.1), (0, 5));
                assert_eq!(dec.pend_whole, [(0, 2), (2, 2), (4, 1)]);
                lg
            } else {
                dec.prefill(&[5, 9], 2);
                dec.prefill(&[13, 2, 7], 2)
            };
            // A plain turn (the server's, beside other requests).
            let at = dec.plain_turn();
            let first = crate::generate::decode(dec.model(), &mut dec.sess, lg, &mut s, &[], 6, &mut |_| Flow::Continue);
            let fed = dec.model().session_len(&dec.sess) - at;
            dec.end_plain_turn(at, &first.tokens[..fed]);
            if plain {
                let st = dec.stale.as_ref().unwrap();
                assert_eq!((st.at, st.parts.clone()), (5, vec![(fed, false)]));
            }
            let lg = dec.prefill(&[20, 21], 2);
            assert!(dec.drafting());
            let next = crate::generate::decode_rounds(&mut dec, &lg, &mut s, &[], 30, &mut |_| Flow::Continue);
            let dlen = dec.draft_session().len;
            assert_eq!(dlen, dec.sess.0.len());
            (first.tokens, next.tokens, dec.stats.drafted, dec.stats.accepted)
        };
        let (with, without) = (run(false), run(true));
        assert!(with.2 > 0 && with.3 > 0, "{with:?}");
        assert_eq!(without, with);

        // A cut back into the parts keeps what is before it.
        let mut st: Option<Stale> = None;
        Stale::push(&mut st, 4, &[1, 2, 3], true);
        Stale::push(&mut st, 7, &[4, 5], false);
        Stale::push(&mut st, 9, &[6], false);
        Stale::push(&mut st, 10, &[7, 8], true);
        assert_eq!(st.as_ref().unwrap().parts, [(3, true), (3, false), (2, true)]);
        assert!(cut_stale(&mut st, 8));
        let s = st.as_ref().unwrap();
        assert_eq!(
            (s.at, &s.tokens[..], &s.parts[..]),
            (4, &[1, 2, 3, 4][..], &[(3, true), (1, false)][..])
        );
        assert!(!cut_stale(&mut st, 3));
        assert!(st.is_none());
    }

    /// The bounded context cache (window 4, slack 2) gives bit for bit the drafts of a cache that
    /// keeps every position, through injections of any size and truncations within the slack,
    /// and stays bounded: for an MLA draft and a sliding-window GQA one.
    #[test]
    fn bounded_context_cache_matches_full_cache() {
        let path = crate::testdir::path("dspark-window.gguf");
        toy_draft(&path, Some(7));
        let files = ModelFiles::open(&path, true).unwrap();
        let d = Dspark::load(&path, &files, H, V, Quant::Bf16).unwrap();
        std::fs::remove_file(&path).ok();
        bounded_cache_check(&d);
        let dir = crate::testdir::path("dspark-window-hf");
        toy_hf_draft(
            &dir,
            serde_json::json!({"layer_types": ["sliding_attention"], "sliding_window": 4}),
            Some(7),
        );
        let files = ModelFiles::open(&dir, true).unwrap();
        let d = Dspark::load(&dir, &files, H, V, Quant::Bf16).unwrap();
        std::fs::remove_dir_all(&dir).ok();
        assert!(d.head.is_some() && d.embed.is_some());
        bounded_cache_check(&d);
    }

    fn bounded_cache_check(d: &Dspark) {
        assert_eq!(d.cfg.windows, [4]);
        let toy = Toy;
        let mut bounded = d.new_session();
        assert_eq!(bounded.keep, 4);
        bounded.slack = 2;
        let mut full = d.new_session();
        full.keep = 0;
        let n_feat = 2 * H;
        let mut rng = 1u64;
        let mut next = |m: u64| {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (rng >> 33) % m
        };
        let mut most = 0;
        let mut differ = false;
        let mut last: Option<Vec<f32>> = None;
        for step in 0..60 {
            let t = 1 + next(5) as usize;
            let feats: Vec<f32> = (0..t * n_feat).map(|_| next(1000) as f32 / 500.0 - 1.0).collect();
            d.inject(&mut bounded, &feats, t);
            d.inject(&mut full, &feats, t);
            if step % 3 == 2 {
                // A rejected tail: back by up to the slack.
                let back = (next(3) as usize).min(bounded.len - 1);
                bounded.truncate(bounded.len - back);
                full.truncate(full.len - back);
            }
            assert_eq!(bounded.len, full.len);
            // The window before `len` is always cached.
            assert!(bounded.len - bounded.start() >= bounded.len.min(4));
            most = most.max(bounded.len - bounded.start());
            let anchor = 3;
            let (lb, db) = d.draft_logits(&toy, &mut bounded, anchor, 3);
            let (lf, df) = d.draft_logits(&toy, &mut full, anchor, 3);
            assert_eq!(db, df, "step {step}");
            assert!(lb.iter().zip(&lf).all(|(a, b)| a.to_bits() == b.to_bits()), "step {step}");
            // The logits follow the context (the check is not vacuous).
            differ |= last.as_ref().is_some_and(|l| *l != lb);
            last = Some(lb);
        }
        assert!(differ);
        assert!(bounded.start() > 0 && most < 4 + 2 * 2, "start {} most {most}", bounded.start());
        assert!(bounded.bytes() < full.bytes() / 4);
        // A deep truncation keeps what is left; the block then sees fewer positions.
        let cut = bounded.start() - 1;
        bounded.truncate(cut);
        assert_eq!((bounded.start(), bounded.len), (cut, cut));
        d.inject(&mut bounded, &vec![0.5; n_feat], 1);
        assert_eq!(bounded.len - bounded.start(), 1);
        let (l, _) = d.draft_logits(&toy, &mut bounded, 3, 3);
        assert!(l.iter().all(|v| v.is_finite()));
    }

    /// Writes a Hugging Face DSpark draft folder (`config.json` + bf16 safetensors) with a
    /// one-layer Qwen3 GQA backbone of zero weights and the same Markov head as `toy_draft`
    /// (`p -> p + 1`), plus `extra` config keys. With `seed`, the draft is half as wide as the
    /// target, with random weights and its own embeddings and LM head, so its logits depend on
    /// the attended context.
    fn toy_hf_draft(dir: &Path, extra: serde_json::Value, seed: Option<u64>) {
        let (nh, nkv, hd, inter) = (2usize, 1usize, 16usize, 32usize);
        let dh = if seed.is_some() { H / 2 } else { H };
        let mut st = seed.unwrap_or(0);
        let mut fill = |len: usize| -> Vec<u16> {
            match seed {
                None => vec![0u16; len],
                Some(_) => (0..len)
                    .map(|_| {
                        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        let x = ((st >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.6;
                        (x.to_bits() >> 16) as u16
                    })
                    .collect(),
            }
        };
        std::fs::create_dir_all(dir).unwrap();
        let mut cfg = serde_json::json!({
            "architectures": ["Qwen3DSparkModel"], "model_type": "qwen3", "hidden_size": dh,
            "num_hidden_layers": 1, "num_attention_heads": nh, "num_key_value_heads": nkv, "head_dim": hd,
            "intermediate_size": inter, "rms_norm_eps": 1e-6, "vocab_size": V, "block_size": 3,
            "target_layer_ids": [0, 1], "mask_token_id": V - 1, "markov_rank": V, "markov_head_type": "vanilla",
            "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"}, "layer_types": ["full_attention"],
        });
        for (k, v) in extra.as_object().unwrap() {
            cfg[k] = v.clone();
        }
        std::fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
        let bf = |x: f32| (x.to_bits() >> 16) as u16;
        let ones = |n: usize| vec![bf(1.0); n];
        let zeros = |n: usize| vec![0u16; n];
        let mut w1 = zeros(V * V);
        let mut w2 = zeros(V * V);
        for p in 0..V {
            w1[p * V + p] = bf(1.0);
            w2[((p + 1) % V) * V + p] = bf(10.0);
        }
        let mut t: Vec<(String, Vec<usize>, Vec<u16>)> = vec![
            ("fc.weight".into(), vec![dh, 2 * H], fill(2 * H * dh)),
            ("hidden_norm.weight".into(), vec![dh], ones(dh)),
            ("norm.weight".into(), vec![dh], ones(dh)),
            ("markov_head.markov_w1.weight".into(), vec![V, V], w1),
            ("markov_head.markov_w2.weight".into(), vec![V, V], w2),
            ("confidence_head.proj.weight".into(), vec![1, dh + V], zeros(dh + V)),
            ("confidence_head.proj.bias".into(), vec![1], ones(1)),
        ];
        if seed.is_some() {
            t.push(("embed_tokens.weight".into(), vec![V, dh], fill(V * dh)));
            t.push(("lm_head.weight".into(), vec![V, dh], fill(V * dh)));
        }
        for (n, s) in [
            ("input_layernorm.weight", vec![dh]),
            ("post_attention_layernorm.weight", vec![dh]),
            ("self_attn.q_norm.weight", vec![hd]),
            ("self_attn.k_norm.weight", vec![hd]),
            ("self_attn.q_proj.weight", vec![nh * hd, dh]),
            ("self_attn.k_proj.weight", vec![nkv * hd, dh]),
            ("self_attn.v_proj.weight", vec![nkv * hd, dh]),
            ("self_attn.o_proj.weight", vec![dh, nh * hd]),
            ("mlp.gate_proj.weight", vec![inter, dh]),
            ("mlp.up_proj.weight", vec![inter, dh]),
            ("mlp.down_proj.weight", vec![dh, inter]),
        ] {
            let len: usize = s.iter().product();
            let v = if n.contains("norm") { ones(len) } else { fill(len) };
            t.push((format!("layers.0.{n}"), s, v));
        }
        let mut header = serde_json::Map::new();
        let mut off = 0usize;
        for (name, shape, v) in &t {
            header.insert(
                name.clone(),
                serde_json::json!({"dtype": "BF16", "shape": shape, "data_offsets": [off, off + 2 * v.len()]}),
            );
            off += 2 * v.len();
        }
        let hj = serde_json::to_vec(&header).unwrap();
        let mut b = (hj.len() as u64).to_le_bytes().to_vec();
        b.extend(hj);
        for (_, _, v) in &t {
            b.extend(v.iter().flat_map(|x| x.to_le_bytes()));
        }
        std::fs::write(dir.join("model.safetensors"), b).unwrap();
    }

    /// The same check for Hugging Face GQA drafts: DeepSpec's layout (every slot predicts from
    /// the anchor), z-lab's DFlash layout (mask rows predict their own positions), and sliding,
    /// block-causal layers.
    /// A two-layer DSpine draft (hidden H, random weights from `seed`): the Qwen3 backbone of
    /// `toy_hf_draft` without the Markov and confidence heads, plus the code bridge (code 8,
    /// rank 4, 4 candidates per slot, blocks of 4). `dflash` overrides keys of `dflash_config`.
    fn toy_dspine_draft(dir: &Path, dflash: serde_json::Value, seed: u64) {
        let (nh, nkv, hd, inter, nl, code, rank) = (2usize, 1usize, 16usize, 32usize, 2usize, 8usize, 4usize);
        let mut st = seed;
        let mut fill = |len: usize| -> Vec<u16> {
            (0..len)
                .map(|_| {
                    st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let x = ((st >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.6;
                    (x.to_bits() >> 16) as u16
                })
                .collect()
        };
        std::fs::create_dir_all(dir).unwrap();
        let mut cfg = serde_json::json!({
            "architectures": ["DFlashDraftModel"], "model_type": "qwen3", "hidden_size": H,
            "num_hidden_layers": nl, "num_attention_heads": nh, "num_key_value_heads": nkv, "head_dim": hd,
            "intermediate_size": inter, "rms_norm_eps": 1e-6, "vocab_size": V, "block_size": 4, "is_causal": true,
            "rope_theta": 10000.0, "layer_types": ["sliding_attention", "sliding_attention"], "sliding_window": 64,
            "use_sliding_window": true,
            "code_bridge_second_pass": {"first_exact": nl - 1, "head_topk": 4, "mode": "serial_table"},
            "dflash_config": {
                "draft_block_causal": true, "mask_token_id": V - 1, "target_layer_ids": [0, 1],
                "selected_prefix_code_bridge": {"code_size": code, "eps": 1e-6, "kappa": 10.0, "rank": rank},
                "selected_prefix_decode_mode": "serial", "selected_prefix_feature_layers": [1, 2],
                "selected_prefix_feature_write_mode": "independent", "selected_prefix_feature_writes": true,
                "selected_prefix_last_write_refine": {"head_topk": 4, "kind": "exact_sender", "version": 1, "weight": 1.0},
                "selected_prefix_terminal": false,
            },
        });
        for (k, v) in dflash.as_object().unwrap() {
            cfg["dflash_config"][k] = v.clone();
        }
        std::fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
        let ones = |n: usize| vec![(1f32.to_bits() >> 16) as u16; n];
        let b = "selected_prefix_bridge.";
        let mut t: Vec<(String, &str, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut bf = |name: String, shape: Vec<usize>, v: Vec<u16>| {
            t.push((name, "BF16", shape, v.iter().flat_map(|x| x.to_le_bytes()).collect()));
        };
        bf("fc.weight".into(), vec![H, 2 * H], fill(2 * H * H));
        bf("hidden_norm.weight".into(), vec![H], ones(H));
        bf("norm.weight".into(), vec![H], ones(H));
        for l in 0..nl {
            for (n, sh) in [
                ("input_layernorm.weight", vec![H]),
                ("post_attention_layernorm.weight", vec![H]),
                ("self_attn.q_norm.weight", vec![hd]),
                ("self_attn.k_norm.weight", vec![hd]),
                ("self_attn.q_proj.weight", vec![nh * hd, H]),
                ("self_attn.k_proj.weight", vec![nkv * hd, H]),
                ("self_attn.v_proj.weight", vec![nkv * hd, H]),
                ("self_attn.o_proj.weight", vec![H, nh * hd]),
                ("mlp.gate_proj.weight", vec![inter, H]),
                ("mlp.up_proj.weight", vec![inter, H]),
                ("mlp.down_proj.weight", vec![H, inter]),
            ] {
                let len: usize = sh.iter().product();
                let v = if n.contains("norm") { ones(len) } else { fill(len) };
                bf(format!("layers.{l}.{n}"), sh, v);
            }
        }
        bf(format!("{b}codebook"), vec![V, code], fill(V * code));
        bf(format!("{b}early_read_weights"), vec![nl - 1, code, H], fill((nl - 1) * code * H));
        bf(format!("{b}read_weight"), vec![code, H], fill(code * H));
        // Writes large enough to move the logits.
        let big: Vec<u16> = fill(nl * H * rank)
            .into_iter()
            .map(|x| ((f32::from_bits((x as u32) << 16) * 8.0).to_bits() >> 16) as u16)
            .collect();
        bf(format!("{b}feature_write_weights"), vec![nl, H, rank], big);
        bf(format!("{b}gate.weight"), vec![rank, code], fill(rank * code));
        bf(format!("{b}gate.bias"), vec![rank], fill(rank));
        bf(format!("{b}predecessor_gate.weight"), vec![rank, code], fill(rank * code));
        bf(format!("{b}prev.weight"), vec![rank, code], fill(rank * code));
        bf(format!("{b}out.weight"), vec![code, rank], vec![0u16; code * rank]);
        for n in ["independent_write_version", "terminal_disabled_version"] {
            t.push((format!("{b}{n}"), "I64", vec![], 1i64.to_le_bytes().to_vec()));
        }
        let mut header = serde_json::Map::new();
        let mut off = 0usize;
        for (name, dtype, shape, v) in &t {
            header.insert(
                name.clone(),
                serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [off, off + v.len()]}),
            );
            off += v.len();
        }
        let hj = serde_json::to_vec(&header).unwrap();
        let mut out = (hj.len() as u64).to_le_bytes().to_vec();
        out.extend(hj);
        for (_, _, _, v) in &t {
            out.extend(v);
        }
        std::fs::write(dir.join("model.safetensors"), out).unwrap();
    }

    /// The toy target with a real LM head matrix (`[V, H]`), readable by rows or only as a whole.
    struct HeadToy {
        w: Vec<f32>,
        rows: bool,
    }

    impl TextLm for HeadToy {
        type Sess = ToySess;
        fn new_session(&self) -> ToySess {
            ToySess::default()
        }
        fn hidden_size(&self) -> usize {
            H
        }
        fn n_layers(&self) -> usize {
            2
        }
        fn session_len(&self, s: &ToySess) -> usize {
            s.0.len()
        }
        fn forward_hidden_mm(&self, s: &mut ToySess, tokens: &[u32], mm: &[(usize, &[f32])]) -> Vec<f32> {
            Toy.forward_hidden_mm(s, tokens, mm)
        }
        fn logits(&self, hidden: &[f32], t: usize) -> Vec<f32> {
            Toy.logits(hidden, t)
        }
    }

    impl Target for HeadToy {
        fn forward_feats(
            &self,
            s: &mut ToySess,
            tokens: &[u32],
            mm: &[(usize, &[f32])],
            layers: &[usize],
            feats: &mut Vec<f32>,
        ) -> Vec<f32> {
            Toy.forward_feats(s, tokens, mm, layers, feats)
        }
        fn embed_row(&self, token: u32, out: &mut [f32]) {
            Toy.embed_row(token, out)
        }
        fn head_raw(&self, hidden: &[f32], t: usize) -> Vec<f32> {
            (0..t)
                .flat_map(|i| self.w.chunks(H).map(move |row| dot(row, &hidden[i * H..(i + 1) * H])))
                .collect()
        }
        fn head_rows(&self, tokens: &[u32], out: &mut [f32]) -> bool {
            for (&t, o) in tokens.iter().zip(out.chunks_mut(H)) {
                o.copy_from_slice(&self.w[t as usize * H..(t as usize + 1) * H]);
            }
            self.rows
        }
        fn vocab_size(&self) -> usize {
            V
        }
        fn truncate(&self, s: &mut ToySess, len: usize) {
            Toy.truncate(s, len)
        }
    }

    fn dspine(tag: &str, dflash: serde_json::Value) -> Result<(ModelFiles, DsparkConfig)> {
        let dir = crate::testdir::path(&format!("dspine-test-{tag}"));
        toy_dspine_draft(&dir, dflash, 9);
        let r = (|| Ok((ModelFiles::open(&dir, true)?, load_config(&dir)?)))();
        std::fs::remove_dir_all(&dir).ok();
        r
    }

    /// DSpine: the config is recognised (and other bridge variants refused), every slot keeps
    /// the top candidates of the parallel pass, the first slot's refinement (whose sender is the
    /// anchor, exactly what the block's own last write used) reproduces the parallel pass, later
    /// slots depend on the token chosen before them, and reading the head by rows or as a whole
    /// gives the same scores.
    #[test]
    fn dspine_bridge_and_refinement() {
        let (files, cfg) = dspine("ok", serde_json::json!({})).unwrap();
        assert_eq!(
            cfg.bridge,
            Some(BridgeConfig {
                code: 8,
                rank: 4,
                eps: 1e-6,
                top_k: 4
            })
        );
        assert!(!cfg.sample_from_anchor && cfg.causal == [true, true] && cfg.max_draft() == 3);
        for (tag, bad) in [
            ("terminal", serde_json::json!({"selected_prefix_terminal": true})),
            ("mode", serde_json::json!({"selected_prefix_feature_write_mode": "chained"})),
            ("layers", serde_json::json!({"selected_prefix_feature_layers": [2]})),
            ("decode", serde_json::json!({"selected_prefix_decode_mode": "parallel"})),
        ] {
            assert!(dspine(tag, bad).is_err(), "{tag}");
        }
        let dir = crate::testdir::path("dspine-test-load");
        toy_dspine_draft(&dir, serde_json::json!({}), 9);
        let d = Dspark::load(&dir, &files, H, V, Quant::Bf16).unwrap();
        std::fs::remove_dir_all(&dir).ok();

        let mut seed = 3u64;
        let w: Vec<f32> = (0..V * H)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5
            })
            .collect();
        let (by_rows, whole) = (HeadToy { w: w.clone(), rows: true }, HeadToy { w, rows: false });
        let mut sess = d.new_session();
        let mut ts = by_rows.new_session();
        let mut feats = Vec::new();
        by_rows.forward_feats(&mut ts, &[5, 9, 13, 2, 7], &[], &d.cfg.target_layers, &mut feats);
        d.inject(&mut sess, &feats, 5);
        let anchor = 11u32;

        // The parallel pass: the block's final states through the head.
        let hid = d.block(&by_rows, &sess, anchor, 4, None);
        let par = by_rows.head_raw(&hid[H..], 3);
        let (dl, drafts) = d.draft_logits(&by_rows, &mut sess.clone(), anchor, 3);
        let (dl2, drafts2) = d.draft_logits(&whole, &mut sess.clone(), anchor, 3);
        assert_eq!(drafts, drafts2);
        let mut moved = 0f32;
        for i in 0..3 {
            let (row, row2, p) = (&dl[i * V..(i + 1) * V], &dl2[i * V..(i + 1) * V], &par[i * V..(i + 1) * V]);
            let kept: Vec<usize> = (0..V).filter(|&t| row[t].is_finite()).collect();
            let mut top: Vec<usize> = (0..V).collect();
            top.sort_by(|a, b| p[*b].total_cmp(&p[*a]).then(a.cmp(b)));
            top.truncate(4);
            top.sort_unstable();
            assert_eq!(kept, top, "slot {i}: candidates");
            assert!(row.iter().all(|v| v.is_finite() || *v == f32::NEG_INFINITY));
            assert_eq!(
                drafts[i] as usize,
                *kept.iter().max_by(|a, b| row[**a].total_cmp(&row[**b])).unwrap()
            );
            for &t in &kept {
                assert!((row[t] - row2[t]).abs() < 1e-4, "slot {i}: rows vs whole head");
                if i == 0 {
                    assert!((row[t] - p[t]).abs() < 1e-3, "slot 0, token {t}: {} vs {}", row[t], p[t]);
                } else {
                    moved = moved.max((row[t] - p[t]).abs());
                }
            }
        }
        assert!(moved > 1e-2, "later slots do not depend on their sender ({moved})");

        // Another token before a slot changes that slot's scores (same candidates).
        let b = d.bridge.as_ref().unwrap();
        let mut st = BridgeState::default();
        d.block(&by_rows, &sess, anchor, 4, Some(&mut st));
        let score = |sender: u32| {
            let mut l = par[V..2 * V].to_vec();
            d.refine(&by_rows, b, &st, 2, sender, &mut l);
            l
        };
        let (a, c) = (score(drafts[0]), score((drafts[0] + 1) % V as u32));
        assert_eq!(&a, &dl[V..2 * V]);
        assert!(a.iter().zip(&c).any(|(x, y)| x.is_finite() && (x - y).abs() > 1e-3));
    }

    /// Speculative decoding with a DSpine draft gives the plain greedy tokens.
    #[test]
    fn greedy_dspine_matches_plain_decoding() {
        let toy = Toy;
        let (files, _) = dspine("greedy", serde_json::json!({})).unwrap();
        let dir = crate::testdir::path("dspine-test-greedy-load");
        toy_dspine_draft(&dir, serde_json::json!({}), 9);
        let d = Dspark::load(&dir, &files, H, V, Quant::Bf16).unwrap();
        std::fs::remove_dir_all(&dir).ok();
        let mut s = Sampler::new(0.0, 0, 1.0, 1);
        for prompt in [&[5u32, 9, 13, 2, 7][..], &[5, 9, 13, 2, 7, 11]] {
            let mut plain_s = toy.new_session();
            let hs = crate::generate::prefill(&toy, &mut plain_s, prompt, 2, &[]);
            let lg = toy.logits(&hs[hs.len() - H..], 1);
            let plain = crate::generate::decode(&toy, &mut plain_s, lg, &mut s, &[], 40, &mut |_| Flow::Continue).tokens;
            for k in 1..=3 {
                let mut dec = DsparkDecoder::new(
                    &toy,
                    &d,
                    DsparkOptions {
                        draft_tokens: k,
                        cost_aware: false,
                        fast_verify: false,
                        ..Default::default()
                    },
                );
                let lg = dec.prefill(prompt, 2);
                let spec = crate::generate::decode_rounds(&mut dec, &lg, &mut s, &[], 40, &mut |_| Flow::Continue);
                assert_eq!(spec.tokens, plain, "k = {k}");
                assert!(dec.stats.drafted > 0);
            }
        }
    }

    /// GLM-5.3 and GLM-5.4 (its streams read by slot: the looped layers once per cycle) with a
    /// DFlash-2 draft in Inferact's layout: a verification pass gives every token the bits of
    /// the one-token step, also after the session went back over a rejected draft, and greedy
    /// decoding through fixed blocks of drafts gives the plain greedy tokens.
    #[test]
    fn glm_dflash2_matches_plain_decoding() {
        use crate::glm5::{Glm5Model, tiny as glm};
        let bits = |v: &[f32]| -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() };
        // (A small vocabulary: the random draft is now and then right.)
        let vocab = 16usize;
        for looped in [false, true] {
            let dir = crate::testdir::path(&format!("dspark-glm-{looped}"));
            let _ = std::fs::remove_dir_all(&dir);
            let cfg = if looped {
                glm::tiny_checkpoint_with(&dir, false, 4, vocab, glm::tiny_loop_config())
            } else {
                glm::tiny_checkpoint_vocab(&dir, false, 4, vocab)
            };
            let files = ModelFiles::open(&dir, true).unwrap();
            let m = Glm5Model::load(cfg.clone(), &files, Quant::Bf16).unwrap();
            let slots = cfg.slots();
            // GLM-5.4: the second cycle's first slot (after the first's damp gate), the coda's
            // first and the final stream.
            let aux: Vec<usize> = if looped { vec![3, 5, slots] } else { vec![1, 2, slots] };
            let ddir = dir.join("draft");
            tiny::write_speculators_dflash2(&ddir, cfg.hidden_size, vocab, &aux, 8, 6, 11 + looped as u64);
            assert!(is_draft(&ddir));
            let dfiles = ModelFiles::open(&ddir, true).unwrap();
            let d = Dspark::load(&ddir, &dfiles, cfg.hidden_size, vocab, Quant::Bf16).unwrap();
            d.check_layers(slots).unwrap();
            assert!(d.check_layers(slots - 1).is_err());
            assert_eq!((d.cfg.target_layers.clone(), d.cfg.max_draft()), (aux.clone(), 7));
            assert!(d.cfg.dflash2.is_some() && !d.cfg.sample_from_anchor && d.cfg.causal.iter().all(|c| !c));
            let v = vocab as u32;
            let ids: Vec<u32> = (0..37).map(|i| (i * 5 + 3) % v).collect();
            // A verification pass of 8 tokens against 8 steps; back 5 and again.
            let tail = [3u32, 9, 1, 14, 2, 7, 7, 13];
            let mut a = m.new_session();
            m.forward_hidden(&mut a, &ids);
            let mut b = a.clone();
            let mut feats = Vec::new();
            let lg = m.forward_verify(&mut a, &tail, &aux, &mut feats, false);
            assert_eq!(feats.len(), tail.len() * aux.len() * cfg.hidden_size);
            let steps: Vec<Vec<u32>> = tail.iter().map(|&t| bits(&m.forward(&mut b, &[t]))).collect();
            for (i, s) in steps.iter().enumerate() {
                assert_eq!(&bits(&lg[i * vocab..(i + 1) * vocab]), s, "looped {looped}: row {i}");
            }
            Target::truncate(&m, &mut a, ids.len() + 3);
            let lg = m.forward_verify(&mut a, &tail[3..], &aux, &mut feats, false);
            for (i, s) in steps[3..].iter().enumerate() {
                assert_eq!(
                    &bits(&lg[i * vocab..(i + 1) * vocab]),
                    s,
                    "looped {looped}: row {} after going back",
                    i + 3
                );
            }
            // Greedy decoding: plain, and through blocks of 7 drafts and of 3.
            let mut sm = Sampler::new(0.0, 0, 1.0, 1);
            let mut p = m.new_session();
            let hs = crate::generate::prefill(&m, &mut p, &ids, 16, &[]);
            let lg = m.logits(&hs[hs.len() - cfg.hidden_size..], 1);
            let plain = crate::generate::decode(&m, &mut p, lg, &mut sm, &[], 48, &mut |_| Flow::Continue).tokens;
            for k in [7, 3] {
                let opts = DsparkOptions {
                    draft_tokens: k,
                    cost_aware: false,
                    fast_verify: false,
                    device: Some(false),
                    ..Default::default()
                };
                let mut dec = DsparkDecoder::new(&m, &d, opts);
                let lg = dec.prefill(&ids, 16);
                let spec = crate::generate::decode_rounds(&mut dec, &lg, &mut sm, &[], 48, &mut |_| Flow::Continue);
                assert_eq!(spec.tokens, plain, "looped {looped}, k = {k}");
                let st = &dec.stats;
                eprintln!(
                    "[looped {looped}, k = {k}: {} rounds, {} drafted, {} accepted]",
                    st.rounds, st.drafted, st.accepted
                );
                assert!(st.drafted > 0, "looped {looped}, k = {k}");
            }
            std::fs::remove_dir_all(&dir).ok();
        }
    }

    #[test]
    fn greedy_dspark_gqa_matches_plain_decoding() {
        let toy = Toy;
        // Two prompt lengths: the rounds then start at every phase of the toy's 4-periodic rule.
        let prompts: [&[u32]; 2] = [&[5, 9, 13, 2, 7], &[5, 9, 13, 2, 7, 11]];
        let mut s = Sampler::new(0.0, 0, 1.0, 1);
        let plain: Vec<Vec<u32>> = prompts
            .iter()
            .map(|prompt| {
                let mut plain_s = toy.new_session();
                let hs = crate::generate::prefill(&toy, &mut plain_s, prompt, 2, &[]);
                let lg = toy.logits(&hs[hs.len() - H..], 1);
                crate::generate::decode(&toy, &mut plain_s, lg, &mut s, &[], 40, &mut |_| Flow::Continue).tokens
            })
            .collect();
        for (i, (extra, max_draft)) in [
            (serde_json::json!({}), 3),
            (serde_json::json!({"architectures": ["DFlashDraftModel"]}), 2),
            (
                serde_json::json!({"layer_types": ["sliding_attention"], "sliding_window": 2, "use_sliding_window": true}),
                3,
            ),
        ]
        .into_iter()
        .enumerate()
        {
            let dir = crate::testdir::path(&format!("dspark-hf-test-{i}"));
            toy_hf_draft(&dir, extra, None);
            assert!(is_draft(&dir));
            let files = ModelFiles::open(&dir, true).unwrap();
            let d = Dspark::load(&dir, &files, H, V, Quant::Bf16).unwrap();
            std::fs::remove_dir_all(&dir).ok();
            assert_eq!(d.cfg.max_draft(), max_draft, "variant {i}");
            assert_eq!(d.cfg.target_layers, [1, 2]);
            if i == 2 {
                assert_eq!((d.cfg.windows[0], d.cfg.causal[0]), (2, true));
            }
            // Rounds that accepted no draft, some, and all, over the prompts and draft lengths.
            let (mut none, mut some, mut all) = (false, false, false);
            for (prompt, plain) in prompts.iter().zip(&plain) {
                for k in 1..=max_draft {
                    let mut dec = DsparkDecoder::new(
                        &toy,
                        &d,
                        DsparkOptions {
                            draft_tokens: k,
                            cost_aware: false,
                            fast_verify: false,
                            ..Default::default()
                        },
                    );
                    let lg = dec.prefill(prompt, 2);
                    let spec = crate::generate::decode_rounds(&mut dec, &lg, &mut s, &[], 40, &mut |_| Flow::Continue);
                    assert_eq!(&spec.tokens, plain, "variant {i}, k = {k}");
                    let dlen = dec.draft_session().len;
                    assert_eq!(dlen, dec.sess.0.len());
                    let st = &dec.stats;
                    assert!(st.accepted > 0, "variant {i}, k = {k}: {st:?}");
                    none |= st.per_round[0] > 0;
                    some |= st.per_round[1..k].iter().any(|&n| n > 0);
                    all |= st.per_round[k] > 0;
                }
            }
            assert!(
                none && some && all,
                "variant {i}: rounds with none / some / all drafts accepted: {none} {some} {all}"
            );
            // The confidence head (here sigmoid(1)) cuts every block before its first draft.
            let mut dec = DsparkDecoder::new(
                &toy,
                &d,
                DsparkOptions {
                    conf_min: 0.9,
                    fast_verify: false,
                    ..Default::default()
                },
            );
            let lg = dec.prefill(prompts[0], 2);
            let spec = crate::generate::decode_rounds(&mut dec, &lg, &mut s, &[], 40, &mut |_| Flow::Continue);
            assert_eq!(spec.tokens, plain[0]);
            assert_eq!(dec.stats.drafted, 0);
        }
    }

    /// Sampled DSpark decoding keeps the target's distribution: the frequencies of the first
    /// three sampled tokens match plain sampling's (the draft proposes `p + 1` chains, so some
    /// drafts are accepted, some rejected).
    #[test]
    fn sampled_dspark_keeps_the_target_distribution() {
        let dir = crate::testdir::path("dspark-hf-sample");
        toy_hf_draft(&dir, serde_json::json!({}), None);
        let files = ModelFiles::open(&dir, true).unwrap();
        let d = Dspark::load(&dir, &files, H, V, Quant::Bf16).unwrap();
        std::fs::remove_dir_all(&dir).ok();
        let toy = Toy;
        let prompt = [5u32, 9, 13];
        let n = 3000;
        let mut hist_plain = std::collections::HashMap::<(usize, u32), usize>::new();
        let mut hist_spec = hist_plain.clone();
        let (mut drafted, mut accepted) = (0, 0);
        for seed in 0..n {
            let mut s = Sampler::new(1.0, 0, 1.0, seed as u64 + 1);
            let mut ps = toy.new_session();
            let hs = crate::generate::prefill(&toy, &mut ps, &prompt, 4, &[]);
            let lg = toy.logits(&hs[hs.len() - H..], 1);
            let plain = crate::generate::decode(&toy, &mut ps, lg, &mut s, &[], 3, &mut |_| Flow::Continue);
            for (i, &t) in plain.tokens.iter().enumerate() {
                *hist_plain.entry((i, t)).or_default() += 1;
            }
            let mut s = Sampler::new(1.0, 0, 1.0, (seed + n) as u64 + 1);
            // (Every round drafts: the cost-aware policy starts with plain rounds.)
            let opts = DsparkOptions {
                cost_aware: false,
                ..DsparkOptions::default()
            };
            let mut dec = DsparkDecoder::new(&toy, &d, opts);
            let lg = dec.prefill(&prompt, 4);
            let spec = crate::generate::decode_rounds(&mut dec, &lg, &mut s, &[], 3, &mut |_| Flow::Continue);
            assert_eq!(spec.tokens.len(), 3);
            for (i, &t) in spec.tokens.iter().enumerate() {
                *hist_spec.entry((i, t)).or_default() += 1;
            }
            drafted += dec.stats.drafted;
            accepted += dec.stats.accepted;
        }
        assert!(accepted > 0 && accepted < drafted, "{accepted} / {drafted}");
        for (k, &c) in hist_plain.iter().chain(hist_spec.iter()) {
            let a = *hist_plain.get(k).unwrap_or(&0) as f64 / n as f64;
            let b = *hist_spec.get(k).unwrap_or(&0) as f64 / n as f64;
            assert!((a - b).abs() < 0.035, "token {k:?}: plain {a} vs DSpark {b} ({c})");
        }
    }

    /// Sampled DSpark decoding gives the tokens plain decoding samples with the same seed,
    /// whatever the rounds drafted: fixed lengths and cost-aware ones (which follow measured
    /// times), a Markov-head draft and a DSpine one, with and without prompt lookup in the
    /// rounds, with top-k / top-p cuts and a repetition penalty. Every token takes one draw of
    /// the generator, the one plain decoding takes there; the drafts are drawn with uniforms
    /// that are peeked, not taken.
    #[test]
    fn sampled_dspark_matches_plain_decoding() {
        let toy = Toy;
        let tmp = |tag: &str| crate::testdir::path(&format!("dspark-seeded-{tag}"));
        let dir = tmp("hf");
        toy_hf_draft(&dir, serde_json::json!({}), None);
        let hf_files = ModelFiles::open(&dir, true).unwrap();
        let hf = Dspark::load(&dir, &hf_files, H, V, Quant::Bf16).unwrap();
        std::fs::remove_dir_all(&dir).ok();
        let (spine_files, _) = dspine("seeded", serde_json::json!({})).unwrap();
        let dir = tmp("spine");
        toy_dspine_draft(&dir, serde_json::json!({}), 9);
        let spine = Dspark::load(&dir, &spine_files, H, V, Quant::Bf16).unwrap();
        std::fs::remove_dir_all(&dir).ok();
        // (A prompt that repeats itself, so that prompt lookup drafts too.)
        let prompt: Vec<u32> = [5u32, 9, 13, 2, 7, 11].into_iter().cycle().take(15).collect();
        let samplers: [&dyn Fn(u64) -> Sampler; 3] = [
            &|seed| Sampler::new(0.4, 0, 1.0, seed),
            &|seed| Sampler::new(0.7, 8, 0.9, seed),
            &|seed| Sampler::new(0.4, 0, 1.0, seed).with_repetition_penalty(1.1),
        ];
        let (mut drafted, mut accepted) = (0, 0);
        for (name, d) in [("markov", &hf), ("dspine", &spine)] {
            for (i, sampler) in samplers.iter().enumerate() {
                for seed in 1..5 {
                    let mut ps = toy.new_session();
                    let hs = crate::generate::prefill(&toy, &mut ps, &prompt, 4, &[]);
                    let lg = toy.logits(&hs[hs.len() - H..], 1);
                    let want = crate::generate::decode(&toy, &mut ps, lg, &mut sampler(seed), &[], 60, &mut |_| Flow::Continue).tokens;
                    // Draft lengths: fixed ones, then cost-aware rounds (0: the whole block).
                    for (k, cost_aware, lookup) in [
                        (1, false, false),
                        (2, false, false),
                        (3, false, true),
                        (0, true, false),
                        (0, true, true),
                    ] {
                        let mut dec = DsparkDecoder::new(
                            &toy,
                            d,
                            DsparkOptions {
                                draft_tokens: if k == 0 { usize::MAX } else { k },
                                cost_aware,
                                ..Default::default()
                            },
                        );
                        if lookup {
                            dec.lookup = Some(crate::lookup::Lookup::new(Default::default()));
                        }
                        let lg = dec.prefill(&prompt, 4);
                        let mut s = sampler(seed);
                        let got = crate::generate::decode_rounds(&mut dec, &lg, &mut s, &[], 60, &mut |_| Flow::Continue);
                        let case = format!("{name}, sampler {i}, seed {seed}, k {k}, cost-aware {cost_aware}, lookup {lookup}");
                        assert_eq!(got.tokens, want, "{case}");
                        // (The generator is where plain decoding left it: the next draw too.)
                        if !cost_aware && !lookup {
                            drafted += dec.stats.drafted;
                            accepted += dec.stats.accepted;
                        }
                    }
                }
            }
        }
        // (The test would pass trivially without drafts, or with none rejected.)
        assert!(accepted > 0 && accepted < drafted, "{accepted} accepted of {drafted}");
    }

    /// The cost-aware policy: drafts the measured rates favour, plain steps (with ever rarer
    /// probes) where drafting loses, and per block the most profitable verification length.
    #[test]
    fn adaptive_policy() {
        let mut a = Adaptive::default();
        // Two plain rounds, two short draft rounds to measure, then the rates decide.
        assert_eq!(a.choose(7), 0);
        a.record(&[], 0, 0, 1, 0.0, 0.010);
        assert_eq!(a.choose(7), 0);
        a.record(&[], 0, 0, 1, 0.0, 0.010);
        assert_eq!(a.choose(7), 3);
        a.record(&[0.99; 3], 3, 3, 4, 0.006, 0.014);
        assert_eq!(a.choose(7), 3);
        a.record(&[0.99; 3], 3, 3, 4, 0.006, 0.014);
        // 4 tokens in 20 ms beats 1 in 10 ms: the whole block from now on.
        assert_eq!(a.choose(7), 7);
        // Verification costs 10 ms plus 10 ms per draft: confident drafts are all verified, a
        // block whose drafts are all unlikely is not verified at all.
        a.verify = (0..=7).map(|k| (0.010 + 0.010 * k as f64, 2)).collect();
        assert_eq!(a.cut(&[0.999; 7], 0.010), 7);
        assert_eq!(a.cut(&[0.05; 7], 0.010), 0);
        assert_eq!(a.cut(&[0.999, 0.999, 0.05, 0.999, 0.999, 0.999, 0.999], 0.010), 2);
        // Draft rounds that lose: plain steps, with probes as rare as keeps their expected loss
        // (a draft round's time beyond the plain time of its token: 80 ms, then 58) within 2%
        // of the plain steps' time, at most every 256 steps, and at most every 16 per draft round
        // measured (a loss measured on two rounds is no reason to stop looking).
        // (Costs at which a round of accepted drafts would win: 7 drafts verified in 30 ms.)
        let probes_of = |first: (f64, f64), probe: (f64, f64)| {
            let mut a = Adaptive::default();
            for _ in 0..2 {
                a.choose(7);
                a.record(&[0.5; 7], 7, 0, 1, first.0, first.1);
            }
            for _ in 0..2 {
                a.choose(7);
                a.record(&[], 0, 0, 1, 0.0, 0.010);
            }
            let mut drafts = Vec::new();
            for r in 0..600 {
                let k = a.choose(7);
                if k > 0 {
                    drafts.push(r);
                    a.record(&[0.5; 7], 1, 0, 1, probe.0, probe.1);
                } else {
                    a.record(&[], 0, 0, 1, 0.0, 0.010);
                }
            }
            drafts
        };
        let drafts = probes_of((0.010, 0.030), (0.010, 0.020));
        assert_eq!(drafts[0], 30, "probes at {drafts:?}");
        let gaps: Vec<usize> = drafts.windows(2).map(|w| w[1] - w[0]).collect();
        assert!(gaps.windows(2).all(|g| g[1] >= g[0]) && drafts.len() < 20, "probes at {drafts:?}");
        // Where no round could win (a draft pass and every draft's row cost a step each, the
        // whole block 80 ms), none after the first.
        let drafts = probes_of((0.010, 0.080), (0.010, 0.020));
        assert!(drafts.is_empty(), "probes at {drafts:?}");
        // Draft rounds that lose little are probed often.
        let mut a = Adaptive::default();
        for _ in 0..2 {
            a.choose(7);
            a.record(&[0.5; 7], 7, 0, 2, 0.002, 0.019);
        }
        for _ in 0..2 {
            a.choose(7);
            a.record(&[], 0, 0, 1, 0.0, 0.010);
        }
        let probes = (0..100)
            .filter(|_| {
                let k = a.choose(7);
                a.record(&[], 0, 0, 1, 0.0, 0.010);
                k > 0
            })
            .count();
        assert!(probes >= 8, "{probes} probes");
        // A probe takes a longer block where its verification is priced as about a probe's:
        // Metal's fast kernels, not CUDA's exact sweeps.
        use crate::spec_cost::{CostPrior, VerifyBackend};
        for (backend, k) in [(VerifyBackend::MetalFast, 7), (VerifyBackend::Cuda, 3)] {
            let mut a = Adaptive {
                prior: CostPrior::new(backend),
                ..Adaptive::default()
            };
            for _ in 0..2 {
                assert_eq!(a.choose(7), 0);
                a.record(&[], 0, 0, 1, 0.0, 0.010);
            }
            assert_eq!(a.choose(7), k, "{backend:?}");
        }
    }

    /// Greedy DSpark decoding with the cost-aware policy (rounds with and without drafts, blocks
    /// cut by the calibrated estimate) gives the plain greedy tokens.
    #[test]
    fn cost_aware_dspark_matches_plain_decoding() {
        let dir = crate::testdir::path("dspark-hf-adaptive");
        toy_hf_draft(&dir, serde_json::json!({}), Some(7));
        let files = ModelFiles::open(&dir, true).unwrap();
        let d = Dspark::load(&dir, &files, H, V, Quant::Bf16).unwrap();
        std::fs::remove_dir_all(&dir).ok();
        let toy = Toy;
        let prompt = [5u32, 9, 13, 2, 7];
        let mut s = Sampler::new(0.0, 0, 1.0, 1);
        let mut ps = toy.new_session();
        let hs = crate::generate::prefill(&toy, &mut ps, &prompt, 2, &[]);
        let lg = toy.logits(&hs[hs.len() - H..], 1);
        let plain = crate::generate::decode(&toy, &mut ps, lg, &mut s, &[], 120, &mut |_| Flow::Continue).tokens;
        let mut dec = DsparkDecoder::new(&toy, &d, DsparkOptions::default());
        let lg = dec.prefill(&prompt, 2);
        let spec = crate::generate::decode_rounds(&mut dec, &lg, &mut s, &[], 120, &mut |_| Flow::Continue);
        assert_eq!(spec.tokens, plain);
        let dlen = dec.draft_session().len;
        assert_eq!(dlen, dec.sess.0.len());
    }

    /// A filter whose mask depends on the token before: forbids the tokens congruent to it
    /// modulo 3.
    #[derive(Clone)]
    struct NotLikeLast(u32);
    impl crate::sampler::TokenFilter for NotLikeLast {
        fn mask(&mut self, logits: &mut [f32]) {
            for (i, l) in logits.iter_mut().enumerate() {
                if i as u32 % 3 == self.0 % 3 {
                    *l = f32::NEG_INFINITY;
                }
            }
        }
        fn accept(&mut self, token: u32) {
            self.0 = token;
        }
        fn fork(&self) -> Box<dyn crate::sampler::TokenFilter> {
            Box::new(self.clone())
        }
        fn complete(&self) -> bool {
            true
        }
    }

    /// With a filter and a log-probability record on the sampler (constrained decoding), DSpark
    /// rounds give the tokens and the record of plain decoding under the same filter: drafts are
    /// drawn under the filter's forked state and verification masks every position.
    #[test]
    fn guided_dspark_matches_guided_plain_decoding() {
        let dir = crate::testdir::path("dspark-hf-guided");
        toy_hf_draft(&dir, serde_json::json!({}), Some(7));
        let files = ModelFiles::open(&dir, true).unwrap();
        let d = Dspark::load(&dir, &files, H, V, Quant::Bf16).unwrap();
        std::fs::remove_dir_all(&dir).ok();
        let toy = Toy;
        let prompt = [5u32, 9, 13, 2, 7];
        let guided = || {
            let mut s = Sampler::new(0.0, 0, 1.0, 1);
            let log = s.set_guide(Some(Box::new(NotLikeLast(7))), Some(2));
            (s, log)
        };
        let run_plain = |s: &mut Sampler| {
            let mut ps = toy.new_session();
            let hs = crate::generate::prefill(&toy, &mut ps, &prompt, 2, &[]);
            let lg = toy.logits(&hs[hs.len() - H..], 1);
            crate::generate::decode(&toy, &mut ps, lg, s, &[], 120, &mut |_| Flow::Continue).tokens
        };
        let (mut s, want_log) = guided();
        let plain = run_plain(&mut s);
        assert_eq!(s.take_guide().unwrap().tokens, plain);
        assert!(plain.windows(2).all(|w| w[0] % 3 != w[1] % 3) && plain[0] % 3 != 1);
        assert_ne!(plain, run_plain(&mut Sampler::new(0.0, 0, 1.0, 1)), "the filter changes the reply");
        for cost_aware in [false, true] {
            let (mut s, log) = guided();
            let opts = DsparkOptions {
                cost_aware,
                ..Default::default()
            };
            let mut dec = DsparkDecoder::new(&toy, &d, opts);
            let lg = dec.prefill(&prompt, 2);
            let spec = crate::generate::decode_rounds(&mut dec, &lg, &mut s, &[], 120, &mut |_| Flow::Continue);
            assert_eq!(spec.tokens, plain, "cost_aware {cost_aware}");
            assert_eq!(s.take_guide().unwrap().tokens, plain, "every committed token reached the guide");
            assert_eq!(*log.lock().unwrap(), *want_log.lock().unwrap());
            if !cost_aware {
                assert!(dec.stats.drafted > 0, "{:?}", dec.stats);
            }
        }
    }

    /// Finding a draft: names of cached and GGUF models, the known drafts in the download cache,
    /// GGUF draft repositories.
    /// A default DeepSeek V4 draft is for a target in memory or one whose streamed experts are
    /// mostly cached.
    #[test]
    fn ds4_default_draft_follows_the_part_cache() {
        use crate::stream::StreamPlan;
        assert!(ds4_default_draft_pays(None, true));
        let plan = |part_bytes: u64, part_cache_bytes: u64| StreamPlan {
            part_bytes,
            part_cache_bytes,
            ..StreamPlan::default()
        };
        // No on-demand parts (dense units only): nothing a draft's verification reads more of.
        assert!(ds4_default_draft_pays(Some(&plan(0, 0)), true));
        // DeepSeek-V4.1-Flash-1214 AD-MXFP4 with a 72 GB budget: 22% of the experts.
        let p = plan(289_530_000_000, 63_350_000_000);
        assert!((p.part_cache_share() - 0.2188).abs() < 1e-3);
        assert!(!ds4_default_draft_pays(Some(&p), true));
        assert!(ds4_default_draft_pays(Some(&p), false));
        assert!(ds4_default_draft_pays(Some(&plan(100, 50)), true));
        assert!(ds4_default_draft_pays(Some(&plan(100, 400)), true));
        assert_eq!(plan(100, 400).part_cache_share(), 1.0);
    }

    #[test]
    fn draft_discovery() {
        assert!(["Q8_0", "q4_k_m", "IQ4_XS", "BF16", "UD"].iter().all(|t| is_quant_tag(t)));
        assert!(!["Qwen3", "8B", "it", "Instruct", "Q"].iter().any(|t| is_quant_tag(t)));
        let root = crate::testdir::path("dspark-find");
        let model = root.join("Qwen--Qwen3-4B-oxinfer-q4");
        std::fs::create_dir_all(&model).unwrap();
        let gguf_dir = root.join("Qwen--Qwen3-8B-GGUF");
        std::fs::create_dir_all(&gguf_dir).unwrap();
        let gguf = gguf_dir.join("Qwen3-8B-Q8_0.gguf");
        std::fs::write(&gguf, b"GGUF\x03\0\0\0").unwrap();
        assert_eq!(model_names(&gguf), ["Qwen3-8B", "Qwen3-8B"]);
        assert_eq!(auto_repo(&gguf), Some("deepseek-ai/dspark_qwen3_8b_block7"));
        assert_eq!(auto_repo(&model), Some("deepseek-ai/dspark_qwen3_4b_block7"));
        assert!(draft_for(&model).is_none());
        // The known draft in the cache: found, and the default the table says.
        let draft = root.join("deepseek-ai--dspark_qwen3_4b_block7");
        toy_hf_draft(&draft, serde_json::json!({}), None);
        assert_eq!(draft_for(&model).as_deref(), Some(draft.as_path()));
        let def = KNOWN
            .iter()
            .any(|k| k.1 == "deepseek-ai/dspark_qwen3_4b_block7" && k.2 == ByDefault::Yes);
        assert_eq!(default_draft(&model).is_some(), def);
        assert_eq!(draft_in(&draft).as_deref(), Some(draft.as_path()));
        std::fs::remove_dir_all(&root).ok();
    }
}
