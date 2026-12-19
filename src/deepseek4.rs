//! DeepSeek V4 (`deepseek_v4`: DeepSeek-V4-Flash, 284B with 13B active, and DeepSeek-V4-Pro) text
//! model, as DeepSeek's own inference code (`inference/model.py` of the checkpoint):
//!
//! - Manifold-constrained hyper-connections (mHC): the residual stream is `hc_mult` (4) copies of
//!   the hidden state. Before the attention and before the MoE, a projection of the RMS-scaled
//!   copies gives per-token mixing weights: `pre` (sigmoid) collapses the copies into the block's
//!   input, `post` (twice a sigmoid) spreads the block's output over them, and `comb` (a softmax
//!   made doubly stochastic by Sinkhorn iterations) mixes the copies into each other. A last
//!   collapse (`hc_head`) feeds the final norm.
//! - Attention: one shared key / value head (MQA, the keys are the values) of `head_dim` (512);
//!   queries through a LoRA (`wq_a`, RMS norm, `wq_b`) and a weightless RMS norm per head; RoPE on
//!   the last `qk_rope_head_dim` (64) dimensions (interleaved pairs), undone on the attention
//!   output at the query's position; a learned sink logit per head in the softmax; the output
//!   projected per group of heads (`wo_a`) then mixed (`wo_b`).
//! - Every layer attends to a sliding window of raw keys (128 positions, itself included).
//!   Layers with a compression rate `r` add pooled keys: every `r` tokens become one key (a per
//!   channel softmax over learned gates plus a position bias weighs their projections; RMS norm;
//!   RoPE at the window's first position), visible once the window is complete. Rate 4 ("CSA")
//!   pools overlapping windows of 8 (two series of 4) and a lightning indexer (`index_n_heads` of
//!   `index_head_dim` on its own pooled keys, scores `sum_h w_h relu(q_h . k)`) chooses the
//!   `index_topk` best per query; other rates ("HCA", 128 in the release) attend to all. Compressed
//!   layers rotate with `compress_rope_theta` and YaRN (no magnitude scaling), window-only layers
//!   with plain RoPE.
//! - MoE on every layer: routed SiLU experts with clamped inputs (`swiglu_limit`) scored by
//!   `sqrt(softplus(logit))`; the first `num_hash_layers` take their experts from a token-id table
//!   (`tid2eid`), the others the top-k of score plus a selection bias; weights renormalized and
//!   scaled; one shared expert.
//!
//! The reference's quantization-aware-training simulations (FP8 rounding of the cached keys, FP4
//! of the indexer's queries and keys, the Hadamard rotation before them) are left out, as
//! transformers and llama.cpp do (the rotation alone changes no dot product).
//!
//! Checkpoints: DeepSeek's naming (`layers.N.attn.wq_a.weight`, `layers.N.ffn.experts.E.w1.weight`,
//! ...; float tensors; the experts are renamed `gate_proj` / `down_proj` / `up_proj` on open,
//! `native_name`) and llama.cpp GGUF files (`deepseek4`, named onto the same by `gguf_name`).
//! The model's DSpark draft is in [`crate::dspark`].
//!
//! Runtime interventions ([`crate::intervene`]). The residual stream is the `hc_mult` copies, and
//! "the residual" at a point is their mean (what a DSpark draft reads too): residual point `2l`
//! is the stream entering layer `l` (`Block.forward`'s input; point 0: the embedding, repeated),
//! `2l + 1` the stream after the attention's `hc_post`, `2l + 2` the layer's output (after the
//! MoE's `hc_post`). Hooks go through [`crate::intervene::State::point_copies`]: reads (capture,
//! calibration, SAE encoding) see the mean, edits write to every copy so that the mean changes
//! as a single stream would (steering adds to each copy, ablation projects each copy, SAE
//! feature changes computed on the mean are added to each copy). Neurons are the input of `w2`
//! (`down_proj`) of the shared expert and of each routed expert, `silu(min(gate, limit)) *
//! clamp(up, -limit, limit)`, before the routing weight (the reference multiplies it in before
//! `w2`; `w2` has no bias, so that is the same edit of an activation scaled afterwards). Every
//! layer is a MoE: there is no dense MLP.

#[path = "ernie5.rs"]
mod ernie;
#[path = "deepseek4_tiny.rs"]
pub mod tiny;
#[path = "deepseek41.rs"]
mod v41;
pub use ernie::{ErnieMtpDecoder, ErnieMtpSession};
pub(crate) use ernie::{is_native as is_ernie, native_name as ernie_name};
pub(crate) use v41::{gguf_config as gguf_config_v41, gguf_name as gguf_name_v41};

use crate::config::DeepSeek4Config;
use crate::intervene::{NeuronHook, Target};
use crate::kernels::*;
use crate::model::{Lin, Quant, Table, linear, linear_multi, load_lin, table_quant};
use crate::moe::{Act, Experts, NeedExperts};
use crate::prof::{self, Cat};
use crate::safetensors::ModelFiles;
use anyhow::{Context, Result, bail};

/// Chunks of at least this many tokens run attention and the indexer as block GEMMs; shorter
/// ones (decode, speculative verification) per query, so a verified token gets the bits of a
/// one-token pass.
const GEMM_MIN: usize = 32;
/// Positions kept beyond what attention needs (raw keys, compressor rows), so a speculative round
/// can roll back.
const SLACK: usize = 64;

/// Whether `files` is a checkpoint in DeepSeek's naming.
pub(crate) fn is_native(files: &ModelFiles) -> bool {
    files.has("embed.weight") && files.has("layers.0.attn.wq_a.weight") && files.has("layers.0.hc_attn_fn")
}

/// The name of an expert projection of DeepSeek's naming as the loaders read it (`w1` ->
/// `gate_proj`, `w2` -> `down_proj`, `w3` -> `up_proj`, also for their `.scale`); None for other
/// tensors.
pub(crate) fn native_name(n: &str) -> Option<String> {
    let (head, tail) = n.rsplit_once('.')?;
    let (pre, w) = head.rsplit_once('.')?;
    if !(pre.contains(".ffn.experts.") || pre.ends_with(".ffn.shared_experts")) {
        return None;
    }
    let p = match w {
        "w1" => "gate_proj",
        "w2" => "down_proj",
        "w3" => "up_proj",
        _ => return None,
    };
    Some(format!("{pre}.{p}.{tail}"))
}

/// The DeepSeek-naming name and PyTorch-order shape of a llama.cpp `deepseek4` tensor (also the
/// stages of a `dflash` DSpark draft); `ne` is ggml's shape. None for tensors not read.
pub(crate) fn gguf_name(name: &str, ne: &[usize]) -> Option<(String, Vec<usize>)> {
    let mut shape: Vec<usize> = ne.iter().rev().copied().collect();
    let top = match name {
        "token_embd.weight" => Some("embed.weight"),
        "output.weight" => Some("head.weight"),
        "output_norm.weight" => Some("norm.weight"),
        "output_hc_fn.weight" => Some("hc_head_fn"),
        "output_hc_base.weight" => Some("hc_head_base"),
        "output_hc_scale.weight" => Some("hc_head_scale"),
        _ => None,
    };
    if let Some(t) = top {
        return Some((t.to_string(), shape));
    }
    let rest = name.strip_prefix("blk.")?;
    let (l, rest) = rest.split_once('.')?;
    let l: usize = l.parse().ok()?;
    let (base, _suffix) = rest.rsplit_once('.')?;
    let n = match base {
        "attn_norm" => "attn_norm.weight",
        "ffn_norm" => "ffn_norm.weight",
        "hc_attn_fn" => "hc_attn_fn",
        "hc_attn_base" => "hc_attn_base",
        "hc_attn_scale" => "hc_attn_scale",
        "hc_ffn_fn" => "hc_ffn_fn",
        "hc_ffn_base" => "hc_ffn_base",
        "hc_ffn_scale" => "hc_ffn_scale",
        "attn_sinks" => "attn.attn_sink",
        "attn_q_a" => "attn.wq_a.weight",
        "attn_q_a_norm" => "attn.q_norm.weight",
        "attn_q_b" => "attn.wq_b.weight",
        "attn_kv" => "attn.wkv.weight",
        "attn_kv_a_norm" | "attn_kv_norm" => "attn.kv_norm.weight",
        "attn_output_a" => {
            // [groups, o_lora, in] -> [groups * o_lora, in]: the same rows.
            if shape.len() == 3 {
                shape = vec![shape[0] * shape[1], shape[2]];
            }
            "attn.wo_a.weight"
        }
        "attn_output_b" => "attn.wo_b.weight",
        "attn_compressor_ape" => "attn.compressor.ape",
        "attn_compressor_kv" => "attn.compressor.wkv.weight",
        "attn_compressor_gate" => "attn.compressor.wgate.weight",
        "attn_compressor_norm" => "attn.compressor.norm.weight",
        "indexer.attn_q_b" => "attn.indexer.wq_b.weight",
        "indexer.proj" => "attn.indexer.weights_proj.weight",
        "indexer_compressor_ape" => "attn.indexer.compressor.ape",
        "indexer_compressor_kv" => "attn.indexer.compressor.wkv.weight",
        "indexer_compressor_gate" => "attn.indexer.compressor.wgate.weight",
        "indexer_compressor_norm" => "attn.indexer.compressor.norm.weight",
        "ffn_gate_inp" => "ffn.gate.weight",
        "exp_probs_b" => "ffn.gate.bias",
        "ffn_gate_tid2eid" => "ffn.gate.tid2eid",
        "ffn_gate_exps" => "ffn.experts.gate_proj",
        "ffn_up_exps" => "ffn.experts.up_proj",
        "ffn_down_exps" => "ffn.experts.down_proj",
        "ffn_gate_shexp" => "ffn.shared_experts.gate_proj.weight",
        "ffn_up_shexp" => "ffn.shared_experts.up_proj.weight",
        "ffn_down_shexp" => "ffn.shared_experts.down_proj.weight",
        _ => return None,
    };
    Some((format!("layers.{l}.{n}"), shape))
}

/// Weight streaming for a checkpoint that does not fit in memory: a page-cache budget of 70% of
/// RAM (the dense weights stay resident, the rest caches recently routed experts).
pub fn default_stream() -> crate::stream::StreamOptions {
    crate::mistral4::default_stream()
}

/// The smallest prefill chunk of a streamed checkpoint. A chunk of 256 tokens routes to nearly
/// all the experts of every layer, so each one reads them again (V4.1 IQ1_M: ~50 GB per chunk);
/// at 2048 about half of them are still in the page cache from the chunk before (beyond, every
/// chunk reads all of them: the experts outgrow the cache and are read in a cycle). Measured on
/// V4.1, an 8k-token prompt: 2048 as fast as 8192 with 6.6 GB of peak memory instead of 17.
pub const STREAM_PREFILL_CHUNK: usize = 2048;

/// Whether a checkpoint of `bytes` is too big to hold in memory (over 60% of RAM).
pub fn too_big(bytes: u64) -> bool {
    crate::mistral4::too_big(bytes)
}

/// The shared expert (run with the routed ones: `moe::Shared`, with DeepSeek's SwiGLU clamp
/// `silu(min(g, limit)) * clamp(u, -limit, limit)` when `limit` > 0).
pub(crate) struct Mlp<'a> {
    gate: Lin<'a>,
    up: Lin<'a>,
    down: Lin<'a>,
    inter: usize,
    limit: f32,
}

impl Mlp<'_> {
    fn bytes(&self) -> usize {
        self.gate.bytes() + self.up.bytes() + self.down.bytes()
    }
}

/// A hyper-connection mixer: `f` `[(2 + hc) * hc, hc * H]` (or `[hc, hc * H]` for the head),
/// `base`, and the `pre` / `post` / `comb` scales.
pub(crate) struct Hc {
    pub(crate) f: Vec<f32>,
    pub(crate) base: Vec<f32>,
    pub(crate) scale: Vec<f32>,
}

/// Pools `r` tokens (two overlapping series of `r` with `overlap`) into one key of `d`.
pub(crate) struct Compressor<'a> {
    wkv: Lin<'a>,   // [coff * d, H]
    wgate: Lin<'a>, // [coff * d, H]
    ape: Vec<f32>,  // [r, coff * d]
    norm: Vec<f32>, // [d]
    ratio: usize,
    d: usize,
}

impl Compressor<'_> {
    fn overlap(&self) -> bool {
        self.ratio == 4
    }
    /// Width of a projected row: both series with `overlap`.
    fn width(&self) -> usize {
        if self.overlap() { 2 * self.d } else { self.d }
    }
}

pub(crate) struct Indexer<'a> {
    wq: Lin<'a>,   // [heads * dim, q_lora]
    proj: Lin<'a>, // [heads, H]
    comp: Compressor<'a>,
}

pub(crate) struct Attn<'a> {
    wq_a: Lin<'a>, // [q_lora, H]
    q_norm: Vec<f32>,
    wq_b: Lin<'a>, // [heads * hd, q_lora]
    wkv: Lin<'a>,  // [hd, H]
    kv_norm: Vec<f32>,
    /// Per group of heads `[o_lora, heads * hd / groups]`.
    wo_a: Vec<Lin<'a>>,
    wo_b: Lin<'a>, // [H, groups * o_lora]
    sink: Vec<f32>,
    comp: Option<Compressor<'a>>,
    indexer: Option<Indexer<'a>>,
}

/// How a MoE layer picks its experts.
pub(crate) enum Pick {
    /// `tid2eid`: the experts of each token id (`[vocab, k]`).
    Hash(Vec<u32>),
    /// The top-k of score plus this bias.
    Score(Option<Vec<f32>>),
}

/// A router's weights (`[n_exp, H]`): f32, or a checkpoint's bf16 values read in place (half the
/// bytes a decode step reads; the dot products are bit for bit those of the f32 copy).
pub(crate) enum RouterW<'a> {
    F32(Vec<f32>),
    Bf16(&'a [u16]),
}

impl RouterW<'_> {
    /// `dot(row e, x)` (`h` values a row).
    #[inline]
    pub(crate) fn dot_row(&self, e: usize, h: usize, x: &[f32]) -> f32 {
        match self {
            RouterW::F32(w) => dot(&w[e * h..(e + 1) * h], x),
            RouterW::Bf16(w) => crate::kernels::dot_bf16_exact(&w[e * h..(e + 1) * h], x),
        }
    }
    /// The weights as f32 (a copy of bf16 ones).
    pub(crate) fn f32(&self) -> std::borrow::Cow<'_, [f32]> {
        match self {
            RouterW::F32(w) => std::borrow::Cow::Borrowed(&w[..]),
            RouterW::Bf16(w) => std::borrow::Cow::Owned(w.iter().map(|&v| crate::kernels::bf16_to_f32(v)).collect()),
        }
    }
}

pub(crate) struct Moe<'a> {
    pub(crate) router: RouterW<'a>,
    pick: Pick,
    /// V4.1: the selection bias of the tokens of an image span (`gate.bias_vl`).
    bias_vl: Option<Vec<f32>>,
    pub(crate) experts: Experts<'a>,
    shared: Mlp<'a>,
}

pub(crate) struct Layer<'a> {
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    hc_attn: Hc,
    hc_ffn: Hc,
    pub(crate) attn: Attn<'a>,
    pub(crate) moe: Moe<'a>,
    ratio: usize,
}

/// The compressed keys of one layer (or of its indexer) and the projected rows of the tokens of
/// the windows still needed (`kv`, `sc`: gate logits plus the position bias, `width` each).
#[derive(Clone, Default)]
struct CompState {
    keys: Vec<f32>,
    n: usize,
    kv: Vec<f32>,
    sc: Vec<f32>,
    rows_start: usize,
    d: usize,
    width: usize,
    ratio: usize,
}

impl CompState {
    fn rows(&self) -> usize {
        self.kv.len() / self.width.max(1)
    }
    fn truncate(&mut self, pos: usize) {
        let n = pos / self.ratio;
        if n < self.n {
            self.n = n;
            self.keys.truncate(n * self.d);
        }
        if pos < self.rows_start + self.rows() {
            assert!(pos >= self.rows_start, "rollback beyond the kept compressor rows");
            let keep = (pos - self.rows_start) * self.width;
            self.kv.truncate(keep);
            self.sc.truncate(keep);
        }
    }
    /// Drops rows no window can need again (with room for a rollback of [`SLACK`] tokens).
    fn trim(&mut self, pos: usize) {
        let r = self.ratio;
        let keep_from = (pos.saturating_sub(SLACK) / r).saturating_sub(1) * r;
        if keep_from >= self.rows_start + 2 * SLACK {
            let drop = (keep_from - self.rows_start) * self.width;
            self.kv.drain(..drop);
            self.sc.drain(..drop);
            self.rows_start = keep_from;
        }
    }
}

#[derive(Clone, Default)]
struct LayerState {
    /// Normed, rotated key rows `[hd]` of positions `raw_start..`.
    raw: Vec<f32>,
    raw_start: usize,
    comp: Option<CompState>,
    idx: Option<CompState>,
}

/// Decoding state: per layer the recent raw keys, the compressed keys and the compressors'
/// pending rows; the position.
#[derive(Clone)]
pub struct DeepSeek4Session {
    layers: Vec<LayerState>,
    hd: usize,
    window: usize,
    pub pos: usize,
    /// V4.1: the engram id (compressed token id, -1 inside an image span) of every position.
    eng: Vec<i32>,
    /// Runtime interventions ([`crate::intervene`]).
    pub iv: crate::intervene::State,
    /// V4.1 GPU decoding: the device copies of the caches, and the positions they may still
    /// hold (a rollback lowers it).
    #[cfg_attr(
        not(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64")),
        allow(dead_code)
    )]
    gpu: crate::gpu::decode::Slot,
    gpu_kept: usize,
    /// Where the prompt ends one of whose passes took the CPU's exact kernels beside an
    /// accelerator (`DeepSeek4Model::exact_pass`): its later passes take them as that one
    /// did, whatever their length.
    exact_to: usize,
    /// Checkpoints of earlier positions, lowest first ([`DeepSeek4Session::checkpoint`]; shared
    /// by the session's copies).
    checkpoints: Vec<std::sync::Arc<Checkpoint>>,
}

/// Most positions a session goes back without a checkpoint ([`DeepSeek4Session::truncate`]): the
/// raw keys and the compressors' rows are kept that far beyond what attention needs.
pub const ROLLBACK: usize = SLACK;

/// What a session cannot rebuild of an earlier position once it has gone further: per layer the
/// window's raw keys and the compressors' pending rows as they were there (the compressed keys
/// only grow, so their count is enough). See [`DeepSeek4Session::checkpoint`].
pub(crate) struct Checkpoint {
    pos: usize,
    layers: Vec<LayerMark>,
}

struct LayerMark {
    raw: Vec<f32>,
    raw_start: usize,
    comp: Option<CompMark>,
    idx: Option<CompMark>,
}

struct CompMark {
    n: usize,
    kv: Vec<f32>,
    sc: Vec<f32>,
    rows_start: usize,
}

impl CompMark {
    fn of(c: &CompState) -> Self {
        Self {
            n: c.n,
            kv: c.kv.clone(),
            sc: c.sc.clone(),
            rows_start: c.rows_start,
        }
    }
    fn restore(&self, c: &mut CompState) {
        c.keys.truncate(self.n * c.d);
        c.n = self.n;
        c.kv.clone_from(&self.kv);
        c.sc.clone_from(&self.sc);
        c.rows_start = self.rows_start;
    }
}

impl DeepSeek4Session {
    /// Bytes of host memory its caches hold (the raw and compressed keys, the compressors' rows;
    /// device copies are not counted).
    pub fn cache_bytes(&self) -> usize {
        let comp = |c: &Option<CompState>| c.as_ref().map_or(0, |c| c.keys.capacity() + c.kv.capacity() + c.sc.capacity());
        let f: usize = self.layers.iter().map(|l| l.raw.capacity() + comp(&l.comp) + comp(&l.idx)).sum();
        f * 4 + self.eng.capacity() * 4
    }

    /// Drops cached positions at or beyond `pos` (at most [`ROLLBACK`] back, else to a
    /// checkpoint with [`DeepSeek4Session::cut_to`]).
    pub fn truncate(&mut self, pos: usize) {
        if pos >= self.pos {
            return;
        }
        self.checkpoints.retain(|c| c.pos <= pos);
        for st in &mut self.layers {
            assert!(pos >= st.raw_start, "rollback beyond the kept raw keys");
            st.raw.truncate((pos - st.raw_start) * self.hd);
            for c in [&mut st.comp, &mut st.idx].into_iter().flatten() {
                c.truncate(pos);
            }
        }
        self.eng.truncate(pos);
        self.pos = pos;
        self.gpu_kept = self.gpu_kept.min(pos);
        self.exact_to = self.exact_to.min(pos);
    }

    /// Takes a `Checkpoint` of the current position (none when there is one already or `max`
    /// is 0), keeping at most `max`: past that the lowest one (a shared prefix, say) and the
    /// newest stay, the second lowest goes. Each holds the window's raw keys and the
    /// compressors' pending rows of every layer (DeepSeek-V4.1-Flash: about 22 MB).
    pub fn checkpoint(&mut self, max: usize) {
        let pos = self.pos;
        if max == 0 || pos == 0 || self.has_checkpoint(pos) {
            return;
        }
        let layers = self
            .layers
            .iter()
            .map(|st| LayerMark {
                raw: st.raw.clone(),
                raw_start: st.raw_start,
                comp: st.comp.as_ref().map(CompMark::of),
                idx: st.idx.as_ref().map(CompMark::of),
            })
            .collect();
        let cp = std::sync::Arc::new(Checkpoint { pos, layers });
        if std::env::var_os("OXINFER_DEBUG").is_some() {
            let floats: usize = cp
                .layers
                .iter()
                .map(|l| {
                    l.raw.len()
                        + [&l.comp, &l.idx]
                            .into_iter()
                            .flatten()
                            .map(|c| c.kv.len() + c.sc.len())
                            .sum::<usize>()
                })
                .sum();
            eprintln!("[DeepSeek V4: checkpoint of position {pos}, {:.1} MB]", floats as f64 * 4e-6);
        }
        let at = self.checkpoints.partition_point(|c| c.pos < pos);
        self.checkpoints.insert(at, cp);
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
    /// `len` itself when within [`ROLLBACK`], else its latest checkpoint up to `len`, else 0.
    pub fn reachable(&self, len: usize) -> usize {
        if len >= self.pos {
            return self.pos;
        }
        if self.pos - len <= ROLLBACK {
            return len;
        }
        self.checkpoints.iter().map(|c| c.pos).filter(|&p| p <= len).max().unwrap_or(0)
    }

    /// Goes back to position `len`: within [`ROLLBACK`], or to a checkpoint of that position.
    /// The logits from there are those of a session that ran the same tokens up to `len` (in
    /// the same passes) and nothing after; the device's copies of the caches (V4.1 on Metal)
    /// are brought back from the host's at the next pass.
    pub fn cut_to(&mut self, len: usize) -> Result<()> {
        if len >= self.pos {
            return Ok(());
        }
        if self.pos - len <= ROLLBACK {
            self.truncate(len);
            return Ok(());
        }
        let Some(cp) = self.checkpoints.iter().find(|c| c.pos == len).cloned() else {
            bail!("DeepSeek V4: no checkpoint of position {len} to go back to (at {})", self.pos);
        };
        for (st, m) in self.layers.iter_mut().zip(&cp.layers) {
            st.raw.clone_from(&m.raw);
            st.raw_start = m.raw_start;
            for (c, mk) in [(&mut st.comp, &m.comp), (&mut st.idx, &m.idx)] {
                if let (Some(c), Some(mk)) = (c.as_mut(), mk) {
                    mk.restore(c);
                }
            }
        }
        self.eng.truncate(len);
        self.pos = len;
        self.gpu_kept = self.gpu_kept.min(len);
        self.exact_to = self.exact_to.min(len);
        self.checkpoints.retain(|c| c.pos <= len);
        Ok(())
    }

    fn trim(&mut self) {
        let keep_from = self.pos.saturating_sub(self.window + SLACK);
        for st in &mut self.layers {
            // (An MLA layer of ERNIE 5.5 keeps no raw keys: every position stays in `comp`.)
            if keep_from >= st.raw_start + 2 * SLACK && !st.raw.is_empty() {
                st.raw.drain(..(keep_from - st.raw_start) * self.hd);
                st.raw_start = keep_from;
            }
            for c in [&mut st.comp, &mut st.idx].into_iter().flatten() {
                c.trim(self.pos);
            }
        }
    }
}

/// Snapshots ([`crate::snapshot`]): the position and the engram ids, then per layer its raw keys
/// (and the position of the first), and for its compressor and indexer the compressed keys and
/// the rows of the windows still pooling. The host's state is the whole state (V4.1 on Metal:
/// the device's copies are rebuilt from it at the next pass). Checkpoints are not part of it.
impl crate::snapshot::SessionState for DeepSeek4Session {
    fn write_state<W: std::io::Write>(&self, w: &mut crate::snapshot::SnapWriter<W>) -> Result<()> {
        w.u64s("ds4.pos", &[self.pos as u64, self.layers.len() as u64, self.eng.len() as u64])?;
        let eng: Vec<u32> = self.eng.iter().map(|&e| e as u32).collect();
        w.u32s("ds4.eng", &eng)?;
        for (l, st) in self.layers.iter().enumerate() {
            w.u64s(&format!("ds4.{l}.raw_start"), &[st.raw_start as u64, st.raw.len() as u64])?;
            w.f32s(&format!("ds4.{l}.raw"), &st.raw)?;
            for (name, c) in [("comp", &st.comp), ("idx", &st.idx)] {
                let Some(c) = c else { continue };
                let p = format!("ds4.{l}.{name}");
                w.u64s(&format!("{p}.n"), &[c.n as u64, c.rows_start as u64, c.kv.len() as u64])?;
                w.f32s(&format!("{p}.keys"), &c.keys)?;
                w.f32s(&format!("{p}.kv"), &c.kv)?;
                w.f32s(&format!("{p}.sc"), &c.sc)?;
            }
        }
        Ok(())
    }

    fn read_state(&mut self, r: &mut crate::snapshot::SnapReader) -> Result<()> {
        let h = r.u64s_exact("ds4.pos", 3)?;
        let (pos, nl, ne) = (h[0] as usize, h[1] as usize, h[2] as usize);
        if nl != self.layers.len() || (ne != pos && ne != 0) {
            bail!("snapshot: the DeepSeek V4 state does not match the model");
        }
        let eng = r.u32s("ds4.eng", ne)?;
        if eng.len() != ne {
            bail!("snapshot: bad engram ids");
        }
        let hd = self.hd;
        for (l, st) in self.layers.iter_mut().enumerate() {
            let rs = r.u64s_exact(&format!("ds4.{l}.raw_start"), 2)?;
            let (raw_start, raw_len) = (rs[0] as usize, rs[1] as usize);
            if raw_start > pos || (raw_len != 0 && Some(raw_len) != (pos - raw_start).checked_mul(hd)) {
                bail!("snapshot: layer {l}'s window does not match the model");
            }
            st.raw = r.f32s(&format!("ds4.{l}.raw"), raw_len)?;
            st.raw_start = raw_start;
            for (name, c) in [("comp", &mut st.comp), ("idx", &mut st.idx)] {
                let Some(c) = c else { continue };
                let p = format!("ds4.{l}.{name}");
                let m = r.u64s_exact(&format!("{p}.n"), 3)?;
                let (n, rows_start, kv_len) = (m[0] as usize, m[1] as usize, m[2] as usize);
                let width = c.width.max(1);
                let rows = kv_len / width;
                if n > pos / c.ratio.max(1) || rows_start > pos || kv_len % width != 0 || rows > pos - rows_start {
                    bail!("snapshot: layer {l}'s {name} state does not match the model");
                }
                let keys = n.checked_mul(c.d).context("snapshot: compressed keys")?;
                c.keys = r.f32s(&format!("{p}.keys"), keys)?;
                c.n = n;
                c.kv = r.f32s(&format!("{p}.kv"), kv_len)?;
                c.sc = r.f32s(&format!("{p}.sc"), kv_len)?;
                c.rows_start = rows_start;
            }
        }
        self.eng = eng.into_iter().map(|e| e as i32).collect();
        self.pos = pos;
        self.gpu = Default::default();
        self.gpu_kept = 0;
        self.exact_to = 0;
        self.checkpoints.clear();
        Ok(())
    }

    fn truncatable(&self) -> bool {
        false
    }
}

pub struct DeepSeek4Model<'a> {
    pub cfg: DeepSeek4Config,
    pub quant: Quant,
    embed: Table<'a>,
    head: Lin<'a>,
    norm: Vec<f32>,
    hc_head: Hc,
    pub(crate) layers: Vec<Layer<'a>>,
    /// Rotary inverse frequencies of the window-only layers and of the compressed ones.
    inv_main: Vec<f32>,
    inv_comp: Vec<f32>,
    /// DeepSeek V4.1 (`cfg.v41`): each layer's compressor, indexer and engram, and the engram
    /// hash.
    x41: Vec<v41::Layer41<'a>>,
    hash: Option<v41::Hash>,
    /// ERNIE 5.5 (`cfg.ernie`): what its layers add, the MultiMax head, the MTP layer.
    ern: Option<ernie::Ernie<'a>>,
    /// Weight streaming: unit `l` is layer `l`, unit `num_hidden_layers` the LM head.
    stream: Option<crate::stream::StreamHook>,
    /// V4.1 decode on the GPU: the compiled plan (built on the first step that wants it).
    #[cfg_attr(
        not(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64")),
        allow(dead_code)
    )]
    gpu_plan: std::sync::OnceLock<Option<Box<dyn std::any::Any + Send + Sync>>>,
    /// A LoRA adapter is attached ([`Self::attach_lora`]) with updates that were not merged
    /// into the weights, switched on or not: the decode plan, which reads the matrices
    /// themselves, is not built, and the steps run on the CPU.
    pub(crate) lora: bool,
    /// The int8 planes the CPU's decode kernels round activations to (passes of up to
    /// [`crate::kernels::decode_max_tokens`] tokens over quantized matrices), and those of the
    /// output head's input: [`default_act_planes`] at load.
    pub act_planes: (crate::quant::ActPlanes, usize),
    /// Longer passes of a prompt on the CPU's two-plane int8 GEMM
    /// ([`crate::kernels::PrefillGemm::Hybrid`]) where the process's choice is the default
    /// ([`crate::kernels::PrefillGemm::Auto`], one plane): [`default_exact_prefill`] at load.
    pub exact_prefill: bool,
}

/// The int8 planes a DeepSeek V4 / V4.1 model's CPU decode kernels round activations to
/// ([`crate::quant::ActPlanes`]), and those of the output head's input: [`DECODE_PLANES`] for
/// every product and [`HEAD_PLANES`] at most for the head, or `OXINFER_DS4_ACT_PLANES`: one
/// digit for all (`1`: one plane, the kernels' rounding before) or five (attention and engram
/// projections, the experts' gate / up, their down, a dense MLP's down, the head: `23321`).
pub fn default_act_planes() -> (crate::quant::ActPlanes, usize) {
    static M: std::sync::OnceLock<(crate::quant::ActPlanes, usize)> = std::sync::OnceLock::new();
    *M.get_or_init(|| {
        let v = std::env::var("OXINFER_DS4_ACT_PLANES").ok();
        match v.as_deref().and_then(crate::quant::ActPlanes::parse) {
            Some((p, more)) => (p, more.first().copied().unwrap_or(p.dense)),
            None => (crate::quant::ActPlanes::all(DECODE_PLANES), DECODE_PLANES.min(HEAD_PLANES)),
        }
    })
}

/// The planes of [`default_act_planes`] without the environment's. One plane (7 bits a value,
/// llama.cpp's rounding of activations) moves a decode step's residual stream by 1e-2, and the
/// routers after it choose other experts where two are near even: of the 1,400 choices of 35
/// tokens of DeepSeek-V4.1-Flash-1214 AD-MXFP4, 105 have a margin under 0.001. The same 35
/// tokens as a float pass and then one-token steps, cut at ten places, against the float pass
/// of all 35: KL 3e-4 to 0.18 with one plane (two of the ten cuts at 0.08 and 0.18, another
/// top token), under 5e-5 at every cut with two and with three. Two planes cost 4% of the
/// decode speed on a Mac Studio M3 Ultra, where storage bounds it (6.5-6.7 tok/s with one, 6.3
/// with two, 6.0-6.1 with three; docs/deepseek-v4.md).
pub const DECODE_PLANES: usize = 2;

/// Most planes of the output head's input by default (its rounding moves the logits and
/// nothing after them).
pub const HEAD_PLANES: usize = 2;

/// Whether a DeepSeek V4 / V4.1 model takes its prompt passes on the two-plane int8 GEMM by
/// default ([`DeepSeek4Model::exact_prefill`]): on every CPU (aarch64 and x86-64 with AVX-512
/// VNNI have that GEMM, the others run the float one for it, which is their default too); not
/// with `OXINFER_DS4_EXACT_PREFILL=0`. The
/// one-plane GEMM does to a prompt what one plane does to a step: on the 35 tokens of
/// [`DECODE_PLANES`], a prefill of 9 to 34 of them on it and exact steps after it are 0.002 to
/// 0.21 in KL from the float pass (two of ten cuts at 0.18 and 0.21), the Metal steps after a
/// prefill of 22, 28 and 31 tokens 0.17 to 0.20, and under 5e-5 everywhere on two planes.
pub fn default_exact_prefill() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OXINFER_DS4_EXACT_PREFILL").is_none_or(|v| v != "0"))
}

/// Loads tensors in DeepSeek's naming with shape checks.
pub(crate) struct Loader<'a, 'c> {
    pub(crate) files: &'a ModelFiles,
    pub(crate) cfg: &'c DeepSeek4Config,
    pub(crate) quant: Quant,
}

impl<'a> Loader<'a, '_> {
    /// A router: bf16 tensors in place, others as f32.
    fn router(&self, full: &str, shape: &[usize]) -> Result<RouterW<'a>> {
        if let Some(info) = self.files.info(full)
            && info.dtype == "BF16"
            && info.shape.iter().product::<usize>() == shape.iter().product::<usize>()
            && let Ok(w) = self.files.bf16(full)
        {
            return Ok(RouterW::Bf16(w));
        }
        Ok(RouterW::F32(self.getf(full, shape)?))
    }
    fn getf(&self, full: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let info = self.files.info(full).with_context(|| format!("missing tensor {full}"))?;
        if info.shape.iter().product::<usize>() != shape.iter().product::<usize>() {
            bail!("tensor {full} has shape {:?}, expected {:?}", info.shape, shape);
        }
        self.files.f32(full)
    }
    /// A matrix: GGUF blocks as stored, float32 tensors exactly, others through `load_lin`.
    fn lin(&self, full: &str, n_out: usize, n_in: usize) -> Result<Lin<'a>> {
        if let Some(info) = self.files.info(full)
            && info.dtype == "F32"
        {
            if info.shape.iter().product::<usize>() != n_out * n_in {
                bail!("tensor {full} has shape {:?}, expected [{n_out}, {n_in}]", info.shape);
            }
            self.files.note_use(full, true, false);
            return Lin::from_gguf(crate::ggml::GgmlType::F32, self.files.bytes(full)?, n_out, n_in);
        }
        load_lin(self.files, full, n_out, n_in, self.quant)
    }
    /// The `parts` row blocks of matrix `full` (`[parts * n_out, n_in]`) as one linear layer each.
    fn row_parts(&self, full: &str, parts: usize, n_out: usize, n_in: usize) -> Result<Vec<Lin<'a>>> {
        let info = self.files.info(full).with_context(|| format!("missing tensor {full}"))?;
        if info.shape.iter().product::<usize>() != parts * n_out * n_in {
            bail!("tensor {full} has shape {:?}, expected [{}, {n_in}]", info.shape, parts * n_out);
        }
        self.files.note_use(full, true, false);
        if let Some(g) = self.files.ggml(full) {
            let (kind, bytes) = g?;
            return bytes
                .chunks(bytes.len() / parts)
                .map(|b| Lin::from_gguf(kind, b, n_out, n_in))
                .collect();
        }
        if info.dtype == "F32" {
            let b = self.files.bytes(full)?;
            return b
                .chunks(b.len() / parts)
                .map(|b| Lin::from_gguf(crate::ggml::GgmlType::F32, b, n_out, n_in))
                .collect();
        }
        Ok(self.files.bf16(full)?.chunks(n_out * n_in).map(Lin::bf16).collect())
    }
    fn hc(&self, p: &str, rows: usize) -> Result<Hc> {
        let c = self.cfg;
        let w = c.hc_mult * c.hidden_size;
        Ok(Hc {
            f: self.getf(&format!("{p}_fn"), &[rows, w])?,
            base: self.getf(&format!("{p}_base"), &[rows])?,
            scale: self.getf(&format!("{p}_scale"), &[if rows == c.hc_mult { 1 } else { 3 }])?,
        })
    }
    fn mlp(&self, p: &str, inter: usize) -> Result<Mlp<'a>> {
        let h = self.cfg.hidden_size;
        Ok(Mlp {
            gate: self.lin(&format!("{p}gate_proj.weight"), inter, h)?,
            up: self.lin(&format!("{p}up_proj.weight"), inter, h)?,
            down: self.lin(&format!("{p}down_proj.weight"), h, inter)?,
            inter,
            limit: self.cfg.swiglu_limit as f32,
        })
    }
    fn compressor(&self, p: &str, ratio: usize, d: usize) -> Result<Compressor<'a>> {
        let h = self.cfg.hidden_size;
        let coff = if ratio == 4 { 2 } else { 1 };
        Ok(Compressor {
            wkv: self.lin(&format!("{p}wkv.weight"), coff * d, h)?,
            wgate: self.lin(&format!("{p}wgate.weight"), coff * d, h)?,
            ape: self.getf(&format!("{p}ape"), &[ratio, coff * d])?,
            norm: self.getf(&format!("{p}norm.weight"), &[d])?,
            ratio,
            d,
        })
    }

    /// Layer `l` (`prefix` `layers.{l}.` or a DSpark stage's), attention with rate `ratio`.
    pub(crate) fn layer(&self, prefix: &str, l: usize, ratio: usize) -> Result<Layer<'a>> {
        let c = self.cfg;
        let (h, nh, hd, ql) = (c.hidden_size, c.num_attention_heads, c.head_dim, c.q_lora_rank);
        let hcn = c.hc_mult;
        let mix = (2 + hcn) * hcn;
        let ap = format!("{prefix}attn.");
        // (V4.1 layers have their own compressors and indexers: `v41::Layer41`.)
        let (comp, indexer) = if ratio > 0 && !c.v41 {
            let comp = self.compressor(&format!("{ap}compressor."), ratio, hd)?;
            let indexer = if ratio == 4 {
                let (ni, di) = (c.index_n_heads, c.index_head_dim);
                Some(Indexer {
                    wq: self.lin(&format!("{ap}indexer.wq_b.weight"), ni * di, ql)?,
                    // Kept in float precision by the reference.
                    proj: {
                        let n = format!("{ap}indexer.weights_proj.weight");
                        match self.files.info(&n).map(|i| i.dtype.as_str()) {
                            Some("F32") => self.lin(&n, ni, h)?,
                            _ => load_lin(self.files, &n, ni, h, Quant::Bf16)?,
                        }
                    },
                    comp: self.compressor(&format!("{ap}indexer.compressor."), 4, di)?,
                })
            } else {
                None
            };
            (Some(comp), indexer)
        } else {
            (None, None)
        };
        let g = c.o_groups;
        let attn = Attn {
            wq_a: self.lin(&format!("{ap}wq_a.weight"), ql, h)?,
            q_norm: self.getf(&format!("{ap}q_norm.weight"), &[ql])?,
            wq_b: self.lin(&format!("{ap}wq_b.weight"), nh * hd, ql)?,
            wkv: self.lin(&format!("{ap}wkv.weight"), hd, h)?,
            kv_norm: self.getf(&format!("{ap}kv_norm.weight"), &[hd])?,
            wo_a: self.row_parts(&format!("{ap}wo_a.weight"), g, c.o_lora_rank, nh * hd / g)?,
            wo_b: self.lin(&format!("{ap}wo_b.weight"), h, g * c.o_lora_rank)?,
            sink: self.getf(&format!("{ap}attn_sink"), &[nh])?,
            comp,
            indexer,
        };
        let fp = format!("{prefix}ffn.");
        let (ne, k, mi) = (c.n_routed_experts, c.num_experts_per_tok, c.moe_intermediate_size);
        let pick = if l < c.num_hash_layers {
            let n = format!("{fp}gate.tid2eid");
            let info = self.files.info(&n).with_context(|| format!("missing tensor {n}"))?;
            if info.shape.iter().product::<usize>() != c.vocab_size * k {
                bail!("tensor {n} has shape {:?}, expected [{}, {k}]", info.shape, c.vocab_size);
            }
            let b = self.files.bytes(&n)?;
            let tab: Vec<u32> = match info.dtype.as_str() {
                "I32" | "U32" => b.as_chunks::<4>().0.iter().map(|x| u32::from_le_bytes(*x)).collect(),
                "I64" => b.as_chunks::<8>().0.iter().map(|x| u64::from_le_bytes(*x) as u32).collect(),
                d => bail!("tensor {n}: dtype {d}"),
            };
            if tab.iter().any(|&e| e as usize >= ne) {
                bail!("tensor {n}: expert index out of range");
            }
            Pick::Hash(tab)
        } else {
            let bn = format!("{fp}gate.bias");
            Pick::Score(if self.files.has(&bn) { Some(self.getf(&bn, &[ne])?) } else { None })
        };
        let vn = format!("{fp}gate.bias_vl");
        let moe = Moe {
            router: self.router(&format!("{fp}gate.weight"), &[ne, h])?,
            pick,
            bias_vl: if c.v41 && self.files.has(&vn) {
                Some(self.getf(&vn, &[ne])?)
            } else {
                None
            },
            experts: Experts::load(
                self.files,
                &format!("{fp}experts."),
                ne,
                k,
                mi,
                h,
                self.quant,
                Act::SiluClamp(c.swiglu_limit as f32),
            )?,
            shared: self.mlp(&format!("{fp}shared_experts."), mi * c.n_shared_experts)?,
        };
        Ok(Layer {
            attn_norm: self.getf(&format!("{prefix}attn_norm.weight"), &[h])?,
            ffn_norm: self.getf(&format!("{prefix}ffn_norm.weight"), &[h])?,
            hc_attn: self.hc(&format!("{prefix}hc_attn"), mix)?,
            hc_ffn: self.hc(&format!("{prefix}hc_ffn"), mix)?,
            attn,
            moe,
            ratio,
        })
    }

    /// The final collapse of the residual copies (`{prefix}hc_head_*`).
    pub(crate) fn hc_head(&self, prefix: &str) -> Result<Hc> {
        self.hc(&format!("{prefix}hc_head"), self.cfg.hc_mult)
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// The mixing weights of one token's residual copies `x` (`[hc * H]`): `pre` `[hc]`, `post`
/// `[hc]`, `comb` `[hc * hc]` (row `j` = source copy `j`) as `hc_split_sinkhorn`. With `par`, the
/// `(2 + hc) hc` projections of the copies are spread over the threads (one token: 2 MB of weights
/// per call; each dot product is the same either way, and so are the results).
pub(crate) fn hc_mix_par(c: &DeepSeek4Config, w: &Hc, x: &[f32], pre: &mut [f32], post: &mut [f32], comb: &mut [f32], par: bool) {
    let n = c.hc_mult;
    let (eps, heps) = (c.rms_norm_eps as f32, c.hc_eps as f32);
    let ms = dot(x, x) / x.len() as f32;
    // (ERNIE 5.5 keeps the epsilon outside the root.)
    let r = if c.ernie.is_some() {
        1.0 / (ms.sqrt() + eps)
    } else {
        1.0 / (ms + eps).sqrt()
    };
    let mut proj = vec![0f32; (2 + n) * n];
    for_chunks(&mut proj, 1, par, |i, o| o[0] = dot(&w.f[i * x.len()..(i + 1) * x.len()], x));
    let m = |i: usize| proj[i] * r;
    for i in 0..n {
        pre[i] = sigmoid(m(i) * w.scale[0] + w.base[i]) + heps;
        post[i] = 2.0 * sigmoid(m(n + i) * w.scale[1] + w.base[n + i]);
    }
    for (i, v) in comb.iter_mut().enumerate() {
        *v = m(2 * n + i) * w.scale[2] + w.base[2 * n + i];
    }
    for row in comb.chunks_mut(n) {
        let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut s = 0.0;
        for v in row.iter_mut() {
            *v = (*v - mx).exp();
            s += *v;
        }
        for v in row.iter_mut() {
            *v = *v / s + heps;
        }
    }
    let cols = |comb: &mut [f32]| {
        for k in 0..n {
            let s: f32 = (0..n).map(|j| comb[j * n + k]).sum::<f32>() + heps;
            for j in 0..n {
                comb[j * n + k] /= s;
            }
        }
    };
    cols(comb);
    for _ in 1..c.hc_sinkhorn_iters {
        for row in comb.chunks_mut(n) {
            let s: f32 = row.iter().sum::<f32>() + heps;
            for v in row.iter_mut() {
                *v /= s;
            }
        }
        cols(comb);
    }
}

/// The weighted sum of a token's residual copies `x` (`[hc * H]`) into `y` (`[H]`).
fn hc_collapse(pre: &[f32], x: &[f32], y: &mut [f32]) {
    let h = y.len();
    y.fill(0.0);
    for (i, &p) in pre.iter().enumerate() {
        axpy(y, p, &x[i * h..(i + 1) * h]);
    }
}

/// Before a block: per token the mixing weights of `w`, and the collapsed, `norm`-ed input
/// (`[t, H]`); returns (input, post `[t, hc]`, comb `[t, hc * hc]`).
pub(crate) fn hc_pre(c: &DeepSeek4Config, w: &Hc, norm: &[f32], x: &[f32], t: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let (n, h) = (c.hc_mult, c.hidden_size);
    let mut y = vec![0f32; t * h];
    let mut post = vec![0f32; t * n];
    let mut comb = vec![0f32; t * n * n];
    let (pp, cp) = (SendPtr(post.as_mut_ptr()), SendPtr(comb.as_mut_ptr()));
    for_chunks(&mut y, h, t > 1, |ti, yr| {
        // SAFETY: each token writes its own rows.
        let (po, co) = unsafe {
            (
                std::slice::from_raw_parts_mut(pp.get().add(ti * n), n),
                std::slice::from_raw_parts_mut(cp.get().add(ti * n * n), n * n),
            )
        };
        let xr = &x[ti * n * h..(ti + 1) * n * h];
        let mut pre = vec![0f32; n];
        hc_mix_par(c, w, xr, &mut pre, po, co, t == 1);
        hc_collapse(&pre, xr, yr);
        rmsnorm_f32w_inplace(yr, norm, c.rms_norm_eps as f32);
    });
    (y, post, comb)
}

/// After a block: `x[k] = post[k] * f + sum_j comb[j][k] * x[j]` per token (`f` `[t, H]`).
pub(crate) fn hc_post(c: &DeepSeek4Config, x: &mut [f32], f: &[f32], post: &[f32], comb: &[f32], t: usize) {
    let (n, h) = (c.hc_mult, c.hidden_size);
    for_chunks(x, n * h, t > 1, |ti, xr| {
        let res = xr.to_vec();
        let (po, co) = (&post[ti * n..(ti + 1) * n], &comb[ti * n * n..(ti + 1) * n * n]);
        let fr = &f[ti * h..(ti + 1) * h];
        for k in 0..n {
            let o = &mut xr[k * h..(k + 1) * h];
            for (v, &a) in o.iter_mut().zip(fr) {
                *v = po[k] * a;
            }
            for j in 0..n {
                axpy(o, co[j * n + k], &res[j * h..(j + 1) * h]);
            }
        }
    });
}

/// The final collapse (`hc_head`): per token `sum_i (sigmoid(mix_i scale + base_i) + eps) x_i`.
pub(crate) fn hc_head(c: &DeepSeek4Config, w: &Hc, x: &[f32], t: usize) -> Vec<f32> {
    let (n, h) = (c.hc_mult, c.hidden_size);
    let (eps, heps) = (c.rms_norm_eps as f32, c.hc_eps as f32);
    let mut y = vec![0f32; t * h];
    for_chunks(&mut y, h, t > 1, |ti, yr| {
        let xr = &x[ti * n * h..(ti + 1) * n * h];
        let r = 1.0 / (dot(xr, xr) / xr.len() as f32 + eps).sqrt();
        let pre: Vec<f32> = (0..n)
            .map(|i| sigmoid(dot(&w.f[i * n * h..(i + 1) * n * h], xr) * r * w.scale[0] + w.base[i]) + heps)
            .collect();
        hc_collapse(&pre, xr, yr);
    });
    y
}

/// Rotates the last `cos.len() * 2` dimensions of `v` (interleaved pairs), backwards with `inv`.
#[inline]
fn rope_tail(v: &mut [f32], cos: &[f32], sin: &[f32], inv: bool) {
    let n = v.len();
    let tail = &mut v[n - 2 * cos.len()..];
    for (i, p) in tail.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let s = if inv { -sin[i] } else { sin[i] };
        let (x1, x2) = (p[0], p[1]);
        p[0] = x1 * cos[i] - x2 * s;
        p[1] = x2 * cos[i] + x1 * s;
    }
}

/// Weighted RMS norm then RoPE on the tail of each `d`-wide row of `x` (positions `start..`).
fn norm_rope_rows(x: &mut [f32], d: usize, w: Option<&[f32]>, eps: f32, cos: &[f32], sin: &[f32]) {
    let half = cos.len() / (x.len() / d).max(1);
    for_chunks(x, d, x.len() > 64 * d, |ti, r| {
        match w {
            Some(w) => rmsnorm_f32w_inplace(r, w, eps),
            None => {
                let s = 1.0 / (dot(r, r) / d as f32 + eps).sqrt();
                scale_inplace(r, s);
            }
        }
        rope_tail(r, &cos[ti * half..(ti + 1) * half], &sin[ti * half..(ti + 1) * half], false);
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

impl<'a> DeepSeek4Model<'a> {
    pub fn load(cfg: DeepSeek4Config, files: &'a ModelFiles, quant: Quant) -> Result<Self> {
        let quant = Quant::stored(files).unwrap_or(quant);
        if !files.has("embed.weight") {
            bail!("cannot find embed.weight in checkpoint (DeepSeek V4 is read in DeepSeek's naming or from GGUF)");
        }
        if cfg.ernie.is_none() && files.info("layers.0.attn.wq_a.weight").is_some_and(|i| i.dtype == "F8_E4M3") {
            bail!("DeepSeek V4: the FP8 / FP4 release is not supported yet (use a GGUF conversion)");
        }
        let ld = Loader { files, cfg: &cfg, quant };
        let (h, v) = (cfg.hidden_size, cfg.vocab_size);
        let tied = cfg.tie_word_embeddings || !files.has("head.weight");
        let embed = Table::load(files, "embed.weight", v, h, if tied { quant } else { table_quant(quant) })?;
        let head = ld.lin(if tied { "embed.weight" } else { "head.weight" }, v, h)?;
        let norm = ld.getf("norm.weight", &[h])?;
        // (V4.1 collapses the copies with the last layer's weights: no `hc_head`.)
        let hc_head = if cfg.v41 {
            Hc {
                f: Vec::new(),
                base: Vec::new(),
                scale: Vec::new(),
            }
        } else if cfg.ernie.is_some() {
            ernie::hc(&ld, "hc_head", cfg.hc_mult)?
        } else {
            ld.hc_head("")?
        };
        let hash = if cfg.v41 { v41::Hash::load(&ld)? } else { None };
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut x41 = Vec::new();
        let ern = match &cfg.ernie {
            Some(_) => Some(ernie::load(&ld, &mut layers)?),
            None => None,
        };
        for l in (0..cfg.num_hidden_layers).filter(|_| ern.is_none()) {
            layers.push(
                ld.layer(&format!("layers.{l}."), l, cfg.ratio(l))
                    .with_context(|| format!("layer {l}"))?,
            );
            if cfg.v41 {
                x41.push(v41::load_layer(&ld, l, hash.as_ref()).with_context(|| format!("layer {l}"))?);
            }
        }
        let (inv_main, inv_comp) = cfg.rope_freqs();
        let m = Self {
            cfg,
            quant,
            embed,
            head,
            norm,
            hc_head,
            layers,
            inv_main,
            inv_comp,
            x41,
            hash,
            ern,
            stream: None,
            gpu_plan: Default::default(),
            lora: false,
            act_planes: default_act_planes(),
            exact_prefill: default_exact_prefill(),
        };
        // Routed experts that cannot all stay in memory are read through the page cache as they
        // are routed: no accelerator mapping may pin them.
        if too_big(files.total_bytes()) {
            for l in &m.layers {
                for e in l.moe.experts.lins().into_iter().flatten() {
                    e.set_transient_device(true);
                }
            }
        }
        Ok(m)
    }

    pub fn new_session(&self) -> DeepSeek4Session {
        let c = &self.cfg;
        let cs = |d: usize, width: usize, ratio: usize| CompState {
            d,
            width,
            ratio,
            ..Default::default()
        };
        DeepSeek4Session {
            layers: self
                .layers
                .iter()
                .enumerate()
                .map(|(i, l)| match self.x41.get(i) {
                    _ if self.ern.as_ref().is_some_and(|e| e.is_mla(i)) => ernie::mla_state(c),
                    // V4.1: a key source holds the compressed keys (with the rows of the groups
                    // still pooling when the rate is above 1) and the indexers' keys.
                    Some(x) => LayerState {
                        comp: x.comp().map(|cp| cs(c.head_dim, cp.width(c.head_dim), l.ratio)),
                        idx: x.comp().map(|_| cs(c.index_head_dim, 0, l.ratio)),
                        ..Default::default()
                    },
                    None => LayerState {
                        comp: l.attn.comp.as_ref().map(|cp| cs(cp.d, cp.width(), cp.ratio)),
                        idx: l.attn.indexer.as_ref().map(|ix| cs(ix.comp.d, ix.comp.width(), ix.comp.ratio)),
                        ..Default::default()
                    },
                })
                .collect(),
            hd: c.head_dim,
            window: c.sliding_window,
            pos: 0,
            eng: Vec::new(),
            iv: Default::default(),
            gpu: Default::default(),
            gpu_kept: 0,
            exact_to: 0,
            checkpoints: Vec::new(),
        }
    }

    /// Attaches the modules of a runtime LoRA adapter (see `crate::lora`), named as the
    /// checkpoint names its tensors (a llama.cpp adapter's `blk.N.attn_output_b.weight.lora_a`
    /// is `layers.N.attn.wo_b`): the attention's `wq_a`, `wq_b`, `wkv`, `wo_a` (its groups
    /// share the pair's `A`) and `wo_b`, the compressors' and indexers' projections, V4.1's
    /// engram projection (`engram.wkv`), the shared expert (`ffn.shared_experts.*_proj`), the
    /// routed experts per expert (`ffn.experts`), the output head (`lm_head`) and the token
    /// embedding. The routers (`ffn.gate`), the hyper-connection mixers and the engram tables
    /// take none: a module for one of them is an error, as any module that finds no layer.
    ///
    /// Every update is applied on the CPU after its matrix's product, wherever that product
    /// ran. An adapted model's routed experts stay on the CPU in a prompt pass
    /// (`moe::Experts::device_copies_from`), and its decode steps do too: the Metal decode
    /// plan is not built for a model with runtime updates, whatever the adapter's strength.
    pub fn attach_lora(&mut self, ad: &mut crate::lora::LoraAdapter) -> Result<usize> {
        if self.ern.is_some() {
            bail!("LoRA adapters are not supported for ERNIE 5.5");
        }
        self.gpu_plan = Default::default();
        let merged = ad.merged();
        let c = self.cfg.clone();
        let (h, v, nh, hd, ql) = (c.hidden_size, c.vocab_size, c.num_attention_heads, c.head_dim, c.q_lora_rank);
        let (g, r) = (c.o_groups, c.o_lora_rank);
        if let Some(d) = ad.take_embed(v, h)? {
            self.embed.add_lora(d);
        }
        for (l, layer) in self.layers.iter_mut().enumerate() {
            let p = format!("layers.{l}.");
            ad.attach_experts(&mut layer.moe.experts, &format!("{p}ffn.experts"), h)?;
            let s = &mut layer.moe.shared;
            let mi = s.inter;
            for (lin, name, n_out, n_in) in [
                (&mut s.gate, "gate_proj", mi, h),
                (&mut s.up, "up_proj", mi, h),
                (&mut s.down, "down_proj", h, mi),
            ] {
                ad.attach(lin, &format!("{p}ffn.shared_experts.{name}"), n_out, n_in, None, None)?;
            }
            let a = &mut layer.attn;
            for (lin, name, n_out, n_in) in [
                (&mut a.wq_a, "wq_a", ql, h),
                (&mut a.wq_b, "wq_b", nh * hd, ql),
                (&mut a.wkv, "wkv", hd, h),
                (&mut a.wo_b, "wo_b", h, g * r),
            ] {
                ad.attach(lin, &format!("{p}attn.{name}"), n_out, n_in, None, None)?;
            }
            ad.attach_row_parts(&mut a.wo_a, &format!("{p}attn.wo_a"), r, nh * hd / g)?;
            // (V4's own compressors and indexers; V4.1's are in `x41`.)
            let comp = |ad: &mut crate::lora::LoraAdapter, cp: &mut Compressor, q: &str| -> Result<()> {
                let w = cp.width();
                ad.attach(&mut cp.wkv, &format!("{q}wkv"), w, h, None, None)?;
                ad.attach(&mut cp.wgate, &format!("{q}wgate"), w, h, None, None)
            };
            if let Some(cp) = &mut a.comp {
                comp(ad, cp, &format!("{p}attn.compressor."))?;
            }
            if let Some(ix) = &mut a.indexer {
                let (ni, di) = (c.index_n_heads, c.index_head_dim);
                ad.attach(&mut ix.wq, &format!("{p}attn.indexer.wq_b"), ni * di, ql, None, None)?;
                ad.attach(&mut ix.proj, &format!("{p}attn.indexer.weights_proj"), ni, h, None, None)?;
                comp(ad, &mut ix.comp, &format!("{p}attn.indexer.compressor."))?;
            }
        }
        for (l, x) in self.x41.iter_mut().enumerate() {
            x.attach_lora(ad, &c, l)?;
        }
        ad.attach(&mut self.head, "lm_head", v, h, None, None)?;
        let n = ad.finish()?;
        // (Updates merged into the weights are weights: only runtime ones keep the plan away.)
        self.lora |= n > ad.merged() - merged;
        Ok(n)
    }

    fn attn_lins<'s>(&'s self, a: &'s Attn<'a>) -> Vec<&'s Lin<'a>> {
        let mut v = vec![&a.wq_a, &a.wq_b, &a.wkv, &a.wo_b];
        v.extend(a.wo_a.iter());
        if let Some(cp) = &a.comp {
            v.extend([&cp.wkv, &cp.wgate]);
        }
        if let Some(ix) = &a.indexer {
            v.extend([&ix.wq, &ix.proj, &ix.comp.wkv, &ix.comp.wgate]);
        }
        v
    }

    fn dense_lins<'s>(&'s self, i: usize, l: &'s Layer<'a>) -> Vec<&'s Lin<'a>> {
        let mut v = self.attn_lins(&l.attn);
        let s = &l.moe.shared;
        v.extend([&s.gate, &s.up, &s.down]);
        if let Some(x) = self.x41.get(i) {
            v.extend(x.lins());
        }
        if let Some(e) = &self.ern {
            v.extend(e.lins(i));
        }
        v
    }

    /// Whether decode steps run whole on the accelerator (V4.1 on Metal, `v41::gpu`): the device
    /// is in use, GPU decoding is not turned off and the plan, if it was built already, took the
    /// model.
    pub fn gpu_decode(&self) -> bool {
        #[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64"))]
        {
            self.cfg.v41 && v41::gpu::decodes(self)
        }
        #[cfg(not(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64")))]
        {
            false
        }
    }

    /// Weight bytes read per decoded token (the routed experts at top-k).
    pub fn streamed_bytes(&self) -> usize {
        let mut n = self.head.bytes();
        for (i, l) in self.layers.iter().enumerate() {
            n += self.dense_lins(i, l).iter().map(|w| w.bytes()).sum::<usize>();
            n += l.moe.experts.bytes_per_token();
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
                ranges: self.dense_lins(l, layer).iter().flat_map(|w| w.mem_ranges()).collect(),
                uses: 1.0,
                parts: layer.moe.experts.ranges(),
            })
            .collect();
        v.push(crate::stream::UnitSpec {
            name: "lm_head".into(),
            ranges: self.head.mem_ranges(),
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
            for w in self.dense_lins(l, layer) {
                w.set_transient_device(s);
            }
            for e in layer.moe.experts.lins().into_iter().flatten() {
                e.set_transient_device(true);
            }
        }
        self.head
            .set_transient_device(streamed.get(self.layers.len()).copied().unwrap_or(false));
    }

    /// Brackets every layer and the LM head with `hook`'s units (None stops streaming).
    pub fn set_stream(&mut self, hook: Option<crate::stream::StreamHook>) {
        self.stream = hook;
    }

    /// LM-head logits `[t, vocab]` for final-normed hidden states `[t, hidden]`.
    pub fn logits(&self, hidden: &[f32], t: usize) -> Vec<f32> {
        let c = &self.cfg;
        let _timer = prof::start(Cat::Head);
        let mut logits = vec![0f32; t * c.vocab_size];
        let _unit = crate::stream::enter(&self.stream, self.layers.len());
        let _planes = crate::quant::act_planes_scope(crate::quant::ActPlanes::all(self.act_planes.1));
        linear(&self.head, c.vocab_size, c.hidden_size, hidden, t, &mut logits);
        if let Some(e) = &self.ern {
            e.multimax(&mut logits);
        }
        logits
    }

    /// The input embedding of `token` (`[hidden]`).
    pub fn embed_row(&self, token: u32, out: &mut [f32]) {
        let h = self.cfg.hidden_size;
        if let Some(s) = &self.stream {
            s.need_ranges(&self.embed.row_ranges(token as usize, h));
        }
        self.embed.row(token as usize, out);
    }

    /// Runs `tokens` and returns the logits after the last one.
    pub fn forward(&self, sess: &mut DeepSeek4Session, tokens: &[u32]) -> Vec<f32> {
        #[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64"))]
        if tokens.len() == 1
            && self.cfg.v41
            && v41::gpu::wanted()
            && let Some(l) = v41::gpu::step(self, sess, tokens[0], false)
        {
            return l;
        }
        let h = self.cfg.hidden_size;
        let hs = self.forward_hidden(sess, tokens);
        self.logits(&hs[hs.len() - h..], 1)
    }

    /// Runs `tokens` from `sess.pos`, appending to the caches; returns the final-normed hidden
    /// states `[t, hidden]`.
    pub fn forward_hidden(&self, sess: &mut DeepSeek4Session, tokens: &[u32]) -> Vec<f32> {
        self.forward_capture(sess, tokens, &[], &mut Vec::new())
    }

    /// [`Self::forward_hidden`] that also writes to `feats` (`[t, layers.len() * hidden]`) the
    /// mean of the residual copies entering each of `layers`, `num_hidden_layers` standing for
    /// the last layer's output (the target features of a DSpark draft).
    pub fn forward_capture(&self, sess: &mut DeepSeek4Session, tokens: &[u32], layers: &[usize], feats: &mut Vec<f32>) -> Vec<f32> {
        self.forward_capture_mm(sess, tokens, &[], layers, feats)
    }

    /// [`Self::forward_capture`] with the input embeddings of some tokens replaced (`mm`: index
    /// in `tokens`, row): the image positions of DeepSeek V4.1.
    pub fn forward_capture_mm(
        &self,
        sess: &mut DeepSeek4Session,
        tokens: &[u32],
        mm: &[(usize, &[f32])],
        layers: &[usize],
        feats: &mut Vec<f32>,
    ) -> Vec<f32> {
        // The CPU kernels of this pass: the model's activation planes on the decode kernels,
        // and a prompt's longer passes on the two-plane GEMM unless the process chose one.
        use crate::kernels::{PassKernels, PrefillGemm};
        let _planes = crate::quant::act_planes_scope(self.act_planes.0);
        if self.exact_prefill
            && tokens.len() > crate::kernels::decode_max_tokens()
            && crate::kernels::in_lm_prefill()
            && crate::kernels::prefill_gemm() == PrefillGemm::Auto
        {
            // (A prompt with such a pass: all of it from there, a short last pass too.)
            if self.exact_pass(tokens.len()) {
                sess.exact_to = sess.pos + tokens.len() + crate::generate::prompt_ahead();
            }
            let g = if sess.pos < sess.exact_to {
                PrefillGemm::Exact
            } else {
                PrefillGemm::Hybrid
            };
            // (A two-plane pass beside such an accelerator: the output projection exact.)
            let own = if g == PrefillGemm::Hybrid && self.cpu_rounding_only() {
                OUT_PROJ
            } else {
                0
            };
            let k = PassKernels::current().with_prefill(g);
            return k.run(|| pass_exact(own, || self.forward_pass(sess, tokens, mm, layers, feats)));
        }
        self.forward_pass(sess, tokens, mm, layers, feats)
    }

    /// Whether the CPU's rounding is all that moves a two-plane prompt pass of this model: a
    /// V4.1 model beside an accelerator whose own products are exact and which leaves the
    /// attention's output projection and the experts of a short pass to the CPU (the one that
    /// takes the experts of longer passes as copies, [`Self::device_experts`]: CUDA with GGUF
    /// experts). Each of the two roundings turns routers' choices that the other leaves. The
    /// projection's exact kernels cost nothing there, so such a pass takes it on them
    /// ([`OUT_PROJ`]) at every length; precise experts cost a short pass more than a default
    /// may ([`EXACT_PASS_FROM`]). DeepSeek-V4.1-Flash-1214 UD-IQ1_S on a DGX Spark, mean KL of
    /// a prompt's positions from the float pass, before and with the exact projection: 0.21
    /// and 5.0e-8 at 75 tokens (13 of 76 top tokens were others), 3.9e-5 and 1.8e-4 at 306,
    /// 2.9e-3 and 7.9e-4 at 498, 2.8e-3 and 1.7e-3 at 602, 1.1e-3 and 4.3e-5 at 634, 2.1e-5
    /// and 1.4e-4 at 809, 1.8e-6 and 4.2e-5 at 999; of ten prompts of 39 to 634 tokens, six
    /// and ten give the 100 greedy tokens of the CPU's exact prompt (docs/deepseek-v4.md).
    fn cpu_rounding_only(&self) -> bool {
        self.cfg.v41 && self.layers.first().is_some_and(|l| l.moe.experts.device_copies_from().is_some())
    }

    /// Whether a pass of `t` tokens beside such an accelerator ([`Self::device_experts`]'s)
    /// takes the CPU's exact kernels for what it leaves to the CPU: the passes that give
    /// their experts to the device, and the shorter ones from [`EXACT_PASS_FROM`] tokens.
    fn exact_pass(&self, t: usize) -> bool {
        self.device_experts(t) || (t >= EXACT_PASS_FROM && self.cpu_rounding_only())
    }

    /// Whether a pass of `t` tokens of a V4.1 model gives its routed experts to an accelerator
    /// as copies of the pass ([`crate::moe::Experts::device_copies_from`]: CUDA with GGUF
    /// experts, from 24 rows an expert, 1,536 tokens here). What a prompt leaves to the CPU
    /// from such a pass on (`DeepSeek4Session::exact_to`) takes the exact kernels instead of
    /// the two int8 planes: the accelerator's products are exact, so the CPU's rounding is all
    /// that moves the pass, and it turns the routers' closest choices (one of 3,080 with a
    /// margin under 5e-6 is enough, and every choice after it follows).
    /// DeepSeek-V4.1-Flash-1214 UD-IQ1_S on a DGX Spark, a 2,095-token prompt: 22,352 of its
    /// 83,840 choices were not the CPU's exact pass's and its positions 5.8e-2 in mean KL from
    /// the float pass; 177 and 3.1e-4 now, which is the pass under `--prefill-gemm exact`, and
    /// the 200 greedy tokens after it are those after the CPU's exact prompt (they parted at
    /// the first). The prompt takes 55.1 to 56.0 s before and 55.3 to 55.8 s now at 2,042
    /// tokens, 150.5 to 155.1 s and 155.8 to 157.5 s at 4,716, 242.5 to 246.2 s and 246.7 to
    /// 248.9 s at 7,078 (docs/deepseek-v4.md). A shorter pass: [`Self::exact_pass`] and
    /// [`Self::cpu_rounding_only`].
    fn device_experts(&self, t: usize) -> bool {
        self.cfg.v41
            && self
                .layers
                .first()
                .and_then(|l| l.moe.experts.device_copies_from())
                .is_some_and(|n| t >= n)
    }

    /// [`Self::forward_capture_mm`] on the calling thread's kernels.
    fn forward_pass(
        &self,
        sess: &mut DeepSeek4Session,
        tokens: &[u32],
        mm: &[(usize, &[f32])],
        layers: &[usize],
        feats: &mut Vec<f32>,
    ) -> Vec<f32> {
        if self.cfg.v41 {
            #[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64"))]
            if tokens.len() == 1
                && mm.is_empty()
                && v41::gpu::wanted()
                && let Some(hs) = if layers.is_empty() {
                    v41::gpu::step(self, sess, tokens[0], true)
                } else {
                    // (With a DSpark draft: its target features from the pass.)
                    v41::gpu::pass_capture(self, sess, tokens, true, layers, feats)
                }
            {
                return hs;
            }
            // A prefill before GPU decoding: the plan and the expert wraps are made meanwhile.
            // Not the wraps when the pass reads most experts of a streamed model: those it
            // wrapped before are let go for the pass (`v41::gpu::before_bulk_pass`).
            #[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64"))]
            if tokens.len() > 1 && v41::gpu::wanted() {
                let bulk = v41::gpu::bulk_pass(self, tokens.len());
                if bulk {
                    v41::gpu::before_bulk_pass(self);
                }
                let hs = if self.gpu_plan.get().is_none() {
                    std::thread::scope(|sc| {
                        sc.spawn(|| v41::gpu::prepare(self, !bulk));
                        v41::forward(self, sess, tokens, mm, layers, feats)
                    })
                } else {
                    v41::forward(self, sess, tokens, mm, layers, feats)
                };
                if bulk {
                    v41::gpu::after_bulk_pass(self);
                }
                return hs;
            }
            return v41::forward(self, sess, tokens, mm, layers, feats);
        }
        assert!(mm.is_empty(), "DeepSeek V4 takes text only");
        if self.ern.is_some() {
            return ernie::forward(self, sess, tokens, layers, feats, None);
        }
        let t = tokens.len();
        assert!(t > 0);
        let c = &self.cfg;
        let (h, n) = (c.hidden_size, c.hc_mult);
        let start = sess.pos;
        let timer = prof::start(Cat::Embed);
        if let Some(s) = &self.stream {
            let rows: Vec<(usize, usize)> = tokens.iter().flat_map(|&tk| self.embed.row_ranges(tk as usize, h)).collect();
            s.need_ranges(&rows);
        }
        let mut x = vec![0f32; t * n * h];
        for_chunks(&mut x, n * h, t > 1, |ti, row| {
            self.embed.row(tokens[ti] as usize, &mut row[..h]);
            for k in 1..n {
                row.copy_within(..h, k * h);
            }
        });
        let positions: Vec<usize> = (start..start + t).collect();
        let ropes = [rope_tables(&positions, &self.inv_main), rope_tables(&positions, &self.inv_comp)];
        drop(timer);
        let nf = layers.len();
        feats.clear();
        feats.resize(t * nf * h, 0.0);
        // Interventions: residual points on the copies (see the module docs).
        let iv = sess.iv.active().then(|| sess.iv.clone());
        let point = |p: usize, x: &mut [f32]| {
            if let Some(iv) = &iv {
                iv.point_copies(p, x, h, n, start);
            }
        };
        point(0, &mut x);
        let mut capture = |l: usize, x: &[f32]| {
            for (k, _) in layers.iter().enumerate().filter(|e| *e.1 == l) {
                for ti in 0..t {
                    let o = &mut feats[(ti * nf + k) * h..(ti * nf + k + 1) * h];
                    hc_collapse(&vec![1.0 / n as f32; n], &x[ti * n * h..(ti + 1) * n * h], o);
                }
            }
        };
        for (l, layer) in self.layers.iter().enumerate() {
            capture(l, &x);
            let _unit = crate::stream::enter(&self.stream, l);
            let (xa, post, comb) = hc_pre(c, &layer.hc_attn, &layer.attn_norm, &x, t);
            let rope = &ropes[usize::from(layer.ratio > 0)];
            let mut o = vec![0f32; t * h];
            self.attn_forward(l, layer, &xa, t, start, &mut sess.layers[l], (&rope.0, &rope.1), &mut o);
            hc_post(c, &mut x, &o, &post, &comb, t);
            point(2 * l + 1, &mut x);
            let (xf, post, comb) = hc_pre(c, &layer.hc_ffn, &layer.ffn_norm, &x, t);
            o.fill(0.0);
            let need = |ids: &[usize]| {
                if let Some(s) = &self.stream {
                    s.need_parts(l, ids)
                }
            };
            let need: NeedExperts = self.stream.as_ref().map(|_| &need as &dyn Fn(&[usize]));
            let hook = iv.as_ref().and_then(|s| s.hook(l, start));
            self.moe_forward(&layer.moe, &xf, tokens, t, &mut o, need, hook.as_ref());
            hc_post(c, &mut x, &o, &post, &comb, t);
            point(2 * l + 2, &mut x);
        }
        capture(self.layers.len(), &x);
        let mut out = hc_head(c, &self.hc_head, &x, t);
        rmsnorm_f32w_rows_inplace(&mut out, h, &self.norm, c.rms_norm_eps as f32);
        sess.pos += t;
        sess.trim();
        out
    }

    /// Routes each token and runs the routed and shared experts of `m` over `x` (`[t, H]`) into
    /// `y` (`hook`: neuron edits).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn moe_forward(
        &self,
        m: &Moe,
        x: &[f32],
        tokens: &[u32],
        t: usize,
        y: &mut [f32],
        need: NeedExperts,
        hook: Option<&NeuronHook>,
    ) {
        moe_forward(&self.cfg, m, x, tokens, &[], t, y, need, None, hook)
    }

    /// One layer's attention over `xa` (`[t, H]`, the normed block input) into `out`.
    #[allow(clippy::too_many_arguments)]
    fn attn_forward(
        &self,
        l: usize,
        layer: &Layer,
        xa: &[f32],
        t: usize,
        start: usize,
        st: &mut LayerState,
        rope: (&[f32], &[f32]),
        out: &mut [f32],
    ) {
        let c = &self.cfg;
        let a = &layer.attn;
        let (h, nh, hd, ql) = (c.hidden_size, c.num_attention_heads, c.head_dim, c.q_lora_rank);
        let eps = c.rms_norm_eps as f32;
        let (cos, sin) = rope;
        // Projections of the block input.
        let mut qa = vec![0f32; t * ql];
        let mut kv = vec![0f32; t * hd];
        let cw = a.comp.as_ref().map_or(0, |cp| cp.width());
        let (mut ckv, mut cg) = (vec![0f32; t * cw], vec![0f32; t * cw]);
        let (iw_n, ic_w) = match &a.indexer {
            Some(ix) => (c.index_n_heads, ix.comp.width()),
            None => (0, 0),
        };
        // The indexer only chooses for a query that sees more than `index_topk` compressed keys
        // (otherwise every one is selected, see `select`): before that its query projection is
        // not computed (its compressor still runs, for later queries). The head weights stay in
        // the fused batch below, whose composition decides the accelerator's kernel (with the
        // same jobs, the other projections keep their bits).
        let choose = a.indexer.as_ref().is_some_and(|ix| (start + t) / ix.comp.ratio > c.index_topk);
        let (mut iw, mut ikv, mut ig) = (vec![0f32; t * iw_n], vec![0f32; t * ic_w], vec![0f32; t * ic_w]);
        {
            let mut jobs: Vec<(&Lin, usize, &mut [f32])> = vec![(&a.wq_a, ql, &mut qa[..]), (&a.wkv, hd, &mut kv[..])];
            if let Some(cp) = &a.comp {
                jobs.push((&cp.wkv, cw, &mut ckv[..]));
                jobs.push((&cp.wgate, cw, &mut cg[..]));
            }
            if let Some(ix) = &a.indexer {
                jobs.push((&ix.proj, iw_n, &mut iw[..]));
                jobs.push((&ix.comp.wkv, ic_w, &mut ikv[..]));
                jobs.push((&ix.comp.wgate, ic_w, &mut ig[..]));
            }
            linear_multi(&mut jobs, h, xa, t);
        }
        rmsnorm_f32w_rows_inplace(&mut qa, ql, &a.q_norm, eps);
        let mut q = vec![0f32; t * nh * hd];
        linear(&a.wq_b, nh * hd, ql, &qa, t, &mut q);
        // Per head: weightless RMS norm, rotated tail.
        let half = cos.len() / t;
        for_chunks(&mut q, hd, t * nh > 64, |i, qh| {
            let ti = i / nh;
            let s = 1.0 / (dot(qh, qh) / hd as f32 + eps).sqrt();
            scale_inplace(qh, s);
            rope_tail(qh, &cos[ti * half..(ti + 1) * half], &sin[ti * half..(ti + 1) * half], false);
        });
        norm_rope_rows(&mut kv, hd, Some(&a.kv_norm), eps, cos, sin);
        debug_assert_eq!(st.raw_start + st.raw.len() / hd, start);
        st.raw.extend_from_slice(&kv);
        if let (Some(cp), Some(cs)) = (&a.comp, st.comp.as_mut()) {
            compress(c, cp, cs, &ckv, &cg, t, start, &self.inv_comp);
        }
        // The indexer's choice per query (None: every visible compressed key).
        let mut sel: Vec<Option<Vec<u32>>> = vec![None; t];
        if let (Some(ix), Some(is)) = (&a.indexer, st.idx.as_mut()) {
            compress(c, &ix.comp, is, &ikv, &ig, t, start, &self.inv_comp);
        }
        if let (true, Some(ix), Some(is)) = (choose, &a.indexer, st.idx.as_ref()) {
            let (ni, di) = (c.index_n_heads, c.index_head_dim);
            let mut iq = vec![0f32; t * ni * di];
            linear(&ix.wq, ni * di, ql, &qa, t, &mut iq);
            for_chunks(&mut iq, di, t * ni > 64, |i, qh| {
                let ti = i / ni;
                rope_tail(qh, &cos[ti * half..(ti + 1) * half], &sin[ti * half..(ti + 1) * half], false);
            });
            let ws = (di as f32).powf(-0.5) * (ni as f32).powf(-0.5);
            iw.iter_mut().for_each(|w| *w *= ws);
            sel = select(c, &iq, &iw, is, t, start);
        }
        let mut att = vec![0f32; t * nh * hd];
        attend(c, &a.sink, &q, st, st.comp.as_ref(), &sel, layer.ratio, t, start, &mut att);
        // Undo the rotation of the values' tails at each query's position.
        for_chunks(&mut att, hd, t * nh > 64, |i, oh| {
            let ti = i / nh;
            rope_tail(oh, &cos[ti * half..(ti + 1) * half], &sin[ti * half..(ti + 1) * half], true);
        });
        // ERNIE 5.5: the heads mixed, and a gate from the query latent on the grouped output.
        let gate = self.ern.as_ref().map(|e| e.mix_and_gate(l, &qa, &mut att, t));
        grouped_out(c, a, &att, t, gate.as_deref(), out);
    }
}

/// The grouped output projection: each group of heads through its `wo_a` block, then `wo_b`.
/// `gate` (`[t, groups * o_lora]`, ERNIE 5.5): its sigmoid scales what `wo_b` reads.
fn grouped_out(c: &DeepSeek4Config, a: &Attn, att: &[f32], t: usize, gate: Option<&[f32]>, out: &mut [f32]) {
    let gated = |y: &mut [f32]| {
        if let Some(g) = gate {
            y.iter_mut().zip(g).for_each(|(v, &g)| *v *= sigmoid(g));
        }
    };
    let (h, nh, hd, g, r) = (c.hidden_size, c.num_attention_heads, c.head_dim, c.o_groups, c.o_lora_rank);
    let gd = nh * hd / g;
    let batched = t < GEMM_MIN
        && a.wo_a
            .iter()
            .all(|w| w.active_lora().is_none() && crate::model::cpu_decode_kernels(w, r, gd, t));
    if batched {
        // Short passes on the CPU decode kernels: every group's matmul in one parallel region,
        // each over its own quantized slice of the heads (the same rows `linear` would give).
        let xs: Vec<crate::quant::QAct> = (0..g)
            .map(|gi| {
                let mut xi = vec![0f32; t * gd];
                for ti in 0..t {
                    xi[ti * gd..(ti + 1) * gd].copy_from_slice(&att[ti * nh * hd + gi * gd..ti * nh * hd + (gi + 1) * gd]);
                }
                crate::quant::quantize_act_n(&xi, t, gd, crate::quant::act_planes(crate::quant::ActUse::Dense))
            })
            .collect();
        let mut ys = vec![vec![0f32; t * r]; g];
        let mut jobs: Vec<(&Lin, usize, &mut [f32])> = a
            .wo_a
            .iter()
            .zip(ys.iter_mut())
            .enumerate()
            .map(|(gi, (w, y))| (w, gi, &mut y[..]))
            .collect();
        crate::model::linear_batch_q(&xs, &mut jobs);
        drop(jobs);
        let mut y = vec![0f32; t * g * r];
        for (gi, yi) in ys.iter().enumerate() {
            for ti in 0..t {
                y[(ti * g + gi) * r..(ti * g + gi + 1) * r].copy_from_slice(&yi[ti * r..(ti + 1) * r]);
            }
        }
        gated(&mut y);
        linear(&a.wo_b, h, g * r, &y, t, out);
        return;
    }
    if t < GEMM_MIN {
        // Short passes: each group on the decode kernels (the grouped GEMM pads to whole tiles).
        let mut y = vec![0f32; t * g * r];
        let mut xi = vec![0f32; t * gd];
        let mut yi = vec![0f32; t * r];
        for (gi, w) in a.wo_a.iter().enumerate() {
            for ti in 0..t {
                xi[ti * gd..(ti + 1) * gd].copy_from_slice(&att[ti * nh * hd + gi * gd..ti * nh * hd + (gi + 1) * gd]);
            }
            linear(w, r, gd, &xi, t, &mut yi);
            for ti in 0..t {
                y[(ti * g + gi) * r..(ti * g + gi + 1) * r].copy_from_slice(&yi[ti * r..(ti + 1) * r]);
            }
        }
        gated(&mut y);
        linear(&a.wo_b, h, g * r, &y, t, out);
        return;
    }
    let mut xg = vec![0f32; g * t * gd];
    for ti in 0..t {
        for gi in 0..g {
            xg[(gi * t + ti) * gd..(gi * t + ti + 1) * gd].copy_from_slice(&att[ti * nh * hd + gi * gd..ti * nh * hd + (gi + 1) * gd]);
        }
    }
    let mut yg = crate::mistral4::per_head(&a.wo_a, &xg, t, gd, r);
    // (The grouped GEMM is the base product: a group's LoRA update is added here.)
    for (gi, w) in a.wo_a.iter().enumerate() {
        if let Some(d) = w.active_lora() {
            d.apply(&xg[gi * t * gd..(gi + 1) * t * gd], t, &mut yg[gi * t * r..(gi + 1) * t * r]);
        }
    }
    let mut y = vec![0f32; t * g * r];
    for ti in 0..t {
        for gi in 0..g {
            y[(ti * g + gi) * r..(ti * g + gi + 1) * r].copy_from_slice(&yg[(gi * t + ti) * r..(gi * t + ti + 1) * r]);
        }
    }
    gated(&mut y);
    linear(&a.wo_b, h, g * r, &y, t, out);
}

/// Appends the projected rows of `t` tokens at `start..` to a compressor's state (`kvr`, `gr`:
/// `[t, width]`, gate logits without the position bias) and pools every window they complete.
#[allow(clippy::too_many_arguments)]
fn compress(c: &DeepSeek4Config, cp: &Compressor, cs: &mut CompState, kvr: &[f32], gr: &[f32], t: usize, start: usize, inv: &[f32]) {
    let (r, w) = (cp.ratio, cp.width());
    debug_assert_eq!(cs.rows_start + cs.rows(), start);
    for ti in 0..t {
        let p = start + ti;
        cs.kv.extend_from_slice(&kvr[ti * w..(ti + 1) * w]);
        let j = p % r;
        cs.sc
            .extend(gr[ti * w..(ti + 1) * w].iter().zip(&cp.ape[j * w..(j + 1) * w]).map(|(a, b)| a + b));
        if (p + 1).is_multiple_of(r) {
            let w0 = p + 1 - r;
            debug_assert_eq!(cs.n, w0 / r);
            let key = pool(c, cp, cs, w0, inv);
            cs.keys.extend_from_slice(&key);
            cs.n += 1;
        }
    }
}

/// The compressed key of the window starting at `w0`.
fn pool(c: &DeepSeek4Config, cp: &Compressor, cs: &CompState, w0: usize, inv: &[f32]) -> Vec<f32> {
    let (r, d, w) = (cp.ratio, cp.d, cp.width());
    let row = |p: usize| (p - cs.rows_start) * w;
    // Slots: with overlap, the previous window's first series, then this window's second series.
    let mut slots: Vec<usize> = Vec::with_capacity(2 * r);
    let mut cols: Vec<usize> = Vec::with_capacity(2 * r);
    if cp.overlap() && w0 >= r {
        for p in w0 - r..w0 {
            slots.push(row(p));
            cols.push(0);
        }
    }
    for p in w0..w0 + r {
        slots.push(row(p));
        cols.push(if cp.overlap() { d } else { 0 });
    }
    let mut key = vec![0f32; d];
    let mut s = vec![0f32; slots.len()];
    for (ch, k) in key.iter_mut().enumerate() {
        for (i, (&o, &co)) in slots.iter().zip(&cols).enumerate() {
            s[i] = cs.sc[o + co + ch];
        }
        let m = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut tot = 0.0;
        let mut acc = 0.0;
        for (i, (&o, &co)) in slots.iter().zip(&cols).enumerate() {
            let e = (s[i] - m).exp();
            tot += e;
            acc += e * cs.kv[o + co + ch];
        }
        *k = acc / tot;
    }
    rmsnorm_f32w_inplace(&mut key, &cp.norm, c.rms_norm_eps as f32);
    let (cos, sin) = rope_tables(&[w0], inv);
    rope_tail(&mut key, &cos, &sin, false);
    key
}

/// The lightning indexer's choice for each query of the pass: the `index_topk` compressed keys of
/// highest `sum_h w_h relu(q_h . k)` among the visible ones (None when there are no more than
/// that). `iq` `[t, heads, dim]` (rotated), `iw` `[t, heads]` (scaled).
fn select(c: &DeepSeek4Config, iq: &[f32], iw: &[f32], is: &CompState, t: usize, start: usize) -> Vec<Option<Vec<u32>>> {
    let topk = c.index_topk;
    select_with(c, iq, iw, is, t, start, &|_, s| top_positions(s, topk))
}

/// [`select`] with the choice left to `finish`: for each query that sees more than `index_topk`
/// compressed keys, `finish(query, scores of its visible keys)` (None for the other queries).
fn select_with<R: Send>(
    c: &DeepSeek4Config,
    iq: &[f32],
    iw: &[f32],
    is: &CompState,
    t: usize,
    start: usize,
    finish: &(dyn Fn(usize, &mut [f32]) -> R + Sync),
) -> Vec<Option<R>> {
    select_lag(c, iq, iw, is, t, start, 0, finish)
}

/// [`select_with`] over the keys at least `lag` positions before each query (ERNIE 5.5's indexer
/// leaves the sliding window out: `lag` = the window).
#[allow(clippy::too_many_arguments)]
fn select_lag<R: Send>(
    c: &DeepSeek4Config,
    iq: &[f32],
    iw: &[f32],
    is: &CompState,
    t: usize,
    start: usize,
    lag: usize,
    finish: &(dyn Fn(usize, &mut [f32]) -> R + Sync),
) -> Vec<Option<R>> {
    select_cand(c, iq, iw, is, t, start, lag, None, finish)
}

/// [`select_lag`] where some queries may only choose inside blocks of keys (`cand`: per query the
/// sorted blocks, None for all, and the block size; DeepSeek V4.1's candidate blocks): those
/// queries score only the keys of their blocks, the others are left at minus infinity.
#[allow(clippy::too_many_arguments)]
fn select_cand<R: Send>(
    c: &DeepSeek4Config,
    iq: &[f32],
    iw: &[f32],
    is: &CompState,
    t: usize,
    start: usize,
    lag: usize,
    cand: Option<(&[Option<Vec<u32>>], usize)>,
    finish: &(dyn Fn(usize, &mut [f32]) -> R + Sync),
) -> Vec<Option<R>> {
    let (ni, di, topk, r) = (c.index_n_heads, c.index_head_dim, c.index_topk, is.ratio);
    let mut sel: Vec<Option<R>> = (0..t).map(|_| None).collect();
    // The keys query `i` may choose from.
    let seen = |i: usize| (start + i + 1).saturating_sub(lag) / r;
    let blocks_of = |i: usize| cand.and_then(|(cb, _)| cb.get(i)).and_then(Option::as_deref);
    let all: Vec<usize> = (0..t).filter(|&i| seen(i) > topk).collect();
    // Queries restricted to blocks: each one's scores over its blocks' keys (the per-key
    // arithmetic of the decode path), in parallel over the queries.
    let (restricted, rows): (Vec<usize>, Vec<usize>) = all.into_iter().partition(|&i| blocks_of(i).is_some());
    if !restricted.is_empty() {
        let _timer = prof::start(Cat::Attention);
        let bs = cand.unwrap().1;
        let keys = &is.keys;
        let mut res: Vec<Option<R>> = (0..restricted.len()).map(|_| None).collect();
        let rp = SendPtrV(res.as_mut_ptr());
        crate::pool::run(restricted.len(), &|ri| {
            let i = restricted[ri];
            let nv = seen(i);
            let mut s = vec![f32::NEG_INFINITY; nv];
            let qs: Vec<&[f32]> = (0..ni).map(|hh| &iq[(i * ni + hh) * di..(i * ni + hh + 1) * di]).collect();
            let mut d = vec![0f32; ni];
            for &b in blocks_of(i).unwrap() {
                for wi in (b as usize * bs)..((b as usize + 1) * bs).min(nv) {
                    crate::attn::dots(&qs, &keys[wi * di..(wi + 1) * di], &mut d);
                    let mut acc = 0f32;
                    for hh in 0..ni {
                        acc += iw[i * ni + hh] * d[hh].max(0.0);
                    }
                    s[wi] = acc;
                }
            }
            // SAFETY: each task writes its own slot.
            unsafe { *rp.get().add(ri) = Some(finish(i, &mut s)) };
        });
        for (&i, v) in restricted.iter().zip(res) {
            sel[i] = v;
        }
    }
    if rows.is_empty() {
        return sel;
    }
    let _timer = prof::start(Cat::Attention);
    let keys = &is.keys;
    let score_row = |i: usize, sc: &dyn Fn(usize, usize) -> f32| -> R {
        let nv = seen(i);
        let mut s = vec![0f32; nv];
        for (wi, o) in s.iter_mut().enumerate() {
            let mut acc = 0f32;
            for hh in 0..ni {
                acc += iw[i * ni + hh] * sc(hh, wi).max(0.0);
            }
            *o = acc;
        }
        finish(i, &mut s)
    };
    let mut out: Vec<Option<R>> = (0..rows.len()).map(|_| None).collect();
    let op = SendPtrV(out.as_mut_ptr());
    if t < GEMM_MIN && rows.len() < crate::pool::threads() {
        // Few queries (decode, verification): each one's scores in parallel over blocks of
        // compressed keys (the same per-key arithmetic as `score_row`), then its top-k.
        for (ri, &i) in rows.iter().enumerate() {
            let nv = seen(i);
            let mut s = vec![0f32; nv];
            let sp = SendPtr(s.as_mut_ptr());
            let qs: Vec<&[f32]> = (0..ni).map(|hh| &iq[(i * ni + hh) * di..(i * ni + hh + 1) * di]).collect();
            let kb = nv.div_ceil(4 * crate::pool::threads()).max(16);
            crate::pool::run(nv.div_ceil(kb), &|b| {
                let mut d = vec![0f32; ni];
                for wi in b * kb..((b + 1) * kb).min(nv) {
                    crate::attn::dots(&qs, &keys[wi * di..(wi + 1) * di], &mut d);
                    let mut acc = 0f32;
                    for hh in 0..ni {
                        acc += iw[i * ni + hh] * d[hh].max(0.0);
                    }
                    // SAFETY: each task writes its own block of `s`.
                    unsafe { *sp.get().add(wi) = acc };
                }
            });
            out[ri] = Some(finish(i, &mut s));
        }
    } else if t < GEMM_MIN {
        crate::pool::run(rows.len(), &|ri| {
            let i = rows[ri];
            let v = score_row(i, &|hh, wi| {
                dot(&iq[(i * ni + hh) * di..(i * ni + hh + 1) * di], &keys[wi * di..(wi + 1) * di])
            });
            // SAFETY: each task writes its own slot.
            unsafe { *op.get().add(ri) = Some(v) };
        });
    } else {
        // Blocks of queries against tiles of keys: every key is read once per block of queries
        // and the GEMM output held stays bounded at any context length; each query keeps its
        // head-summed scores.
        const QB: usize = 64;
        const KT: usize = 8192;
        for (bi, blk) in rows.chunks(QB).enumerate() {
            let mut qb = vec![0f32; blk.len() * ni * di];
            for (k, &i) in blk.iter().enumerate() {
                qb[k * ni * di..(k + 1) * ni * di].copy_from_slice(&iq[i * ni * di..(i + 1) * ni * di]);
            }
            let mut sv: Vec<Vec<f32>> = blk.iter().map(|&i| vec![0f32; seen(i)]).collect();
            let nb = blk.iter().map(|&i| seen(i)).max().unwrap_or(0);
            for k0 in (0..nb).step_by(KT) {
                let k1 = (k0 + KT).min(nb);
                let kt = k1 - k0;
                let sc = crate::sd::ops::matmul_f32(&keys[k0 * di..k1 * di], kt, di, &qb, blk.len() * ni);
                let svp = SendPtrV(sv.as_mut_ptr());
                crate::pool::run(blk.len(), &|k| {
                    // SAFETY: each task writes its own query's scores.
                    let s = unsafe { &mut *svp.get().add(k) };
                    for wi in k0..k1.min(s.len()) {
                        let mut acc = 0f32;
                        for hh in 0..ni {
                            acc += iw[blk[k] * ni + hh] * sc[(k * ni + hh) * kt + wi - k0].max(0.0);
                        }
                        s[wi] = acc;
                    }
                });
            }
            let svp = SendPtrV(sv.as_mut_ptr());
            crate::pool::run(blk.len(), &|k| {
                // SAFETY: each task takes its own query's scores and writes its own slot.
                let v = finish(blk[k], unsafe { &mut *svp.get().add(k) });
                unsafe { *op.get().add(bi * QB + k) = Some(v) };
            });
        }
    }
    for (&i, v) in rows.iter().zip(out) {
        sel[i] = v;
    }
    sel
}

/// Attention of each query to its window of raw keys and its compressed keys, with the sinks;
/// `q` `[t, heads, hd]`, `out` the same.
#[allow(clippy::too_many_arguments)]
fn attend(
    c: &DeepSeek4Config,
    sink: &[f32],
    q: &[f32],
    st: &LayerState,
    comp: Option<&CompState>,
    sel: &[Option<Vec<u32>>],
    ratio: usize,
    t: usize,
    start: usize,
    out: &mut [f32],
) {
    let dims = (c.num_attention_heads, c.head_dim, c.sliding_window);
    attend_dims(dims, sink, q, st, comp, sel, ratio, t, start, out)
}

/// [`attend`] with `dims` heads of `dims.1` and a window of `dims.2` (the MLA layers of ERNIE 5.5
/// have their own).
#[allow(clippy::too_many_arguments)]
fn attend_dims(
    dims: (usize, usize, usize),
    sink: &[f32],
    q: &[f32],
    st: &LayerState,
    comp: Option<&CompState>,
    sel: &[Option<Vec<u32>>],
    ratio: usize,
    t: usize,
    start: usize,
    out: &mut [f32],
) {
    let _timer = prof::start(Cat::Attention);
    let (nh, hd, win) = dims;
    let scale = (hd as f32).powf(-0.5);
    let raw = |p: usize| &st.raw[(p - st.raw_start) * hd..(p - st.raw_start + 1) * hd];
    let ckey = |w: usize| &comp.unwrap().keys[w * hd..(w + 1) * hd];
    // The keys of query `i`: window positions, then compressed entries.
    let keys_of = |i: usize| -> (std::ops::Range<usize>, Vec<u32>) {
        let p = start + i;
        let lo = (p + 1).saturating_sub(win);
        let cks: Vec<u32> = match &sel[i] {
            Some(s) => s.clone(),
            None => (0..(p + 1).checked_div(ratio).unwrap_or(0) as u32).collect(),
        };
        (lo..p + 1, cks)
    };
    if t < GEMM_MIN {
        // Every head shares the one key-value head: the shared-row kernel reads each key once
        // per phase for all 64 heads (see `crate::attn`). Per head: scaled scores, softmax with
        // the sink, `o = sum_j (e_j / tot) k_j` in key order, as a per-head loop would.
        let lists: Vec<(std::ops::Range<usize>, Vec<u32>)> = (0..t).map(keys_of).collect();
        let key = |i: usize, j: usize| -> &[f32] {
            let (wr, cks) = &lists[i];
            if j < wr.len() {
                raw(wr.start + j)
            } else {
                ckey(cks[j - wr.len()] as usize)
            }
        };
        crate::attn::attend_shared(
            t,
            nh,
            hd,
            &|i| lists[i].0.len() + lists[i].1.len(),
            &|i, keys, sc| {
                let qs: Vec<&[f32]> = (0..nh).map(|hh| &q[(i * nh + hh) * hd..(i * nh + hh + 1) * hd]).collect();
                crate::attn::score_rows(&qs, keys, &|j| key(i, j), Some(scale), sc);
            },
            &|_, hh, s| {
                let m = s.iter().copied().fold(sink[hh], f32::max);
                let mut tot = (sink[hh] - m).exp();
                for v in s.iter_mut() {
                    *v = (*v - m).exp();
                    tot += *v;
                }
                s.iter_mut().for_each(|p| *p /= tot);
            },
            &key,
            &|i, hh| (i * nh + hh) * hd,
            out,
        );
        return;
    }
    // On Metal, blocks of queries with a table of their keys (the block's window positions, then
    // the compressed keys any of them chose): each head reads only its own query's rows.
    #[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64"))]
    if hd == 512 && crate::gpu::active().is_some() {
        const QB: usize = 256;
        let mut done = true;
        for b0 in (0..t).step_by(QB) {
            let b1 = (b0 + QB).min(t);
            let wlo = (start + b0 + 1).saturating_sub(win);
            let nw = start + b1 - wlo;
            let lists: Vec<(std::ops::Range<usize>, Vec<u32>)> = (b0..b1).map(keys_of).collect();
            let mut uni: Vec<u32> = lists.iter().flat_map(|l| l.1.iter().copied()).collect();
            uni.sort_unstable();
            uni.dedup();
            let mut table = vec![0f32; (nw + uni.len()) * hd];
            for_chunks(&mut table, hd, true, |r, row| {
                row.copy_from_slice(if r < nw { raw(wlo + r) } else { ckey(uni[r - nw] as usize) });
            });
            let (mut idx, mut meta) = (Vec::new(), Vec::with_capacity(2 * (b1 - b0)));
            for (wr, cks) in &lists {
                meta.extend([idx.len() as u32, (wr.len() + cks.len()) as u32]);
                idx.extend(wr.clone().map(|j| (j - wlo) as u32));
                idx.extend(cks.iter().map(|w| (nw + uni.binary_search(w).unwrap()) as u32));
            }
            let (qs, os) = (&q[b0 * nh * hd..b1 * nh * hd], &mut out[b0 * nh * hd..b1 * nh * hd]);
            if !crate::metal::ds4::attend(qs, &table, &idx, &meta, sink, nh, scale, os) {
                done = false;
                break;
            }
        }
        if done {
            return;
        }
    }
    // Blocks of queries: scores and outputs as GEMMs over the union of their keys (the window
    // positions of the block, then the compressed keys any of its queries chose, in order), so
    // that a long context costs the chosen keys and not every compressed key.
    const B: usize = 32;
    for b0 in (0..t).step_by(B) {
        let b1 = (b0 + B).min(t);
        let (pf, pl) = (start + b0, start + b1 - 1);
        let wlo = (pf + 1).saturating_sub(win);
        let nw = pl + 1 - wlo;
        let lists: Vec<(std::ops::Range<usize>, Vec<u32>)> = (b0..b1).map(keys_of).collect();
        let mut uni: Vec<u32> = lists.iter().flat_map(|l| l.1.iter().copied()).collect();
        uni.sort_unstable();
        uni.dedup();
        // Each query's compressed keys as columns of the union.
        let cols: Vec<Vec<usize>> = lists
            .iter()
            .map(|(_, cks)| cks.iter().map(|w| nw + uni.binary_search(w).unwrap()).collect())
            .collect();
        let nk = nw + uni.len();
        let nkp = nk.next_multiple_of(32);
        let mut km = vec![0f32; nkp * hd];
        for j in 0..nw {
            km[j * hd..(j + 1) * hd].copy_from_slice(raw(wlo + j));
        }
        for (u, &w) in uni.iter().enumerate() {
            km[(nw + u) * hd..(nw + u + 1) * hd].copy_from_slice(ckey(w as usize));
        }
        let rows = (b1 - b0) * nh;
        let sc = crate::sd::ops::matmul_f32(&km, nkp, hd, &q[b0 * nh * hd..b1 * nh * hd], rows);
        let mut p = vec![0f32; rows * nkp];
        for_chunks(&mut p, nkp, true, |r, pr| {
            let qi = r / nh;
            let hh = r % nh;
            let (wr, cc) = (lists[qi].0.clone(), &cols[qi]);
            let s = &sc[r * nkp..(r + 1) * nkp];
            let mut m = sink[hh];
            for j in wr.clone() {
                m = m.max(s[j - wlo] * scale);
            }
            for &c in cc {
                m = m.max(s[c] * scale);
            }
            let mut tot = (sink[hh] - m).exp();
            for j in wr {
                let e = (s[j - wlo] * scale - m).exp();
                pr[j - wlo] = e;
                tot += e;
            }
            for &c in cc {
                let e = (s[c] * scale - m).exp();
                pr[c] = e;
                tot += e;
            }
            let inv = 1.0 / tot;
            pr.iter_mut().for_each(|v| *v *= inv);
        });
        // O = P K: the keys transposed as the "weights".
        let mut kt = vec![0f32; hd * nkp];
        for_chunks(&mut kt, nkp, true, |d, row| {
            for (j, x) in row.iter_mut().enumerate() {
                *x = km[j * hd + d];
            }
        });
        let o = crate::sd::ops::matmul_f32(&kt, hd, nkp, &p, rows);
        out[b0 * nh * hd..b1 * nh * hd].copy_from_slice(&o);
    }
}

/// The routing of one token (`logits` over the experts) as the reference's `Gate`.
fn route(c: &DeepSeek4Config, m: &Moe, logits: &[f32], token: u32, image: bool) -> Vec<(usize, f32)> {
    let k = c.num_experts_per_tok;
    let scores: Vec<f32> = match c.scoring_func.as_str() {
        "softmax" => {
            let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = logits.iter().map(|&v| (v - mx).exp()).collect();
            let s: f32 = e.iter().sum();
            e.into_iter().map(|v| v / s).collect()
        }
        "sigmoid" => logits.iter().map(|&v| sigmoid(v)).collect(),
        // sqrt(softplus), softplus as torch (linear above 20).
        _ => logits.iter().map(|&v| if v > 20.0 { v } else { v.exp().ln_1p() }.sqrt()).collect(),
    };
    let idx: Vec<usize> = match &m.pick {
        Pick::Hash(tab) => tab[token as usize * k..(token as usize + 1) * k]
            .iter()
            .map(|&e| e as usize)
            .collect(),
        Pick::Score(bias) => {
            let bias = if image {
                m.bias_vl.as_ref().or(bias.as_ref())
            } else {
                bias.as_ref()
            };
            let sel: Vec<f32> = match bias {
                Some(b) => scores.iter().zip(b).map(|(s, b)| s + b).collect(),
                None => scores.clone(),
            };
            let mut idx: Vec<usize> = (0..sel.len()).collect();
            idx.sort_by(|&a, &b| sel[b].total_cmp(&sel[a]).then(a.cmp(&b)));
            idx.truncate(k);
            idx
        }
    };
    let mut w: Vec<f32> = idx.iter().map(|&i| scores[i]).collect();
    if c.v41 {
        // V4.1: `norm_topk_prob`, whatever the scoring function.
        if c.norm_topk_prob && k > 1 {
            let s: f32 = w.iter().sum::<f32>() + 1e-20;
            w.iter_mut().for_each(|v| *v /= s);
        }
    } else if c.scoring_func != "softmax" {
        let s: f32 = w.iter().sum();
        w.iter_mut().for_each(|v| *v /= s);
    }
    let rs = c.routed_scaling_factor as f32;
    idx.into_iter().zip(w).map(|(i, v)| (i, v * rs)).collect()
}

/// The last tokens of a pass of more than that many whose routed experts a streamed V4.1 model
/// asks its part cache to keep ([`crate::stream::StreamHook::keep_parts`]): the first decode
/// steps after a prompt route to them more than to what the cache holds of the text before, of
/// another subject or the same. DeepSeek-V4.1-Flash-1214 AD-MXFP4 (40 layers of 384 experts, a
/// part cache of 3,360 of them), the routes of two 620-640-token prompts and their 200-token
/// replies replayed against the cache the other's reply left: the first 10 steps miss 67 and 74
/// experts a step of 240 keeping nothing, 48 and 56 keeping the last 8 tokens' experts, 39 and
/// 51 the last 16, 29 and 48 the last 24, 30 and 50 the last 32. Measured on the model
/// (docs/deepseek-v4.md): 40 and 61 against 86 and 92.
pub(crate) const STREAM_KEEP_TAIL: usize = 24;

/// The MoE block of the target or of a DSpark stage (`hook`: neuron edits of the shared expert
/// and of the routed ones, on the input of their down projection). `image`: the tokens inside an
/// image span (V4.1's own selection bias; empty: none). `keep`: called before `need` in a pass
/// of more than [`STREAM_KEEP_TAIL`] tokens with the experts of its last tokens, the last
/// token's first.
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_forward(
    c: &DeepSeek4Config,
    m: &Moe,
    x: &[f32],
    tokens: &[u32],
    image: &[bool],
    t: usize,
    y: &mut [f32],
    need: NeedExperts,
    keep: NeedExperts,
    hook: Option<&NeuronHook>,
) {
    let h = c.hidden_size;
    let s = &m.shared;
    let shared = crate::moe::Shared {
        gate: &s.gate,
        up: &s.up,
        down: &s.down,
        inter: s.inter,
        act: if s.limit > 0.0 { Act::SiluClamp(s.limit) } else { Act::Silu },
        hook: hook.filter(|k| k.edits(Target::Shared)),
        scale: None,
    };
    let ph = prof::phase(8, "router");
    let ne = m.experts.n_experts();
    let mut logits = vec![0f32; t * ne];
    if t == 1 {
        // One token: the experts' rows (7.9 MB of a V4.1 layer) over the threads.
        const RB: usize = 16;
        for_chunks(&mut logits, RB, true, |bi, lg| {
            for (j, v) in lg.iter_mut().enumerate() {
                let e = bi * RB + j;
                *v = m.router.dot_row(e, h, x);
            }
        });
    } else if t >= 64 {
        // Prefill chunks: one f32 GEMM (a 2048-token chunk spent 37 ms per layer in dot products).
        logits = gpu_exact(if c.v41 { 32 } else { 0 }, t, || {
            crate::sd::ops::matmul_f32(&m.router.f32(), ne, h, x, t)
        });
    } else {
        // (Short passes keep the one-token arithmetic: speculative verification reproduces
        // plain decoding.)
        for_chunks(&mut logits, ne, true, |ti, lg| {
            for (e, v) in lg.iter_mut().enumerate() {
                *v = m.router.dot_row(e, h, &x[ti * h..(ti + 1) * h]);
            }
        });
    }
    let routes: Vec<_> = logits
        .chunks(ne)
        .zip(tokens)
        .enumerate()
        .map(|(i, (lg, &tk))| route(c, m, lg, tk, image.get(i).copied().unwrap_or(false)))
        .collect();
    drop(ph);
    route_trace(c, m, &logits, &routes);
    if let Some(keep) = keep.filter(|_| t > STREAM_KEEP_TAIL) {
        let mut ids: Vec<usize> = Vec::new();
        for r in routes.iter().rev().take(STREAM_KEEP_TAIL) {
            for e in r {
                if !ids.contains(&e.0) {
                    ids.push(e.0);
                }
            }
        }
        keep(&ids);
    }
    let _p = prof::phase(10, "experts");
    gpu_exact(if c.v41 { 64 } else { 0 }, t, || {
        m.experts.forward(x, t, h, &routes, y, need, hook, Some(&shared))
    });
}

/// Debug (`OXINFER_DS4_ROUTE_TRACE=FILE`): appends a line per MoE block run on the CPU, for each
/// token of the pass (separated by `|`) its experts and the margin of the choice, the selection
/// score of the last expert taken less that of the best one left out (V4.1's scoring, text
/// positions). To replay a run against an expert cache policy, and to find where two runs of
/// the same tokens route differently: a choice with a margin near 0 turns on the rounding of
/// the pass, and the token's output with it.
fn route_trace(c: &DeepSeek4Config, m: &Moe, logits: &[f32], routes: &[Vec<(usize, f32)>]) {
    use std::io::Write;
    static F: std::sync::OnceLock<Option<std::sync::Mutex<std::io::BufWriter<std::fs::File>>>> = std::sync::OnceLock::new();
    let f = F.get_or_init(|| {
        let p = std::env::var_os("OXINFER_DS4_ROUTE_TRACE")?;
        let f = std::fs::OpenOptions::new().create(true).append(true).open(p).ok()?;
        Some(std::sync::Mutex::new(std::io::BufWriter::new(f)))
    });
    let Some(f) = f else { return };
    let ne = c.n_routed_experts;
    let bias = match &m.pick {
        Pick::Score(b) => b.as_deref(),
        Pick::Hash(_) => None,
    };
    let mut f = f.lock().unwrap();
    for (i, r) in routes.iter().enumerate() {
        let _ = write!(f, "{}", if i > 0 { " |" } else { "" });
        for e in r {
            let _ = write!(f, " {}", e.0);
        }
        let mut sel: Vec<f32> = logits[i * ne..(i + 1) * ne]
            .iter()
            .enumerate()
            .map(|(e, &v)| if v > 20.0 { v } else { v.exp().ln_1p() }.sqrt() + bias.map_or(0.0, |b| b[e]))
            .collect();
        sel.sort_by(|a, b| b.total_cmp(a));
        if let (Some(a), Some(b)) = (sel.get(r.len().wrapping_sub(1)), sel.get(r.len())) {
            let _ = write!(f, " m{:.5}", a - b);
        }
    }
    let _ = writeln!(f);
    let _ = f.flush();
}

/// The products of a pass of `t` tokens that run with exact operands on the GPU
/// ([`crate::gpu::exact_here`]) where its matrix products otherwise round their operands to
/// half precision, as a mask: 1 the attention's input projections, 2 `wq_b`, 4 the indexer's
/// projections, 8 attention itself, 16 the output projection, 32 the router's GEMM, 64 the
/// experts, 128 the engram projection (V4.1 only: V4's passes are as they were).
/// `OXINFER_DS4_GPU_EXACT` (a number) says which for every
/// pass; by default [`GPU_EXACT`] for the passes of up to [`GPU_EXACT_ROWS`] tokens and none
/// for the longer ones.
pub(crate) fn gpu_exact_mask(t: usize) -> u32 {
    static M: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    let set = *M.get_or_init(|| std::env::var("OXINFER_DS4_GPU_EXACT").ok().and_then(|v| v.trim().parse().ok()));
    set.unwrap_or(if t <= GPU_EXACT_ROWS { GPU_EXACT } else { 0 })
}

/// The exact products of a short pass ([`gpu_exact_mask`]): the experts, the attention's input
/// and output projections and `wq_b`. On the 1214 checkpoint's 95-token prompt of
/// docs/deepseek-v4.md they bring a Metal pass from 0.11 to 6e-4 of the float pass's logits
/// (KL 2.0e-4 to 1.2e-10); the experts alone or the projections alone do not (KL 5.9e-4 and
/// 6.0e-4: their errors partly cancel).
pub(crate) const GPU_EXACT: u32 = 1 | 2 | 16 | 64;

/// The longest pass whose products are exact by default. What they cost on an M3 Ultra, the
/// 1214 checkpoint streamed, the same prompt read in turn with and without them, three rounds:
/// nothing measurable at 95 tokens (20.1-20.5 s either way), 2% at 217 (27.1 s against 26.5 s),
/// 7% at 521 (26.9 s against 25.1 s) and 9% at 682 (30.4 s against 27.9 s).
pub(crate) const GPU_EXACT_ROWS: usize = 256;

/// Runs `f`, a product of a pass of `t` tokens, with exact GPU operands when `bit` is in
/// [`gpu_exact_mask`].
pub(crate) fn gpu_exact<R>(bit: u32, t: usize, f: impl FnOnce() -> R) -> R {
    let f = || {
        if gpu_exact_mask(t) & bit != 0 {
            crate::gpu::exact_here(f)
        } else {
            f()
        }
    };
    let (exact, x3) = cpu_exact_mask();
    let exact = exact.unwrap_or_else(|| PASS_EXACT.with(|c| c.get()));
    if (exact | x3) & bit != 0 && crate::kernels::in_lm_prefill() {
        use crate::kernels::{PassKernels, PrefillGemm};
        let g = if exact & bit != 0 {
            PrefillGemm::Exact
        } else {
            PrefillGemm::Int8x3
        };
        return PassKernels::current().with_prefill(g).run(f);
    }
    f()
}

/// [`gpu_exact_mask`]'s bit of the attention's output projection.
pub(crate) const OUT_PROJ: u32 = 16;

/// The shortest prompt pass beside CUDA that takes the CPU's exact kernels for all it leaves
/// to the CPU though its experts are still the CPU's ([`DeepSeek4Model::exact_pass`]; from
/// 1,536 tokens the device has them). The exact experts add 4 to 6 s to a prompt of 300 to
/// 1,000 tokens, so their share falls with its length: DeepSeek-V4.1-Flash-1214 UD-IQ1_S on a
/// DGX Spark, the prompt's seconds with the exact projection alone and with all exact, three
/// rounds in turn: 3.7 to 3.8 and 5.9 to 6.2 at 57 tokens (+60%), 12.5 to 13.4 and 16.6 at
/// 306 (+30%), 21.1 to 21.4 and 26.9 to 27.2 at 634 (+27%), 25.8 to 26.5 and 30.9 to 31.5 at
/// 809 (+19%), 31.7 to 32.4 and 36.1 to 36.4 at 999 (+14%), 39.6 to 40.0 and 40.4 to 40.9 at
/// 1,302 (+2%: the device takes a block's experts from 24 rows each, most blocks' there).
/// What a default may cost is reached near 1,000 tokens. With all exact the pass is 2e-10 to
/// 4e-10 in mean KL from the float pass at 809, 999, 1,042 and 1,302 tokens (2.1e-5, 1.8e-6,
/// 1.4e-3 and 3.8e-3 on two planes); the experts on three planes with the exact projection
/// are 10% at 999 tokens and as near on three of the four, 1.6e-4 at 1,302
/// (docs/deepseek-v4.md).
pub(crate) const EXACT_PASS_FROM: usize = 1024;

thread_local! {
    /// The products ([`gpu_exact_mask`]'s bits) that the pass running on this thread takes on
    /// the CPU's exact kernels where the CPU runs them ([`pass_exact`]).
    static PASS_EXACT: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Runs `f`, a prompt pass, with the products of `mask` on the CPU's exact kernels where the
/// CPU runs them, the rest of the pass on its own.
pub(crate) fn pass_exact<R>(mask: u32, f: impl FnOnce() -> R) -> R {
    struct Back(u32);
    impl Drop for Back {
        fn drop(&mut self) {
            PASS_EXACT.with(|c| c.set(self.0));
        }
    }
    let _back = Back(PASS_EXACT.with(|c| c.replace(mask)));
    f()
}

/// `OXINFER_DS4_CPU_EXACT` and `OXINFER_DS4_CPU_X3`, masks of [`gpu_exact_mask`]'s bits: the
/// products of a prompt pass that the CPU, where it runs them, takes on its exact kernels (in
/// place of the pass's own choice, [`DeepSeek4Model::cpu_rounding_only`]: `0` for none), and
/// those it takes on the three-plane int8 GEMM (none by default), while the rest of the pass
/// keeps its kernels (the two int8 planes). To find which of the products a pass leaves to
/// the CPU beside an accelerator turns a router's tie, and what each costs
/// (docs/deepseek-v4.md: 16 and 64, the attention's output projection and the experts).
fn cpu_exact_mask() -> (Option<u32>, u32) {
    static M: std::sync::OnceLock<(Option<u32>, u32)> = std::sync::OnceLock::new();
    let mask = |name: &str| std::env::var(name).ok().and_then(|v| v.trim().parse().ok());
    *M.get_or_init(|| (mask("OXINFER_DS4_CPU_EXACT"), mask("OXINFER_DS4_CPU_X3").unwrap_or(0)))
}

/// The DSpark draft of DeepSeek V4 (the `mtp.*` stages of deepseek-ai/DeepSeek-V4-Flash-DSpark)
/// and of DeepSeek V4.1 (the `mtp.*` stages of the model's own checkpoint, e.g.
/// deepseek-ai/DeepSeek-V4.1-Flash-1214); llama.cpp's `dflash` GGUF with hyper-connections, its
/// tensors named as the target's by [`gguf_name`]), as the checkpoint's `inference/model.py`:
///
/// - Context: the target's residual (mean of its copies) after a few layers (`dspark_target_layer_ids`,
///   40..42 of 43), concatenated, projected (`main_proj`, GGUF `fc`) and RMS-normed (`main_norm`,
///   `enc.output_norm`); each stage turns that into a key of its sliding window (`kv_norm(wkv(.))`,
///   rotated at the position), the last `sliding_window` positions.
/// - Block: the anchor token (committed, not yet run by the target) at position `n` and
///   `block_size - 1` noise tokens (`dspark_noise_token_id`) after it, through full DeepSeek V4
///   blocks (hyper-connections, MoE, window-only attention) whose queries attend to the window and
///   to the whole block (no causal mask); the draft's own `hc_head` and norm, the target's head.
///   Slot `i` predicts the token at `n + i + 1`.
/// - Markov head: each slot's logits get `markov_w2 markov_w1[prev]`, chained on the drafted tokens
///   (in [`crate::dspark`]); the confidence head reads the collapsed state before the final norm.
///
/// V4.1's stages (`cfg.v41`, the header's `hyper_connection.single_pass`) are V4.1 blocks: the
/// hyper-connections in one pass (a sublayer collapses the copies with the `pre` of the sublayer
/// before it, the first attention reading copy 0; the last MoE's `pre` collapses them for the
/// final norm, there is no `hc_head`), no norm on the query heads, `norm_topk_prob` routing; the
/// features are the residual entering the target layers (after their engram lookup), where V4's
/// are layer outputs.
pub(crate) struct Ds4Draft<'a> {
    pub cfg: DeepSeek4Config,
    stages: Vec<Layer<'a>>,
    fc: Lin<'a>, // [H, n_feat]
    main_norm: Vec<f32>,
    /// None for V4.1's stages.
    hc_head: Option<Hc>,
    norm: Vec<f32>,
    inv: Vec<f32>,
}

impl<'a> Ds4Draft<'a> {
    /// Loads the stages of a draft GGUF (`files`, named by [`gguf_name`]) whose features are
    /// `n_feat` wide.
    pub(crate) fn load(files: &'a ModelFiles, cfg: DeepSeek4Config, quant: Quant, n_feat: usize) -> Result<Self> {
        if cfg.compress_ratios.iter().take(cfg.num_hidden_layers).any(|&r| r != 0) {
            bail!("DeepSeek V4 DSpark draft: compressed attention in a stage is not supported");
        }
        let ld = Loader { files, cfg: &cfg, quant };
        let h = cfg.hidden_size;
        let stages = (0..cfg.num_hidden_layers)
            .map(|l| {
                ld.layer(&format!("layers.{l}."), usize::MAX, 0)
                    .with_context(|| format!("DSpark stage {l}"))
            })
            .collect::<Result<Vec<_>>>()?;
        let (inv, _) = cfg.rope_freqs();
        Ok(Self {
            fc: ld.lin("fc.weight", h, n_feat)?,
            main_norm: ld.getf("enc.output_norm.weight", &[h])?,
            hc_head: if cfg.v41 { None } else { Some(ld.hc_head("")?) },
            norm: ld.getf("norm.weight", &[h])?,
            stages,
            inv,
            cfg,
        })
    }

    pub(crate) fn n_stages(&self) -> usize {
        self.stages.len()
    }

    /// Weight bytes one draft pass reads (routed experts at top-k per slot).
    pub(crate) fn pass_bytes(&self, slots: usize) -> usize {
        let mut n = self.fc.bytes();
        for l in &self.stages {
            let a = &l.attn;
            n += [&a.wq_a, &a.wq_b, &a.wkv, &a.wo_b].iter().map(|w| w.bytes()).sum::<usize>();
            n += a.wo_a.iter().map(|w| w.bytes()).sum::<usize>();
            n += l.moe.shared.bytes() + slots * l.moe.experts.bytes_per_token();
        }
        n
    }

    /// Each stage's window keys (`[t, head_dim]`) for `t` rows of target features (`[t, n_feat]`)
    /// at positions `start..`.
    pub(crate) fn context(&self, feats: &[f32], t: usize, start: usize) -> Vec<Vec<f32>> {
        let c = &self.cfg;
        let (h, hd) = (c.hidden_size, c.head_dim);
        let eps = c.rms_norm_eps as f32;
        let mut x = vec![0f32; t * h];
        linear(&self.fc, h, feats.len() / t, feats, t, &mut x);
        rmsnorm_f32w_rows_inplace(&mut x, h, &self.main_norm, eps);
        let positions: Vec<usize> = (start..start + t).collect();
        let (cos, sin) = rope_tables(&positions, &self.inv);
        self.stages
            .iter()
            .map(|l| {
                let mut kv = vec![0f32; t * hd];
                linear(&l.attn.wkv, hd, h, &x, t, &mut kv);
                norm_rope_rows(&mut kv, hd, Some(&l.attn.kv_norm), eps, &cos, &sin);
                kv
            })
            .collect()
    }

    /// Runs the block whose input embeddings are `emb` (`[nb, H]`: the anchor's, then the noise
    /// token's) at positions `pos..` over each stage's window keys `ctx` (`[n_ctx, head_dim]`);
    /// returns the final-normed states `[nb, H]` and the collapsed states before that norm (what
    /// the confidence head reads).
    pub(crate) fn block(&self, emb: &[f32], nb: usize, pos: usize, ctx: &[&[f32]]) -> (Vec<f32>, Vec<f32>) {
        let c = &self.cfg;
        let (h, n) = (c.hidden_size, c.hc_mult);
        let mut x = vec![0f32; nb * n * h];
        for (i, row) in x.chunks_mut(n * h).enumerate() {
            for k in 0..n {
                row[k * h..(k + 1) * h].copy_from_slice(&emb[i * h..(i + 1) * h]);
            }
        }
        let positions: Vec<usize> = (pos..pos + nb).collect();
        let (cos, sin) = rope_tables(&positions, &self.inv);
        let tokens = vec![0u32; nb];
        // V4.1: the `pre` of the sublayer before (the first attention reads copy 0).
        let mut pre = vec![0f32; nb * n];
        pre.chunks_mut(n).for_each(|p| p[0] = 1.0);
        for (l, layer) in self.stages.iter().enumerate() {
            let mut o = vec![0f32; nb * h];
            if c.v41 {
                let (apre, post, comb) = v41::mixes(c, &layer.hc_attn, &x, nb);
                let xa = v41::collapse(c, &pre, &x, Some(&layer.attn_norm), nb);
                self.attn(&layer.attn, &xa, nb, ctx[l], (&cos, &sin), &mut o);
                hc_post(c, &mut x, &o, &post, &comb, nb);
                let (fpre, post, comb) = v41::mixes(c, &layer.hc_ffn, &x, nb);
                let xf = v41::collapse(c, &apre, &x, Some(&layer.ffn_norm), nb);
                o.fill(0.0);
                moe_forward(c, &layer.moe, &xf, &tokens, &[], nb, &mut o, None, None, None);
                hc_post(c, &mut x, &o, &post, &comb, nb);
                pre = fpre;
                continue;
            }
            let (xa, post, comb) = hc_pre(c, &layer.hc_attn, &layer.attn_norm, &x, nb);
            self.attn(&layer.attn, &xa, nb, ctx[l], (&cos, &sin), &mut o);
            hc_post(c, &mut x, &o, &post, &comb, nb);
            let (xf, post, comb) = hc_pre(c, &layer.hc_ffn, &layer.ffn_norm, &x, nb);
            o.fill(0.0);
            moe_forward(c, &layer.moe, &xf, &tokens, &[], nb, &mut o, None, None, None);
            hc_post(c, &mut x, &o, &post, &comb, nb);
        }
        let raw = match &self.hc_head {
            Some(w) => hc_head(c, w, &x, nb),
            None => v41::collapse(c, &pre, &x, None, nb),
        };
        let mut out = raw.clone();
        rmsnorm_f32w_rows_inplace(&mut out, h, &self.norm, c.rms_norm_eps as f32);
        (out, raw)
    }

    /// A stage's attention: the block's queries over the window keys `ctx` and the block's own
    /// keys, no mask, with the sinks.
    fn attn(&self, a: &Attn, xa: &[f32], nb: usize, ctx: &[f32], rope: (&[f32], &[f32]), out: &mut [f32]) {
        let c = &self.cfg;
        let (h, nh, hd, ql) = (c.hidden_size, c.num_attention_heads, c.head_dim, c.q_lora_rank);
        let eps = c.rms_norm_eps as f32;
        let (cos, sin) = rope;
        let half = cos.len() / nb;
        let mut qa = vec![0f32; nb * ql];
        let mut kv = vec![0f32; nb * hd];
        linear_multi(&mut [(&a.wq_a, ql, &mut qa[..]), (&a.wkv, hd, &mut kv[..])], h, xa, nb);
        rmsnorm_f32w_rows_inplace(&mut qa, ql, &a.q_norm, eps);
        let mut q = vec![0f32; nb * nh * hd];
        linear(&a.wq_b, nh * hd, ql, &qa, nb, &mut q);
        for_chunks(&mut q, hd, false, |i, qh| {
            let ti = i / nh;
            // (V4.1 has no norm on the query heads.)
            if !c.v41 {
                let s = 1.0 / (dot(qh, qh) / hd as f32 + eps).sqrt();
                scale_inplace(qh, s);
            }
            rope_tail(qh, &cos[ti * half..(ti + 1) * half], &sin[ti * half..(ti + 1) * half], false);
        });
        norm_rope_rows(&mut kv, hd, Some(&a.kv_norm), eps, cos, sin);
        let n_ctx = ctx.len() / hd;
        let key = |j: usize| -> &[f32] {
            if j < n_ctx {
                &ctx[j * hd..(j + 1) * hd]
            } else {
                &kv[(j - n_ctx) * hd..(j - n_ctx + 1) * hd]
            }
        };
        let scale = (hd as f32).powf(-0.5);
        let mut att = vec![0f32; nb * nh * hd];
        let op = SendPtr(att.as_mut_ptr());
        crate::pool::run(nb * nh, &|task| {
            let (i, hh) = (task / nh, task % nh);
            let qh = &q[(i * nh + hh) * hd..(i * nh + hh + 1) * hd];
            let mut s: Vec<f32> = (0..n_ctx + nb).map(|j| dot(qh, key(j)) * scale).collect();
            let m = s.iter().copied().fold(a.sink[hh], f32::max);
            let mut tot = (a.sink[hh] - m).exp();
            for v in s.iter_mut() {
                *v = (*v - m).exp();
                tot += *v;
            }
            // SAFETY: each (row, head) task writes its own row.
            let o = unsafe { std::slice::from_raw_parts_mut(op.get().add((i * nh + hh) * hd), hd) };
            for (j, &p) in s.iter().enumerate() {
                axpy(o, p / tot, key(j));
            }
        });
        for_chunks(&mut att, hd, false, |i, oh| {
            let ti = i / nh;
            rope_tail(oh, &cos[ti * half..(ti + 1) * half], &sin[ti * half..(ti + 1) * half], true);
        });
        grouped_out(c, a, &att, nb, None, out);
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

struct SendPtrV<T>(*mut T);
impl<T> Clone for SendPtrV<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for SendPtrV<T> {}
unsafe impl<T: Send> Send for SendPtrV<T> {}
unsafe impl<T: Send> Sync for SendPtrV<T> {}
impl<T> SendPtrV<T> {
    #[inline(always)]
    fn get(self) -> *mut T {
        self.0
    }
}

impl crate::generate::TextLm for DeepSeek4Model<'_> {
    type Sess = DeepSeek4Session;
    fn new_session(&self) -> DeepSeek4Session {
        DeepSeek4Model::new_session(self)
    }
    fn hidden_size(&self) -> usize {
        self.cfg.hidden_size
    }
    fn n_layers(&self) -> usize {
        self.cfg.num_hidden_layers
    }
    fn iv_state<'s>(&self, sess: &'s mut DeepSeek4Session) -> Option<&'s mut crate::intervene::State> {
        Some(&mut sess.iv)
    }
    fn session_len(&self, sess: &DeepSeek4Session) -> usize {
        sess.pos
    }
    /// Where the model has no decode plan (V4 on any device, V4.1 anywhere but on Metal): a
    /// prompt's long passes are what the device computes of it, and what its self-check
    /// compares ([`crate::devcheck`]). With V4.1's plan on Metal the check is of its steps.
    fn products_checked(&self) -> bool {
        !self.gpu_decode()
    }
    fn cuts_prompts(&self, _sess: &DeepSeek4Session) -> bool {
        true
    }
    /// Streamed, a prefill chunk reads (nearly) every routed expert from storage again: at least
    /// [`STREAM_PREFILL_CHUNK`] tokens per chunk.
    fn prefill_chunk(&self, chunk: usize) -> usize {
        if self.stream.is_some() {
            chunk.max(STREAM_PREFILL_CHUNK)
        } else {
            chunk
        }
    }
    fn forward_hidden_mm(&self, sess: &mut DeepSeek4Session, tokens: &[u32], mm: &[(usize, &[f32])]) -> Vec<f32> {
        self.forward_capture_mm(sess, tokens, mm, &[], &mut Vec::new())
    }
    fn logits(&self, hidden: &[f32], t: usize) -> Vec<f32> {
        DeepSeek4Model::logits(self, hidden, t)
    }
    fn forward(&self, sess: &mut DeepSeek4Session, tokens: &[u32]) -> Vec<f32> {
        DeepSeek4Model::forward(self, sess, tokens)
    }
    /// V4.1 decoding on Metal chains greedy passes on the device (`v41::gpu::decode_greedy`).
    fn decode_greedy(
        &self,
        sess: &mut DeepSeek4Session,
        first: u32,
        max: usize,
        on: &mut dyn FnMut(u32) -> crate::generate::Chain,
    ) -> Option<usize> {
        #[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64"))]
        if self.cfg.v41 && v41::gpu::wanted() && crate::gpu::decode_chain_enabled() {
            return v41::gpu::decode_greedy(self, sess, first, max, on);
        }
        let _ = (sess, first, max, on);
        None
    }
    /// V4.1 on Metal runs the sessions' tokens as one pass, each row its session's one-token
    /// step bit for bit (`v41::gpu::batch`); elsewhere, and for more sessions than the pass
    /// takes, one after the other.
    fn forward_batch(&self, sess: &mut [&mut DeepSeek4Session], tokens: &[u32]) -> Vec<Vec<f32>> {
        #[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64"))]
        if self.cfg.v41
            && v41::gpu::wanted()
            && batch_rows()
            && let Some(rows) = v41::gpu::batch(self, sess, tokens)
        {
            return rows;
        }
        sess.iter_mut()
            .zip(tokens)
            .map(|(s, &t)| DeepSeek4Model::forward(self, s, &[t]))
            .collect()
    }
}

/// Whether concurrent sessions' decode steps run as one pass where the device has one
/// (`OXINFER_DS41_BATCH=0`: one after the other, for comparisons).
#[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64"))]
fn batch_rows() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OXINFER_DS41_BATCH").map_or(true, |v| v != "0"))
}

/// Runtime interventions (`crate::intervene`): the residual points around every layer on the
/// hyper-connection copies (see the module docs), and as neurons the input of `down_proj` (`w2`)
/// of each layer's shared expert (`Target::Shared`) and routed experts (`Target::Expert`, before
/// the routing weight). No layer has a dense MLP.
impl crate::intervene::Host for DeepSeek4Model<'_> {
    fn n_layers(&self) -> usize {
        self.cfg.num_hidden_layers
    }
    fn hidden(&self) -> usize {
        self.cfg.hidden_size
    }
    fn mlp_inter(&self, layer: usize, target: Target) -> Option<usize> {
        let m = &self.layers.get(layer)?.moe;
        match target {
            Target::Mlp => None,
            Target::Shared => Some(m.shared.inter),
            Target::Expert(e) => (e < m.experts.n_experts()).then_some(m.experts.inter),
        }
    }
    fn down_column(&self, layer: usize, target: Target, n: usize) -> Vec<f32> {
        let m = &self.layers[layer].moe;
        let (down, inter) = match target {
            Target::Expert(e) => (&m.experts.down[e], m.experts.inter),
            Target::Shared | Target::Mlp => (&m.shared.down, m.shared.inter),
        };
        let mut one = vec![0f32; inter];
        one[n] = 1.0;
        let h = self.cfg.hidden_size;
        let mut y = vec![0f32; h];
        // A streamed checkpoint reads the layer (and the routed expert) as a pass would.
        let _unit = crate::stream::enter(&self.stream, layer);
        if let (Some(s), Target::Expert(e)) = (&self.stream, target) {
            s.need_parts(layer, &[e]);
        }
        linear(down, h, inter, &one, 1, &mut y);
        y
    }
}

/// A DSpark decoder's checkpoints ([`crate::dspark::DsparkDecoder::checkpoint`]): the
/// session's own.
impl crate::dspark::CheckpointTarget for DeepSeek4Model<'_> {
    fn checkpoint(&self, sess: &mut DeepSeek4Session, max: usize) {
        sess.checkpoint(max)
    }
    fn has_checkpoint(&self, sess: &DeepSeek4Session, pos: usize) -> bool {
        sess.has_checkpoint(pos)
    }
    fn reachable(&self, sess: &DeepSeek4Session, len: usize) -> usize {
        sess.reachable(len)
    }
    fn cut_to(&self, sess: &mut DeepSeek4Session, len: usize) -> Result<()> {
        sess.cut_to(len)
    }
}

/// The target of a DSpark draft ([`crate::dspark`]).
impl crate::dspark::Target for DeepSeek4Model<'_> {
    fn forward_feats(
        &self,
        sess: &mut DeepSeek4Session,
        tokens: &[u32],
        mm: &[(usize, &[f32])],
        layers: &[usize],
        feats: &mut Vec<f32>,
    ) -> Vec<f32> {
        self.forward_capture_mm(sess, tokens, mm, layers, feats)
    }
    fn embed_row(&self, token: u32, out: &mut [f32]) {
        DeepSeek4Model::embed_row(self, token, out)
    }
    fn head_raw(&self, hidden: &[f32], t: usize) -> Vec<f32> {
        self.logits(hidden, t)
    }
    fn vocab_size(&self) -> usize {
        self.cfg.vocab_size
    }
    fn truncate(&self, sess: &mut DeepSeek4Session, len: usize) {
        sess.truncate(len);
    }
    /// V4.1 decoding on Metal verifies a few tokens in one GPU pass whose logits are those of
    /// one-token steps, bit for bit (`v41::gpu::pass`); a DSpark draft's target features come
    /// from the same pass (`v41::gpu::pass_capture`), whatever its length.
    fn forward_verify(&self, sess: &mut DeepSeek4Session, tokens: &[u32], layers: &[usize], feats: &mut Vec<f32>, fast: bool) -> Vec<f32> {
        #[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64"))]
        if self.cfg.v41 && v41::gpu::wanted() {
            if layers.is_empty() {
                if tokens.len() > 1
                    && let Some(l) = v41::gpu::pass(self, sess, tokens, false)
                {
                    feats.clear();
                    return l;
                }
            } else if let Some(l) = v41::gpu::pass_capture(self, sess, tokens, false, layers, feats) {
                return l;
            }
        }
        let _ = fast;
        let hs = self.forward_capture(sess, tokens, layers, feats);
        self.logits(&hs, tokens.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names() {
        assert_eq!(
            native_name("layers.3.ffn.experts.17.w1.weight").as_deref(),
            Some("layers.3.ffn.experts.17.gate_proj.weight")
        );
        assert_eq!(
            native_name("layers.3.ffn.shared_experts.w2.scale").as_deref(),
            Some("layers.3.ffn.shared_experts.down_proj.scale")
        );
        assert_eq!(native_name("layers.3.attn.wq_a.weight"), None);
        assert_eq!(
            gguf_name("blk.5.attn_output_a.weight", &[4096, 1024, 8]),
            Some(("layers.5.attn.wo_a.weight".into(), vec![8192, 4096]))
        );
        assert_eq!(
            gguf_name("blk.2.indexer.attn_q_b.weight", &[1024, 8192]).map(|x| x.0).as_deref(),
            Some("layers.2.attn.indexer.wq_b.weight")
        );
        assert_eq!(gguf_name("output_hc_fn.weight", &[16384, 4]).map(|x| x.1), Some(vec![4, 16384]));
    }

    /// Writes the tiny random V4 checkpoint ([`tiny::write_v4`]) and returns its config.
    fn tiny_checkpoint(dir: &std::path::Path) -> DeepSeek4Config {
        tiny::write_v4(dir, serde_json::json!({})).unwrap()
    }

    /// Runtime interventions on a tiny random model, without a reference: every kind of hook
    /// changes the logits, a neutral spec does not, the result does not depend on how the tokens
    /// are split into passes (prefill, short passes and one-token decode steps take different
    /// expert paths), an ablated direction is absent from the residual, and the calibration reads
    /// the mean of the hyper-connection copies. (Agreement with PyTorch hooks is measured by
    /// tools/ref_intervene.py, see the README.)
    #[test]
    fn interventions_on_a_tiny_model() {
        use crate::intervene::{self, Ablate, Compiled, Ctx, ExpertRef, NeuronEdit, NeuronOp, Point, Positions, Spec, Steer};
        use std::sync::Arc;
        let dir = crate::testdir::path("ds4-iv-test");
        let cfg = tiny_checkpoint(&dir);
        let files = ModelFiles::open(&dir, true).unwrap();
        let m = DeepSeek4Model::load(cfg, &files, Quant::Bf16).unwrap();
        std::fs::remove_dir_all(&dir).ok();
        let (h, nl, v) = (m.cfg.hidden_size, m.cfg.num_hidden_layers, m.cfg.vocab_size);
        let ids: Vec<u32> = (0..40).map(|i| (i * 7 + 3) % v as u32).collect();
        let more = [5u32, 17, 2];
        let resolve = |s: &str| -> Result<std::path::PathBuf> { Ok(s.into()) };
        let compile = |spec: &Spec| {
            let ctx = Ctx {
                resolve: &resolve,
                calibration: None,
                saes: None,
            };
            Arc::new(Compiled::new(spec, &m, &ctx).unwrap())
        };
        // The logits after the prompt (in passes of `chunk`) and after each of `more`.
        let run = |iv: Option<Arc<Compiled>>, chunk: usize| -> Vec<f32> {
            let mut sess = m.new_session();
            sess.iv.iv = iv;
            let hs = crate::generate::prefill(&m, &mut sess, &ids, chunk, &[]);
            let mut out = m.logits(&hs[hs.len() - h..], 1);
            for &t in &more {
                out.extend(m.forward(&mut sess, &[t]));
            }
            out
        };
        let diff = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        let vecf = |seed: usize| -> Vec<f32> { (0..h).map(|i| ((i * 5 + seed * 3) % 7) as f32 - 3.0).collect() };
        let neuron = |layer: usize, neuron: usize, expert: Option<usize>, op: NeuronOp, value: f32, positions: Positions| NeuronEdit {
            layer,
            neuron,
            expert: Some(expert.map_or(ExpertRef::Name("shared".into()), ExpertRef::Id)),
            op: Some(op),
            value: Some(value),
            positions,
            ..Default::default()
        };
        let mut neurons = vec![
            neuron(0, 1, None, NeuronOp::Add, 1.5, Positions::All),
            neuron(2, 3, None, NeuronOp::Scale, -2.0, Positions::Generated),
        ];
        // A neuron of every routed expert of a hash layer and of a scored one: whatever the routes.
        for e in 0..m.cfg.n_routed_experts {
            neurons.push(neuron(0, 2, Some(e), NeuronOp::Add, 0.8, Positions::All));
            neurons.push(neuron(3, 5, Some(e), NeuronOp::Set, 0.6, Positions::Prompt));
            neurons.push(neuron(1, 4, Some(e), NeuronOp::Scale, 3.0, Positions::Generated));
        }
        let steer = |layer: usize, point: Point, positions: Positions, alpha: f32| Steer {
            vector: Some(vecf(layer)),
            layer: Some(layer),
            alpha,
            point,
            positions,
            ..Default::default()
        };
        let steers = vec![
            steer(0, Point::Pre, Positions::All, 0.3),
            steer(1, Point::Mid, Positions::Generated, 0.5),
            steer(2, Point::Post, Positions::Prompt, -0.4),
        ];
        let r = vecf(11);
        let ablate = vec![Ablate {
            vector: Some(r.clone()),
            ..Default::default()
        }];
        let only_neurons = Spec {
            neurons: neurons.clone(),
            ..Default::default()
        };
        let only_steer = Spec {
            steer: steers.clone(),
            ..Default::default()
        };
        let only_ablate = Spec {
            ablate: ablate.clone(),
            ..Default::default()
        };
        let all = Spec {
            neurons,
            steer: steers,
            ablate,
            ..Default::default()
        };

        let base = run(None, 40);
        let scale = base.iter().fold(0f32, |a, b| a.max(b.abs()));
        let tol = 1e-3 * scale;
        // A neutral spec (hooks installed, nothing changed) gives the plain logits.
        let neutral = Spec {
            neurons: vec![
                neuron(1, 0, None, NeuronOp::Scale, 1.0, Positions::All),
                neuron(1, 0, Some(2), NeuronOp::Scale, 1.0, Positions::All),
            ],
            steer: vec![steer(2, Point::Mid, Positions::All, 0.0)],
            ..Default::default()
        };
        let d = diff(&run(Some(compile(&neutral)), 40), &base);
        assert!(d <= tol, "neutral spec moved the logits by {d}");
        // Every kind of hook does something, and the same thing however the passes are cut.
        for (what, spec) in [
            ("neurons", &only_neurons),
            ("steer", &only_steer),
            ("ablate", &only_ablate),
            ("all", &all),
        ] {
            let whole = run(Some(compile(spec)), 40);
            assert!(whole.iter().all(|x| x.is_finite()));
            let moved = diff(&whole, &base);
            assert!(moved > 50.0 * tol, "{what}: the logits moved by {moved} only");
            for chunk in [7, 1] {
                let d = diff(&run(Some(compile(spec)), chunk), &whole);
                assert!(
                    d <= tol,
                    "{what}: passes of {chunk} differ from one pass by {d} (logits up to {scale})"
                );
            }
        }
        // The ablated direction is absent from the residual (the mean of the copies, as a DSpark
        // draft reads it) entering every layer and leaving the last.
        let layers: Vec<usize> = (0..=nl).collect();
        let feats_of = |iv: Option<Arc<Compiled>>| {
            let mut sess = m.new_session();
            sess.iv.iv = iv;
            let mut feats = Vec::new();
            m.forward_capture(&mut sess, &ids, &layers, &mut feats);
            feats
        };
        let rn = dot(&r, &r).sqrt();
        let along = |f: &[f32]| f.chunks(h).map(|x| (dot(x, &r) / rn).abs()).fold(0f32, f32::max);
        let plain = feats_of(None);
        let ablated = feats_of(Some(compile(&only_ablate)));
        assert!(
            along(&plain) > 0.1 && along(&ablated) < 1e-4,
            "{} {}",
            along(&plain),
            along(&ablated)
        );
        // Calibration (the `resid_median` unit) and capture read that same residual.
        let cal = intervene::calibrate(&m, &ids, 16).unwrap();
        for l in 0..nl {
            let norms: Vec<f32> = (1..ids.len())
                .map(|t| {
                    let x = &plain[(t * (nl + 1) + l + 1) * h..(t * (nl + 1) + l + 2) * h];
                    dot(x, x).sqrt()
                })
                .collect();
            let want = intervene::median(&norms);
            assert!(
                (cal.resid_median[l] - want).abs() <= 1e-3 * want,
                "layer {l}: {} vs {want}",
                cal.resid_median[l]
            );
        }
        let cap = intervene::capture_layers(&m, std::slice::from_ref(&ids), intervene::Pool::Last, 16).unwrap();
        let t = ids.len() - 1;
        for l in 0..nl {
            let x = &plain[(t * (nl + 1) + l + 1) * h..(t * (nl + 1) + l + 2) * h];
            assert!(diff(&cap[0][&l], x) <= 1e-3 * dot(x, x).sqrt(), "layer {l}");
        }
    }

    /// The Sinkhorn mixing matrix is (nearly) doubly stochastic.
    #[test]
    fn sinkhorn_is_doubly_stochastic() {
        let c = DeepSeek4Config::from_json(serde_json::json!({
            "hidden_size": 8, "num_hidden_layers": 1, "num_attention_heads": 1, "head_dim": 8,
            "qk_rope_head_dim": 4, "q_lora_rank": 4, "o_groups": 1, "o_lora_rank": 4, "vocab_size": 4,
            "n_routed_experts": 2, "num_experts_per_tok": 1, "moe_intermediate_size": 4,
            "compress_ratios": [0], "index_n_heads": 1, "index_head_dim": 8, "index_topk": 1
        }))
        .unwrap();
        let n = c.hc_mult;
        let w = Hc {
            f: (0..(2 + n) * n * n * 8).map(|i| ((i * 37 % 17) as f32 - 8.0) * 0.1).collect(),
            base: (0..(2 + n) * n).map(|i| (i as f32 * 0.3).sin()).collect(),
            scale: vec![0.7, 1.1, 1.3],
        };
        let x: Vec<f32> = (0..n * 8).map(|i| (i as f32 * 0.7).cos()).collect();
        let (mut pre, mut post, mut comb) = (vec![0f32; n], vec![0f32; n], vec![0f32; n * n]);
        hc_mix_par(&c, &w, &x, &mut pre, &mut post, &mut comb, false);
        for j in 0..n {
            let row: f32 = comb[j * n..(j + 1) * n].iter().sum();
            let col: f32 = (0..n).map(|k| comb[k * n + j]).sum();
            assert!((row - 1.0).abs() < 1e-3 && (col - 1.0).abs() < 1e-5, "{row} {col}");
        }
        assert!(pre.iter().all(|&p| p > 0.0 && p < 1.01) && post.iter().all(|&p| p > 0.0 && p < 2.0));
    }

    /// The adaptable modules of a model of `c` and their shapes: (`layers.N. ...` or `lm_head`,
    /// rows, columns), the routed experts one module an expert.
    fn lora_modules(c: &DeepSeek4Config) -> Vec<(String, usize, usize)> {
        let (h, nh, hd, ql) = (c.hidden_size, c.num_attention_heads, c.head_dim, c.q_lora_rank);
        let (g, r, mi) = (c.o_groups, c.o_lora_rank, c.moe_intermediate_size);
        let (ni, di) = (c.index_n_heads, c.index_head_dim);
        let mut v = vec![("lm_head".to_string(), c.vocab_size, h)];
        for l in 0..c.num_hidden_layers {
            let ratio = c.ratio(l);
            let mut add = |n: &str, n_out: usize, n_in: usize| v.push((format!("layers.{l}.{n}"), n_out, n_in));
            add("attn.wq_a", ql, h);
            add("attn.wq_b", nh * hd, ql);
            add("attn.wkv", hd, h);
            add("attn.wo_a", g * r, nh * hd / g);
            add("attn.wo_b", h, g * r);
            if c.v41 {
                let is_kv = ratio > 0 && c.kv_source_layer_ids.contains(&l);
                if is_kv {
                    add("attn.compressor.wkv", hd, h);
                    if ratio > 1 {
                        add("attn.compressor.wgate", hd, h);
                    }
                }
                if ratio > 0 && c.index_source_layer_ids.contains(&l) {
                    add("attn.indexer.wq_b", ni * di, ql);
                    add("attn.indexer.weights_proj", ni, h);
                    if is_kv {
                        add("attn.indexer.wk", di, hd);
                    }
                }
                if c.engram_layer_ids.contains(&l) {
                    let cols = (c.engram_max_ngram_size - 1) * c.engram_n_heads;
                    add("engram.wkv", (c.hc_mult + 1) * h, cols * c.engram_head_dim);
                }
            } else if ratio > 0 {
                let coff = if ratio == 4 { 2 } else { 1 };
                add("attn.compressor.wkv", coff * hd, h);
                add("attn.compressor.wgate", coff * hd, h);
                if ratio == 4 {
                    add("attn.indexer.wq_b", ni * di, ql);
                    add("attn.indexer.weights_proj", ni, h);
                    add("attn.indexer.compressor.wkv", coff * di, h);
                    add("attn.indexer.compressor.wgate", coff * di, h);
                }
            }
            for (n, n_out, n_in) in [("gate_proj", mi, h), ("up_proj", mi, h), ("down_proj", h, mi)] {
                add(&format!("ffn.shared_experts.{n}"), n_out, n_in);
                for e in 0..c.n_routed_experts {
                    add(&format!("ffn.experts.{e}.{n}"), n_out, n_in);
                }
            }
        }
        v
    }

    /// The logits after a 70-token prompt read in passes of `chunk` and after four more tokens.
    fn prompt_and_steps(m: &DeepSeek4Model, chunk: usize) -> Vec<f32> {
        let (h, v) = (m.cfg.hidden_size, m.cfg.vocab_size);
        let ids: Vec<u32> = (0..70).map(|i| (i * 7 + 3) % v as u32).collect();
        let mut sess = m.new_session();
        let hs = crate::generate::prefill(m, &mut sess, &ids, chunk, &[]);
        let mut out = m.logits(&hs[hs.len() - h..], 1);
        for t in [5u32, 17, 2, 9] {
            out.extend(m.forward(&mut sess, &[t]));
        }
        out
    }

    fn max_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max)
    }

    /// A PEFT adapter of rank 2 on every adaptable module of the tiny V4 and V4.1 models (the
    /// attention's five projections with the grouped `wo_a`, the compressors, the indexers,
    /// V4.1's engram projection, the shared expert, each routed expert, the head): the model
    /// with the runtime updates gives the logits of the model with the same updates merged
    /// into its weights, for a prompt in one pass (the grouped GEMMs), in passes of 7 and of 1
    /// (the decode kernels) and for the steps after it; at strength 0 it is the base model,
    /// bit for bit; a module for a part that takes none (a router) is an error.
    #[test]
    fn lora_runtime_updates_match_merged_weights() {
        use crate::lora::{LoraSpec, PeftModule, attach_specs, write_peft};
        for v41 in [false, true] {
            let dir = crate::testdir::path(&format!("ds4-lora-{v41}"));
            let cfg = if v41 {
                tiny::write_v41(&dir, serde_json::json!({})).unwrap()
            } else {
                tiny::write_v4(&dir, serde_json::json!({})).unwrap()
            };
            let files = ModelFiles::open(&dir, true).unwrap();
            let load = || DeepSeek4Model::load(cfg.clone(), &files, Quant::Bf16).unwrap();
            let mut seed = 77u64;
            let mut rnd = |n: usize, amp: f32| -> Vec<f32> {
                (0..n)
                    .map(|_| {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        ((seed >> 40) as f32 / (1u64 << 23) as f32 - 1.0) * amp
                    })
                    .collect()
            };
            let rank = 2;
            let modules = lora_modules(&cfg);
            let peft: Vec<PeftModule> = modules
                .iter()
                .map(|(name, n_out, n_in)| PeftModule {
                    key: if name == "lm_head" {
                        "base_model.model.lm_head".to_string()
                    } else {
                        format!("base_model.model.model.{name}")
                    },
                    a: rnd(rank * n_in, 0.5),
                    b: rnd(n_out * rank, 0.3),
                })
                .collect();
            let ad = dir.join("adapter");
            let conf = serde_json::json!({"peft_type": "LORA", "r": rank, "lora_alpha": rank});
            write_peft(&ad, &conf, rank, &peft).unwrap();
            let spec = |scale: f32| [LoraSpec::new(&ad, scale)];
            let base = load();
            let mut run = load();
            let at = attach_specs(&mut run, &spec(1.0), &dir, false).unwrap();
            // (The grouped `wo_a` counts once a group.)
            assert_eq!(
                at[0].modules,
                modules.len() + cfg.num_hidden_layers * (cfg.o_groups - 1),
                "v41 {v41}"
            );
            assert_eq!(at[0].merged, 0);
            assert!(run.lora && !base.lora);
            let mut merged = load();
            let am = attach_specs(&mut merged, &spec(1.0), &dir, true).unwrap();
            assert_eq!(am[0].merged, am[0].modules, "v41 {v41}: every update merges into a float weight");
            assert!(!merged.lora, "merged updates are weights");
            let want = prompt_and_steps(&merged, 70);
            let plain = prompt_and_steps(&base, 70);
            let scale = want.iter().fold(0f32, |a, b| a.max(b.abs()));
            // (The merged weights are rounded to bf16 again.)
            let tol = 2e-2 * scale;
            assert!(
                max_diff(&want, &plain) > 10.0 * tol,
                "v41 {v41}: the adapter hardly moves the logits"
            );
            for chunk in [70, 7, 1] {
                let d = max_diff(&prompt_and_steps(&run, chunk), &want);
                assert!(
                    d <= tol,
                    "v41 {v41}, passes of {chunk}: {d} from the merged model (logits up to {scale})"
                );
            }
            at[0].set_strength(0.0).unwrap();
            for chunk in [70, 7] {
                assert_eq!(
                    bits(&prompt_and_steps(&run, chunk)),
                    bits(&prompt_and_steps(&base, chunk)),
                    "v41 {v41}"
                );
            }
            // A router takes no update: nothing is skipped silently.
            let bad = dir.join("bad");
            let router = PeftModule {
                key: "base_model.model.model.layers.0.ffn.gate".into(),
                a: rnd(rank * cfg.hidden_size, 0.1),
                b: rnd(cfg.n_routed_experts * rank, 0.1),
            };
            write_peft(&bad, &conf, rank, &[router]).unwrap();
            let e = attach_specs(&mut load(), &[LoraSpec::new(&bad, 1.0)], &dir, false).unwrap_err();
            assert!(format!("{e:#}").contains("match no layer"), "{e:#}");
            drop((base, run, merged));
            drop(files);
            std::fs::remove_dir_all(&dir).ok();
        }
    }

    /// A llama.cpp adapter in the layout of AtomicChat's DeepSeek V4.1 "Uncensored" one (rank 1
    /// on `attn_output_b`, `ffn_down_shexp`, the stack `ffn_down_exps` and `engram_kv`, its
    /// alpha spelled `adapter.lora_alpha`, which llama.cpp does not read) and a token-embedding
    /// pair, on the tiny V4.1 GGUF at strength 2, the scale that release was merged at: the
    /// runtime updates give the logits of the merged weights.
    #[test]
    fn gguf_lora_on_a_v41_gguf() {
        use crate::lora::{LoraSpec, attach_specs};
        let dir = crate::testdir::path("ds41-lora-gguf");
        let ckpt = dir.join("ckpt");
        // (With the tokenizer, which the GGUF's header carries.)
        tiny::write_chat(&ckpt, true, serde_json::json!({})).unwrap();
        let gdir = dir.join("gguf");
        std::fs::create_dir_all(&gdir).unwrap();
        let model = gdir.join("Tiny-V41-F32.gguf");
        tiny::write_gguf(&ckpt, &model).unwrap();
        let cfg = DeepSeek4Config::load(&model).unwrap();
        let files = ModelFiles::open(&model, true).unwrap();
        let load = || DeepSeek4Model::load(cfg.clone(), &files, Quant::Bf16).unwrap();
        let ad = dir.join("Tiny-LoRA.gguf");
        let updates = tiny::write_lora(&model, &ad, "deepseek41").unwrap();
        let spec = [LoraSpec::new(&ad, 2.0)];
        let base = load();
        let mut run = load();
        let at = attach_specs(&mut run, &spec, &model, false).unwrap();
        assert_eq!(at[0].modules, updates);
        assert_eq!((at[0].format, at[0].rank), ("gguf", 1));
        let mut merged = load();
        let am = attach_specs(&mut merged, &spec, &model, true).unwrap();
        // (All but the embedding's, which stays a runtime update.)
        assert_eq!(am[0].merged, am[0].modules - 1);
        let want = prompt_and_steps(&merged, 70);
        let scale = want.iter().fold(0f32, |a, b| a.max(b.abs()));
        // (The merged weights are rounded to bf16 again, and this adapter moves the logits by
        // more than their size.)
        let tol = 2e-2 * scale;
        assert!(
            max_diff(&want, &prompt_and_steps(&base, 70)) > 20.0 * tol,
            "the adapter hardly moves the logits"
        );
        for chunk in [70, 7, 1] {
            let d = max_diff(&prompt_and_steps(&run, chunk), &want);
            assert!(d <= tol, "passes of {chunk}: {d} from the merged model (logits up to {scale})");
        }
        // An adapter of another architecture is refused, as llama.cpp refuses it.
        let other = dir.join("Other-LoRA.gguf");
        tiny::write_lora(&model, &other, "deepseek4").unwrap();
        assert!(attach_specs(&mut load(), &[LoraSpec::new(&other, 1.0)], &model, false).is_err());
        drop((base, run, merged));
        drop(files);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The tiny V4 and V4.1 models (`tag` names the checkpoint folder).
    fn tiny_models(tag: &str) -> Vec<(&'static str, &'static DeepSeek4Model<'static>)> {
        let mut out = Vec::new();
        for v41 in [false, true] {
            let dir = crate::testdir::path(&format!("ds4-{tag}-{v41}"));
            let cfg = if v41 {
                tiny::write_v41(&dir, serde_json::json!({})).unwrap()
            } else {
                tiny::write_v4(&dir, serde_json::json!({})).unwrap()
            };
            let files: &'static ModelFiles = Box::leak(Box::new(ModelFiles::open(&dir, true).unwrap()));
            std::fs::remove_dir_all(&dir).ok();
            let m = Box::leak(Box::new(DeepSeek4Model::load(cfg, files, Quant::Bf16).unwrap()));
            out.push((if v41 { "V4.1" } else { "V4" }, &*m));
        }
        out
    }

    fn tokens(n: usize, salt: usize, v: usize) -> Vec<u32> {
        (0..n).map(|i| ((i * 7 + salt * 11 + i / 5) % v) as u32).collect()
    }

    /// Runs `ids` in passes of `pass` tokens; the logits after each pass.
    fn run(m: &DeepSeek4Model, sess: &mut DeepSeek4Session, ids: &[u32], pass: usize) -> Vec<f32> {
        ids.chunks(pass).flat_map(|c| m.forward(sess, c)).collect()
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// The tiny V4 or V4.1 model with its tiny draft ([`tiny::write_draft`]).
    fn tiny_with_draft(tag: &str, v41: bool) -> (DeepSeek4Model<'static>, crate::dspark::Dspark<'static>) {
        let dir = crate::testdir::path(&format!("ds4-{tag}-{v41}"));
        let cfg = if v41 {
            tiny::write_v41(&dir, serde_json::json!({})).unwrap()
        } else {
            tiny::write_v4(&dir, serde_json::json!({})).unwrap()
        };
        let path = crate::testdir::path(&format!("ds4-{tag}-{v41}-draft.gguf"));
        tiny::write_draft(&path, &cfg, 3, 5).unwrap();
        let files: &'static ModelFiles = Box::leak(Box::new(ModelFiles::open(&dir, true).unwrap()));
        let df: &'static ModelFiles = Box::leak(Box::new(ModelFiles::open(&path, true).unwrap()));
        let (h, v) = (cfg.hidden_size, cfg.vocab_size);
        let m = DeepSeek4Model::load(cfg, files, Quant::Bf16).unwrap();
        let d = crate::dspark::Dspark::load(&path, df, h, v, Quant::Bf16).unwrap();
        std::fs::remove_dir_all(&dir).ok();
        std::fs::remove_file(&path).ok();
        (m, d)
    }

    /// With a DSpark draft (the tiny one of [`tiny::write_draft`]): a decoder that went back to
    /// a checkpoint drafts and decodes as a fresh one, and its snapshot continues as it does
    /// ([`crate::dspark::checks::checkpoint_matches_fresh`]).
    #[test]
    fn draft_checkpoint_cut_back_matches_fresh() {
        for v41 in [false, true] {
            let (m, d) = tiny_with_draft("dcp", v41);
            let v = m.cfg.vocab_size;
            let first = tokens(300, 0, v);
            let next = tokens(30, 3, v);
            let name = if v41 { "V4.1" } else { "V4" };
            for chunk in [1, 16] {
                crate::dspark::checks::checkpoint_matches_fresh(&m, &d, &first, 100, &next, chunk, &format!("{name} DSpark {chunk}"));
            }
        }
    }

    /// The V4.1 draft's header: stages in one pass without an `hc_head`, the features entering
    /// the last three layers, the Markov and confidence heads; its confidence is a probability
    /// that depends on the state before the final norm.
    #[test]
    fn v41_draft_loads_and_drafts() {
        let (m, d) = tiny_with_draft("dload", true);
        let c = &d.cfg;
        let crate::dspark::Backbone::Ds4(ds) = &c.backbone else {
            panic!("not DeepSeek stages")
        };
        assert!(ds.v41 && ds.rms_norm_eps < 1e-15);
        assert_eq!((c.n_layers, c.block_size, c.max_draft()), (2, 4, 4));
        let n = m.cfg.num_hidden_layers;
        assert_eq!(c.target_layers, [n - 3, n - 2, n - 1]);
        let v = m.cfg.vocab_size;
        let ids = tokens(40, 1, v);
        let dec = |ids: &[u32]| {
            let mut dec = crate::dspark::DsparkDecoder::new(&m, &d, Default::default());
            drop(dec.prefill(ids, 16));
            let (lg, toks, conf) = d.draft_logits_conf(&m, dec.draft_session_mut(), 5, 4);
            assert_eq!((lg.len(), toks.len(), conf.len()), (4 * v, 4, 4));
            assert!(lg.iter().all(|x| x.is_finite()) && conf.iter().all(|&p| p > 0.0 && p < 1.0));
            (bits(&lg), toks, bits(&conf))
        };
        // The same prompt in one pass or in passes of 16 gives the same draft; another prompt
        // (other features in the window) another one.
        let a = dec(&ids);
        assert!(a == dec(&ids));
        assert!(a.0 != dec(&tokens(40, 2, v)).0);
    }

    /// A release's layout (AtomicChat's V4.1 GGUF): the model's parts in a folder of their own,
    /// the draft `...-DSpark.gguf` above it. The draft is found from the folder and from its
    /// first part, and is a default; in a folder with one model file it does not hide the model.
    #[test]
    fn v41_draft_found_above_the_parts() {
        let root = crate::testdir::path("ds41-layout");
        let parts = root.join("AD-MXFP4");
        std::fs::create_dir_all(&parts).unwrap();
        let first = parts.join("Tiny-AD-MXFP4-00001-of-00002.gguf");
        for p in [
            &first,
            &parts.join("Tiny-AD-MXFP4-00002-of-00002.gguf"),
            &root.join("Tiny-BF16.gguf"),
        ] {
            std::fs::write(p, b"GGUF\x03\0\0\0").unwrap();
        }
        let draft = root.join("Tiny-DSpark.gguf");
        let cfg = DeepSeek4Config::from_json(tiny::v41_json(serde_json::json!({}))).unwrap();
        tiny::write_draft(&draft, &cfg, 3, 5).unwrap();
        for model in [&parts, &first] {
            assert_eq!(crate::dspark::draft_for(model).as_deref(), Some(draft.as_path()));
            assert_eq!(crate::dspark::default_draft(model).as_deref(), Some(draft.as_path()));
        }
        assert_eq!(crate::gguf::model_in_dir(&root), Some(root.join("Tiny-BF16.gguf")));
        std::fs::remove_dir_all(&root).ok();
    }

    /// Greedy decoding with the tiny V4 / V4.1 draft gives the tokens of plain greedy decoding,
    /// whatever the draft length (the random draft's tokens are rejected: every round rolls the
    /// target and the draft's cache back).
    #[test]
    fn draft_greedy_matches_plain() {
        use crate::dspark::{DsparkDecoder, DsparkOptions};
        use crate::generate::{self, Flow};
        use crate::sampler::Sampler;
        for v41 in [false, true] {
            let (m, d) = tiny_with_draft("dgreedy", v41);
            let v = m.cfg.vocab_size;
            let ids = tokens(70, 2, v);
            let mut ps = m.new_session();
            let hs = generate::prefill(&m, &mut ps, &ids, 16, &[]);
            let lg = m.logits(&hs[hs.len() - m.cfg.hidden_size..], 1);
            let mut sp = Sampler::new(0.0, 0, 1.0, 1);
            let plain = generate::decode(&m, &mut ps, lg, &mut sp, &[], 60, &mut |_| Flow::Continue);
            for k in [1, 2, d.cfg.max_draft()] {
                let o = DsparkOptions {
                    draft_tokens: k,
                    cost_aware: false,
                    fast_verify: false,
                    device: Some(false),
                    ..Default::default()
                };
                let mut dec = DsparkDecoder::new(&m, &d, o);
                let lg = dec.prefill(&ids, 16);
                let spec = generate::decode_rounds(&mut dec, &lg, &mut sp, &[], 60, &mut |_| Flow::Continue);
                assert_eq!(spec.tokens, plain.tokens, "v41 {v41}, {k} drafts");
                assert!(dec.stats.drafted > 0, "v41 {v41}: no drafts");
            }
        }
    }

    /// A session that ran far past a checkpoint (its windows and compressors' rows trimmed),
    /// cut back to it and fed other tokens gives the logits of a fresh session that ran the same
    /// passes up to it, bit for bit; going back a few positions from there works as before.
    #[test]
    fn checkpoint_cut_back_matches_fresh() {
        for (name, m) in tiny_models("cp") {
            let v = m.cfg.vocab_size;
            for pass in [1, 9, 64] {
                let (c, past) = (100, 300);
                let first = tokens(c + past, 0, v);
                let next = tokens(60, 3, v);
                let mut a = m.new_session();
                run(m, &mut a, &first[..c], pass);
                a.checkpoint(2);
                run(m, &mut a, &first[c..], pass);
                assert!(a.layers.iter().any(|l| l.raw_start > c), "{name}: the window was not trimmed");
                assert_eq!(a.reachable(c + 5), c);
                assert_eq!(a.reachable(a.pos - 10), a.pos - 10);
                assert_eq!(a.reachable(c - 1), 0);
                assert!(a.cut_to(c + 5).is_err());
                a.cut_to(c).unwrap();
                assert_eq!(a.pos, c);
                let got = run(m, &mut a, &next[..40], pass);
                let mut b = m.new_session();
                run(m, &mut b, &first[..c], pass);
                let want = run(m, &mut b, &next[..40], pass);
                assert_eq!(bits(&got), bits(&want), "{name}: after the checkpoint (passes of {pass})");
                // A few back from the end, as before.
                a.truncate(c + 20);
                b.truncate(c + 20);
                let got = run(m, &mut a, &next[40..], pass);
                let want = run(m, &mut b, &next[40..], pass);
                assert_eq!(bits(&got), bits(&want), "{name}: going back after a restore (passes of {pass})");
            }
        }
    }

    /// Checkpoints past the cap: the lowest and the newest stay; a rollback before one drops it.
    #[test]
    fn checkpoint_cap_keeps_lowest_and_newest() {
        let (_, m) = tiny_models("cap")[0];
        let t = tokens(120, 1, m.cfg.vocab_size);
        let mut s = m.new_session();
        for end in [10, 30, 50, 80, 120] {
            let from = s.pos;
            run(m, &mut s, &t[from..end], 64);
            s.checkpoint(2);
        }
        assert_eq!(s.checkpoint_positions(), vec![10, 120]);
        assert!(s.has_checkpoint(10) && !s.has_checkpoint(30));
        s.truncate(100);
        assert_eq!(s.checkpoint_positions(), vec![10]);
        s.cut_to(10).unwrap();
        assert_eq!(s.checkpoint_positions(), vec![10]);
        let mut off = m.new_session();
        run(m, &mut off, &t[..20], 64);
        off.checkpoint(0);
        assert!(off.checkpoint_positions().is_empty());
    }

    /// A session written to a snapshot and read into a fresh one continues as the original does,
    /// bit for bit; a snapshot of the other version is refused.
    #[test]
    fn snapshot_round_trip() {
        use crate::snapshot::{SessionState, SnapReader, SnapWriter};
        let models = tiny_models("snap");
        for (i, &(name, m)) in models.iter().enumerate() {
            let t = tokens(330, 2, m.cfg.vocab_size);
            let mut a = m.new_session();
            run(m, &mut a, &t[..300], 32);
            a.checkpoint(2);
            let path = crate::testdir::path(&format!("ds4-snap-{i}.oxsnap"));
            let mut w = SnapWriter::new(std::fs::File::create(&path).unwrap()).unwrap();
            a.write_state(&mut w).unwrap();
            w.finish(serde_json::json!({})).unwrap();
            let mut b = m.new_session();
            let mut r = SnapReader::open(&path).unwrap();
            b.read_state(&mut r).unwrap();
            r.finish().unwrap();
            assert_eq!(b.pos, 300);
            assert!(b.checkpoint_positions().is_empty());
            assert!(!b.truncatable());
            let got = run(m, &mut b, &t[300..], 1);
            let want = run(m, &mut a, &t[300..], 1);
            assert_eq!(bits(&got), bits(&want), "{name}");
            // The other version's session does not take it.
            let (_, other) = models[1 - i];
            let mut c = other.new_session();
            let mut r = SnapReader::open(&path).unwrap();
            assert!(c.read_state(&mut r).is_err(), "{name}: read by the other version");
            std::fs::remove_file(&path).ok();
        }
    }
}
