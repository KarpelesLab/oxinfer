//! Single-token decoding on an accelerator: a model describes one token's forward pass as a list
//! of ops over activation buffers ([`Graph`], built once per model), the backend turns it into a
//! [`DecodePlan`] that runs a whole token in one submission (one command buffer and one wait on
//! Metal) instead of one per matmul. The host only looks up the input embedding and samples from
//! the logits.
//!
//! The KV caches stay authoritative on the host ([`crate::model::LayerCache`]): the backend
//! keeps a device copy per session ([`Slot`]), appends what the host added since the last step
//! (prefill chunks, speculative verification passes run on the CPU), forgets what a rewind
//! dropped, and pushes each step's new keys and values back. Recurrent states (Gated DeltaNet)
//! are page-aligned host memory the device reads and writes in place.

use super::{DeviceWeight, WeightRef};
use crate::model::LayerCache;
use std::any::Any;
use std::borrow::Cow;

/// An activation buffer of the graph.
pub type Buf = usize;

/// A position inside an activation buffer (in floats).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct View {
    pub buf: Buf,
    pub off: usize,
}

impl View {
    pub fn at(self, off: usize) -> View {
        View {
            buf: self.buf,
            off: self.off + off,
        }
    }
}

/// How a matvec writes its result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum LinMode {
    /// `y = W x`
    Store,
    /// `y += W x` (residual)
    Add,
    /// `y = silu(W x) * (W2 x)`
    SiluPair,
    /// `y = gelu_tanh(W x) * (W2 x)`
    GeluPair,
    /// `y += sigmoid(g) * W x`, with `g` the scalar at this view (a gated shared expert).
    AddGated(View),
    /// `y = relu(W x)^2` (Nemotron-H's squared-ReLU MLPs).
    Relu2,
}

#[non_exhaustive]
pub enum Op<'a> {
    /// RMSNorm of `rows` rows of `n` values (row strides in floats) of `x * pre`: `out = x' /
    /// rms(x') * w`, or `out += ...` with `add`. `w` holds `n` weights shared by the rows, or
    /// `rows * n`, each row its own (Nemotron-H's grouped norm).
    Norm {
        x: View,
        out: View,
        w: Option<Cow<'a, [f32]>>,
        pre: f32,
        n: usize,
        rows: usize,
        x_stride: usize,
        out_stride: usize,
        eps: f32,
        add: bool,
    },
    /// `y[n_out] = W x[n_in]` (see [`LinMode`]; `w2` is the second matrix of a pair).
    Linear {
        w: WeightRef<'a>,
        dev: &'a DeviceWeight,
        w2: Option<(WeightRef<'a>, &'a DeviceWeight)>,
        n_out: usize,
        n_in: usize,
        x: View,
        y: View,
        mode: LinMode,
    },
    /// Attention inputs of the token: in `qkv`, query head `h` starts at `h * q_stride`, key
    /// head `h` at `k_off + h * hd`, value head `h` at `v_off + h * hd` (or the raw key head with
    /// `v_from_k`). Queries (optionally RMS-normed per head with `q_norm`) get RoPE (table `rope`
    /// of [`Graph::rope_halves`]) on their first `2 * half_rot` dimensions and go to `q_out`
    /// (`[nh, hd]`); keys likewise into KV cache `kv` at the token's position; values (RMS-normed
    /// without weight with `v_norm`) go there too.
    QkRope {
        qkv: View,
        q_out: View,
        kv: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        half_rot: usize,
        q_stride: usize,
        k_off: usize,
        v_off: usize,
        interleaved: bool,
        q_norm: Option<&'a [f32]>,
        k_norm: Option<&'a [f32]>,
        eps: f32,
        rope: usize,
        v_norm: bool,
        v_from_k: bool,
    },
    /// Sandwich-norm residual step of one row of `n`: `x = (x + rmsnorm(y) * wy) * scale`, then
    /// with `next`, `out = rmsnorm(x) * w` (the following norm, fused).
    AddNorm {
        y: View,
        x: View,
        wy: Cow<'a, [f32]>,
        scale: f32,
        next: Option<(View, &'a [f32])>,
        n: usize,
        eps: f32,
    },
    /// Elementwise over `n` values into `out` (see [`Ew`]).
    Ew {
        kind: Ew,
        a: View,
        b: Option<View>,
        out: View,
        n: usize,
    },
    /// Attention of the token's queries `q` (`[nh, hd]`) over KV cache `kv` (positions up to and
    /// including the token's; the last `window` only, if set) into `out` (`[nh, hd]`), scores
    /// scaled by `scale`. `gate`: `out *= sigmoid(gate)`, with head `h` of the gate at
    /// `gate.off + h * stride`.
    Attend {
        q: View,
        out: View,
        kv: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        scale: f32,
        window: Option<usize>,
        gate: Option<(View, usize)>,
        /// Multi-token plans of a DSpark draft's block: `(causal, window, own)`: every token of
        /// the step sees the cached positions before the step's first (the last `window`, if not
        /// 0, before the step's first position, or with `own` before the token's own: DFlash-2's
        /// rows) and the step's tokens (those up to its own when `causal`), instead of the
        /// positions up to its own.
        block: Option<(bool, usize, bool)>,
    },
    /// Causal depthwise conv of kernel `kc` over `dim` channels with SiLU: `out = silu(sum of
    /// w[ch][j] * input j)`, inputs being the `kc - 1` earlier ones in recurrent state `state`
    /// (`[kc - 1, dim]`, oldest first) and `x`; the state then shifts in `x`. With `bias`,
    /// `out = silu(bias + sum ...)` (Mamba-2's convolution).
    GdnConv {
        x: View,
        out: View,
        state: usize,
        w: &'a [f32],
        dim: usize,
        kc: usize,
        bias: Option<&'a [f32]>,
    },
    /// Mamba-2's selective state update of one token (Nemotron-H, see `crate::nemotron`).
    Mamba2(Mamba2<'a>),
    GdnRule(GdnRule<'a>),
    /// MoE routing of one token: router logits `router . x` (`[n_exp, h]` rows; with `gate`, one
    /// more logit `gate . x` after them, for a gated shared expert) into `logits`, then the top
    /// `k` experts (ties to the lower index) and their softmax weights into `sel`: `k` ids (u32
    /// bits) then `k` weights.
    Route {
        x: View,
        router: &'a [f32],
        gate: Option<&'a [f32]>,
        n_exp: usize,
        h: usize,
        k: usize,
        logits: View,
        sel: View,
        /// Per-expert factors the chosen weights are multiplied by after the softmax (Gemma).
        expert_scale: Option<&'a [f32]>,
        /// Sigmoid routing (Nemotron-H): the experts of the `k` largest `sigmoid(logit) + bias`
        /// (ties to the lower index), weighted by their `sigmoid(logit)` renormalized over the
        /// `k`, times the scale, instead of the softmax. `(bias, scale)`.
        sigmoid: Option<(&'a [f32], f32)>,
        /// The softmax over the chosen `k` (true), or over all `n_exp` logits, the chosen
        /// weights then summing to less than 1 (Qwen3 MoE's `norm_topk_prob` false; softmax
        /// routing without `expert_scale` only).
        renorm: bool,
    },
    /// The routed experts chosen in `sel` (see [`Op::Route`]): `act[s] = silu(gate_e x) *
    /// (up_e x)` for each slot, then `y += sum of weight_s * down_e act[s]`.
    Experts(Experts<'a>),
    /// Residual hooks of `crate::intervene` on one row `x` of `n`: with `n_add` coefficients
    /// `c` then `n_items` entries of [`crate::intervene::GPU_ENTRY`] floats at `hot`, and the add
    /// vectors, encoder rows and decoder rows at `cold`: `x += sum c_a add_a + sum (a'_j - a_j)
    /// dec_j` where `a_j = act(enc_j . x + bias_j)` (see [`crate::intervene::GpuPoint`]).
    Steer {
        x: View,
        n: usize,
        hot: View,
        cold: View,
        n_add: usize,
        n_items: usize,
    },
    /// Neuron edits on `act` (`n` entries at `hot`, see [`crate::intervene::GpuNeurons`]).
    NeuronEdit {
        act: View,
        hot: View,
        n: usize,
    },
    /// `out = act(g) * u` over `n` values (SiLU, or GELU with the tanh approximation): the
    /// gate / up pair when the two matrices cannot share one matvec (different formats).
    Glu {
        g: View,
        u: View,
        out: View,
        n: usize,
        gelu: bool,
    },
    /// Hyper-connection read (Qwen4-Exp, see `crate::qwen4exp`): `out[i] = (1 / hc) sum_s
    /// sigmoid(gate[s n + i]) xn[s n + i]` over the `hc` streams of `n`.
    HcPre {
        gate: View,
        xn: View,
        out: View,
        n: usize,
        hc: usize,
    },
    /// Hyper-connection write: `x[s n + i] += y[i] * 2 sigmoid(inj[s] / hc)`.
    HcPost {
        x: View,
        y: View,
        inj: View,
        n: usize,
        hc: usize,
    },
    /// The n-gram embedding gate of Qwen4-Exp: per stream `s`, `a = k_s . q_s / sqrt(n)`, then
    /// `out[s n + i] = sigmoid(sign(a) sqrt(max(|a|, 1e-6))) * v[i]`.
    PleGate {
        k: View,
        q: View,
        v: View,
        out: View,
        n: usize,
        hc: usize,
    },
    /// QSA indexer keys (Qwen4-Exp, see `crate::qwen4exp`): the token's raw key `k` (`d` floats)
    /// goes to key row `pos` of cache `kv` (`(1, d)`); value row `pos` gets, when the token
    /// completes a block of `ratio` (`(pos + 1) % ratio == 0`), the block's pooled key: the
    /// mean of its raw keys, RMS-normed with `norm`, RoPE'd (first `2 * half_rot` dimensions,
    /// table `rope` of [`Graph::rope_halves`], which holds the angles of the block's first
    /// position), else zeros. The ops follow the CPU path's order (RMSNorm factors may differ
    /// in the last bit).
    QsaKey {
        k: View,
        kv: usize,
        d: usize,
        ratio: usize,
        norm: &'a [f32],
        eps: f32,
        half_rot: usize,
        rope: usize,
    },
    /// QSA block selection: past `top` complete blocks, the raw queries `q` (`[nh, d]`) are
    /// RMS-normed (`norm`) and RoPE'd (table `rope`), every complete block scored against the
    /// pooled keys of cache `kv` (`scale * sum_h relu(q_h . k)`, into `scores`, one float per
    /// block), and the positions attended written to `sel` (u32 bits): the `top` best blocks
    /// (ties to the lower block) in ascending order, `ratio` positions each, then the
    /// incomplete tail up to the token. Nothing runs while every block fits the budget.
    QsaSelect {
        q: View,
        kv: usize,
        nh: usize,
        d: usize,
        ratio: usize,
        top: usize,
        norm: &'a [f32],
        eps: f32,
        scale: f32,
        half_rot: usize,
        rope: usize,
        scores: View,
        /// Floats of `scores` (most blocks scored).
        cap: usize,
        sel: View,
    },
    /// The first half of the runtime LoRA updates of a linear op (see `crate::lora`): `u = A x`
    /// (`a` `[r, n_in]`) as partial sums over chunks of [`LORA_CHUNK`] inputs, `u[c * r + k]`
    /// the sum of chunk `c` for component `k` ([`lora_chunks`] chunks). It only reads `x`, so it
    /// runs beside the matvec.
    LoraDown {
        a: Cow<'a, [f32]>,
        x: View,
        u: View,
        r: usize,
        n_in: usize,
    },
    /// The second half, after the matvec: `y += g * sum_k u_k S[scale[k]] B^T[k]` with `u_k` the
    /// sum of the chunks of [`Op::LoraDown`] in order, `bt` `[r, n_out]`, `S` the strengths of
    /// [`Graph::strengths`] (written before every step) and `g` the sigmoid of the scalar at
    /// `gate` (a gated shared expert, [`LinMode::AddGated`]) or 1.
    LoraUp {
        bt: Cow<'a, [f32]>,
        scale: Vec<u32>,
        u: View,
        y: View,
        gate: Option<View>,
        r: usize,
        n_in: usize,
        n_out: usize,
    },
    /// [`Op::Attend`] under QSA: over the positions [`Op::QsaSelect`] wrote to `sel`, or all of
    /// them while every block fits the budget (`top` blocks of `ratio`).
    AttendSel {
        q: View,
        out: View,
        kv: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        scale: f32,
        gate: Option<(View, usize)>,
        sel: View,
        ratio: usize,
        top: usize,
    },
    /// The input transform of a Hadamard-folded weight ([`crate::hadamard::Fold::apply`]) of a
    /// row of `n` values: `out = H (D P x)` (P the value-head permutation, D the signs, H the
    /// blocked Walsh-Hadamard rotation), for the [`Op::Linear`]s that read `out`.
    Fold {
        x: View,
        out: View,
        n: usize,
        fold: &'a crate::hadamard::Fold,
    },
    /// The blend of a looped Qwen4's passes (`crate::qwen4_loop`): per stream `s` of the `hc`
    /// streams of `n`, `out = ca a + cu u rms(a_s) / rms(u_s) + cv v rms(a_s) / rms(v_s)`, with
    /// `rms(x_s) = sqrt(mean of x_s^2 + eps)` and `coef` `[ca | cu | cv]` (`hc n` each), or
    /// `[ca | cv]` without `u`. `out` may be `a`.
    LoopBlend {
        a: View,
        u: Option<View>,
        v: View,
        out: View,
        coef: &'a [f32],
        n: usize,
        hc: usize,
        eps: f32,
    },
    /// DFlash-2's convolution over the rows of a draft block's step (`crate::dspark`,
    /// `Dflash2Config`): row `r` of `out` is `sum over taps t <= r of (base[t][c] + k[r][t][c /
    /// group]) * x[r - t][c]` over the `n` channels, `base` `[taps, n]`, `k` a row's `taps * n /
    /// group` coefficients. The rows are the step's own (a step of one token sees tap 0 only);
    /// `out` is another place than `x`. A plan of a single conversation's rows only (not
    /// [`DecodePlan::step_rows`]).
    BlockConv {
        x: View,
        k: View,
        out: View,
        base: &'a [f32],
        n: usize,
        taps: usize,
        group: usize,
    },
}

/// The largest rank (all chained adapters of a layer together) of [`Op::LoraUp`].
pub const LORA_MAX_RANK: usize = 256;

/// Inputs per partial sum of [`Op::LoraDown`].
pub const LORA_CHUNK: usize = 1024;

/// Partial sums per component of [`Op::LoraDown`] over `n_in` inputs.
pub fn lora_chunks(n_in: usize) -> usize {
    n_in.div_ceil(LORA_CHUNK)
}

/// Low-rank updates on the device ([`Op::LoraDown`], [`Op::LoraUp`]): `a` is `[r, n_in]`, `bt`
/// (B transposed) `[r, n_out]`, component `k` taking strength `scale[k]` of
/// [`Graph::strengths`]. Chained adapters are concatenated along the rank.
pub struct LoraSide<'a> {
    pub a: Cow<'a, [f32]>,
    pub bt: Cow<'a, [f32]>,
    pub scale: Vec<u32>,
    pub r: usize,
    pub n_in: usize,
    pub n_out: usize,
}

/// The LoRA updates of every expert of an MoE layer ([`Experts::lora`]), padded to one rank `r`
/// (zero components where an expert has fewer): `a` `[n_exp, r, n_in]`, `bt` `[n_exp, r,
/// n_out]`, `scale` `[n_exp, r]` (strength ids, see [`LoraSide`]).
pub struct LoraStack {
    pub a: Vec<f32>,
    pub bt: Vec<f32>,
    pub scale: Vec<u32>,
    pub r: usize,
    pub n_in: usize,
    pub n_out: usize,
}

/// Runtime LoRA updates of routed experts: `gate_up` on the fused gate then up rows (`n_out = 2
/// * inter`, either storage), `down` on the down projections. With `gate_up` the pair matvecs
/// write the raw gate / up outputs to `raw` (`[k, 2 * inter]`), the updates are added and the
/// activation taken from there; `down`'s update is added to `y` with each slot's routing weight.
/// `u` is `[k, max rank]` scratch.
pub struct ExpertLora {
    pub gate_up: Option<LoraStack>,
    pub down: Option<LoraStack>,
    pub raw: View,
    pub u: View,
}

/// Elementwise ops ([`Op::Ew`]).
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Ew {
    /// `out = a * s`
    Scale(f32),
    /// `out = tanh(a / cap) * cap`
    Softcap(f32),
    /// `out = (a * sa + b * sb) * s`
    Combine { sa: f32, sb: f32, s: f32 },
    /// `out = silu(a * s)`
    SiluScale(f32),
    /// The values an NVFP4 kernel reads of `a` ([`crate::glimmer::nvfp4_act`] with the
    /// activations' scale `1 / gs`): blocks of 16, so `n` a multiple of 16 and `out` another
    /// place than `a`. CUDA only (a Metal plan with it is declined: the CPU's path).
    Nvfp4Act { gs: f32 },
}

impl<'a> Op<'a> {
    /// RMSNorm of one row of `n` values with weights `w`.
    pub fn norm(x: View, out: View, w: &'a [f32], n: usize, eps: f32) -> Self {
        Op::Norm {
            x,
            out,
            w: Some(Cow::Borrowed(w)),
            pre: 1.0,
            n,
            rows: 1,
            x_stride: n,
            out_stride: n,
            eps,
            add: false,
        }
    }
}

/// The routed experts of an MoE layer: per expert, `gate[e]` is `[inter, h]` (with `up[e]`
/// `[inter, h]`), or without `up` the fused `[2 * inter, h]` gate then up rows; `down[e]` is
/// `[h, inter]`. One storage format per projection.
pub struct Experts<'a> {
    pub gate: Vec<WeightRef<'a>>,
    pub up: Option<Vec<WeightRef<'a>>>,
    pub down: Vec<WeightRef<'a>>,
    pub h: usize,
    pub inter: usize,
    pub k: usize,
    pub x: View,
    pub sel: View,
    /// `[k, inter]` scratch.
    pub act: View,
    pub y: View,
    /// GELU-tanh experts (else SiLU).
    pub gelu: bool,
    /// Ungated squared-ReLU experts (Nemotron-H): `act[s] = relu(up_e x)^2`, the up matrices
    /// `[inter, h]` in `gate` and `up` None (instead of a fused gate / up).
    pub relu2: bool,
    /// `y +=` the weighted sum (else `y =`).
    pub add: bool,
    /// Neuron edits of the routed experts' activations (entries with expert ids, see
    /// [`crate::intervene::GpuNeurons`]): `(hot, n)`.
    pub edits: Option<(View, usize)>,
    /// Runtime LoRA updates of the experts.
    pub lora: Option<Box<ExpertLora>>,
}

/// Whether two weights can form one [`LinMode::SiluPair`] / [`LinMode::GeluPair`] matvec (same
/// storage format); otherwise use two matvecs and [`Op::Glu`].
pub fn pairable(a: &WeightRef, b: &WeightRef) -> bool {
    match (a, b) {
        (WeightRef::Bf16(_), WeightRef::Bf16(_)) | (WeightRef::Q8(_), WeightRef::Q8(_)) => true,
        (WeightRef::Q4(x), WeightRef::Q4(y)) => x.offsets.as_ref().map(|o| o.group) == y.offsets.as_ref().map(|o| o.group),
        (WeightRef::Gguf(x), WeightRef::Gguf(y)) => x.kind == y.kind,
        _ => false,
    }
}

/// The gated delta rule of Gated DeltaNet (Qwen3.5 / 3.8 linear attention, see `crate::qwen`)
/// for one token over all value heads, then the gated RMSNorm.
/// Mamba-2's state update of one token ([`Op::Mamba2`]): per head `h` (group `g = h / (nh /
/// ng)`), `dt = softplus(dt_raw[h] + dt_bias[h])` clamped to `[dt_min, dt_max]`, `S_h <-
/// exp(dt a[h]) S_h + dt x_h B_g^T` (`S_h` `[hd, ns]`), then `out_h = (S_h C_g + d[h] x_h) *
/// silu(z_h)`, the gated output before its grouped RMSNorm.
pub struct Mamba2<'a> {
    /// The convolution's output `[x (nh * hd) | B (ng * ns) | C (ng * ns)]`.
    pub xbc: View,
    /// The gate `z` (`nh * hd`).
    pub z: View,
    /// The raw time steps (`nh`).
    pub dt: View,
    /// `nh * hd`.
    pub out: View,
    /// Recurrent state `[nh, hd, ns]`.
    pub state: usize,
    pub nh: usize,
    pub hd: usize,
    pub ng: usize,
    pub ns: usize,
    /// `A = -exp(A_log)`, `D` and the time step bias (`nh` each).
    pub a: &'a [f32],
    pub d: &'a [f32],
    pub dt_bias: &'a [f32],
    pub dt_min: f32,
    pub dt_max: f32,
}

pub struct GdnRule<'a> {
    /// Conv outputs `[q | k | v]` (`2 * nk * hdk + nv * hdv`), gate inputs `z` (`nv * hdv`),
    /// `b` and `a` (`nv` each).
    pub c: View,
    pub z: View,
    pub b: View,
    pub a: View,
    /// `[nv * hdv]`: the rule's output after the gated RMSNorm.
    pub out: View,
    /// Recurrent state `[nv, hdk, hdv]`.
    pub state: usize,
    pub nk: usize,
    pub nv: usize,
    pub hdk: usize,
    pub hdv: usize,
    /// Value head `h` reads key head `h % nk` (GGUF) rather than `h / (nv / nk)`.
    pub tiled: bool,
    /// The output gate is `sigmoid(z)` (Qwen4-Exp) rather than `silu(z)`.
    pub sigmoid_gate: bool,
    pub decay_coef: &'a [f32],
    pub dt_bias: &'a [f32],
    pub norm_w: &'a [f32],
    pub eps: f32,
}

/// One token's forward pass.
pub struct Graph<'a> {
    /// Activation buffer sizes (floats).
    pub bufs: Vec<usize>,
    pub ops: Vec<Op<'a>>,
    /// Where the input embedding goes (`hidden` floats).
    pub input: View,
    /// The final hidden state read back after the pass.
    pub hidden: View,
    pub n_hidden: usize,
    /// Floats of the input per token (0: `n_hidden`).
    pub n_input: usize,
    /// Ops from this index on compute the logits (skipped when the caller wants the hidden
    /// state only).
    pub head_from: usize,
    /// The logits (`n` floats) the head ops produce.
    pub logits: Option<(View, usize)>,
    /// `(n_kv, hd)` of each KV cache the ops use.
    pub kv: Vec<(usize, usize)>,
    /// Per KV cache (missing or 0: none), the sliding window every op that reads it attends
    /// over (`Op::Attend`'s `window`, no `block`): the backends may keep its device copy as a
    /// ring of the window and a few rows more, the host cache keeping every position
    /// (docs/sessions.md).
    pub kv_window: Vec<usize>,
    /// cos / sin entries per position of each RoPE table `QkRope` uses (half the rotated
    /// dimensions).
    pub rope_halves: Vec<usize>,
    /// A second host input (e.g. per-layer embeddings), `n` floats, if any.
    pub input2: Option<(View, usize)>,
    /// Sizes (floats) of the recurrent states the ops use (host memory, see [`Step::states`]).
    pub states: Vec<usize>,
    /// Intervention parameters (`crate::intervene`): the per-step part (`hot`, floats) and the
    /// part refreshed only when its key changes (`cold`), see [`Step::params`].
    pub params: Option<((View, usize), (View, usize))>,
    /// A buffer the ops copy residual streams into (`n` floats per token), read back after the
    /// pass ([`Step::capture`]; DSpark target features).
    pub capture: Option<(View, usize)>,
    /// Weight streaming: `(first op, unit)` where each streaming unit of the model starts (in
    /// op order; the ops before the first belong to none), and the streamer that brings the
    /// units in. Linear ops of units that are not resident carry [`streamed_weight`] as their
    /// device state: the plan wraps their memory per step, after the unit arrived, and drops
    /// the wrap once the device has read it, so the pages can leave the cache.
    pub units: Vec<(usize, usize)>,
    pub gate: Option<std::sync::Arc<dyn UnitGate>>,
    /// The strengths of the LoRA updates ([`Op::LoraUp`], [`Experts::lora`]), read before every
    /// step.
    pub strengths: Vec<crate::lora::Strength>,
    /// Greedy chains ([`DecodePlan::greedy`]): the token embedding table the input row is read
    /// from (`n_input` columns) and the factor it is multiplied by, as the host computes the
    /// input (`Table::row`, then `* scale`).
    pub embed: Option<(&'a crate::model::Table<'a>, f32)>,
    /// The table of the second input ([`Graph::input2`]), when it is a token's row.
    pub embed2: Option<&'a crate::model::Table<'a>>,
    /// Identifies the model whose plans share slots (device copies of the caches): plans of
    /// graphs with the same caches, states and key share them. None: the graph's first weight
    /// (graphs of part of a model's layers set the model's key).
    pub layout_key: Option<usize>,
    /// The int8 planes a backend's int8 kernels round the activations of this model's matmuls
    /// to ([`crate::quant::ActPlanes`]: three carry a float's bits), for a model whose routers
    /// turn the rounding of one plane into other experts; 0 or 1: the backend's default (one
    /// plane). CUDA's plans take it (`cuda_decode.rs`); the other backends' kernels round
    /// nothing to int8.
    pub act_planes: usize,
    /// A prompt plan whose weights are not the device's (the host layers of a model split
    /// between host and device, [`card_scope`]): its linear ops carry [`card_weight`] and its
    /// routed experts' matrices are the host's; the plan sends them to the card at every step
    /// a unit of ops at a time (a run of ops whose weights take the largest op's at most), the
    /// next unit's under this one's kernels.
    /// CUDA's prompt plans only (on other backends a split builds none).
    pub card: bool,
}

/// The weight streamer as a decode plan sees it (see [`Graph::units`]).
pub trait UnitGate: Send + Sync {
    /// Waits until unit `u` is in memory; it stays in use until [`Self::end`].
    fn begin(&self, u: usize);
    fn end(&self, u: usize);
    /// Whether unit `u` stays in memory (its weights are wrapped once, as without streaming).
    fn resident(&self, u: usize) -> bool;
    /// The memory of unit `u`: page-aligned `(address, length)` spans.
    fn spans(&self, u: usize) -> Vec<(usize, usize)>;
    /// On-demand parts of unit `u` (its routed experts, read once routing chose them).
    fn part_count(&self, _u: usize) -> usize {
        0
    }
    /// The memory of part `p` of unit `u`, as page-aligned spans.
    fn part_spans(&self, _u: usize, _p: usize) -> Vec<(usize, usize)> {
        Vec::new()
    }
    /// Inside `begin(u)`: reads parts `ids` of unit `u` and waits for them.
    fn need_parts(&self, _u: usize, _ids: &[usize]) {}
    /// Whether part `p` of unit `u` is still wanted in memory (in use or cached): a backend
    /// keeping it mapped between steps lets go of it otherwise, so that its pages can be dropped.
    fn part_cached(&self, _u: usize, _p: usize) -> bool {
        false
    }
    /// Keep only (unit, part) pairs that the accelerator may unmap.
    /// A streamer can check all candidates under one cache lock.
    fn retain_uncached_parts(&self, parts: &mut Vec<(usize, usize)>) {
        parts.retain(|&(u, p)| !self.part_cached(u, p));
    }
    /// The device reads the streamed units (a plan was built over them): the streamer may leave
    /// mapping their pages to it.
    fn device_reads(&self, _on: bool) {}
    /// The device reads the streamed units and parts in place through this process's page
    /// tables (CUDA on a DGX Spark): the streamer maps their pages before they are used, takes
    /// the mapping's huge pages away and drops whole runs of entries only (`crate::stream`).
    fn device_maps(&self, _on: bool) {}
    /// Whether the streamed model would fit this device held in memory: its prompts then keep
    /// the held model's chunks (the held bits); one that would not has no held run to match,
    /// and its prompt plans may take longer chunks, each reading the streamed units once.
    fn held_fits(&self) -> bool {
        true
    }
    /// Backend state kept as long as the streamed memory (wraps of cached parts).
    fn device_state(&self) -> Option<&std::sync::Mutex<Option<Box<dyn std::any::Any + Send + Sync>>>> {
        None
    }
    /// This gate without keeping the streamer alive, for a plan that may outlive its model
    /// (None: the plan keeps the gate itself).
    fn weak(&self) -> Option<WeakGate> {
        None
    }
}

/// A [`UnitGate`] as [`UnitGate::weak`] gives it: the gate while its streamer is alive.
pub type WeakGate = Box<dyn Fn() -> Option<std::sync::Arc<dyn UnitGate>> + Send + Sync>;

impl UnitGate for crate::stream::StreamHook {
    fn begin(&self, u: usize) {
        crate::stream::StreamHook::begin(self, u)
    }
    fn end(&self, u: usize) {
        self.leave(u)
    }
    fn resident(&self, u: usize) -> bool {
        self.is_resident(u)
    }
    fn spans(&self, u: usize) -> Vec<(usize, usize)> {
        self.unit_spans(u)
    }
    fn part_count(&self, u: usize) -> usize {
        crate::stream::StreamHook::part_count(self, u)
    }
    fn part_spans(&self, u: usize, p: usize) -> Vec<(usize, usize)> {
        crate::stream::StreamHook::part_spans(self, u, p)
    }
    fn need_parts(&self, u: usize, ids: &[usize]) {
        crate::stream::StreamHook::need_parts(self, u, ids)
    }
    fn part_cached(&self, u: usize, p: usize) -> bool {
        crate::stream::StreamHook::part_cached(self, u, p)
    }
    fn retain_uncached_parts(&self, parts: &mut Vec<(usize, usize)>) {
        crate::stream::StreamHook::retain_uncached_parts(self, parts)
    }
    fn device_reads(&self, on: bool) {
        self.set_device_reads(on)
    }
    fn device_maps(&self, on: bool) {
        self.set_device_maps(on)
    }
    fn held_fits(&self) -> bool {
        crate::stream::StreamHook::held_fits(self)
    }
    fn device_state(&self) -> Option<&std::sync::Mutex<Option<Box<dyn std::any::Any + Send + Sync>>>> {
        Some(crate::stream::StreamHook::device_state(self))
    }
    fn weak(&self) -> Option<WeakGate> {
        let w = self.downgrade();
        Some(Box::new(move || {
            w.upgrade().map(|h| std::sync::Arc::new(h) as std::sync::Arc<dyn UnitGate>)
        }))
    }
}

/// The device state of a weight that streams ([`Graph::units`]): a marker, nothing is wrapped.
pub struct StreamedWeight;

/// [`StreamedWeight`] as a [`DeviceWeight`].
pub fn streamed_weight() -> &'static DeviceWeight {
    static W: std::sync::OnceLock<DeviceWeight> = std::sync::OnceLock::new();
    W.get_or_init(|| Box::new(StreamedWeight))
}

/// Whether `dev` is [`streamed_weight`].
pub fn is_streamed(dev: &DeviceWeight) -> bool {
    dev.is::<StreamedWeight>()
}

/// The device state of a weight a prompt plan sends to the card at each step ([`Graph::card`]):
/// a marker, the weight has no copy on the device.
pub struct CardWeight;

/// [`CardWeight`] as a [`DeviceWeight`].
pub fn card_weight() -> &'static DeviceWeight {
    static W: std::sync::OnceLock<DeviceWeight> = std::sync::OnceLock::new();
    W.get_or_init(|| Box::new(CardWeight))
}

/// Whether `dev` is [`card_weight`].
pub fn is_card(dev: &DeviceWeight) -> bool {
    dev.is::<CardWeight>()
}

thread_local! {
    /// Inside [`card_scope`]: graphs are built for plans that send their weights to the card.
    static CARD_GRAPH: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Builds `f`'s graphs as [`Graph::card`] graphs: the models' graph builders give their
/// linear layers' weights as [`card_weight`] (no device copy made, [`card_graph`]) and the
/// graphs come out marked.
pub fn card_scope<R>(f: impl FnOnce() -> R) -> R {
    struct Back(bool);
    impl Drop for Back {
        fn drop(&mut self) {
            CARD_GRAPH.with(|c| c.set(self.0));
        }
    }
    let _back = Back(CARD_GRAPH.with(|c| c.replace(true)));
    f()
}

/// Whether graphs built now are [`Graph::card`] graphs ([`card_scope`]).
pub fn card_graph() -> bool {
    CARD_GRAPH.with(|c| c.get())
}

/// The host spans `(address, bytes)` of a matrix that a device copy of it holds (the stored
/// rows, and for Q8 / Q4 matrices their scales and offsets).
pub(crate) fn weight_spans(w: &WeightRef) -> Vec<(usize, usize)> {
    match w {
        WeightRef::Gguf(m) => vec![(m.data.as_ptr() as usize, m.n_out * m.row_bytes())],
        WeightRef::Bf16(v) => vec![(v.as_ptr() as usize, v.len() * 2)],
        WeightRef::Q8(m) => vec![(m.q.as_ptr() as usize, m.q.len()), (m.scales.as_ptr() as usize, m.scales.len() * 4)],
        WeightRef::Q4(m) => {
            let mut v = vec![(m.q.as_ptr() as usize, m.q.len()), (m.scales.as_ptr() as usize, m.scales.len() * 2)];
            if let Some(o) = &m.offsets {
                v.push((o.v.as_ptr() as usize, o.v.len() * 2));
            }
            v
        }
    }
}

/// The matrices of graph op `op` that a [`Graph::card`] plan sends: its linear weights that
/// carry [`card_weight`], every routed expert's.
pub(crate) fn card_op_weights<'g>(op: &'g Op<'g>) -> Vec<&'g WeightRef<'g>> {
    match op {
        Op::Linear { w, dev, w2, .. } => {
            let mut v = Vec::new();
            if is_card(dev) {
                v.push(w);
            }
            if let Some((w2, d2)) = w2
                && is_card(d2)
            {
                v.push(w2);
            }
            v
        }
        Op::Experts(ex) => ex.gate.iter().chain(ex.up.iter().flatten()).chain(&ex.down).collect(),
        _ => Vec::new(),
    }
}

/// A run of a [`Graph::card`] graph's ops whose weights go to the card together
/// ([`card_units`]): the graph op it starts at, and its matrices' host spans (each once).
pub(crate) struct CardUnit {
    #[cfg_attr(
        not(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32")))),
        allow(dead_code)
    )]
    pub start: usize,
    /// Of a routed experts op sent in pieces ([`card_pieces`]), the plan op of its pieces the
    /// unit starts at (its gate / up pieces `0..n`, then its down pieces `n..2n`); else 0.
    #[cfg_attr(
        not(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32")))),
        allow(dead_code)
    )]
    pub sub: usize,
    pub spans: Vec<(usize, usize)>,
}

/// Most pieces a card plan sends a layer's routed experts in ([`card_pieces`]), and the least
/// bytes of a piece's gate and up matrices.
const CARD_PIECES_MAX: usize = 16;
const CARD_PIECE_LEAST: usize = 16 << 20;

thread_local! {
    /// Inside [`card_whole`]: card graphs' routed experts go whole.
    static CARD_WHOLE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Builds `f`'s card plans with each layer's routed experts sent whole (one unit), not in
/// pieces ([`card_pieces`]): the plan for a prompt's last step of fewer tokens than the
/// grouped GEMMs take, whose kernels read every expert's matrices of a token at once.
pub(crate) fn card_whole<R>(f: impl FnOnce() -> R) -> R {
    let back = CARD_WHOLE.with(|c| c.replace(true));
    let r = f();
    CARD_WHOLE.with(|c| c.set(back));
    r
}

/// [`set_card_piece_bytes`]'s bytes (0: unset).
static CARD_PIECE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Sets the bytes of a piece of a card plan's routed experts (their gate and up matrices) it
/// aims at, whatever the graph's other ops (tests: `Some(1)`, an expert a piece, up to
/// 16 pieces); None: the default (`card_pieces`).
pub fn set_card_piece_bytes(bytes: Option<usize>) {
    CARD_PIECE.store(bytes.unwrap_or(0), std::sync::atomic::Ordering::Relaxed);
}

/// Whether card graphs' routed experts go in pieces (not inside [`card_whole`];
/// `OXINFER_GPU_CARD_PIECES=0`: never).
fn card_pieces_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    !CARD_WHOLE.with(|c| c.get()) && *ON.get_or_init(|| std::env::var("OXINFER_GPU_CARD_PIECES").map_or(true, |v| v != "0"))
}

/// The routed experts a card plan's grouped GEMMs take in pieces: GGUF matrices, or
/// `--quant` q8 / q4 ones (not affine), without LoRA updates or neuron edits.
fn card_pieceable(ex: &Experts) -> bool {
    let gg = |ws: &[WeightRef]| ws.iter().all(|w| matches!(w, WeightRef::Gguf(_)));
    let own = |ws: &[WeightRef]| {
        ws.iter().all(|w| matches!(w, WeightRef::Q8(_))) || ws.iter().all(|w| matches!(w, WeightRef::Q4(m) if m.offsets.is_none()))
    };
    let all = |f: &dyn Fn(&[WeightRef]) -> bool| f(&ex.gate) && f(&ex.down) && ex.up.as_deref().is_none_or(f);
    ex.lora.is_none() && ex.edits.is_none() && !ex.gate.is_empty() && ex.down.len() == ex.gate.len() && (all(&gg) || all(&own))
}

/// The routed experts ops of a [`Graph::card`] graph sent in pieces of experts: per such op,
/// its index, the experts of a piece and the pieces. A piece's gate and up matrices take
/// about as much as the graph's largest other op ([`CARD_PIECE_LEAST`] at least, at most
/// [`CARD_PIECES_MAX`] pieces), so that a layer's experts do not set a slot's size alone
/// (Nemotron-3.5-Lightning's 685 MB a layer, Qwen3-30B-A3B's 373 MB). Its kernels run piece
/// by piece (each piece's gate / up GEMM over the tiles of its experts, then each piece's
/// down GEMM, one combination): each output the whole op's arithmetic.
pub(crate) fn card_pieces(g: &Graph) -> Vec<(usize, usize, usize)> {
    if !g.card || !card_pieces_on() {
        return Vec::new();
    }
    let bytes = |ws: &mut dyn Iterator<Item = &WeightRef>| ws.flat_map(weight_spans).map(|(_, n)| card_span_bytes(n)).sum::<usize>();
    let target = match CARD_PIECE.load(std::sync::atomic::Ordering::Relaxed) {
        0 => g
            .ops
            .iter()
            .filter(|op| !matches!(op, Op::Experts(ex) if card_pieceable(ex)))
            .map(|op| bytes(&mut card_op_weights(op).into_iter()))
            .max()
            .unwrap_or(0)
            .max(CARD_PIECE_LEAST),
        n => n,
    };
    g.ops
        .iter()
        .enumerate()
        .filter_map(|(i, op)| {
            let Op::Experts(ex) = op else { return None };
            if !card_pieceable(ex) {
                return None;
            }
            let n = ex.gate.len();
            let gu = bytes(&mut ex.gate.iter().chain(ex.up.iter().flatten()));
            let np = gu.div_ceil(target).clamp(1, n.min(CARD_PIECES_MAX));
            let per = n.div_ceil(np);
            let np = n.div_ceil(per);
            (np > 1).then_some((i, per, np))
        })
        .collect()
}

/// Bytes a span takes in a card plan's slot (256-byte aligned).
fn card_span_bytes(n: usize) -> usize {
    n.next_multiple_of(256)
}

/// The units a [`Graph::card`] plan sends its weights in, in op order: runs of the ops with
/// weights, none past the largest op's weights (so one op at least). Consecutive units go to
/// the plan's two slots in turn (a unit's copy runs under the one before's kernels), so the
/// slots are as large as the largest of their units, not of a layer. Of two groupings, the
/// one whose slots take less: each op joining the unit before while it fits (a dense layer's
/// attention matrices together, its MLP's pair, its down projection with the next layer's
/// first matrices), or with the ops of more than half the largest alone (a layer of routed
/// experts alone in one slot, its attention's matrices in the other, where layers' experts of
/// several sizes would put the next layer's attention with the smaller ones and the experts
/// in both slots). A routed experts op sent in pieces ([`card_pieces`]) counts as its pieces'
/// gate / up matrices, then their down ones, each an op of its own.
pub(crate) fn card_units(g: &Graph) -> Vec<CardUnit> {
    let mut seen = std::collections::HashSet::new();
    let pieces = card_pieces(g);
    // Per op its weights (a routed experts op in pieces: per piece its gate and up matrices,
    // then per piece its down ones), each span once.
    let mut ops: Vec<CardUnit> = Vec::new();
    for (i, op) in g.ops.iter().enumerate() {
        let mut part = |sub: usize, ws: &mut dyn Iterator<Item = &WeightRef>| {
            let sp: Vec<(usize, usize)> = ws.flat_map(weight_spans).filter(|&(a, n)| n > 0 && seen.insert(a)).collect();
            if !sp.is_empty() {
                ops.push(CardUnit { start: i, sub, spans: sp });
            }
        };
        match (op, pieces.iter().find(|p| p.0 == i)) {
            (Op::Experts(ex), Some(&(_, per, np))) => {
                let n = ex.gate.len();
                let range = |p: usize| p * per..((p + 1) * per).min(n);
                for p in 0..np {
                    let r = range(p);
                    part(p, &mut ex.gate[r.clone()].iter().chain(ex.up.iter().flat_map(|u| &u[r.clone()])));
                }
                for p in 0..np {
                    part(np + p, &mut ex.down[range(p)].iter());
                }
            }
            _ => part(0, &mut card_op_weights(op).into_iter()),
        }
    }
    let bytes = |sp: &[(usize, usize)]| sp.iter().map(|&(_, n)| card_span_bytes(n)).sum::<usize>();
    let cap = ops.iter().map(|o| bytes(&o.spans)).max().unwrap_or(0);
    let group = |alone: bool| {
        let mut units: Vec<CardUnit> = Vec::new();
        let (mut used, mut sealed) = (0usize, false);
        for CardUnit { start: i, sub, spans: sp } in &ops {
            let b = bytes(sp);
            let big = alone && 2 * b > cap;
            match units.last_mut() {
                Some(u) if !sealed && !big && used + b <= cap => {
                    u.spans.extend(sp.iter().copied());
                    used += b;
                }
                _ => {
                    units.push(CardUnit {
                        start: *i,
                        sub: *sub,
                        spans: sp.clone(),
                    });
                    used = b;
                }
            }
            sealed = big;
        }
        units
    };
    let (joined, alone) = (group(false), group(true));
    let total = |u: &[CardUnit]| card_slots(u).iter().sum::<usize>();
    if total(&alone) < total(&joined) { alone } else { joined }
}

/// The bytes of a card plan's two slots ([`card_units`]: the even units go to the first, the
/// odd ones to the second).
pub(crate) fn card_slots(units: &[CardUnit]) -> [usize; 2] {
    let mut s = [0usize; 2];
    for (k, u) in units.iter().enumerate() {
        s[k % 2] = s[k % 2].max(u.spans.iter().map(|&(_, n)| card_span_bytes(n)).sum());
    }
    s
}

/// The bytes of the two slots of a card plan of graph `g` (a model's host layers but its
/// last, built under [`card_scope`]: what a split's card plan takes at most), for a split's
/// room ([`HybridRoom::with_card`]); 0 without one.
pub(crate) fn card_slot_bytes(g: Option<&Graph>) -> CardSlots {
    let Some(g) = g.filter(|g| g.card) else {
        return CardSlots::default();
    };
    let sum = |u: &[CardUnit]| card_slots(u).iter().sum::<usize>() as u64;
    CardSlots {
        pieces: sum(&card_units(g)),
        whole: card_whole(|| sum(&card_units(g))),
    }
}

/// The bytes of a card plan's two slots ([`card_slot_bytes`]): its routed experts in pieces
/// ([`card_pieces`]), and whole (the plan of its short steps, in the same arena).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CardSlots {
    pub pieces: u64,
    pub whole: u64,
}

/// Whether a model split between host and device keeps a prompt plan of its host layers whose
/// weights go to the card at each step ([`Graph::card`], [`card_front`]), counted in the
/// split's room (`OXINFER_GPU_CARD=0`: none, the host runs those layers of every prompt).
pub(crate) fn card_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OXINFER_GPU_CARD").map_or(true, |v| v != "0"))
}

/// [`card_min`]'s tokens set by a test (0: unset).
static CARD_MIN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Sets the fewest tokens of a prompt whose host layers run on the card (tests; None: the
/// default or `OXINFER_GPU_CARD_MIN`).
pub fn set_card_min(tokens: Option<usize>) {
    CARD_MIN.store(tokens.unwrap_or(0), std::sync::atomic::Ordering::Relaxed);
}

/// The fewest tokens of a prompt whose host layers run on the card ([`card_front`]); shorter
/// prompts run them on the host. `model`: the model's own ([`card_min_tokens`]);
/// `OXINFER_GPU_CARD_MIN=N` or [`set_card_min`] sets it for every model.
pub(crate) fn card_min(model: usize) -> usize {
    static ENV: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    match CARD_MIN.load(std::sync::atomic::Ordering::Relaxed) {
        0 => ENV
            .get_or_init(|| std::env::var("OXINFER_GPU_CARD_MIN").ok().and_then(|v| v.parse().ok()))
            .unwrap_or(model)
            .max(1),
        n => n,
    }
}

/// The fewest tokens of a prompt from which a card plan of graph `g` ([`Graph::card`]) runs
/// its layers ([`card_min`]): the step's copies cost what the layers' weights take over PCIe,
/// whatever the tokens; the host's layers cost what each token reads of them (routed
/// experts: `k` of `n` experts' weights). So the more weights per token's worth the copies
/// send, the longer the prompt that pays them back: [`CARD_MIN_PER`] tokens per such ratio,
/// [`CARD_MIN_LEAST`] at least. Measured (docs/performance.md): Gemma 4 31B (dense, ratio 1)
/// ahead on the card from 64 tokens on, Qwen3-30B-A3B (ratio 10.8) from about 180.
pub(crate) fn card_min_tokens(g: &Graph) -> usize {
    let (mut sent, mut read) = (0f64, 0f64);
    for op in &g.ops {
        let b: usize = card_op_weights(op).into_iter().map(|w| w.bytes()).sum();
        sent += b as f64;
        read += match op {
            Op::Experts(ex) if !ex.gate.is_empty() => b as f64 * ex.k as f64 / ex.gate.len() as f64,
            _ => b as f64,
        };
    }
    let ratio = if read > 0.0 { sent / read } else { 1.0 };
    let n = ((CARD_MIN_PER as f64 * ratio).round() as usize).max(CARD_MIN_LEAST);
    if std::env::var_os("OXINFER_GPU_PLAN_DEBUG").is_some() && !card_measuring() {
        eprintln!(
            "[hybrid: the host layers' card plan sends {:.0} MB a step, a token reads {:.0} MB of them: prompts of {n} tokens and more on it]",
            sent / 1048576.0,
            read / 1048576.0
        );
    }
    n
}

/// [`card_min_tokens`]' tokens per weights' worth a token reads, and its least.
const CARD_MIN_PER: usize = 16;
const CARD_MIN_LEAST: usize = 64;

thread_local! {
    /// Inside [`card_pair`]: the bytes the device layers' prompt plan's arena takes at least
    /// (0: its own), the arena it lends the card plan, and whether a card plan is measured
    /// (`Some(bytes)` once its build told them).
    static ARENA_LEAST: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static CARD_LENT: std::cell::RefCell<Option<std::sync::Arc<dyn std::any::Any + Send + Sync>>> =
        const { std::cell::RefCell::new(None) };
    static CARD_MEASURE: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// The bytes a prompt plan built now takes for its arena at least ([`card_pair`]; 0: its own).
#[cfg_attr(
    not(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32")))),
    allow(dead_code)
)]
pub(crate) fn arena_least() -> usize {
    ARENA_LEAST.with(|c| c.get())
}

/// The arena lent to a card plan built now ([`card_pair`]).
#[cfg_attr(
    not(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32")))),
    allow(dead_code)
)]
pub(crate) fn card_lent() -> Option<std::sync::Arc<dyn std::any::Any + Send + Sync>> {
    CARD_LENT.with(|c| c.borrow().clone())
}

/// Whether the card plan built now is only measured ([`card_measure`]): its build tells its
/// bytes ([`card_measured`]) and gives no plan.
pub(crate) fn card_measuring() -> bool {
    CARD_MEASURE.with(|c| c.get().is_some())
}

/// A card plan's build measured: its arena's and slots' bytes.
#[cfg_attr(
    not(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32")))),
    allow(dead_code)
)]
pub(crate) fn card_measured(bytes: usize) {
    CARD_MEASURE.with(|c| {
        if let Some(n) = c.get() {
            c.set(Some(n.max(bytes)));
        }
    });
}

/// The device bytes `front` (the build of a card plan) takes for its arena and slots, measured
/// by a build that allocates neither and gives no plan; None where it builds none.
pub(crate) fn card_measure<T>(front: impl FnOnce() -> Option<T>) -> Option<usize> {
    struct Back(Option<usize>);
    impl Drop for Back {
        fn drop(&mut self) {
            CARD_MEASURE.with(|c| c.set(self.0));
        }
    }
    let back = Back(CARD_MEASURE.with(|c| c.replace(Some(0))));
    drop(front());
    let n = CARD_MEASURE.with(|c| c.get()).filter(|&n| n > 0);
    drop(back);
    n
}

/// What [`card_pair`] builds: the host layers' card plan and the fewest tokens of a prompt it
/// runs ([`card_min_tokens`]).
pub(crate) type CardPlan = (Box<dyn DecodePlan>, usize);

/// A split's device step, device prompt and host layers' prompt plans.
pub(crate) type HybridPlans = (Box<dyn DecodePlan>, Option<Box<dyn DecodePlan>>, Option<CardPlan>);

/// A split's device layers' prompt plan (`prompt`) and, with `card`, its host layers' card
/// plan (`front`, [`Graph::card`]) in one arena: a prompt's pass runs the card plan over every
/// chunk, then the device layers' (never both at once), so the card plan's activations and
/// slots take the memory of the device plan's, which decode steps never touch. The card plan
/// is measured first ([`card_measure`]), the device plan's arena made as large as the larger
/// of the two ([`arena_least`]) and lent to the card plan ([`DecodePlan::arena_share`]).
/// Where the backend lends none, the card plan's buffers are its own. Report the shortfall
/// of the device plan if it failed, otherwise only an allocation failure of the actual card
/// plan. An unsupported graph or a failed measurement must not shrink a working split.
pub(crate) fn card_pair(
    card: bool,
    prompt: impl FnOnce() -> Option<Box<dyn DecodePlan>>,
    front: impl Fn() -> Option<CardPlan>,
) -> (Option<Box<dyn DecodePlan>>, Option<CardPlan>, Option<u64>) {
    if !card {
        let p = prompt();
        let short = take_alloc_short().filter(|_| p.is_none());
        return (p, None, short);
    }
    // (What failed before, kept: the measure's build allocates nothing that counts.)
    let before = take_alloc_short();
    let need = card_measure(&front);
    let _ = take_alloc_short();
    let p = {
        let back = ARENA_LEAST.with(|c| c.replace(need.unwrap_or(0)));
        let p = prompt();
        ARENA_LEAST.with(|c| c.set(back));
        p
    };
    let short = match (before, take_alloc_short()) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (a, b) => a.or(b),
    };
    let f = p.as_ref().filter(|_| need.is_some()).and_then(|p| {
        let lent = p.arena_share();
        if std::env::var_os("OXINFER_GPU_PLAN_DEBUG").is_some() {
            eprintln!(
                "[hybrid: the host layers' card plan takes {} MB{}; the device layers' prompt plan's buffers {} MB, their keys and values {} MB of them]",
                need.unwrap_or(0) >> 20,
                if lent.is_some() {
                    ", in the device layers' prompt plan's arena"
                } else {
                    ""
                },
                p.device_bytes().map_or(0, |b| b.0) >> 20,
                p.device_bytes().map_or(0, |b| b.1) >> 20
            );
        }
        let back = CARD_LENT.with(|c| c.replace(lent));
        let f = front();
        CARD_LENT.with(|c| *c.borrow_mut() = back);
        f
    });
    let front_short = take_alloc_short().filter(|_| f.is_none());
    let missing = if p.is_some() { front_short } else { short };
    (p, f, missing)
}

/// [`card_keep`]'s choice set by a test: 0 the default (`OXINFER_GPU_CARD_KEEP`), 1 on, 2 off.
static CARD_KEEP: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Whether a session keeps its card plan's KV copies between prompts (`card_front`; tests,
/// None: the default or `OXINFER_GPU_CARD_KEEP`).
pub fn set_card_keep(on: Option<bool>) {
    CARD_KEEP.store(on.map_or(0, |o| if o { 1 } else { 2 }), std::sync::atomic::Ordering::Relaxed);
}

/// Whether a session keeps its card plan's KV copies between prompts where the split's room
/// allows ([`card_keeps`]): by default (`OXINFER_GPU_CARD_KEEP=0`: each prompt's pass sends
/// the host layers' keys and values up again, into copies of its own freed after it).
fn card_keep() -> bool {
    static ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    match CARD_KEEP.load(std::sync::atomic::Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => *ENV.get_or_init(|| std::env::var("OXINFER_GPU_CARD_KEEP").map_or(true, |v| v != "0")),
    }
}

/// [`card_count_kv`]'s choice set by a test: 0 the default (`OXINFER_GPU_CARD_KV`), 1 on, 2 off.
static CARD_COUNT_KV: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Whether a split counts its host layers' KV copies in its room (`card_count_kv`; tests,
/// None: the default or `OXINFER_GPU_CARD_KV`). For splits decided after the call.
pub fn set_card_count_kv(on: Option<bool>) {
    CARD_COUNT_KV.store(on.map_or(0, |o| if o { 1 } else { 2 }), std::sync::atomic::Ordering::Relaxed);
}

/// Whether a split with a card plan counts its host layers' device copies of their keys and
/// values in its room ([`HybridRoom::card_extra`], [`HYBRID_KV_TOKENS`] positions each or a
/// ring's rows), and its card plan makes them for that many positions at once
/// ([`split_kv_least`]) with `OXINFER_GPU_CARD_KV=1`. By default a pass that finds no room
/// for them frees the device layers' copies, which go up again after it.
pub(crate) fn card_count_kv() -> bool {
    static ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    match CARD_COUNT_KV.load(std::sync::atomic::Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => *ENV.get_or_init(|| std::env::var("OXINFER_GPU_CARD_KV").is_ok_and(|v| v == "1")),
    }
}

/// Whether a split's device layers' plans make their KV copies for the positions the split
/// counted at once ([`split_kv_least`]): by default (`OXINFER_GPU_SPLIT_KV_FULL=0`: as long as
/// the host caches have room for, growing past it).
#[cfg_attr(
    not(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32")))),
    allow(dead_code)
)]
fn split_kv_full() -> bool {
    static ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENV.get_or_init(|| std::env::var("OXINFER_GPU_SPLIT_KV_FULL").map_or(true, |v| v != "0"))
}

thread_local! {
    /// Set while [`hybrid_build`] builds a split's plans on this thread.
    static SPLIT_BUILD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The fewest positions a plan built now makes its session's KV copies for
/// ([`HYBRID_KV_TOKENS`], the host caches' limit at most; 0: as many as the host caches have
/// room for): a split's plans ([`hybrid_build`]), whose room counted that many positions per
/// layer, the device layers' copies ([`split_kv_full`]) and, `card`, the host layers' of its
/// card plan ([`card_count_kv`]). A copy made for fewer was made again for more as a
/// conversation grew past it, the old one beside: near the room's end no memory for both, the
/// old one freed and the host's rows sent up again (Qwen3-30B-A3B: 466 MB, 7% of a 2048-token
/// prompt after 6144 positions).
#[cfg_attr(
    not(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32")))),
    allow(dead_code)
)]
pub(crate) fn split_kv_least(card: bool) -> usize {
    let on = if card { card_count_kv() } else { split_kv_full() };
    if SPLIT_BUILD.with(|b| b.get()) && on { HYBRID_KV_TOKENS } else { 0 }
}

/// Runs `f` with plans built in it a split's ([`split_kv_least`]).
fn split_building<R>(f: impl FnOnce() -> R) -> R {
    struct Back(bool);
    impl Drop for Back {
        fn drop(&mut self) {
            SPLIT_BUILD.with(|b| b.set(self.0));
        }
    }
    let _back = Back(SPLIT_BUILD.with(|b| b.replace(true)));
    f()
}

/// Prompts whose card plan's pass found the session's KV copies of its host layers on the
/// device, kept from the session's last ([`card_front`]).
static CARD_REUSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The prompts so far whose card plan's pass found the session's KV copies of the host
/// layers kept on the device from its last (tests).
pub fn card_reused() -> u64 {
    CARD_REUSED.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether a session keeps a card plan's KV copies of `card` bytes once its prompt's pass
/// ends at position `end`: where they take no more than the room the split counted for the
/// device layers' copies (`planned`: per device layer, its bytes and the positions counted,
/// [`HYBRID_KV_TOKENS`] or a ring's rows) leaves past what the session's copies take at
/// `end`, and the card has the reserve free ([`HYBRID_RESERVE`], `free` its free bytes now)
/// beside what the session's copies grow by to `end` from `held`, their bytes now; `host` the
/// room the split counted for the card plan's copies themselves ([`DecodePlan::kv_counted`],
/// 0 if none). A device-layer step whose copies then find no room frees the kept ones first
/// (the next prompt sends them up again).
pub(crate) fn card_keeps(planned: &[(u64, usize)], end: usize, card: u64, host: u64, held: u64, free: Option<u64>) -> bool {
    let room: u64 = planned.iter().map(|p| p.0).sum();
    let need: u64 = planned
        .iter()
        .map(|&(b, n)| (b as u128 * end.min(n) as u128 / n.max(1) as u128) as u64)
        .sum();
    card + need <= room + host && free.is_some_and(|f| f >= HYBRID_RESERVE + need.saturating_sub(held))
}

/// The card plan's slot session slot `others` keeps ([`card_front`]; empty if none).
fn card_take(_others: &mut Slot) -> Slot {
    #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
    return crate::cuda::slot_take_card(_others);
    #[cfg(not(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32")))))]
    Slot(None)
}

/// Session slot `others` keeps the card plan's slot `card` ([`card_front`]).
fn card_put(_others: &mut Slot, _card: Slot) {
    #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
    crate::cuda::slot_keep_card(_others, _card);
}

/// The bytes of slot `s`'s own KV copies (CUDA; 0 elsewhere).
fn slot_kv(_s: &Slot) -> u64 {
    #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
    return crate::cuda::slot_kv_bytes(_s) as u64;
    #[cfg(not(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32")))))]
    0
}

/// Tokens of prompts whose host layers ran on the device ([`card_front`]).
static CARD_TOKENS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The tokens of prompts whose host layers ran on the device (their weights sent to it at each
/// step) so far (tests).
pub fn card_tokens() -> u64 {
    CARD_TOKENS.load(std::sync::atomic::Ordering::Relaxed)
}

/// The host layers `0..from` of a split model's prompt on the device ([`Graph::card`]'s plan
/// `plan`), chunk by chunk from position `pos`: `x` the input rows (`[t, n_in]`), `rope(pos,
/// m)` a step's `rope_cs`, `kv` and `states` the host layers' caches and recurrent states. A
/// slot of its own holds the device copies of those layers' caches; `others` (the session's
/// slot of the device layers) gives up its copies when the pass has no room for its own
/// ([`beside`]), and keeps the pass's slot after it where the split's room allows
/// ([`card_keeps`], `planned` the device layers' counted KV copies): the session's next
/// prompt sends only the positions added since (decoded on the host, say). Else the slot is
/// freed after the pass, as `OXINFER_GPU_CARD_KEEP=0` always does. The residual stream
/// entering layer `from` of the tokens the device ran (`[c, h]`) and `c`, the tokens of the
/// chunks it ran (a chunk it failed left the caches and states as before it).
#[allow(clippy::too_many_arguments)]
pub(crate) fn card_front<'c>(
    plan: &dyn DecodePlan,
    pos: usize,
    x: &[f32],
    n_in: usize,
    h: usize,
    rope: &dyn Fn(usize, usize) -> Vec<f32>,
    kv: &mut [&'c mut crate::model::LayerCache],
    states: &mut [&'c mut [f32]],
    others: &mut Slot,
    planned: &[(u64, usize)],
) -> (Vec<f32>, usize) {
    let t = x.len() / n_in.max(1);
    let n = plan.tokens().max(1);
    let mut out = crate::kernels::zeros(t * h);
    let keep = card_keep();
    // (A slot kept from the session's last prompt: its copies hold the positions it sent; the
    // plan's step sends what the host added since and what a rewind dropped.)
    let mut slot = if keep { card_take(others) } else { Slot(None) };
    let kept = slot_kv(&slot);
    if kept > 0 {
        CARD_REUSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    let t0 = crate::clock::Instant::now();
    let mut c = 0;
    beside(&mut [others], || {
        while c < t {
            let m = n.min(t - c);
            let cs = rope(pos + c, m);
            let ok = plan.step(
                &mut slot,
                Step {
                    pos: pos + c,
                    t: m,
                    rope_cs: &cs,
                    x: &x[c * n_in..(c + m) * n_in],
                    x2: &[],
                    kv: &mut *kv,
                    states: &mut *states,
                    hidden: &mut out[c * h..(c + m) * h],
                    logits: None,
                    params: None,
                    capture: None,
                    scratch: false,
                    states_kept: c > 0,
                },
            );
            if !ok {
                break;
            }
            c += m;
        }
    });
    let card = slot_kv(&slot);
    let kept_now = keep
        && card > 0
        && card_keeps(
            planned,
            pos + t,
            card,
            plan.kv_counted(),
            slot_kv(others),
            crate::gpu::active().and_then(|be| be.device_memory()).map(|(f, _)| f),
        );
    if kept_now {
        card_put(others, slot);
    } else {
        drop(slot);
    }
    out.truncate(c * h);
    CARD_TOKENS.fetch_add(c as u64, std::sync::atomic::Ordering::Relaxed);
    if std::env::var_os("OXINFER_GPU_PLAN_DEBUG").is_some() {
        eprintln!(
            "[hybrid prompt of {t} tokens: the host layers on the device, their weights sent to it: {} tokens in {:.0} ms; their KV copies {} MB, {}{}]",
            c,
            t0.elapsed().as_secs_f64() * 1e3,
            card >> 20,
            if kept > 0 {
                "kept from the session's last prompt"
            } else {
                "sent up"
            },
            if kept_now { ", kept" } else { ", freed" }
        );
    }
    (out, c)
}

/// Per KV cache of `g`, the rows of a ring that may stand for its device copy (0: a row per
/// position): for the caches of sliding layers ([`Graph::kv_window`]) whose every reader attends
/// over that window (`Op::Attend`, no draft block; not QSA's), the window and `slack` rows more
/// (the most tokens of a step, so that a step's queries never read a row its own keys
/// overwrote). Nothing with a `slack` of 0.
pub fn kv_rings(g: &Graph, slack: usize) -> Vec<usize> {
    let mut ring: Vec<usize> = (0..g.kv.len())
        .map(|i| if slack == 0 { 0 } else { g.kv_window.get(i).copied().unwrap_or(0) })
        .collect();
    for op in &g.ops {
        match *op {
            Op::Attend { kv, window, block, .. } => {
                if let Some(r) = ring.get_mut(kv)
                    && (block.is_some() || window != Some(*r))
                {
                    *r = 0;
                }
            }
            Op::QsaKey { kv, .. } | Op::QsaSelect { kv, .. } | Op::AttendSel { kv, .. } => {
                if let Some(r) = ring.get_mut(kv) {
                    *r = 0;
                }
            }
            _ => {}
        }
    }
    for r in ring.iter_mut().filter(|r| **r > 0) {
        *r += slack;
    }
    ring
}

/// Up to two runs `(first position, first row, rows)` of a ring of `ring` rows (0: a row per
/// position) that positions `a .. b` take (`b - a` at most `ring`).
pub fn ring_runs(a: usize, b: usize, ring: usize) -> impl Iterator<Item = (usize, usize, usize)> {
    let (first, n1) = match ring {
        0 => (a, b - a),
        r => (a % r, (b - a).min(r - a % r)),
    };
    [(a, first, n1), (a + n1, 0, b - a - n1)].into_iter().filter(|x| x.2 > 0)
}

impl<'a> Graph<'a> {
    pub fn new() -> Self {
        Graph {
            bufs: Vec::new(),
            ops: Vec::new(),
            input: View { buf: 0, off: 0 },
            hidden: View { buf: 0, off: 0 },
            n_hidden: 0,
            n_input: 0,
            head_from: 0,
            logits: None,
            kv: Vec::new(),
            kv_window: Vec::new(),
            rope_halves: Vec::new(),
            input2: None,
            states: Vec::new(),
            params: None,
            capture: None,
            units: Vec::new(),
            gate: None,
            strengths: Vec::new(),
            embed: None,
            embed2: None,
            layout_key: None,
            act_planes: 0,
            card: card_graph(),
        }
    }

    /// The id of strength `s` in [`Graph::strengths`] (added if new).
    pub fn strength_id(&mut self, s: crate::lora::Strength) -> u32 {
        match self.strengths.iter().position(|o| o.same(&s)) {
            Some(i) => i as u32,
            None => {
                self.strengths.push(s);
                (self.strengths.len() - 1) as u32
            }
        }
    }

    /// The device form of `d` and the updates chained after it (None when they have no
    /// components).
    pub fn lora_side(&mut self, d: &'a crate::lora::LoraDelta) -> Option<LoraSide<'a>> {
        let (n_out, n_in) = d.shape();
        let links: Vec<&crate::lora::LoraDelta> = d.links().filter(|l| l.factors().2 > 0 && !l.retired()).collect();
        let mut scale = Vec::new();
        for l in &links {
            let id = self.strength_id(l.strength_handle());
            scale.extend(std::iter::repeat_n(id, l.factors().2));
        }
        let (a, bt): (Cow<'a, [f32]>, Cow<'a, [f32]>) = match links[..] {
            [] => return None,
            [l] => (Cow::Borrowed(l.factors().0), Cow::Borrowed(l.factors().1)),
            _ => (
                Cow::Owned(links.iter().flat_map(|l| l.factors().0).copied().collect()),
                Cow::Owned(links.iter().flat_map(|l| l.factors().1).copied().collect()),
            ),
        };
        Some(LoraSide {
            a,
            bt,
            r: scale.len(),
            scale,
            n_in,
            n_out,
        })
    }

    /// The runtime LoRA updates of the linear op of `l` (input `x`, output `y`, `gate` for
    /// [`LinMode::AddGated`]): [`Op::LoraDown`], to go beside the matvec, and [`Op::LoraUp`],
    /// after it; `Some(None)` without updates, None when the device cannot take them (a rank
    /// above [`LORA_MAX_RANK`]).
    #[allow(clippy::type_complexity)]
    pub fn lora_ops(&mut self, l: &'a crate::model::Lin, x: View, y: View, gate: Option<View>) -> Option<Option<(Op<'a>, Op<'a>)>> {
        let Some(LoraSide {
            a,
            bt,
            scale,
            r,
            n_in,
            n_out,
        }) = l.lora_delta().and_then(|d| self.lora_side(d))
        else {
            return Some(None);
        };
        if r > LORA_MAX_RANK {
            return None;
        }
        let u = self.buf(r * lora_chunks(n_in));
        Some(Some((
            Op::LoraDown { a, x, u, r, n_in },
            Op::LoraUp {
                bt,
                scale,
                u,
                y,
                gate,
                r,
                n_in,
                n_out,
            },
        )))
    }

    /// The runtime LoRA updates of routed experts `ex` ([`Experts::lora`]; `Some(None)` without
    /// any), or None when the device cannot take them (interleaved gate / up rows).
    pub(crate) fn expert_lora(&mut self, ex: &'a crate::moe::Experts, k: usize) -> Option<Option<Box<ExpertLora>>> {
        use crate::moe::GateUp;
        let (ne, mi) = (ex.n_experts(), ex.inter);
        let mut gu: Vec<Vec<(&crate::lora::LoraDelta, usize)>> = Vec::with_capacity(ne);
        let mut dn: Vec<Vec<(&crate::lora::LoraDelta, usize)>> = Vec::with_capacity(ne);
        let chain = |l: &'a crate::model::Lin, row0: usize| -> Vec<(&'a crate::lora::LoraDelta, usize)> {
            l.lora_delta()
                .map(|d| d.links().filter(|l| l.factors().2 > 0 && !l.retired()).map(|l| (l, row0)).collect())
                .unwrap_or_default()
        };
        for (g, d) in ex.gate_up.iter().zip(&ex.down) {
            gu.push(match g {
                GateUp::Fused(l) => chain(l, 0),
                GateUp::Split(a, b) => chain(a, 0).into_iter().chain(chain(b, mi)).collect(),
            });
            dn.push(chain(d, 0));
        }
        let any = |v: &[Vec<(&crate::lora::LoraDelta, usize)>]| v.iter().any(|l| !l.is_empty());
        if !any(&gu) && !any(&dn) {
            return Some(None);
        }
        if ex.interleaved && any(&gu) {
            return None;
        }
        let mut stack = |v: &[Vec<(&crate::lora::LoraDelta, usize)>], n_in: usize, n_out: usize| -> Option<LoraStack> {
            let r = v.iter().map(|l| l.iter().map(|(d, _)| d.factors().2).sum::<usize>()).max()?;
            if r == 0 {
                return None;
            }
            let mut a = vec![0f32; ne * r * n_in];
            let mut bt = vec![0f32; ne * r * n_out];
            let mut scale = vec![0u32; ne * r];
            for (e, links) in v.iter().enumerate() {
                let mut c = 0;
                for &(d, row0) in links {
                    let (da, dbt, dr) = d.factors();
                    let (dn_out, dn_in) = d.shape();
                    if dn_in != n_in || row0 + dn_out > n_out {
                        return None;
                    }
                    let id = self.strength_id(d.strength_handle());
                    for j in 0..dr {
                        let row = e * r + c + j;
                        a[row * n_in..(row + 1) * n_in].copy_from_slice(&da[j * n_in..(j + 1) * n_in]);
                        bt[row * n_out + row0..row * n_out + row0 + dn_out].copy_from_slice(&dbt[j * dn_out..(j + 1) * dn_out]);
                        scale[row] = id;
                    }
                    c += dr;
                }
            }
            Some(LoraStack {
                a,
                bt,
                scale,
                r,
                n_in,
                n_out,
            })
        };
        let gate_up = if any(&gu) {
            let h = gu.iter().flatten().next().map(|(d, _)| d.shape().1)?;
            Some(stack(&gu, h, 2 * mi)?)
        } else {
            None
        };
        let down = if any(&dn) {
            let h = dn.iter().flatten().next().map(|(d, _)| d.shape().0)?;
            Some(stack(&dn, mi, h)?)
        } else {
            None
        };
        let r = gate_up.as_ref().map_or(0, |s| s.r).max(down.as_ref().map_or(0, |s| s.r));
        let raw = self.buf(if gate_up.is_some() { k * 2 * mi } else { 1 });
        let u = self.buf(k * r);
        Some(Some(Box::new(ExpertLora { gate_up, down, raw, u })))
    }
    /// Adds an activation buffer of `n` floats.
    pub fn buf(&mut self, n: usize) -> View {
        self.bufs.push(n);
        View {
            buf: self.bufs.len() - 1,
            off: 0,
        }
    }
}

impl Default for Graph<'_> {
    fn default() -> Self {
        Self::new()
    }
}

/// One step's inputs and outputs. A multi-token plan ([`DecodePlan::tokens`] > 1) runs `t` tokens
/// at positions `pos..pos + t` (each attending to the ones before it), with every per-token input
/// and output below holding `t` rows.
pub struct Step<'s, 'c> {
    /// Tokens already in the caches (the position of the first token).
    pub pos: usize,
    /// Tokens of this step (1 for single-token plans).
    pub t: usize,
    /// For each table of `Graph::rope_halves`, one after the other: per token, cos then sin of
    /// its rotary angles.
    pub rope_cs: &'s [f32],
    /// The input embeddings.
    pub x: &'s [f32],
    /// The second input (`Graph::input2`), if the graph has one.
    pub x2: &'s [f32],
    /// The host KV caches, in the graph's order (each holds exactly `pos` positions).
    pub kv: &'s mut [&'c mut LayerCache],
    /// The recurrent states, in the graph's order: page-aligned allocations (`PageVec`) that
    /// stay put, which the device reads and updates in place.
    pub states: &'s mut [&'c mut [f32]],
    pub hidden: &'s mut [f32],
    /// Computes the head and copies the logits here when set.
    pub logits: Option<&'s mut [f32]>,
    /// [`Graph::params`] values: hot (every step) and cold with its key (copied when the key
    /// differs from the last step's).
    pub params: Option<(&'s [f32], &'s [f32], u64)>,
    /// Receives the [`Graph::capture`] rows (`[t, n]`).
    pub capture: Option<&'s mut [f32]>,
    /// The step's keys and values are scratch (a DSpark draft block): they are not appended to
    /// the host caches, and the next step overwrites them.
    pub scratch: bool,
    /// The recurrent states are exactly as the last step on this slot left them (nothing on the
    /// host wrote them since): a backend holding device copies may skip copying them up.
    pub states_kept: bool,
}

/// One sequence's token of a batched step ([`DecodePlan::step_rows`]): its session's slot, its
/// position, and its inputs as a one-token [`Step`] takes them.
pub struct Row<'s, 'c> {
    pub slot: &'s mut Slot,
    pub pos: usize,
    pub rope_cs: &'s [f32],
    pub x: &'s [f32],
    pub x2: &'s [f32],
    /// The session's host KV caches, holding exactly `pos` positions each.
    pub kv: &'s mut [&'c mut LayerCache],
    /// The session's recurrent states, as [`Step::states`] (each row its own; empty for plans
    /// without recurrent layers).
    pub states: &'s mut [&'c mut [f32]],
    /// As [`Step::states_kept`], for this row's slot.
    pub states_kept: bool,
    /// The plan may leave this row's states on the device and `states` stale: they are
    /// page-locked `PageVec`s taken with `PageVec::device_mut`, whose every other access brings
    /// them down first (a discrete CUDA card: 19 MB a row of Qwen3.5-0.8B stay off the link each
    /// step). Otherwise `states` hold them when the step returns.
    pub states_lazy: bool,
}

/// Greedy decoding chained on the device ([`DecodePlan::greedy`]).
pub struct Greedy<'s, 'c> {
    /// Tokens already in the caches (the position of the first pass).
    pub pos: usize,
    /// The token of the first pass.
    pub first: u32,
    /// Passes at most.
    pub max: usize,
    /// The RoPE rows of a position (as [`Step::rope_cs`] for one token).
    pub rope_cs: &'s dyn Fn(usize) -> Vec<f32>,
    /// The host KV caches (as [`Step::kv`]): the kept passes' keys and values are appended.
    pub kv: &'s mut [&'c mut LayerCache],
    /// The recurrent states (as [`Step::states`]): left as the kept passes leave them.
    pub states: &'s mut [&'c mut [f32]],
    /// As [`Step::states_kept`].
    pub states_kept: bool,
    /// Gets each kept pass's argmax in order and says what to do next.
    pub on: &'s mut dyn FnMut(u32) -> crate::generate::Chain,
}

/// A compiled graph.
pub trait DecodePlan: Send + Sync {
    /// Runs one step. Returns false (with the host caches unchanged) when the device failed.
    fn step(&self, slot: &mut Slot, s: Step) -> bool;
    /// Most tokens of a step.
    fn tokens(&self) -> usize {
        1
    }
    /// The device bytes of the plan's own buffers (its activations: what a plan of the same
    /// graph needs again beside its weights, which plans share) and, of them, the keys and values
    /// a step brings down (what a split between host and device counts for its plans); None
    /// where the backend does not say.
    fn device_bytes(&self) -> Option<(usize, usize)> {
        None
    }
    /// Workspace included in [`Self::device_bytes`] once per plan, independent
    /// of the token count (e.g. lossless decompression of a matrix pair).
    fn fixed_workspace(&self) -> usize {
        0
    }
    /// The device bytes a plan of a [`Graph::card`] graph keeps for the weights it sends to the
    /// card (its two slots; 0 for other plans), beside [`Self::device_bytes`].
    fn card_bytes(&self) -> usize {
        0
    }
    /// The activation arena this plan lends a split's card plan (`card_pair`), as the
    /// backend's handle; None for a plan that lends none.
    fn arena_share(&self) -> Option<std::sync::Arc<dyn std::any::Any + Send + Sync>> {
        None
    }
    /// The bytes of a session's device copies of the KV caches that this plan makes for the
    /// positions a split counted for them at once (`split_kv_least`); 0 for a plan that makes
    /// them as the host caches grow.
    fn kv_counted(&self) -> u64 {
        0
    }
    /// The bytes of the device copies of the KV caches that the sessions of this plan's model
    /// hold now (all of that model's plans' sessions, not another model's); None where the
    /// backend does not say (`kv_copies_held_by`).
    fn kv_copies_held(&self) -> Option<u64> {
        None
    }
    /// Multi-token plans: runs the recurrent-state ops (Gated DeltaNet conv and rule) of the last
    /// step again over its first `keep` tokens, from `states` the caller put back as they were
    /// before that step (the inputs those ops read are kept in per-layer buffers), so a rewind
    /// inside the step leaves exactly the states one-token steps would have. False if the plan
    /// cannot.
    fn replay_recurrent(&self, _slot: &mut Slot, _states: &mut [&mut [f32]], _keep: usize) -> bool {
        false
    }
    /// Multi-token plans: every successful step keeps the recurrent states from before it on
    /// the device, and [`Self::replay_recurrent`] starts from those (the values of its `states`
    /// are not read, only written), so the caller need not keep a host copy for a rewind.
    fn snapshots_states(&self) -> bool {
        false
    }
    /// Greedy decoding with the passes chained on the device (one-token plans of graphs with
    /// [`Graph::embed`]): pass k runs the token chosen by pass k - 1 (the first index of the
    /// largest logit, as `crate::sampler::argmax`; `first` for pass 0), its input row looked up on
    /// the device, so that pass k + 1 is queued before the host has read pass k's token. `on`
    /// gets each kept pass's token ([`crate::generate::Chain`]); a pass queued past a stop is
    /// undone (its keys and values are not appended, the recurrent states are those before it).
    /// The passes kept, or None (nothing run, nothing changed) when the plan cannot.
    fn greedy(&self, _slot: &mut Slot, _g: Greedy) -> Option<usize> {
        None
    }
    /// [`DecodePlan::greedy`] on a plan of a graph with captured values ([`Graph::capture`]):
    /// each kept pass's values (as a one-token [`Step::capture`] gives them, `n` floats a pass)
    /// appended to `capture` in order. None (nothing run) when the plan cannot.
    fn greedy_capture(&self, _slot: &mut Slot, _g: Greedy, _capture: &mut Vec<f32>) -> Option<usize> {
        None
    }
    /// [`DecodePlan::greedy`] whose passes choose their tokens as `samp` does
    /// ([`crate::sampler::DeviceSampling::pick`] of the penalized logits, the tokens
    /// `crate::sampler::Sampler::sample` gives), pass k from the uniform `draw(k)` (asked for in
    /// order as passes are queued). `on` gets each kept pass's token. None (nothing run) when
    /// the plan cannot.
    fn sampled(
        &self,
        _slot: &mut Slot,
        _g: Greedy,
        _samp: &crate::sampler::DeviceSampling,
        _draw: &mut dyn FnMut(usize) -> f32,
    ) -> Option<usize> {
        None
    }
    /// Multi-token plans: one token of each of several independent sequences (`rows`, each with
    /// its own slot, caches and position) in one step, the weights read once for all: their
    /// final hidden states (`[rows, hidden]`) and, with `logits`, their logits. Each row gets
    /// what a one-token step of its sequence would give where the plan's multi-token kernels
    /// are exact (not on fast-verification plans). False (nothing changed) when the plan cannot
    /// (interventions, streamed weights, more rows than its tokens).
    fn step_rows(&self, _rows: &mut [Row], _hidden: &mut [f32], _logits: Option<&mut [f32]>) -> bool {
        false
    }
    /// Whether the plan runs a one-token step with the new recurrent states written beside
    /// the old ones ([`Self::step_aside`]): a one-token plan of a graph with recurrent states,
    /// on a device that can write directly to host memory (Metal, staged Vulkan).
    fn steps_aside(&self) -> bool {
        false
    }
    /// [`Self::step`] of one token that reads the recurrent states from `s.states` and writes
    /// the new ones to `spare` (buffers as `s.states`, [`SpareStates`]), so that a step the
    /// device fails part of the way leaves the states it read as they were: it then runs
    /// again, once, and is the step that did not fail, bit for bit. True: `spare` holds the
    /// new states and the caller exchanges the two sets (no copy: a step costs what it cost).
    /// False: the step did not run (`s.states` and the host caches are as before; a plan
    /// that failed twice ends the request, [`crate::gpu::pass_lost`]). Only where
    /// [`Self::steps_aside`].
    fn step_aside(&self, _slot: &mut Slot, _s: Step, _spare: &mut [&mut [f32]]) -> bool {
        false
    }
    /// Like [`Self::step_aside`], with access to the owning buffers. A
    /// backend may replace the spare allocations with host-visible device
    /// buffers and transfer directly to them. Swap them only after success.
    fn step_with_spare(&self, slot: &mut Slot, s: Step, spare: &mut SpareStates) -> bool {
        let sizes: Vec<usize> = s.states.iter().map(|s| s.len()).collect();
        self.step_aside(slot, s, &mut spare.slices(&sizes))
    }
    /// [`Self::step_rows`] with each row's new recurrent states written to its `spares` entry
    /// (as [`Self::step_aside`]; the caller exchanges each row's sets after a step that
    /// returned true). A step the device fails runs again, once; failing again it returns
    /// false with every row as it was, and the caller steps each row alone. Only where
    /// [`Self::steps_aside`] of the one-token plan.
    fn step_rows_aside(
        &self,
        _rows: &mut [Row],
        _spares: &mut [Vec<&mut [f32]>],
        _hidden: &mut [f32],
        _logits: Option<&mut [f32]>,
    ) -> bool {
        false
    }
    /// [`Self::step_rows`] of a graph with captured values ([`Graph::capture`]), which come back
    /// too: `[rows, n]` in `capture`, each row's as a one-token step's [`Step::capture`] (Qwen4's
    /// residual streams, which its MTP head reads). False (nothing changed) when the plan cannot.
    fn step_rows_capture(&self, _rows: &mut [Row], _hidden: &mut [f32], _logits: Option<&mut [f32]>, _capture: &mut [f32]) -> bool {
        false
    }
}

/// Whether a pass on a device whose command buffers can fail part of the way (Metal) keeps
/// the recurrent states from before it, to run again: one-token steps and rows write the new
/// states beside the old ones ([`DecodePlan::step_aside`]) and a prompt pass copies them
/// before each chunk. `OXINFER_METAL_STATES_ASIDE=0`: in place and without the copy, as
/// before (a failed step then ends the request).
pub fn states_aside() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OXINFER_METAL_STATES_ASIDE").map_or(true, |v| v != "0"))
}

/// A session's second set of buffers for its recurrent states ([`DecodePlan::step_aside`]):
/// a step writes the new states there and the session exchanges the two sets, so the states a
/// failed step read are still whole. Made at the first such step (as much memory again as the
/// states: 19 MB a session for Qwen3.5-0.8B, 149 MB for Qwen3.8-27B); a session's copy starts
/// without them.
#[derive(Default)]
pub struct SpareStates(pub(crate) Vec<crate::quant::PageVec<f32>>);

impl Clone for SpareStates {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl SpareStates {
    /// The buffers, one per state of `sizes` (made, or made again when the sizes changed).
    pub fn slices(&mut self, sizes: &[usize]) -> Vec<&mut [f32]> {
        if self.0.len() != sizes.len() || self.0.iter().zip(sizes).any(|(b, &n)| b.len() != n) {
            self.0 = sizes.iter().map(|&n| crate::quant::PageVec::zeroed(n)).collect();
        }
        self.0.iter_mut().map(|b| &mut b[..]).collect()
    }
    /// Bytes of host memory the buffers hold.
    pub fn bytes(&self) -> usize {
        self.0.iter().map(|b| b.len() * 4).sum()
    }
    /// Exchanges buffer `i` with the session's state `with` (after a step that wrote it).
    pub fn swap(&mut self, i: usize, with: &mut crate::quant::PageVec<f32>) {
        std::mem::swap(&mut self.0[i], with);
    }
}

/// Per-session device state of a plan (the KV cache copies). Cloning a session starts its copy
/// empty (it is filled again from the host caches on the next step).
#[derive(Default)]
pub struct Slot(pub Option<Box<dyn Any + Send + Sync>>);

impl Slot {
    /// Bytes of device memory it holds (the KV cache copies; 0 for backends that do not tell).
    pub fn bytes(&self) -> usize {
        let Some(_s) = &self.0 else { return 0 };
        #[cfg(all(feature = "gpu", target_pointer_width = "64", not(target_arch = "wasm32")))]
        if let Some(s) = _s.downcast_ref::<crate::vulkan::decode::Session>() {
            return s.bytes();
        }
        #[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64"))]
        if let Some(n) = crate::metal::decode::slot_bytes(&**_s) {
            return n;
        }
        0
    }
}

impl Slot {
    /// Whether the session's last pass on the device failed once the device had started on it
    /// (Metal: a command buffer in error), and forgets it. The recurrent states the device
    /// updates in place may then hold a part of that pass; the KV caches are as before it.
    /// False where a failed pass leaves nothing behind, and after a pass the plan refused
    /// before it started.
    pub fn take_failed(&mut self) -> bool {
        #[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64"))]
        if let Some(s) = &mut self.0 {
            return crate::metal::decode::slot_take_failed(&mut **s);
        }
        #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
        if let Some(s) = &mut self.0 {
            return crate::cuda::lamq::slot_take_failed(&mut **s);
        }
        false
    }

    /// Whether the device copy of the session's KV caches must be made, or made anew, larger,
    /// to hold `pos` positions (CUDA, where the copy is an allocation of its own, of a card's
    /// memory or, on a unified-memory device, of the system's;
    /// false elsewhere and for a session that never ran on the device).
    pub fn kv_grows(&self, _pos: usize) -> bool {
        #[cfg(all(feature = "gpu", target_pointer_width = "64", not(target_arch = "wasm32")))]
        if let Some(s) = self.0.as_ref().and_then(|s| s.downcast_ref::<crate::vulkan::decode::Session>()) {
            return s.grows(_pos);
        }
        #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
        if let Some(s) = &self.0 {
            return crate::cuda::slot_kv_grows(&**s, _pos);
        }
        false
    }

    /// Frees the device copy of the session's KV caches (CUDA): the host
    /// holds them, and the session's next step copies them to the device again. The bytes
    /// freed (0: it held none, or the device keeps none of its own).
    pub fn release_kv(&mut self) -> usize {
        #[cfg(all(feature = "gpu", target_pointer_width = "64", not(target_arch = "wasm32")))]
        if self.0.as_ref().is_some_and(|s| s.is::<crate::vulkan::decode::Session>()) {
            let bytes = self.bytes();
            self.0 = None;
            return bytes;
        }
        #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
        if let Some(s) = &mut self.0 {
            return crate::cuda::slot_release_kv(&mut **s);
        }
        0
    }
}

thread_local! {
    /// The slots given to [`beside`] on this thread, innermost last.
    static BESIDE: std::cell::RefCell<Vec<*mut Slot>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Runs `pass`, a pass of this thread's request on one of its slots, with `others` the other
/// slots the request holds device copies in (a speculative decoder's: the target's session
/// and its draft's). A pass that must wait for room in the device's memory then lets go of
/// those copies too ([`release_beside`]), so that a request that waits holds none: requests
/// that each kept one copy while waiting for the other would otherwise wait for each other,
/// until one of them went on on the CPU.
pub fn beside<R>(others: &mut [&mut Slot], pass: impl FnOnce() -> R) -> R {
    struct Back(usize);
    impl Drop for Back {
        fn drop(&mut self) {
            BESIDE.with(|b| b.borrow_mut().truncate(self.0));
        }
    }
    let back = Back(BESIDE.with(|b| {
        let mut b = b.borrow_mut();
        let n = b.len();
        b.extend(others.iter_mut().map(|s| std::ptr::from_mut::<Slot>(s)));
        n
    }));
    let r = pass();
    drop(back);
    r
}

/// Frees the device copies of the KV caches in the slots given to [`beside`] on this thread
/// ([`Slot::release_kv`]): the bytes freed.
pub fn release_beside() -> usize {
    BESIDE.with(|b| {
        b.borrow()
            .iter()
            // SAFETY: `beside` holds each slot's exclusive borrow for as long as its pointer
            // is listed, on this thread, and its pass cannot reach the slot: nothing else
            // reads or writes it meanwhile.
            .map(|&p| unsafe { &mut *p }.release_kv())
            .sum()
    })
}

/// [`add_room_hook`].
pub type RoomHook = Box<dyn Fn() -> Option<bool> + Send + Sync>;

static ROOM_HOOKS: std::sync::Mutex<Vec<RoomHook>> = std::sync::Mutex::new(Vec::new());

/// [`IdleHook::idle`]: the idle sessions of one owner, each as the clock of its last use
/// and the owner's name for it.
pub type IdleSessions = Box<dyn Fn() -> Option<Vec<(u64, usize)>> + Send + Sync>;

/// [`add_idle_hook`]: the sessions of one owner that no request runs on.
pub struct IdleHook {
    /// The sessions no request runs on now, each as the clock of its last use (lower is
    /// older; one clock for every owner) and the owner's name for it. None: the owner is
    /// gone (the hook is then forgotten).
    pub idle: IdleSessions,
    /// Frees what the session named holds in the device's own memory ([`Slot::release_kv`];
    /// the host keeps the conversation): true when it held any and no request took it
    /// meanwhile.
    pub free: Box<dyn Fn(usize) -> bool + Send + Sync>,
}

static IDLE_HOOKS: std::sync::Mutex<Vec<std::sync::Arc<IdleHook>>> = std::sync::Mutex::new(Vec::new());

/// Adds what a step short of device memory for a session's KV copy asks for room
/// ([`make_room`]): `hook` frees the device copy of an idle session ([`Slot::release_kv`]) and
/// returns `Some(true)`, `Some(false)` when it has none to free, None when what it stood for
/// is gone (it is then forgotten). Asked after the sessions of [`add_idle_hook`].
pub fn add_room_hook(hook: RoomHook) {
    ROOM_HOOKS.lock().unwrap_or_else(|p| p.into_inner()).push(hook);
}

/// Adds the sessions of one owner (an [`crate::engine::EnginePool`]: one model's) to those
/// asked for room on the device ([`make_room`]). The card is every model's: the session
/// that gives its copy is the least recently used idle one of all the owners, whatever
/// model the step that asks belongs to (each pool gave its own in the order the pools were
/// made: a model loaded first lost its sessions' copies first, however lately used).
pub fn add_idle_hook(hook: IdleHook) {
    IDLE_HOOKS.lock().unwrap_or_else(|p| p.into_inner()).push(std::sync::Arc::new(hook));
}

/// What frees an idle model's memory on the device ([`add_model_hook`]).
pub type ModelHook = Box<dyn Fn() -> Option<bool> + Send + Sync>;

static MODEL_HOOKS: std::sync::Mutex<Vec<std::sync::Arc<ModelHook>>> = std::sync::Mutex::new(Vec::new());

/// Adds what is asked last for room on the device ([`make_room`]), after every idle session
/// gave its copy: `hook` unloads an idle model whose weights are on the device and returns
/// `Some(true)`, `Some(false)` when it has none, None when what it stood for is gone. A
/// server's ([`crate::server`]): its idle models held a full card while a request of
/// another one waited 15 s for a plan's room and then decoded on the host.
pub fn add_model_hook(hook: ModelHook) {
    MODEL_HOOKS
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .push(std::sync::Arc::new(hook));
}

/// Asks the hooks of [`add_model_hook`] to unload an idle model: true when one did. Not
/// inside a batched step, which runs other requests' rows and holds the compute lock a
/// model's unload may ask for.
fn free_idle_model() -> bool {
    if crate::batch::in_batch() {
        return false;
    }
    // (Called without the list's lock: an unload frees sessions, whose hooks are lists too.)
    let hooks: Vec<std::sync::Arc<ModelHook>> = MODEL_HOOKS.lock().unwrap_or_else(|p| p.into_inner()).clone();
    let mut gone = Vec::new();
    let mut freed = false;
    for h in &hooks {
        match h() {
            Some(true) => {
                freed = true;
                break;
            }
            Some(false) => {}
            None => gone.push(std::sync::Arc::as_ptr(h)),
        }
    }
    if !gone.is_empty() {
        MODEL_HOOKS
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .retain(|h| !gone.contains(&std::sync::Arc::as_ptr(h)));
    }
    freed
}

/// Asks the hooks ([`add_idle_hook`], then [`add_room_hook`]) to free an idle session's
/// device copy, the least recently used first, and when no session has one left, a server
/// to unload an idle model ([`add_model_hook`]): true when one did.
pub fn make_room() -> bool {
    make_session_room() || free_idle_model()
}

/// [`make_room`]'s first part: an idle session's device copy.
fn make_session_room() -> bool {
    // (The hooks are called without the list's lock: one may lock a session whose request is
    // asking for room itself.)
    let hooks: Vec<std::sync::Arc<IdleHook>> = IDLE_HOOKS.lock().unwrap_or_else(|p| p.into_inner()).clone();
    let mut idle: Vec<(u64, usize, usize)> = Vec::new();
    let mut gone = Vec::new();
    for (h, hook) in hooks.iter().enumerate() {
        match (hook.idle)() {
            Some(v) => idle.extend(v.into_iter().map(|(used, i)| (used, h, i))),
            None => gone.push(std::sync::Arc::as_ptr(hook)),
        }
    }
    if !gone.is_empty() {
        IDLE_HOOKS
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .retain(|h| !gone.contains(&std::sync::Arc::as_ptr(h)));
    }
    idle.sort_unstable();
    if idle.into_iter().any(|(_, h, i)| (hooks[h].free)(i)) {
        return true;
    }
    let mut hooks = ROOM_HOOKS.lock().unwrap_or_else(|p| p.into_inner());
    let mut freed = false;
    hooks.retain(|h| {
        if freed {
            return true;
        }
        match h() {
            Some(f) => {
                freed = f;
                true
            }
            None => false,
        }
    });
    freed
}

impl Clone for Slot {
    fn clone(&self) -> Self {
        Slot(None)
    }
}

/// Compiled plans of a model by key (one per intervention layout; 0 is the plain model), and
/// a lock per key held while its plan builds (different keys build concurrently).
#[derive(Default)]
#[allow(clippy::type_complexity)]
pub struct PlanCache(
    std::sync::Mutex<Vec<(u64, SharedPlan)>>,
    std::sync::Mutex<Vec<(u64, std::sync::Arc<std::sync::Mutex<()>>)>>,
    /// The keys whose plan found no room on the device ([`PlanCache::get`]), when and with
    /// how much memory free.
    std::sync::Mutex<Vec<(u64, Miss)>>,
    /// Whether the model decodes on the host for that just now ([`PlanCache::room`]).
    std::sync::Arc<PlanRoom>,
);

/// Whether the plans of one model have room on the device: what a server tells with the
/// model ([`PlanRoom::note`]). A model's [`PlanCache`], and the plans its drafter builds for
/// itself ([`RoomCell`]), each have one.
#[derive(Debug, Default)]
pub struct PlanRoom {
    /// The MB free when a plan last found no room, plus one (0: every plan had room).
    free: std::sync::atomic::AtomicUsize,
    /// Requests waiting for a plan's room now.
    waiting: std::sync::atomic::AtomicUsize,
    /// A request waited as long as it may and the plan still had no room: the next ones do
    /// not wait, until a plan of the model is built again.
    spent: std::sync::atomic::AtomicBool,
    /// When a plan was last built or found no room (ms since the process's first, plus one;
    /// 0: never): of the states a model keeps, the latest tells where it decodes
    /// ([`room_note`]).
    at: std::sync::atomic::AtomicU64,
}

/// What a server tells of a model whose plans' states are `rooms` (the model's, its
/// drafter's: [`crate::engine::Engine::plan_rooms`]): that its steps run on the host for
/// want of room on the device, as the plan asked for last found ([`PlanRoom::no_room`]; a
/// plan that found none once and was not asked for since does not say where the model
/// decodes now), or that requests wait for that room. None while its plans have room.
pub fn room_note(rooms: &[std::sync::Arc<PlanRoom>]) -> Option<String> {
    use std::sync::atomic::Ordering::Relaxed;
    let last = rooms.iter().filter(|r| r.at.load(Relaxed) != 0).max_by_key(|r| r.at.load(Relaxed));
    if let Some(n) = last.and_then(|r| r.no_room().map(|_| r.note())) {
        return n;
    }
    rooms.iter().find(|r| r.waiting() > 0).and_then(|r| r.note())
}

impl PlanRoom {
    /// While the model's steps run on the host because the device had no memory for a decode
    /// plan when it was last asked: how many MB it had free then. None once it was built.
    pub fn no_room(&self) -> Option<usize> {
        self.free.load(std::sync::atomic::Ordering::Relaxed).checked_sub(1)
    }
    /// How many requests wait for the room of a plan of the model now.
    pub fn waiting(&self) -> usize {
        self.waiting.load(std::sync::atomic::Ordering::Relaxed)
    }
    /// What a server tells with the model: None while its plans have room.
    pub fn note(&self) -> Option<String> {
        if let Some(f) = self.no_room() {
            return Some(format!("host: no room on the device for the decode plan ({f} MB free)"));
        }
        (self.waiting() > 0).then(|| "waiting: no room on the device for the decode plan".to_string())
    }
    fn set(&self, free_mb: Option<usize>) {
        if free_mb.is_none() {
            self.spent.store(false, std::sync::atomic::Ordering::Relaxed);
        }
        self.at
            .store(epoch().elapsed().as_millis() as u64 + 1, std::sync::atomic::Ordering::Relaxed);
        self.free
            .store(free_mb.map_or(0, |f| f.saturating_add(1)), std::sync::atomic::Ordering::Relaxed);
    }
}

thread_local! {
    /// The device memory free, in MB, when an allocation of a plan being built on this thread
    /// failed ([`alloc_failed`]).
    static ALLOC_FAILED: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    /// The most bytes those allocations lacked since [`take_alloc_short`] (0: not told).
    static ALLOC_SHORT: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// The device memory free, in MB, when the last decode plan found none for itself, while no
/// plan has been built since (`usize::MAX`: every plan had room).
static NO_ROOM: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(usize::MAX);
/// The plans that found no room on the device, in this process.
static NO_ROOM_COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A device allocation failed for want of memory, `free_mb` MB being free (a backend, while
/// a plan is built or a weight it reads is sent to the device: [`PlanCache::get`]).
pub(crate) fn alloc_failed(free_mb: usize) {
    ALLOC_FAILED.with(|f| f.set(Some(free_mb)));
}

/// [`alloc_failed`], the allocation lacking `short` bytes (what it asked for and the reserve
/// kept beside it, less what was free): what a split between host and device gives back to
/// the host before it tries again ([`hybrid_shrink`]).
#[cfg_attr(
    not(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32")))),
    allow(dead_code)
)]
pub(crate) fn alloc_failed_short(free_mb: usize, short: u64) {
    alloc_failed(free_mb);
    ALLOC_SHORT.with(|s| s.set(s.get().max(short)));
}

/// Takes what [`alloc_failed`] left on this thread: None when no allocation failed, else the
/// most bytes one lacked as [`alloc_failed_short`] told it (0: not told).
pub(crate) fn take_alloc_short() -> Option<u64> {
    let short = ALLOC_SHORT.with(|s| s.take());
    take_alloc_failed().map(|_| short)
}

/// Whether an allocation of this thread failed for want of memory since its last plan was
/// asked for: a weight that was not sent to the device for that is sent again when asked
/// (`model::Lin::device_weight`), where another failure is the weight's for good.
pub(crate) fn alloc_failed_pending() -> bool {
    ALLOC_FAILED.with(|f| f.get().is_some())
}

/// Takes what [`alloc_failed`] left on this thread.
pub(crate) fn take_alloc_failed() -> Option<usize> {
    ALLOC_FAILED.with(|f| f.take())
}

/// Until when (ms since [`epoch`]; 0: no such time) the weights that found no room on the
/// device are not sent again ([`upload_held`]).
static UPLOADS_HELD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The MB free when they began to be held.
static UPLOADS_HELD_FREE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn epoch() -> std::time::Instant {
    static T: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    *T.get_or_init(std::time::Instant::now)
}

/// A weight found no room on the device (`free_mb` MB free): the others are not sent for
/// [`PlanCache::RETRY`], unless room is made meanwhile ([`make_room`]). A weight is asked for
/// by every matmul that would run on the device, and sending one prepares it on the host
/// first, which a full card must not cost at every call.
pub(crate) fn hold_uploads(free_mb: usize) {
    alloc_failed(free_mb);
    UPLOADS_HELD_FREE.store(free_mb, std::sync::atomic::Ordering::Relaxed);
    let until = (epoch().elapsed() + PlanCache::RETRY).as_millis() as u64;
    UPLOADS_HELD.store(until.max(1), std::sync::atomic::Ordering::Relaxed);
}

/// MB by which the device's free memory must grow before a plan, or a weight, that found no
/// room there is tried again ([`PlanCache::RETRY`] after it at the soonest; a backend that does
/// not tell its free memory, a unified-memory GPU's, tries again then). A model larger than
/// the card built its plan every 2 s and before every prompt pass, each time sending
/// gigabytes of weights to the device to free them again (Qwen3-30B-A3B on a 16 GB card:
/// 13 GB, 0.8 s).
pub const ROOM_GROWTH_MB: usize = 512;

/// The device's free memory now, MB; None where the backend does not say.
fn free_mb_now() -> Option<usize> {
    crate::gpu::active()?.device_memory().map(|(f, _)| (f >> 20) as usize)
}

/// A build that found no room on the device: when, and the device's free MB right after.
#[derive(Clone, Copy, Debug)]
struct Miss {
    at: std::time::Instant,
    free: Option<usize>,
}

impl Miss {
    fn now() -> Self {
        Miss {
            at: std::time::Instant::now(),
            free: free_mb_now(),
        }
    }

    /// Whether the build is due again: [`PlanCache::RETRY`] since, and [`ROOM_GROWTH_MB`] more
    /// free on the device (where it says). A look that found too little waits
    /// [`PlanCache::RETRY`] again before the next (the device is asked that often at most).
    fn due(&mut self) -> bool {
        if self.at.elapsed() < PlanCache::RETRY {
            return false;
        }
        match (self.free, free_mb_now()) {
            (Some(f0), Some(f)) if f < f0.saturating_add(ROOM_GROWTH_MB) => {
                self.at = std::time::Instant::now();
                false
            }
            _ => true,
        }
    }
}

/// Weights are sent to the device again at once ([`hold_uploads`] undone): a caller that
/// asks for less of the device after a build found no room (`crate::qwen`'s hybrid plans).
pub(crate) fn release_uploads() {
    UPLOADS_HELD.store(0, std::sync::atomic::Ordering::Relaxed);
}

/// Whether weights are not sent to the device just now ([`hold_uploads`]); told as an
/// allocation that failed, which it stands for. Past the hold, they are held again while
/// the device has no more memory free than when the weight found none ([`ROOM_GROWTH_MB`]):
/// a model larger than the card tried a weight every [`PlanCache::RETRY`], each prepared on
/// the host and refused again.
pub(crate) fn upload_held() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let until = UPLOADS_HELD.load(Relaxed);
    if until == 0 {
        return false;
    }
    let now = epoch().elapsed().as_millis() as u64;
    let mut held = now < until;
    if !held && free_mb_now().is_some_and(|f| f < UPLOADS_HELD_FREE.load(Relaxed).saturating_add(ROOM_GROWTH_MB)) {
        let again = (now + PlanCache::RETRY.as_millis() as u64).max(1);
        // (Unless room was made meanwhile: `make_room` cleared the hold.)
        held = UPLOADS_HELD.compare_exchange(until, again, Relaxed, Relaxed).is_ok();
    }
    if held {
        alloc_failed(UPLOADS_HELD_FREE.load(std::sync::atomic::Ordering::Relaxed));
    }
    held
}

/// While the decode plans of this process decode on the host because the device had no
/// memory for a plan when it was last asked: how many MB it had free then. None once a plan
/// was built again. A server reports it with its models ([`no_room_note`]).
pub fn plan_no_room() -> Option<usize> {
    use std::sync::atomic::Ordering::Relaxed;
    Some(NO_ROOM.load(Relaxed)).filter(|&f| f != usize::MAX)
}

/// How many times a decode plan found no room on the device, in this process: each time, the
/// steps it was for ran on the host.
pub fn plan_no_room_count() -> u64 {
    NO_ROOM_COUNT.load(std::sync::atomic::Ordering::Relaxed)
}

/// What [`plan_no_room`] is told as.
pub fn no_room_note() -> Option<String> {
    plan_no_room().map(|f| format!("host: no room on the device for the decode plan ({f} MB free)"))
}

/// `OXINFER_REQUIRE_PLAN_ROOM=SECONDS` (the tests that compare a device's replies set it,
/// `tests/isolate`): a plan that finds no room waits that long for it, then panics, instead
/// of leaving its steps to the host, whose replies are other bits.
fn require_room() -> Option<std::time::Duration> {
    static S: std::sync::OnceLock<Option<f64>> = std::sync::OnceLock::new();
    (*S.get_or_init(|| std::env::var("OXINFER_REQUIRE_PLAN_ROOM").ok()?.parse().ok())).map(std::time::Duration::from_secs_f64)
}

/// [`set_plan_room_wait`], in ms.
static ROOM_WAIT_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// How long a request waits for a plan's room while no other request of the process runs
/// ([`set_plan_room_wait`]).
pub const ROOM_WAIT_ALONE: std::time::Duration = std::time::Duration::from_secs(15);
/// Requests that waited for a plan's room, and those of them whose wait ended without it.
static ROOM_WAITS: [std::sync::atomic::AtomicU64; 2] = [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// How long a request waits for the room of a decode plan (or of the weights it reads) that
/// the device has none for, before its steps run on the host: a server sets it
/// (`--plan-room-wait`, 120 s by default); zero, the library's default, is no wait. While
/// other requests of the process run, of any model, the room is theirs as a rule (their
/// sessions' device copies) and comes back when they end: a request that waits then decodes
/// on the device, where one that went on decoded on the host, several times slower and in
/// other bits, until a later request found the room. With no other request running the
/// room is another process's, or an idle model's weights, and nothing here gives it back:
/// the wait is then [`ROOM_WAIT_ALONE`] at most (a job that is ending, a model being
/// unloaded). When a wait ends without room, the steps run on the host, that is said
/// ([`PlanRoom::note`], a line on stderr), and no request of the model waits again until
/// one of its plans was built: they are tried every [`PlanCache::RETRY`] meanwhile, as
/// without a wait.
pub fn set_plan_room_wait(wait: std::time::Duration) {
    ROOM_WAIT_MS.store(wait.as_millis().min(u64::MAX as u128) as u64, std::sync::atomic::Ordering::Relaxed);
}

/// [`set_plan_room_wait`]'s.
pub fn plan_room_wait() -> std::time::Duration {
    std::time::Duration::from_millis(ROOM_WAIT_MS.load(std::sync::atomic::Ordering::Relaxed))
}

/// How many requests waited for the room of a decode plan in this process, and how many of
/// those waits ended without it (their steps ran on the host).
pub fn plan_room_waits() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (ROOM_WAITS[0].load(Relaxed), ROOM_WAITS[1].load(Relaxed))
}

/// What building a plan came to ([`try_build`]).
enum Built<T> {
    Plan(T),
    /// The model cannot use one, whatever the device's memory.
    Never,
    /// No memory for it, this many MB being free, after the idle sessions gave theirs.
    NoRoom(usize),
}

/// Builds a decode plan with `build` (its graph over the model's device weights, then the
/// backend's plan) on a device whose memory other sessions, or another process, may hold. A
/// build that fails for want of memory ([`alloc_failed`]) has the idle sessions' device
/// copies freed first ([`make_room`]) and is tried again.
fn try_build<T>(build: &impl Fn() -> Option<T>) -> Built<T> {
    use std::sync::atomic::Ordering::Relaxed;
    loop {
        ALLOC_FAILED.with(|f| f.set(None));
        if let Some(p) = build() {
            return Built::Plan(p);
        }
        let Some(free) = ALLOC_FAILED.with(|f| f.take()) else {
            return Built::Never;
        };
        if make_room() {
            UPLOADS_HELD.store(0, Relaxed);
            continue;
        }
        return Built::NoRoom(free);
    }
}

/// A plan was built: the process's plans have room again.
fn told_room() {
    use std::sync::atomic::Ordering::Relaxed;
    if NO_ROOM.swap(usize::MAX, Relaxed) != usize::MAX {
        eprintln!("[device: room for the decode plan again: decoding on the device]");
    }
}

/// A plan found no room, `free` MB being free: its steps run on the host, which is said.
fn told_no_room(free: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    NO_ROOM_COUNT.fetch_add(1, Relaxed);
    crate::batch::on_host(&format!("no room for the decode plan ({free} MB free)"));
    if NO_ROOM.swap(free, Relaxed) == usize::MAX {
        eprintln!(
            "[device: no room for the decode plan ({free} MB free): decoding on the host until there is (tried again once {ROOM_GROWTH_MB} MB more are free)]"
        );
    }
}

/// Waits, as a request that does not run ([`crate::batch::parked`]: without its model's
/// turn, shown as waiting for room), until the device may have the room a plan found none
/// of: an idle session gave its copy, or the build is due again. False when the wait is
/// over for good: `until` came, or `alone` while no other request of the process runs
/// ([`ROOM_WAIT_ALONE`]), or the request was cancelled.
fn await_plan_room(until: std::time::Instant, alone: std::time::Instant) -> bool {
    let again = std::time::Instant::now() + std::time::Duration::from_millis(500);
    crate::batch::parked(|| {
        loop {
            std::thread::sleep(std::time::Duration::from_millis(50));
            let now = std::time::Instant::now();
            if crate::batch::cancelled() || now >= until || (now >= alone && !crate::batch::others_running_anywhere()) {
                return false;
            }
            if make_room() || std::time::Instant::now() >= again {
                return true;
            }
        }
    })
}

/// Builds a plan under `lock` (one build at a time), unless `have` says it is there (or was
/// found impossible, or without room a moment ago), and gives `keep` what the build came
/// to. A build without room waits for it first, out of the lock and of the model's turn, up
/// to [`plan_room_wait`] (a server's; [`set_plan_room_wait`], which see) and is tried again every half
/// second; `room` counts the request among those waiting meanwhile. Then, or without a
/// wait, the steps run on the host and that is said: one line on stderr when it begins and
/// one when a plan is built again, [`plan_no_room`] meanwhile. (It was silent, and for the
/// engine's life: a reply's bits and speed were the host's whenever another process held
/// the card as the model's first step came.)
fn build_waiting<T, R>(
    lock: &std::sync::Mutex<()>,
    room: &PlanRoom,
    have: impl Fn() -> Option<R>,
    build: impl Fn() -> Option<T>,
    keep: impl FnOnce(Built<T>) -> R,
) -> R {
    use std::sync::atomic::Ordering::Relaxed;
    let t0 = std::time::Instant::now();
    // (Counted among the model's waiting requests for as long as this one waits.)
    struct Waits<'a>(&'a PlanRoom, bool);
    impl Drop for Waits<'_> {
        fn drop(&mut self) {
            if self.1 {
                self.0.waiting.fetch_sub(1, Relaxed);
            }
        }
    }
    let mut waits = Waits(room, false);
    loop {
        if let Some(r) = have() {
            return r;
        }
        let building = lock.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(r) = have() {
            return r;
        }
        let free = match try_build(&build) {
            Built::NoRoom(free) => free,
            b => {
                if matches!(b, Built::Plan(_)) {
                    told_room();
                }
                return keep(b);
            }
        };
        if let Some(wait) = require_room() {
            if t0.elapsed() < wait {
                drop(building);
                std::thread::sleep(std::time::Duration::from_millis(200));
                UPLOADS_HELD.store(0, Relaxed);
                continue;
            }
            panic!("no room on the device for the decode plan ({free} MB free)");
        }
        // A batched step runs other requests' rows and cannot wait; nor does a request wait
        // again once one waited in vain (another process's card: nothing here frees it).
        let wait = plan_room_wait();
        if t0.elapsed() < wait && !room.spent.load(Relaxed) && !crate::batch::in_batch() && !crate::batch::cancelled() {
            drop(building);
            if !waits.1 {
                waits.1 = true;
                room.waiting.fetch_add(1, Relaxed);
                if ROOM_WAITS[0].fetch_add(1, Relaxed) == 0 || trace_room() {
                    eprintln!(
                        "[device: no room for the decode plan ({free} MB free): the request waits for it, up to {:.0} s]",
                        wait.as_secs_f64()
                    );
                }
            }
            if await_plan_room(t0 + wait, t0 + wait.min(ROOM_WAIT_ALONE)) {
                UPLOADS_HELD.store(0, Relaxed);
                continue;
            }
            // (The lock again, and the build once more: the room may have come just now.)
            UPLOADS_HELD.store(0, Relaxed);
            let _building = lock.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(r) = have() {
                return r;
            }
            let b = try_build(&build);
            match &b {
                Built::Plan(_) => told_room(),
                Built::Never => {}
                Built::NoRoom(free) => {
                    if !crate::batch::cancelled() {
                        room.spent.store(true, Relaxed);
                    }
                    ROOM_WAITS[1].fetch_add(1, Relaxed);
                    told_no_room(*free);
                }
            }
            return keep(b);
        }
        told_no_room(free);
        return keep(Built::NoRoom(free));
    }
}

/// `OXINFER_GPU_PLAN_DEBUG`: every wait for a plan's room is said, not the first one only.
fn trace_room() -> bool {
    static T: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *T.get_or_init(|| std::env::var_os("OXINFER_GPU_PLAN_DEBUG").is_some())
}

/// What a model builds once for itself on the device (a drafter's plans, the engine of a
/// model that runs whole passes there) and keeps for its life: built by [`RoomCell::get`]
/// the first time it is asked. A build that finds no memory on the device is not kept as
/// impossible: it is tried again [`PlanCache::RETRY`] later, after the idle sessions gave
/// their copies and, on a server, after the request waited for the room
/// ([`set_plan_room_wait`]), as a [`PlanCache`]'s plans are.
pub struct RoomCell<T> {
    cell: std::sync::OnceLock<Option<T>>,
    lock: std::sync::Mutex<()>,
    /// When the last build found no room, and with how much free.
    miss: std::sync::Mutex<Option<Miss>>,
    room: std::sync::Arc<PlanRoom>,
}

impl<T> Default for RoomCell<T> {
    fn default() -> Self {
        Self {
            cell: Default::default(),
            lock: Default::default(),
            miss: Default::default(),
            room: Default::default(),
        }
    }
}

impl<T> RoomCell<T> {
    /// What was built (`Some(None)`: the model cannot use one), None before that and while
    /// the device has no room for it.
    pub fn peek(&self) -> Option<Option<&T>> {
        self.cell.get().map(Option::as_ref)
    }

    /// Whether [`Self::get`] would build now: nothing is kept, and the last build without
    /// room, if any, is [`PlanCache::RETRY`] ago with [`ROOM_GROWTH_MB`] more free since.
    pub fn due(&self) -> bool {
        self.cell.get().is_none() && self.miss.lock().unwrap_or_else(|p| p.into_inner()).as_mut().is_none_or(Miss::due)
    }

    /// Whether the model runs on the host for want of room just now ([`PlanRoom`]).
    pub fn room(&self) -> std::sync::Arc<PlanRoom> {
        self.room.clone()
    }

    /// Keeps `value` as what was built, unless something is kept already.
    pub fn set(&self, value: Option<T>) {
        let _ = self.cell.set(value);
    }

    /// Takes what was built out (the cell is as new).
    pub fn take(&mut self) -> Option<T> {
        *self.miss.get_mut().unwrap_or_else(|p| p.into_inner()) = None;
        self.room.free.store(0, std::sync::atomic::Ordering::Relaxed);
        std::mem::take(&mut self.cell).into_inner().flatten()
    }

    /// What `build` made, the first time; None when the model cannot use it, and while the
    /// device has no room for it (see the type).
    pub fn get(&self, build: impl Fn() -> Option<T>) -> Option<&T> {
        if let Some(v) = self.cell.get() {
            return v.as_ref();
        }
        let have = || {
            if self.cell.get().is_some() {
                return Some(());
            }
            let mut m = self.miss.lock().unwrap_or_else(|p| p.into_inner());
            let missed = m.as_mut().is_some_and(|t| !t.due());
            if missed && let Some(free) = self.room.no_room() {
                crate::batch::on_host(&format!("no room for what the model builds on the device ({free} MB free)"));
            }
            missed.then_some(())
        };
        build_waiting(&self.lock, &self.room, have, build, |b| {
            let mut m = self.miss.lock().unwrap_or_else(|p| p.into_inner());
            match b {
                Built::NoRoom(free) => {
                    *m = Some(Miss::now());
                    self.room.set(Some(free));
                }
                b => {
                    *m = None;
                    if matches!(b, Built::Plan(_)) {
                        self.room.set(None);
                    }
                    let _ = self.cell.set(match b {
                        Built::Plan(p) => Some(p),
                        _ => None,
                    });
                }
            }
        });
        self.cell.get().and_then(Option::as_ref)
    }
}

/// A compiled plan shared by the sessions of a model (None: the model cannot use one).
pub type SharedPlan = Option<std::sync::Arc<dyn DecodePlan>>;

impl PlanCache {
    /// Plans kept besides the plain model's (the least recently built go first).
    const KEEP: usize = 4;

    /// Drops the plans (and what is remembered of their builds) whose key `gone` says: plans
    /// of a split between host and device that another split replaced ([`HybridCell`]).
    pub(crate) fn forget(&self, gone: impl Fn(u64) -> bool) {
        self.0.lock().unwrap_or_else(|p| p.into_inner()).retain(|(k, _)| !gone(*k));
        self.2.lock().unwrap_or_else(|p| p.into_inner()).retain(|(k, _)| !gone(*k));
    }

    /// Whether the plan for `key` was built (or found impossible) already.
    pub fn has(&self, key: u64) -> bool {
        self.0.lock().unwrap_or_else(|p| p.into_inner()).iter().any(|(k, _)| *k == key)
    }

    /// Whether the plan for `key` was asked for and cannot be built (not for want of room on
    /// the device, which is tried again): the model's steps are the host's for good.
    pub fn never(&self, key: u64) -> bool {
        let v = self.0.lock().unwrap_or_else(|p| p.into_inner());
        v.iter().any(|(k, p)| *k == key && p.is_none()) && !self.2.lock().unwrap_or_else(|p| p.into_inner()).iter().any(|(k, _)| *k == key)
    }

    /// How long a plan that found no room on the device stays None before it is built again
    /// (at the soonest: once the device also has [`ROOM_GROWTH_MB`] more free).
    pub const RETRY: std::time::Duration = std::time::Duration::from_secs(2);

    /// Whether the model's steps run on the host for want of room on the device just now
    /// (and whether requests wait for that room): what a server tells with the model.
    pub fn room(&self) -> std::sync::Arc<PlanRoom> {
        self.3.clone()
    }

    /// The plan for `key`, built by `make` the first time (a failure is remembered too; one
    /// for want of room on the device for [`Self::RETRY`], after the request waited for the
    /// room where a server has requests wait: [`set_plan_room_wait`]).
    pub fn get(&self, key: u64, make: impl Fn() -> Option<Box<dyn DecodePlan>>) -> Option<std::sync::Arc<dyn DecodePlan>> {
        let built = || -> Option<SharedPlan> {
            let v = self.0.lock().unwrap_or_else(|p| p.into_inner());
            let p = v.iter().find(|(k, _)| *k == key).map(|(_, p)| p.clone())?;
            if p.is_none() {
                // (No room when it was built: again once that is a while ago and the device
                // has more room.)
                let mut m = self.2.lock().unwrap_or_else(|p| p.into_inner());
                if m.iter_mut().any(|(k, t)| *k == key && t.due()) {
                    return None;
                }
            }
            Some(p)
        };
        if let Some(p) = built() {
            // (Not built for want of room a moment ago: this request's steps are the host's
            // too, which is said with it.)
            if p.is_none()
                && let Some(free) = self.3.no_room()
                && self.2.lock().unwrap_or_else(|p| p.into_inner()).iter().any(|(k, _)| *k == key)
            {
                crate::batch::on_host(&format!("no room for the decode plan ({free} MB free)"));
            }
            return p;
        }
        let lock = {
            let mut b = self.1.lock().unwrap_or_else(|p| p.into_inner());
            match b.iter().find(|(k, _)| *k == key) {
                Some((_, l)) => l.clone(),
                None => {
                    let l = std::sync::Arc::new(std::sync::Mutex::new(()));
                    b.push((key, l.clone()));
                    l
                }
            }
        };
        build_waiting(&lock, &self.3, built, make, |b| {
            let (p, miss): (SharedPlan, Option<usize>) = match b {
                Built::Plan(p) => (Some(std::sync::Arc::from(p)), None),
                Built::Never => (None, None),
                Built::NoRoom(free) => (None, Some(free)),
            };
            let mut v = self.0.lock().unwrap_or_else(|p| p.into_inner());
            v.retain(|(k, _)| *k != key);
            {
                let mut m = self.2.lock().unwrap_or_else(|p| p.into_inner());
                m.retain(|(k, _)| *k != key);
                if miss.is_some() {
                    m.push((key, Miss::now()));
                }
                // (The model's state: what the plan asked for last found.)
                match (miss, &p) {
                    (Some(free), _) => self.3.set(Some(free)),
                    (None, Some(_)) => self.3.set(None),
                    (None, None) => {}
                }
            }
            if key != 0 && v.iter().filter(|(k, _)| *k != 0).count() >= Self::KEEP {
                let i = v.iter().position(|(k, _)| *k != 0).unwrap();
                v.remove(i);
            }
            v.push((key, p.clone()));
            p
        })
    }
}

/// What [`hybrid_from`] leaves free on the card besides the device layers' weights and caches
/// where the backend does not say what its plans take ([`DecodePlan::device_bytes`]): 1.5 GiB.
pub(crate) const HYBRID_MARGIN: u64 = 3 << 29;

/// What [`HybridRoom`] leaves free on the card besides the plans' buffers: the backend's
/// reserve (a session's buffers beside its KV copies, CUDA graphs, the allocator's rounding):
/// 512 MiB.
pub(crate) const HYBRID_RESERVE: u64 = 1 << 29;

/// Most tokens of a split's verification plans that [`HybridRoom`] counts (the CPU decode
/// kernels' columns it takes are 8 at most).
const HYBRID_VERIFY_TOKENS: usize = 8;

/// What a split between host and device leaves the card besides its layers' weights and KV
/// copies, measured on the plans of its last layer and the head ([`DecodePlan::device_bytes`]):
/// the prompt plan's buffers at its step's tokens, the one-token plan's and a verification
/// plan's, and [`HYBRID_RESERVE`]. The keys and values a step brings down are buffers of the
/// plan's for every layer it holds: per layer here, counted with the layer's bytes. (It was
/// [`HYBRID_MARGIN`] whatever the model: Gemma 4 31B's prompt plan took 1 GB of it, 0.65 GB of
/// that its 41 device layers' keys and values of a 512-token step.)
#[derive(Clone, Debug)]
pub(crate) struct HybridRoom {
    /// The plans' buffers but the layers' keys and values, and the reserve.
    pub margin: u64,
    /// Token-independent workspaces included in the measured margin.
    pub workspace: u64,
    /// Per layer, its keys and values in the plans' buffers (0 without a cache).
    pub kv_out: Vec<u64>,
    /// The room counts a prompt plan of the host layers whose weights go to the card
    /// ([`Self::with_card`]): the split builds one.
    pub card: bool,
    /// The prompt plan's buffers but its keys and values (what a prompt plan of other layers
    /// of the model takes again: the same activations).
    pub prompt_own: u64,
    /// Per layer, the bytes of its device copy of its keys and values that the split counts
    /// ([`HYBRID_KV_TOKENS`] positions or a ring's rows; empty: not known), for the host
    /// layers' copies a card plan's pass makes ([`Self::card_extra`]).
    pub kv_copy: Vec<u64>,
}

impl HybridRoom {
    /// From the one-token plan (`step`) and the prompt plan (`prompt`) of the model's last layer
    /// and head, `rows[l]` the floats of layer `l`'s key row (and of its value row; 0 for a
    /// layer without a cache). [`HYBRID_MARGIN`] and nothing per layer when the backend does
    /// not say what the plans take.
    pub fn measure(step: Option<&dyn DecodePlan>, prompt: Option<&dyn DecodePlan>, rows: &[usize]) -> Self {
        let fixed = Self {
            margin: HYBRID_MARGIN,
            workspace: 0,
            kv_out: vec![0; rows.len()],
            card: false,
            prompt_own: 0,
            kv_copy: Vec::new(),
        };
        let Some((sa, sk)) = step.and_then(|p| p.device_bytes()) else {
            return fixed;
        };
        let (pa, pk, pt) = match prompt {
            Some(p) => match p.device_bytes() {
                Some((a, k)) => (a, k, p.tokens()),
                None => return fixed,
            },
            None => (0, 0, 0),
        };
        // (Keys and values come down as f32 rows: 8 bytes a float of a layer's rows a token.)
        let tokens = pt + HYBRID_VERIFY_TOKENS;
        let own = |a: usize, k: usize| a.saturating_sub(k) as u64;
        // A verification plan processes several rows per matrix unpack.
        // It needs the same unpack buffer as the one-token plan, once.
        let single = own(sa, sk);
        let fixed = step.map_or(0, |p| p.fixed_workspace() as u64).min(single);
        let verify = fixed + (single - fixed) * HYBRID_VERIFY_TOKENS as u64;
        Self {
            margin: HYBRID_RESERVE + own(pa, pk) + single + verify,
            workspace: 2 * fixed + prompt.map_or(0, |p| p.fixed_workspace() as u64).min(own(pa, pk)),
            kv_out: rows.iter().map(|&r| (8 * r * tokens) as u64).collect(),
            card: false,
            prompt_own: own(pa, pk),
            kv_copy: Vec::new(),
        }
    }

    /// The room with `kv_copy[l]`, the bytes of layer `l`'s device copy of its keys and values
    /// the split counts ([`Self::kv_copy`]).
    pub fn with_copies(self, kv_copy: Vec<u64>) -> Self {
        Self { kv_copy, ..self }
    }

    /// The host layers `..from`'s device copies of their keys and values that a card plan's
    /// pass makes, as the split counts them ([`card_count_kv`]; 0 when off or not known).
    pub fn host_copies(&self, from: usize) -> u64 {
        if !card_count_kv() {
            return 0;
        }
        self.kv_copy[..from.min(self.kv_copy.len())].iter().sum()
    }

    /// What a prompt plan of the host layers `..from` whose weights go to the card at each step
    /// ([`Graph::card`], its two slots `slots` bytes, [`card_slot_bytes`]) takes beside the
    /// split's plans: it shares the arena of the device layers' prompt plan ([`card_pair`]), its
    /// activations being that plan's again, so only what its host layers' keys and values of a
    /// step and its slots take past the device layers' keys and values there; and the host
    /// layers' device copies of their keys and values its pass makes ([`Self::host_copies`]),
    /// beside the device layers' (uncounted, a pass that found no room for them freed the
    /// device layers' copies, which went up again from the host after it).
    pub fn card_extra(&self, from: usize, slots: CardSlots) -> u64 {
        let from = from.min(self.kv_out.len());
        let host: u64 = self.kv_out[..from].iter().sum();
        let dev: u64 = self.kv_out[from..].iter().sum();
        // (The plan of short steps, its experts whole: its slots, and buffers of a few tokens.)
        (host + slots.pieces)
            .max(slots.whole.saturating_sub(self.prompt_own))
            .saturating_sub(dev)
            + self.host_copies(from)
    }

    /// The room with a prompt plan of the host layers `..from` whose weights go to the card
    /// ([`Self::card_extra`]) counted in the margin. Unchanged where the backend does not say
    /// what a prompt plan takes.
    pub fn with_card(self, from: usize, slots: CardSlots) -> Self {
        if self.prompt_own == 0 || slots.pieces == 0 {
            return self;
        }
        let extra = self.card_extra(from, slots);
        Self {
            margin: self.margin + extra,
            card: true,
            ..self
        }
    }

    /// `layer[l]` (a layer's weights and KV copies) and its keys and values in the plans'
    /// buffers.
    pub fn with_layers(&self, layer: &[u64]) -> Vec<u64> {
        layer
            .iter()
            .zip(self.kv_out.iter().chain(std::iter::repeat(&0)))
            .map(|(a, b)| a + b)
            .collect()
    }

    /// What a new split's plans need beside those of a split whose device layers start at
    /// `from` (built beside them: the margin and the keys and values of the layers from there).
    pub fn margin_beside(&self, from: usize) -> u64 {
        self.margin + self.kv_out.get(from..).map_or(0, |k| k.iter().sum())
    }
}

/// The positions whose keys and values [`hybrid_from`] leaves room for on the card, per layer.
pub(crate) const HYBRID_KV_TOKENS: usize = 8192;

/// The rows of a sliding layer's device copy of its keys and values that a split counts
/// ([`HYBRID_KV_TOKENS`] at most): its window and the rows a CUDA ring holds past it (the most
/// tokens of a prompt plan's step: 2048 with routed experts, 1024 without), not the window
/// alone. Counting the window alone, Gemma 4 31B's split (34 sliding layers of 41 on the card)
/// left room for the keys of about 2,000 positions, not 8,192: a 2048-token prompt's copy
/// (1.23 GB) found no room in its last chunk, whose 41 device layers then ran on the CPU.
pub(crate) fn hybrid_window_rows(window: usize, moe: bool) -> usize {
    HYBRID_KV_TOKENS.min(window.max(1) + if moe { 2048 } else { 1024 })
}

/// The most layers a split's room probe builds plans of ([`hybrid_probe_from`]).
pub(crate) const HYBRID_PROBE_LAYERS: usize = 8;

/// The first layer of a split's room probe ([`HybridRoom::measure`] on the plans of the layers
/// from there and the head), `kind[l]` what of layer `l` shapes a plan's buffers (its mixer,
/// its MLP's width, its experts, its heads): the last layer of each kind on, as the device
/// layers of a split are the last ones and a prompt plan's activations are its layers' kinds'
/// at most. The last layer alone left out the others' kinds (Nemotron-H's attention blocks,
/// Qwen3.5's Gated DeltaNet layers, Gemma's sliding layers). [`HYBRID_PROBE_LAYERS`] layers
/// at most, and never layer 0 (whose plans are the whole model's: the embedding's too): a kind
/// only further back is not measured.
pub(crate) fn hybrid_probe_from<K: PartialEq>(kind: &[K]) -> usize {
    let n = kind.len();
    let least = n.saturating_sub(HYBRID_PROBE_LAYERS).max(1);
    let mut from = n.saturating_sub(1);
    let mut seen: Vec<&K> = Vec::new();
    for l in (least..n).rev() {
        if !seen.contains(&&kind[l]) {
            seen.push(&kind[l]);
            from = l;
        }
    }
    from
}

/// The step and prompt plans of a model's whole graph that [`hybrid_split`] builds to measure
/// them (either None where it could not be built).
pub(crate) type WholePlans = (Option<Box<dyn DecodePlan>>, Option<Box<dyn DecodePlan>>);

/// Which card to size a split for. A model that fits an empty card
/// normally waits for room for its whole plans. On a shared card, `free`
/// can use a split immediately, growing it as other users release memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HybridPolicy {
    Auto,
    Free,
    Layers(usize),
}

impl HybridPolicy {
    pub fn read() -> Self {
        Self::parse(&std::env::var("OXINFER_GPU_SPLIT").unwrap_or_default())
    }

    fn parse(value: &str) -> Self {
        if value.eq_ignore_ascii_case("free") {
            Self::Free
        } else {
            value.parse().map_or(Self::Auto, Self::Layers)
        }
    }

    pub fn forced(self) -> Option<usize> {
        match self {
            Self::Layers(n) => Some(n),
            _ => None,
        }
    }

    /// A streamed model already has a bounded host path for any prefix.
    /// Credit the copies the model owns, counted against free memory.
    pub fn capacity(self, free: u64, total: u64, resident: &(Vec<u64>, u64), streamed: bool) -> u64 {
        if streamed || self == Self::Free {
            let held = resident.0.iter().sum::<u64>() + resident.1;
            total.min(free.saturating_add(held))
        } else {
            total
        }
    }
}

/// A model's first split ([`HybridCell`]): None when its device bytes (`layer[l]`, a layer's
/// weights and KV copies; `head`) fit an empty card of `total` bytes with what its plans take
/// (no split); else the first of its device layers on a card with `free` bytes free, and that
/// room. `probe` measures the room ([`HybridRoom::measure`] on the plans of the last layer),
/// only for a model that does not fit the card with room to spare for any plan's keys and
/// values (`rows[l]`: the floats of layer `l`'s key row) and [`HYBRID_MARGIN`]. `resident`:
/// the bytes of each layer's weights and of the head's that the device holds already
/// ([`hybrid_less`]), which `free` has counted.
///
/// A model that fits by that measure, and fits the free memory now, has its whole plans
/// built (`plans`: the one-token and prompt plans of all of its layers, dropped again) and
/// measured the same way: it keeps them when they found room and fit the card by their own
/// measure, else it is split. The whole model's plans are larger than the last layer's (a
/// buffer of every layer's, the embedding's), and a model that fit by the last layer's
/// measure by a few MB was given whole plans that found no room: the host ran it where a
/// split of most of its layers fit. (A model that fits the card but not its free memory now
/// keeps the whole decision, its plans waiting for room as before: the card's other users
/// may give it back.)
#[allow(clippy::too_many_arguments)]
pub(crate) fn hybrid_split(
    free: u64,
    total: u64,
    layer: &[u64],
    head: u64,
    rows: &[usize],
    resident: &(Vec<u64>, u64),
    probe: impl FnOnce() -> HybridRoom,
    plans: impl FnOnce() -> WholePlans,
) -> Option<(usize, HybridRoom)> {
    let whole = layer.iter().sum::<u64>() + head;
    let most_kv_out: u64 = rows.iter().map(|&r| (8 * r * (PF_MAX_STEP + HYBRID_VERIFY_TOKENS)) as u64).sum();
    if whole + most_kv_out + HYBRID_MARGIN <= total {
        return None;
    }
    // (Weights held back after an earlier failure would fail the probe's plans: the fixed
    // margin then.)
    release_uploads();
    let room = probe();
    let _ = take_alloc_failed();
    let counted = room.with_layers(layer);
    let need = counted.iter().sum::<u64>() + head + room.margin;
    if need <= total {
        let debug = std::env::var_os("OXINFER_GPU_PLAN_DEBUG").is_some();
        if debug {
            eprintln!(
                "[hybrid room: {} MB besides the layers: the model's {} MB and the head's {} fit the card's {} MB ({} free)]",
                room.margin >> 20,
                counted.iter().sum::<u64>() >> 20,
                head >> 20,
                total >> 20,
                free >> 20
            );
        }
        // (Not the free memory now: the card's other users hold it, and the whole plans wait
        // for it as before.)
        let held = resident.0.iter().sum::<u64>() + resident.1;
        if need > free + held {
            return None;
        }
        let t0 = crate::clock::Instant::now();
        match hybrid_whole_room(rows, plans) {
            None => return None,
            Some(Some(w)) => {
                let need = w.with_layers(layer).iter().sum::<u64>() + head + w.margin;
                if debug {
                    eprintln!(
                        "[hybrid room: the whole model's plans take {} MB besides the layers (built in {:.2}s): {} MB of the card's {}: {}]",
                        w.margin >> 20,
                        t0.elapsed().as_secs_f64(),
                        need >> 20,
                        total >> 20,
                        if need <= total { "whole" } else { "split" }
                    );
                }
                if need <= total {
                    return None;
                }
            }
            Some(None) => {
                if debug {
                    eprintln!("[hybrid room: the whole model's plans found no room: split]");
                }
            }
        }
    }
    // (Weights the device holds already need no room: the free memory has them counted.)
    let from = hybrid_from(
        &hybrid_less(&counted, &resident.0),
        counted.len(),
        (free + resident.1).saturating_sub(room.margin + head),
    );
    if std::env::var_os("OXINFER_GPU_PLAN_DEBUG").is_some() {
        if room.workspace != 0 {
            eprintln!(
                "[hybrid room: {} MiB of fixed plan workspaces included in the margin]",
                room.workspace >> 20
            );
        }
        // (What the fixed margin gave, for comparison.)
        let fixed = hybrid_from(layer, layer.len(), free.saturating_sub(HYBRID_MARGIN + head));
        eprintln!(
            "[hybrid room: {} MB besides the layers, {} MB of keys and values in the plans' buffers; layers {from}.. on the device ({fixed}.. with the fixed margin)]",
            room.margin >> 20,
            room.kv_out.iter().sum::<u64>() >> 20
        );
    }
    Some((from, room))
}

/// A split [`hybrid_split`] decided (`from`, `room`) with the host layers' prompt plan whose
/// weights go to the card ([`HybridRoom::with_card`], its slots `slots` bytes) counted too, with
/// `OXINFER_GPU_CARD` on: the first device layer on a card with `free` bytes free (`layer`,
/// `head`, `resident` as [`hybrid_split`] takes them), and that room. The split decided when
/// counting it would leave the device fewer than the fewest layers of a split.
pub(crate) fn hybrid_with_card(
    (from, room): (usize, HybridRoom),
    free: u64,
    layer: &[u64],
    head: u64,
    resident: &(Vec<u64>, u64),
    slots: CardSlots,
) -> (usize, HybridRoom) {
    if !card_on() || room.prompt_own == 0 || slots.pieces == 0 {
        return (from, room);
    }
    let n = layer.len();
    // (The first device layer from `from` on whose layers fit beside the plans and what the card
    // plan takes past the arena it shares, which grows as layers go to the host.)
    let counted = hybrid_less(&room.with_layers(layer), &resident.0);
    let budget = free + resident.1;
    let mut at = from;
    let mut with = room.clone().with_card(at, slots);
    while at < n && counted[at..].iter().sum::<u64>() + head + with.margin > budget {
        at += 1;
        with = room.clone().with_card(at, slots);
    }
    let spare = budget.saturating_sub(counted.get(at..).map_or(0, |c| c.iter().sum::<u64>()) + head + with.margin);
    // (A card plan that would leave the device fewer than the fewest layers of a split: none,
    // the split of before.)
    let keep = hybrid_last(n, None).is_some_and(|last| at <= last);
    if std::env::var_os("OXINFER_GPU_PLAN_DEBUG").is_some() {
        eprintln!(
            "[hybrid room: {} MB besides the layers with the host layers' card plan ({} MB of it past the arena it shares: slots {} MB, {} with its experts whole; the host layers' KV copies {} MB): layers {at}.. on the device, {} MB to spare; the device layers' prompt plan's buffers counted {} MB, {} of them its keys and values{}]",
            with.margin >> 20,
            (with.margin - room.margin) >> 20,
            slots.pieces >> 20,
            slots.whole >> 20,
            room.host_copies(at) >> 20,
            spare >> 20,
            (room.prompt_own + with.card_extra(at, slots) - room.host_copies(at)
                + room.kv_out.get(at..).map_or(0, |k| k.iter().sum::<u64>()))
                >> 20,
            room.kv_out.get(at..).map_or(0, |k| k.iter().sum::<u64>()) >> 20,
            if keep { "" } else { ", too few: no card plan" }
        );
    }
    if keep { (at, with) } else { (from, room) }
}

/// The room the whole model's plans take ([`HybridRoom::measure`] on the plans `whole` builds,
/// dropped then): None when it builds no one-token plan for other reasons than room (no
/// plans whatever the card: nothing to measure), `Some(None)` when an allocation found no
/// room, else that room.
fn hybrid_whole_room(rows: &[usize], whole: impl FnOnce() -> WholePlans) -> Option<Option<HybridRoom>> {
    release_uploads();
    let _ = take_alloc_short();
    let (step, prompt) = whole();
    let short = take_alloc_short();
    let room = step.as_ref().map(|s| HybridRoom::measure(Some(&**s), prompt.as_deref(), rows));
    drop((step, prompt));
    release_uploads();
    match (room, short) {
        (_, Some(_)) => Some(None),
        (None, None) => None,
        (Some(r), None) => Some(Some(r)),
    }
}

/// The most tokens of a prompt plan's step on any backend (CUDA's `PF_TOKENS_MOE`), for
/// [`hybrid_split`]'s bound.
const PF_MAX_STEP: usize = 2048;

/// How often at most a model split between host and device looks whether the card now has
/// room for more of its layers ([`HybridCell::get`]).
pub(crate) const HYBRID_LOOK: std::time::Duration = std::time::Duration::from_secs(10);

/// The first of the layers before `upto` that a card with `room` bytes to spare takes, the
/// last ones first (`layer[i]`: the device bytes of layer `i`, weights and caches): `upto`
/// when it takes none.
pub(crate) fn hybrid_from(layer: &[u64], upto: usize, mut room: u64) -> usize {
    let mut from = upto;
    while from > 0 && layer[from - 1] <= room {
        room -= layer[from - 1];
        from -= 1;
    }
    from
}

/// Whether a split whose device layers start at `from` should take the card's layers from
/// `better` instead: [`HYBRID_LOOK`]'s look found room for clearly more of them (at least
/// one in twelve of the model's `n` layers, two at least), not a layer or two that a
/// passing allocation of another process gives and takes back.
pub(crate) fn hybrid_better(from: usize, better: usize, n: usize) -> bool {
    better < from && from - better >= (n / 12).max(2)
}

/// The fewest of a model's `n` layers that a split between host and device puts on the
/// device (one in sixteen, one at least): fewer cost a crossing of every pass and plans'
/// buffers for little of the model, and the model waits on the host for more room instead
/// ([`HybridCell::get`]).
pub(crate) fn hybrid_min_layers(n: usize) -> usize {
    (n / 16).max(1)
}

/// The first device layer of a split whose plans from `from` lacked `short` bytes
/// ([`alloc_failed_short`]; 0: not told): the layers from `from` on that free at least as
/// much (`layer[l]`: what [`hybrid_split`] counted for layer `l`), one at least, go to the
/// host. A fixed step gave a few layers four times, then no split at all: a model whose
/// estimate was off by more (another process taking memory meanwhile, say) ran on the host
/// for good.
pub(crate) fn hybrid_shrink(layer: &[u64], from: usize, short: u64) -> usize {
    let mut f = from;
    let mut freed = 0u64;
    while f < layer.len() {
        freed += layer[f];
        f += 1;
        if freed >= short {
            break;
        }
    }
    f
}

/// What building a split's plans came to ([`hybrid_build`]'s `build`).
pub(crate) enum Build<P> {
    /// Built.
    Plans(P),
    /// An allocation found no room, lacking these bytes (0: not told).
    Short(u64),
    /// No plans for other reasons.
    Never,
}

/// A model's first split ([`HybridCell`]) or a look at it again while it waits.
pub(crate) enum Split<H> {
    /// Not split: the model's plans are all of its layers (or none).
    Whole,
    /// Split.
    Built(H),
    /// Too large for the card, which has no room for a useful split now: the host runs the
    /// model while it waits, looked at again as [`HybridCell::get`] says.
    NoRoom,
}

/// The last first device layer of a split [`hybrid_build`] takes: of a first split, the
/// device keeping [`hybrid_min_layers`] of the model's `n` at least; of a split that grows
/// from `cur`, one [`hybrid_better`] than it.
pub(crate) fn hybrid_last(n: usize, cur: Option<usize>) -> Option<usize> {
    match cur {
        None => n.checked_sub(hybrid_min_layers(n)),
        Some(from) => from.checked_sub((n / 12).max(2)),
    }
}

/// `layer[l]` (what a split counts for layer `l`) less `resident[l]`, the bytes of its weights
/// the device holds already (the model keeps a weight on the device once sent: the room's
/// probe, an earlier split, a build that failed).
pub(crate) fn hybrid_less(layer: &[u64], resident: &[u64]) -> Vec<u64> {
    layer
        .iter()
        .zip(resident.iter().chain(std::iter::repeat(&0)))
        .map(|(a, r)| a.saturating_sub(*r))
        .collect()
}

/// Frees the device copies of `lins`, the weights of the layers a split between host and
/// device runs on the host ([`hybrid_build`]'s result; all of them while the model waits for
/// room): a build that found no room, a split that grew or the room's probe sent them up, and
/// the model kept them for its life, so that a split that gave layers back to the host still
/// held their weights on the card. The bytes freed.
///
/// Only for those layers, once the split's plans are built (or found no room): no plan reads
/// them (a split's plans are of its device layers; a split that grows keeps the old one's,
/// and the new one has more), and the split's host passes run under
/// [`crate::gpu::cpu_scope`], sending no weight to the device.
pub(crate) fn hybrid_release<'b, 'c: 'b>(lins: impl IntoIterator<Item = &'b crate::model::Lin<'c>>) -> u64 {
    let mut freed = 0u64;
    for l in lins {
        // SAFETY: see above: no reference to the copy, nor a plan built on it, is in use.
        if unsafe { l.release_device() } {
            freed += l.bytes() as u64;
        }
    }
    if freed > 0 && std::env::var_os("OXINFER_GPU_PLAN_DEBUG").is_some() {
        eprintln!("[hybrid: {} MB of the host layers' weights freed on the device]", freed >> 20);
    }
    freed
}

/// The bytes of the device copies of the keys and values of the sessions of `plan`'s model now
/// ([`DecodePlan::kv_copies_held`]): what a split between host and device counts as its own
/// copies' (another model's in the process grow apart). This process's sessions' in all where
/// the backend does not say ([`kv_copies_held`]).
pub(crate) fn kv_copies_held_by(plan: &dyn DecodePlan) -> u64 {
    plan.kv_copies_held().unwrap_or_else(kv_copies_held)
}

/// The bytes of this process's sessions' device copies of their keys and values now (CUDA;
/// 0 elsewhere).
pub(crate) fn kv_copies_held() -> u64 {
    #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
    return crate::cuda::kv_copies_bytes() as u64;
    #[cfg(not(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32")))))]
    0
}

/// What the device copies of the keys and values of a split's device layers still take as
/// their sessions grow, which a split that grows leaves room for besides its new layers:
/// `planned`, what the split counted for those copies ([`HYBRID_KV_TOKENS`] positions a
/// layer), less what sessions' copies hold now (`held`, [`kv_copies_held`]), and a quarter of
/// those at least (the next growth of a copy: a quarter more at least). The free memory a
/// look sees has the copies as they are now: without this, a split looked at while its
/// sessions were short took the room left for their copies for more layers.
pub(crate) fn hybrid_kv_need(planned: u64, held: u64) -> u64 {
    planned.saturating_sub(held).max(held / 4)
}

/// How [`hybrid_build`] looks at the card's free memory again: the first of the layers
/// before `upto` whose counted bytes the free memory holds besides `beside` bytes
/// ([`hybrid_from`]). `resident` gives the device copies of the layers and the
/// head (counted in `beside` when `head`). Only copies before `upto` can be
/// released. A split that grows must keep all the old split's device layers.
pub(crate) struct HybridFit<'a> {
    pub be: &'a dyn crate::gpu::Backend,
    pub upto: usize,
    pub beside: u64,
    pub resident: &'a dyn Fn() -> (Vec<u64>, u64),
    pub release: &'a dyn Fn(usize),
    pub head: bool,
}

impl HybridFit<'_> {
    fn from(&self, layer: &[u64]) -> usize {
        let free = self.be.device_memory().map_or(0, |(f, _)| f);
        let (r, h) = (self.resident)();
        let credit = if self.head { h } else { 0 };
        // Count every eligible copy in the budget. Deducting a copy
        // only from its own layer ignores the room it gives back when
        // the retry moves that layer to the host.
        let held = r.iter().take(self.upto).sum::<u64>();
        hybrid_from(layer, self.upto, (free + credit + held).saturating_sub(self.beside))
    }
}

/// First build of a split. A device step or prompt that runs out of memory
/// needs a smaller split. If only the optional host layers' card plan ran
/// short, try once to make room for it with one more layer on the host.
/// The shared arena can fit while the last upload of constants falls just
/// below the reserve, leaving every long prompt partly on the CPU. Keep a
/// working split for numeric overrides, large shortages and minimum splits.
pub(crate) fn hybrid_initial(
    layer: &[u64],
    from: usize,
    fit: Option<HybridFit>,
    policy: HybridPolicy,
    mut plans: impl FnMut(usize) -> (Option<HybridPlans>, Option<u64>),
) -> Split<(usize, HybridPlans)> {
    let last = hybrid_last(layer.len(), None);
    let mut retry_card = policy.forced().is_none();
    hybrid_build(layer, from, last, fit, |at| match plans(at) {
        (Some((_, None, _)) | None, Some(short)) => Build::Short(short),
        (Some((_, Some(_), None)), Some(short)) if retry_card && last.is_some_and(|l| at < l) && (1..=layer[at]).contains(&short) => {
            retry_card = false;
            Build::Short(short)
        }
        (None, None) => Build::Never,
        (Some(p), _) => Build::Plans(p),
    })
}

/// Builds a split's plans from layer `from` of the model's `layer.len()` (`layer[l]`: what
/// [`hybrid_split`] counted for layer `l`), as long as the first device layer is `last` at
/// most ([`hybrid_last`]). Before the first build the card's free memory is looked at again
/// (`fit`: another process took memory since the decision, say); when a build finds no
/// room, the layers the failing allocation's shortfall stands for go to the host
/// ([`hybrid_shrink`]), or as many as the free memory now leaves no room for, and the plans
/// are built again. `build` gives the plans from a layer; the first device layer and the
/// plans, [`Split::NoRoom`] past `last`, [`Split::Whole`] when plans cannot be built for
/// other reasons.
pub(crate) fn hybrid_build<P>(
    layer: &[u64],
    from: usize,
    last: Option<usize>,
    fit: Option<HybridFit>,
    mut build: impl FnMut(usize) -> Build<P>,
) -> Split<(usize, P)> {
    let fits = || fit.as_ref().map_or(0, |f| f.from(layer));
    let mut from = from.max(1).max(fits());
    while last.is_some_and(|l| from <= l) {
        // (Weights held back after an earlier failure would fail this build at once.)
        release_uploads();
        match split_building(|| build(from)) {
            Build::Plans(p) => return Split::Built((from, p)),
            Build::Never => return Split::Whole,
            Build::Short(short) => {
                release_uploads();
                let (shrunk, fits) = (hybrid_shrink(layer, from, short), fits());
                let next = shrunk.max(fits);
                // The partial plans have dropped. Make the credited room
                // available to the next build, leaving any active split intact.
                if let Some(f) = &fit {
                    (f.release)(next.min(f.upto));
                }
                if std::env::var_os("OXINFER_GPU_PLAN_DEBUG").is_some() {
                    eprintln!(
                        "[hybrid plans from layer {from}: {} MB short (layers from {shrunk}), the free memory now layers from {fits}: layers {from}..{next} to the host]",
                        short >> 20
                    );
                }
                from = next;
            }
        }
    }
    Split::NoRoom
}

/// What a look at a split between host and device came to ([`HybridCell::get`]).
pub(crate) enum Relook<H> {
    /// The split stays.
    Keep,
    /// Plans with more of the layers on the device, built.
    Built(H),
    /// Plans with more of them found no room after all: not tried again before the card
    /// has [`ROOM_GROWTH_MB`] more free.
    NoRoom,
}

/// The plans of a model too large for its card, which runs its first layers on the host
/// and the others on the device (`crate::qwen`'s and `crate::model`'s hybrid plans): decided
/// at the first plan asked for, from the card's free memory then, and looked at again
/// every [`HYBRID_LOOK`] at most while the model runs, once the card has [`ROOM_GROWTH_MB`]
/// more free than after the split was built: when it has room for clearly more of its layers
/// ([`hybrid_better`]: another process or model gave memory back), the plans of a new split
/// are built beside the old and replace them. (Without the growth rule, a split looked at
/// while its sessions' KV copies were still small took the room it had left them for more
/// layers.) A model too large for
/// the card that found no room for a useful split ([`Split::NoRoom`]) runs on the host
/// meanwhile and is decided again at such a look, once the card has [`ROOM_GROWTH_MB`] more
/// free than after the split found none (it ran on the host for good). Passes take the
/// plans of one split from start to end (each its [`std::sync::Arc`]); host caches and
/// states are the sessions' truth, which the device's copies of a new split are made from.
pub(crate) struct HybridCell<H> {
    state: std::sync::Mutex<HybridState<H>>,
    /// Held while a split is decided or built (one at a time).
    building: std::sync::Mutex<()>,
}

struct HybridState<H> {
    decided: bool,
    cur: Option<std::sync::Arc<H>>,
    /// Too large for the card, without a split for now ([`Split::NoRoom`]).
    waiting: bool,
    /// When the split was last looked at.
    looked: Option<std::time::Instant>,
    /// The card's free MB when a split was last built, or found no room: it is looked at
    /// again once the card has [`ROOM_GROWTH_MB`] more.
    missed: Option<usize>,
}

impl<H> Default for HybridCell<H> {
    fn default() -> Self {
        Self {
            state: std::sync::Mutex::new(HybridState {
                decided: false,
                cur: None,
                waiting: false,
                looked: None,
                missed: None,
            }),
            building: Default::default(),
        }
    }
}

impl<H> HybridCell<H> {
    /// The plans in use, without deciding or looking (None: undecided, or not split).
    pub(crate) fn current(&self) -> Option<std::sync::Arc<H>> {
        self.state.lock().unwrap_or_else(|p| p.into_inner()).cur.clone()
    }

    /// Whether the model was found too large for the card (false until decided): split, or
    /// on the host until there is room for a split. Either way the whole model's plans are
    /// not built, and the host's passes send no weights to the device.
    pub(crate) fn is_split(&self) -> bool {
        let s = self.state.lock().unwrap_or_else(|p| p.into_inner());
        s.cur.is_some() || s.waiting
    }

    /// The plans: `first` decides the split the first time (None: the model is not split, or
    /// waits for room: [`Split`]), and again every [`HYBRID_LOOK`] at most while it waits and
    /// the card has [`ROOM_GROWTH_MB`] more free than when it found none; while split, as
    /// often and while the card's free memory (MB, as given to it) has grown since a build
    /// without room, `again` looks whether a split with more layers on the device is due
    /// ([`Relook`]).
    pub(crate) fn get(&self, first: impl FnOnce() -> Split<H>, again: impl FnOnce(&H, usize) -> Relook<H>) -> Option<std::sync::Arc<H>> {
        let st = || self.state.lock().unwrap_or_else(|p| p.into_inner());
        let due = |s: &HybridState<H>| s.looked.is_none_or(|t| t.elapsed() >= look_every());
        {
            let s = st();
            if s.decided && ((s.cur.is_none() && !s.waiting) || !due(&s)) {
                return s.cur.clone();
            }
        }
        // (A look another request is at: this one goes on with the plans in use.)
        let _b = match self.building.try_lock() {
            Ok(b) => b,
            Err(std::sync::TryLockError::Poisoned(p)) => p.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) if st().decided => return st().cur.clone(),
            Err(std::sync::TryLockError::WouldBlock) => self.building.lock().unwrap_or_else(|p| p.into_inner()),
        };
        let mut s = st();
        if s.decided && !due(&s) {
            return s.cur.clone();
        }
        if !s.decided || s.waiting {
            if s.decided {
                s.looked = Some(std::time::Instant::now());
                let free = free_mb_now();
                if free.is_none() || s.missed.is_some_and(|m| free < Some(m.saturating_add(hybrid_growth_mb()))) {
                    return None;
                }
            }
            drop(s);
            let d = first();
            let mut s = st();
            s.decided = true;
            (s.cur, s.waiting) = match d {
                Split::Whole => (None, false),
                Split::Built(h) => (Some(std::sync::Arc::new(h)), false),
                Split::NoRoom => (None, true),
            };
            // (Split or waiting: looked at again once the card has more free than now. A split
            // sees its own sessions' KV copies, which grow into the room it left them, as
            // room for more layers otherwise.)
            s.missed = if s.waiting || s.cur.is_some() { free_mb_now() } else { None };
            s.looked = Some(std::time::Instant::now());
            return s.cur.clone();
        }
        let cur = s.cur.clone()?;
        s.looked = Some(std::time::Instant::now());
        let Some(free) = free_mb_now() else {
            return Some(cur);
        };
        if s.missed.is_some_and(|m| free < m.saturating_add(hybrid_growth_mb())) {
            return Some(cur);
        }
        drop(s);
        let r = again(&cur, free);
        let mut s = st();
        match r {
            Relook::Keep => {}
            Relook::NoRoom => s.missed = free_mb_now(),
            Relook::Built(h) => {
                s.cur = Some(std::sync::Arc::new(h));
                // (Once the old split's plans are gone.)
                drop(cur);
                s.missed = free_mb_now();
            }
        }
        s.looked = Some(std::time::Instant::now());
        s.cur.clone()
    }
}

/// [`set_hybrid_look`]'s, in ms (`u64::MAX`: [`HYBRID_LOOK`]).
static HYBRID_LOOK_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);

/// How often at most a split model, or one waiting for room for a split, is looked at again
/// ([`HYBRID_LOOK`] unless [`set_hybrid_look`] said otherwise).
fn look_every() -> std::time::Duration {
    match HYBRID_LOOK_MS.load(std::sync::atomic::Ordering::Relaxed) {
        u64::MAX => HYBRID_LOOK,
        ms => std::time::Duration::from_millis(ms),
    }
}

/// Looks at splits between host and device (and models waiting for one) every `every` at
/// most from now on, instead of every 10 s (tests).
pub fn set_hybrid_look(every: std::time::Duration) {
    HYBRID_LOOK_MS.store((every.as_millis() as u64).min(u64::MAX - 1), std::sync::atomic::Ordering::Relaxed);
}

/// [`set_hybrid_growth`]'s MB (`usize::MAX`: [`ROOM_GROWTH_MB`]).
static HYBRID_GROWTH_MB: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(usize::MAX);

/// How many MB more free than after a split was built (or found no room) a look at it waits
/// for ([`HybridCell::get`]): [`ROOM_GROWTH_MB`] unless [`set_hybrid_growth`] said otherwise.
fn hybrid_growth_mb() -> usize {
    match HYBRID_GROWTH_MB.load(std::sync::atomic::Ordering::Relaxed) {
        usize::MAX => ROOM_GROWTH_MB,
        mb => mb,
    }
}

/// Looks at splits between host and device (and models waiting for one) once the card has
/// `mb` MB more free than after the split was built, instead of 512 (tests: a card whose room
/// returns by less than that, to see where a growing split stops).
pub fn set_hybrid_growth(mb: usize) {
    HYBRID_GROWTH_MB.store(mb.min(usize::MAX - 1), std::sync::atomic::Ordering::Relaxed);
}

/// Where a streamed model with on-demand experts decodes when left to decide
/// ([`crate::gpu::stream_decode_forced`] unset): each MoE layer of a GPU step waits for its
/// routing to come back before the chosen experts can be read and wrapped, which on an M5 Max
/// costs about what decoding on the CPU does. The first steps alternate between the two (after
/// [`DeviceChoice::WARM`] each), then the faster one is kept.
#[derive(Default)]
pub struct DeviceChoice(std::sync::Mutex<ChoiceState>);

#[derive(Default)]
struct ChoiceState {
    /// Steps and seconds measured: `[cpu, gpu]`.
    n: [u32; 2],
    secs: [f64; 2],
    decided: Option<bool>,
}

impl DeviceChoice {
    /// Steps of each kind not counted (plans compiled, caches filled).
    pub const WARM: u32 = 2;
    /// Steps of each kind measured.
    pub const SAMPLES: u32 = 4;

    /// Whether the next step should run on the device.
    pub fn want_gpu(&self) -> bool {
        let s = self.0.lock().unwrap();
        s.decided.unwrap_or(s.n[1] <= s.n[0])
    }
    /// Whether steps are still being measured.
    pub fn measuring(&self) -> bool {
        self.0.lock().unwrap().decided.is_none()
    }
    /// Records a step's wall time; returns the decision once made (`Some(true)`: the device).
    pub fn record(&self, gpu: bool, secs: f64) -> Option<bool> {
        let mut s = self.0.lock().unwrap();
        if s.decided.is_some() {
            return None;
        }
        let i = gpu as usize;
        s.n[i] += 1;
        if s.n[i] > Self::WARM {
            s.secs[i] += secs;
        }
        if s.n.iter().all(|&n| n >= Self::WARM + Self::SAMPLES) {
            let per = [0, 1].map(|i| s.secs[i] / (s.n[i] - Self::WARM) as f64);
            let g = per[1] <= per[0];
            s.decided = Some(g);
            eprintln!(
                "[streamed decoding: {:.0} ms per token on the GPU, {:.0} on the CPU: {} from here on]",
                per[1] * 1e3,
                per[0] * 1e3,
                if g { "GPU" } else { "CPU" }
            );
            return s.decided;
        }
        None
    }
}

/// `OXINFER_GPU_DECODE_CHECK=1`: models also run every GPU decode step on the CPU and
/// [`report`] the difference.
pub fn check() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OXINFER_GPU_DECODE_CHECK").is_some_and(|v| v != "0"))
}

/// Prints how the GPU logits of the token at `pos` differ from the CPU's: argmax of each, the
/// KL divergence of the GPU distribution from the CPU one, and the largest logit difference.
pub fn report(pos: usize, cpu: &[f32], gpu: &[f32]) {
    let argmax = |v: &[f32]| {
        v.iter()
            .enumerate()
            .fold((0, f32::NEG_INFINITY), |a, (i, &x)| if x > a.1 { (i, x) } else { a })
            .0
    };
    let lse = |v: &[f32]| {
        let m = v.iter().fold(f32::NEG_INFINITY, |a, &x| a.max(x)) as f64;
        m + v.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln()
    };
    let (lc, lg) = (lse(cpu), lse(gpu));
    let mut kl = 0f64;
    let mut dmax = 0f32;
    for (&c, &g) in cpu.iter().zip(gpu) {
        let pc = (c as f64 - lc).exp();
        kl += pc * ((c as f64 - lc) - (g as f64 - lg));
        dmax = dmax.max((c - g).abs());
    }
    eprintln!(
        "[gpu-check pos {pos}: argmax cpu {} gpu {}, KL {kl:.2e}, max |diff| {dmax:.2e}]",
        argmax(cpu),
        argmax(gpu)
    );
}

#[cfg(test)]
mod hybrid_tests {
    use super::*;

    /// Plans built for a split ([`hybrid_build`]) make their KV copies for the positions its
    /// room counted; others as the host caches grow.
    #[test]
    fn a_splits_plans_make_their_copies_for_the_counted_positions() {
        assert_eq!(split_kv_least(false), 0);
        let mut seen = Vec::new();
        let built = hybrid_build(&[1u64; 16], 4, hybrid_last(16, None), None, |_| {
            seen.push((split_kv_least(false), split_kv_least(true)));
            Build::Plans(())
        });
        assert!(matches!(built, Split::Built((4, ()))));
        // (The card plan's own only where its room was counted, `OXINFER_GPU_CARD_KV=1`; another
        // test sets that meanwhile.)
        assert_eq!(seen.len(), 1);
        assert_eq!(seen[0].0, HYBRID_KV_TOKENS);
        assert!([0, HYBRID_KV_TOKENS].contains(&seen[0].1));
        assert_eq!(split_kv_least(false), 0);
    }

    /// The room's probe: from the last layer of each kind on, a few layers at most.
    #[test]
    fn the_room_probe_takes_the_last_layer_of_each_kind() {
        // (Qwen3.5: three Gated DeltaNet layers to an attention one.)
        let q35: Vec<bool> = (0..64).map(|l| l % 4 == 3).collect();
        assert_eq!(hybrid_probe_from(&q35), 62);
        // (Gemma 4: five sliding layers to a full one, the last full.)
        let g4: Vec<bool> = (0..60).map(|l| l % 6 != 5).collect();
        assert_eq!(hybrid_probe_from(&g4), 58);
        assert_eq!(hybrid_probe_from(&[0u8; 40]), 39);
        assert_eq!(hybrid_probe_from(&[0u8, 1, 2]), 1);
        assert_eq!(hybrid_probe_from(&[0u8]), 0);
        // (A kind only further back than the probe's layers: not measured.)
        let early: Vec<bool> = (0..40).map(|l| l == 3).collect();
        assert_eq!(hybrid_probe_from(&early), 39);
        let two: Vec<u8> = (0..40).map(|l| if l == 3 { 2 } else { (l % 2) as u8 }).collect();
        assert_eq!(hybrid_probe_from(&two), 38);
        assert_eq!(hybrid_probe_from::<u8>(&[]), 0);
    }

    /// A growing split's room for its device layers' KV copies: what was planned less what
    /// the copies hold, a quarter of those at least.
    #[test]
    fn a_growing_split_leaves_its_copies_their_room() {
        assert_eq!(hybrid_kv_need(48 << 20, 0), 48 << 20);
        assert_eq!(hybrid_kv_need(48 << 20, 16 << 20), 32 << 20);
        assert_eq!(hybrid_kv_need(48 << 20, 40 << 20), 10 << 20);
        assert_eq!(hybrid_kv_need(48 << 20, 80 << 20), 20 << 20);
    }

    #[test]
    fn the_last_layers_that_fit_and_a_clear_gain_only() {
        let layer = [10u64, 20, 30, 40];
        assert_eq!(hybrid_from(&layer, 4, 0), 4);
        assert_eq!(hybrid_from(&layer, 4, 39), 4);
        assert_eq!(hybrid_from(&layer, 4, 75), 2);
        assert_eq!(hybrid_from(&layer, 4, 1000), 0);
        // From a split at 3: the room of the layers before it.
        assert_eq!(hybrid_from(&layer, 3, 55), 1);
        // A layer or two of 48 is not worth plans of its own; four (one in twelve) is.
        assert!(!hybrid_better(14, 13, 48));
        assert!(!hybrid_better(14, 11, 48));
        assert!(hybrid_better(14, 10, 48));
        assert!(!hybrid_better(10, 14, 48));
        assert!(hybrid_better(3, 1, 4));
    }

    #[test]
    fn plans_without_room_give_what_they_lacked_to_the_host() {
        let layer = [10u64; 16];
        // What an allocation lacked, in layers, one at least.
        assert_eq!(hybrid_shrink(&layer, 4, 0), 5);
        assert_eq!(hybrid_shrink(&layer, 4, 10), 5);
        assert_eq!(hybrid_shrink(&layer, 4, 11), 6);
        assert_eq!(hybrid_shrink(&layer, 4, 1000), 16);
        assert_eq!(hybrid_last(16, None), Some(15));
        assert_eq!(hybrid_last(64, None), Some(60));
        assert_eq!(hybrid_last(48, Some(14)), Some(10));
        assert_eq!(hybrid_last(48, Some(3)), None);
        // A card whose room ends at layer 9 (55 bytes short from layer 4): two builds, no fixed
        // number of tries.
        let mut tried = Vec::new();
        let mut build = |from: usize| {
            tried.push(from);
            match from {
                9.. => Build::Plans(from),
                _ => Build::Short((9 - from as u64) * 10 + 5),
            }
        };
        assert!(matches!(
            hybrid_build(&layer, 4, hybrid_last(16, None), None, &mut build),
            Split::Built((10, 10))
        ));
        assert_eq!(tried, [4, 10]);
        // Short by more than the device may give up: no room (the model waits), not the
        // whole model's plans.
        let short = |_| Build::<()>::Short(10);
        assert!(matches!(hybrid_build(&layer, 1, hybrid_last(16, None), None, short), Split::NoRoom));
        assert!(matches!(
            hybrid_build(&layer, 1, hybrid_last(16, None), None, |_| Build::<()>::Never),
            Split::Whole
        ));
        // A split that grows takes clearly more layers or none.
        assert!(matches!(
            hybrid_build(&layer, 2, hybrid_last(16, Some(5)), None, short),
            Split::NoRoom
        ));
    }

    #[test]
    fn split_to_free_memory_counts_only_the_models_own_copies() {
        use HybridPolicy::*;
        assert_eq!(HybridPolicy::parse("").forced(), None);
        assert_eq!(HybridPolicy::parse("0").forced(), Some(0));
        assert_eq!(HybridPolicy::parse("38"), Layers(38));
        assert_eq!(HybridPolicy::parse("free"), Free);
        assert_eq!(Free.forced(), None);
        let owned = (vec![8, 5], 2);
        assert_eq!(Auto.capacity(30, 100, &owned, false), 100);
        assert_eq!(Auto.capacity(30, 100, &owned, true), 45);
        assert_eq!(Free.capacity(30, 100, &owned, false), 45);
        assert_eq!(Free.capacity(90, 100, &owned, false), 100);
    }

    #[test]
    fn retry_reclaims_failed_uploads_before_the_next_plan() {
        use crate::gpu::{Backend, DeviceWeight, Job, WeightRef};
        use std::cell::Cell;
        use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

        struct Card(AtomicU64);
        impl Backend for Card {
            fn name(&self) -> &str {
                "test"
            }
            fn wants(&self, _: usize, _: usize, _: usize) -> bool {
                false
            }
            fn upload(&self, _: &WeightRef, _: usize, _: usize) -> Option<DeviceWeight> {
                None
            }
            fn matmul(&self, _: &[f32], _: usize, _: usize, _: &mut [Job]) -> bool {
                false
            }
            fn device_memory(&self) -> Option<(u64, u64)> {
                Some((self.0.load(Relaxed), 15838))
            }
        }

        // MiB, like a Glimmer 30B split on a 16 GB card. After uploading
        // the head and 45 layers, a prompt allocation lacks just 7 MiB.
        // Credit only for the KV budget of the layers kept would move 40
        // layers off the card. Giving back one frees the 260 MiB it held.
        let card = Card(AtomicU64::new(13526));
        let first = Cell::new(52);
        let fit = HybridFit {
            be: &card,
            upto: 52,
            beside: 835 + 721,
            head: true,
            resident: &|| {
                let mut r = vec![0; 52];
                r[first.get()..].fill(260);
                (r, if first.get() == 52 { 0 } else { 721 })
            },
            release: &|upto| {
                let old = first.replace(upto);
                card.0.fetch_add((upto - old) as u64 * 260, Relaxed);
            },
        };
        let result = hybrid_build(&[266; 52], 7, hybrid_last(52, None), Some(fit), |from| {
            if from == 7 {
                first.set(from);
                card.0.store(868, Relaxed);
                Build::Short(7)
            } else {
                assert_eq!(card.0.load(Relaxed), 1128);
                Build::Plans(())
            }
        });
        assert!(matches!(result, Split::Built((8, ()))));

        // A running split keeps layers 8..16. Even a failed growth
        // attempt must neither credit nor release those copies.
        card.0.store(300, Relaxed);
        let released = Cell::new(0);
        let fit = HybridFit {
            be: &card,
            upto: 8,
            beside: 0,
            head: false,
            resident: &|| ([vec![0; 8], vec![100; 8]].concat(), 721),
            release: &|upto| released.set(upto),
        };
        let result = hybrid_build(&[100; 16], 1, hybrid_last(16, Some(8)), Some(fit), |from| {
            assert_eq!(from, 5);
            Build::<()>::Short(u64::MAX)
        });
        assert!(matches!(result, Split::NoRoom));
        assert_eq!(released.get(), 8);
    }

    /// A plan that says what it takes (`arena`, of it `kv` bytes of keys and values).
    struct Sized {
        arena: usize,
        kv: usize,
        tokens: usize,
    }

    impl DecodePlan for Sized {
        fn step(&self, _: &mut Slot, _: Step) -> bool {
            false
        }
        fn tokens(&self) -> usize {
            self.tokens
        }
        fn device_bytes(&self) -> Option<(usize, usize)> {
            Some((self.arena, self.kv))
        }
    }

    #[test]
    fn only_a_failed_card_allocation_retries_a_working_split() {
        use HybridPolicy::*;
        let plan = || -> Box<dyn DecodePlan> {
            Box::new(Sized {
                arena: 32,
                kv: 0,
                tokens: 512,
            })
        };
        // A successful device plan, then a shortfall in the host layers'
        // card plan. A failed measurement and a declined graph are separate
        // cases. Neither should change the number of layers used for decode.
        for (policy, from, shortage, want) in [
            (Auto, 7, Some(1), 8),
            (Free, 7, Some(10), 8),
            (Auto, 7, Some(11), 7),
            (Auto, 7, Some(0), 7),
            (Layers(9), 7, Some(1), 7),
            (Free, 15, Some(1), 15),
            (Free, 7, None, 7),
        ] {
            let mut attempts = 0;
            let result = hybrid_initial(&[10; 16], from, None, policy, |_| {
                attempts += 1;
                let (p, f, short) = card_pair(
                    true,
                    || Some(plan()),
                    || {
                        if card_measuring() {
                            card_measured(64);
                            alloc_failed_short(0, 99);
                        } else if let Some(bytes) = shortage {
                            alloc_failed_short(0, bytes);
                        }
                        None
                    },
                );
                assert_eq!(short, shortage);
                (Some((plan(), p, f)), short)
            });
            assert!(matches!(result, Split::Built((at, (_, Some(_), None))) if at == want));
            assert_eq!(attempts, 1 + want - from);
            assert_eq!(take_alloc_short(), None);
        }
        let (_, _, short) = card_pair(
            true,
            || Some(plan()),
            || {
                assert!(card_measuring());
                alloc_failed_short(0, 1);
                None
            },
        );
        assert_eq!(short, None);
    }

    /// The room a split leaves is the plans' buffers but their keys and values, the reserve,
    /// and per layer with a cache its keys and values in the prompt and verification plans'
    /// buffers (measured on the last layer's plans); the fixed margin where the backend does
    /// not say; a model that fits with room to spare is not probed.
    #[test]
    fn a_card_plan_sends_its_weights_in_units_of_the_largest_op() {
        // A layer of four small matrices (attention) and one large (the experts), twice, then
        // one shared by two ops (sent once).
        let small = vec![0u16; 1000];
        let large = vec![0u16; 8000];
        let (small2, large2) = (small.clone(), large.clone());
        let mut g = card_scope(Graph::new);
        assert!(g.card && !card_graph());
        let x = g.buf(8);
        let lin = |w: &'static [u16]| Op::Linear {
            w: WeightRef::Bf16(w),
            dev: card_weight(),
            w2: None,
            n_out: 1,
            n_in: 8,
            x,
            y: x,
            mode: LinMode::Store,
        };
        let (small, large, small2, large2): (&'static [u16], &'static [u16], &'static [u16], &'static [u16]) =
            (small.leak(), large.leak(), small2.leak(), large2.leak());
        let chunks = |w: &'static [u16]| [&w[..250], &w[250..500], &w[500..750], &w[750..]];
        for (s, l) in [(small, large), (small2, large2)] {
            for c in chunks(s) {
                g.ops.push(lin(c));
            }
            g.ops.push(Op::norm(x, x, &[], 0, 0.0));
            g.ops.push(lin(l));
        }
        g.ops.push(lin(large2));
        let units = card_units(&g);
        let starts: Vec<usize> = units.iter().map(|u| u.start).collect();
        assert_eq!(starts, vec![0, 5, 6, 11]);
        let bytes: Vec<usize> = units.iter().map(|u| u.spans.iter().map(|s| s.1).sum()).collect();
        assert_eq!(bytes, vec![2000, 16000, 2000, 16000]);
        // (The even units' slot holds the attention's, the odd ones' the experts'.)
        assert_eq!(card_slots(&units), [4 * 512, 16128]);
        let s = card_slot_bytes(Some(&g));
        assert_eq!((s.pieces, s.whole), ((4 * 512 + 16128) as u64, (4 * 512 + 16128) as u64));
        // (Dense weights: a token reads all of them, the least prompt.)
        assert_eq!(card_min_tokens(&g), CARD_MIN_LEAST);
        // Layers of experts of two sizes: the next layer's attention joining the smaller
        // experts would put experts in both slots; the experts alone keep them in one.
        let mut g = card_scope(Graph::new);
        g.buf(8);
        let mid: &'static [u16] = vec![0u16; 6000].leak();
        for l in [large, mid, large2] {
            for c in chunks(vec![0u16; 1000].leak()) {
                g.ops.push(lin(c));
            }
            g.ops.push(lin(l));
        }
        let units = card_units(&g);
        assert_eq!(units.iter().map(|u| u.start).collect::<Vec<_>>(), vec![0, 4, 5, 9, 10, 14]);
        assert_eq!(card_slots(&units), [4 * 512, 16128]);
    }

    #[test]
    fn a_card_plan_sends_routed_experts_in_pieces() {
        // Eight experts of 64 x 64 int8 matrices (4,608 bytes with their scales), squared-ReLU
        // (the up matrices in `gate`), after a small dense matrix.
        let mats: Vec<crate::quant::QMatrix> = (0..16).map(|_| crate::quant::quantize_f32(&[0.5f32; 64 * 64], 64, 64)).collect();
        let mats: &'static [crate::quant::QMatrix] = mats.leak();
        let small: &'static [u16] = vec![0u16; 1000].leak();
        let mut g = card_scope(Graph::new);
        let x = g.buf(64);
        g.ops.push(Op::Linear {
            w: WeightRef::Bf16(small),
            dev: card_weight(),
            w2: None,
            n_out: 1,
            n_in: 8,
            x,
            y: x,
            mode: LinMode::Store,
        });
        g.ops.push(Op::Experts(Experts {
            gate: mats[..8].iter().map(WeightRef::Q8).collect(),
            up: None,
            down: mats[8..].iter().map(WeightRef::Q8).collect(),
            h: 64,
            inter: 64,
            k: 2,
            x,
            sel: x,
            act: x,
            y: x,
            gelu: false,
            relu2: true,
            add: false,
            edits: None,
            lora: None,
        }));
        // (By default a piece takes 16 MB at least: these experts go whole.)
        assert!(card_pieces(&g).is_empty());
        let whole = card_slot_bytes(Some(&g));
        assert_eq!((whole.pieces, whole.whole), (2048 + 16 * 4608, 2048 + 16 * 4608));
        set_card_piece_bytes(Some(2 * 4608));
        // Two experts a piece: four pieces, each piece's gate (up) and down matrices a unit.
        assert_eq!(card_pieces(&g), vec![(1, 2, 4)]);
        let units = card_units(&g);
        let at: Vec<(usize, usize)> = units.iter().map(|u| (u.start, u.sub)).collect();
        assert_eq!(at, [(0, 0), (1, 0), (1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (1, 7)]);
        assert!(units[1..].iter().all(|u| u.spans.iter().map(|s| s.1).sum::<usize>() == 2 * 4608));
        assert_eq!(card_slots(&units), [2 * 4608, 2 * 4608]);
        let s = card_slot_bytes(Some(&g));
        assert_eq!((s.pieces, s.whole), (4 * 4608, 2048 + 16 * 4608));
        // (Inside `card_whole`: whole.)
        assert!(card_whole(|| card_pieces(&g)).is_empty());
        set_card_piece_bytes(None);
    }

    #[test]
    fn a_session_keeps_its_card_kv_copies_in_the_device_layers_room() {
        const MB: u64 = 1 << 20;
        // Two device layers counted at 8192 positions (64 MB each), a sliding one's ring at
        // 2048 rows (16 MB).
        let planned = [(64 * MB, HYBRID_KV_TOKENS), (64 * MB, HYBRID_KV_TOKENS), (16 * MB, 2048)];
        let free = Some(HYBRID_RESERVE + 200 * MB);
        // At 4096 positions the session's copies take 32 + 32 + 16 MB of the 144 counted: 64
        // MB left for the card plan's.
        assert!(card_keeps(&planned, 4096, 64 * MB, 0, 80 * MB, free));
        assert!(!card_keeps(&planned, 4096, 64 * MB + 1, 0, 80 * MB, free));
        // Past the positions counted, none.
        assert!(!card_keeps(&planned, HYBRID_KV_TOKENS, 1, 0, 144 * MB, free));
        // Not without the reserve free beside what the session's copies grow by to there.
        assert!(card_keeps(&planned, 4096, MB, 0, 0, Some(HYBRID_RESERVE + 80 * MB)));
        assert!(!card_keeps(&planned, 4096, MB, 0, 0, Some(HYBRID_RESERVE + 80 * MB - 1)));
        assert!(!card_keeps(&planned, 4096, MB, 0, 80 * MB, None));
        // Copies the split counted room for themselves (`OXINFER_GPU_CARD_KV=1`): kept up to
        // the positions counted, the reserve free.
        assert!(card_keeps(&planned, HYBRID_KV_TOKENS, 96 * MB, 96 * MB, 144 * MB, free));
        assert!(!card_keeps(&planned, HYBRID_KV_TOKENS, 96 * MB + 1, 96 * MB, 144 * MB, free));
        assert!(!card_keeps(
            &planned,
            HYBRID_KV_TOKENS,
            96 * MB,
            96 * MB,
            144 * MB,
            Some(HYBRID_RESERVE - 1)
        ));
    }

    #[test]
    fn a_card_plan_counts_what_it_takes_past_the_arena_it_shares() {
        const MB: usize = 1 << 20;
        let rows = [0usize, 1024, 0, 512];
        let step = Sized {
            arena: 10 * MB + 8 * 512,
            kv: 8 * 512,
            tokens: 1,
        };
        let prompt = Sized {
            arena: 300 * MB + 8 * 512 * 512,
            kv: 8 * 512 * 512,
            tokens: 512,
        };
        let room = HybridRoom::measure(Some(&step), Some(&prompt), &rows);
        assert_eq!(room.prompt_own, 300 * MB as u64);
        let (k1, k3) = (room.kv_out[1], room.kv_out[3]);
        let slot = 128 * MB as u64;
        let slots = |pieces: u64, whole: u64| CardSlots { pieces, whole };
        let both = slots(slot, slot);
        // Its slots and the host layers' keys and values past the device layers' in the arena of
        // the device layers' prompt plan (its activations that plan's own: none).
        assert_eq!(room.card_extra(1, both), slot - k1 - k3);
        assert_eq!(room.card_extra(2, both), slot + k1 - k3);
        assert_eq!(room.card_extra(4, both), slot + k1 + k3);
        assert_eq!(room.card_extra(1, slots(1024, 1024)), 0);
        // (The plan of short steps, its experts whole in larger slots, beside buffers of a few
        // tokens.)
        let whole = 300 * MB as u64 + 50 * MB as u64;
        assert_eq!(room.card_extra(1, slots(MB as u64, whole)), 50 * MB as u64 - k1 - k3);
        let c = room.clone().with_card(2, both);
        assert!(c.card && !room.card);
        assert_eq!(c.margin, room.margin + slot + k1 - k3);
        assert_eq!(c.kv_out, room.kv_out);
        // The host layers' KV copies a card plan's pass makes, counted where asked
        // (`OXINFER_GPU_CARD_KV=1`): theirs, the layers before `from`.
        let copies = room.clone().with_copies(vec![0, 64 * MB as u64, 0, 32 * MB as u64]);
        assert_eq!(copies.card_extra(2, both), slot + k1 - k3);
        set_card_count_kv(Some(true));
        assert_eq!(copies.host_copies(2), 64 * MB as u64);
        assert_eq!(copies.card_extra(2, both), slot + k1 - k3 + 64 * MB as u64);
        assert_eq!(copies.card_extra(4, both), slot + k1 + k3 + 96 * MB as u64);
        assert_eq!(room.host_copies(4), 0);
        set_card_count_kv(None);
        // (Not where the backend does not say what a prompt plan takes.)
        let fixed = HybridRoom::measure(None, None, &rows);
        assert!(!fixed.clone().with_card(2, both).card);
        // The split with it: what the card plan takes past the arena goes from the device's
        // layers, more of it as layers go to the host.
        let gb = 1u64 << 30;
        let layer = [gb; 4];
        let none_held = (vec![0; 4], 0);
        let kv = k1 + k3;
        let free = 3 * gb + kv + room.margin + room.card_extra(1, both) + 64 * MB as u64;
        let (from, r) = hybrid_with_card((1, room.clone()), free, &layer, 0, &none_held, both);
        assert_eq!((from, r.card), (1, true));
        assert_eq!(r.margin, room.margin + room.card_extra(1, both));
        let (from, r) = hybrid_with_card((0, room.clone()), free - gb, &layer, 0, &none_held, both);
        assert_eq!((from, r.card), (2, true));
        // Fewer than the fewest layers of a split with it: the split of before.
        let tight = gb + k3 + room.margin + room.card_extra(3, both) - 1;
        let (from, r) = hybrid_with_card((3, room.clone()), tight, &layer, 0, &none_held, both);
        assert_eq!((from, r.card), (3, false));
    }

    #[test]
    fn decompression_workspaces_are_per_plan_not_per_token() {
        struct PackedPlan(usize);
        impl DecodePlan for PackedPlan {
            fn step(&self, _: &mut Slot, _: Step) -> bool {
                unreachable!()
            }
            fn tokens(&self) -> usize {
                self.0
            }
            fn device_bytes(&self) -> Option<(usize, usize)> {
                Some((1024 + 10 * self.0, 2 * self.0))
            }
            fn fixed_workspace(&self) -> usize {
                1024
            }
        }
        let room = HybridRoom::measure(Some(&PackedPlan(1)), Some(&PackedPlan(512)), &[1]);
        let tokens = (1 + 512 + HYBRID_VERIFY_TOKENS) as u64;
        assert_eq!(room.margin, HYBRID_RESERVE + 3 * 1024 + tokens * 8);
        assert_eq!(room.prompt_own, 1024 + 512 * 8);
        assert_eq!(room.workspace, 3 * 1024);
        assert_eq!(room.kv_out, [8 * (tokens - 1)]);
    }

    #[test]
    fn the_room_a_split_leaves_follows_the_plans() {
        const MB: usize = 1 << 20;
        let rows = [0usize, 1024, 0, 512];
        let step = Sized {
            arena: 10 * MB + 8 * 512,
            kv: 8 * 512,
            tokens: 1,
        };
        let prompt = Sized {
            arena: 300 * MB + 8 * 512 * 512,
            kv: 8 * 512 * 512,
            tokens: 512,
        };
        let room = HybridRoom::measure(Some(&step), Some(&prompt), &rows);
        let fixed = (300 * MB + 10 * MB * (1 + HYBRID_VERIFY_TOKENS)) as u64;
        assert_eq!(room.margin, HYBRID_RESERVE + fixed);
        let per = |r: usize| (8 * r * (512 + HYBRID_VERIFY_TOKENS)) as u64;
        assert_eq!(room.kv_out, vec![0, per(1024), 0, per(512)]);
        assert_eq!(room.with_layers(&[1, 2, 3, 4]), vec![1, 2 + per(1024), 3, 4 + per(512)]);
        assert_eq!(room.margin_beside(2), room.margin + per(512));
        let none = HybridRoom::measure(None, Some(&prompt), &rows);
        assert_eq!((none.margin, none.kv_out), (HYBRID_MARGIN, vec![0; 4]));

        let gb = 1u64 << 30;
        let layer = [gb; 4];
        // Room to spare for any plan: whole plans, no probe.
        let none_held = (vec![0; 4], 0);
        assert!(
            hybrid_split(
                16 * gb,
                16 * gb,
                &layer,
                gb,
                &rows,
                &none_held,
                || unreachable!(),
                || unreachable!()
            )
            .is_none()
        );
        // Without: the probe's room decides (4.5 GB free: the last three layers but the room
        // and the head, with their keys and values).
        let probe = || HybridRoom::measure(Some(&step), Some(&prompt), &rows);
        let (from, r) = hybrid_split(4 * gb + gb / 2, 5 * gb, &layer, gb / 4, &rows, &none_held, probe, || unreachable!()).unwrap();
        let free = 4 * gb + gb / 2 - r.margin - gb / 4;
        assert_eq!(from, hybrid_from(&r.with_layers(&layer), 4, free));
        assert_eq!(from, 1);
        // The weights of the last layer and the head on the device already (an earlier probe,
        // a split before): 1.25 GB less free, the same split.
        let held = (vec![0, 0, 0, gb], gb / 4);
        let (from, _) = hybrid_split(3 * gb + gb / 4, 5 * gb, &layer, gb / 4, &rows, &held, probe, || unreachable!()).unwrap();
        assert_eq!(from, 1);
    }

    /// A model that fits the card by the last layer's plans, and its free memory now, has its
    /// whole plans built and measured: whole when they fit by their own measure, else split,
    /// and split when they found no room; one that fits the card but not its free memory now
    /// is given its whole plans unbuilt (they wait for the room).
    #[test]
    fn a_model_near_the_card_is_measured_whole() {
        const MB: u64 = 1 << 20;
        let rows = [0usize, 64, 0, 64];
        let plan = |arena: u64, tokens: usize| Sized {
            arena: arena as usize,
            kv: 0,
            tokens,
        };
        // The last layer's plans: 512 MB besides the layers with the reserve, 16 MB of them
        // the prompt plan's (keys and values of the prompt's 504 tokens and 8 more: 256 KB a
        // layer with a cache).
        let probe = || HybridRoom::measure(Some(&plan(0, 1)), Some(&plan(16 * MB, 504)), &rows);
        let r = probe();
        assert_eq!(r.margin, HYBRID_RESERVE + 16 * MB);
        let layer = [4 * MB; 4];
        let need = r.with_layers(&layer).iter().sum::<u64>() + r.margin;
        let none_held = (vec![0; 4], 0);
        // A card of what the last layer's plans measure, or 2 MB more: the whole model's, 3 MB
        // larger, do not fit: split (every layer by the last layer's measure: the build keeps
        // one on the host).
        let larger = || -> WholePlans { (Some(Box::new(plan(0, 1))), Some(Box::new(plan(19 * MB, 504)))) };
        for card in [need, need + 2 * MB] {
            let (from, _) = hybrid_split(card, card, &layer, 0, &rows, &none_held, probe, larger).unwrap();
            assert_eq!(from, 0);
        }
        // 3 MB more: whole.
        assert!(hybrid_split(need + 3 * MB, need + 3 * MB, &layer, 0, &rows, &none_held, probe, larger).is_none());
        // Whole plans that found no room: split.
        let short = || -> WholePlans {
            alloc_failed_short(0, MB);
            (Some(Box::new(plan(0, 1))), None)
        };
        assert!(hybrid_split(need + 64 * MB, need + 64 * MB, &layer, 0, &rows, &none_held, probe, short).is_some());
        // No whole plans whatever the card: whole (nothing to split for).
        let never = || -> WholePlans { (None, None) };
        assert!(hybrid_split(need, need, &layer, 0, &rows, &none_held, probe, never).is_none());
        // The card's other users hold its room now: whole, its plans unbuilt.
        assert!(hybrid_split(need - MB, need + 64 * MB, &layer, 0, &rows, &none_held, probe, || unreachable!()).is_none());
        // (Its weights on the device already count as room.)
        let held = (vec![0, 0, 0, 4 * MB], 0);
        assert!(hybrid_split(need - 4 * MB, need + 3 * MB, &layer, 0, &rows, &held, probe, larger).is_none());
    }
}

#[cfg(test)]
mod plan_cache_tests {
    use super::*;

    #[test]
    fn a_plan_that_cannot_be_built_is_never() {
        let c = PlanCache::default();
        // (Not asked for yet: taken to be possible.)
        assert!(!c.never(0));
        assert!(c.get(0, || None).is_none());
        assert!(c.never(0) && !c.never(1));
    }
}
