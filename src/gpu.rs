//! Accelerator backends: a trait the model's linear layers dispatch through, plus a global
//! registry chosen at start-up from the platform detection. Every backend is optional at run time;
//! the CPU kernels remain the reference path and the fallback.

use crate::ggml::GgufMatrix;
use crate::quant::{Q4Matrix, QMatrix};
use std::any::Any;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, Ordering};

#[path = "gpu_cohere.rs"]
pub mod cohere;
#[path = "gpu_decode.rs"]
pub mod decode;
#[path = "gpu_dit.rs"]
pub mod dit;
#[path = "gpu_onnx.rs"]
pub mod onnx;
#[path = "gpu_unet.rs"]
pub mod unet;
#[path = "gpu_vi.rs"]
pub mod vi;
#[path = "gpu_whisper.rs"]
pub mod whisper;

/// A weight matrix in one of the supported storage formats (`[n_out, n_in]`).
#[non_exhaustive]
pub enum WeightRef<'a> {
    Bf16(&'a [u16]),
    Q8(&'a QMatrix),
    Q4(&'a Q4Matrix),
    /// llama.cpp block formats, read as stored (Metal and CUDA have kernels for most; a backend
    /// declines the ones it has none for, which stay on the CPU).
    Gguf(&'a GgufMatrix),
}

impl WeightRef<'_> {
    pub fn bytes(&self) -> usize {
        match self {
            WeightRef::Bf16(w) => w.len() * 2,
            WeightRef::Q8(m) => m.bytes(),
            WeightRef::Q4(m) => m.bytes(),
            WeightRef::Gguf(m) => m.bytes(),
        }
    }
}

/// The gated activation of MoE experts: `act(gate) * up`.
#[derive(Clone, Copy, PartialEq, Debug)]
#[non_exhaustive]
pub enum MoeAct {
    Silu,
    GeluTanh,
    /// SiLU with DeepSeek V4's clamp: `silu(min(gate, l)) * clamp(up, -l, l)`.
    SiluClamp(f32),
    /// MiniMax M3's "swigluoai" (GPT-OSS's, gate and up not interleaved): with
    /// `g = min(gate, limit)`, `(clamp(up, -limit, limit) + 1) * g * sigmoid(alpha * g)`.
    /// CUDA's expert kernels run it (`moe_act` kind 3); the other accelerators decline it.
    SwigluOai {
        alpha: f32,
        limit: f32,
    },
    /// ERNIE 5.5's and Kimi K3's SiTU: `beta tanh(gate / beta) sigmoid(gate) * linear_beta tanh(up /
    /// linear_beta)` (the up side unclipped when `linear_beta` is 0). CPU only for now.
    Situ {
        beta: f32,
        linear_beta: f32,
    },
}

/// Device-side state for one weight matrix (buffers / handles), owned by the layer.
pub type DeviceWeight = Box<dyn Any + Send + Sync>;

/// One matmul of a batch sharing the same input `x`: `y[t][n_out] = x[t][n_in] * W^T`.
pub struct Job<'a> {
    pub w: WeightRef<'a>,
    pub dev: &'a DeviceWeight,
    pub n_out: usize,
    pub y: &'a mut [f32],
}

/// One matrix-vector product of [`Backend::matvec_rows`]: `y[t][n_out] = W x[t]`, or with `up`
/// (the same shape and format) `y[t] = silu(W x[t]) * (U x[t])`.
pub struct RowsJob<'a> {
    pub w: WeightRef<'a>,
    pub dev: &'a DeviceWeight,
    pub up: Option<(WeightRef<'a>, &'a DeviceWeight)>,
    pub n_out: usize,
    pub y: &'a mut [f32],
}

/// One product of [`Backend::matvec_packed`]: `y[t][n_out] = W x[t]` over an MXFP4 matrix as
/// Mistral 5's releases store it, where the host has it (`codes`: `[n_out, n_in / 2]` bytes,
/// two E2M1 codes each in the order of the values, the low half first; `scales`: `[n_out,
/// n_in / 32]` E8M0 exponents), each job with its own `t` input rows.
pub struct PackedJob<'a> {
    pub codes: &'a [u8],
    pub scales: &'a [u8],
    pub n_out: usize,
    pub n_in: usize,
    pub t: usize,
    pub x: &'a [f32],
    pub y: &'a mut [f32],
}

/// One product of [`Backend::matvec_inplace`]: `y[t][n_out] = W x[t]` over a ggml matrix
/// where the host has it (the rows of a mapped GGUF file), each job with its own `t` input
/// rows.
pub struct InplaceJob<'a> {
    pub w: &'a crate::ggml::GgufMatrix,
    pub t: usize,
    pub x: &'a [f32],
    pub y: &'a mut [f32],
}

/// A DSpark draft's vanilla Markov head, greedy, in one submission ([`Backend::markov_greedy`]):
/// slot `i`'s logits (`logits` row `i`) get the bias `w2 * w1[prev]`, where `prev` is `first`
/// for slot 0 and slot `i - 1`'s argmax after its bias otherwise.
pub struct MarkovJob<'a> {
    /// `[vocab, rank]` bf16 rows: the previous token's embedding.
    pub w1: &'a [u16],
    pub w1_dev: &'a DeviceWeight,
    /// `[vocab, rank]`: the bias.
    pub w2: WeightRef<'a>,
    pub w2_dev: &'a DeviceWeight,
    pub rank: usize,
    pub vocab: usize,
    pub first: u32,
    /// `[k, vocab]`: the slots' logits before the bias, replaced by the logits after it.
    pub logits: &'a mut [f32],
    /// `[k]`: each slot's argmax (the first index of the largest logit, as
    /// [`crate::sampler::argmax`]).
    pub tokens: &'a mut [u32],
}

/// Attention of a prefill chunk over a host KV cache ([`Backend::attention_cached`]): query
/// `i` (position `start + i`, `[nh, hd]`, already scaled) attends to the cached positions
/// `sel[i]` when set (QSA, Qwen4-Exp), else to positions `0..=start + i`; heads share key / value
/// heads in groups of `nh / nkv`.
pub struct AttnJob<'a> {
    pub q: &'a [f32],
    /// `[len, nkv, hd]` each.
    pub k: &'a [f32],
    pub v: &'a [f32],
    pub start: usize,
    pub t: usize,
    pub nh: usize,
    pub nkv: usize,
    pub hd: usize,
    pub sel: Option<&'a [Option<Vec<u32>>]>,
    /// `[t, nh, hd]`.
    pub out: &'a mut [f32],
}

/// The gated delta rule of Gated DeltaNet over `t` tokens in order ([`Backend::gdn_rule`]; the
/// CPU path is `crate::qwen`'s `DeltaRule::run`).
pub struct GdnJob<'a> {
    /// `[t, 2 nk hdk + nv hdv]`: the conv outputs (q, k, v).
    pub c: &'a [f32],
    /// `[t, 2 nv]`: per token `b`, then `a`.
    pub ba: &'a [f32],
    /// `[nv, hdk, hdv]`, updated.
    pub state: &'a mut [f32],
    /// `[t, nv hdv]`: the rule's outputs (before the gated norm).
    pub out: &'a mut [f32],
    pub t: usize,
    pub nk: usize,
    pub nv: usize,
    pub hdk: usize,
    pub hdv: usize,
    pub tiled: bool,
    pub decay_coef: &'a [f32],
    pub dt_bias: &'a [f32],
}

/// Geometry of a k x k convolution over channels-last input `[h*w, cin]`, zero padded by `pad`
/// pixels before the first row and column (k/2 for a "same" convolution; the zero padding after
/// the last row and column is whatever `oh`, `ow` and `stride` reach), producing `[oh*ow, n_out]`;
/// the weights are in the unfolded `[n_out][ky][kx][cin]` layout.
#[derive(Clone, Copy, Debug)]
pub struct ConvGeom {
    pub h: usize,
    pub w: usize,
    pub cin: usize,
    pub k: usize,
    pub stride: usize,
    pub pad: usize,
    pub oh: usize,
    pub ow: usize,
}

/// A normalization applied to a convolution's input as it is loaded (so it runs on the device
/// without an extra pass): `GroupNorm(groups)` over the channels of all pixels, or `Layer` over each
/// pixel's (row's) channels; then `* gamma + beta`, then SiLU if `silu`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum NormKind {
    Group(usize),
    Layer,
}

#[derive(Clone, Copy, Debug)]
pub struct NormSpec<'a> {
    pub kind: NormKind,
    pub eps: f32,
    pub gamma: &'a [f32],
    pub beta: &'a [f32],
    pub silu: bool,
}

/// A prompt's index queries in groups, keeping one view of the keys
/// until the final group returns. Each call receives the queries,
/// weights, position counts, output stride, output and any pending
/// selection, as in [`Backend::index_scores_with_selection`].
pub type IndexScorer<'a> = dyn FnMut(&[f32], &[f32], &[usize], usize, &mut [f32], Option<crate::mistral5::IndexSelection<'_>>) -> bool + 'a;

pub trait Backend: Send + Sync {
    fn name(&self) -> &str;
    /// Whether the whole-pass plans built now keep half rows in the device's KV copies
    /// ([`set_kv_half`]): the host caches are then half too unless set otherwise
    /// ([`host_kv_half`]).
    fn kv_half_copies(&self) -> bool {
        false
    }
    /// Whether the whole-pass plans built now keep q8 head rows (`crate::kv_q8`) in the device's
    /// KV copies ([`set_kv_fmt`] with q8; the caches whose head rows are not whole blocks of 32
    /// keep half rows): the host caches are then q8 too unless set otherwise
    /// ([`host_kv_fmt`]). Implies [`Self::kv_half_copies`].
    fn kv_q8_copies(&self) -> bool {
        false
    }
    /// Whether this backend should run a matmul of these dimensions. Dispatch has a fixed cost
    /// (~0.15 ms on Metal), so some shapes stay on the CPU.
    fn wants(&self, n_out: usize, n_in: usize, t: usize) -> bool;
    /// As [`Self::wants`] when device state is released after the call. A backend that
    /// copies weights can decline products that would pay for a new upload every token.
    fn wants_transient(&self, n_out: usize, n_in: usize, t: usize) -> bool {
        self.wants(n_out, n_in, t)
    }
    /// Optional hint for a newly opened GGUF checkpoint. The iterator yields the ggml IDs of
    /// its quantized matrices. Backends may use the hint to compile kernels concurrently.
    fn prepare_gguf(&self, _kinds: &mut dyn Iterator<Item = u32>) {}
    /// Prepares device-side state for a weight matrix (zero-copy where the API allows).
    fn upload(&self, w: &WeightRef, n_out: usize, n_in: usize) -> Option<DeviceWeight>;
    /// Runs a batch of matmuls over one shared input in a single submission. Returns false if
    /// nothing was computed (the caller then runs the whole batch on the CPU).
    fn matmul(&self, x: &[f32], t: usize, n_in: usize, jobs: &mut [Job]) -> bool;
    /// Runs a batch of matrix-vector products over `t` (1 to [`Self::matvec_rows_max`]) input rows in one submission,
    /// whatever their size ([`Backend::wants`] does not apply): the few rows of a draft model's
    /// pass, where the device reads the weights faster than the CPU. Returns false if nothing was
    /// computed (the caller then runs the batch on the CPU).
    fn matvec_rows(&self, _x: &[f32], _t: usize, _n_in: usize, _jobs: &mut [RowsJob]) -> bool {
        false
    }
    /// Whether it is worth preparing the factors for [`Self::gdp_scan`].
    fn takes_gdp_scan(&self) -> bool {
        false
    }
    /// Mistral 5's three-update recurrence, 128-wide queries and keys,
    /// 64-wide values. `mixed` holds q, k and v per token. Each head of
    /// each token has eight factors (decay, three strengths, three key
    /// scales and a query scale). State is [heads, 64, 128] in and out,
    /// unchanged on failure. Output is [heads, t, 64].
    fn gdp_scan(&self, _mixed: &[f32], _factors: &[f32], _t: usize, _update_major: bool, _state: &mut [f32], _out: &mut [f32]) -> bool {
        false
    }
    /// A prompt's f32 MoE router. The resident weights and activations
    /// must be readable in place. Return true only for the host dot
    /// product's bits, including its eight independent partial sums.
    fn router_logits(&self, _router: &[f32], _x: &[f32], _h: usize, _t: usize, _out: &mut [f32]) -> bool {
        false
    }
    /// Whether a caller should prepare the score buffer for [`Self::index_scores`].
    fn takes_index_scores(&self) -> bool {
        false
    }
    /// Whether short Mistral 5 groups benefit from device scoring
    /// and sparse attention with the host's reference checks enabled.
    fn short_mistral5_prompts(&self) -> bool {
        false
    }
    /// Bind the keys once for all groups of a prompt. The default
    /// backend already has direct access to host pointers.
    fn index_scorer<'a>(&'a self, keys: &'a [f32], d: usize, ni: usize) -> Option<Box<IndexScorer<'a>>> {
        Some(Box::new(move |q, w, counts, stride, out, previous| {
            self.index_scores_with_selection(q, w, keys, d, ni, counts, stride, out, previous)
        }))
    }

    /// The scores of an indexer's rows over cached keys, on the device: for row `r` (queries
    /// `q[r]`, `[ni, d]`, and head weights `w[r]`) and each of its first `counts[r]`
    /// positions `p` (keys `[positions, d]`), `out[r * stride + p]` is the sum over the
    /// heads, in order, of `w * max(dot(q, key), 0)` with [`crate::kernels::dot`]'s own
    /// order of operations: the bits the host computes. False (nothing to rely on in `out`)
    /// where the device has no such kernel, cannot read the host's memory in place, or once
    /// gave other bits than the host.
    #[allow(clippy::too_many_arguments)]
    fn index_scores(
        &self,
        _q: &[f32],
        _w: &[f32],
        _keys: &[f32],
        _d: usize,
        _ni: usize,
        _counts: &[usize],
        _stride: usize,
        _out: &mut [f32],
    ) -> bool {
        false
    }
    /// [`Self::index_scores`] while picking positions from a previous
    /// group, if one has already finished.
    #[allow(clippy::too_many_arguments)]
    fn index_scores_with_selection(
        &self,
        q: &[f32],
        w: &[f32],
        keys: &[f32],
        d: usize,
        ni: usize,
        counts: &[usize],
        stride: usize,
        out: &mut [f32],
        previous: Option<crate::mistral5::IndexSelection<'_>>,
    ) -> bool {
        if let Some(p) = previous {
            p.finish();
        }
        self.index_scores(q, w, keys, d, ni, counts, stride, out)
    }
    /// Prepare kernels for a native Mistral 5 prompt with MXFP4
    /// experts that the device can read in place.
    fn prepare_packed(&self, _tokens: usize, _trunk: crate::model::Quant) {}
    /// Most rows of one packed expert [`Self::matvec_packed`] takes
    /// in a job for this matrix shape.
    fn packed_rows_max(&self, _n_out: usize, _n_in: usize) -> usize {
        self.matvec_rows_max()
    }
    /// The products of `jobs` in one submission, their weights read in place from the host's
    /// memory (a mapped checkpoint: nothing is copied to the device, which must be able to
    /// read the host's pages: CUDA on a device that walks the host's page tables). Each row
    /// of each product is computed alone, as [`Self::matvec_rows`]'s, and a job has at most
    /// [`Self::packed_rows_max`] rows. Returns false, with nothing the caller may use, when
    /// the device does not take them.
    fn matvec_packed(&self, _jobs: &mut [PackedJob]) -> bool {
        false
    }
    /// [`Self::matvec_packed`] with CPU work on a disjoint group of
    /// pre-activations. Take the activation only when running it. The
    /// caller performs any remaining work, even on device refusal.
    fn matvec_packed_with_activation(
        &self,
        jobs: &mut [PackedJob],
        _activation: &mut Option<crate::mistral5::ExpertActivation<'_>>,
    ) -> bool {
        self.matvec_packed(jobs)
    }
    /// Whether [`Self::matvec_packed`] is there on this device (a caller with many products
    /// chooses between it and its own GEMM before it gathers their rows).
    fn takes_packed(&self) -> bool {
        false
    }
    /// Whether a request may run a packed expert projection of
    /// `bytes` in place. A request that cannot fit even one projection
    /// can use the host grouped GEMM before gathering per-row jobs.
    fn takes_packed_weight(&self, _bytes: usize) -> bool {
        self.takes_packed()
    }
    /// [`Self::matvec_packed`] over matrices in a ggml block format, all of one format, read
    /// where the host has them with the format's float32 matrix-vector kernel (no rounding
    /// of the inputs). False, with nothing the caller may use, when the device does not take
    /// them (a matrix whose rows were interleaved for the CPU's kernels, one with block
    /// scales, a refused lock).
    fn matvec_inplace(&self, _jobs: &mut [InplaceJob]) -> bool {
        false
    }
    /// Whether [`Self::matvec_inplace`] is there for matrices of `kind` with rows of `n_in`
    /// values on this device (its kernels read some formats 256 values at a time).
    fn takes_inplace(&self, _kind: crate::ggml::GgmlType, _n_in: usize) -> bool {
        false
    }
    /// Can the device lock another `bytes` of weights ahead of a request?
    /// If the configured cap would stop it, let each request lock only the
    /// experts it actually needs. A later lock can still be refused.
    fn can_prelock(&self, _bytes: u64) -> bool {
        false
    }
    /// Locks the memory `ranges` (address, length), which [`Self::matvec_packed`] or
    /// [`Self::matvec_inplace`] will read, into memory ahead of its first use there (each
    /// does it for what it has not seen: this is for a caller that knows what is coming, off
    /// the path of a request). False where the device reads nothing in place or the lock is
    /// refused.
    fn lock_inplace(&self, _ranges: &[(usize, usize)]) -> bool {
        false
    }
    /// Unlocks what [`Self::lock_inplace`], [`Self::matvec_packed`] and
    /// [`Self::matvec_inplace`] locked of the memory `ranges` and forgets it: the caller is
    /// about to unmap it, or leaves the device.
    fn unlock_inplace(&self, _ranges: &[(usize, usize)]) {}
    /// Bytes of the host's memory locked for this device to read in place.
    fn locked_inplace(&self) -> u64 {
        0
    }
    /// Host memory still available to lock for direct device reads,
    /// after the system reserve and any unaccounted in-place weights.
    fn inplace_headroom(&self) -> Option<u64> {
        crate::platform::memory_headroom_after_locks(self.locked_inplace())
    }
    /// Most rows [`Self::matvec_rows`] takes in one call (4; CUDA 8).
    fn matvec_rows_max(&self) -> usize {
        4
    }
    /// See [`MarkovJob`]: the whole chain in one submission. Returns false if nothing was
    /// computed (the caller then runs the chain itself).
    fn markov_greedy(&self, _j: &mut MarkovJob) -> bool {
        false
    }
    /// Whether [`Backend::markov_greedy`] runs at all (the caller then prepares its table).
    fn has_markov_greedy(&self) -> bool {
        false
    }
    /// Runs a convolution directly on the device (gathering the k x k neighbourhoods itself, so
    /// the unfolded input never exists in host memory), optionally normalizing its input on the
    /// way in. `job.y` is `[oh*ow, n_out]`. Returns false when the backend does not handle this
    /// case (the caller normalizes and unfolds on the CPU).
    fn conv2d(&self, _x: &[f32], _g: &ConvGeom, _norm: Option<&NormSpec>, _job: &mut Job) -> bool {
        false
    }
    /// Multi-head attention: `q` `[tq, heads*dh]`, `k` and `v` `[tk, heads*dh]` into `out`
    /// (`[tq, heads*dh]`), softmax(q k^T / sqrt(dh)) v, keys after each query masked if `causal`.
    #[allow(clippy::too_many_arguments)]
    fn attention(
        &self,
        _q: &[f32],
        _k: &[f32],
        _v: &[f32],
        _tq: usize,
        _tk: usize,
        _heads: usize,
        _dh: usize,
        _causal: bool,
        _out: &mut [f32],
    ) -> bool {
        false
    }
    /// [`Backend::attention`] (not causal) with a rank-one bias on the scaled scores:
    /// `qb[i] * kb[j]` for query `i` and key `j` (Chroma's token mask, see
    /// `crate::sd::ops::attention_bias`). False: the caller runs it on the CPU.
    #[allow(clippy::too_many_arguments)]
    fn attention_bias(
        &self,
        _q: &[f32],
        _k: &[f32],
        _v: &[f32],
        _tq: usize,
        _tk: usize,
        _heads: usize,
        _dh: usize,
        _qb: &[f32],
        _kb: &[f32],
        _out: &mut [f32],
    ) -> bool {
        false
    }
    /// SAM's global attention (`crate::unlimited_ocr`): heads of 64 over the `gh * gw` tokens of
    /// a grid whose q, k and v are the thirds of the `qkv` rows (`[n, 3 * heads * 64]`), the
    /// decomposed relative positions (`rel_h` `[2 gh - 1, 64]`, `rel_w` `[2 gw - 1, 64]`; the
    /// unscaled query against the row of the offset) added to the scaled scores; `out`
    /// `[n, heads * 64]`. False: the caller runs it on the CPU.
    #[allow(clippy::too_many_arguments)]
    fn sam_attention(&self, _qkv: &[f32], _gh: usize, _gw: usize, _heads: usize, _rel_h: &[f32], _rel_w: &[f32], _out: &mut [f32]) -> bool {
        false
    }
    /// A session running whole diffusion-transformer passes on the device (see [`dit`]); None
    /// when the backend has none.
    fn dit_session(&'static self) -> Option<Box<dyn dit::Session>> {
        None
    }
    /// A session running whole FLUX.1 transformer passes on the device; None when the backend
    /// has none.
    fn flux_session(&'static self) -> Option<Box<dyn dit::FluxSession>> {
        None
    }
    /// A session running whole Stable Diffusion 3 transformer passes on the device; None when
    /// the backend has none.
    fn sd3_session(&'static self) -> Option<Box<dyn dit::Sd3Session>> {
        None
    }
    /// Whether [`Backend::flux_session`]'s passes take Chroma's: modulation vectors that are
    /// given, and a token mask ([`dit::FluxInput::mask`]).
    fn flux_session_masks(&self) -> bool {
        false
    }
    /// A session running whole T5 encoder passes on the device; None when the backend has none.
    fn t5_session(&'static self) -> Option<Box<dyn dit::T5Session>> {
        None
    }
    /// A session running whole LTX-2.5 transformer passes on the device; None when the backend
    /// has none.
    fn ltx_session(&'static self) -> Option<Box<dyn dit::LtxSession>> {
        None
    }
    /// A session running whole MAGI-2-preview transformer passes on the device
    /// (`crate::magi2::dit`); None when the backend has none.
    fn magi2_session(&'static self) -> Option<Box<dyn crate::magi2::dit::dev::Session>> {
        None
    }
    /// A session running LTX-2.5 DiffVAE blocks on the device; None when the backend has none.
    fn na_session(&'static self) -> Option<Box<dyn dit::NaSession>> {
        None
    }
    /// 3D neighborhood attention (`natten.na3d`, LTX-2.5's DiffVAE): queries over a `qd` grid
    /// (`[t, h, w]`) attend to the `ker` window of keys / values over a `kd` grid centered at
    /// the query's index plus `off` per axis, shifted inward at the borders; rows of
    /// `heads * hd`, queries already scaled. False when the backend has no kernel for it.
    #[allow(clippy::too_many_arguments)]
    fn na3d(
        &self,
        _q: &[f32],
        _k: &[f32],
        _v: &[f32],
        _qd: [usize; 3],
        _kd: [usize; 3],
        _off: [usize; 3],
        _ker: [usize; 3],
        _heads: usize,
        _hd: usize,
        _out: &mut [f32],
    ) -> bool {
        false
    }
    /// A session running whole LTX-2.5 video VAE decodes on the device; None when the backend
    /// has none.
    fn ltx_vae_session(&'static self) -> Option<Box<dyn dit::LtxVaeSession>> {
        None
    }
    /// A session running whole LTX-2.5 vocoder generator passes on the device; None when the
    /// backend has none.
    fn ltx_voc_session(&'static self) -> Option<Box<dyn dit::LtxVocSession>> {
        None
    }
    /// A session running whole MiniMax-H3 block stacks on the device; None when the backend
    /// has none.
    fn h3_session(&'static self) -> Option<Box<dyn dit::H3Session>> {
        None
    }
    /// A session running whole H3 corrector passes on the device; None when the backend has
    /// none.
    fn corrector_session(&'static self) -> Option<Box<dyn dit::CorrSession>> {
        None
    }
    /// A session running whole CLIP text-encoder passes on the device; None when the backend
    /// has none.
    fn clip_session(&'static self) -> Option<Box<dyn dit::ClipSession>> {
        None
    }
    /// A session running whole convolutional UNet passes on the device (see [`unet`]); None
    /// when the backend has none.
    fn unet_session(&'static self) -> Option<Box<dyn unet::Session>> {
        None
    }
    /// The ONNX interpreter's operators on the device (see [`onnx`]); None when the backend has
    /// none.
    fn onnx_device(&'static self) -> Option<std::sync::Arc<dyn onnx::Device>> {
        None
    }
    /// A session running whole Whisper encoder passes on the device (see [`whisper`]); None when
    /// the backend has none.
    fn whisper_session(&'static self) -> Option<Box<dyn whisper::Session>> {
        None
    }
    /// A session running whole Cohere Transcribe 2 encoder passes on the device (see
    /// [`cohere`]); None when the backend has none.
    fn cohere_session(&'static self) -> Option<Box<dyn cohere::Session>> {
        None
    }
    /// A session running Cohere Transcribe 2 decoder steps on the device (see
    /// [`cohere::DecSession`]); None when the backend has none.
    fn cohere_dec_session(&'static self) -> Option<Box<dyn cohere::DecSession>> {
        None
    }
    /// The realtime voice isolator's weights uploaded for whole stream steps on the device (see
    /// [`vi`]); None when the backend has none.
    fn vi_device(&'static self, _m: &vi::Model) -> Option<std::sync::Arc<dyn vi::Device>> {
        None
    }
    /// See [`AttnJob`]. False when the backend does not run it (the caller then does).
    fn attention_cached(&self, _j: &mut AttnJob) -> bool {
        false
    }
    /// Mistral 5 prompt attention after the first chunk, with the CPU's
    /// accumulation order. A dense prefix and sparse suffix use different
    /// orders. Returns false for the caller's implementation.
    fn mistral5_attention(&self, _j: &mut AttnJob) -> bool {
        false
    }
    /// See [`GdnJob`]. False (the state untouched) when the backend does not run it.
    fn gdn_rule(&self, _j: &mut GdnJob) -> bool {
        false
    }
    /// Use the grouped expert submission even for short passes and decode,
    /// before considering the CPU's batched expert kernels.
    fn moe_decode(&self) -> bool {
        false
    }
    /// Device state for the routed experts of an MoE layer: expert `e` has the fused gate/up
    /// projection `gate_up[e]` (`[2 * inter, h]`, gate rows then up rows), or with `up` the gate
    /// projection `gate_up[e]` (`[inter, h]`) and the up projection `up[e]` (GGUF files store
    /// them apart), and the down projection `down[e]` (`[h, inter]`), with activation `act`. None
    /// if the backend does not run MoE layers.
    #[allow(clippy::too_many_arguments)]
    fn upload_moe(
        &self,
        _gate_up: &[WeightRef],
        _up: Option<&[WeightRef]>,
        _down: &[WeightRef],
        _h: usize,
        _inter: usize,
        _act: MoeAct,
    ) -> Option<DeviceWeight> {
        None
    }
    /// [`Backend::upload_moe`] for one pass over experts that stream from storage: the state is
    /// dropped after the call, and nothing keeps the weights resident beyond the submissions
    /// that use them.
    #[allow(clippy::too_many_arguments)]
    fn upload_moe_transient(
        &self,
        _gate_up: &[WeightRef],
        _up: Option<&[WeightRef]>,
        _down: &[WeightRef],
        _h: usize,
        _inter: usize,
        _act: MoeAct,
    ) -> Option<DeviceWeight> {
        None
    }
    /// The rows per routed expert from which [`Backend::upload_moe_transient`] pays for experts
    /// stored as `w`: a backend that copies each expert of a pass to the device asks for enough
    /// rows to cover the copy (0: any pass).
    fn moe_transient_min_rows(&self, _w: &WeightRef) -> usize {
        0
    }
    /// Makes the weights of `groups` (the routed experts of MoE layers) resident ahead of the
    /// [`Backend::upload_moe`] calls that will take them, so the copy runs while the caller
    /// builds the rest (a backend that keeps shared weights; nothing elsewhere).
    fn preload(&self, _groups: &[&[WeightRef]]) {}
    /// The routed experts of an MoE layer (`dev` from `upload_moe`) in one submission: token `i`
    /// of `x` (`[t, h]`) goes through the experts `routes[i]` lists (expert index, weight), and
    /// `y[i] += sum of weight * down(act(gate) * up)`. Returns false if nothing was computed
    /// (the caller then runs the experts itself).
    #[allow(clippy::too_many_arguments)]
    fn moe(
        &self,
        _x: &[f32],
        _t: usize,
        _h: usize,
        _inter: usize,
        _routes: &[Vec<(usize, f32)>],
        _dev: &DeviceWeight,
        _y: &mut [f32],
    ) -> bool {
        false
    }
    /// Whether [`Backend::decode_plan`] can return a plan at all (the start-up banner says where
    /// decoding runs).
    fn decodes(&self) -> bool {
        false
    }
    /// Whether individual matmuls can run on the device during host-driven generation.
    /// This does not imply that a whole-token [`Backend::decode_plan`] is available.
    fn hybrid_decode(&self) -> bool {
        false
    }
    /// Bytes the device can keep resident for this process without losing performance (Metal's
    /// `recommendedMaxWorkingSetSize`), when known: the GPU-resident weights of a streamed model
    /// and its read-ahead window must fit in it.
    fn working_set(&self) -> Option<u64> {
        None
    }
    /// `(free, total)` bytes of the device's own memory, when it has some (a discrete GPU) and
    /// says: what loading another model can still put there.
    fn device_memory(&self) -> Option<(u64, u64)> {
        None
    }
    /// The device memory's bandwidth as this process times it, GB/s: copies between two device
    /// buffers (each byte read once and written once), the best of a few rounds. A fraction of
    /// a second; it competes with what else runs on the device, so it is for a moment nothing
    /// else does (a server's start, in the background). None: the backend does not measure it,
    /// or could not (no memory to spare for the buffers).
    fn measure_bandwidth(&self) -> Option<f64> {
        None
    }
    /// Bytes of device memory this process has allocated through the backend (Metal's
    /// `currentAllocatedSize`), when it says: the server's status page.
    fn allocated_memory(&self) -> Option<u64> {
        None
    }
    /// What the device and the backend's use of it are, a line each, for a report someone
    /// sends when the device gives wrong results (`oxinfer doctor`): the device's limits, which
    /// kernels and which memory arrangements this process took. Empty by default.
    fn diagnostics(&self) -> Vec<String> {
        Vec::new()
    }
    /// Whether checkpoints are better mapped from their files than read into memory: the device
    /// keeps a copy of every weight it uses in memory it shares with the host (a unified-memory
    /// CUDA device), so the host's own copy would hold the same physical memory a second time,
    /// where a mapped file's pages are given back when something else needs them.
    fn prefers_mapped_weights(&self) -> bool {
        false
    }
    /// Whether this backend's plain decoding outruns speculative decoding (whose drafts run on the
    /// CPU): the speculative defaults (MTP, DSpark drafts) then give way to plain decoding; asking
    /// for them explicitly still uses them.
    fn prefers_plain_decode(&self) -> bool {
        false
    }
    /// Whether a one-token step here is bound by the read of the weights, which a multi-token
    /// step reads once for its tokens (CUDA on a unified-memory device): speculative
    /// verification is then priced with a table of its own ([`crate::spec_cost`]).
    fn steps_bound_by_reads(&self) -> bool {
        false
    }
    /// Whether a pass of several tokens costs this device most of its tokens in one-token steps
    /// for a model whose tokens share little of a pass (routed experts): a draft model that is a
    /// default only where verification passes are cheap ([`crate::dspark::ByDefault::Device`],
    /// Inkling-2's drafter) is then not one; asking for it still uses it. See
    /// [`metal_passes_cost_steps`].
    fn passes_cost_steps(&self) -> bool {
        false
    }
    /// Whether a Qwen3.5 / 3.8 MTP layer drafts on the device (its layer and the shared LM head
    /// as a one-token decode plan, `crate::qwen_mtp`) rather than on the CPU: where it was
    /// measured faster. The MTP default then holds even where [`Self::prefers_plain_decode`].
    fn drafts_mtp_on_device(&self) -> bool {
        false
    }
    /// Compiles a single-token decode graph (see [`decode`]); None when the backend cannot run
    /// some op or weight of it (the model then decodes on the CPU).
    fn decode_plan<'s>(&'s self, _g: &decode::Graph) -> Option<Box<dyn decode::DecodePlan + 's>> {
        None
    }
    /// Compiles a decode graph for steps of up to `tokens` tokens (speculative verification;
    /// see [`decode::DecodePlan::tokens`]); None when the backend cannot.
    fn decode_plan_multi<'s>(&'s self, _g: &decode::Graph, _tokens: usize) -> Option<Box<dyn decode::DecodePlan + 's>> {
        None
    }
    /// [`Backend::decode_plan_multi`] for "fast verification": the multi-token steps may use
    /// batched kernels whose arithmetic differs from the single-token kernels' (a token's results
    /// then depend on the batch in rounding), for speed. Backends without such kernels give the
    /// exact plan.
    fn decode_plan_multi_fast<'s>(&'s self, g: &decode::Graph, tokens: usize) -> Option<Box<dyn decode::DecodePlan + 's>> {
        self.decode_plan_multi(g, tokens)
    }
    /// [`Backend::decode_plan_multi_fast`] for a pass whose rounding nothing depends on (a
    /// draft model's block, which the target verifies), as fast as the backend has it whatever
    /// it prefers for verification: CUDA's GEMMs for every matmul, which read each weight once
    /// for all the rows (the exact sweeps take 8 tokens a launch). By default the fast plan.
    fn decode_plan_multi_draft<'s>(&'s self, g: &decode::Graph, tokens: usize) -> Option<Box<dyn decode::DecodePlan + 's>> {
        self.decode_plan_multi_fast(g, tokens)
    }
    /// From how many rows (or tokens) of a step on this backend's fast multi-token plans
    /// ([`Backend::decode_plan_multi_fast`]) outrun the exact ones by enough to be the default
    /// for batched rows ([`crate::batch::fast_for`]: no `batch_fast` needed) and to price
    /// speculative verification with a table of their own ([`crate::spec_cost`]). None: no such
    /// preference (batched rows are exact unless asked otherwise), which is every backend's
    /// default.
    fn fast_rows_from(&self) -> Option<usize> {
        None
    }
    /// Glimmer can take at least sixteen independent rows. GB10 requires
    /// unquantized MLP inputs. Metal also handles quantized NVFP4 inputs.
    fn wide_glimmer_rows(&self, _kind: crate::ggml::GgmlType) -> bool {
        false
    }
    /// Whether a dense GGUF projection in an exact Qwen plan can read
    /// its weights once across sixteen independent rows. Selected formats
    /// with aligned input widths also have 32-row kernels on GB10.
    fn wide_ggml_rows(&self, _kind: crate::ggml::GgmlType) -> bool {
        false
    }
    /// Use wider plans for independent rows of exact Qwen4 decoding
    /// and split Qwen4 logits across the host pool from four rows on.
    /// Also take up to 16 rows of resident Qwen3.5 MoE with Gated DeltaNet
    /// and MiniCPM5 with sigmoid routing. Metal also takes plain attention stacks.
    fn wide_qwen4_rows(&self) -> bool {
        false
    }
    /// An exact plan for independent sessions beyond the verification
    /// width. Only [`decode::DecodePlan::step_rows`] and
    /// [`decode::DecodePlan::step_rows_capture`] take these rows.
    fn decode_plan_rows<'s>(&'s self, _g: &decode::Graph, _rows: usize) -> Option<Box<dyn decode::DecodePlan + 's>> {
        None
    }
    /// Compiles a decode graph as a prefill plan: steps of up to `tokens` tokens (at least; the
    /// plan may round up, see [`decode::DecodePlan::tokens`]) on batched kernels, the
    /// activations kept on the device for the whole step. Its results differ from one-token
    /// steps in rounding. None when the backend cannot.
    fn decode_plan_prefill<'s>(&'s self, _g: &decode::Graph, _tokens: usize) -> Option<Box<dyn decode::DecodePlan + 's>> {
        None
    }
    /// Cumulative timing summary for `--profile`.
    fn stats(&self) -> Option<String> {
        None
    }
    /// The backend as its concrete type, for model code that runs kernels of its own on it
    /// (Inkling-2's CUDA and Metal engines). None by default.
    fn as_any(&self) -> Option<&dyn std::any::Any> {
        None
    }
}

static ACTIVE: OnceLock<Option<Box<dyn Backend>>> = OnceLock::new();

/// What [`warn`] recorded: reasons this process runs slower than its hardware allows.
static WARNINGS: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// Records that the process runs in a degraded mode (the matrix-unit kernels failed to compile,
/// a GPU kernel's pipeline could not be built, the GPU backend failed to start and the CPU took
/// over...): printed to stderr at once as a `WARNING` line (the CLI's and the server's log), and
/// kept for [`warnings`], which the server reports (`GET /health`, `"degraded"` / `"warnings"`)
/// and the C API returns (`oxi_warnings`). The same message is recorded once.
pub fn warn(msg: impl Into<String>) {
    let msg = msg.into();
    let mut w = WARNINGS.lock().unwrap_or_else(|e| e.into_inner());
    if !w.contains(&msg) {
        eprintln!("[WARNING: {msg}]");
        w.push(msg);
    }
}

/// The first words of [`pass_lost`]'s panic: what a server reads to name the error
/// (`gpu_pass_failed`) and to start the session over.
pub const PASS_LOST: &str = "gpu: a pass failed on the device part of the way";

/// Ends the request (a panic the server turns into the request's error, `gpu_pass_failed`;
/// the command line ends with it) whose pass the device failed part of the way where the
/// session cannot be put back as it was before the pass: `what` says which state was lost
/// (recurrent states updated in place with no copy of them from before, a prompt pass longer
/// than the positions the device's rings keep). The reply must not go on from a state that is
/// part of one pass and part of another: an error the client can send again (the session
/// starts over, [`crate::engine::PoolGuard`]) rather than text computed from it. Recorded as a
/// degraded-mode warning too ([`warn`]).
pub fn pass_lost(what: &str) -> ! {
    let msg = format!(
        "{PASS_LOST} and {what}: the request ends here rather than go on from a state that is part of one pass and part \
         of another; the conversation starts over at the next request (docs/platforms.md, Metal failures)"
    );
    warn(msg.clone());
    panic!("{msg}");
}

/// The degraded-mode warnings recorded so far ([`warn`]), oldest first.
pub fn warnings() -> Vec<String> {
    WARNINGS.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Whether any degraded-mode warning was recorded ([`warnings`] is not empty).
pub fn degraded() -> bool {
    !WARNINGS.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
}

/// Process-wide switches: 0 = unset (environment default), 1 = on, 2 = off.
static EXACT: AtomicU8 = AtomicU8::new(0);
static PROFILE: AtomicU8 = AtomicU8::new(0);
static MOE: AtomicU8 = AtomicU8::new(0);
static DECODE: AtomicU8 = AtomicU8::new(0);
static CHAIN: AtomicU8 = AtomicU8::new(0);
static KV_HALF: AtomicU8 = AtomicU8::new(0);

fn switch(a: &AtomicU8, env: &'static OnceLock<Option<String>>, var: &str, on_env: fn(&str) -> bool, default: bool) -> bool {
    match a.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => env.get_or_init(|| std::env::var(var).ok()).as_deref().map_or(default, on_env),
    }
}

/// Keeps GPU matmuls bit-identical to the CPU: no reduced-precision matrix units (Metal on
/// M5/A19 converts inputs to half with f32 accumulation, a KL divergence of 1e-7 to 1e-3 from
/// the CPU). Process-wide, takes effect on the next dispatch: every thread's, a server's other
/// requests included (the MAGI-2 CUDA session declines while it is on). For one part of one
/// request (a text encoder's pass) use [`exact_here`], which leaves the other
/// threads alone. Default: off, or `OXINFER_METAL_MMA=0`.
pub fn set_exact(on: bool) {
    EXACT.store(if on { 1 } else { 2 }, Ordering::Relaxed);
}

/// Times the stages of the whole-pass device plans that have a profile (CUDA's FLUX passes):
/// each stage then waits for the device, which costs a little, and [`Backend::stats`] reports the
/// time per stage (the image CLI's `--profile`). Process-wide. Default: off, or
/// `OXINFER_GPU_PROFILE=1`.
pub fn set_profiling(on: bool) {
    PROFILE.store(if on { 1 } else { 2 }, Ordering::Relaxed);
}

/// See [`set_profiling`].
pub fn profiling() -> bool {
    static ENV: OnceLock<Option<String>> = OnceLock::new();
    switch(&PROFILE, &ENV, "OXINFER_GPU_PROFILE", |v| v != "0", false)
}

/// Keeps attention in f32 on the GPU (f32 operands on the matrix units where the GPU has them)
/// while the matmuls may still use half-precision operands: for models whose attention logits
/// are large (Qwen-Image's run into the thousands, where half-precision queries and keys move the
/// softmax visibly). Process-wide. Default: off.
/// Returns the previous setting.
pub fn set_exact_attention(on: bool) -> bool {
    EXACT_ATTN.swap(on, Ordering::Relaxed)
}

/// See [`set_exact_attention`] (also on with [`exact`]).
pub fn exact_attention() -> bool {
    EXACT_ATTN.load(Ordering::Relaxed) || exact()
}

static EXACT_ATTN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// [`set_exact`] when it was called (or `OXINFER_METAL_MMA` set), else None: for backends whose
/// default is the exact path.
pub fn exact_forced() -> Option<bool> {
    match EXACT.load(Ordering::Relaxed) {
        1 => Some(true),
        2 => Some(false),
        _ => std::env::var("OXINFER_METAL_MMA").ok().map(|v| v == "0"),
    }
}

/// [`set_exact`]'s setting as it stands (None: never set, the environment's default), to put
/// back with [`restore_exact`] after a part that needs exact matmuls. Saving [`exact`] and
/// putting it back with [`set_exact`] turns "never set" into "off": a backend whose default is
/// the exact path then leaves it for the rest of the process (Inkling-2's CUDA prefill GEMMs
/// took f16 operands after a Qwen-Image edit until December 26, and the Inkling-2 kernel tests
/// failed in a full test run when the Qwen-Image tiny pipeline test had run before them).
pub fn exact_setting() -> Option<bool> {
    match EXACT.load(Ordering::Relaxed) {
        1 => Some(true),
        2 => Some(false),
        _ => None,
    }
}

/// Puts back a setting from [`exact_setting`].
pub fn restore_exact(setting: Option<bool>) {
    EXACT.store(
        match setting {
            Some(true) => 1,
            Some(false) => 2,
            None => 0,
        },
        Ordering::Relaxed,
    );
}

/// See [`set_exact`] and [`exact_here`].
pub fn exact() -> bool {
    static ENV: OnceLock<Option<String>> = OnceLock::new();
    if EXACT_HERE.with(|c| c.get()) {
        return true;
    }
    // Tests: a GPU test's thread ([`with_test_gpu`]) does not see the process-wide setting that
    // another test running beside it switches on for a while (OmniGen2's and Step1X-Edit's
    // pipelines; Qwen-Image's take [`exact_here`]), only the environment's.
    #[cfg(test)]
    if TEST_GPU_HERE.with(|c| c.get()) {
        return std::env::var("OXINFER_METAL_MMA").is_ok_and(|v| v == "0");
    }
    switch(&EXACT, &ENV, "OXINFER_METAL_MMA", |v| v == "0", false)
}

thread_local! {
    static EXACT_HERE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f` with [`exact`] on for the matmuls this thread dispatches, whatever [`set_exact`]
/// says and without changing it for other threads (a server's other requests): for a part of
/// a model that half-precision operands move visibly, such as a vision tower whose every layer
/// adds their rounding to the residual.
pub fn exact_here<R>(f: impl FnOnce() -> R) -> R {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            EXACT_HERE.with(|c| c.set(self.0));
        }
    }
    let _reset = Reset(EXACT_HERE.with(|c| c.replace(true)));
    f()
}

/// [`exact_here`] as a scope: on (when `on`) until the value is dropped.
pub(crate) fn exact_scope(on: bool) -> ExactScope {
    ExactScope(on.then(|| EXACT_HERE.with(|c| c.replace(true))))
}

/// See [`exact_scope`].
pub(crate) struct ExactScope(Option<bool>);

impl Drop for ExactScope {
    fn drop(&mut self) {
        if let Some(was) = self.0 {
            EXACT_HERE.with(|c| c.set(was));
        }
    }
}

/// Runs MoE expert matmuls on the GPU when the backend can (prefill). Process-wide; affects
/// models loaded afterwards. Default: on, or `OXINFER_METAL_MOE=0` for off.
pub fn set_moe_offload(on: bool) {
    MOE.store(if on { 1 } else { 2 }, Ordering::Relaxed);
}

/// See [`set_moe_offload`].
pub fn moe_offload() -> bool {
    static ENV: OnceLock<Option<String>> = OnceLock::new();
    switch(&MOE, &ENV, "OXINFER_METAL_MOE", |v| v != "0", true)
}

/// Runs single-token decode steps entirely on the GPU (one submission per token) for the model
/// families and weight formats the backend supports; prefill, speculative verification and
/// anything unsupported stay where they were. Process-wide, read when a decode step starts.
/// None restores the default (on, or `OXINFER_GPU_DECODE=0|1`).
pub fn set_decode(on: Option<bool>) {
    DECODE.store(
        match on {
            Some(true) => 1,
            Some(false) => 2,
            None => 0,
        },
        Ordering::Relaxed,
    );
}

/// See [`set_decode`].
pub fn decode_enabled() -> bool {
    static ENV: OnceLock<Option<String>> = OnceLock::new();
    switch(&DECODE, &ENV, "OXINFER_GPU_DECODE", |v| v != "0", true)
}

/// Compiling extra pipelines and populating a second KV cache may cost more than
/// they save on a very short, one-shot job. GB10 is the integrated GPU on which
/// whole steps have measured faster (docs/performance-vulkan.md).
pub(crate) fn vulkan_plan(discrete: bool, integrated: bool, name: &str, mode: Option<&str>, limit: Option<usize>) -> bool {
    match mode {
        Some("1") => true,
        Some("0") => false,
        _ => (discrete || integrated && name == "NVIDIA GB10") && limit.is_none_or(|n| n > 8),
    }
}

/// Chains greedy decoding on the device: where a model decodes whole tokens on the GPU, each
/// pass ends with the argmax of its logits and the next pass starts from that token's embedding
/// row, both computed on the device, so the next pass is queued while the host reads a token
/// (plain greedy decoding, the plain rounds of prompt lookup and DSpark). The tokens are those of
/// the host's argmax, bit for bit. Process-wide, read when a reply starts. None restores the
/// default (on, or `OXINFER_GPU_CHAIN=0|1`).
pub fn set_decode_chain(on: Option<bool>) {
    CHAIN.store(
        match on {
            Some(true) => 1,
            Some(false) => 2,
            None => 0,
        },
        Ordering::Relaxed,
    );
}

/// See [`set_decode_chain`].
pub fn decode_chain_enabled() -> bool {
    static ENV: OnceLock<Option<String>> = OnceLock::new();
    switch(&CHAIN, &ENV, "OXINFER_GPU_CHAIN", |v| v != "0", true)
}

/// Keeps the device's copies of the attention caches as half-precision rows (`true`, the default)
/// or f32 ones (`false`), where whole-pass GPU plans run (Metal with matrix units: decoding,
/// verification and prefill plans; CUDA: every decode, batched-rows, chain, verification and
/// prefill plan, not with [`exact_attention`] or [`exact`]; QSA caches stay f32 on both). Half
/// rows halve the device's memory for the caches and the attention's memory traffic at long
/// contexts, as llama.cpp's f16 cache; the host's caches are then half too unless `kv_cache`
/// says otherwise ([`host_kv_half`]: the same rounded rows). Within either setting, batched rows,
/// chains and multi-token passes give the one-token steps' bits. Process-wide, read when a
/// model builds its plans. None restores the default (on, or `OXINFER_GPU_KV=f32|f16|q8`).
/// [`set_kv_fmt`] also takes q8.
pub fn set_kv_half(on: Option<bool>) {
    KV_HALF.store(
        match on {
            Some(true) => 1,
            Some(false) => 2,
            None => 0,
        },
        Ordering::Relaxed,
    );
}

/// [`set_kv_half`] with a format: f32, f16, or q8 (`gpu_kv=q8`: CUDA's and Metal's copies hold q8
/// head rows, int8 codes with a half scale per 32 values, `crate::kv_q8`, a little over half the
/// bytes of half rows, on Metal also on GPUs without matrix units; caches of head rows that are
/// not whole blocks of 32 keep half rows, f32 ones on Metal without matrix units). Opt-in: see
/// docs/performance.md. None restores the default (f16, or `OXINFER_GPU_KV`).
pub fn set_kv_fmt(fmt: Option<crate::inkling::KvCache>) {
    KV_HALF.store(
        match fmt {
            Some(crate::inkling::KvCache::F32) => 2,
            Some(crate::inkling::KvCache::Q8) => 3,
            Some(_) => 1,
            None => 0,
        },
        Ordering::Relaxed,
    );
}

/// Whether the device copies' format was asked for ([`set_kv_fmt`], [`set_kv_half`] or
/// `OXINFER_GPU_KV`) rather than left to its default.
pub fn kv_fmt_explicit() -> bool {
    KV_HALF.load(Ordering::Relaxed) != 0 || std::env::var_os("OXINFER_GPU_KV").is_some()
}

/// The device copies' format [`set_kv_fmt`] asks for (before a backend's own limits).
pub fn kv_fmt() -> crate::inkling::KvCache {
    use crate::inkling::KvCache;
    static ENV: OnceLock<Option<String>> = OnceLock::new();
    match KV_HALF.load(Ordering::Relaxed) {
        1 => KvCache::F16,
        2 => KvCache::F32,
        3 => KvCache::Q8,
        _ => match ENV.get_or_init(|| std::env::var("OXINFER_GPU_KV").ok()).as_deref() {
            Some("f32") => KvCache::F32,
            Some("q8") | Some("q8_0") => KvCache::Q8,
            _ => KvCache::F16,
        },
    }
}

/// Copies the routed experts of quantized GGUF checkpoints into a tiled layout for the GPU
/// (Metal: each band of 64 rows stored block column by block column, so that a grouped GEMM
/// tile reads each K step's weights as one run of memory; the same values, so the same
/// results). The copies are made when a model builds its first decode or prefill plan, once per
/// model, and both the prefill GEMMs and the decode kernels read them; the checkpoint's experts
/// are then let go (their pages dropped from memory when mapped from the file, read again from
/// it if a CPU path needs them), so the experts take their memory once. Experts read into memory
/// (not mapped) stay: their copies take as much memory again. Forced on, the per-layer MoE
/// uploads of models without plans make copies too (for their GEMMs, beside the experts).
/// `Some(true)`: always (also on GPUs without matrix units); `Some(false)`: never; None (the
/// default, or `OXINFER_GPU_EXPERT_TILES=0|1`): on GPUs with matrix units, not where the OS
/// limits an app's memory (iOS), and for experts read into memory while the copies stay within
/// a quarter of the machine's memory. Not for streamed models. Process-wide, read when a model
/// builds its plans.
pub fn set_expert_tiles(on: Option<bool>) {
    EXPERT_TILES.store(
        match on {
            Some(true) => 1,
            Some(false) => 2,
            None => 0,
        },
        Ordering::Relaxed,
    );
}

/// See [`set_expert_tiles`] (None: automatic).
pub fn expert_tiles() -> Option<bool> {
    match EXPERT_TILES.load(Ordering::Relaxed) {
        1 => Some(true),
        2 => Some(false),
        // (Read as each model builds its plans, so that `pf_ab` can compare.)
        _ => std::env::var("OXINFER_GPU_EXPERT_TILES").ok().map(|v| v != "0"),
    }
}

static EXPERT_TILES: AtomicU8 = AtomicU8::new(0);

/// When a plan build that makes the experts' tiled copies ([`set_expert_tiles`]) gives the
/// checkpoint's experts back. `Some(true)`: once the plan is built, holding up to an eighth of
/// the machine's memory meanwhile (the first prompt's first token 0.15-1.3 s sooner on MoE
/// GGUFs, as the releases no longer contend with the build for the memory map's lock; the price
/// is the peak footprint while the build lasts, e.g. Nemotron-3.5 Lightning Q4_0 21.9 -> 36.9
/// GB). `Some(false)`: layer by layer as the copies are made (the lower peak). None (the
/// default): held only while the system's free memory ([`crate::platform::free_memory`]) stays
/// above a quarter of the machine's after the layer's copies, else given back at once (and so
/// layer by layer where the free memory is not known). Process-wide, read as a model builds its
/// plans. See [`crate::safetensors::release_copied_later`].
pub fn set_defer_expert_release(on: Option<bool>) {
    DEFER_EXPERT_RELEASE.store(
        match on {
            Some(true) => 1,
            Some(false) => 2,
            None => 0,
        },
        Ordering::Relaxed,
    );
}

/// See [`set_defer_expert_release`] (None: automatic).
pub fn defer_expert_release() -> Option<bool> {
    match DEFER_EXPERT_RELEASE.load(Ordering::Relaxed) {
        1 => Some(true),
        2 => Some(false),
        _ => None,
    }
}

static DEFER_EXPERT_RELEASE: AtomicU8 = AtomicU8::new(0);

/// Whether the host's attention caches of a new session are half by default (no `kv_cache`
/// set): when the active backend's device copies are half ([`Backend::kv_half_copies`]), whose
/// kernels round every key and value to half as they write them. The host's rows then hold the
/// device's bits (rounded alike: to nearest even, clamped to half's range) in half the memory;
/// they go up to a half copy as they are, and come down as they are (Metal) or as the step's
/// f32 rows rounded on the host (CUDA). f32 with [`exact_attention`] or `gpu_kv=f32`, without
/// device decoding ([`decode_enabled`]: no copies) and without a GPU; a model's sessions ask
/// [`session_kv_half`], f32 too where that model's steps stay on the host.
/// Inside [`on_cpu_alike`]: the device's answer, taken as the scope began. (True too where the
/// copies are q8: see [`host_kv_fmt`].)
pub fn host_kv_half() -> bool {
    host_kv_fmt() != crate::inkling::KvCache::F32
}

/// [`host_kv_half`] as a format: q8 where the device's copies are q8
/// ([`Backend::kv_q8_copies`]: the host quantizes the steps' f32 rows as the kernels do, so it
/// holds the device's bits), else f16 or f32 as [`host_kv_half`] says.
pub fn host_kv_fmt() -> crate::inkling::KvCache {
    use crate::inkling::KvCache;
    KV_HALF_HERE.with(|c| c.get()).unwrap_or_else(|| {
        let be = if decode_enabled() { active() } else { None };
        match be {
            Some(b) if b.kv_q8_copies() => KvCache::Q8,
            Some(b) if b.kv_half_copies() => KvCache::F16,
            _ => KvCache::F32,
        }
    })
}

/// [`host_kv_half`] for a new session of a model whose attention has device copies only where
/// `device` says so (its steps decode on the device: not a streamed model decoding on the CPU,
/// nor one kept on the host, nor one whose decode plan cannot be built). Without them the
/// host's rows are the attention's only ones and stay f32: the CPU's steps of half caches
/// round every key and value for nothing the device reads. Inside [`on_cpu_alike`]: the
/// scope's answer, `device` not asked (the comparison's other half had the device's copies).
pub fn session_kv_half(device: impl FnOnce() -> bool) -> bool {
    session_kv_fmt(device) != crate::inkling::KvCache::F32
}

/// [`session_kv_half`] as a format ([`host_kv_fmt`]'s, or f32).
pub fn session_kv_fmt(device: impl FnOnce() -> bool) -> crate::inkling::KvCache {
    match KV_HALF_HERE.with(|c| c.get()) {
        Some(f) => f,
        None => match host_kv_fmt() {
            crate::inkling::KvCache::F32 => crate::inkling::KvCache::F32,
            f if device() => f,
            _ => crate::inkling::KvCache::F32,
        },
    }
}

thread_local! {
    /// [`host_kv_fmt`] for this thread's new sessions, set by [`on_cpu_alike`].
    static KV_HALF_HERE: std::cell::Cell<Option<crate::inkling::KvCache>> = const { std::cell::Cell::new(None) };
}

/// [`on_cpu`] whose new sessions keep the caches' precision the device's would have
/// ([`host_kv_fmt`] as it is outside): the CPU's half of a comparison with the device
/// (`crate::devcheck`). Half caches round every key and value, so that sessions of the two
/// precisions differ by that rounding, and a routed model's choice of experts or a quantizer
/// of activations turns it into other experts or codes: a sound device's one-token steps of the
/// tiny MiniCPM-5 MoE were 0.38 nats from f32 caches' on an RTX 5080, beyond the check's
/// tolerance, and the doctor said the device computed the model wrong.
pub fn on_cpu_alike<R>(f: impl FnOnce() -> R) -> R {
    struct Reset(Option<crate::inkling::KvCache>);
    impl Drop for Reset {
        fn drop(&mut self) {
            KV_HALF_HERE.with(|c| c.set(self.0));
        }
    }
    let fmt = host_kv_fmt();
    let _reset = Reset(KV_HALF_HERE.with(|c| c.replace(Some(fmt))));
    on_cpu(f)
}

/// See [`set_kv_half`].
pub fn kv_half_enabled() -> bool {
    kv_fmt() != crate::inkling::KvCache::F32
}

/// Bytes of a position's keys (or values) of `n_kv` heads of `hd` in the device copies the plans
/// built now keep ([`kv_fmt`]; q8 only on a backend with q8 copies, else half rows).
pub(crate) fn kv_copy_row_bytes(n_kv: usize, hd: usize) -> usize {
    use crate::inkling::KvCache;
    let fmt = match kv_fmt() {
        KvCache::Q8 if !active().is_some_and(|b| b.kv_q8_copies()) => KvCache::F16,
        f => f,
    };
    crate::model::kv_row_bytes(fmt, n_kv, hd)
}

/// Whether `gpu_kv=q8` ([`set_kv_fmt`]) asks for q8 device copies.
pub fn kv_q8_enabled() -> bool {
    kv_fmt() == crate::inkling::KvCache::Q8
}

/// Decodes on the device also when the weights stream from storage (`crate::stream`): the
/// resident layers stay wrapped, every other layer is wrapped per pass as it arrives and dropped
/// after (see `crate::gpu::decode::Graph::units`). Process-wide, read when a model builds its
/// plans. None restores the default (auto: dense models decode on the GPU, models with on-demand
/// experts measure both and keep the faster, see [`decode::DeviceChoice`]; or
/// `OXINFER_STREAM_GPU=0|1`); without device decoding ([`decode_enabled`]) streamed models decode
/// on the CPU either way.
pub fn set_stream_decode(on: Option<bool>) {
    STREAM_DECODE.store(
        match on {
            Some(true) => 1,
            Some(false) => 2,
            None => 0,
        },
        Ordering::Relaxed,
    );
}

/// See [`set_stream_decode`].
pub fn stream_decode_enabled() -> bool {
    static ENV: OnceLock<Option<String>> = OnceLock::new();
    decode_enabled() && switch(&STREAM_DECODE, &ENV, "OXINFER_STREAM_GPU", |v| v != "0", true)
}

/// [`set_stream_decode`] when set (or `OXINFER_STREAM_GPU`); None: the default, where models
/// with on-demand experts measure both and keep the faster
/// ([`decode::DeviceChoice`]).
pub fn stream_decode_forced() -> Option<bool> {
    match STREAM_DECODE.load(Ordering::Relaxed) {
        1 => Some(true),
        2 => Some(false),
        _ => std::env::var("OXINFER_STREAM_GPU").ok().map(|v| v != "0"),
    }
}

static STREAM_DECODE: AtomicU8 = AtomicU8::new(0);

/// Layers ahead whose experts a streamed GPU decode predicts while experts miss (DeepSeek V4.1 on
/// Metal: each layer also runs the routers of the next `n` layers on its own input, and the
/// experts they choose that are not in memory are read with the misses, so the next layers do not
/// miss them). 0 turns it off; None restores the default (2, or `OXINFER_DS41_PREDICT`, which
/// overrides any setting). Process-wide, read when a model builds its decode plan; at most 4.
/// The default predicts only while the streamer's part cache has room for a step's experts: in
/// a full one every expert read on a prediction puts another out (see
/// [`stream_predict_chosen`]); a count given here or by the variable predicts always.
pub fn set_stream_predict(layers: Option<usize>) {
    STREAM_PREDICT.store(layers.map_or(usize::MAX, |n| n.min(STREAM_PREDICT_MAX)), Ordering::Relaxed);
}

/// See [`set_stream_predict`].
pub fn stream_predict() -> usize {
    if let Some(n) = std::env::var("OXINFER_DS41_PREDICT")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
    {
        return n.min(STREAM_PREDICT_MAX);
    }
    match STREAM_PREDICT.load(Ordering::Relaxed) {
        usize::MAX => 2,
        n => n,
    }
}

/// Whether [`stream_predict`]'s count was asked for ([`set_stream_predict`] with a count, or
/// `OXINFER_DS41_PREDICT`) rather than the default.
pub fn stream_predict_chosen() -> bool {
    STREAM_PREDICT.load(Ordering::Relaxed) != usize::MAX
        || std::env::var("OXINFER_DS41_PREDICT").is_ok_and(|v| v.trim().parse::<usize>().is_ok())
}

/// The most layers [`set_stream_predict`] takes.
pub const STREAM_PREDICT_MAX: usize = 4;

static STREAM_PREDICT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(usize::MAX);

/// True when the active backend decodes on the device and prefers plain decoding there (see
/// [`Backend::prefers_plain_decode`]).
pub fn plain_decode_preferred() -> bool {
    decode_enabled() && active().is_some_and(|b| b.decodes() && b.prefers_plain_decode())
}

/// Whether a CUDA device prefers plain decoding ([`Backend::prefers_plain_decode`]), by whether
/// its memory is the host's (`integrated`): a discrete card does, a unified-memory device does
/// not. `OXINFER_CUDA_PLAIN_DECODE=1` / `0`: preferred / not, whatever the device. Also what
/// is expected of a device before its backend starts ([`crate::dspark::Decodes::expected`]).
pub fn cuda_prefers_plain_decode(integrated: bool) -> bool {
    match std::env::var("OXINFER_CUDA_PLAIN_DECODE").as_deref() {
        Ok("1") => true,
        Ok("0") => false,
        _ => !integrated,
    }
}

/// True when the active backend decodes on the device and its passes of several tokens cost
/// most of their tokens in steps ([`Backend::passes_cost_steps`]).
pub fn passes_cost_steps() -> bool {
    decode_enabled() && active().is_some_and(|b| b.decodes() && b.passes_cost_steps())
}

/// Whether an Apple GPU of this Metal name (`Apple M3 Ultra`, `Apple A17 Pro GPU`) is of the
/// first generations (M1 to M3, A14 to A17), the class some decode kernels are tuned for apart
/// from the M4 / M5 and later ones (and any GPU not recognized). `OXINFER_METAL_TUNE=m3` / `m5`
/// says otherwise.
pub fn metal_early_gpu(name: &str) -> bool {
    match std::env::var("OXINFER_METAL_TUNE").as_deref() {
        Ok("m3") => return true,
        Ok("m5") => return false,
        _ => {}
    }
    // The chip's generation: the number after "M" (M1-M3) or "A" (A14-A17) in the name.
    let generation = |p: char| {
        name.split_whitespace().find_map(|w| {
            let n = w.strip_prefix(p)?;
            let d: String = n.chars().take_while(|c| c.is_ascii_digit()).collect();
            d.parse::<u32>().ok().filter(|_| d.len() == n.len())
        })
    };
    matches!((generation('M'), generation('A')), (Some(1..=3), _) | (_, Some(14..=17)))
}

/// Whether a Metal device of this name has [`Backend::passes_cost_steps`], told before its
/// backend starts ([`crate::dspark::Decodes::expected`]): the GPUs of M1 to M3 and A14 to A17
/// ([`metal_early_gpu`]). Measured on an M3 Ultra with Inkling-2-Mini at 4 bits
/// (`AtomicChat/Inkling-2-Mini-GGUF:AD-Q4_K`): a one-token step takes 11.3 ms and a verification
/// pass of 4 tokens 32 ms, so 3 drafts a round decode at 49-57 tok/s against 87-89 plain and
/// the cost-aware rounds at 82-87; on an M5 Max a 4-token pass costs 1.6 to 2 steps and the
/// drafter gains on code (docs/inkling.md).
pub fn metal_passes_cost_steps(name: &str) -> bool {
    metal_early_gpu(name)
}

/// Whether MTP drafts run on the device ([`Backend::drafts_mtp_on_device`]; `OXINFER_MTP_GPU=1`
/// / `0` forces it on / off wherever decode steps run on a device).
pub fn mtp_on_device() -> bool {
    static ENV: OnceLock<Option<bool>> = OnceLock::new();
    let env = *ENV.get_or_init(|| std::env::var("OXINFER_MTP_GPU").ok().map(|v| v != "0"));
    decode_enabled() && active().is_some_and(|b| b.decodes() && env.unwrap_or_else(|| b.drafts_mtp_on_device()))
}

/// Installs the backend for this process (call once, before loading models).
pub fn install(b: Option<Box<dyn Backend>>) {
    let _ = ACTIVE.set(b);
}

thread_local! {
    /// [`rows_as`]'s: the rows of the pass and the rows its products are asked as.
    static ROWS_AS: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
}

/// Runs `f`, a pass over `total` rows of several sessions, with its products over all the
/// rows asked of the device as those of a pass of `t` rows ([`asked_rows`]): whether a
/// matrix goes to the device ([`Backend::wants`]) follows from the rows of a pass, and each
/// session's rows must go where its own pass of `t` rows sends them. A product over one
/// session's rows (fewer than `total`) is asked as what it is.
pub(crate) fn rows_as<R>(total: usize, t: usize, f: impl FnOnce() -> R) -> R {
    struct Back((usize, usize));
    impl Drop for Back {
        fn drop(&mut self) {
            ROWS_AS.with(|c| c.set(self.0));
        }
    }
    let _back = Back(ROWS_AS.with(|c| c.replace((total, t))));
    f()
}

/// The rows a product over `t` rows asks the device with ([`Backend::wants`]): `t`, or
/// inside [`rows_as`] on this thread, for a product over all the rows of its pass, the rows
/// it names.
pub(crate) fn asked_rows(t: usize) -> usize {
    match ROWS_AS.with(|c| c.get()) {
        (total, asked) if total == t && total > 0 => asked,
        _ => t,
    }
}

/// GB10 can share a tile of these weights across 32 sessions. Callers
/// also check [`Backend::wide_ggml_rows`] for the backend and its settings.
pub(crate) fn ggml_mma32(kind: crate::ggml::GgmlType, columns: usize) -> bool {
    use crate::ggml::GgmlType::{IQ4_XS, Q4_K, Q5_K, Q8_0};
    matches!(kind, Q4_K | Q5_K | Q8_0 | IQ4_XS) && columns >= 1024 && columns.is_multiple_of(512)
}

/// Whether a backend choice (possibly "none") was installed already.
pub fn initialized() -> bool {
    ACTIVE.get().is_some()
}

pub fn active() -> Option<&'static dyn Backend> {
    if CPU_ONLY.with(|c| c.get()) || DISTRUSTED.load(Ordering::Relaxed) {
        return None;
    }
    #[cfg(test)]
    if TEST_SCOPED.load(Ordering::Relaxed) && !TEST_GPU_HERE.with(|c| c.get()) {
        return None;
    }
    ACTIVE.get().and_then(|b| b.as_deref())
}

/// Tests: set by [`install_for_tests`]: the installed backend is active only inside
/// [`with_test_gpu`], so that the lib tests beside a GPU test keep running on the CPU.
#[cfg(test)]
static TEST_SCOPED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[cfg(test)]
thread_local! {
    static TEST_GPU_HERE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Tests: [`install`] for the process, the backend [`active`] only on a thread inside
/// [`with_test_gpu`] (when nothing was installed before: a backend installed with [`install`]
/// stays everyone's).
#[cfg(test)]
#[cfg_attr(
    not(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32")))),
    allow(dead_code)
)]
pub(crate) fn install_for_tests(b: Option<Box<dyn Backend>>) {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if ACTIVE.get().is_some() {
        return;
    }
    // (Scoped before it is visible, so that no other thread sees it active meanwhile.)
    TEST_SCOPED.store(true, Ordering::Relaxed);
    if ACTIVE.set(b).is_err() {
        // Someone else's backend, installed with `install` meanwhile: everyone's, as it was.
        TEST_SCOPED.store(false, Ordering::Relaxed);
    }
}

/// Tests: `f` with the backend of [`install_for_tests`] active on this thread.
#[cfg(test)]
#[cfg_attr(
    not(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32")))),
    allow(dead_code)
)]
pub(crate) fn with_test_gpu<R>(f: impl FnOnce() -> R) -> R {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            TEST_GPU_HERE.with(|c| c.set(self.0));
        }
    }
    let _reset = Reset(TEST_GPU_HERE.with(|c| c.replace(true)));
    f()
}

/// Whether this thread's passes are the CPU's whatever is installed: inside [`on_cpu`], or
/// after the device failed its check ([`distrust`]). For a model that holds its own device
/// engine and does not ask [`active`] at every pass (Inkling-2).
pub(crate) fn withheld() -> bool {
    CPU_ONLY.with(|c| c.get()) || DISTRUSTED.load(Ordering::Relaxed)
}

/// The installed backend whether or not it is still trusted ([`distrust`]): what the machine
/// has, for reports. [`active`] is what computes.
pub fn installed() -> Option<&'static dyn Backend> {
    ACTIVE.get().and_then(|b| b.as_deref())
}

/// Tests: the device reports its Nth, Mth... passes' command buffers from now on as failed
/// though they ran (Metal; nothing elsewhere).
#[doc(hidden)]
pub fn inject_failures(_at: &[usize]) {
    #[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64"))]
    crate::metal::decode::inject_failures(_at);
}

/// Tests: the device's passes return wrong hidden states, and the matrix products a host
/// pass sends it wrong results (Metal and CUDA; nothing elsewhere).
#[doc(hidden)]
pub fn inject_wrong(_on: bool) {
    #[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64"))]
    crate::metal::decode::inject_wrong(_on);
    #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
    crate::cuda::inject_wrong(_on);
}

/// How many passes of language models' decode plans the device ran in this process, where
/// the backend counts them (CUDA; None elsewhere): a model's pass over which it did not move
/// was computed on the host (no room on the card for the session's copies, a graph the
/// backend has no plan for), which [`crate::devcheck`] then has nothing to compare with.
pub fn device_passes() -> Option<u64> {
    #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
    if active().is_some_and(|b| b.name().starts_with("cuda")) {
        return Some(crate::cuda::decode_passes());
    }
    None
}

/// How many submissions of matrix products the device ran for host passes in this process,
/// where the backend counts them (CUDA; None elsewhere): what a family without a decode plan
/// sends the device of a prompt's long passes, which [`device_passes`] does not count.
pub fn device_products() -> Option<u64> {
    #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
    if active().is_some_and(|b| b.name().starts_with("cuda")) {
        return Some(crate::cuda::products());
    }
    None
}

/// Tests: how many passes and device products of language models Metal ran in this process,
/// by any path (a decode plan's steps, prompt passes, rows and chained passes; Inkling-2's
/// engine; DeepSeek V4.1's plan; a LookAtMyQuant pack's; the drafters'; the products a host
/// pass sends to the device). 0 elsewhere. What tells a check that compared the device from
/// one that compared the CPU with itself: the load's check reads it since December 2026
/// (`devcheck::device_work`; until then it compared whatever ran, and for a family whose
/// short passes are the host's that was the CPU twice).
#[doc(hidden)]
pub fn metal_passes() -> u64 {
    #[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64"))]
    return crate::metal::decode::passes();
    #[allow(unreachable_code)]
    0
}

/// Tests: whether the Metal device has the queue's residency sets (macOS 15 and a device with
/// the half GEMM kernels; `OXINFER_METAL_RESIDENCY=0` and the paravirtual GPU of macOS virtual
/// machines: none). What DeepSeek V4.1's decode plan needs (`metal::ds41::supported`): without
/// them that family's steps and rows are the host's, and a test holds it to that. False
/// elsewhere.
#[doc(hidden)]
pub fn metal_residency() -> bool {
    #[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64"))]
    return installed()
        .and_then(|b| b.as_any())
        .and_then(|a| a.downcast_ref::<crate::metal::MetalBackend>())
        .is_some_and(|b| b.has_residency());
    #[allow(unreachable_code)]
    false
}

/// Whether the device active on this thread is a Metal GPU without matrix units (M1 to M4, A14
/// to A18) whose matrix products round their operands to half precision all the same (the
/// kernels of the matrix units on SIMD-group matrices, which the prefill plans are written
/// for). There a family whose passes are plain products can take the float32 ones
/// ([`exact_here`]) when it measured them no slower. False elsewhere, and with
/// `OXINFER_METAL_MMA=0` (no half kernels at all).
pub fn metal_half_gemms_without_units() -> bool {
    #[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64"))]
    return active()
        .and_then(|b| b.as_any())
        .and_then(|a| a.downcast_ref::<crate::metal::MetalBackend>())
        .is_some_and(|b| b.half_gemms_without_units());
    #[allow(unreachable_code)]
    false
}

/// Tests: how many command buffers of language models' passes Metal has waited for since
/// [`inject_failures`] was last given a list that is not empty (the numbers it takes, so
/// `inject_failures(&[usize::MAX])` before a clean run counts that run's). 0 elsewhere.
#[doc(hidden)]
pub fn metal_waits() -> usize {
    #[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64"))]
    return crate::metal::decode::waits();
    #[allow(unreachable_code)]
    0
}

/// Tests: puts a device taken out of use ([`distrust`]) back in use.
#[doc(hidden)]
pub fn trust_again() {
    DISTRUSTED.store(false, Ordering::Relaxed);
}

/// Set by [`distrust`].
static DISTRUSTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Takes the device out of use for the rest of the process: [`active`] is None from now on, so
/// every model computes on the CPU, and `why` is recorded as a degraded-mode warning
/// ([`warn`]: stderr, `GET /health`, the Status view, `oxi_warnings`). For a device that was
/// caught giving wrong results ([`crate::devcheck`]): slow and right rather than fast and
/// wrong.
pub fn distrust(why: impl Into<String>) {
    DISTRUSTED.store(true, Ordering::Relaxed);
    warn(why);
}

/// The device a model computes on now, given the one it was loaded for (`loaded`: a
/// [`crate::engine::ModelInfo`]'s): a model loaded for the GPU before the GPU was taken out
/// of use ([`distrust`]: another model's load found it out) computes on the CPU since, and
/// what a server says of it (`/v1/models`, the Status view) must say so.
pub fn device_now(loaded: &str) -> String {
    match installed() {
        Some(b) if distrusted() && loaded.starts_with(b.name()) => format!("cpu ({} failed its self-check)", b.name()),
        _ => loaded.to_string(),
    }
}

/// Whether the device was taken out of use ([`distrust`]).
pub fn distrusted() -> bool {
    DISTRUSTED.load(Ordering::Relaxed)
}

thread_local! {
    static CPU_ONLY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static WEIGHT_VIEWS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f` with the weight uploads it makes on this thread allowed to be views of the host's
/// memory where the backend reads that in place (a unified-memory CUDA device: the mapped
/// file's pages locked and read by the kernels, no device copy; others copy as always). For
/// whole-pass sessions whose layers live as long as their model (LTX's transformer).
pub(crate) fn with_weight_views<R>(f: impl FnOnce() -> R) -> R {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            WEIGHT_VIEWS.with(|c| c.set(self.0));
        }
    }
    let _reset = Reset(WEIGHT_VIEWS.with(|c| c.replace(true)));
    f()
}

/// Whether this thread is inside [`with_weight_views`].
#[cfg_attr(
    not(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32")))),
    allow(dead_code)
)]
pub(crate) fn weight_views() -> bool {
    WEIGHT_VIEWS.with(|c| c.get())
}

/// Runs `f` as if no backend were active on this thread ([`active`] is None there): its
/// products on the CPU kernels in float32 (MiniMax-H3's text refiner beside a LoRA'd stack,
/// whose sampling amplifies the half-precision GPU products' rounding).
pub fn on_cpu<R>(f: impl FnOnce() -> R) -> R {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            CPU_ONLY.with(|c| c.set(self.0));
        }
    }
    let _reset = Reset(CPU_ONLY.with(|c| c.replace(true)));
    f()
}

/// [`on_cpu`] as a scope: on (when `on`) until the value is dropped.
pub(crate) fn cpu_scope(on: bool) -> CpuScope {
    CpuScope(on.then(|| CPU_ONLY.with(|c| c.replace(true))))
}

/// See [`cpu_scope`].
pub(crate) struct CpuScope(Option<bool>);

impl Drop for CpuScope {
    fn drop(&mut self) {
        if let Some(was) = self.0 {
            CPU_ONLY.with(|c| c.set(was));
        }
    }
}

thread_local! {
    static QUANT_ROWS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f` with this thread's [`Backend::matvec_rows`] taking the Q8 and Q4 matrices of a
/// layer too, where the backend has kernels for them (CUDA: float32 sums over the int8 and
/// 4-bit blocks). Without it only a vocabulary's matrix goes there in those formats: a
/// layer's is the host's, whose kernels round a step's activations to int8, and a caller
/// that mixes both would compute a token two ways. For a family that sends every such
/// product of its steps one way (Mistral 5).
pub(crate) fn quant_rows<R>(f: impl FnOnce() -> R) -> R {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            QUANT_ROWS.with(|c| c.set(self.0));
        }
    }
    let _reset = Reset(QUANT_ROWS.with(|c| c.replace(true)));
    f()
}

/// Whether this thread is inside [`quant_rows`].
#[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
pub(crate) fn quant_rows_here() -> bool {
    QUANT_ROWS.with(|c| c.get())
}

thread_local! {
    static MATMUL_FLOOR: std::cell::Cell<Option<(usize, f64)>> = const { std::cell::Cell::new(None) };
}

/// Runs `f`, a pass of a model that reads its prompts with the host's loop, with this
/// thread's single matrix products handed to the device from `rows` rows and `flops` of work
/// (2 * rows * outputs * inputs) on, where the backend has such a floor of its own and takes
/// a model's ([`matmul_floor`]: CUDA on unified memory, where a product on the device needs
/// no copy of its matrix; the others keep theirs). For a family whose short passes were
/// measured faster with it than with the backend's own (docs/performance.md).
pub(crate) fn with_matmul_floor<R>(rows: usize, flops: f64, f: impl FnOnce() -> R) -> R {
    struct Reset(Option<(usize, f64)>);
    impl Drop for Reset {
        fn drop(&mut self) {
            MATMUL_FLOOR.with(|c| c.set(self.0));
        }
    }
    let _reset = Reset(MATMUL_FLOOR.with(|c| c.replace(Some((rows, flops)))));
    f()
}

/// [`with_matmul_floor`]'s on this thread, if a pass set one.
#[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
pub(crate) fn matmul_floor() -> Option<(usize, f64)> {
    MATMUL_FLOOR.with(std::cell::Cell::get)
}

/// Picks and initialises a backend for the detected platform and the user's preference. `Auto`
/// tries each detected backend in order (Metal or CUDA, then Vulkan) and falls back to the CPU
/// when none can start; a device asked for by name that is missing
/// or cannot start is an error (and nothing is installed, so the caller can still choose another).
pub fn init(plat: &crate::platform::Platform, pref: crate::platform::DevicePref) -> anyhow::Result<Option<&'static dyn Backend>> {
    init_for_reply(plat, pref, None)
}

/// Like [`init`], with the CLI's output limit for a single reply. A reusable backend
/// must not choose its shaders or weight storage based on the first request.
#[doc(hidden)]
pub fn init_for_reply(
    plat: &crate::platform::Platform,
    pref: crate::platform::DevicePref,
    _max_tokens: Option<usize>,
) -> anyhow::Result<Option<&'static dyn Backend>> {
    use crate::platform::DevicePref;
    let start = |g: &crate::platform::GpuInfo| -> Result<Box<dyn Backend>, String> {
        match g.kind {
            #[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64"))]
            crate::platform::GpuKind::Metal => crate::metal::MetalBackend::new()
                .map(|b| Box::new(b) as Box<dyn Backend>)
                .map_err(|e| e.to_string()),
            #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
            crate::platform::GpuKind::Cuda => crate::cuda::CudaBackend::new_for_reply(g.index, _max_tokens)
                .map(|b| Box::new(b) as Box<dyn Backend>)
                .map_err(|e| e.to_string()),
            #[cfg(all(feature = "gpu", target_pointer_width = "64", not(target_arch = "wasm32")))]
            crate::platform::GpuKind::Vulkan => crate::vulkan::VulkanBackend::new_for_reply(g.index, _max_tokens)
                .map(|b| Box::new(b) as Box<dyn Backend>)
                .map_err(|e| e.to_string()),
            #[allow(unreachable_patterns)]
            _ => Err(format!("{} compute is not implemented in this build", g.kind.as_str())),
        }
    };
    let chosen: Option<Box<dyn Backend>> = match pref {
        DevicePref::Cpu => None,
        // The first backend that starts: Metal or CUDA when present, else Vulkan.
        DevicePref::Auto => plat.auto_order().find_map(|g| match start(g) {
            Ok(b) => Some(b),
            Err(e) => {
                if !e.contains("not implemented") {
                    warn(format!("the {} backend failed to start ({e}); falling back", g.kind.as_str()));
                }
                None
            }
        }),
        DevicePref::Gpu(k) => match plat.pick(pref) {
            None => {
                let why = if plat.notes.is_empty() {
                    String::new()
                } else {
                    format!(" ({})", plat.notes.join("; "))
                };
                anyhow::bail!("device {}: not available{why}", k.as_str());
            }
            Some(g) => match start(g) {
                Ok(b) => Some(b),
                Err(e) => anyhow::bail!("device {}: {e}", g.kind.as_str()),
            },
        },
    };
    install(chosen);
    Ok(active())
}

/// The process's backend, initialised on first use: [`init`] the first time, afterwards the
/// installed one, which must agree with a device asked for by name (the backend is process-wide,
/// so a second load cannot pick another).
pub fn ensure(pref: crate::platform::DevicePref) -> anyhow::Result<Option<&'static dyn Backend>> {
    use crate::platform::DevicePref;
    if !initialized() {
        // Two initial model loads can arrive together. Start one backend
        // and check the other request against the one actually installed.
        static START: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _lock = START.lock().unwrap_or_else(|e| e.into_inner());
        if !initialized() {
            return init(crate::platform::detected(), pref);
        }
    }
    let b = active();
    let current = b.map_or("cpu", |b| b.name());
    match pref {
        DevicePref::Auto => {}
        DevicePref::Cpu if b.is_none() => {}
        DevicePref::Gpu(k) if current.starts_with(k.as_str()) => {}
        DevicePref::Cpu => anyhow::bail!("device cpu: this process already runs on {current}"),
        DevicePref::Gpu(k) => anyhow::bail!("device {}: this process already runs on {current}", k.as_str()),
    }
    Ok(b)
}

/// A media pipeline may opt out of the process-wide accelerator. It
/// then runs inside `cpu_scope` and leaves the backend choice open for
/// the next model. An explicit accelerator is checked even on first load.
pub(crate) fn media_device(opts: &[(&str, &str)]) -> anyhow::Result<bool> {
    use crate::platform::DevicePref;
    let name = opts.iter().rev().find(|(key, _)| *key == "device").map_or("auto", |(_, v)| *v);
    let pref = DevicePref::parse(&name.to_ascii_lowercase())
        .ok_or_else(|| anyhow::anyhow!("unknown device {name:?}, expected auto, cpu, cuda, metal or vulkan"))?;
    if pref == DevicePref::Cpu {
        return Ok(false);
    }
    Ok(ensure(pref)?.is_some())
}

#[cfg(test)]
#[test]
fn explicit_cpu_and_invalid_media_devices_do_not_select_an_accelerator() {
    assert!(!media_device(&[("device", "CUDA"), ("device", "cpu")]).unwrap());
    assert!(!media_device(&[("device", "CPU")]).unwrap());
    assert!(media_device(&[("device", "cpuu")]).unwrap_err().to_string().contains("cpuu"));
}

/// With `OXINFER_PF_PROFILE` set, prints the GPU time per kind of op of the prefill plans
/// (Metal) so far.
pub fn pf_report() {
    #[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64"))]
    crate::metal::decode::pf_report();
}

/// Clears the times [`pf_report`] adds up (to profile one pass after warm-up ones).
pub fn pf_reset() {
    #[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64"))]
    crate::metal::decode::pf_reset();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::platform::{DevicePref, GpuInfo, GpuKind, detect};

    #[test]
    fn exact_here_is_this_threads_and_ends_with_the_call() {
        // On a thread of its own: no other test changes this thread's scope.
        std::thread::spawn(|| {
            let outside = EXACT_HERE.with(|c| c.get());
            assert!(!outside);
            let other = exact_here(|| {
                assert!(exact() && exact_attention());
                assert!(exact_here(exact));
                assert!(exact(), "an inner scope's end keeps the outer one");
                std::thread::spawn(|| EXACT_HERE.with(|c| c.get())).join().unwrap()
            });
            assert!(!other, "another thread is not in the scope");
            assert!(!EXACT_HERE.with(|c| c.get()));
        })
        .join()
        .unwrap();
    }

    #[test]
    fn a_device_asked_for_by_name_never_falls_back() {
        let mut plat = detect();
        plat.gpus.clear();
        let e = init(&plat, DevicePref::Gpu(GpuKind::Cuda)).err().expect("missing device must fail");
        assert!(e.to_string().starts_with("device cuda: not available"), "{e}");
        // Detected, but with no compute backend in this build.
        let kind = if cfg!(any(target_os = "macos", target_os = "ios")) {
            GpuKind::Cuda
        } else {
            GpuKind::Metal
        };
        plat.gpus.push(GpuInfo {
            kind,
            index: 0,
            name: "test".into(),
            memory_bytes: None,
            driver: String::new(),
            unified_memory: false,
        });
        let e = init(&plat, DevicePref::Gpu(kind)).err().expect("no compute for this kind here");
        assert!(e.to_string().contains("not implemented"), "{e}");
    }

    #[test]
    fn warnings_are_recorded_once() {
        let msg = "test: a degraded mode recorded by warnings_are_recorded_once";
        warn(msg);
        warn(msg);
        assert_eq!(warnings().iter().filter(|w| *w == msg).count(), 1);
        assert!(degraded());
    }
}
