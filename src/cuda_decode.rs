//! Decoding on CUDA ([`crate::gpu::decode`]): a graph compiles to a list of kernel launches over
//! one activation arena, run in order on the default stream; a step copies the tokens' inputs up,
//! launches the ops, and copies the hidden states, the logits and the new keys and values down.
//! The kernels (`cuda_decode.cu`) are ports of the Metal decode kernels.
//!
//! Multi-token plans (speculative verification, DSpark draft blocks) keep `tokens` rows of every
//! activation buffer. Their matvecs read each weight once for all the tokens, every token's sum
//! taken exactly as the single-token kernel takes it; the other ops run per token, op by op (so
//! recurrences stay sequential and a draft block's attention sees all its keys). A step of `t`
//! tokens therefore computes what `t` single-token steps would.
//!
//! The KV caches stay authoritative on the host: each session keeps device copies
//! ([`CudaSlot`]), appends what the host added since the last step and forgets what a rewind
//! dropped. Recurrent states (Gated DeltaNet) go up before and down after every step: the host
//! may reallocate them between steps (a session reset reuses the address), which pinning them in
//! place could not see. Multi-token plans keep the recurrent ops' inputs, so a rewind inside the
//! step replays them ([`DecodePlan::replay_recurrent`]).
//!
//! GGUF weights are read as stored by kernels of their own (`inkling_cuda.cu`'s matvec, one module
//! per ggml format: [`COp::Gmv`]); a gate / up pair of one format is one matvec with the activation
//! (`mvp_K`; two matvecs and the activation otherwise, and in prefill plans).
//!
//! Prefill plans (`Backend::decode_plan_prefill`: GGUF weights, bf16 matrices read as the
//! ggml BF16 format, and in fast plans Q8 and Q4 ones through `CudaBackend::quant_wg`, when
//! every op of their graph has a kernel over a step's tokens) are multi-token plans of up
//! to 512 tokens (1024 for small graphs on a unified-memory device) whose matvecs run as tensor-core GEMMs over the stored blocks (`gemmi_K`) and
//! whose other ops take every token of the step in one launch (`*_t` kernels: the Gated DeltaNet
//! conv and rule loop over the tokens on the device; attention in batches of 32 tokens); ops
//! without such a kernel run token by token, as in the other multi-token plans.
//!
//! GGUF routed experts are read as stored too ([`COp::GExperts`]: `mvx_K` / `mvxs_K` over tables
//! of the experts' matrices, the router's top k chosen on the device), as are Qwen4-Exp's ops (the
//! hyper-connections as elementwise kinds of `dew`, the n-gram gate, the QSA indexer's keys and
//! block selection, and the attention over the positions it selected). Ops without a kernel over
//! a step's tokens (QSA, the n-gram gate) run token by token in multi-token and prefill plans; the
//! experts take every token of a step in one launch.
//!
//! Declined (the model then decodes on the CPU): interventions, GGUF weights in the ternary /
//! 1-bit formats, GGUF experts whose gate and up matrices differ in format or with runtime LoRA
//! updates, graphs with streamed weights (layers outside a streamed model's resident set) but on
//! a device that reads the host's pages in place (a DGX Spark's GB10: streamed units, read where
//! the mapping has them, see `build_plan_kind` and `UnitRun`), and graphs whose weights do not
//! all fit in VRAM (`OXINFER_GPU_PLAN_DEBUG=1` says which op).

use super::{Cu, CudaBackend, CudaWeight, CudaWeightBox, GemmP, Wg};
use crate::gpu::WeightRef;
use crate::gpu::decode::{DecodePlan, Ew, Graph, LinMode, Op, Slot, Step, View};
use crate::model::KvFmt;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// Most chunks a long context's attention splits into (`attn_split` in the kernels).
const ATTN_SPLIT: usize = 64;
/// Warps per matvec block, and rows per warp of the single-token matvec (`DMV_NR`).
const MV_ROWS: u32 = 4;
const MV_NR: u32 = 4;
/// Most tokens of a multi-token plan (the multi-token matvec's register tiles).
const MAX_TOKENS: usize = 16;
/// Most tokens of a prefill plan's step, and the default (`OXINFER_CUDA_PREFILL_TOKENS`): the
/// arena keeps every activation of a step (about 0.4 MB per token for Qwen3.8-27B).
const PF_MAX_TOKENS: usize = 2048;
const PF_TOKENS: usize = 512;
/// On a unified-memory device, the step of a graph whose activations take at most
/// [`PF_WIDE_FLOATS`] floats per token (`OXINFER_GPU_PLAN_DEBUG=1` prints the figure:
/// Llama-3.2-1B 29706, Qwen3.5-0.8B 35879, CellGemma 66826, Qwen3.5-9B 79943, Qwen3.8-27B
/// 109671): fewer steps for the smallest models, whose steps' fixed costs count. Measured on a
/// DGX Spark against 512-token steps (docs/platforms.md, "Prompts on the GB10"), pp4096:
/// Llama-3.2-1B 16562 -> 17505, Qwen3.5-0.8B 11801 -> 12812; the larger ones were slower with
/// 1024 (Qwen3.5-9B 2128 -> 2046, CellGemma 1826 -> 1711; the 27B level to 4% slower) and keep
/// 512. Discrete cards keep 512 (not measured there, and their memory is the model's).
const PF_TOKENS_WIDE: usize = 1024;
const PF_WIDE_FLOATS: usize = 50_000;
/// The step of a graph with routed experts (their GEMMs grouped by expert read each expert's
/// weights once per tile of a step: longer steps fill the tiles), when its arena fits a quarter
/// of the free VRAM ([`super::usable_free`]). RTX PRO 6000, pp4096: Qwen4-35B-A3B UD-Q4_K_M
/// 3853 -> 4905 tok/s, MiniCPM5-15B-A2.5B Q4_K_M 14519 -> 20755 (a dense model, CellGemma: 8329
/// -> 7753, so only these). DGX Spark (unified memory), against its 512- / 1024-token steps:
/// Qwen4 UD-Q4_K_M 1149 -> 1341, MiniCPM5 Q4_K_M 4030 -> 4377, bf16 3170 -> 3706.
const PF_TOKENS_MOE: usize = 2048;
/// Tokens per attention launch of a prefill plan (the split partials are kept per token).
const PF_ATTN: usize = 32;

/// The largest grid and partials needed for a query head with at most
/// `keys` keys (0 means unbounded). `attn_split` takes at least 256 keys
/// per chunk, or 32 in the tiled GQA kernels. The actual split still
/// depends on the position on the device, including in captured graphs.
fn attn_splits(keys: usize, tiled: bool) -> usize {
    if keys == 0 {
        ATTN_SPLIT
    } else {
        keys.div_ceil(if tiled { 32 } else { 256 }).min(ATTN_SPLIT)
    }
}

#[test]
fn attention_split_limits_cover_short_and_long_chunks() {
    assert_eq!(attn_splits(0, false), 64);
    assert_eq!(attn_splits(256, false), 1);
    assert_eq!(attn_splits(257, false), 2);
    assert_eq!(attn_splits(1024, true), 32);
    for n in 1usize..=65_536 {
        for tiled in [false, true] {
            let chunk = if tiled {
                n.div_ceil(64).next_multiple_of(32).max(if n <= 1024 { 32 } else { 64 })
            } else {
                n.div_ceil(64).next_multiple_of(256)
            };
            assert!(n.div_ceil(chunk) <= attn_splits(n, tiled));
        }
        // Qwen4 keeps 512 complete blocks of four and a partial block.
        let selected = (n / 4).min(512) * 4 + n % 4;
        assert!(selected.div_ceil(256) <= attn_splits(512 * 4 + 3, false));
    }
}

/// Qwen4 QSA only needs the raw scores until the corresponding top-k
/// launch writes the selected positions. Keep up to 32 MiB of rows in
/// the prompt plan, always enough for at least one full row. As for the
/// other views the result is floats per planned token.
fn qsa_workspace(cap: usize, tokens: usize) -> usize {
    let row = cap.next_multiple_of(64);
    let budget = ((8usize << 20) / tokens) & !63;
    row.min(budget.max(row.div_ceil(tokens).next_multiple_of(64)))
}

/// Packed score rows in a prefill step. Each query uses at most the last
/// token's number of complete blocks. None means the whole step is dense.
fn qsa_rows(end: usize, ratio: usize, top: usize, floats: usize) -> Option<(usize, usize)> {
    let blocks = end / ratio;
    if blocks <= top {
        return None;
    }
    let stride = blocks.next_multiple_of(64);
    Some((stride, floats / stride))
}

#[test]
fn qsa_prompt_scores_fit_the_workspace() {
    let cap = 65_536;
    let room = qsa_workspace(cap, 2048) * 2048;
    assert_eq!(room * 4, 32 << 20);
    // No complete block beyond the budget until the 2052nd token.
    assert_eq!(qsa_rows(2051, 4, 512, room), None);
    assert_eq!(qsa_rows(2052, 4, 512, room), Some((576, room / 576)));
    assert_eq!(qsa_rows(262_144, 4, 512, room), Some((cap, 128)));
    for tokens in [2, 31, 128, 133, 512, 1024, 2048] {
        let room = qsa_workspace(cap, tokens) * tokens;
        assert!((cap..=8 << 20).contains(&room));
        for end in [2052, 4097, 16385, 65521, 262_144] {
            let (stride, rows) = qsa_rows(end, 4, 512, room).unwrap();
            assert!(stride.is_multiple_of(64) && stride >= end / 4);
            assert!(rows > 0 && stride * rows <= room);
        }
    }
}

/// Prefill plans (and the fast multi-token plans) take the GEMM from this many tokens on, a
/// matvec per token below: 8 on a discrete card (not measured below it there), 2 on a
/// unified-memory device, whose one-token matvec is bound by the read of the weights and whose
/// GEMM reads them once for all the tokens (DGX Spark, Qwen3.8-27B UD-Q4_K_M: 4 tokens in 250 ms
/// on the matvecs, 8 in 119 on the GEMMs; docs/performance.md). `OXINFER_CUDA_GEMM_MIN=N` sets it.
/// Whether a fast multi-token plan runs a matmul over this format as a GEMM: the formats
/// without an int8 matvec over several tokens in one sweep of the weights (`mvqt_K`: only
/// Q4_1, Q5_0, Q5_1 and the float formats are left without one, `super::mvq_rest`). On a DGX Spark the `mvqt_K` formats are faster on their matvec at
/// these sizes (Llama-3.2-1B Q4_K_M, all Q4_K and Q6_K: 8 rows in 6.9 ms against 8.8 on the
/// GEMMs, 2 in 5.3 against 8.0; Qwen3.8-27B UD-Q3_K_XL with every format on its sweep: 8 rows
/// in 84 ms against 131 with all but its Q4_K and Q6_K matrices on the GEMMs;
/// docs/performance.md).
/// `OXINFER_CUDA_MULTI_GEMM=all`: the GEMM for every GGUF format.
fn gemm_format(k: &super::GgKernels) -> bool {
    static ALL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    k.mvqt.is_null() || !mvqt_on() || *ALL.get_or_init(|| std::env::var("OXINFER_CUDA_MULTI_GEMM").is_ok_and(|v| v == "all"))
}

/// Native matvec kernels for a multi-token step. All preserve
/// the one-token products and reduction order.
#[derive(Clone, Copy)]
enum MvMulti {
    Standard([F; 3]),
    Tiled16 { kernels: [F; 4], half_after: u32 },
    Tiled32 { kernels: [F; 5], half_after: u32 },
}

impl MvMulti {
    fn width(self) -> usize {
        match self {
            Self::Standard(_) => 8,
            Self::Tiled16 { .. } => 16,
            Self::Tiled32 { .. } => 32,
        }
    }

    /// Select the smallest tile covering this group. Above
    /// `half_after` a warp takes two output rows in place of four
    /// to fit the extra accumulators in registers.
    fn tile(self, nt: u32) -> (F, u32) {
        let index = (nt.max(2).next_power_of_two().ilog2() - 1) as usize;
        let (f, half_after) = match self {
            Self::Standard(kernels) => (kernels[index], 8),
            Self::Tiled16 { kernels, half_after } => (kernels[index], half_after),
            Self::Tiled32 { kernels, half_after } => (kernels[index], half_after),
        };
        (f, if nt > half_after { 16 } else { 32 })
    }
}

/// Matrices of at most this many rows skip a prefill step's GEMMs for the multi-token matvecs
/// (each token's sums its one-token step's): a GEMM tile of 64 to 512 outputs over a handful of
/// rows left the GPU idle (Qwen4-Exp's write weights, 4 x 8192: 110 us a 2048-token step).
const PF_MV_MAX_OUT: u32 = 16;

fn gemm_min() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("OXINFER_CUDA_GEMM_MIN")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&n: &usize| n >= 2)
            .unwrap_or(if super::integrated() { 2 } else { 8 })
    })
}

/// Pointers to the kernel arguments, for `cuLaunchKernel` (in one statement with the launch, so
/// temporaries outlive it).
macro_rules! args {
    ($($v:expr),* $(,)?) => { [$( &$v as *const _ as *mut c_void ),*] };
}

#[path = "cuda_chain.rs"]
mod chain;

#[path = "cuda_card.rs"]
mod card;

/// A weight matrix as the kernels take it (`DW`).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Dw {
    q: u64,
    s: u64,
    o: u64,
    gpr: u32,
    gk: u32,
}

impl Dw {
    fn of(cw: &CudaWeight) -> Dw {
        Dw {
            q: cw.data,
            s: cw.scales,
            o: cw.offsets,
            gpr: cw.gpr,
            gk: cw.gk,
        }
    }
}

/// A device address and the bytes between consecutive tokens' rows (0: shared by all tokens).
/// While a plan is built, the address is an offset tagged with its region (see `A` and `C`).
#[derive(Clone, Copy, Default, PartialEq)]
struct P {
    a: u64,
    ts: u64,
}

impl P {
    fn at(self, j: usize) -> u64 {
        if self.a == 0 { 0 } else { self.a + self.ts * j as u64 }
    }
}

/// Tags of plan-relative offsets: the arena, the constants, and the replay inputs (by index);
/// device addresses (below 2^48) carry none.
const A: u64 = 1 << 62;
const C: u64 = 1 << 61;
const S: u64 = 1 << 60;
/// The scratch of GGUF gate / up pairs (the gate's outputs).
const G: u64 = 1 << 59;
/// Reusable BF16 workspace, one matrix or a gate/up pair.
const D: u64 = 1 << 58;

/// Kernel name suffix of a weight format.
fn fmt(w: &WeightRef) -> Option<&'static str> {
    Some(match w {
        WeightRef::Bf16(_) => "bf",
        WeightRef::Q8(_) => "q8",
        WeightRef::Q4(m) if m.offsets.is_some() => "q4a",
        WeightRef::Q4(_) => "q4",
        WeightRef::Gguf(_) => return None,
    })
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NormP {
    n: u32,
    eps: f32,
    has_w: u32,
    add: u32,
    x_stride: u32,
    o_stride: u32,
    pre: f32,
    /// Floats between the weights of consecutive rows (`dnorm`; 0: one weight vector).
    w_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct QkP {
    nh: u32,
    nkv: u32,
    hd: u32,
    half_rot: u32,
    q_stride: u32,
    k_off: u32,
    v_off: u32,
    interleaved: u32,
    has_qn: u32,
    has_kn: u32,
    v_norm: u32,
    v_from_k: u32,
    eps: f32,
    /// Rows of the cache's ring (0: a row per position), [`kv_rings`].
    ring: u32,
    /// 1: the cache holds half rows, 2: q8 ones ([`kv_fmts`]).
    kvh: u32,
    _p: u32,
}

/// `DAP` of `cuda_decode.cu` (the attention kernels' parameters; the kernel tests build it too).
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct AttnP {
    pub(super) nh: u32,
    pub(super) nkv: u32,
    pub(super) window: u32,
    pub(super) has_gate: u32,
    pub(super) g_stride: u32,
    pub(super) block: u32,
    pub(super) scale: f32,
    pub(super) _q: u32,
    /// Rows of the cache's ring (0: a row per position), [`kv_rings`].
    pub(super) ring: u32,
    /// 1: the chunks of `dattng_*` ([`gqa_attn`]).
    pub(super) tile: u32,
    /// Chunks launched and reserved per head ([`attn_splits`]).
    pub(super) splits: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GdnP {
    nk: u32,
    nv: u32,
    key_dim: u32,
    flags: u32,
    eps: f32,
    qscale: f32,
    hdk: u32,
    hdv: u32,
}

/// `dmamba2_t`'s parameters (`DM2` in `cuda_decode.cu`).
#[repr(C)]
#[derive(Clone, Copy)]
struct Mamba2P {
    nh: u32,
    hd: u32,
    ng: u32,
    ns: u32,
    dt_min: f32,
    dt_max: f32,
}

/// `dqsa_key`'s parameters (`DQK` in `cuda_decode.cu`).
#[repr(C)]
#[derive(Clone, Copy)]
struct QkeyP {
    d: u32,
    r: u32,
    half_rot: u32,
    _p: u32,
    eps: f32,
    inv_r: f32,
    _q: [u32; 2],
}

/// `dqsa_score`'s parameters (`DQS` in `cuda_decode.cu`).
#[repr(C)]
#[derive(Clone, Copy)]
struct QselP {
    nh: u32,
    d: u32,
    half_rot: u32,
    r: u32,
    top: u32,
    eps: f32,
    scale: f32,
    _p: u32,
}

type F = *mut c_void;

/// Aligned f32 routers on GB10. The usual single- and multi-token
/// kernels also handle other input widths and unaligned rows.
struct RouterTiles {
    short: F,
    long: F,
}

impl RouterTiles {
    fn get(be: &CudaBackend) -> Option<Self> {
        if !be.integrated || be.sm != (12, 1) {
            return None;
        }
        Some(Self {
            short: be.func("droute8")?,
            long: be.func("droute16")?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn launch(&self, be: &CudaBackend, w: u64, x: P, y: P, no: u32, ni: u32, t: u32) -> Option<bool> {
        if no < 64 || ni == 0 || !ni.is_multiple_of(256) || !(w | x.a | x.ts).is_multiple_of(16) {
            return None;
        }
        let (f, cols, rows, threads) = if t >= 64 {
            (self.long, 32, 16, 256)
        } else {
            (self.short, 8, 8, 128)
        };
        let (xa, ya, xs, ys) = (x.a, y.a, (x.ts / 4) as u32, (y.ts / 4) as u32);
        Some(be.launch(
            f,
            (no.div_ceil(cols), t.div_ceil(rows)),
            threads,
            &mut args![w, xa, xs, ya, ys, no, ni, t],
        ))
    }
}

#[test]
fn gb10_router_tiles_match_single_steps() {
    let Some(be) = super::tests::backend() else { return };
    if !be.integrated || be.sm != (12, 1) {
        return;
    }
    let tiles = RouterTiles::get(&be).unwrap();
    let reference = be.func("dmv_f32_t").unwrap();
    let (ni, no) = (2048u32, 257u32);
    let (xs, ys) = (ni + 4, no + 2);
    let weights: Vec<f32> = (0..ni * no).map(|i| ((i * 73 + i / 41) % 311) as f32 / 73.0 - 1.5).collect();
    let input: Vec<f32> = (0..xs * 83).map(|i| ((i * 17 + i / 23) % 181) as f32 / 37.0 - 2.2).collect();
    let init = vec![42f32; (ys * 83) as usize];
    let upload = |v: &[f32]| be.upload_bytes(v.as_ptr().cast(), std::mem::size_of_val(v)).unwrap();
    let (q, xa, ya) = (upload(&weights), upload(&input), upload(&init));
    let x = P { a: xa, ts: xs as u64 * 4 };
    let y = P { a: ya, ts: ys as u64 * 4 };
    let w = Dw { q, ..Dw::default() };
    assert!(tiles.launch(&be, q, x, y, no, ni - 8, 2).is_none());
    assert!(tiles.launch(&be, q, P { a: xa + 4, ..x }, y, no, ni, 2).is_none());
    for t in [2u32, 7, 8, 9, 63, 64, 65, 83] {
        assert!(be.htod(ya, &init));
        assert!(be.launch(
            reference,
            (no.div_ceil(MV_ROWS * MV_NR), t),
            32 * MV_ROWS,
            &mut args![w, w, xa, ya, no, ni, 0u32, 0u64, xs, ys, 0u32],
        ));
        let mut want = init.clone();
        assert!(be.dtoh(&mut want, ya));
        assert!(be.htod(ya, &init));
        assert_eq!(tiles.launch(&be, q, x, y, no, ni, t), Some(true));
        let mut got = init.clone();
        assert!(be.dtoh(&mut got, ya));
        assert!(want.iter().zip(got).all(|(a, b)| a.to_bits() == b.to_bits()), "{t} tokens");
    }
    for addr in [q, xa, ya] {
        super::mem_free(&be.cu, addr);
    }
}

/// The 9–32 row sweeps must give each session its own
/// single-row result. Check output padding, tails and fused gates too.
#[test]
fn gb10_wide_sweeps_match_rows() {
    use crate::ggml::GgmlType::*;
    let Some(be) = super::tests::backend() else { return };
    check_wide_sweeps(&be, NVFP4, 1088);
    for kind in [Q4_0, Q8_0, Q3_K, Q4_K, Q5_K, Q6_K, IQ2_XS, IQ3_XXS, IQ4_NL, IQ3_S, IQ2_S, IQ4_XS] {
        check_wide_sweeps(&be, kind, 1280);
    }
}

#[cfg(test)]
fn check_wide_sweeps(be: &CudaBackend, kind: crate::ggml::GgmlType, short: u32) {
    use crate::ggml::{GgmlType, GgufMatrix, random_blocks};
    use crate::gpu::Backend;
    if !(be.wide_glimmer_rows(kind) || be.wide_ggml_rows(kind)) {
        return;
    }
    assert!(be.bind());
    let mut seed = 17;
    let mma_kind = matches!(kind, GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::IQ4_XS | GgmlType::Q8_0);
    let mma_widths = mma_kind.then_some([1024, 1536, 5120, 17408]);
    for n in [short, 6656, 19968].into_iter().chain(mma_widths.into_iter().flatten()) {
        let (out, tail, ys) = (77u32, 23u32, 89u32);
        let ws = [out, out, tail].map(|height| {
            let bytes = random_blocks(kind, (height * n) as usize / kind.block_size(), &mut seed);
            let mut w = GgufMatrix::from_bytes(kind, &bytes, height as usize, n as usize).unwrap();
            if kind == GgmlType::NVFP4 {
                w.set_factor(1.23).unwrap();
            }
            be.upload_weight(&WeightRef::Gguf(&w)).unwrap()
        });
        let (k, _) = Wg::of(&ws[0]).unwrap();
        let [w0, w1, w2] = ws.each_ref().map(|w| Wg::of(w).unwrap().1);
        assert!(!k.mvqt16.is_null() && !k.mvqpt16.is_null() && !k.mvq3t16.is_null());
        let x: Vec<u8> = (0..32 * n).map(|j| (j * 17 + j / 19) as u8).collect();
        let d: Vec<f32> = (0..32 * n / 16).map(|j| ((j + 7) % 29) as f32 * 0.00001).collect();
        let init = vec![-3.25f32; 3 * 32 * ys as usize];
        let q = be.upload_bytes(x.as_ptr(), x.len()).unwrap();
        let s = be.upload_bytes(d.as_ptr().cast(), d.len() * 4).unwrap();
        let y = be.upload_bytes(init.as_ptr().cast(), init.len() * 4).unwrap();
        let stride = (32 * ys * 4) as u64;
        let (y1, y2) = (y + stride, y + stride * 2);
        let large = mma_kind && n.is_multiple_of(512);
        if large {
            let unaligned = Wg { q: w0.q + 8, ..w0 };
            assert!(k.single_plane_mma(32, n, &[w0, unaligned]).is_none());
        }
        for t in (9..=16u32).chain([17, 23, 24, 25, 31, 32].into_iter().filter(|_| large)) {
            for mode in 0..=1u32 {
                for which in 0..3 {
                    let run = |wide: bool| {
                        assert!(be.htod(y, &init));
                        let mma = if wide {
                            let weights = [w0, w1, w2];
                            k.single_plane_mma(t, n, &weights[..=which])
                        } else {
                            None
                        };
                        let threshold = if kind == GgmlType::Q8_0 || !n.is_multiple_of(1024) {
                            17
                        } else if which == 1 {
                            16
                        } else if kind == GgmlType::Q4_K {
                            9
                        } else {
                            12
                        };
                        assert_eq!(mma.is_some(), wide && large && t >= threshold);
                        let threads = if mma.is_some() { 256 } else { k.mv_threads };
                        let r = if mma.is_some() {
                            16
                        } else {
                            threads / 32 * if wide { k.mvqt_rows } else { 1 }
                        };
                        let g = (out.div_ceil(r), if wide { 1 } else { t });
                        let three = (2 * g.0 + tail.div_ceil(r), g.1);
                        let ok = match (which, wide) {
                            (0, false) => be.launch(k.mvq, g, k.mv_threads, &mut args![w0, q, s, y, n, out, ys, mode]),
                            (0, true) => be.launch(mma.unwrap_or(k.mvqt16), g, threads, &mut args![w0, q, s, y, n, out, ys, mode, t]),
                            (1, false) => be.launch(k.mvqp, g, k.mv_threads, &mut args![w0, w1, q, s, y, n, out, ys, mode]),
                            (1, true) => match mma {
                                Some(f) => {
                                    be.launch(f, g, 256, &mut args![w0, q, s, y, n, out, ys, 0u32, t])
                                        && be.launch(f, g, 256, &mut args![w1, q, s, y, n, out, ys, mode + 2, t])
                                }
                                None => be.launch(k.mvqpt16, g, k.mv_threads, &mut args![w0, w1, q, s, y, n, out, ys, mode, t]),
                            },
                            (_, false) => be.launch(
                                k.mvq3,
                                three,
                                k.mv_threads,
                                &mut args![w0, w1, w2, q, s, y, y1, y2, n, out, out, tail, ys, ys, ys],
                            ),
                            (_, true) => be.launch(
                                mma.unwrap_or(k.mvq3t16),
                                three,
                                threads,
                                &mut args![w0, w1, w2, q, s, y, y1, y2, n, out, out, tail, ys, ys, ys, t],
                            ),
                        };
                        assert!(ok);
                        let mut buf = init.clone();
                        assert!(be.dtoh(&mut buf, y));
                        buf
                    };
                    assert!(
                        run(false).iter().zip(run(true)).all(|(a, b)| a.to_bits() == b.to_bits()),
                        "{kind}, width {n}, rows {t}, mode {mode}, op {which}"
                    );
                }
            }
        }
        for a in [q, s, y] {
            super::mem_free(&be.cu, a);
        }
        for w in &ws {
            be.free_weight(w);
        }
    }
}

/// The per-session and interleaved down projections must keep
/// the generic kernel's slot order, rounding and optional addition.
#[test]
fn gb10_expert_down_matches_rows() {
    use crate::ggml::GgmlType::{IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS, Q4_K, Q5_K, Q6_K};
    expert_down::<8>(&[Q5_K, Q6_K, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S], true);
    expert_down::<8>(&[Q5_K], false);
    expert_down::<16>(&[Q4_K, Q6_K], false);
}

#[cfg(test)]
fn expert_down<const SLOTS: usize>(kinds: &[crate::ggml::GgmlType], planes: bool) {
    use crate::ggml::{GgufMatrix, random_blocks};
    let Some(be) = super::tests::backend() else { return };
    if !be.integrated || be.sm != (12, 1) {
        return;
    }
    let (h, inter, slots, n) = (2048u32, 512u32, SLOTS as u32, 13u32);
    let (ys, ss) = (h + 9, 2 * slots + 3);
    let qs = (n * slots * inter) as u64;
    let ds = qs / 32;
    let xq: Vec<u8> = (0..3 * qs).map(|i| (i * 13 + i / 41) as u8).collect();
    let xd: Vec<f32> = (0..6 * ds).map(|i| (i % 127) as f32 * 0.00017 - 0.007).collect();
    let mut sel = vec![0u32; (n * ss) as usize];
    for (t, row) in sel.chunks_mut(ss as usize).enumerate() {
        for j in 0..SLOTS {
            row[j] = ((t + j) % SLOTS) as u32;
            row[j + SLOTS] = (0.0267 * (j + 1) as f32).to_bits();
        }
    }
    let q = be.upload_bytes(xq.as_ptr(), xq.len()).unwrap();
    let d = be.upload_bytes(xd.as_ptr().cast(), xd.len() * 4).unwrap();
    let selected = be.upload_bytes(sel.as_ptr().cast(), sel.len() * 4).unwrap();
    let init = vec![0.123f32; (n * ys) as usize];
    let out = be.upload_bytes(init.as_ptr().cast(), init.len() * 4).unwrap();
    let mut seed = 83u64;
    for &kind in kinds {
        if !super::mvxq_kind(kind as u32) {
            continue;
        }
        let weights = [(); SLOTS].map(|_| {
            let bytes = random_blocks(kind, (h * inter) as usize / kind.block_size(), &mut seed);
            let mut w = GgufMatrix::from_bytes(kind, &bytes, h as usize, inter as usize).unwrap();
            w.set_factor(1.31).unwrap();
            be.upload_weight(&WeightRef::Gguf(&w)).unwrap()
        });
        let (k, _) = Wg::of(&weights[0]).unwrap();
        let table = weights.each_ref().map(|w| Wg::of(w).unwrap().1);
        let tab = be.upload_bytes(table.as_ptr().cast(), std::mem::size_of_val(&table)).unwrap();
        let (plain, specialized) = if planes {
            (k.mvxsqp, k.mvxsqpt)
        } else if SLOTS == 8 {
            (k.mvxsq, k.mvxsqt8)
        } else {
            (k.mvxsq, k.mvxsqt)
        };
        assert!(!plain.is_null() && !specialized.is_null());
        for add in [0u32, 1] {
            let run = |f, grid| {
                assert!(be.htod(out, &init));
                let count = if planes { 15 } else { 12 };
                assert!(be.launch3(
                    f,
                    grid,
                    256,
                    &mut args![tab, q, d, out, h, inter, slots, add, selected, ys, ss, 16u32, 3u32, qs, ds][..count]
                ));
                let mut y = init.clone();
                assert!(be.dtoh(&mut y, out));
                y
            };
            for rows in [1, 8, 9, n] {
                let reference = run(plain, (h / 2, 1, rows));
                for strip in [h / 2, 32, 64] {
                    let tiled = run(specialized, (strip, rows, h / 2 / strip));
                    assert!(
                        reference.iter().zip(tiled).all(|(x, y)| x.to_bits() == y.to_bits()),
                        "{kind} add {add} rows {rows} strip {strip}"
                    );
                }
            }
        }
        super::mem_free(&be.cu, tab);
        for weight in &weights {
            be.free_weight(weight);
        }
    }
    for addr in [q, d, selected, out] {
        super::mem_free(&be.cu, addr);
    }
}

/// Compare each native tile with individual steps. A gate
/// has one value per token, output padding must stay untouched, and
/// streamed weights can start eight bytes off a 16-byte boundary.
#[test]
fn gb10_native_tiles_match_steps() {
    let Some(be) = super::tests::backend() else { return };
    if !be.is_gb10() {
        return;
    }
    for (name, width, ni) in [("bf", 32u32, 768u32), ("q8", 16, 1536), ("q4", 16, 3072)] {
        let (no, gs) = (37u32, 5u32);
        let ys = no + 3;
        let single = be.func(&format!("dmv_{name}")).unwrap();
        assert_eq!(be.mv_multi(name, false, 288).unwrap().width(), 8);
        if name != "q4" {
            assert!(be.q8_sweep.get().is_none());
        }
        if name == "bf" {
            assert!(be.bf_sweep.get().is_none());
        }
        let mut seed = 137u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 40) as f32 * (1.0 / 16777216.0) - 0.5
        };
        let mut buffers = Vec::new();
        let [w, w2] = if name == "bf" {
            let data: Vec<_> = (0..ni * no + 4).map(|_| half::bf16::from_f32(rnd() * 0.1).to_bits()).collect();
            let q = be.upload_bytes(data.as_ptr().cast(), data.len() * 2).unwrap();
            buffers.push(q);
            [q, q + 8].map(|q| Dw { q, ..Dw::default() })
        } else if name == "q4" {
            [(); 2].map(|_| {
                let data: Vec<_> = (0..ni * no / 2).map(|_| (rnd() * 256.0) as i8).collect();
                let scales: Vec<_> = (0..ni * no / 32).map(|_| half::f16::from_f32(rnd() * 0.01).to_bits()).collect();
                let q = be.upload_bytes(data.as_ptr().cast(), data.len()).unwrap();
                let s = be.upload_bytes(scales.as_ptr().cast(), scales.len() * 2).unwrap();
                buffers.extend([q, s]);
                Dw { q, s, ..Dw::default() }
            })
        } else {
            [(); 2].map(|_| {
                let values: Vec<_> = (0..ni * no).map(|_| (rnd() * 256.0) as i8).collect();
                let scales: Vec<_> = (0..ni * no / 32).map(|_| rnd() * 0.001).collect();
                let q = be.upload_bytes(values.as_ptr().cast(), values.len()).unwrap();
                let s = be.upload_bytes(scales.as_ptr().cast(), scales.len() * 4).unwrap();
                buffers.extend([q, s]);
                Dw { q, s, ..Dw::default() }
            })
        };
        let input: Vec<_> = (0..width * (ni + 3)).map(|_| rnd()).collect();
        let x = be.upload_bytes(input.as_ptr().cast(), input.len() * 4).unwrap();
        let init = vec![0.137f32; (width * ys) as usize];
        let y = be.upload_bytes(init.as_ptr().cast(), init.len() * 4).unwrap();
        for mode in 0u32..=4 {
            let tiled = be.mv_multi(name, mode == 2 || mode == 3, ni as usize).unwrap();
            assert_eq!(tiled.width(), width as usize);
            for xs in [ni, ni + 3] {
                assert!(be.htod(y, &init));
                let mut expected = init.clone();
                for t in 0..width {
                    let (xa, ya, gate) = (x + (4 * t * xs) as u64, y + (4 * t * ys) as u64, x + (4 * t * gs) as u64);
                    assert!(be.launch(
                        single,
                        (no.div_ceil(MV_ROWS * MV_NR), 1),
                        32 * MV_ROWS,
                        &mut args![w, w2, xa, ya, no, ni, mode, gate],
                    ));
                }
                assert!(be.dtoh(&mut expected, y));
                for n in [1u32, 2, 3, 4, 5, 8, 9, 15, 16, 17, 24, 31, 32].into_iter().filter(|&n| n <= width) {
                    let (f, outputs) = tiled.tile(n);
                    assert!(be.htod(y, &init));
                    assert!(be.launch(
                        f,
                        (no.div_ceil(outputs), 1),
                        256,
                        &mut args![w, w2, x, xs, y, ys, no, ni, mode, x, gs, n]
                    ));
                    let mut actual = init.clone();
                    assert!(be.dtoh(&mut actual, y));
                    let end = (n * ys) as usize;
                    assert!(
                        actual[..end].iter().zip(&expected).all(|(a, b)| a.to_bits() == b.to_bits()),
                        "{name}, {mode}, {xs}, {n}"
                    );
                    assert_eq!(actual[end..], init[end..]);
                }
            }
        }
        for addr in buffers.into_iter().chain([x, y]) {
            super::mem_free(&be.cu, addr);
        }
    }
}

/// Interleave sessions with overlapping but different expert sets.
/// Exercise the two alignments of native BF16 copies, padded token
/// strides and both ways of updating the output.
#[test]
fn gb10_bf16_expert_strips_match_steps() {
    let Some(be) = super::tests::backend() else { return };
    if !be.integrated || be.sm != (12, 1) {
        return;
    }
    let (h, inter, rows) = (2048u32, 512u32, 9u32);
    let (xs, as_, ys, ss) = (h + 3, 16 * inter + 5, h + 7, 35u32);
    let (pair, sum) = (be.func("dmvx_bf_pair").unwrap(), be.func("dmvx_bf_sum").unwrap());
    let (pt, st) = (be.func("dmvxt_bf_pair").unwrap(), be.func("dmvxt_bf_sum").unwrap());
    let mut seed = 71u64;
    let mut rnd = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 40) as f32 * (1.0 / 16777216.0) - 0.5
    };
    let data: Vec<_> = (0..2 * h * inter + 4)
        .map(|_| half::bf16::from_f32(rnd() * 0.1).to_bits())
        .collect();
    let q = be.upload_bytes(data.as_ptr().cast(), data.len() * 2).unwrap();
    let table = [q, q + 8].map(|q| Dw { q, ..Dw::default() });
    let tab = be.upload_bytes(table.as_ptr().cast(), std::mem::size_of_val(&table)).unwrap();
    let input: Vec<_> = (0..rows * xs).map(|_| rnd()).collect();
    let upload = |v: &[f32]| be.upload_bytes(v.as_ptr().cast(), std::mem::size_of_val(v)).unwrap();
    let init_a = vec![42f32; (rows * as_) as usize];
    let init_y = vec![0.137f32; (rows * ys) as usize];
    let (x, a, y) = (upload(&input), upload(&init_a), upload(&init_y));
    for k in [8u32, 16] {
        let mut sel = vec![0f32; (rows * ss) as usize];
        for t in 0..rows {
            for j in 0..k {
                sel[(t * ss + j) as usize] = f32::from_bits((t + j + j / 3) % 2);
                sel[(t * ss + k + j) as usize] = rnd();
            }
        }
        let s = upload(&sel);
        for (n, add, gelu) in [(1u32, 0u32, 0u32), (8, 1, 1), (rows, 1, 0)] {
            let run = |tiled| {
                assert!(be.htod(a, &init_a) && be.htod(y, &init_y));
                if tiled {
                    assert!(be.launch3(
                        pt,
                        (4 * n, k, inter / 16),
                        128,
                        &mut args![tab, tab, x, a, inter, h, inter, gelu, s, xs, as_, ss],
                    ));
                    assert!(be.launch3(st, (16, n, h / 64), 128, &mut args![tab, a, y, h, inter, k, add, s, as_, ys, ss]));
                } else {
                    for t in 0..n {
                        let at = |p: u64, stride: u32| p + (t * stride * 4) as u64;
                        let (xt, act, yt, sel) = (at(x, xs), at(a, as_), at(y, ys), at(s, ss));
                        assert!(be.launch(pair, (inter / 4, k), 128, &mut args![tab, tab, xt, act, inter, h, inter, gelu, sel]));
                        assert!(be.launch(sum, (h / 4, 1), 128, &mut args![tab, act, yt, h, inter, k, add, sel]));
                    }
                }
                let (mut av, mut yv) = (init_a.clone(), init_y.clone());
                assert!(be.dtoh(&mut av, a) && be.dtoh(&mut yv, y));
                av.extend(yv);
                av
            };
            let reference = run(false);
            assert!(
                reference.iter().zip(run(true)).all(|(x, y)| x.to_bits() == y.to_bits()),
                "{k} slots, {n} tokens"
            );
        }
        super::mem_free(&be.cu, s);
    }
    for addr in [q, tab, x, a, y] {
        super::mem_free(&be.cu, addr);
    }
}

/// A grid interleaving 16 output rows at a time across sessions
/// must keep every token's bits, including the raw projections for LoRA.
#[test]
fn gb10_tiled_expert_pairs_match_rows() {
    use crate::ggml::GgmlType::{IQ1_M, IQ1_S, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ4_XS, Q4_K, Q5_K};
    use crate::ggml::{GgufMatrix, random_blocks};
    let Some(be) = super::tests::backend() else { return };
    if !be.integrated || be.sm != (12, 1) {
        return;
    }
    let (h, inter, slots, n) = (2048u32, 512u32, 2u32, 13u32);
    let (qs, ds) = ((h * n) as u64, (h * n / 32) as u64);
    let mut seed = 13u64;
    let xq: Vec<u8> = (0..3 * qs).map(|i| (i * 13 + i / 41) as u8).collect();
    let xd = vec![0.03125f32; 6 * ds as usize];
    let sel: Vec<u32> = (0..n).flat_map(|i| [i & 1, (i + 1) & 1, 0, 0]).collect();
    let q = be.upload_bytes(xq.as_ptr(), xq.len()).unwrap();
    let d = be.upload_bytes(xd.as_ptr().cast(), xd.len() * 4).unwrap();
    let selected = be.upload_bytes(sel.as_ptr().cast(), sel.len() * 4).unwrap();
    let stride = slots * 2 * inter + 17;
    let init = vec![42f32; (n * stride) as usize];
    let out = be.upload_bytes(init.as_ptr().cast(), init.len() * 4).unwrap();
    for kind in [Q4_K, Q5_K, IQ4_XS, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_S] {
        if !super::mvxq_kind(kind as u32) {
            continue;
        }
        let weights = [0, 1].map(|_| {
            let bytes = random_blocks(kind, (2 * inter * h) as usize / kind.block_size(), &mut seed);
            let w = GgufMatrix::from_bytes(kind, &bytes, 2 * inter as usize, h as usize).unwrap();
            be.upload_weight(&WeightRef::Gguf(&w)).unwrap()
        });
        let (k, _) = Wg::of(&weights[0]).unwrap();
        let table = weights.each_ref().map(|w| Wg::of(w).unwrap().1);
        let tab = be.upload_bytes(table.as_ptr().cast(), std::mem::size_of_val(&table)).unwrap();
        assert!(!k.mvxqpt.is_null() && !k.mvxqp.is_null());
        for mode in [0u32, 2] {
            let run = |f, grid| {
                assert!(be.htod(out, &init));
                let count = if f == k.mvxq || f == k.mvxqt { 13 } else { 16 };
                assert!(be.launch3(
                    f,
                    grid,
                    128,
                    &mut args![
                        tab, tab, q, d, out, inter, h, inter, mode, selected, stride, 4u32, 32u32, 3u32, qs, ds
                    ][..count]
                ));
                let mut y = init.clone();
                assert!(be.dtoh(&mut y, out));
                y
            };
            if kind == Q4_K {
                assert!(!k.mvxqt.is_null() && !k.mvxq.is_null());
                let reference = run(k.mvxq, (inter / 4, slots, n));
                let tiled = run(k.mvxqt, (4 * n, slots, inter / 16));
                assert!(
                    reference.iter().zip(&tiled).all(|(x, y)| x.to_bits() == y.to_bits()),
                    "single-plane {kind} mode {mode}"
                );
            }
            let reference = run(k.mvxqp, (inter / 4, slots, n));
            let tiled = run(k.mvxqpt, (4 * n, slots, inter / 16));
            assert!(
                reference.iter().zip(&tiled).all(|(x, y)| x.to_bits() == y.to_bits()),
                "{kind} mode {mode}"
            );
        }
        super::mem_free(&be.cu, tab);
        for weight in &weights {
            be.free_weight(weight);
        }
    }
    for ptr in [q, d, selected, out] {
        super::mem_free(&be.cu, ptr);
    }
}

/// Compare both projections at all the short-tile boundaries. The
/// fused pair also has to scatter the int8 codes and both scales.
#[test]
fn gb10_four_step_experts_match_eight_steps() {
    use crate::ggml::{GgmlType, GgufMatrix, random_blocks};
    let Some(be) = super::tests::backend() else { return };
    if !be.integrated || be.sm != (12, 1) {
        return;
    }
    let list: Vec<u32> = (0..256).map(|i| (i * 73 + 67) % 256).collect();
    let mut tiles = vec![7u32];
    let mut start = 0;
    for count in [16, 17, 31, 32, 33, 63, 64] {
        tiles.extend([count & 1, start, count]);
        start += count;
    }
    let list = be.upload_bytes(list.as_ptr().cast(), 256 * 4).unwrap();
    let tiles = be.upload_bytes(tiles.as_ptr().cast(), tiles.len() * 4).unwrap();
    let glu = be.func("dmoe_glu_f").unwrap();
    let shm = super::gemmq_shmem(64, 128, 4);
    let mut seed = 17u64;
    for kind in [GgmlType::Q4_K, GgmlType::Q5_K, GgmlType::Q6_K] {
        let (ni, no, div, stride) = if kind == GgmlType::Q4_K {
            (2048u32, 512u32, 2u32, 1024u32)
        } else {
            (512, 2048, 1, 2048)
        };
        let weights = [0.05, 0.0625].map(|factor| {
            let bytes = random_blocks(kind, (ni * no) as usize / kind.block_size(), &mut seed);
            let mut m = GgufMatrix::from_bytes(kind, &bytes, no as usize, ni as usize).unwrap();
            m.set_factor(factor).unwrap();
            be.upload_weight(&WeightRef::Gguf(&m)).unwrap()
        });
        let (k, _) = Wg::of(&weights[0]).unwrap();
        assert!(!k.gemmqx4.is_null());
        let ws = weights.each_ref().map(|w| Wg::of(w).unwrap().1);
        let table = |t: &[Wg]| be.upload_bytes(t.as_ptr().cast(), std::mem::size_of_val(t)).unwrap();
        let (a, b) = (table(&ws), table(&[ws[1], ws[0]]));
        let codes: Vec<u8> = (0..256 * ni / div).map(|i| (i * 13 + i / 41) as u8).collect();
        let scales = vec![0.03125f32; codes.len() / 16];
        let xq = be.upload_bytes(codes.as_ptr(), codes.len()).unwrap();
        let xd = be.upload_bytes(scales.as_ptr().cast(), scales.len() * 4).unwrap();
        let init = vec![42f32; 256 * stride as usize + 64];
        let y = be.upload_bytes(init.as_ptr().cast(), init.len() * 4).unwrap();
        let read = |addr, buf: &[f32]| {
            let mut out = buf.to_vec();
            assert!(be.dtoh(&mut out, addr));
            out.into_iter().map(f32::to_bits).collect::<Vec<_>>()
        };
        let p = super::GemmQ {
            xq,
            xd,
            y,
            n_in: ni,
            n_out: no,
            ys: stride,
            ..Default::default()
        };
        let grid = (no / 128, 9, 1);
        for mode in [0u32, 1] {
            let run = |f, bytes| {
                assert!(be.htod(y, &init));
                let p = super::GemmQ { mode, ..p };
                assert!(be.launch_shm(f, grid, 256, bytes, &mut args![a, p, list, tiles, div]));
                read(y, &init)
            };
            assert!(run(k.gemmqx4, shm) == run(k.gemmqx, super::GEMMQX_SHMEM), "{kind} mode {mode}");
        }
        if kind == GgmlType::Q4_K {
            assert!(!k.gemmqxp4.is_null());
            let up = super::GemmQ { y: y + 4 * no as u64, ..p };
            for (tab, proj) in [(a, p), (b, up)] {
                assert!(be.launch_shm(k.gemmqx, grid, 256, super::GEMMQX_SHMEM, &mut args![tab, proj, list, tiles, div]));
            }
            let init = vec![0f32; 256 * no as usize * 5 / 16 + 64];
            let oq = be.upload_bytes(init.as_ptr().cast(), init.len() * 4).unwrap();
            let od = oq + 256 * no as u64;
            let flag = od + 64 * no as u64;
            for gelu in [0u32, 1] {
                assert!(be.launch(glu, (no / 256, 256), 256, &mut args![y, 0u64, no, gelu, oq, od, flag]));
                let want = read(oq, &init);
                assert_eq!(want[want.len() - 64], 0);
                assert!(be.htod(oq, &init));
                let pair = super::GemmQ {
                    y: 0,
                    mode: gelu,
                    flag,
                    oq,
                    od,
                    ..p
                };
                assert!(be.launch_shm(k.gemmqxp4, (no / 64, 9, 1), 256, shm, &mut args![a, b, pair, list, tiles, div]));
                assert!(want == read(oq, &init), "paired activation {gelu}");
            }
            super::mem_free(&be.cu, oq);
        }
        for ptr in [a, b, xq, xd, y] {
            super::mem_free(&be.cu, ptr);
        }
        for w in &weights {
            be.free_weight(w);
        }
    }
    for ptr in [list, tiles] {
        super::mem_free(&be.cu, ptr);
    }
}

/// Compare each grouped IQ weight (identity rows), then a sum (last
/// row), to the ordinary FP16 GEMM. Include subnormal block scales.
#[test]
fn gb10_iq_experts_match_half_gemm() {
    use crate::ggml::{GgmlType::*, GgufMatrix, random_blocks};
    let Some(be) = super::tests::backend() else { return };
    if !be.integrated || be.sm != (12, 1) {
        return;
    }
    let (ni, no, rows, ys) = (512u32, 129u32, 513u32, 144u32);
    let x: Vec<u16> = (0..rows * ni)
        .map(|i| if i / ni == ni || i % ni == i / ni { 0x3c00 } else { 0 })
        .collect();
    let xh = be.upload_bytes(x.as_ptr().cast(), x.len() * 2).unwrap();
    let list: Vec<u32> = (0..rows).map(|i| (i * 73 + 41) % rows).collect();
    let list = be.upload_bytes(list.as_ptr().cast(), list.len() * 4).unwrap();
    // Include both sides of the 32-row boundary where the
    // second warp group starts computing.
    let counts = [1, 15, 16, 17, 31, 32, 33, 63, 64, 64, 64, 64, 49];
    let mut ts = vec![counts.len() as u32];
    let mut start = 0;
    for n in counts {
        ts.extend([0, start, n]);
        start += n;
    }
    assert_eq!(start, rows);
    let tiles = be.upload_bytes(ts.as_ptr().cast(), ts.len() * 4).unwrap();
    let init = vec![7f32; (rows * ys) as usize];
    let y = be.upload_bytes(init.as_ptr().cast(), init.len() * 4).unwrap();
    let read = || {
        let mut buf = init.clone();
        assert!(be.dtoh(&mut buf, y));
        assert!(be.htod(y, &init));
        buf.into_iter().map(f32::to_bits).collect::<Vec<_>>()
    };
    let mut seed = 71;
    for kind in [IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S] {
        let mut bytes = random_blocks(kind, (ni * no) as usize / kind.block_size(), &mut seed);
        for (block, d) in bytes.chunks_exact_mut(kind.type_size()).zip([1u16, 0x8002, 0x0321, 0x83ff]) {
            if kind == IQ1_M {
                for j in 0..4 {
                    let i = 49 + 2 * j;
                    block[i] = (block[i] & 15) | ((d >> (4 * j)) as u8) << 4;
                }
            } else {
                block[..2].copy_from_slice(&d.to_le_bytes());
            }
        }
        let m = GgufMatrix::from_bytes(kind, &bytes, no as usize, ni as usize).unwrap();
        let cw = be.upload_weight(&WeightRef::Gguf(&m)).unwrap();
        let (k, w) = Wg::of(&cw).unwrap();
        let tab = be.upload_bytes(std::ptr::from_ref(&w).cast(), std::mem::size_of_val(&w)).unwrap();
        let grid = (no.div_ceil(128), rows.div_ceil(64));
        for mode in [0, 1] {
            let p = super::GemmH {
                xh,
                y,
                n_in: ni,
                n_out: no,
                rows,
                xs: ni,
                ys,
                mode,
            };
            assert!(be.launch(k.gemmhm, grid, 256, &mut args![w, p]));
            let want = read();
            let grid = (grid.0, ts[0]);
            assert!(be.launch(k.gemmhx, grid, 256, &mut args![tab, p, list, tiles, 1u32]));
            assert!(want == read(), "{kind} mode {mode}");
        }
        super::mem_free(&be.cu, tab);
        be.free_weight(&cw);
    }
    for ptr in [xh, list, tiles, y] {
        super::mem_free(&be.cu, ptr);
    }
}

/// Partial prompt tiles and padded row strides must preserve both sums
/// and leave padding untouched. Include multiple adapter strengths.
#[test]
fn gb10_lora_tiles_match_rows() {
    let Some(be) = super::tests::backend() else { return };
    if !be.integrated || be.sm != (12, 1) {
        return;
    }
    let down = be.func("dlora_down").unwrap();
    let down8 = be.func("dlora_down8").unwrap();
    let up = be.func("dlora_up").unwrap();
    let up8 = be.func("dlora_up8").unwrap();
    let upload = |v: &[f32]| be.upload_bytes(v.as_ptr().cast(), v.len() * 4).unwrap();
    let src = |n: u32| upload(&(0..n).map(|i| ((i * 137 % 131) as f32 - 65.) / 173.).collect::<Vec<_>>());
    let read = |ptr, init: &[f32], reset: bool| {
        let mut v = init.to_vec();
        assert!(be.dtoh(&mut v, ptr));
        if reset {
            assert!(be.htod(ptr, init));
        }
        v.into_iter().map(f32::to_bits).collect::<Vec<_>>()
    };
    for (rows, r, nch, n_out, has_gate) in [(33u32, 8u32, 1u32, 1025u32, 0u32), (48, 32, 12, 4096, 1), (63, 256, 4, 2555, 1)] {
        let n_in = nch * 1024;
        let (tx, tu, ty, tg) = (n_in + 12, r * nch + 4, n_out + 8, 3u32);
        let (a, x, bt, gate) = (src(n_in * r), src(tx * rows), src(n_out * r), src(tg * rows));
        let sc = upload(&(0..r).map(|i| f32::from_bits(i % 3)).collect::<Vec<_>>());
        let st = upload(&[-0.75, 0., 1.25]);
        let u0 = vec![7.5; (tu * rows) as usize];
        let y0 = vec![-1.25; (ty * rows) as usize];
        let (u, y) = (upload(&u0), upload(&y0));
        assert!(be.launch3(down, (r * nch, 1, rows), 256, &mut args![a, x, u, n_in, r, tx, tu]));
        let want = read(u, &u0, true);
        assert!(be.launch3(
            down8,
            (r / 8, nch, rows.div_ceil(8)),
            256,
            &mut args![a, x, u, n_in, r, tx, tu, rows]
        ));
        assert!(want == read(u, &u0, false), "down {rows}x{r}");
        assert!(be.launch3(
            up,
            (n_out.div_ceil(256), 1, rows),
            256,
            &mut args![bt, sc, st, u, y, gate, r, nch, n_out, has_gate, tu, ty, tg]
        ));
        let want = read(y, &y0, true);
        assert!(be.launch3(
            up8,
            (n_out.div_ceil(256), 1, rows.div_ceil(8)),
            256,
            &mut args![bt, sc, st, u, y, gate, r, nch, n_out, has_gate, tu, ty, tg, rows]
        ));
        assert!(want == read(y, &y0, false), "up {rows}x{r}");
        for ptr in [a, x, bt, gate, sc, st, u, y] {
            super::mem_free(&be.cu, ptr);
        }
    }
}

/// Four-stream Qwen4 reads agree bit for bit with a Stream-K
/// projection and dew_t. Include a short last tile and padded rows.
#[test]
fn gb10_hc_read_matches_split_tiles() {
    use crate::ggml::{GgmlType, GgufMatrix, random_blocks};
    let Some(be) = super::tests::backend() else { return };
    if !be.integrated || be.sm != (12, 1) {
        return;
    }
    let mut seed = 71;
    let bytes = random_blocks(GgmlType::Q8_0, 8192 * 8, &mut seed);
    let mut m = GgufMatrix::from_bytes(GgmlType::Q8_0, &bytes, 8192, 256).unwrap();
    m.set_factor(0.03125).unwrap();
    let cw = be.upload_weight(&WeightRef::Gguf(&m)).unwrap();
    let (k, w) = Wg::of(&cw).unwrap();
    assert!(!k.gemmq_hc.is_null());
    let ew = be.func("dew_t").unwrap();
    let upload = |v: &[f32]| be.upload_bytes(v.as_ptr().cast(), v.len() * 4).unwrap();
    let (xs, ys) = (8200u32, 2050u32);
    let max_t = 513;
    let fix = upload(&vec![0.; super::gemmq_fix_floats()]);
    let flag = upload(&[0.; 65]);
    let src = |n: u32| upload(&(0..n).map(|i| ((i % 79) as f32 - 39.) / 53.).collect::<Vec<_>>());
    let xn = src(xs * max_t);
    let xq = src(max_t * 256 / 4);
    let xd = upload(&(0..max_t * 16).map(|i| (i % 17) as f32 * 0.00013).collect::<Vec<_>>());
    let gate = upload(&vec![0.; (max_t * 8192) as usize]);
    let init = vec![1234.; (max_t * ys) as usize];
    let y = upload(&init);
    let read = || {
        let mut buf = init.clone();
        assert!(be.dtoh(&mut buf, y));
        assert!(be.htod(y, &init));
        buf.into_iter().map(f32::to_bits).collect::<Vec<_>>()
    };
    // 48 blocks split some tiles when the number of token tiles
    // is not a multiple of three. Check both cases at both heights.
    for (tile, rows) in [(0, 511u32), (0, 513), (1, 383), (1, 511)] {
        let (_, bm, _, threads, ks, _) = super::GEMMQ_TILES[tile];
        let blocks = 48u32;
        let shm = super::gemmq_shmem(bm, 128, ks);
        let p = super::GemmQ {
            xq,
            xd,
            y: gate,
            st: flag + 4,
            flag,
            n_in: 256,
            n_out: 8192,
            rows,
            ys: 8192,
            seq: super::gemmq_seq(),
            ..Default::default()
        };
        assert!(be.launch_shm(k.gemmq[tile], (blocks, 1, 1), threads, shm, &mut args![w, p, fix]));
        assert!(be.launch(
            ew,
            (8, rows),
            256,
            &mut args![gate, xn, y, 2048u32, 4u32, 4f32, 0.25f32, 0f32, 8192u32, xs, ys]
        ));
        let want = read();
        let p = super::GemmQ { y, ys, ..p };
        assert!(be.launch(k.gemmq_hc, (128, rows.div_ceil(64)), 128, &mut args![w, p, xn, xs, bm, blocks]));
        assert!(want == read(), "tile {bm}, {rows} rows");
    }
    for ptr in [fix, flag, xn, xq, xd, gate, y] {
        super::mem_free(&be.cu, ptr);
    }
    be.free_weight(&cw);
}

/// The entries of each expert may arrive in any order, but the
/// list must be a permutation grouped by expert and the tiles must
/// cover each entry exactly once, including empty card pieces.
#[test]
fn grouped_expert_tiles_cover_rows_and_pieces() {
    let Some(be) = super::tests::backend() else { return };
    let group = be.func("dmoe_group").unwrap();
    for (ne, per, t, k, bm) in [
        (1u32, 1u32, 70u32, 1u32, MOE_BM),
        (33, 8, 157, 4, MOE_BM),
        (256, 256, 161, 8, MOE_BM),
        (1024, 87, 257, 8, MOE_BM),
        (160, 160, 2048, 16, 128),
        (160, 37, 1535, 16, 128),
    ] {
        let n = t * k;
        let ss = 2 * k + 1;
        let mut ids = vec![0u32; (ss * t) as usize];
        let mut counts = vec![0u32; ne as usize];
        for i in 0..n {
            let e = if i % k == 0 { 0 } else { ne - 1 - i % (ne / 2) };
            ids[(i / k * ss + i % k) as usize] = e;
            counts[e as usize] += 1;
        }
        let stride = 1 + 3 * (ne + n.div_ceil(MOE_BM));
        let mut expected = vec![u32::MAX; (stride * ne.div_ceil(per)) as usize];
        let mut off = 0;
        for (j, (piece, out)) in counts.chunks(per as usize).zip(expected.chunks_mut(stride as usize)).enumerate() {
            let mut nt = 0;
            for (e, &count) in piece.iter().enumerate() {
                for b in (0..count).step_by(bm as usize) {
                    let p = 1 + 3 * nt;
                    out[p..p + 3].copy_from_slice(&[j as u32 * per + e as u32, off + b, bm.min(count - b)]);
                    nt += 1;
                }
                off += count;
            }
            out[0] = nt as u32;
        }
        let mut out = vec![f32::from_bits(u32::MAX); n as usize + expected.len()];
        let sel = be.upload_bytes(ids.as_ptr().cast(), 4 * ids.len()).unwrap();
        let list = be.upload_bytes(out.as_ptr().cast(), 4 * out.len()).unwrap();
        let tiles = list + 4 * n as u64;
        assert!(be.launch(group, (1, 1), 1024, &mut args![sel, ss, t, k, ne, bm, list, tiles, per, stride]));
        assert!(be.dtoh(&mut out, list));
        let mut got: Vec<_> = out.into_iter().map(f32::to_bits).collect();
        assert_eq!(got.split_off(n as usize), expected);
        let grouped = got.iter().map(|i| ids[(i / k * ss + i % k) as usize]);
        let reference = counts
            .iter()
            .enumerate()
            .flat_map(|(e, &n)| std::iter::repeat_n(e as u32, n as usize));
        assert!(grouped.eq(reference));
        got.sort_unstable();
        assert!(got.into_iter().eq(0..n));
        super::mem_free(&be.cu, sel);
        super::mem_free(&be.cu, list);
    }
}

/// A final half warp, padded rows, E2M1 ties, signed zeros, NaNs,
/// tiny and saturated blocks. Compare the quantized values to the
/// CPU and the half rows and overflow report to a separate dhalf_t.
#[test]
fn nvfp4_activation_matches_cpu_and_separate_half() {
    let Some(be) = super::tests::backend() else { return };
    let (ew, quant, half) = (
        be.func("dew_t").unwrap(),
        be.func("dnvfp4_th").unwrap(),
        be.func("dhalf_t").unwrap(),
    );
    let (n, t, xs, ys) = (272u32, 3u32, 275u32, 277u32);
    let mut input: Vec<f32> = (0..t * xs).map(|i| (i as f32 * 0.055).sin()).collect();
    input[..16].copy_from_slice(&[
        6., 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5., -6., -0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -5.,
    ]);
    input[16..32].fill(1e-30);
    input[32..48].fill(-0.);
    input[48] = f32::NAN;
    input[49] = -0.;
    input[50] = f32::INFINITY;
    input[51] = -f32::INFINITY;
    let upload = |v: &[f32]| be.upload_bytes(v.as_ptr().cast(), std::mem::size_of_val(v)).unwrap();
    let a = upload(&input);
    let grid = (n.div_ceil(256), t);
    for (scale, sc) in [(1f32, 1f32), (0.0015, 0.5), (1., 128.)] {
        let gs = 1. / scale;
        let mut want = vec![42f32; (t * ys) as usize];
        for (src, dst) in input.chunks_exact(xs as usize).zip(want.chunks_exact_mut(ys as usize)) {
            dst[..n as usize].copy_from_slice(&src[..n as usize]);
            crate::glimmer::nvfp4_act(&mut dst[..n as usize], n as usize, scale);
        }
        let run = |fused: bool| {
            let out = upload(&vec![42f32; want.len()]);
            let words = (t * n / 2) as usize;
            let h = upload(&vec![0f32; words + 2]);
            let (flag, top) = (h + (4 * words) as u64, h + (4 * words + 4) as u64);
            if fused {
                assert!(be.launch(quant, grid, 256, &mut args![a, out, n, gs, xs, ys, h, flag, sc, top]));
            } else {
                assert!(be.launch(ew, grid, 256, &mut args![a, a, out, n, 8u32, gs, 0f32, 0f32, xs, xs, ys]));
                assert!(be.launch(half, ((n / 2).div_ceil(256), t), 256, &mut args![out, n, ys, h, flag, sc, top]));
            }
            let mut values = vec![0f32; want.len()];
            let mut halves = vec![0f32; words + 2];
            assert!(be.dtoh(&mut values, out) && be.dtoh(&mut halves, h));
            super::mem_free(&be.cu, out);
            super::mem_free(&be.cu, h);
            for (i, (x, y)) in values.iter().zip(&want).enumerate() {
                assert_eq!(x.to_bits(), y.to_bits(), "index {i}, {x} vs {y}, scale {scale}");
            }
            assert_eq!(halves[words].to_bits(), u32::from(sc > 1.0));
            halves.into_iter().map(f32::to_bits).collect::<Vec<_>>()
        };
        assert_eq!(run(true), run(false));
    }
    super::mem_free(&be.cu, a);
}

/// Fused prompt rounding must give the separate dq8_t's bytes, scale
/// pairs and non-finite flag, including on padded rows and partial blocks.
#[test]
fn prompt_epilogues_match_separate_rounding() {
    let Some(be) = super::tests::backend() else { return };
    let round = be.gg_kernels(crate::ggml::GgmlType::Q8_0).unwrap().dq8_t;
    let upload = |v: &[u32]| be.upload_bytes(v.as_ptr().cast(), std::mem::size_of_val(v)).unwrap();
    let mut seed = 5u32;
    let mut data = |n: usize| {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed as i32 as f32 / 2147483648.0).to_bits()
            })
            .collect::<Vec<_>>()
    };
    let t = 5u32;
    for (n, stride, mode) in [
        (8192u32, 8256u32, None),
        (288, 288, Some(0u32)),
        (512, 512, Some(1)),
        (32, 32, Some(3)),
    ] {
        let (ys, is, xs, eps) = (2112u32, 64u32, 8256u32, 1e-6f32);
        let mut raw = data((t * ys) as usize);
        raw[..mode.map_or(ys as usize, |_| n as usize * 2)].fill(0);
        let (inj, w) = (upload(&data((t * is) as usize)), upload(&data(8192)));
        let x0 = data((t * xs) as usize);
        for bad in [false, true] {
            if bad {
                raw[mode.map_or(ys as usize + 7, |_| n as usize * 2 + 7)] = f32::INFINITY.to_bits();
            }
            let src = upload(&raw);
            let run = |fused: bool| {
                let x = upload(&x0);
                let mut results = Vec::new();
                let mut buffer = |words: u32| {
                    let v = vec![0u32; words as usize];
                    let ptr = upload(&v);
                    results.push((ptr, v));
                    ptr
                };
                let (out, q, d, flag) = (buffer(t * stride), buffer(t * n / 4), buffer(t * n / 16), buffer(1));
                let (oq, od) = if fused { (q, d) } else { (0u64, 0u64) };
                if let Some(gelu) = mode {
                    let f = be.func("dmoe_glu_f").unwrap();
                    assert!(be.launch(f, (n.div_ceil(256), t), 256, &mut args![src, out, n, gelu, oq, od, flag]));
                } else {
                    let f = be.func("dhc_norm").unwrap();
                    assert!(be.launch(
                        f,
                        (4, t),
                        1024,
                        &mut args![src, inj, x, out, w, eps, ys, is, xs, stride, oq, od, flag]
                    ));
                }
                if !fused {
                    assert!(be.launch(round, (n.div_ceil(256), t), 256, &mut args![out, n, stride, q, d, flag]));
                }
                let mut host = Vec::new();
                for (ptr, mut v) in results {
                    // SAFETY: ptr is the live device copy of v.
                    assert_eq!(unsafe { be.cu.cuMemcpyDtoH_v2(v.as_mut_ptr().cast(), ptr, v.len() * 4) }, 0);
                    super::mem_free(&be.cu, ptr);
                    host.push(v);
                }
                super::mem_free(&be.cu, x);
                assert_eq!(host[3], [u32::from(bad)]);
                host
            };
            let (separate, fused) = (run(false), run(true));
            if !bad {
                assert!(separate == fused, "different rows or rounding for {mode:?}");
            }
            super::mem_free(&be.cu, src);
        }
        super::mem_free(&be.cu, w);
        super::mem_free(&be.cu, inj);
    }
}

/// Straddle the first sparse query with padded strides, a partial group of queries,
/// a partial tile of keys, and both full and partial rotary heads. Compare even
/// the untouched rows and padding to catch a write past a query's complete keys.
#[test]
fn qsa_tiled_scores_match_individual_queries() {
    let Some(be) = super::tests::backend() else { return };
    let (qs, ss, css, t, end) = (640u32, 576u32, 144u32, 53u32, 2093u32);
    let upload = |data: &[u32]| be.upload_bytes(data.as_ptr().cast(), std::mem::size_of_val(data)).unwrap();
    let mut seed = 12345u32;
    let mut random = |n: u32| {
        upload(
            &(0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed as i32 as f32 / 2147483648.0).to_bits()
                })
                .collect::<Vec<_>>(),
        )
    };
    let (q, vc, w, cs) = (random(t * qs), random(end * 128), random(128), random(t * css));
    let sp = upload(&(end - t..end).flat_map(|i| [i, 0, 0, 0]).collect::<Vec<_>>());
    for half_rot in [16, 64] {
        let p = QselP {
            nh: 4,
            d: 128,
            half_rot,
            r: 4,
            top: 512,
            eps: 1e-6,
            scale: 0.089,
            _p: 0,
        };
        let run = |name: &str| {
            let mut out = vec![u32::MAX; (ss * t) as usize];
            let sc = upload(&out);
            let f = be.func(name).unwrap();
            let grid = ss.div_ceil(256);
            match name {
                "dqsa_score_tile" => {
                    assert!(be.launch(
                        f,
                        (ss / 64, t.div_ceil(16)),
                        512,
                        &mut args![q, vc, w, sc, cs, sp, p, qs, ss, css, t]
                    ));
                }
                "dqsa_score4" => {
                    for j in 0..t as u64 {
                        let at = |addr, stride| addr + j * stride as u64 * 4;
                        let (a, b, c, d) = (at(q, qs), at(sc, ss), at(cs, css), at(sp, 4));
                        assert!(be.launch(f, (grid, 1), 256, &mut args![a, vc, w, b, c, d, p]));
                    }
                }
                "dqsa_score4_r" => {
                    let kv = [0, vc].repeat(t as usize);
                    let table = be.upload_bytes(kv.as_ptr().cast(), kv.len() * 8).unwrap();
                    assert!(be.launch(f, (grid, t), 256, &mut args![q, table, w, sc, cs, sp, p, qs, ss, css]));
                    super::mem_free(&be.cu, table);
                }
                _ => assert!(be.launch(f, (grid, t), 256, &mut args![q, vc, w, sc, cs, sp, p, qs, ss, css])),
            }
            // SAFETY: sc is the device copy of the same buffer, still live.
            assert_eq!(unsafe { be.cu.cuMemcpyDtoH_v2(out.as_mut_ptr().cast(), sc, out.len() * 4) }, 0);
            super::mem_free(&be.cu, sc);
            out
        };
        let expected = run("dqsa_score_t");
        if be.sm == (12, 1) && be.integrated {
            // This small grid takes multiple strides over the keys.
            for name in ["dqsa_score4", "dqsa_score4_t", "dqsa_score4_r"] {
                let scores = run(name);
                for (i, (a, b)) in scores.iter().zip(&expected).enumerate() {
                    assert_eq!(a, b, "{name} score {i}, half_rot {half_rot}");
                }
            }
        }
        let got = run("dqsa_score_tile");
        assert_eq!(got[0], u32::MAX);
        assert_ne!(got[((t - 1) * ss) as usize], u32::MAX);
        for (i, (a, b)) in got.iter().zip(&expected).enumerate() {
            assert_eq!(a, b, "score {i}, half_rot {half_rot}");
        }
    }
    for addr in [q, vc, w, cs, sp] {
        super::mem_free(&be.cu, addr);
    }
}

/// The select kernel must keep the lower block on exact ties, include
/// every partial tail position and leave dense rows completely untouched.
#[test]
fn qsa_radix_selection_matches_stable_sort() {
    let Some(be) = super::tests::backend() else { return };
    let top = 512u32;
    let r = 4u32;
    let ls = top * r + 16;
    let ss = 16_384u32;
    let upload = |data: &[u32]| be.upload_bytes(data.as_ptr().cast(), std::mem::size_of_val(data)).unwrap();
    let mut sp = Vec::new();
    let mut scores = Vec::new();
    let mut expected = Vec::new();
    for (row, end) in [2051, 2052, 2053, 2602, 4111, 8540, 16254, 28767, 35981, 65535]
        .into_iter()
        .enumerate()
    {
        sp.extend_from_slice(&[end - 1, 0, 0, 0]);
        let nb = end / r;
        let vals: Vec<f32> = (0..ss)
            .map(|j| match row % 5 {
                0 => {
                    if j % 2 == 0 {
                        0.
                    } else {
                        -0.
                    }
                }
                1 => (j * 97 % 107) as f32 - 51.,
                2 => f32::from_bits(1.0f32.to_bits() + j * 53 % 251),
                3 => j as f32,
                _ => (j as f32).sin(),
            })
            .collect();
        scores.extend(vals.iter().map(|v| v.to_bits()));
        let mut out = Vec::new();
        if nb > top {
            let mut keys = (0..nb).collect::<Vec<_>>();
            keys.sort_by(|&a, &b| vals[b as usize].partial_cmp(&vals[a as usize]).unwrap());
            keys.truncate(top as usize);
            keys.sort_unstable();
            for k in keys {
                out.extend(k * r..(k + 1) * r);
            }
            out.extend(nb * r..end);
        }
        out.resize(ls as usize, u32::MAX);
        expected.extend(out);
    }
    let count = sp.len() as u32 / 4;
    let (sc, sp) = (upload(&scores), upload(&sp));
    let f = be.func("dqsa_topk_t").unwrap();
    for block in [512, 1024] {
        let mut got = vec![u32::MAX; expected.len()];
        let sel = upload(&got);
        assert!(be.launch(f, (count, 1), block, &mut args![sc, sel, sp, top, r, ss, ls]));
        // SAFETY: sel is the same size as got and alive until after the copy.
        assert_eq!(unsafe { be.cu.cuMemcpyDtoH_v2(got.as_mut_ptr().cast(), sel, got.len() * 4) }, 0);
        super::mem_free(&be.cu, sel);
        for (i, (x, y)) in got.iter().zip(&expected).enumerate() {
            assert_eq!(x, y, "block {block}, position {i}");
        }
    }
    for addr in [sc, sp] {
        super::mem_free(&be.cu, addr);
    }
}

/// Rows a warp of the affine Q4 sweeps (`Q4AT_ROWS` in `cuda_decode.cu`).
const Q4AT_ROWS: u32 = 2;

/// Rows a warp of the affine Q4 one-token matvecs (`dmvq_q4a`, `dmvqp_q4a`, `dmvq3_q4a`:
/// `Q4A1_ROWS` in `cuda_decode.cu`, defined from this); each row's sums are the same whatever it
/// is. `OXINFER_CUDA_Q4A_ROWS` (1 to 4) sets it.
pub(super) fn q4a1_rows() -> u32 {
    static R: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *R.get_or_init(|| {
        std::env::var("OXINFER_CUDA_Q4A_ROWS")
            .ok()
            .and_then(|v| v.parse().ok())
            .map_or(Q4A1_ROWS, |r: u32| r.clamp(1, 4))
    })
}

/// The default of [`q4a1_rows`].
const Q4A1_ROWS: u32 = 1;

/// Whether decode plans take affine Q4 matrices (the INT4 releases') on int8 rows of x
/// ([`COp::Mq4a`]) rather than on the f32 matvec (`dmv_q4a`); `OXINFER_CUDA_Q4A_I8=0` keeps the
/// latter.
fn q4a_i8_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OXINFER_CUDA_Q4A_I8").map_or(true, |v| v != "0"))
}

/// Whether the affine Q4 matvecs' stores over one x (q / k / v) take one launch ([`COp::Mq4a3`]:
/// `dmvq3_q4a`, `dmvq3t_q4a`, each row's sums the same); `OXINFER_CUDA_Q4A3=0` launches each.
fn q4a3_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OXINFER_CUDA_Q4A3").map_or(true, |v| v != "0"))
}

/// The int8 planes of x for the affine Q4 matvecs of `g`'s plans ([`COp::Mq4a`]): the CPU's
/// decode kernels' for the model, [`crate::model::DENSE_DECODE_PLANES`] for a dense model
/// unless the model's own planes are on the graph (routed experts, `OXINFER_GEMMA_ACT_PLANES`);
/// `OXINFER_CUDA_Q4A_PLANES=N` (1 to 3) sets it.
fn q4a_planes(g: &Graph) -> usize {
    static ENV: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let own = if g.act_planes > 0 {
        act_planes(g)
    } else {
        crate::model::DENSE_DECODE_PLANES
    };
    ENV.get_or_init(|| std::env::var("OXINFER_CUDA_Q4A_PLANES").ok().and_then(|v| v.parse().ok()))
        .unwrap_or(own)
        .clamp(1, MAX_PLANES)
}

/// A bit of [`COp::Gmv`]'s mode: an NVFP4 matvec over the output of an NVFP4 MLP's quantizer
/// (`Ew::Nvfp4Act`), whose values it reads as exact integers ([`CudaPlan::launch_mvf4`]).
const MODE_F4: u32 = 4;

impl COp {
    /// The op's kind, for the traces.
    fn kind(&self) -> &'static str {
        match self {
            COp::Unpack { .. } => "dfloat11",
            COp::Mv { fk: Some(_), .. } => "matvec",
            COp::Mv { .. } => "matvec-1",
            COp::Mq4a { .. } | COp::Mq4a3 { .. } => "matvec-q4a",
            COp::Gmv { .. } | COp::Gmv3 { .. } => "matvec-ggml",
            COp::Topk { .. } => "topk",
            COp::Experts { .. } => "experts",
            COp::GExperts { .. } => "experts-ggml",
            COp::PleGate { .. } => "ple-gate",
            COp::LoopBlend { .. } => "loop-blend",
            COp::BlockConv { .. } => "block-conv",
            COp::QsaKey { .. } => "qsa-key",
            COp::QsaSel { .. } => "qsa-select",
            COp::Norm { .. } => "norm",
            COp::AddNorm { .. } => "add-norm",
            COp::QkRope { .. } => "qk-rope",
            COp::Attn { .. } => "attention",
            COp::GdnConv { .. } => "gdn-conv",
            COp::GdnRule { .. } => "gdn-rule",
            COp::Mamba2 { .. } => "mamba2",
            COp::Glu { .. } => "glu",
            COp::Ew { .. } => "ew",
            COp::LoraDown { .. } | COp::LoraUp { .. } => "lora",
            COp::QaFix { .. } => "affine-offsets",
        }
    }

    /// The kind with a matvec's shape (`OXINFER_GPU_PLAN_DEBUG`).
    fn describe(&self) -> String {
        match *self {
            COp::Gmv { n_out, n_in, w2, mode, .. } => {
                format!(
                    "matvec-ggml {n_out} x {n_in}{}, mode {mode}",
                    if w2.is_some() { ", gate / up pair" } else { "" }
                )
            }
            COp::Gmv3 { n, n_in, .. } => format!("matvec-ggml {} + {} + {} x {n_in}", n[0], n[1], n[2]),
            COp::Mv { n_out, n_in, mode, .. } => format!("matvec {n_out} x {n_in}, mode {mode}"),
            COp::Mq4a { n_out, n_in, mode, .. } => format!("matvec-q4a {n_out} x {n_in}, mode {mode}"),
            COp::Mq4a3 { n, n_in, .. } => format!("matvec-q4a {} + {} + {} x {n_in}", n[0], n[1], n[2]),
            COp::Ew { kind, n, .. } => format!("ew kind {kind} of {n}"),
            _ => self.kind().to_string(),
        }
    }
}

enum COp {
    Unpack {
        launch: super::dfloat11::Launch,
        dst: u64,
    },
    Mv {
        f: F,
        /// The one-token kernel uses a block per output (`dmv_row`, mode 0).
        row: bool,
        /// Sweeps of the weights for multi-token steps.
        fk: Option<MvMulti>,
        /// Without `fk` (the routers' f32 matvec), the one-token kernel over every token of a
        /// multi-token step at once (`dmv_f32_t`; null: a launch per token).
        ft: F,
        w: Dw,
        w2: Dw,
        x: P,
        y: P,
        n_out: u32,
        n_in: u32,
        mode: u32,
        gate: P,
    },
    /// An affine Q4 matvec (the INT4 releases' codes with an offset per group) on int8 rows of x,
    /// as the CPU's decode kernels take it ([`CudaPlan::launch_mq4a`]): `quant` (`dq8a_x`), then
    /// `f` (`dmvq_q4a`, `dmvqp_q4a` a grid row per token, `dmvqt_q4a`, `dmvqpt_q4a` sweeps of up
    /// to `MVQT` tokens: the same bits); mode 0 store, 1 add, 2 / 3 a SiLU / GELU gate / up pair.
    Mq4a {
        quant: F,
        f: [F; 4],
        /// The int8 planes of x (the CPU's: [`q4a_planes`]).
        np: u32,
        w: Dw,
        w2: Dw,
        x: P,
        y: P,
        n_out: u32,
        n_in: u32,
        mode: u32,
    },
    /// Two or three [`COp::Mq4a`] stores over one x in one launch (decode plans: q / k / v;
    /// `dmvq3_q4a`, sweeps `dmvq3t_q4a`, each matrix's sums its own launch's; `n[2]` 0: two).
    Mq4a3 {
        quant: F,
        f: [F; 2],
        np: u32,
        w: [Dw; 3],
        x: P,
        y: [P; 3],
        n: [u32; 3],
        n_in: u32,
    },
    /// A matvec over a ggml block format (`mv_K`): mode 0 stores, 1 adds; every token of the step
    /// in one launch. `fg`: the GEMM (`gemmi_K`) prefill plans take instead.
    /// Two or three `Gmv` stores over one x in one format (decode plans: q / k / v), one
    /// `mvq3_K` launch (`n[2]` 0: two).
    Gmv3 {
        k: super::GgKernels,
        w: [Wg; 3],
        x: P,
        y: [P; 3],
        n: [u32; 3],
        n_in: u32,
    },
    Gmv {
        k: super::GgKernels,
        w: Wg,
        /// A gate / up pair of one format (`mvp_K`, decode plans only): the up matrix; `mode`
        /// 0 SiLU, 1 GELU.
        w2: Option<Wg>,
        x: P,
        y: P,
        n_out: u32,
        n_in: u32,
        mode: u32,
    },
    Topk {
        f: F,
        logits: P,
        sel: P,
        n: u32,
        k: u32,
        scale: P,
        /// 0 softmax, 1 softmax times `scale[id]`, 2 sigmoid routing (`scale`: the selection
        /// bias, then the factor on the weights); plus 4: the softmax over all `n` logits, not
        /// renormalized over the `k`.
        mode: u32,
    },
    Experts {
        pair: F,
        sum: F,
        /// BF16 gate/up and down over strips of rows shared across tokens on GB10.
        tiled: Option<(F, F)>,
        tab_g: u64,
        tab_u: u64,
        tab_d: u64,
        x: P,
        act: P,
        y: P,
        sel: P,
        h: u32,
        inter: u32,
        k: u32,
        r2off: u32,
        gelu: u32,
        add: u32,
        lora: Option<Box<CxLora>>,
    },
    /// `Op::Experts` over GGUF weights (`mvx_K` of the gate / up format, `mvxs_K` of the down
    /// one): tables of the experts' matrices (`Wg`), every token of a step in one launch.
    GExperts {
        pair: F,
        sum: F,
        tab_g: u64,
        tab_u: u64,
        tab_d: u64,
        x: P,
        act: P,
        y: P,
        sel: P,
        h: u32,
        inter: u32,
        k: u32,
        r2off: u32,
        gelu: u32,
        add: u32,
        /// The pairs of multi-token steps grouped by expert (`mvxg_K`; null: each token's
        /// experts read for it).
        gpair: F,
        /// The int8 pair and down sums (`mvxq_K`, `mvxsq_K`, x and the activations rounded by
        /// `dq8`; null: the f32 kernels), which every step takes when present (a multi-token
        /// step a grid row per token: the single-token steps' bits).
        qpair: F,
        /// Optional tiled grids for batched expert projections on GB10.
        qpair_t: F,
        qsum: F,
        qsum_t: F,
        dq8: F,
        lora: Option<Box<CxLora>>,
        /// Prefill plans: the grouped GEMMs (`gemmhx_K`) of the gate / up format and of the down
        /// one (null: none, the steps take `gpair`), over `n_exp` experts.
        gx: (F, F),
        /// The 128-row tile for both projections of native BF16 experts on GB10.
        gx2: F,
        /// The same on int8 (`gemmqx_K`, with the plan's int8 GEMM: x and the activations
        /// rounded by `dq8`), or null.
        gq: (F, F),
        /// Four-step GEMMs of the gate / up pair and down projection on GB10.
        gq4: (F, F),
        /// The same on the exact GEMM (`gemmix_K`: a plan with planes), or null.
        gi: (F, F),
        dq8t: F,
        /// `dq8_p`: the rounding in several planes (null without the int8 GEMM).
        dq8p: F,
        n_exp: u32,
    },
    /// `Op::PleGate`: a block per stream (`dple_gate`).
    PleGate {
        f: F,
        k: P,
        q: P,
        v: P,
        out: P,
        n: u32,
        hc: u32,
    },
    /// `Op::BlockConv` (`dblock_conv`).
    BlockConv {
        f: F,
        x: P,
        k: P,
        base: P,
        out: P,
        n: u32,
        taps: u32,
        group: u32,
    },
    /// `Op::LoopBlend`: a block per stream (`dloop_blend`).
    LoopBlend {
        f: F,
        a: P,
        u: P,
        v: P,
        out: P,
        coef: P,
        n: u32,
        hc: u32,
        has_u: u32,
        eps: f32,
    },
    /// `Op::QsaKey` (`dqsa_key`): the raw key and the pooled one into cache `kv` and the step's
    /// new rows.
    QsaKey {
        f: F,
        k: P,
        kv: usize,
        kout: P,
        vout: P,
        w: P,
        cs: P,
        p: QkeyP,
    },
    /// `Op::QsaSelect`: scores for one token, several tokens or
    /// independent sessions, then selection by `dqsa_topk`.
    QsaSel {
        score: F,
        score_t: F,
        score_r: F,
        topk: F,
        q: P,
        kv: usize,
        w: P,
        cs: P,
        scores: P,
        sel: P,
        p: QselP,
        blocks: u32,
    },
    Norm {
        f: F,
        x: P,
        out: P,
        w: P,
        p: NormP,
        rows: u32,
        threads: u32,
    },
    AddNorm {
        f: F,
        y: P,
        x: P,
        out: P,
        wy: P,
        wn: P,
        n: u32,
        eps: f32,
        scale: f32,
        has_next: u32,
        threads: u32,
    },
    QkRope {
        f: F,
        qkv: P,
        qo: P,
        kv: usize,
        kout: P,
        vout: P,
        qn: P,
        kn: P,
        cs: P,
        p: QkP,
    },
    Attn {
        f: F,
        /// The kernel over a batch of tokens (multi-token and prefill plans; else null).
        ft: F,
        /// The kernel over batched rows, each on its own cache (`dattnr_*` or
        /// QSA's `dattnsr_*` on multi-token plans, else null).
        fr: F,
        /// The tensor-core kernel over the whole step (`dfattn_D`: fast prefill plans, head
        /// dimensions 64, 128, 256 and 512; else null).
        fa: F,
        /// Its variant with the group's heads in one block and streamed tiles (`dfattn2_D`;
        /// null with `fa`), taken for steps over at least `fa2_from` positions.
        fa2: F,
        fa2_from: usize,
        /// `Op::AttendSel` on fast prefill plans: the tensor-core kernel over each token's
        /// selected blocks (`dfattns_D`) and the bits it reads them from (`dqsa_mask_t`; else
        /// null). `fa` then takes the steps that select every block (causal attention).
        fs: F,
        mask: F,
        combine: F,
        q: P,
        out: P,
        kv: usize,
        gate: P,
        p: AttnP,
        grp: u32,
        hd: u32,
        /// `Op::AttendSel`: the positions `Op::QsaSelect` listed (`f` then `dattns_*`, `p.block`
        /// 4; else 0).
        idx: P,
    },
    GdnConv {
        f: F,
        x: P,
        out: P,
        state: usize,
        w: P,
        dim: u32,
        kc: u32,
        /// Multi-token plans: where the inputs are kept for a replay (consecutive rows).
        save: P,
        /// Prefill plans: every token of the step at once (`dgdn_conv_p`), when the output
        /// shares no buffer with the input.
        par: bool,
        /// Mamba-2's convolution: a bias under the SiLU (address 0: none).
        bias: P,
    },
    /// `Op::Mamba2` (`dmamba2_t`): the tokens of a step in order, in one launch.
    Mamba2 {
        f: F,
        xbc: P,
        z: P,
        dt: P,
        out: P,
        state: usize,
        /// `a`, `d`, `dt_bias`: a value per head each.
        cst: P,
        p: Mamba2P,
    },
    GdnRule {
        f: F,
        c: P,
        z: P,
        b: P,
        a: P,
        out: P,
        state: usize,
        cst: P,
        p: GdnP,
        threads: u32,
        /// Kept c, z, b, a rows (multi-token plans) and their lengths.
        save: [P; 4],
        lens: [u32; 4],
        /// Prefill plans: the rule in three launches (`dgdn_seq_HDK` between the per-token
        /// parts, see `cuda_decode.cu`), when the output shares no buffer with the inputs;
        /// `seq_warp`: `dgdn_seqw_HDK`, a warp per column of the state (fast plans);
        /// `seq_blocks`: blocks per value head of `dgdn_seqb*`, else zero.
        seq: F,
        seq_warp: bool,
        seq_blocks: u32,
        /// Fast prefill plans: the rule in chunks (`dgdn_ca_HDK`, `dgdn_cb_HDK_JW` in place of
        /// `seq`, see `cuda_decode.cu`), `chunk_jw` the state's columns a block of the second
        /// takes; null without.
        chunk: [F; 2],
        chunk_jw: u32,
    },
    Glu {
        f: F,
        g: P,
        u: P,
        out: P,
        n: u32,
        gelu: u32,
    },
    Ew {
        f: F,
        a: P,
        b: P,
        out: P,
        n: u32,
        kind: u32,
        p: [f32; 3],
    },
    /// `Op::LoraDown`: partial sums of `u = A x` over chunks of `LORA_CHUNK` inputs.
    LoraDown {
        f: F,
        tile: F,
        a: P,
        x: P,
        u: P,
        n_in: u32,
        r: u32,
        nch: u32,
    },
    /// An affine Q4 matrix's offsets in a prefill plan: y += M S, S the rows' sums over each
    /// group of `group` values (`sum`: `dq4a_sums`, into `PfFuncs::qa`), M the matrix's n_out x
    /// gpr bf16 offsets at `off` (`fix`: `dq4a_fix`), after the GEMM of its codes.
    QaFix {
        sum: F,
        fix: F,
        x: P,
        y: P,
        off: u64,
        n_out: u32,
        gpr: u32,
        group: u32,
    },
    /// `Op::LoraUp`: `y += g sum_k u_k S_k bt_k` (`str`: the strengths).
    LoraUp {
        f: F,
        tile: F,
        bt: P,
        sc: P,
        str: P,
        u: P,
        y: P,
        gate: P,
        r: u32,
        nch: u32,
        n_out: u32,
    },
}

/// The LoRA updates of a `COp::Experts` (`Experts::lora`): kernels, the stacks (A, B^T,
/// strength ids, rank), the strengths, the raw gate / up outputs and the low-rank scratch.
struct CxLora {
    down: F,
    act: F,
    up: F,
    gate_up: Option<(P, P, P, u32)>,
    dn: Option<(P, P, P, u32)>,
    str: P,
    raw: P,
    u: P,
}

impl COp {
    /// The addresses of the matrices the op reads (0: none), for streamed units: each must lie
    /// in the memory of the unit whose ops the op is among.
    fn weight_addrs(&self) -> Vec<u64> {
        let wg = |w: &Wg| [w.q, w.s, w.ef];
        let v: Vec<u64> = match self {
            COp::Mv { w, w2, .. } | COp::Mq4a { w, w2, .. } => vec![w.q, w.s, w.o, w2.q, w2.s, w2.o],
            COp::Gmv { w, w2, .. } => wg(w).into_iter().chain(w2.iter().flat_map(wg)).collect(),
            COp::Gmv3 { w, .. } => w.iter().flat_map(wg).collect(),
            COp::Mq4a3 { w, .. } => w.iter().flat_map(|w| [w.q, w.s, w.o]).collect(),
            COp::QaFix { off, .. } => vec![*off],
            _ => Vec::new(),
        };
        v.into_iter().filter(|&a| a != 0).collect()
    }

    /// Every address of the op, to resolve the region tags once the arena exists.
    fn ptrs(&mut self) -> Vec<&mut u64> {
        match self {
            COp::Unpack { dst, .. } => vec![dst],
            COp::Mv { w, w2, x, y, gate, .. } => vec![&mut w.q, &mut w2.q, &mut x.a, &mut y.a, &mut gate.a],
            COp::Mq4a { w, x, y, .. } => vec![&mut w.q, &mut x.a, &mut y.a],
            COp::Mq4a3 {
                w: [w0, w1, w2],
                x,
                y: [a, b, c],
                ..
            } => vec![&mut w0.q, &mut w1.q, &mut w2.q, &mut x.a, &mut a.a, &mut b.a, &mut c.a],
            COp::Gmv { w, w2, x, y, .. } => {
                let mut v = vec![&mut w.q, &mut x.a, &mut y.a];
                if let Some(up) = w2 {
                    v.push(&mut up.q);
                }
                v
            }
            COp::Gmv3 {
                w: [u, v, w],
                x,
                y: [a, b, c],
                ..
            } => vec![&mut u.q, &mut v.q, &mut w.q, &mut x.a, &mut a.a, &mut b.a, &mut c.a],
            COp::Topk { logits, sel, scale, .. } => vec![&mut logits.a, &mut sel.a, &mut scale.a],
            COp::Experts { x, act, y, sel, lora, .. } | COp::GExperts { x, act, y, sel, lora, .. } => {
                let mut v = vec![&mut x.a, &mut act.a, &mut y.a, &mut sel.a];
                if let Some(l) = lora {
                    let CxLora {
                        gate_up, dn, str, raw, u, ..
                    } = &mut **l;
                    for (a, bt, sc, _) in gate_up.iter_mut().chain(dn.iter_mut()) {
                        v.extend([&mut a.a, &mut bt.a, &mut sc.a]);
                    }
                    v.extend([&mut str.a, &mut raw.a, &mut u.a]);
                }
                v
            }
            COp::PleGate { k, q, v, out, .. } => vec![&mut k.a, &mut q.a, &mut v.a, &mut out.a],
            COp::LoopBlend { a, u, v, out, coef, .. } => vec![&mut a.a, &mut u.a, &mut v.a, &mut out.a, &mut coef.a],
            COp::BlockConv { x, k, base, out, .. } => vec![&mut x.a, &mut k.a, &mut base.a, &mut out.a],
            COp::QsaKey { k, kout, vout, w, cs, .. } => vec![&mut k.a, &mut kout.a, &mut vout.a, &mut w.a, &mut cs.a],
            COp::QsaSel { q, w, cs, scores, sel, .. } => vec![&mut q.a, &mut w.a, &mut cs.a, &mut scores.a, &mut sel.a],
            COp::Norm { x, out, w, .. } => vec![&mut x.a, &mut out.a, &mut w.a],
            COp::AddNorm { y, x, out, wy, wn, .. } => vec![&mut y.a, &mut x.a, &mut out.a, &mut wy.a, &mut wn.a],
            COp::QkRope {
                qkv,
                qo,
                kout,
                vout,
                qn,
                kn,
                cs,
                ..
            } => vec![&mut qkv.a, &mut qo.a, &mut kout.a, &mut vout.a, &mut qn.a, &mut kn.a, &mut cs.a],
            COp::Attn { q, out, gate, idx, .. } => vec![&mut q.a, &mut out.a, &mut gate.a, &mut idx.a],
            COp::GdnConv { x, out, w, save, bias, .. } => vec![&mut x.a, &mut out.a, &mut w.a, &mut save.a, &mut bias.a],
            COp::Mamba2 { xbc, z, dt, out, cst, .. } => vec![&mut xbc.a, &mut z.a, &mut dt.a, &mut out.a, &mut cst.a],
            COp::GdnRule {
                c,
                z,
                b,
                a,
                out,
                cst,
                save,
                ..
            } => {
                let mut v = vec![&mut c.a, &mut z.a, &mut b.a, &mut a.a, &mut out.a, &mut cst.a];
                v.extend(save.iter_mut().map(|s| &mut s.a));
                v
            }
            COp::Glu { g, u, out, .. } => vec![&mut g.a, &mut u.a, &mut out.a],
            COp::Ew { a, b, out, .. } => vec![&mut a.a, &mut b.a, &mut out.a],
            COp::QaFix { x, y, .. } => vec![&mut x.a, &mut y.a],
            COp::LoraDown { a, x, u, .. } => vec![&mut a.a, &mut x.a, &mut u.a],
            COp::LoraUp {
                bt, sc, str, u, y, gate, ..
            } => vec![&mut bt.a, &mut sc.a, &mut str.a, &mut u.a, &mut y.a, &mut gate.a],
        }
    }
}

pub(super) struct CudaPlan<'b> {
    be: &'b CudaBackend,
    id: u64,
    /// The KV caches' and recurrent states' shapes: plans of one model share a session's device
    /// copies (switching between the single- and multi-token plans keeps them).
    layout: u64,
    /// The model whose sessions' KV copies a step of the plan makes ([`kv_owner`]).
    owner: u64,
    /// Most tokens of a step.
    tokens: usize,
    /// Sessions share the arena: one step at a time.
    lock: Mutex<()>,
    /// Device allocations owned by the plan (arena, constants, expert tables).
    owned: Vec<u64>,
    /// In the arena: the steps' parameters (per token: position, first position, tokens, index),
    /// the RoPE rows (`tokens` rows reserved per table), the new keys and values (per cache:
    /// `tokens` key rows, then `tokens` value rows) and the split-attention partials.
    sp: u64,
    cs: u64,
    kvout: (u64, usize),
    /// Bytes of the activation arena (the buffers above among them).
    arena_bytes: usize,
    df_workspace: usize,
    part: u64,
    /// Bytes at `part`.
    part_bytes: usize,
    copy_rows: F,
    router: Option<RouterTiles>,
    ops: Vec<COp>,
    head_from: usize,
    /// (address, floats per row, token stride in floats).
    input: (u64, usize, usize),
    input2: Option<(u64, usize, usize)>,
    hidden: (u64, usize, usize),
    logits: Option<(u64, usize, usize)>,
    capture: Option<(u64, usize, usize)>,
    rope_halves: Vec<usize>,
    kv: Vec<(usize, usize)>,
    /// Per KV cache: the rows of its device copy's ring (0: a row per position) and the window
    /// its readers attend over ([`kv_rings`]).
    ring: Vec<usize>,
    /// Per KV cache: how its device copy holds its rows ([`kv_fmts`]).
    kv_half: Vec<KvFmt>,
    kv_window: Vec<usize>,
    /// The fewest positions a session's KV copies are made for
    /// ([`crate::gpu::decode::split_kv_least`]: a split's plans, the positions its room counted;
    /// 0: as many as the host caches have room for).
    kv_least: usize,
    states: Vec<usize>,
    /// Pinned host memory for the recurrent states on their way down (copies from device memory
    /// to pageable memory run at a fraction of the bus speed), and its size in floats.
    pinned: (*mut f32, usize),
    /// A stream for those copies and an event per state: each state goes down as soon as the
    /// last op writing it has run, under the remaining layers' kernels.
    copy_stream: *mut c_void,
    events: Vec<*mut c_void>,
    /// Per op: the states it writes last, and those it writes first.
    last_writer: Vec<Vec<usize>>,
    first_writer: Vec<Vec<usize>>,
    /// The LoRA strengths' device address, and where to read them before a step.
    strengths: (u64, Vec<crate::lora::Strength>),
    /// The shared expert weights the plan reads.
    _cached: Vec<super::CacheRefs>,
    /// A prefill plan: the kernels over every token of a step.
    pf: Option<PfFuncs>,
    /// The grouped routed experts of a prefill plan (see `COp::GExperts::gx`).
    moe: Option<MoeBufs>,
    /// A fast multi-token plan ([`CudaBackend::build_plan_fast`]): `pf` holds the GEMMs' kernels
    /// only, and everything but the matmuls and the per-token ops without state runs as in the
    /// other multi-token plans.
    fast_mt: bool,
    /// Such a plan with every GGUF matmul on the GEMMs ([`CudaBackend::build_plan_gemm`]).
    gemm_all: bool,
    /// A multi-token plan: the kernels over batched rows ([`DecodePlan::step_rows`]).
    rows: Option<RowFuncs>,
    /// Prefill plans: pinned host memory the step's new keys and values come down through (tens
    /// of megabytes per step, several times slower into pageable memory), or null.
    kv_pinned: *mut f32,
    /// The int8 matvecs (`mvq_K`, unless `gpu::exact` or `OXINFER_CUDA_MVQ=0`): in the arena,
    /// `tokens` rows of x rounded to int8 (as wide as the widest matvec input) and their blocks'
    /// scales; 0 when off.
    q8x: (u64, u64),
    /// Whether the matvecs over those rows are on (`mvq_K`, `mvxq_K`; with planes `mvqs_K`,
    /// `mvxqp_K`: [`CudaPlan::mvq_on`]). Off for `OXINFER_CUDA_PLANES_MV=f32`, which leaves the
    /// rows of a plan with planes to a prefill plan's int8 GEMMs.
    q8m: bool,
    /// `dnorm_q8`: a norm and the int8 rounding of its row for the matvec after it in one
    /// launch ([`CudaPlan::launch_norm_q8`]; null without `q8x` or with `OXINFER_CUDA_NORM_Q8=0`).
    norm_q8: F,
    /// `dnorm_q8a`: the same for an affine Q4 matvec after it ([`COp::Mq4a`], `dq8a_x`'s rounding).
    norm_q8a: F,
    /// The planes of the int8 rows ([`act_planes`]), and how far apart the planes of x's rows
    /// are: bytes, and pairs of scales (`dq8_p`).
    planes: u32,
    /// A prefill plan with planes: its matmuls on the int8 GEMMs once per plane ([`pf_int8`])
    /// instead of the exact ones.
    pf_i8: bool,
    q8p: (u64, u64),
    /// The same for the planes of the expert matvecs' activations (`q8a`).
    q8ap: (u64, u64),
    /// The int8 expert matvecs' activations rounded (`COp::GExperts::qsum`): `tokens` rows of
    /// k inter bytes and their blocks' scales, apart from `q8x` so that x's rows stay for the
    /// shared expert's matvecs after (Qwen's, over the same x).
    q8a: (u64, u64),
    /// The x those rows hold (address, floats apart, width, tokens), while no op since has
    /// written it: the q / k / v matvecs of a layer round their input once.
    q8_last: std::cell::Cell<(u64, u32, u32, u32)>,
    /// Whether those rows are in `q8y` rather than `q8x` (a gate / up pair's output rounded in
    /// its epilogue, [`CudaPlan::launch_pair_q8`]).
    q8_y: std::cell::Cell<bool>,
    /// Whether the op launching made `q8_last` itself from its output ([`CudaPlan::after_op`]
    /// then keeps it).
    q8_made: std::cell::Cell<bool>,
    /// A second set of int8 rows (one-token and batched-rows plans; else 0): the gate / up
    /// pair's output rounded for the down matvec while the pair reads `q8x`.
    q8y: (u64, u64),
    /// The int8 rounding of a matvec's input in the epilogue of the op before it (`OXINFER_CUDA_EPI_Q8=0`:
    /// off): `dattn_combine_q8` / `dattn_combine_tq8` (the attention's output, null when off)
    /// and the pairs' `mvqpq_K` ([`CudaPlan::launch_pair_q8`]).
    combine_q8: F,
    combine_tq8: F,
    /// [`pair_q8_on`] as the plan was built.
    pair_q8: bool,
    /// While the attention's combine launches as `combine_q8` ([`CudaPlan::launch_attn_q8`]).
    attn_q8: std::cell::Cell<bool>,
    /// The planes those rows were rounded to (a prefill plan's ops may take fewer than the
    /// plan's: plane 0 is the one-plane rounding).
    q8_np: std::cell::Cell<u32>,
    /// The same for the fast GEMM's f16 rows (`PfFuncs::xh`): q / k / v and gate / up convert
    /// their input once.
    xh_last: std::cell::Cell<(u64, u32, u32, u32)>,
    /// The input (address, width) of the op after the one launching, when it is a GEMM: a norm or
    /// GLU or NVFP4 quantizer producing it can write the f16 rows too and set `xh_last`.
    xh_next: std::cell::Cell<(u64, u32)>,
    /// The fast GEMMs' input scales ([`CudaPlan::rescale`]), one per op (the GEMM's; 1 until an
    /// input of it was measured out of f16's range), the scale of the rows `xh_last` holds, the
    /// op launching, and whether a declined step raised a scale (it is then run again).
    rscale: Vec<std::cell::Cell<f32>>,
    xh_scale: std::cell::Cell<f32>,
    cur_op: std::cell::Cell<usize>,
    rescaled: std::cell::Cell<bool>,
    /// Steps as CUDA graphs (one launch instead of a few hundred or thousand): the instantiated
    /// graph with what it was recorded for (the step's tokens, the ops run, the session's device
    /// buffers and where the recurrent states go down), made again when that changes; the last
    /// [`CudaPlan::graphs_kept`] of them (an MTP layer's rows alternate between steps with the
    /// head's logits and steps without: one graph had them recorded again at every change; a
    /// verification plan runs passes of 2 to 8 tokens). `graph_off`: recording failed once.
    /// `OXINFER_CUDA_GRAPH=0` off; `OXINFER_CUDA_MT_GRAPH=0` single-token steps only.
    graph: std::cell::RefCell<Vec<(Vec<u64>, *mut c_void)>>,
    /// Keys of steps run once without a graph (recorded at their second step).
    graph_seen: std::cell::RefCell<Vec<Vec<u64>>>,
    graph_off: std::cell::Cell<bool>,
    /// A step of this plan ran to its end once (every op launches).
    ran: AtomicBool,
    /// Prefill plans: each cache's new keys and values go down on a stream of their own as soon
    /// as the op writing them last has run (per cache, an event when written and one when
    /// landed in `kv_pinned`), and a host thread stages them into the host caches under the
    /// later layers' kernels ([`KvStager`]); null when off.
    kv_stream: *mut c_void,
    kv_events: Vec<(*mut c_void, *mut c_void)>,
    /// Per op: the caches it writes last.
    kv_writer: Vec<Vec<usize>>,
    /// Greedy chains ([`DecodePlan::greedy`], `cuda_chain.rs`): one-token plans whose token
    /// table the device reads; and their host side, made at the first chain.
    chain: Option<chain::ChainDev>,
    chain_rt: std::cell::RefCell<chain::ChainRt>,
    /// While a chain's pass launches or is recorded: per recurrent state, the buffer its op
    /// reads and the one it writes ([`CudaPlan::state_io`]; the session's own otherwise).
    chain_io: std::cell::RefCell<Option<(Vec<u64>, Vec<u64>)>>,
    /// Page-locked memory the logits of a step come down through on a discrete card
    /// ([`CudaPlan::logits_down`]), made at the first step that needs it, and its bytes.
    stage: std::cell::RefCell<(*mut u8, usize)>,
    /// Events after each piece of logits coming down in pieces ([`CudaPlan::logits_piped`]),
    /// made at the first such step.
    pipe_ev: std::cell::RefCell<Vec<*mut c_void>>,
    /// A step's new keys and values packed as the copies hold them ([`KvPack`]), made at the
    /// first step that takes them.
    kv_pack: std::cell::RefCell<KvPack>,
    /// Weight streaming ([`super::stream_units`], `Graph::units`): the streamer, the units in
    /// op order, and the events after streamed units ([`UnitRun`]). None / empty when every
    /// weight is the device's. The streamer is held weakly ([`UnitGate::weak`]): a plan a
    /// session keeps past its model (a verification's, for a rewind) must not keep the reader
    /// running while the files are unmapped (a crash at the exit of a streamed run with prompt
    /// lookup on a DGX Spark). Once it is gone, steps run without entering units: the
    /// matrices are read in place all the same while the model, and so its mapping, is there.
    ///
    /// [`UnitGate::weak`]: crate::gpu::decode::UnitGate::weak
    gate: Option<crate::gpu::decode::WeakGate>,
    units: Vec<PlanUnit>,
    unit_events: Vec<*mut c_void>,
    /// A prompt plan of a split model's host layers ([`Graph::card`]): their weights' copies
    /// into the card's two slots at each step (`cuda_card.rs`).
    card: Option<card::CardStream>,
    /// The arena a split's device layers' prompt plan and its host layers' card plan share
    /// ([`card::ArenaShare`]: its lock is their steps'), or None.
    share: Option<Arc<card::ArenaShare>>,
    /// A card plan's routed experts ops in pieces: per plan op, its piece ([`Piece`]).
    pieces: std::collections::HashMap<usize, Piece>,
    /// A card plan whose routed experts go in pieces: the card plan of its steps of fewer
    /// tokens than the grouped GEMMs take ([`gx_min`]), its experts whole (whose kernels read
    /// every expert of a token at once), in the same arena.
    tail: Option<Box<CudaPlan<'b>>>,
}

/// A plan's step lock ([`CudaPlan::step_lock`]), held for the step.
#[allow(dead_code)]
enum StepLock<'a> {
    Own(std::sync::MutexGuard<'a, ()>),
    Shared(std::sync::MutexGuard<'a, u64>),
}

/// Floats of new keys and values from which a step stages them under its kernels (tests: the
/// small models of `cuda::tests` too).
const KV_ASYNC_MIN: usize = if cfg!(test) { 1 << 11 } else { 1 << 17 };

/// How a staged cache's new rows go into its host cache ([`KvStager`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum StageKind {
    /// The step's f32 rows into an f32 cache.
    F32,
    /// The step's f32 rows into a half cache, rounded as the device rounds its copy.
    Round,
    /// Half rows from the device's half copy (the bits it wrote) into a half cache as they are.
    Half,
    /// The step's f32 rows into a q8 cache, quantized as the device quantizes its copy.
    Quant,
    /// q8 head rows from the device's q8 copy (the bytes it wrote) into a q8 cache as they are.
    Q8,
}

/// A cache's new rows for [`KvStager`]: landed event, source keys, source values, destination
/// keys, destination values (addresses as integers: the buffers outlive the stager, which the
/// step joins before returning), values each, and how they go.
#[derive(Clone, Copy)]
struct StageJob {
    ev: usize,
    sk: usize,
    sv: usize,
    dk: usize,
    dv: usize,
    n: usize,
    kind: StageKind,
    /// Head dimension (q8 rows: their bytes are [`crate::kv_q8::row_bytes`] per `hd` values).
    hd: usize,
}

impl StageJob {
    /// Values a part of the job starts at a multiple of (whole head rows for q8 caches).
    fn align(&self) -> usize {
        match self.kind {
            StageKind::Quant | StageKind::Q8 => 4096usize.next_multiple_of(self.hd),
            _ => 4096,
        }
    }
    /// Values `a .. a + len` of the keys and of the values into the host cache.
    ///
    /// # Safety
    /// The rows landed in the pinned buffer (the event) and the staged room holds `n` values.
    unsafe fn copy(&self, a: usize, len: usize) {
        for (s, d) in [(self.sk, self.dk), (self.sv, self.dv)] {
            // SAFETY: as the caller promises; each part of a job is copied by one thread.
            unsafe {
                match self.kind {
                    StageKind::F32 => std::ptr::copy_nonoverlapping((s as *const f32).add(a), (d as *mut f32).add(a), len),
                    StageKind::Half => std::ptr::copy_nonoverlapping((s as *const u16).add(a), (d as *mut u16).add(a), len),
                    StageKind::Round => crate::model::round_half(
                        std::slice::from_raw_parts_mut((d as *mut half::f16).add(a), len),
                        std::slice::from_raw_parts((s as *const f32).add(a), len),
                    ),
                    StageKind::Quant => {
                        let rb = crate::kv_q8::row_bytes(self.hd);
                        crate::kv_q8::quant_rows(
                            std::slice::from_raw_parts_mut((d as *mut u8).add(a / self.hd * rb), len / self.hd * rb),
                            std::slice::from_raw_parts((s as *const f32).add(a), len),
                            self.hd,
                        )
                    }
                    StageKind::Q8 => {
                        let rb = crate::kv_q8::row_bytes(self.hd);
                        std::ptr::copy_nonoverlapping(
                            (s as *const u8).add(a / self.hd * rb),
                            (d as *mut u8).add(a / self.hd * rb),
                            len / self.hd * rb,
                        )
                    }
                }
            }
        }
    }
    /// Bytes it brings down.
    fn bytes(&self) -> usize {
        match self.kind {
            StageKind::Half => 2 * self.n * 2,
            StageKind::Q8 => 2 * self.n / self.hd * crate::kv_q8::row_bytes(self.hd),
            _ => 2 * self.n * 4,
        }
    }
}

/// `OXINFER_CUDA_KV_DOWN_HALF=0`: a prompt step's keys and values for half (q8) host caches come
/// down as the step's f32 rows and are rounded (quantized) on the host (the same bits), as before.
fn kv_down_half() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    match KV_DOWN_SET.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => *ON.get_or_init(|| std::env::var("OXINFER_CUDA_KV_DOWN_HALF").map_or(true, |v| v != "0")),
    }
}

/// [`set_kv_down_half`]'s: 0 the environment's, 1 on, 2 off.
static KV_DOWN_SET: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Whether new keys and values come down as the copies hold them ([`kv_down_half`]) from now
/// on, whatever `OXINFER_CUDA_KV_DOWN_HALF` says (None: as it says).
pub(super) fn set_kv_down_half(on: Option<bool>) {
    KV_DOWN_SET.store(on.map_or(0, |o| if o { 1 } else { 2 }), Ordering::Relaxed);
}

/// Steps (a chain's passes, batched rows' steps) whose new keys and values came down packed
/// ([`KvPack`]), in this process.
static KV_PACKED: AtomicU64 = AtomicU64::new(0);

/// [`KV_PACKED`].
pub(super) fn kv_packed_steps() -> u64 {
    KV_PACKED.load(Ordering::Relaxed)
}

/// Ends the key of a step's graph whose last launch packs its new keys and values ([`KvPack`]).
const KV_PACK_KEY: u64 = u64::MAX - 1;

/// A cache's entry of `dkv_pack`'s table (`DKP`): its new keys' and values' f32 rows in the
/// plan's arena, the bytes a token of the caches before it packs to, its heads, head dimension
/// and format (0 f32, 1 half, 2 q8, as the copy's).
#[repr(C)]
#[derive(Clone, Copy)]
struct Dkp {
    k: u64,
    v: u64,
    at: u32,
    nkv: u32,
    hd: u32,
    fmt: u32,
}

/// The new keys and values of a step that is not a prompt's staged one, for host caches of the
/// device copies' formats: packed on the device as the copies hold them (`dkv_pack`: half or q8
/// head rows, the bits the copies have) and brought down so, half (q8: 0.27 times) the bytes of
/// the f32 rows, into the host caches as they are (nothing to round or quantize on the host).
/// `OXINFER_CUDA_KV_DOWN_HALF=0`: the f32 rows, rounded (quantized) on the host, as before.
/// Made at the first such step of a plan (`state`: 0 not yet, 1 made, 2 not to be; `tries`:
/// steps that found no memory for its buffers, 2 at most).
#[derive(Default)]
struct KvPack {
    state: u8,
    tries: u8,
    f: usize,
    /// The table (device: a [`Dkp`] per cache) and the packed rows (device, the plan's most
    /// tokens' room).
    tab: u64,
    out: u64,
    /// Page-locked memory they come down into.
    host: usize,
    /// Per cache, where its rows start in a token's bytes ([`Dkp::at`]), and a token's bytes.
    at: Vec<usize>,
    tok_bytes: usize,
    /// Threads of a block (the widest head) and most head rows of a cache.
    block: u32,
    rows: u32,
}

impl KvPack {
    fn free(&mut self, be: &CudaBackend) {
        for p in [self.tab, self.out] {
            if p != 0 {
                super::mem_free(&be.cu, p);
            }
        }
        if self.host != 0 {
            unsafe { be.cu.cuMemFreeHost(self.host as *mut c_void) };
        }
        *self = KvPack {
            state: 2,
            ..Default::default()
        };
    }
}

/// Bytes of a head row of `hd` values as a copy of format `fmt` holds it.
fn kv_fmt_row(fmt: KvFmt, hd: usize) -> usize {
    match fmt {
        KvFmt::F16 => 2 * hd,
        KvFmt::Q8 => crate::kv_q8::row_bytes(hd),
        _ => 4 * hd,
    }
}

impl CudaPlan<'_> {
    /// Whether a step brings its new keys and values down packed as the copies hold them
    /// ([`KvPack`]): every host cache (`fmts`, in the plan's order) of its device copy's
    /// format, not all of them f32, and the pack's buffers made (at the first such step; never
    /// for a prompt's plan, whose long steps stage theirs ([`KvStager`]), nor one whose most
    /// tokens pack to more than 16 MB).
    fn kv_pack_on(&self, ms: &CudaSlot, fmts: impl Iterator<Item = KvFmt>) -> bool {
        if !kv_down_half() || (self.pf.is_some() && !self.fast_mt) || self.kv.is_empty() || ms.kv.len() != self.kv.len() {
            return false;
        }
        let (mut n, mut any) = (0usize, false);
        for (m, f) in ms.kv.iter().zip(fmts) {
            if m.fmt != f {
                return false;
            }
            any |= f != KvFmt::F32;
            n += 1;
        }
        n == self.kv.len() && any && self.kv_pack_ready()
    }

    /// [`KvPack`]'s buffers, made the first time (false: not to be).
    fn kv_pack_ready(&self) -> bool {
        let mut p = self.kv_pack.borrow_mut();
        match p.state {
            1 => return true,
            2 => return false,
            _ => p.state = 2,
        }
        let be = self.be;
        let Some(f) = be.func("dkv_pack") else {
            return false;
        };
        let (mut at, mut tok, mut tab, mut o) = (Vec::new(), 0usize, Vec::new(), 0usize);
        let (mut block, mut rows) = (0usize, 0usize);
        for (&(n, hd), &fmt) in self.kv.iter().zip(&self.kv_half) {
            if hd == 0 || hd > 1024 || !hd.is_multiple_of(32) {
                return false;
            }
            let tr = self.tokens * n * hd;
            at.push(tok);
            tab.push(Dkp {
                k: self.kvout.0 + 4 * o as u64,
                v: self.kvout.0 + 4 * (o + tr) as u64,
                at: tok as u32,
                nkv: n as u32,
                hd: hd as u32,
                fmt: match fmt {
                    KvFmt::F16 => 1,
                    KvFmt::Q8 => 2,
                    _ => 0,
                },
            });
            tok += 2 * n * kv_fmt_row(fmt, hd);
            o += 2 * tr;
            block = block.max(hd);
            rows = rows.max(n);
        }
        let bytes = self.tokens * tok;
        if bytes > 16 << 20 || o != self.kvout.1 {
            return false;
        }
        // (No memory for them now: the next steps try again, twice.)
        p.tries += 1;
        if p.tries < 3 {
            p.state = 0;
        }
        let Some(t) = be.alloc_zeroed(std::mem::size_of_val(&tab[..])) else {
            return false;
        };
        let Some(out) = be.alloc_zeroed(bytes) else {
            super::mem_free(&be.cu, t);
            return false;
        };
        let mut h: *mut c_void = std::ptr::null_mut();
        if unsafe { be.cu.cuMemAllocHost_v2(&mut h, bytes) } != 0 || !be.htod(t, &tab) {
            if !h.is_null() {
                unsafe { be.cu.cuMemFreeHost(h) };
            }
            super::mem_free(&be.cu, t);
            super::mem_free(&be.cu, out);
            return false;
        }
        *p = KvPack {
            state: 1,
            tries: 0,
            f: f as usize,
            tab: t,
            out,
            host: h as usize,
            at,
            tok_bytes: tok,
            block: block as u32,
            rows: rows as u32,
        };
        true
    }

    /// Launches `dkv_pack` over the new keys and values of a step of `t` tokens (rows).
    fn kv_pack_launch(&self, t: usize) -> bool {
        let p = self.kv_pack.borrow();
        let (tab, out, t32) = (p.tab, p.out, t as u32);
        self.be.launch(
            p.f as F,
            (self.kv.len() as u32, 2 * t as u32 * p.rows),
            p.block,
            &mut args![tab, out, t32],
        )
    }

    /// The packed keys and values of a step of `t` tokens down into the page-locked buffer
    /// (after the kernels before on the stream): their bytes, None when the copy failed.
    fn kv_pack_down(&self, t: usize) -> Option<usize> {
        let p = self.kv_pack.borrow();
        let bytes = t * p.tok_bytes;
        KV_PACKED.fetch_add(1, Ordering::Relaxed);
        (unsafe { self.be.cu.cuMemcpyDtoH_v2(p.host as *mut c_void, p.out, bytes) } == 0).then_some(bytes)
    }

    /// The packed keys and values on the device, and a token's bytes of them.
    fn kv_pack_out(&self) -> (u64, usize) {
        let p = self.kv_pack.borrow();
        (p.out, p.tok_bytes)
    }

    /// Into host cache `c` (plan cache `i`, of its copy's format) the packed keys and values of
    /// rows `j .. j + n` of a step of `t` tokens, down already at `base` (None: the page-locked
    /// buffer, [`Self::kv_pack_down`]), as they are.
    ///
    /// # Safety
    /// `base` holds the step's `t` tokens' packed bytes.
    unsafe fn kv_pack_put(&self, base: Option<usize>, i: usize, c: &mut crate::model::LayerCache, t: usize, j: usize, n: usize) {
        let p = self.kv_pack.borrow();
        let rb = self.kv[i].0 * kv_fmt_row(self.kv_half[i], self.kv[i].1);
        let base = base.unwrap_or(p.host) + t * p.at[i];
        let (dk, dv) = c.stage(n);
        // SAFETY: the packed bytes hold cache `i`'s keys at `t * at[i]`, `t` rows of `rb`, then
        // its values; the staged room has `n` positions of the cache's format, rows of `rb`
        // bytes.
        unsafe {
            std::ptr::copy_nonoverlapping((base + j * rb) as *const u8, dk, n * rb);
            std::ptr::copy_nonoverlapping((base + (t + j) * rb) as *const u8, dv, n * rb);
            c.commit(n);
        }
    }
}

/// Threads of a [`KvStager`]: `OXINFER_CUDA_KV_STAGERS=N`, else a quarter of the pool's, 1 to 8.
/// (One thread copied Gemma 4 31B's 596 MB of a 512-token step at 4 to 6 GB/s: about 0.1 s,
/// of which what the last layers wrote after their kernels; docs/performance.md.)
fn stage_workers() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(
        || match std::env::var("OXINFER_CUDA_KV_STAGERS").ok().and_then(|v| v.parse::<usize>().ok()) {
            Some(n) => n.clamp(1, 64),
            None => (crate::pool::threads() / 4).clamp(1, 8),
        },
    )
}

/// The host threads of a prefill step that copy each cache's new rows from the pinned buffer
/// into the host cache's staged room once their transfer has landed (caches sent in order by
/// the step, each in a part per thread: [`stage_workers`]); dropping it waits for every copy.
struct KvStager {
    tx: Option<std::sync::mpsc::Sender<(usize, usize)>>,
    handles: Vec<std::thread::JoinHandle<(bool, f64, f64)>>,
    parts: usize,
    bytes: usize,
    jobs: Arc<Vec<StageJob>>,
}

impl KvStager {
    /// `jobs[c]`: cache `c`'s rows ([`StageJob`]).
    fn new(be: &CudaBackend, jobs: Vec<StageJob>) -> Self {
        let parts = stage_workers();
        let bytes = jobs.iter().map(StageJob::bytes).sum();
        let (tx, rx) = std::sync::mpsc::channel::<(usize, usize)>();
        let rx = Arc::new(Mutex::new(rx));
        let jobs = Arc::new(jobs);
        let handles = (0..parts)
            .filter_map(|_| {
                let (cu, ctx, rx, jobs) = (be.cu.clone(), be.ctx as usize, rx.clone(), jobs.clone());
                std::thread::Builder::new()
                    .name("oxinfer-kv-stage".into())
                    .spawn(move || {
                        if unsafe { cu.cuCtxSetCurrent(ctx as *mut c_void) } != 0 {
                            // (Its parts are left for the others; `finish` sees the failure.)
                            return (false, 0.0, 0.0);
                        }
                        let mut ok = true;
                        let (mut waited, mut copied) = (0f64, 0f64);
                        loop {
                            let next = rx.lock().unwrap_or_else(|p| p.into_inner()).recv();
                            let Ok((c, part)) = next else { break };
                            let j = jobs[c];
                            let t0 = std::time::Instant::now();
                            ok &= unsafe { cu.cuEventSynchronize(j.ev as *mut c_void) } == 0;
                            let t1 = std::time::Instant::now();
                            let per = j.n.div_ceil(parts).next_multiple_of(j.align());
                            let a = part * per;
                            if ok && a < j.n {
                                // SAFETY: landed (the event), staged room of n values each.
                                unsafe { j.copy(a, per.min(j.n - a)) };
                            }
                            waited += (t1 - t0).as_secs_f64();
                            copied += t1.elapsed().as_secs_f64();
                        }
                        (ok, waited, copied)
                    })
                    .ok()
            })
            .collect::<Vec<_>>();
        Self {
            tx: Some(tx),
            parts: handles.len(),
            handles,
            bytes,
            jobs,
        }
    }
    /// How cache `c`'s rows go.
    fn kind(&self, c: usize) -> Option<StageKind> {
        self.jobs.get(c).map(|j| j.kind)
    }
    fn send(&self, c: usize) {
        if let Some(tx) = &self.tx {
            for part in 0..self.parts {
                let _ = tx.send((c, part));
            }
        }
    }
    /// Waits for every copy: whether all landed and were made.
    fn finish(&mut self) -> bool {
        self.tx = None;
        if self.handles.is_empty() {
            return self.parts > 0 || self.bytes == 0;
        }
        let (mut ok, mut waited, mut copied) = (self.handles.len() == self.parts, 0f64, 0f64);
        for h in self.handles.drain(..) {
            let (o, w, c) = h.join().unwrap_or((false, 0.0, 0.0));
            ok &= o;
            waited += w;
            copied += c;
        }
        if trace() {
            // (A prompt's time on the host past its kernels: `docs/gemma-4-26b.md`.)
            eprintln!(
                "[cuda decode: {:.1} MB of new keys and values staged by {} threads: {:.0} us waiting for them to land, {:.0} us copying them into the session's caches (summed over the threads)]",
                self.bytes as f64 / 1e6,
                self.parts,
                waited * 1e6,
                copied * 1e6
            );
        }
        ok
    }
}

impl Drop for KvStager {
    fn drop(&mut self) {
        self.finish();
    }
}

/// `dglu_t`, `dew_t`, `dqk_rope_t`, `dattn_combine_t`, `dgdn_conv_t`, `dgdn_rule_t` and
/// `dgdn_rule_t1k` (blocks of more than 512 threads); `dguard_t` and the flag it sets (in the
/// arena) when a GEMM input does not fit the kernels' f16 halves.
#[derive(Clone, Copy)]
struct PfFuncs {
    guard: F,
    flag: u64,
    /// The fast GEMM (`gemmh_K`, unless `gpu::exact`): `dhalf_t` and its f16 rows (`tokens` rows
    /// of the widest GEMM input), else null.
    half: F,
    /// Input rows for dense projections and grouped gate / up. After gate / up,
    /// the same space holds the grouped activations for the down projections.
    xh: u64,
    /// Halves per row of `xh` (the widest GEMM input), and the kernels that also write it.
    xh_n: u32,
    norm_h: F,
    glu_h: F,
    nvfp4_h: F,
    /// A word per op: the largest scaled magnitude of a fast GEMM's input past f16's range (as
    /// bits; 0 when within), written alongside the f16 rows ([`CudaPlan::rescale`]).
    tops: u64,
    /// The stream-K GEMMs' scratch ([`super::gemmh_fix_floats`], [`super::gemmq_fix_floats`]).
    fix: u64,
    /// The sums of `COp::QaFix` (`tokens` rows of the widest affine Q4 matrix's groups).
    qa: u64,
    /// The int8 GEMM (`gemmq_K`, [`super::gemm_i8`]) over the rows of [`CudaPlan::q8x`]: its
    /// blocks' words (after the flag in the arena), or 0 when the plan does not take it.
    qst: u64,
    glu: F,
    ew: F,
    qk: F,
    combine: F,
    conv: F,
    conv_p: F,
    conv_st: F,
    rule: F,
    rule1k: F,
    /// The split rule's per-token kernels and scratch (address, floats per token).
    rule_qk: F,
    rule_bd: F,
    rule_out: F,
    gdn: (u64, u32),
    /// The routers' f32 matvec (`dmv_f32`) and its launch for every token at once
    /// (`dmvk_f32_t`: 8 tokens a grid row, each weight chunk read once for them), the router's
    /// top-k for every token (`dtopk_t`).
    mv_f32: F,
    mv_f32t: F,
    topk: F,
    /// Every token of a step in one launch, each token's arithmetic its one-token launch's:
    /// QSA's keys (`dqsa_key_t`), block scores and selection (`dqsa_score_t`, `dqsa_topk_t`),
    /// the n-gram gate (`dple_gate_t`).
    qkey: F,
    qscore_tile: F,
    qtopk: F,
    ple: F,
    /// Gemma's sandwich-norm residual steps for every token at once (`dadd_norm_t`), and norms
    /// of several rows a token (heads) for every token at once (`dnorm_rt`).
    add_norm: F,
    norm_rt: F,
    hc_norm: F,
    epi_q8: bool,
}

/// Eight prompt rows per LoRA tile. Narrow projections need longer
/// prompts to fill GB10, and small Gated DeltaNet controls stay rowwise.
fn lora_tiled(tile: F, t: usize, width: u32) -> bool {
    !tile.is_null() && t >= if width >= 4096 { 32 } else { 128 }
}

/// The Gated DeltaNet block recurrence and the number of blocks per
/// value head. GB10 distributes a 128 x 128 state over four blocks of
/// 32 columns to keep more of its 48 SMs active on Qwen4's 32 heads.
pub(super) fn gdn_block_kernel(be: &CudaBackend, hdk: usize, hdv: usize) -> (&'static str, u32) {
    match (hdk, hdv) {
        (128, 128) if be.sm == (12, 1) && be.integrated => ("dgdn_seqb_128x32", 4),
        (128, 128) => ("dgdn_seqb_128", 1),
        _ => ("dgdn_seqb", 1),
    }
}

/// Tokens of a chunk of the chunked Gated DeltaNet rule (`GDN_C` in `cuda_decode.cu`).
pub(super) const GDN_C: usize = 32;

/// Floats a token of the chunked rule's scratch takes (`dgdn_ca_HDK`): the split rule's (normed
/// queries and keys, beta and decay), then from a multiple of 4 on W's rows (hdk a value head),
/// P's (`GDN_C`) and the chunk's sums of log decay (one).
pub(super) fn gdn_chunk_floats(key_dim: usize, nv: usize, hdk: usize) -> usize {
    (2 * key_dim + 2 * nv).next_multiple_of(4) + nv * (hdk + GDN_C + 1)
}

/// Dynamic shared memory of `dgdn_cb_HDK_JW` in bytes: the state's JW columns, W's and Q's rows
/// and K's (rows of hdk + 4), U / D, P and two vectors of the chunk.
pub(super) const fn gdn_cb_shmem(hdk: u32, jw: u32) -> u32 {
    let c = GDN_C as u32;
    4 * (hdk * jw + 3 * c * (hdk + 4) + c * jw + c * (c + 1) + 2 * c)
}

/// Whether prefill plans take `--quant q8` / `q4` routed experts (`OXINFER_CUDA_OWN_EXPERTS=0`:
/// such a plan is declined, as before December 20, and the prompt is the host's pass).
fn own_experts_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OXINFER_CUDA_OWN_EXPERTS").map_or(true, |v| v != "0"))
}

/// Fewest tokens of a prefill step whose routed experts run as GEMMs grouped by expert
/// ([`CudaPlan::launch_moe`]; `OXINFER_CUDA_MOE_GEMM`: the number, `0` never), each expert's
/// weights read once per tile of the tokens that chose it instead of once per token.
fn gx_min() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(
        || match std::env::var("OXINFER_CUDA_MOE_GEMM").ok().and_then(|v| v.parse::<usize>().ok()) {
            Some(0) => usize::MAX,
            Some(n) => n.max(2),
            None => 16,
        },
    )
}
unsafe impl Send for CudaPlan<'_> {}
unsafe impl Sync for CudaPlan<'_> {}

/// The scratch and kernels of a prefill plan's routed experts grouped by expert
/// ([`CudaPlan::launch_moe`]): the entries by expert, the tiles, the gate / up outputs, the
/// down outputs. The rounded activations use [`PfFuncs::xh`].
struct MoeBufs {
    /// The words of a piece's tiles at `tiles` ([`Piece`]: each piece's list after the one
    /// before).
    stride: u32,
    group: F,
    glu: F,
    /// `dmoe_glu_f`: f32 activations or their int8 rows, or both.
    glu_f: F,
    comb: F,
    list: u64,
    tiles: u64,
    /// First the gate and up products, then the down products. Even with
    /// card pieces all the former are consumed before any of the latter.
    proj: u64,
}

/// Entries of one expert per tile of `gemmhx_K` (its 64-row tile).
const MOE_BM: u32 = 64;

/// One of the plan ops a card plan's routed experts op became, sent in pieces of `per` experts
/// ([`crate::gpu::decode::card_pieces`]): the gate / up GEMM over the tiles of piece `p`'s
/// experts (the grouping and x's rows at the first), or its down GEMM (`down`: the activation
/// at the first, the combination at the last), each launch the whole op's arithmetic.
/// `base`: the first of them, whose scale ([`CudaPlan::rescale`]) the op takes.
#[derive(Clone, Copy)]
struct Piece {
    down: bool,
    p: u32,
    np: u32,
    per: u32,
    base: usize,
}

/// The `COp::GExperts` among `ops[n0..]` (a card plan's routed experts op, [`Piece`]) as `2
/// np` plan ops: its gate / up pieces, then its down pieces, of `per` experts each (`pieces`
/// takes theirs). Its first plan op, or None for ops that lowered otherwise (not the grouped
/// GEMMs, or a LoRA update).
fn expand_pieces(
    ops: &mut Vec<COp>,
    n0: usize,
    per: usize,
    np: usize,
    pieces: &mut std::collections::HashMap<usize, Piece>,
) -> Option<usize> {
    let mut js = (n0..ops.len()).filter(|&j| matches!(ops[j], COp::GExperts { .. }));
    let (j, None) = (js.next()?, js.next()) else { return None };
    if !matches!(ops[j], COp::GExperts { gx, lora: None, .. } if !gx.0.is_null()) {
        return None;
    }
    let copies: Vec<COp> = (1..2 * np).map(|_| gx_copy(&ops[j])).collect::<Option<_>>()?;
    ops.splice(j + 1..j + 1, copies);
    for q in 0..2 * np {
        let piece = Piece {
            down: q >= np,
            p: (q % np) as u32,
            np: np as u32,
            per: per as u32,
            base: j,
        };
        pieces.insert(j + q, piece);
    }
    Some(j)
}

/// A copy of a `COp::GExperts` without LoRA updates (a piece of it, [`Piece`]); None for
/// another op.
fn gx_copy(op: &COp) -> Option<COp> {
    let COp::GExperts {
        pair,
        sum,
        tab_g,
        tab_u,
        tab_d,
        x,
        act,
        y,
        sel,
        h,
        inter,
        k,
        r2off,
        gelu,
        add,
        gpair,
        qpair,
        qpair_t,
        qsum,
        qsum_t,
        dq8,
        lora: None,
        gx,
        gx2,
        gq,
        gq4,
        gi,
        dq8t,
        dq8p,
        n_exp,
    } = *op
    else {
        return None;
    };
    Some(COp::GExperts {
        pair,
        sum,
        tab_g,
        tab_u,
        tab_d,
        x,
        act,
        y,
        sel,
        h,
        inter,
        k,
        r2off,
        gelu,
        add,
        gpair,
        qpair,
        qpair_t,
        qsum,
        qsum_t,
        dq8,
        lora: None,
        gx,
        gx2,
        gq,
        gq4,
        gi,
        dq8t,
        dq8p,
        n_exp,
    })
}

/// The kernels a batched step ([`DecodePlan::step_rows`]) launches once for all its rows, each
/// row's arithmetic the one-token kernel's, and the table of the rows' cache addresses (per
/// cache, `tokens` pairs of keys and values).
struct RowFuncs {
    glu: F,
    ew: F,
    qk: F,
    qkey: F,
    combine: F,
    kvt: u64,
    /// `dgdn_conv_r`, `dgdn_rule_r`, and the table of the rows' recurrent states (per state,
    /// `tokens` addresses).
    conv: F,
    rule: F,
    stt: u64,
    /// A multi-token step of one session: the ops without a matmul over all its tokens in one
    /// launch, each token's arithmetic its one-token launch's ([`CudaPlan::launch_batched`]).
    tok: TokFuncs,
}

/// The kernels of [`CudaPlan::launch_batched`] (`OXINFER_CUDA_MT_BATCH=0`: none, every such op a
/// launch per token as before).
struct TokFuncs {
    on: bool,
    qk: F,
    topk: F,
    qkey: F,
    qtopk: F,
    ple: F,
    blend: F,
    conv: F,
    conv_p: F,
    conv_st: F,
    rule: F,
    rule1k: F,
    add_norm: F,
}

impl Drop for CudaPlan<'_> {
    fn drop(&mut self) {
        if self.be.bind() {
            for (_, exec) in self.graph.take() {
                self.be.graph_free(exec);
            }
            for &p in &self.owned {
                super::mem_free(&self.be.cu, p);
            }
            for p in [self.pinned.0, self.kv_pinned] {
                if !p.is_null() {
                    unsafe { self.be.cu.cuMemFreeHost(p as *mut c_void) };
                }
            }
            self.chain_rt.borrow_mut().free(&self.be.cu);
            let st = self.stage.borrow().0;
            if !st.is_null() {
                unsafe { self.be.cu.cuMemFreeHost(st as *mut c_void) };
            }
            for e in self.pipe_ev.take() {
                unsafe { self.be.cu.cuEventDestroy_v2(e) };
            }
            self.kv_pack.borrow_mut().free(self.be);
            for &e in &self.unit_events {
                unsafe { self.be.cu.cuEventDestroy_v2(e) };
            }
        }
    }
}

/// A streaming unit of a plan (see `Graph::units`): where its ops start, the streamer's unit,
/// and for a unit that is not resident its memory (page-aligned spans), which the plan's
/// matrices of that unit read in place.
struct PlanUnit {
    start: usize,
    unit: usize,
    spans: Option<Vec<(usize, usize)>>,
    /// The unit's ops over routed experts that are its on-demand parts, read in place: before
    /// each launches, the step reads its tokens' routing back and enters the parts it chose
    /// (`UnitGate::need_parts`). A unit with such ops is left once the device ran them, as a
    /// streamed one (its parts stay in use until then).
    parts: Vec<usize>,
}

impl PlanUnit {
    /// Whether the device reads memory of the unit the streamer may drop once it is left.
    fn streamed(&self) -> bool {
        self.spans.is_some() || !self.parts.is_empty()
    }
}

/// The streaming units of one step of a plan ([`CudaPlan::units`]): each is entered (the
/// streamer has its pages in memory, and keeps them) before its first op launches. A resident
/// unit is left once its ops are launched; a streamed one once the device ran them (an event
/// after its last op), at most [`UnitRun::DEPTH`] of them in flight, so that the streamer can
/// drop their pages while the device runs the next units. Everything entered is left when the
/// run ends or is dropped (a step that failed half-way: after the device finished).
struct UnitRun<'p> {
    be: &'p CudaBackend,
    gate: std::sync::Arc<dyn crate::gpu::decode::UnitGate>,
    units: &'p [PlanUnit],
    ops: &'p [COp],
    events: &'p [*mut c_void],
    /// The next unit to enter, the one whose ops are launching, and the streamed units
    /// launched and not yet left (with their events), oldest first.
    next: usize,
    cur: Option<usize>,
    flights: std::collections::VecDeque<(usize, *mut c_void)>,
    ev: usize,
    ok: bool,
}

/// The union of the routing of `t` tokens (rows of `ts` ids, the first `k` of each) over `n`
/// parts, the most chosen first (a prompt chunk's scan keeps those); None for an id outside
/// them.
fn routed_parts(rows: &[u32], t: usize, ts: usize, k: usize, n: usize) -> Option<Vec<usize>> {
    let mut count = vec![0u32; n];
    for j in 0..t {
        for &e in &rows[j * ts..j * ts + k] {
            *count.get_mut(e as usize)? += 1;
        }
    }
    let mut ids: Vec<usize> = (0..n).filter(|&e| count[e] > 0).collect();
    ids.sort_by_key(|&e| std::cmp::Reverse(count[e]));
    Some(ids)
}

impl<'p> UnitRun<'p> {
    /// Streamed units in flight at most (as Metal's).
    const DEPTH: usize = 2;

    /// None without streamed units, or once the streamer is gone.
    fn new(plan: &'p CudaPlan<'_>) -> Option<Self> {
        let gate = (plan.gate.as_ref()?)()?;
        Some(UnitRun {
            be: plan.be,
            gate,
            units: &plan.units,
            ops: &plan.ops,
            events: &plan.unit_events,
            next: 0,
            cur: None,
            flights: Default::default(),
            ev: 0,
            ok: true,
        })
    }

    /// Before op `i` of a step of `t` tokens launches: enters the units that start there
    /// (leaving the one before), and for routed experts read in place the parts the tokens
    /// chose ([`PlanUnit::parts`]).
    fn at(&mut self, i: usize, t: usize) -> bool {
        while self.ok && self.units.get(self.next).is_some_and(|u| u.start <= i) {
            self.close();
            self.gate.begin(self.units[self.next].unit);
            self.cur = Some(self.next);
            self.next += 1;
        }
        if self.ok
            && let Some(k) = self.cur
            && self.units[k].parts.contains(&i)
        {
            self.ok = self.parts(self.units[k].unit, &self.ops[i], t);
        }
        self.ok
    }

    /// The routing of the `t` tokens of expert op `op` (the ids in the first `k` floats of
    /// each token's row of `sel`), read back once the device wrote it, and its experts entered
    /// as parts of unit `unit`: the host learns the choice as its own steps do, after the
    /// router (one wait for the device per routed layer).
    fn parts(&self, unit: usize, op: &COp, t: usize) -> bool {
        let (COp::Experts { sel, k, .. } | COp::GExperts { sel, k, .. }) = *op else {
            return false;
        };
        let k = k as usize;
        // The tokens' rows in one copy (a prompt's chunk: 2048 rows), each row's first `k`.
        let ts = (sel.ts as usize / 4).max(k);
        let mut rows = vec![0u32; (t - 1) * ts + k];
        // SAFETY: `t` rows of `ts` floats of the plan's arena, the last one's first `k`; the
        // copy waits for the kernels before it on the default stream (the router's).
        if unsafe {
            self.be
                .cu
                .cuMemcpyDtoH_v2(rows.as_mut_ptr() as *mut c_void, sel.at(0), rows.len() * 4)
        } != 0
        {
            return false;
        }
        let n = self.gate.part_count(unit);
        // The union of the tokens' choices, the most chosen first (a chunk's scan keeps those).
        let Some(ids) = routed_parts(&rows, t, ts, k, n) else {
            debug(&format!("streamed experts: an expert id outside the {n} of unit {unit}"));
            return false;
        };
        self.gate.need_parts(unit, &ids);
        true
    }

    /// The ops of the unit launching are all launched.
    fn close(&mut self) {
        let Some(k) = self.cur.take() else { return };
        let u = &self.units[k];
        if !u.streamed() {
            self.gate.end(u.unit);
            return;
        }
        while self.flights.len() >= Self::DEPTH {
            self.land();
        }
        let e = self.events[self.ev % self.events.len()];
        self.ev += 1;
        // SAFETY: an event of the plan's context, not in flight (`events` holds `DEPTH + 1`).
        if unsafe { self.be.cu.cuEventRecord(e, std::ptr::null_mut()) } != 0 {
            self.ok = false;
            unsafe { self.be.cu.cuCtxSynchronize() };
            self.gate.end(u.unit);
            return;
        }
        self.flights.push_back((u.unit, e));
    }

    /// Waits for the oldest streamed unit in flight and leaves it.
    fn land(&mut self) {
        let Some((u, e)) = self.flights.pop_front() else { return };
        // SAFETY: a recorded event of the plan's context.
        if unsafe { self.be.cu.cuEventSynchronize(e) } != 0 {
            self.ok = false;
            unsafe { self.be.cu.cuCtxSynchronize() };
        }
        self.gate.end(u);
    }

    /// Leaves every unit once the device ran their ops; whether every event worked.
    fn finish(&mut self) -> bool {
        self.close();
        while !self.flights.is_empty() {
            self.land();
        }
        self.ok
    }
}

impl Drop for UnitRun<'_> {
    fn drop(&mut self) {
        if self.cur.is_some() || !self.flights.is_empty() {
            // (A step that ended early: nothing it launched may still read the pages.)
            unsafe { self.be.cu.cuCtxSynchronize() };
            self.finish();
        }
    }
}

/// `OXINFER_CUDA_STATE_SNAP=0`: multi-token steps keep no device copy of the recurrent states
/// (a rewind restores them from the host's snapshot, as before).
fn snap_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OXINFER_CUDA_STATE_SNAP").map_or(true, |v| v != "0"))
}

/// Single-token graphs a plan keeps ([`CudaPlan::graph`]).
const GRAPHS: usize = 2;

/// Bytes of logits from which a step brings them down through page-locked memory
/// ([`CudaPlan::logits_down`]).
const STAGE_MIN: usize = 1 << 18;

/// Bytes of logits from which they come down in pieces, each copied on into the caller's
/// buffer while the next ones come down ([`CudaPlan::logits_piped`]; `OXINFER_CUDA_STAGE_PIPE=0`:
/// all down, then all copied).
const PIPE_MIN: usize = 3 << 20;

fn pipe_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OXINFER_CUDA_STAGE_PIPE").map_or(true, |v| v != "0"))
}

/// `OXINFER_CUDA_STAGE=0`: a step's logits come down straight into the caller's buffer.
fn stage_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OXINFER_CUDA_STAGE").map_or(true, |v| v != "0"))
}

/// Most tokens of a step recorded as a graph ([`CudaPlan::graph`]; more, a prompt's, launch op
/// by op: each step a graph of its own would be recorded for one use).
const GRAPH_MAX_T: usize = 16;

/// A batched step's recurrent states go down to their sessions under the later layers' kernels,
/// as a one-token step's do, on a device with memory of its own (`OXINFER_CUDA_ROWS_STATES=0`:
/// after the step, one session after the other, as before: on an RTX 5080 the 8 sessions'
/// 152 MB of Qwen3.5-0.8B took 6.8 ms a step after its 4.9 ms of kernels).
fn rows_states_async_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OXINFER_CUDA_ROWS_STATES").map_or(true, |v| v != "0"))
}

/// Whether the batched steps of a decode plan run as graphs, one per set of rows
/// (`OXINFER_CUDA_ROWS_GRAPH=0`: their launches one by one).
fn rows_graph_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OXINFER_CUDA_ROWS_GRAPH").map_or(true, |v| v != "0"))
}

/// Whether multi-token steps run as graphs too (`OXINFER_CUDA_MT_GRAPH=0`: one-token steps only).
fn mt_graph_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OXINFER_CUDA_MT_GRAPH").map_or(true, |v| v != "0"))
}

/// `OXINFER_CUDA_MOE_GROUP=0`: multi-token steps read each token's routed experts for it (no
/// grouping by expert, `COp::GExperts::term`).
/// Most slots (routed experts a token) of the int8 down sums (`MVXS_SLOTS` in `inkling_cuda.cu`).
const MVXQ_SLOTS: usize = 32;

/// Lanes a row of the int8 expert matvecs (`mvxq_K`, `mvxsq_K`) over rows of `n_in` values: a lane
/// per block of 32, 32 lanes or the blocks rounded up to a power of two (at least 4: at most 8
/// rows a warp).
fn mvxq_sub(n_in: u32) -> u32 {
    (n_in / 32).next_power_of_two().clamp(4, 32)
}

/// Whether prefill plans with the int8 GEMM run the grouped experts on it too (`gemmqx_K`);
/// `OXINFER_CUDA_MOE_I8=0` keeps them on the f16 `gemmhx_K`.
fn moe_q8_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OXINFER_CUDA_MOE_I8").map_or(true, |v| v != "0"))
}

/// The int8 planes of the plans of `g` ([`Graph::act_planes`]; `OXINFER_CUDA_ACT_PLANES=N`, 1 to
/// 3, for every graph). With more than one the int8 matvecs take a row in that many planes
/// (`dq8_p`) against one unpacking of each block of the weights (`mvqs_K`, `mvxqp_K`; `mvqst_K`
/// over a pass's tokens, each its one-token step's bits), and a prefill plan runs its dense
/// matmuls on the exact GEMM ([`planes_dense_exact`]), its routed experts' grouped int8 GEMMs
/// once per plane (token by token where a format has none: the f16 ones are one plane's
/// rounding) and its attention over two f16 halves of each operand ([`planes_attn`]). A fast
/// multi-token plan is declined (its GEMMs have no planes: the exact multi-token plan runs).
///
/// Why: a routed model turns one plane's rounding, or f16's, into other experts at near ties
/// (Qwen4-35B-A3B UD-Q4_K_M on a DGX Spark: one text in seven the CPU's with one plane, seven
/// with three, for 4% of the decode speed and half the prompt's; docs/qwen4.md).
fn act_planes(g: &Graph) -> usize {
    effective_planes(g.act_planes)
}

pub(super) fn effective_planes(planes: usize) -> usize {
    static ENV: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    ENV.get_or_init(|| std::env::var("OXINFER_CUDA_ACT_PLANES").ok().and_then(|v| v.parse().ok()))
        .unwrap_or(planes)
        .clamp(1, MAX_PLANES)
}

/// The planes of a prefill plan of `g`. One by default, whatever the steps' ([`act_planes`];
/// the model's own for a graph that quantizes its MLPs' inputs, see below):
/// the prompt on the fast kernels (one int8 plane, f16 attention), since the precise prompt
/// costs a routed model about a third of its prompt speed (docs/qwen4.md). The process's
/// prefill GEMM, the setting the CPU's prompt kernels follow (`--prefill-gemm`, the engine's
/// `prefill_gemm`, `OXINFER_PREFILL_GEMM`), asks for the precise prompt of a graph with planes:
/// `exact` or `f32` its planes on the exact GEMMs, `int8x3` / `int8x2` three / two planes on
/// the int8 GEMMs ([`pf_int8`]); `fast` and `int8` are the default. `OXINFER_CUDA_PREFILL_PLANES=N`
/// overrides the count.
fn pf_planes(g: &Graph) -> usize {
    use crate::kernels::PrefillGemm as G;
    static ENV: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let n = ENV.get_or_init(|| std::env::var("OXINFER_CUDA_PREFILL_PLANES").ok().and_then(|v| v.parse().ok()));
    if let Some((n, _)) = PF_PLANES.with(|c| c.get()) {
        return n.clamp(1, act_planes(g));
    }
    let n = n.unwrap_or(match crate::kernels::process_prefill_gemm() {
        G::Exact | G::F32 | G::Int8x3 => MAX_PLANES,
        G::Int8x2 => 2,
        // (MLPs that quantize their inputs, `Ew::Nvfp4Act`, keep the fast prompt too: on a
        // tiny random model its rounding becomes other codes and moves the logits by 1.8,
        // but on Muse Glimmer's NVFP4 release it is as near the float reference as the
        // precise prompt and as two float precisions of the reference are to each other,
        // mean KL 4e-2, at 776 against 313 tok/s; docs/muse-glimmer.md.)
        _ => 1,
    });
    n.clamp(1, act_planes(g))
}

thread_local! {
    /// The planes of the prefill plans this thread builds and whether on the int8 GEMMs
    /// ([`with_pf_planes`]), over the process's setting.
    static PF_PLANES: std::cell::Cell<Option<(usize, bool)>> = const { std::cell::Cell::new(None) };
}

/// Runs `f` with the prefill plans it builds on this thread in `planes` planes, on the int8
/// GEMMs (`int8`) or the exact ones.
#[cfg(test)]
pub(super) fn with_pf_planes<R>(planes: usize, int8: bool, f: impl FnOnce() -> R) -> R {
    let prev = PF_PLANES.with(|c| c.replace(Some((planes, int8))));
    let r = f();
    PF_PLANES.with(|c| c.set(prev));
    r
}

/// Whether the precise prompt was asked for on the int8 GEMMs (`int8x2`, `int8x3`: every
/// matmul once per plane) rather than on the exact ones.
fn pf_int8() -> bool {
    use crate::kernels::PrefillGemm as G;
    PF_PLANES.with(|c| c.get()).map_or_else(
        || matches!(crate::kernels::process_prefill_gemm(), G::Int8x2 | G::Int8x3),
        |(_, i)| i,
    )
}

/// Most planes of [`act_planes`] (a float's bits).
const MAX_PLANES: usize = 3;

/// A prefill plan with planes runs its dense matmuls on the exact GEMM (`gemmi_K`: the stored
/// integers against the rows' two f16 halves) rather than on the int8 GEMM once per plane
/// (`OXINFER_CUDA_PLANES_DENSE=int8`), which is slower at three planes (DGX Spark, Qwen4-35B-A3B
/// UD-Q4_K_M, a 2048-token step's dense matmuls: 576 ms against 3 x 235; docs/qwen4.md).
fn planes_dense_exact(int8: bool) -> bool {
    static ON: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    ON.get_or_init(|| std::env::var("OXINFER_CUDA_PLANES_DENSE").ok().map(|v| v != "int8"))
        .unwrap_or(!int8)
}

/// Attribution switches of a prefill plan with planes (one part back on the kernels of a plan
/// without): `OXINFER_CUDA_PLANES_DENSE=fast` (the dense matmuls on one int8 plane or f16),
/// `OXINFER_CUDA_PLANES_EXPERTS=N` (the grouped experts' planes), `OXINFER_CUDA_PLANES_OPS=A-B`
/// (planes only for the ops from A% to B% of the plan's, the others as without).
fn planes_dense_fast() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OXINFER_CUDA_PLANES_DENSE").is_ok_and(|v| v == "fast"))
}
fn planes_experts(int8: bool) -> Option<u32> {
    static N: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    N.get_or_init(|| std::env::var("OXINFER_CUDA_PLANES_EXPERTS").ok().and_then(|v| v.parse().ok()))
        .or(int8.then_some(MAX_PLANES as u32))
}
fn planes_ops() -> Option<(usize, usize)> {
    static R: std::sync::OnceLock<Option<(usize, usize)>> = std::sync::OnceLock::new();
    *R.get_or_init(|| {
        let v = std::env::var("OXINFER_CUDA_PLANES_OPS").ok()?;
        let (a, b) = v.split_once('-')?;
        Some((a.parse().ok()?, b.parse().ok()?))
    })
}

/// `OXINFER_CUDA_PLANES_ATTN`: `f16`, a prefill plan with planes keeps the fast tensor-core
/// attention (f16 queries, keys, values and probabilities); `f32`, it takes the f32 kernels;
/// unset (empty here), the tensor-core kernels over two f16 halves of each operand.
fn planes_attn() -> &'static str {
    static V: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        std::env::var("OXINFER_CUDA_PLANES_ATTN")
            .ok()
            .filter(|v| v == "f16" || v == "f32")
            .unwrap_or_default()
    })
}

/// Keys per tile of the split tensor-core attention (`DFATTNX` in `cuda_decode.cu`).
fn fax_kt(hd: usize) -> usize {
    match hd {
        64 => 64,
        128 => 32,
        _ => 16,
    }
}

/// `OXINFER_CUDA_PLANES_MV=f32`: a plan with planes takes the f32 matvecs (the weights' values
/// decoded lane by lane) instead of the int8 matvecs over the planes.
fn planes_mv_f32() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OXINFER_CUDA_PLANES_MV").is_ok_and(|v| v == "f32"))
}

fn moe_group_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OXINFER_CUDA_MOE_GROUP").map_or(true, |v| v != "0"))
}

/// `OXINFER_CUDA_LAZY_REWIND=0`: a rewind's replay waits for the recurrent states to reach the
/// host, as before (otherwise they go down behind the host's back: the next step's kernels wait
/// for each state's copy on the device, and the host's first read waits for all of them).
fn lazy_rewind_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OXINFER_CUDA_LAZY_REWIND").map_or(true, |v| v != "0"))
}

/// `OXINFER_CUDA_PF_STATES_DIRECT=0`: a prompt step's states come down through the pinned buffer
/// and a host copy after its check, as before (otherwise straight into the host's page-locked
/// states under the later layers, with a snapshot on the device to put back if it declines).
fn pf_direct_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OXINFER_CUDA_PF_STATES_DIRECT").map_or(true, |v| v != "0"))
}

/// `OXINFER_CUDA_STATES_UP_ASYNC=0`: a prompt step's states go up before its kernels, one copy
/// after the other ([`CudaPlan::states_up`]).
fn states_up_async_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OXINFER_CUDA_STATES_UP_ASYNC").map_or(true, |v| v != "0"))
}

/// A session's recurrent states left on the device by a step ([`states_kept_on`]): the host's
/// page-locked copies are stale until [`settle_host`] brings them down.
struct Kept {
    /// The slot's [`CudaSlot::generation`].
    slot: u64,
    cu: Arc<Cu>,
    ctx: usize,
    /// Per state: the host's address, the device's, bytes.
    items: Vec<(usize, u64, usize)>,
}

impl Kept {
    /// Copies the states down to the host (the caller holds [`LAZY`]).
    fn down(&self) {
        // SAFETY: the slot's device buffers (it takes its entry back before it frees them) into
        // the host's page-locked states (which take theirs back before they are freed).
        let ok = unsafe { self.cu.cuCtxSetCurrent(self.ctx as *mut c_void) } == 0
            && self
                .items
                .iter()
                .all(|&(h, d, n)| unsafe { self.cu.cuMemcpyDtoH_v2(h as *mut c_void, d, n) } == 0);
        // The states exist on the device only: without them the session is another one.
        assert!(ok, "CUDA: recurrent states kept on the device could not be read back");
    }
}

/// What the host's page-locked states still wait for: the device-to-host copies in flight after
/// rewinds ([`CudaPlan::replay_at`]; per slot, its context and the event after its last copy),
/// and the states kept on the device.
#[derive(Default)]
struct Lazy {
    #[allow(clippy::type_complexity)]
    events: Vec<(Arc<Cu>, usize, usize)>,
    kept: Vec<Kept>,
}

impl Lazy {
    fn flag(&self) {
        crate::quant::PINNED_PENDING.store(!self.events.is_empty() || !self.kept.is_empty(), Ordering::Release);
    }
}

static LAZY: Mutex<Lazy> = Mutex::new(Lazy {
    events: Vec::new(),
    kept: Vec::new(),
});

/// Sessions whose states a batched step left on the device and the host has not read since.
pub(super) fn states_kept_count() -> usize {
    LAZY.lock().unwrap_or_else(|p| p.into_inner()).kept.len()
}

/// A decode step leaves the recurrent states of its sessions on the device where the caller
/// allows it ([`crate::gpu::decode::Row::states_lazy`]) on a device with memory of its own: they
/// come down when the host reads or writes them (`crate::quant::PageVec`'s accesses), when
/// another plan takes the session or when its device state is dropped
/// (`OXINFER_CUDA_STATES_KEPT=0`: down to the host under every step's later layers, as before;
/// on an RTX 5080 that was 19 MB a row and step for Qwen3.5-0.8B).
pub(super) fn states_kept_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OXINFER_CUDA_STATES_KEPT").map_or(true, |v| v != "0"))
}

/// Waits for the copies of [`LAZY`] and brings down the states the device kept of the session
/// whose page-locked state is at `host` (the page-locked host states call it before they are
/// read or written: `crate::quant::PINNED_SETTLE`); `gone`: that state is being freed and is
/// forgotten instead.
pub(super) fn settle_host_at(host: *const u8, gone: bool) {
    let mut v = LAZY.lock().unwrap_or_else(|p| p.into_inner());
    for (cu, ctx, ev) in v.events.drain(..) {
        // SAFETY: the event belongs to the slot that queued it, which settles before it frees it.
        unsafe {
            cu.cuCtxSetCurrent(ctx as *mut c_void);
            cu.cuEventSynchronize(ev as *mut c_void);
        }
    }
    let at = host as usize;
    if let Some(i) = v.kept.iter().position(|k| k.items.iter().any(|it| it.0 == at)) {
        if gone {
            v.kept[i].items.retain(|it| it.0 != at);
            if v.kept[i].items.is_empty() {
                v.kept.swap_remove(i);
            }
        } else {
            // (Under the lock: another reader of the same state waits for the copy.)
            v.kept.swap_remove(i).down();
        }
    }
    v.flag();
}

/// [`settle_host_at`] for the copies in flight only.
pub(super) fn settle_host() {
    settle_host_at(std::ptr::null(), false);
}

/// Brings down the states the device kept of slot `id`, if any (before the host's are read by
/// a step, and before the slot's buffers go).
fn kept_down(id: u64) {
    let mut v = LAZY.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(i) = v.kept.iter().position(|k| k.slot == id) {
        v.kept.swap_remove(i).down();
    }
    v.flag();
}

/// The host's states of slot `id` are the device's again (a step copied them down).
fn kept_forget(id: u64) {
    let mut v = LAZY.lock().unwrap_or_else(|p| p.into_inner());
    v.kept.retain(|k| k.slot != id);
    v.flag();
}

impl CudaPlan<'_> {
    /// Graphs this plan keeps: [`GRAPHS`] of one token, and one of each length of a multi-token
    /// plan's steps.
    fn graphs_kept(&self) -> usize {
        // (A chain's two passes over recurrent states alternate between two graphs.)
        GRAPHS + self.tokens.min(GRAPH_MAX_T) - 1 + if self.chain.is_some() && !self.states.is_empty() { 2 } else { 0 }
    }

    /// Copies `dst.len()` floats of a step's logits from the device at `src` into `dst`: on a
    /// discrete card through the plan's page-locked buffer (the copy engine at the link's
    /// speed), then into `dst` on the host's threads, from [`STAGE_MIN`] bytes on
    /// (`OXINFER_CUDA_STAGE=0`: straight into `dst`, pageable memory the driver copies through
    /// its own buffers: 0.54 ms after the kernels of an 8-row step of Llama-3.2-1B, whose 4.1
    /// MB of logits were most of it, on an RTX 5080). False when the copy failed.
    fn logits_down(&self, dst: &mut [f32], src: u64) -> bool {
        let be = self.be;
        let bytes = std::mem::size_of_val(dst);
        let direct = |dst: &mut [f32]| unsafe { be.cu.cuMemcpyDtoH_v2(dst.as_mut_ptr() as *mut c_void, src, bytes) == 0 };
        if bytes < STAGE_MIN || super::integrated() || !stage_on() {
            return if super::integrated() { be.dtoh(dst, src) } else { direct(dst) };
        }
        if bytes >= PIPE_MIN
            && pipe_on()
            && let Some(ok) = self.logits_piped(dst, src)
        {
            return ok;
        }
        let from = match self.staged(src, bytes) {
            Some(Some(p)) => p as usize,
            Some(None) => return false,
            None => return direct(dst),
        };
        let (to, n) = (dst.as_mut_ptr() as usize, dst.len());
        // 1 MB pieces on the pool's threads (one thread for a few MB is slower than the link).
        const PIECE: usize = 1 << 18;
        crate::pool::run(n.div_ceil(PIECE), &|i| {
            let (a, len) = (i * PIECE, PIECE.min(n - i * PIECE));
            // SAFETY: disjoint pieces of the staging buffer (written by the copy above) and of `dst`.
            unsafe { std::ptr::copy_nonoverlapping((from as *const f32).add(a), (to as *mut f32).add(a), len) };
        });
        true
    }

    /// The plan's page-locked buffer of at least `bytes` (made larger when it is short), or
    /// None when there is no page-locked memory for it.
    fn stage_buf(&self, bytes: usize) -> Option<*mut u8> {
        let be = self.be;
        let mut st = self.stage.borrow_mut();
        if st.1 < bytes {
            if !st.0.is_null() {
                unsafe { be.cu.cuMemFreeHost(st.0 as *mut c_void) };
                *st = (std::ptr::null_mut(), 0);
            }
            let want = bytes.next_multiple_of(1 << 20);
            let mut p: *mut c_void = std::ptr::null_mut();
            if unsafe { be.cu.cuMemAllocHost_v2(&mut p, want) } != 0 {
                return None;
            }
            *st = (p as *mut u8, want);
        }
        Some(st.0)
    }

    /// Copies `bytes` from the device at `src` into the plan's page-locked buffer
    /// ([`CudaPlan::stage_buf`]): its address, valid until the next call; Some(None) when the
    /// copy failed, None when there is no page-locked memory for it.
    fn staged(&self, src: u64, bytes: usize) -> Option<Option<*const f32>> {
        let st = self.stage_buf(bytes)?;
        if unsafe { self.be.cu.cuMemcpyDtoH_v2(st as *mut c_void, src, bytes) } != 0 {
            return Some(None);
        }
        Some(Some(st as *const f32))
    }

    /// [`CudaPlan::logits_down`] of several megabytes (8 rows of a 248k vocabulary: 7.9 MB) in
    /// pieces: each comes down into the page-locked buffer behind the one before (asynchronous
    /// copies on the step's stream, an event after each), and is copied on into `dst` on the
    /// pool's threads while the next ones come down. None where the buffer or the events could
    /// not be made (nothing done).
    fn logits_piped(&self, dst: &mut [f32], src: u64) -> Option<bool> {
        const PIECES: usize = 8;
        let be = self.be;
        let bytes = std::mem::size_of_val(dst);
        let st = self.stage_buf(bytes)? as usize;
        let mut ev = self.pipe_ev.borrow_mut();
        while ev.len() < PIECES {
            let mut e = std::ptr::null_mut();
            // CU_EVENT_DISABLE_TIMING
            if unsafe { be.cu.cuEventCreate(&mut e, 2) } != 0 {
                return None;
            }
            ev.push(e);
        }
        let n = dst.len();
        let per = n.div_ceil(PIECES).next_multiple_of(1 << 14);
        let pieces = n.div_ceil(per);
        for k in 0..pieces {
            let (a, len) = (k * per, per.min(n - k * per));
            let ok = unsafe {
                be.cu
                    .cuMemcpyDtoHAsync_v2((st + 4 * a) as *mut c_void, src + 4 * a as u64, 4 * len, std::ptr::null_mut())
                    == 0
                    && be.cu.cuEventRecord(ev[k], std::ptr::null_mut()) == 0
            };
            if !ok {
                return Some(false);
            }
        }
        let to = dst.as_mut_ptr() as usize;
        for k in 0..pieces {
            if unsafe { be.cu.cuEventSynchronize(ev[k]) } != 0 {
                return Some(false);
            }
            let (a, len) = (k * per, per.min(n - k * per));
            const SUB: usize = 1 << 16;
            crate::pool::run(len.div_ceil(SUB), &|i| {
                let (b, m) = (a + i * SUB, SUB.min(len - i * SUB));
                // SAFETY: disjoint pieces of the page-locked buffer (this piece's copy has ended:
                // its event) and of `dst`.
                unsafe { std::ptr::copy_nonoverlapping((st as *const f32).add(b), (to as *mut f32).add(b), m) };
            });
        }
        Some(true)
    }

    /// The buffers a one-token launch of the op of recurrent state `i` reads and writes: the
    /// session's, or a chain's pass's ([`CudaPlan::chain_io`]).
    fn state_io(&self, slot: &CudaSlot, i: usize) -> (u64, u64) {
        match self.chain_io.borrow().as_ref() {
            Some((si, so)) => (si[i], so[i]),
            None => (slot.state(i), slot.state(i)),
        }
    }

    /// Records state `i`'s copy down (as [`Self::queue_state`] queues it) into the graph being
    /// recorded, a branch after the op that wrote it last.
    fn record_state(&self, dev: &[(u64, usize)], i: usize, direct: Option<&[usize]>) -> bool {
        let o: usize = dev[..i].iter().map(|d| d.1).sum();
        let dst = match direct {
            Some(d) => d[i] as *mut c_void,
            // SAFETY: the pinned buffer holds every state.
            None => unsafe { self.pinned.0.add(o) as *mut c_void },
        };
        self.be.graph_dtoh(dst, dev[i].0, dev[i].1 * 4)
    }

    /// Copies the host's states up to the session's device buffers. Where they are page-locked,
    /// on the copy stream without waiting (a prompt step of more than one token, no snapshot
    /// taken before it): the op that first reads each one waits for its copy (`ms.pend`), the
    /// copies of the later layers' states under the first layers' kernels (52.7 MB of
    /// Qwen3.5-4B's states, 2.1 ms in front of a 512-token step on an RTX 5080);
    /// `OXINFER_CUDA_STATES_UP_ASYNC=0`: one after the other in front of the step, as before.
    fn states_up(&self, ms: &mut CudaSlot, host: &[&mut [f32]]) -> bool {
        let be = self.be;
        let pinned = (self.tokens > 1 && !self.snapshots() && !ms.pend_on && !self.copy_stream.is_null() && states_up_async_on())
            .then(|| self.pinned_states(host))
            .flatten();
        if pinned.is_some() && ms.pend.len() != ms.states.len() {
            for &e in &ms.pend {
                unsafe { be.cu.cuEventDestroy_v2(e) };
            }
            ms.pend = ms
                .states
                .iter()
                .map_while(|_| {
                    let mut e: *mut c_void = std::ptr::null_mut();
                    // CU_EVENT_DISABLE_TIMING
                    (unsafe { be.cu.cuEventCreate(&mut e, 2) } == 0).then_some(e)
                })
                .collect();
        }
        if let Some(h) = pinned
            && ms.pend.len() == ms.states.len()
        {
            let cu = &be.cu;
            for (i, &(p, n)) in ms.states.iter().enumerate() {
                // SAFETY: the host's page-locked state of `n` floats, which the step holds until
                // its kernels (each behind its state's event) are done; the device buffer of as
                // many.
                let ok = unsafe {
                    cu.cuMemcpyHtoDAsync_v2(p, h[i] as *const c_void, n * 4, self.copy_stream) == Some(0)
                        && cu.cuEventRecord(ms.pend[i], self.copy_stream) == 0
                };
                if !ok {
                    // (The ones queued land before the copies below, which wait for them.)
                    unsafe { cu.cuStreamSynchronize(self.copy_stream) };
                    break;
                }
                if i + 1 == ms.states.len() {
                    ms.pend_on = true;
                    return true;
                }
            }
        }
        ms.states.iter().zip(host).all(|(&(p, _), st)| be.htod(p, st))
    }

    /// A prefill plan's states from before a step into the slot's `snap` buffers (made on first
    /// use), so that a step its check declines can give the host's back after their copies
    /// down went straight into them: on the copy stream behind the states' copies up when they
    /// are in flight (`ms.pend`, recorded again after), else on the default stream. False (no
    /// snapshot) without the room or the driver's call.
    fn pf_snapshot(&self, ms: &mut CudaSlot) -> bool {
        let be = self.be;
        if ms.snap.len() != ms.states.len() {
            if super::plan_room_denied() {
                return false;
            }
            for &p in &ms.snap {
                super::mem_free(&be.cu, p);
            }
            ms.snap.clear();
            for &(_, n) in &ms.states {
                let mut d = 0u64;
                if unsafe { be.cu.cuMemAlloc_v2(&mut d, (n * 4).max(256)) } != 0 {
                    for &p in &ms.snap {
                        super::mem_free(&be.cu, p);
                    }
                    ms.snap.clear();
                    return false;
                }
                ms.snap.push(d);
            }
        }
        let cu = &be.cu;
        let on_copy = ms.pend_on && ms.pend.len() == ms.states.len();
        let stream = if on_copy { self.copy_stream } else { std::ptr::null_mut() };
        ms.states.iter().zip(&ms.snap).enumerate().all(|(i, (&(p, n), &d))| unsafe {
            cu.cuMemcpyDtoDAsync_v2(d, p, n * 4, stream) == Some(0) && (!on_copy || cu.cuEventRecord(ms.pend[i], stream) == 0)
        })
    }

    /// Whether states go down through the pinned buffer on the copy stream.
    fn async_states(&self) -> bool {
        !self.pinned.0.is_null() && !self.copy_stream.is_null() && self.events.len() == self.states.len()
    }

    /// Queues state `i`'s copy into the pinned buffer (or straight into the host's state, `direct`
    /// holding their addresses when they are page-locked), after what the default stream has
    /// queued.
    fn queue_state(&self, dev: &[(u64, usize)], i: usize, direct: Option<&[usize]>) -> bool {
        let cu = &self.be.cu;
        let o: usize = dev[..i].iter().map(|d| d.1).sum();
        let dst = match direct {
            Some(d) => d[i] as *mut c_void,
            // SAFETY: the pinned buffer holds every state.
            None => unsafe { self.pinned.0.add(o) as *mut c_void },
        };
        unsafe {
            cu.cuEventRecord(self.events[i], std::ptr::null_mut()) == 0
                && cu.cuStreamWaitEvent(self.copy_stream, self.events[i], 0) == 0
                && cu.cuMemcpyDtoHAsync_v2(dst, dev[i].0, dev[i].1 * 4, self.copy_stream) == 0
        }
    }

    /// The host states' addresses when every one is page-locked (`crate::cuda::is_pinned`): the
    /// copy engine then writes them directly.
    fn pinned_states(&self, host: &[&mut [f32]]) -> Option<Vec<usize>> {
        (!host.is_empty()
            && host
                .iter()
                .all(|h| crate::cuda::is_pinned(&self.be.cu, h.as_ptr() as *const c_void)))
        .then(|| host.iter().map(|h| h.as_ptr() as usize).collect())
    }

    /// Copies the device states into the host's: through the pinned buffer (one transfer, then a
    /// parallel copy) when there is one, straight into them when they are page-locked
    /// (`direct`); `queued`: the transfers are on the copy stream already.
    fn states_down(&self, dev: &[(u64, usize)], host: &mut [&mut [f32]], queued: bool, direct: bool) -> bool {
        let cu = &self.be.cu;
        let total: usize = dev.iter().map(|d| d.1).sum();
        // Copies queued earlier must land before the pinned buffer is used either way.
        if !self.copy_stream.is_null() && unsafe { cu.cuStreamSynchronize(self.copy_stream) } != 0 {
            return false;
        }
        if direct {
            if queued {
                return true;
            }
            // Queued after the step's kernels, one wait for all.
            return dev.iter().zip(host.iter_mut()).all(|(&(p, _), st)| unsafe {
                cu.cuMemcpyDtoHAsync_v2(st.as_mut_ptr() as *mut c_void, p, st.len() * 4, std::ptr::null_mut()) == 0
            }) && unsafe { cu.cuStreamSynchronize(std::ptr::null_mut()) } == 0;
        }
        if !queued && (self.pinned.0.is_null() || self.pinned.1 < total) {
            return dev
                .iter()
                .zip(host.iter_mut())
                .all(|(&(p, _), st)| unsafe { cu.cuMemcpyDtoH_v2(st.as_mut_ptr() as *mut c_void, p, st.len() * 4) == 0 });
        }
        let mut jobs: Vec<(usize, usize, usize)> = Vec::new();
        let mut o = 0;
        for (&(p, n), st) in dev.iter().zip(host.iter_mut()) {
            // SAFETY: the pinned buffer holds `total` floats.
            let dst = unsafe { self.pinned.0.add(o) };
            if !queued && unsafe { cu.cuMemcpyDtoH_v2(dst as *mut c_void, p, n * 4) } != 0 {
                return false;
            }
            // 1 MB pieces for the parallel copy.
            for s in (0..n).step_by(1 << 18) {
                let len = (1 << 18).min(n - s);
                jobs.push((dst as usize + s * 4, st.as_mut_ptr() as usize + s * 4, len));
            }
            o += n;
        }
        let t0 = std::time::Instant::now();
        crate::pool::run(jobs.len(), &|i| {
            let (s, d, n) = jobs[i];
            // SAFETY: disjoint pieces of the pinned buffer into disjoint pieces of the states.
            unsafe { std::ptr::copy_nonoverlapping(s as *const f32, d as *mut f32, n) };
        });
        if trace() {
            eprintln!(
                "[cuda decode: host copy of {} MB in {:.0} us]",
                (total * 4) >> 20,
                t0.elapsed().as_secs_f64() * 1e6
            );
        }
        true
    }
}

/// A session's device copy of one KV cache.
struct Mirror {
    k: u64,
    v: u64,
    /// Positions the copies were made for (all of the copies of a session: one arena); a ring
    /// ([`Self::ring`]) holds `cap.min(ring)` rows.
    cap: usize,
    /// Positions `lo .. synced` are the host's (`lo` 0 but for a ring).
    synced: usize,
    /// Rows of a ring (0: a row per position): position `p` at row `p % ring` (the window of a
    /// sliding layer and [`ring_slack`] rows more, [`kv_rings`]).
    ring: usize,
    lo: usize,
    /// The positions up to which the steps since the last sync may have written (a ring's rows
    /// of positions before `hi - ring` hold later ones).
    hi: usize,
    /// How it holds its rows ([`kv_fmts`]).
    fmt: KvFmt,
}

impl Mirror {
    /// Bytes of a position's keys (or values) of `n` heads of `hd`.
    fn rb(&self, n: usize, hd: usize) -> usize {
        crate::model::kv_row_bytes(self.fmt, n, hd)
    }
    /// Rows of the copy when made for `cap` positions.
    fn rows(&self, cap: usize) -> usize {
        if self.ring > 0 { cap.min(self.ring) } else { cap }
    }
    /// Whether a step may write positions up to `end` without a larger copy.
    fn holds(&self, end: usize) -> bool {
        self.cap >= end || (self.ring > 0 && self.cap >= self.ring)
    }
    /// Whether steps may write positions up to `end` before the next sync (a ring that wraps:
    /// up to the positions the last sync took room for, [`Self::hi`]).
    fn writable(&self, end: usize) -> bool {
        self.cap >= end || (self.ring > 0 && self.cap >= self.ring && end <= self.hi)
    }
}

/// Per-session device state: the KV copies and the recurrent states' device buffers (valid: they
/// hold what the last step left, which went to the host too); and the plan and tokens of the last
/// step (for a replay).
struct CudaSlot {
    layout: u64,
    /// [`CudaPlan::owner`] of the plan that made it: its KV copies' bytes count for that model
    /// ([`KV_HELD_BY`]).
    owner: u64,
    // A graph's copy nodes refer to the allocations of a particular session. CUDA can
    // reuse all their addresses when another session takes its place.
    generation: u64,
    kv: Vec<Mirror>,
    /// The one device buffer every mirror's keys and values live in (all layers grow together:
    /// one allocation and one free per growth, not two per layer).
    kv_arena: u64,
    /// Its size.
    kv_bytes: usize,
    states: Vec<(u64, usize)>,
    states_valid: bool,
    /// Multi-token plans: the recurrent states from before the last step, on the device
    /// ([`DecodePlan::snapshots_states`]), one buffer per state.
    snap: Vec<u64>,
    /// While a step runs on the host's states in place ([`super::host_states`]): their
    /// addresses, which the kernels take instead of [`Self::states`]' (empty otherwise).
    host_at: Vec<u64>,
    /// Whether a step's kernels may have written them (with `host_at`).
    host_touched: bool,
    /// Per state, an event after its copy down to the host that a rewind queued without waiting
    /// for it ([`CudaPlan::replay_at`]); `pend_on` while the kernels of a step have not yet been
    /// queued behind them.
    pend: Vec<*mut c_void>,
    pend_on: bool,
    last: (u64, usize),
    /// The session's slot of a split's host layers' card plan ([`crate::gpu::decode::card_front`]):
    /// their KV copies kept between its prompts (empty when none is kept). It goes with this
    /// slot (a split whose device layers change makes this slot anew, and drops it) and gives
    /// up its copies first when this slot's need room.
    card: Slot,
    cu: Arc<Cu>,
    ctx: *mut c_void,
}
unsafe impl Send for CudaSlot {}

/// A session's kept card-plan slot ([`CudaSlot::card`]) before the session's device layers
/// made a slot of their own (a split's first prompt runs its host layers first): the device
/// layers' slot takes it over when made.
struct CardHold(Slot);

/// Device pointers whose lifetimes the unload test checks with the driver.
#[cfg(test)]
pub(super) fn test_allocations(plans: &[&CudaPlan<'_>], slot: &Slot) -> Vec<u64> {
    let mut ptrs: Vec<_> = plans.iter().flat_map(|p| p.owned.iter().copied()).collect();
    if let Some(s) = slot.0.as_ref().and_then(|b| b.downcast_ref::<CudaSlot>()) {
        ptrs.push(s.kv_arena);
        ptrs.extend(s.states.iter().map(|s| s.0));
        ptrs.extend_from_slice(&s.snap);
        ptrs.retain(|&p| p != 0);
    }
    ptrs
}

/// [`crate::gpu::decode::Slot::kv_grows`].
pub(super) fn slot_kv_grows(s: &(dyn std::any::Any + Send + Sync), pos: usize) -> bool {
    // (A session whose copy was freed, or never fit, has it made by a step of its own too.)
    s.downcast_ref::<CudaSlot>()
        .is_some_and(|m| !m.kv.is_empty() && (m.kv_arena == 0 || m.kv.iter().any(|k| !k.holds(pos))))
}

/// The bytes of every session's device copy of its KV caches now.
pub(super) fn kv_copies_bytes() -> usize {
    KV_HELD.load(Ordering::Relaxed)
}

/// The bytes of the device copies of the KV caches of the sessions of model `owner`
/// ([`kv_owner`]) now.
fn kv_copies_bytes_of(owner: u64) -> usize {
    KV_HELD_BY
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .get(&owner)
        .copied()
        .unwrap_or(0)
}

/// A session's KV copies of model `owner` take `add` bytes more and `sub` fewer: counted in
/// [`KV_HELD`] and [`KV_HELD_BY`].
fn kv_held(owner: u64, add: usize, sub: usize) {
    if add == sub {
        return;
    }
    KV_HELD.fetch_add(add, Ordering::Relaxed);
    KV_HELD.fetch_sub(sub, Ordering::Relaxed);
    let mut by = KV_HELD_BY.lock().unwrap_or_else(|p| p.into_inner());
    let e = by.entry(owner).or_default();
    *e = (*e + add).saturating_sub(sub);
    if *e == 0 {
        by.remove(&owner);
    }
}

/// The model a graph's plans belong to, whose sessions' KV copies count together
/// ([`DecodePlan::kv_copies_held`]): [`Graph::layout_key`], else the device copy of its first
/// weight (as Metal's slots), else its caches' and states' shapes (`layout`).
fn kv_owner(g: &Graph, layout: u64) -> u64 {
    g.layout_key
        .map(|k| k as u64)
        .or_else(|| {
            g.ops.iter().find_map(|op| match op {
                Op::Linear { dev, .. } if !crate::gpu::decode::is_streamed(dev) && !crate::gpu::decode::is_card(dev) => {
                    Some(*dev as *const crate::gpu::DeviceWeight as u64)
                }
                _ => None,
            })
        })
        .unwrap_or(layout)
}

/// [`crate::gpu::decode::Slot::release_kv`].
pub(super) fn slot_release_kv(s: &mut (dyn std::any::Any + Send + Sync)) -> usize {
    if let Some(h) = s.downcast_mut::<CardHold>() {
        return h.0.release_kv();
    }
    s.downcast_mut::<CudaSlot>().map_or(0, CudaSlot::release_kv)
}

/// The card-plan slot session slot `s` keeps ([`CudaSlot::card`]), taken out of it (empty
/// when it keeps none).
pub(super) fn slot_take_card(s: &mut Slot) -> Slot {
    let Some(b) = s.0.as_mut() else { return Slot(None) };
    if let Some(m) = b.downcast_mut::<CudaSlot>() {
        return std::mem::take(&mut m.card);
    }
    if b.is::<CardHold>() {
        return s.0.take().and_then(|b| b.downcast::<CardHold>().ok()).map_or(Slot(None), |h| h.0);
    }
    Slot(None)
}

/// Session slot `s` keeps card-plan slot `card` ([`slot_take_card`]); one of another
/// backend's is dropped.
pub(super) fn slot_keep_card(s: &mut Slot, card: Slot) {
    match s.0.as_mut() {
        None => s.0 = Some(Box::new(CardHold(card))),
        Some(b) => {
            if let Some(m) = b.downcast_mut::<CudaSlot>() {
                m.card = card;
            } else if let Some(h) = b.downcast_mut::<CardHold>() {
                h.0 = card;
            }
        }
    }
}

/// The bytes of slot `s`'s KV copies (its own, not a kept card slot's).
pub(super) fn slot_kv_bytes(s: &Slot) -> usize {
    s.0.as_ref()
        .and_then(|b| b.downcast_ref::<CudaSlot>())
        .map_or(0, |m| if m.kv_arena != 0 { m.kv_bytes } else { 0 })
}

/// What the device keeps free beside a session's new KV copy for a step to wait for no
/// more ([`CudaPlan::await_kv_room`]): the other sessions' steps make buffers too.
const KV_MARGIN: usize = 256 << 20;

/// Sessions' KV copies freed to make room for another's ([`CudaSlot::release_kv`]), and the
/// lone steps that waited for such room ([`CudaPlan::await_kv_room`]), in this process.
static KV_RELEASED: AtomicU64 = AtomicU64::new(0);
static KV_WAITS: AtomicU64 = AtomicU64::new(0);
/// KV copies grown in their old one's place ([`CudaPlan::sync_kv`]: no room beside it).
static KV_REGROWN: AtomicU64 = AtomicU64::new(0);
/// The bytes of every session's KV copy now ([`CudaSlot::kv_bytes`]).
static KV_HELD: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// [`KV_HELD`] per model ([`CudaSlot::owner`]): a split between host and device leaves room
/// for its own sessions' copies to grow, not for another model's ([`kv_copies_bytes_of`]).
static KV_HELD_BY: Mutex<std::collections::BTreeMap<u64, usize>> = Mutex::new(std::collections::BTreeMap::new());

/// The bytes of the first KV copy made (0: none yet).
static KV_FIRST: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// `OXINFER_CUDA_KV_BUDGET=BYTES` (tests): a card with that much for its sessions' KV copies
/// in all; `Nx`: N times the first copy made (no limit until one was).
fn kv_budget() -> Option<usize> {
    match KV_BUDGET_SET.load(Ordering::Relaxed) {
        usize::MAX => {}
        0 => return None,
        b => return Some(b),
    }
    static B: std::sync::OnceLock<Option<(f64, bool)>> = std::sync::OnceLock::new();
    let (n, first) = (*B.get_or_init(|| {
        let v = std::env::var("OXINFER_CUDA_KV_BUDGET").ok()?;
        match v.strip_suffix('x') {
            Some(f) => Some((f.parse().ok()?, true)),
            None => Some((v.parse().ok()?, false)),
        }
    }))?;
    if !first {
        return Some(n as usize);
    }
    match KV_FIRST.load(Ordering::Relaxed) {
        0 => None,
        f => Some((n * f as f64) as usize),
    }
}

/// [`set_kv_budget`]'s (`usize::MAX`: not set, the environment's).
static KV_BUDGET_SET: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(usize::MAX);

/// Sets what `OXINFER_CUDA_KV_BUDGET` stands for, in bytes, from now on (None: no limit but
/// the card's), whatever the environment says.
pub(super) fn set_kv_budget(bytes: Option<usize>) {
    KV_BUDGET_SET.store(bytes.map_or(0, |b| b.clamp(1, usize::MAX - 1)), Ordering::Relaxed);
}

/// The steps that found no memory for their session's KV copy and were left to the CPU.
static KV_FAILED: AtomicU64 = AtomicU64::new(0);

/// How many steps found no memory for their session's KV copy, in this process: each was
/// left to the CPU.
pub(super) fn kv_copy_failures() -> u64 {
    KV_FAILED.load(Ordering::Relaxed)
}

/// How many times a session's KV copies grew in their old one's place ([`KV_REGROWN`]).
pub(super) fn kv_regrown() -> u64 {
    KV_REGROWN.load(Ordering::Relaxed)
}

/// How many times a session's device copy of its KV caches was freed to make room for
/// another session's, and how many steps waited for such room, in this process.
pub(super) fn kv_room_counts() -> (u64, u64) {
    (KV_RELEASED.load(Ordering::Relaxed), KV_WAITS.load(Ordering::Relaxed))
}

impl CudaSlot {
    /// Frees the device copy of the KV caches (the host holds them; the next step makes the
    /// copy again, [`CudaPlan::sync_kv`]): the bytes freed. The recurrent states' buffers stay.
    fn release_kv(&mut self) -> usize {
        // (A kept card-plan slot's copies too: the host holds those layers' caches as well.)
        let card = self.card.release_kv();
        if self.kv_arena == 0 || unsafe { self.cu.cuCtxSetCurrent(self.ctx) } != 0 {
            return card;
        }
        let bytes = self.kv_bytes + card;
        super::mem_free(&self.cu, self.kv_arena);
        kv_held(self.owner, 0, self.kv_bytes);
        self.kv_arena = 0;
        self.kv_bytes = 0;
        for m in &mut self.kv {
            (m.k, m.v, m.cap, m.synced, m.lo, m.hi) = (0, 0, 0, 0, 0, 0);
        }
        KV_RELEASED.fetch_add(1, Ordering::Relaxed);
        debug(&format!("a session's KV copies freed ({} MB)", bytes >> 20));
        bytes.max(1)
    }

    /// Where the kernels find recurrent state `i`: the host's copy during a step on it in place,
    /// else the device's.
    fn state(&self, i: usize) -> u64 {
        self.host_at.get(i).copied().unwrap_or(self.states[i].0)
    }
}
unsafe impl Sync for CudaSlot {}

impl Drop for CudaSlot {
    fn drop(&mut self) {
        // (`OXINFER_CUDA_DECODE_TRACE`: what freeing it took.)
        struct Timed(crate::clock::Instant);
        impl Drop for Timed {
            fn drop(&mut self) {
                if trace() {
                    eprintln!(
                        "[cuda decode: a session's device state freed in {:.2} ms]",
                        self.0.elapsed().as_secs_f64() * 1e3
                    );
                }
            }
        }
        let _timed = Timed(crate::clock::Instant::now());
        if !self.pend.is_empty() {
            settle_host();
        }
        // States only the device has go to their session before the buffers are freed.
        kept_down(self.generation);
        unsafe {
            if self.cu.cuCtxSetCurrent(self.ctx) != 0 {
                return;
            }
            for &e in &self.pend {
                self.cu.cuEventDestroy_v2(e);
            }
            if self.kv_arena != 0 {
                super::mem_free(&self.cu, self.kv_arena);
                kv_held(self.owner, 0, self.kv_bytes);
            }
            for &p in self.states.iter().map(|(p, _)| p).chain(&self.snap) {
                if p != 0 {
                    super::mem_free(&self.cu, p);
                }
            }
        }
    }
}

fn op_name(op: &Op) -> &'static str {
    match op {
        Op::Norm { .. } => "norm",
        Op::Linear { .. } => "linear",
        Op::QkRope { .. } => "qk-rope",
        Op::AddNorm { .. } => "add-norm",
        Op::Ew { .. } => "elementwise",
        Op::Attend { .. } => "attention",
        Op::GdnConv { .. } => "gdn-conv",
        Op::GdnRule(_) => "gdn-rule",
        Op::Mamba2(_) => "mamba2",
        Op::Route { .. } => "route",
        Op::Experts(_) => "experts (VRAM?)",
        Op::Steer { .. } => "steer",
        Op::NeuronEdit { .. } => "neuron-edit",
        Op::Glu { .. } => "glu",
        Op::HcPre { .. } => "hc-pre",
        Op::HcPost { .. } => "hc-post",
        Op::PleGate { .. } => "ple-gate",
        Op::QsaKey { .. } => "qsa-key",
        Op::QsaSelect { .. } => "qsa-select",
        Op::AttendSel { .. } => "qsa-attention",
        Op::LoraDown { .. } => "lora-down",
        Op::LoraUp { .. } => "lora-up",
        Op::Fold { .. } => "hadamard-fold",
        Op::LoopBlend { .. } => "loop-blend",
        Op::BlockConv { .. } => "block-conv",
    }
}

/// From how many positions (its own and the cached ones) a prefill step's attention takes
/// `dfattn2` rather than `dfattn`: at head dimension 64, and from 1024 positions at 128, where
/// its 128-row blocks still fill the GPU (Qwen3-8B, 512 tokens after none: dfattn 30 us, dfattn2
/// 32). `OXINFER_CUDA_FATTN2=0` / `1` takes one kernel always.
fn fattn2_from(hd: usize) -> usize {
    match std::env::var("OXINFER_CUDA_FATTN2").as_deref() {
        Ok("0") => usize::MAX,
        Ok(_) => 0,
        Err(_) if hd == 64 => 0,
        Err(_) => 1024,
    }
}

/// Whether fast prefill plans run attention of head dimension 512 on the tensor cores
/// (`dfattn_512`, `dfattnx_512`: Gemma 4 26B-A4B's five global layers, which read the whole
/// prompt). `OXINFER_CUDA_FATTN_512=0`: the f32 kernel of the multi-token plans, `PF_ATTN`
/// tokens a launch, as before (8,000 tokens then take 15.6 s on a DGX Spark, 12.7 s of them
/// in these five layers).
fn fattn_512() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OXINFER_CUDA_FATTN_512").map_or(true, |v| v != "0"))
}

/// Whether fast prefill plans run QSA's attention (`Op::AttendSel`) on the tensor cores: the
/// causal `dfattn_D` while every token selects all blocks, else `dfattns_D` over each token's
/// blocks (f16 keys, values and probabilities, as the dense prefill attention). With
/// `OXINFER_CUDA_QSA_FA=0` the f32 `dattnst_*` of the multi-token plans, `PF_ATTN` tokens a
/// launch, as before.
fn qsa_fa_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OXINFER_CUDA_QSA_FA").map_or(true, |v| v != "0"))
}

/// Whether the decode attention of `rep` query heads a KV head of `hd` over rows of `fmt` takes
/// `dattng_4` (and its kernels of a step's tokens and of batched rows): a GQA group of 16 heads
/// of 128 on half rows, whose block reads each key and value row once for the 16 (Muse Glimmer's
/// 32 heads on 2; `OXINFER_CUDA_ATTN_GQA=0`: `dattnh_4_4`, as before). An RTX PRO 6000,
/// `cuda::tests::dattn_bench`, us a layer, `dattnh_4_4` -> `dattng_4`: see `docs/muse-glimmer.md`.
fn gqa_attn(rep: usize, hd: usize, fmt: KvFmt) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    rep == 16 && hd == 128 && fmt == KvFmt::F16 && *ON.get_or_init(|| std::env::var("OXINFER_CUDA_ATTN_GQA").map_or(true, |v| v != "0"))
}

/// The query heads a block of the one-token attention takes (`dattn*_{d}_{g}`): the most of a
/// GQA group's that divide it, at most 16 / d (their sums in registers), and two at heads of
/// 512, which then read each key and value row once for both (the rows in registers serve the
/// two heads' sums). Each head's arithmetic is the one-head block's, so the grouping never
/// changes a bit. (q8 rows at 512 took one head a block until their long path loaded the next
/// key's codes ahead: `cuda::tests::dattn_bench`, `docs/performance.md`.)
pub(super) fn attn_grp(rep: usize, d: usize) -> usize {
    [8, 4, 2, 1]
        .into_iter()
        .find(|&g| rep.is_multiple_of(g) && (g * d <= 16 || (d == 16 && g == 2)))
        .unwrap_or(1)
}

/// `OXINFER_CUDA_DECODE_TRACE=1`: times each step's parts (synchronizing after the kernels).
/// Whether multi-token int8 matvecs sweep the weights once for their tokens (`mvqt_K`;
/// `OXINFER_CUDA_MVQT=0`: a grid row per token of `mvq_K`, as before).
pub(super) fn mvqt_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OXINFER_CUDA_MVQT").map_or(true, |v| v != "0"))
}

/// The kernels of `cuda_decode.cu` that wait for the grids before them before they touch memory
/// (`PDL_WAIT`): in a recorded step they take a programmatic edge (`PDL_FUNCS` in `cuda.rs`).
/// Not the matvecs and the Gated DeltaNet kernels on an integrated device: Qwen3.5-0.8B's
/// one-token steps on a DGX Spark went from 137.7 to 135.4 tok/s with them (129.7 with the
/// matvecs' prefetch, which such a device does not take: `DPREFETCH`), and level without.
pub(super) fn pdl_kernels(integrated: bool, hd: usize) -> Vec<String> {
    if hd != 0 {
        let mut kernels = Vec::new();
        let d = hd / 32;
        for g in [1, 2, 4, 8] {
            if g * d <= 16 || (d == 16 && g == 2) {
                kernels.push(format!("dattn_{d}_{g}"));
                kernels.push(format!("dattnh_{d}_{g}"));
                kernels.push(format!("dattnq_{d}_{g}"));
            }
        }
        return kernels;
    }

    let mut v: Vec<String> = [
        "dnorm",
        "dnorm_rt",
        "dnorm_q8",
        "dnorm_q8a",
        "dqk_rope",
        "dattn_combine",
        "dattn_combine_q8",
        "dew",
        "dglu",
    ]
    .map(String::from)
    .to_vec();
    if !integrated {
        v.extend(
            [
                "dgdn_conv",
                "dgdn_conv_r",
                "dgdn_rule",
                "dgdn_rule_r",
                "dmv_bf",
                "dmv_row_bf",
                "dmv_row_f32",
                "dmv_q8",
                "dmv_q4",
                "dmv_q4a",
                "dmv_f32",
                "dmv_f32_t",
                "dq8a_x",
                "dmvq_q4a",
                "dmvqp_q4a",
                "dmvqt_q4a",
                "dmvqpt_q4a",
                "dmvq3_q4a",
                "dmvq3t_q4a",
            ]
            .map(String::from),
        );
    }
    v
}

/// Whether fast prefill plans take affine Q4 matrices (the INT4 releases' codes with an offset
/// per group) on the device: the GEMM of their codes (`K_OQ4`, as plain Q4's), then their
/// offsets' part (`COp::QaFix`). `OXINFER_CUDA_Q4A_GEMM=0`: such a plan is not made (the prompt's
/// products on the host, as before). Muse Glimmer INT4 on an RTX PRO 6000: see
/// `docs/muse-glimmer.md`.
fn affine_pf_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OXINFER_CUDA_Q4A_GEMM").map_or(true, |v| v != "0"))
}

/// Whether a norm whose row the next matvec rounds to int8 does both in one launch
/// (`dnorm_q8`; `OXINFER_CUDA_NORM_Q8=0`: the norm, then `dq8_x`, as before). Read as a plan is
/// built (`dec_ab` sets it per engine).
fn norm_q8_on() -> bool {
    std::env::var("OXINFER_CUDA_NORM_Q8").map_or(true, |v| v != "0")
}

/// Whether the attention's combine, int8 gate / up pairs, prompt hyper-connection norms and
/// expert activations round their output for the next int8 product in their own launch.
/// `OXINFER_CUDA_EPI_Q8=0` keeps separate rounding. Read as a plan is built.
fn epi_q8_on() -> bool {
    std::env::var("OXINFER_CUDA_EPI_Q8").map_or(true, |v| v != "0")
}

/// Whether the int8 gate / up pairs round their output in their own launch (`mvqpq_K`): on a
/// discrete card, not on a unified-memory device, whose pairs read their rows staged through
/// shared memory (`MV_STAGE`), which `mvqpq_K`'s four rows a warp do not (a DGX Spark, Llama-3.2-1B
/// Q4_K_M chained: 280.5 tok/s without, 274.7 with). `OXINFER_CUDA_EPI_Q8=pair` / `attn`: the
/// pairs too / the attention's combine alone.
fn pair_q8_on() -> bool {
    match std::env::var("OXINFER_CUDA_EPI_Q8").as_deref() {
        Ok("0") | Ok("attn") => false,
        Ok("pair") => true,
        _ => !super::integrated(),
    }
}

/// Whether a pair of `n_out` x `n_in` takes `mvqpq_K` ([`pair_q8_on`]): up to Llama-3.2-1B's
/// 8192 x 2048 (`OXINFER_CUDA_EPI_Q8=pair`: every size). Its four rows a warp read the larger
/// pairs slower than `mvqp_K`'s one, by more than the `dq8_x` launch it saves (an RTX PRO 6000,
/// `cuda::tests::glimmer_mv_bench`, us, `mvqpq_K` -> `mvqp_K`: Q4_K 8192 x 2048 16.6 -> 13.7,
/// 12288 x 4096 39.8 -> 37.6, 17408 x 5120 73.3 -> 65.2, 19968 x 6656 114.1 -> 95.8; Q8_0
/// 19968 x 6656 229.1 -> 178.4; `dq8_x` about 1 us). Muse Glimmer Q4_K_M: 76.1 -> 78.5 tok/s.
fn pair_q8_fits(n_out: u32, n_in: u32) -> bool {
    static ANY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    n_out as u64 * n_in as u64 <= 8192 * 2048 || *ANY.get_or_init(|| std::env::var("OXINFER_CUDA_EPI_Q8").is_ok_and(|v| v == "pair"))
}

fn trace() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OXINFER_CUDA_DECODE_TRACE").is_some())
}

/// Passes the decode plans of this process ran on the device ([`passes`]).
pub(crate) static PASSES: AtomicU64 = AtomicU64::new(0);

/// How many passes (one-token steps, multi-token and prefill passes, steps of rows) decode
/// plans ran on the device in this process: what did not move over a model's pass ran on the
/// host (no room on the card, a graph without a plan).
pub(crate) fn passes() -> u64 {
    PASSES.load(Ordering::Relaxed)
}

/// Submissions of a host pass's work (its GEMMs, [`crate::gpu::Backend::matmul`]; its
/// attention, routed experts and few-row products: `attention`, `moe`, `matvec_rows`) this
/// process ran on the device ([`products`]).
static PRODUCTS: AtomicU64 = AtomicU64::new(0);

/// How many submissions of matrix products the device ran for host passes in this process:
/// what a family without a decode plan sends it of a prompt's long passes (Mistral 5), and
/// what the load's check of such a model counts ([`crate::gpu::device_products`]).
pub(crate) fn products() -> u64 {
    PRODUCTS.load(Ordering::Relaxed)
}

/// A submission of matrix products ran on the device: counted ([`products`]). `wrong`: whether
/// its results are to be made wrong ([`inject_wrong`]; each with [`product_wrong`]).
pub(crate) fn products_ran() -> bool {
    PRODUCTS.fetch_add(1, Ordering::Relaxed);
    wrong_injected()
}

/// [`inject_wrong`]'s result on a product the device gave back.
pub(crate) fn product_wrong(y: &mut [f32]) {
    make_wrong(y, None);
}

/// Whether a step's hidden rows are read back wrong ([`inject_wrong`]): 0 unset, 1 on, 2 off.
static WRONG: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Tests, and `OXINFER_CUDA_WRONG=1`: every pass of a decode plan gives its hidden states (and
/// logits) back reversed and four times too large, and so does every matrix product of a
/// host pass ([`products_ran`]), as a device that computes something else
/// than the CPU gives them (what the load's self-check, [`crate::devcheck`], is there to
/// catch; `OXINFER_METAL_WRONG` on Metal).
pub(crate) fn inject_wrong(on: bool) {
    WRONG.store(if on { 1 } else { 2 }, Ordering::Relaxed);
}

fn wrong_injected() -> bool {
    static ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    match WRONG.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => *ENV.get_or_init(|| std::env::var("OXINFER_CUDA_WRONG").is_ok_and(|v| v == "1")),
    }
}

/// A pass of a model that runs its own kernels on the device (Inkling-2's engine) gave
/// `hidden`: counted among the device's passes ([`passes`]), and made wrong when asked
/// ([`inject_wrong`]).
pub(crate) fn pass_ran(hidden: &mut [f32]) {
    PASSES.fetch_add(1, Ordering::Relaxed);
    if wrong_injected() {
        make_wrong(hidden, None);
    }
}

/// [`inject_wrong`]'s result on what a pass gave back.
fn make_wrong(hidden: &mut [f32], logits: Option<&mut [f32]>) {
    // (Reversed and four times too large: far from the right rows on any model.)
    hidden.reverse();
    hidden.iter_mut().for_each(|v| *v *= 4.0);
    if let Some(l) = logits {
        l.reverse();
        l.iter_mut().for_each(|v| *v *= 4.0);
    }
}

static PLAN_ID: AtomicU64 = AtomicU64::new(1);
static SLOT_ID: AtomicU64 = AtomicU64::new(1);

thread_local! {
    /// Plans built on this thread are exact (true: prefill plans take the split-half GEMM,
    /// decode plans f32 activations in their matvecs) or fast (false: the f16 GEMM, int8
    /// matvecs) whatever `gpu::exact` says ([`with_pf_exact`]; tests).
    static PF_EXACT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Fast multi-token plans built on this thread take the GEMMs for every GGUF format
    /// ([`CudaBackend::build_plan_gemm`]).
    static GEMM_ALL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Fast prefill plans built on this thread take the int8 GEMM (true) or the f16 one (false)
    /// whatever [`super::gemm_i8`] says ([`with_pf_i8`]; tests).
    static PF_I8: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Runs `f` with the plans it builds on this thread exact (`gemmi`, f32 matvecs) or fast
/// (`gemmh`, int8 matvecs).
#[cfg(test)]
pub(super) fn with_pf_exact<R>(exact: bool, f: impl FnOnce() -> R) -> R {
    let prev = PF_EXACT.with(|c| c.replace(Some(exact)));
    let r = f();
    PF_EXACT.with(|c| c.set(prev));
    r
}

/// Runs `f` with the fast prefill plans it builds on this thread on the int8 GEMM (`gemmq`) or
/// the f16 one (`gemmh`).
#[cfg(test)]
pub(super) fn with_pf_i8<R>(i8: bool, f: impl FnOnce() -> R) -> R {
    let prev = PF_I8.with(|c| c.replace(Some(i8)));
    let r = f();
    PF_I8.with(|c| c.set(prev));
    r
}

/// `OXINFER_GPU_PLAN_DEBUG`: says why a plan or a step was declined.
fn debug(why: &str) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ON.get_or_init(|| std::env::var_os("OXINFER_GPU_PLAN_DEBUG").is_some()) {
        eprintln!("[cuda decode: {why}]");
    }
}

/// With `OXINFER_GPU_PLAN_DEBUG`: waits for the device and names the first point (`what`) after
/// which it reports an error (a kernel's fault stays with the context: every later call fails).
fn check(be: &CudaBackend, what: impl FnOnce() -> String) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static SEEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !*ON.get_or_init(|| std::env::var_os("OXINFER_GPU_PLAN_DEBUG").is_some()) || SEEN.load(Ordering::Relaxed) {
        return;
    }
    let rc = unsafe { be.cu.cuCtxSynchronize() };
    if rc != 0 && !SEEN.swap(true, Ordering::Relaxed) {
        eprintln!("[cuda decode: the device reports error {rc} after {}]", what());
    }
}

impl CudaBackend {
    /// A block per output for small float projections with room for all their products in
    /// `dmv_row`'s shared memory. Keep the ordinary kernel for gate / up pairs and additions.
    fn mv_single(&self, name: &str, n_out: usize, n_in: usize, mode: u32) -> Option<(F, bool)> {
        let row = mode == 0 && matches!(name, "bf" | "f32") && n_out <= 512 && (1024..=8192).contains(&n_in) && !super::integrated();
        let prefix = if row { "dmv_row" } else { "dmv" };
        Some((self.func(&format!("{prefix}_{name}"))?, row))
    }

    /// Compile the native products on demand for each format.
    fn tiled_multi(&self, name: &str, pair: bool, n_in: usize) -> Option<MvMulti> {
        let (slot, id, tag) = match name {
            "bf" if n_in.is_multiple_of(256) => (&self.bf_sweep, 3, "sweep-bf-fast-{sm}"),
            "q8" if n_in.is_multiple_of(512) => (&self.q8_sweep, 4, "sweep-q8-fast-{sm}"),
            _ => return None,
        };
        let module = (*slot.get_or_init(|| self.compile_graph_module(0, 32, id, tag)))? as F;
        let p = if pair { "p" } else { "" };
        let kernel = |nt| self.module_kernel(module, &format!("dmvk{nt}{p}_{name}"));
        Some(if name == "bf" {
            MvMulti::Tiled32 {
                kernels: [kernel(2)?, kernel(4)?, kernel(8)?, kernel(16)?, kernel(32)?],
                half_after: if pair { 8 } else { 32 },
            }
        } else {
            MvMulti::Tiled16 {
                kernels: [kernel(2)?, kernel(4)?, kernel(8)?, kernel(16)?],
                half_after: if pair { 4 } else { 16 },
            }
        })
    }

    /// Keep the standard kernels for partial input tiles and when
    /// the optional module is unavailable.
    fn mv_multi(&self, name: &str, pair: bool, n_in: usize) -> Option<MvMulti> {
        if self.is_gb10()
            && let Some(tiled) = self.tiled_multi(name, pair, n_in)
        {
            return Some(tiled);
        }
        let p = if pair { "p" } else { "" };
        if self.is_gb10()
            && name == "q4"
            && n_in.is_multiple_of(1024)
            && let Some(k8) = self.func(&format!("dmvk8{p}_q4"))
            && let Some(k16) = self.func(&format!("dmvk16{p}_q4"))
        {
            let k4 = self.func(if pair { "dmvk4p_tiled_q4" } else { "dmvk4_q4" })?;
            return Some(MvMulti::Tiled16 {
                kernels: [self.func(&format!("dmvk2{p}_q4"))?, k4, k8, k16],
                half_after: if pair { 2 } else { 16 },
            });
        }
        Some(MvMulti::Standard(if name.starts_with("q4") {
            [
                self.func(&format!("dmvk2{p}_{name}"))?,
                self.func(&format!("dmvk4{p}_{name}"))?,
                self.func(&format!("dmvk{p}_{name}"))?,
            ]
        } else {
            [self.func(&format!("dmvk_{name}"))?; 3]
        }))
    }

    /// An allocation of `bytes` found no memory: told to the plan being built
    /// ([`crate::gpu::decode::PlanCache::get`]), and the bytes it lacked
    /// ([`crate::gpu::decode::alloc_failed_short`]).
    fn alloc_failed_for(&self, bytes: usize) {
        let (mut free, mut all) = (0usize, 0usize);
        unsafe { self.cu.cuMemGetInfo_v2(&mut free, &mut all) };
        let room = super::usable_free(free, all);
        // (An allocation the driver refused with the room seemingly there: all of it.)
        let short = match bytes.saturating_sub(room) {
            0 => bytes,
            s => s,
        };
        crate::gpu::decode::alloc_failed_short(room >> 20, short as u64);
    }

    /// Account for a plan allocation. The caller must write it before reading.
    fn alloc_uninit(&self, bytes: usize) -> Option<u64> {
        let mut d = 0u64;
        let n = bytes.max(256);
        if super::plan_room_denied() || super::card_short(n) || unsafe { self.cu.cuMemAlloc_v2(&mut d, n) } != 0 {
            self.alloc_failed_for(n);
            return None;
        }
        super::card_alloc(d, n);
        Some(d)
    }

    /// Device allocation of `bytes`, zeroed on the default stream.
    fn alloc_zeroed(&self, bytes: usize) -> Option<u64> {
        let d = self.alloc_uninit(bytes)?;
        if unsafe { self.cu.cuMemsetD8_v2(d, 0, bytes.max(256)) } != 0 {
            super::mem_free(&self.cu, d);
            return None;
        }
        Some(d)
    }

    /// Compiles `g` for steps of up to `tokens` tokens (1: the single-token plan).
    pub(super) fn build_plan(&self, g: &Graph, tokens: usize) -> Option<CudaPlan<'_>> {
        self.build_plan_mode(g, tokens, false)
    }

    /// Compiles `g` as a prefill plan (`Backend::decode_plan_prefill`): steps of up to
    /// `OXINFER_CUDA_PREFILL_TOKENS` tokens (default 512, or [`PF_TOKENS_MOE`] /
    /// [`PF_TOKENS_WIDE`]; at most `tokens`), the matmuls as tensor-core GEMMs over the stored
    /// GGUF blocks and every other op over all the step's tokens in one launch (attention in
    /// batches); bf16 matrices go
    /// through the ggml BF16 kernels, Q8 and Q4 ones (fast plans only) through `K_OQ8` /
    /// `K_OQ4`, affine Q4 ones (fast plans only) as plain Q4's codes and then their offsets
    /// (`COp::QaFix`; with `OXINFER_CUDA_Q4A_GEMM=0` such graphs are declined and their prompts
    /// keep the op-by-op path).
    pub(super) fn build_plan_pf(&self, g: &Graph, tokens: usize) -> Option<CudaPlan<'_>> {
        let n = std::env::var("OXINFER_CUDA_PREFILL_TOKENS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or_else(|| {
                let floats: usize = g.bufs.iter().sum();
                let moe = g.ops.iter().any(|op| matches!(op, Op::Experts(_)));
                // A streamed dense model that would not fit the device held: no held bits to
                // match, and a longer chunk reads its streamed units once for twice the tokens
                // (Qwen3-8B Q4_K_M on a DGX Spark at a 3 GB budget, pp2048: 703 -> 1437 tok/s;
                // held, 1024 is level with 512 there, docs/streaming.md).
                let streamed = |d: &crate::gpu::DeviceWeight| crate::gpu::decode::is_streamed(d);
                let unfit = !moe
                    && super::stream_units()
                    && g.gate.as_ref().is_some_and(|gt| !gt.held_fits())
                    && g.ops.iter().any(
                        |op| matches!(op, Op::Linear { dev, w2, .. } if streamed(dev) || w2.as_ref().is_some_and(|(_, d)| streamed(d))),
                    );
                // A split's card plan: the most tokens always (each step sends every host layer's
                // weights; its arena is the device layers' prompt plan's, which the split's room
                // counted at these tokens), and that plan, whose arena is as large as the card
                // plan's, with it counted as room it has.
                if unfit {
                    PF_TOKENS_WIDE
                } else if moe
                    && self.bind()
                    && (g.card || {
                        let (mut free, mut all) = (0usize, 0usize);
                        unsafe { self.cu.cuMemGetInfo_v2(&mut free, &mut all) };
                        4 * floats * 4 * PF_TOKENS_MOE <= super::usable_free(free, all) + crate::gpu::decode::arena_least()
                    })
                {
                    PF_TOKENS_MOE
                } else if super::integrated() && floats <= PF_WIDE_FLOATS {
                    PF_TOKENS_WIDE
                } else {
                    PF_TOKENS
                }
            });
        let tokens = tokens.min(n).clamp(2, PF_MAX_TOKENS);
        // A card plan whose routed experts go in pieces ([`Piece`], their kernels the grouped
        // GEMMs): with the plan of its experts whole for steps of fewer tokens
        // ([`CudaPlan::tail`]). One whose ops did not take the pieces: its experts whole.
        if g.card && gx_min() <= tokens && !crate::gpu::decode::card_pieces(g).is_empty() {
            let measuring = crate::gpu::decode::card_measuring();
            if let Some(mut main) = self.build_plan_mode(g, tokens, true) {
                let tail = crate::gpu::decode::card_whole(|| self.build_plan_mode(g, (gx_min() - 1).clamp(2, tokens), true));
                if tail.is_none() {
                    debug("card weights: no plan of the experts whole for short steps (those on the host)");
                }
                main.tail = tail.map(Box::new);
                return Some(main);
            }
            if measuring {
                // (Measured: the plan of short steps too.)
                crate::gpu::decode::card_whole(|| self.build_plan_mode(g, (gx_min() - 1).clamp(2, tokens), true));
                return None;
            }
        }
        if g.card {
            return crate::gpu::decode::card_whole(|| self.build_plan_mode(g, tokens, true));
        }
        self.build_plan_mode(g, tokens, true)
    }

    /// Compiles `g` as a fast multi-token plan (`Backend::decode_plan_multi_fast`: speculative
    /// verification, batched rows): a multi-token plan (the recurrent ops' inputs kept for a
    /// rewind, the rows' kernels) whose matmuls over the GGUF formats without a multi-token
    /// int8 matvec ([`gemm_format`]; the others' `mvqt_K` already reads a weight once for 8
    /// tokens) run as the prefill plans' GEMMs, one read of each
    /// weight for all the step's tokens on the tensor cores, from [`gemm_min`] tokens on. The
    /// other matmuls keep the exact plan's kernels. A token's results differ from its one-token
    /// step's in rounding (the GEMMs' int8 or f16 operands). None for `gpu::exact`, one token,
    /// or a graph none of whose matmuls takes the GEMMs (the caller then builds the exact
    /// plan).
    pub(super) fn build_plan_fast(&self, g: &Graph, tokens: usize) -> Option<CudaPlan<'_>> {
        if tokens < 2 || PF_EXACT.with(|c| c.get()).unwrap_or_else(crate::gpu::exact) || act_planes(g) > 1 {
            return None;
        }
        self.build_plan_kind(g, tokens, false, true, MAX_TOKENS)
    }

    /// [`Self::build_plan_fast`] with every GGUF matmul on the GEMMs, those of the formats with
    /// an int8 sweep too (`gemm_format`): a draft's block, whose rounding nothing depends on
    /// (`Backend::decode_plan_multi_draft`), of more rows than a sweep's launch takes.
    pub(super) fn build_plan_gemm(&self, g: &Graph, tokens: usize) -> Option<CudaPlan<'_>> {
        let prev = GEMM_ALL.with(|c| c.replace(true));
        let plan = self.build_plan_fast(g, tokens);
        GEMM_ALL.with(|c| c.set(prev));
        plan
    }

    /// The matrices of routed experts that are on-demand parts of streamed unit `u` (expert
    /// `e` its part `e`), as the kernels take them over the mapped file's pages
    /// ([`super::CudaBackend::host_weight`], no copy): `groups` the gate, down and up matrices
    /// of every expert. None (with the reason under `OXINFER_GPU_PLAN_DEBUG`) where one has no
    /// kernels in place or lies outside its part's memory (the step would read pages the
    /// streamer does not hold for it).
    fn part_weights(&self, gate: &dyn crate::gpu::decode::UnitGate, u: usize, groups: &[&[WeightRef]]) -> Option<Vec<Vec<CudaWeight>>> {
        let n = gate.part_count(u);
        let spans: Vec<Vec<(usize, usize)>> = (0..n).map(|e| gate.part_spans(u, e)).collect();
        let mut out = Vec::with_capacity(groups.len());
        for ws in groups {
            if ws.len() != n {
                debug(&format!("streamed experts: {} matrices for the {n} parts of unit {u}", ws.len()));
                return None;
            }
            let mut v = Vec::with_capacity(n);
            for (e, w) in ws.iter().enumerate() {
                let Some(cw) = self.host_weight(w) else {
                    debug(&format!(
                        "streamed experts: no kernels in place over expert {e} of unit {u} ({:?})",
                        fmt(w)
                    ));
                    return None;
                };
                let (lo, len) = match w {
                    WeightRef::Bf16(v) => (v.as_ptr() as usize, v.len() * 2),
                    WeightRef::Q8(m) => (m.q.as_ptr() as usize, m.q.len()),
                    WeightRef::Q4(m) => (m.q.as_ptr() as usize, m.q.len()),
                    WeightRef::Gguf(m) => (m.data.as_ptr() as usize, m.data.len()),
                };
                let inside = |a: usize, l: usize| spans[e].iter().any(|&(s, sl)| a >= s && a + l <= s + sl);
                let side = [cw.scales, cw.offsets]
                    .into_iter()
                    .filter(|&a| a != 0)
                    .all(|a| inside(a as usize, 1));
                if !inside(lo, len.max(1)) || !side {
                    debug(&format!("streamed experts: expert {e} of unit {u} outside its part's memory"));
                    return None;
                }
                v.push(cw);
            }
            out.push(v);
        }
        Some(out)
    }

    /// Compile the first attention width alongside the common graph
    /// kernels when the host has room. A declined worker leaves the
    /// attention module to its usual first lookup.
    fn prepare_graph(&self, g: &Graph, formats: &[KvFmt]) -> Option<()> {
        if self.decode_modules[0].get().is_none()
            && let Some((hd, fmt)) = g.ops.iter().find_map(|op| match op {
                Op::Attend { hd, kv, .. } | Op::AttendSel { hd, kv, .. } => Some((*hd, *formats.get(*kv)?)),
                _ => None,
            })
            && let Ok(_guard) = super::WARMUP.try_lock()
            && self.compile_workers().0 >= 2
        {
            return std::thread::scope(|scope| {
                let _ = std::thread::Builder::new().spawn_scoped(scope, || {
                    self.decode_module(hd, fmt);
                });
                self.decode_module(0, KvFmt::F32).map(|_| ())
            });
        }
        self.decode_module(0, KvFmt::F32).map(|_| ())
    }

    fn build_plan_mode(&self, g: &Graph, tokens: usize, pf: bool) -> Option<CudaPlan<'_>> {
        self.build_plan_kind(g, tokens, pf, false, MAX_TOKENS)
    }

    /// Independent rows split their matvecs into register-sized sweeps.
    /// The single-session entry point keeps its original token limit.
    pub(super) fn build_plan_rows(&self, g: &Graph, rows: usize) -> Option<CudaPlan<'_>> {
        self.build_plan_kind(g, rows, false, false, crate::qwen::QWEN4_ROWS)
    }

    /// `pf`: a prefill plan; `fast_mt`: a fast multi-token plan (never both).
    fn build_plan_kind(&self, g: &Graph, tokens: usize, pf: bool, fast_mt: bool, limit: usize) -> Option<CudaPlan<'_>> {
        if !self.bind() || g.params.is_some() || tokens == 0 || (!pf && tokens > limit) {
            return None;
        }
        // Streamed weights (the linear layers of units outside the resident set, which carry
        // `streamed_weight`): on a unified-memory device whose GPU walks the host's page tables
        // ([`super::stream_units`]) the plan reads their matrices in place from the mapped
        // pages, each unit entered before its kernels launch and left once they ran
        // ([`UnitRun`]), one-token and multi-token decode plans and prefill plans alike (a
        // prompt's chunk reads each streamed unit once for all its tokens, and a routed layer's
        // experts once for the union of their routing). Elsewhere, and for fast multi-token
        // plans, such graphs are declined: their steps are the host's (docs/performance.md,
        // "Streamed weights and CUDA decode plans").
        let streamed = |d: &crate::gpu::DeviceWeight| crate::gpu::decode::is_streamed(d);
        // Routed experts that are on-demand parts of their unit (`UnitGate::part_count`, one a
        // expert): read in place too, each step entering the parts its tokens route to (the
        // routing read back before the op, see `UnitRun::at`), never copied to the device (the
        // copy would read every expert of the model).
        let parts_of = |i: usize| -> Option<usize> {
            let gate = g.gate.as_ref()?;
            let Op::Experts(ex) = &g.ops[i] else { return None };
            let u = g.units.iter().take_while(|u| u.0 <= i).last()?.1;
            (super::stream_units() && gate.part_count(u) > 0 && gate.part_count(u) == ex.gate.len()).then_some(u)
        };
        let streams = g.ops.iter().enumerate().any(|(i, op)| {
            matches!(op, Op::Linear { dev, w2, .. } if streamed(dev) || w2.as_ref().is_some_and(|(_, d)| streamed(d)))
                || parts_of(i).is_some()
        });
        if streams {
            let why = if !super::stream_units() {
                Some("streamed weights: no streamed units on a card with memory of its own")
            } else if fast_mt {
                Some("streamed weights: not in fast multi-token plans")
            } else if g.gate.is_none() {
                Some("streamed weights without a streamer")
            } else {
                None
            };
            if let Some(why) = why {
                debug(why);
                return None;
            }
        }
        // Resolve the module before allocating the plan's buffers. A
        // failed compile leaves the dense CUDA path available.
        let kv_half = kv_fmts(g);
        self.prepare_graph(g, &kv_half)?;
        // The host layers of a split model, their weights sent to the card at each step
        // (`cuda_card.rs`): prompt plans only, in the arena of the device layers' prompt plan
        // where it lends one ([`crate::gpu::decode::card_pair`]).
        let card: std::cell::RefCell<Option<card::CardStream>> = std::cell::RefCell::new(None);
        let lender = if g.card { card_lender() } else { None };
        if g.card {
            if !pf || streams {
                debug("card weights: prompt plans only");
                return None;
            }
            *card.borrow_mut() = Some(card::CardStream::new(self, g, lender.as_deref())?);
        }
        let mt = tokens > 1;
        let ring = kv_rings(g, tokens);
        // The matmuls as GEMMs over the step's tokens: a prefill plan's all, a fast multi-token
        // plan's by format.
        let gemm = pf || fast_mt;
        let gemm_all = fast_mt && GEMM_ALL.with(|c| c.get());
        let gemm_k = |k: &super::GgKernels| pf || (fast_mt && (gemm_all || gemm_format(k)));
        // Prefill plans: the fast GEMM (f16 operands) and attention on the tensor cores unless
        // exact (`gpu::exact`; the attention also with `gpu::exact_attention`).
        let fast_gemm = gemm && !PF_EXACT.with(|c| c.get()).unwrap_or_else(crate::gpu::exact);
        let planes = if pf { pf_planes(g) } else { act_planes(g) };
        // (A precise prompt on the int8 GEMMs, every matmul once per plane, or on the exact ones.)
        let pf_i8 = pf && planes > 1 && pf_int8();
        // (With planes the tensor-core attention takes its operands as two f16 halves,
        // `dfattnx_D`: f16 queries, keys and values move a routed model's outputs as one plane
        // does. `OXINFER_CUDA_PLANES_ATTN=f16` keeps the fast kernels, `f32` takes the f32 ones.)
        let attn_env = planes_attn();
        let fast_attn = pf && fast_gemm && !crate::gpu::exact_attention() && (planes == 1 || attn_env == "f16");
        let split_attn = pf && fast_gemm && !crate::gpu::exact_attention() && planes > 1 && attn_env.is_empty();
        let fa_name = if split_attn { "dfattnx" } else { "dfattn" };
        // The int8 matvecs, and with them the fast prefill plans' int8 GEMM.
        // (With planes and the f32 matvecs: the rows of a prefill plan's int8 GEMMs only.)
        let q8 = !PF_EXACT.with(|c| c.get()).unwrap_or_else(crate::gpu::exact)
            && std::env::var("OXINFER_CUDA_MVQ").map_or(true, |v| v != "0")
            && (planes == 1 || pf || !planes_mv_f32());
        let force_i8 = PF_I8.with(|c| c.get());
        let gemm_i8 = fast_gemm && q8 && force_i8.unwrap_or_else(|| super::gemm_i8_planes(planes));
        // The new IQ1/IQ2 GEMMs change the rounding of a prompt. Take them only on an
        // explicit int8 request, with the same choice for the whole plan.
        let low_iq_i8 = gemm_i8
            && (force_i8.or_else(super::gemm_i8_env) == Some(true)
                || crate::kernels::process_prefill_gemm() == crate::kernels::PrefillGemm::Int8);
        // The arena: every buffer 256-byte aligned; in a multi-token plan, `tokens` rows of `tsz`
        // floats (256-byte aligned too).
        let mut tsz: Vec<usize> = g.bufs.iter().map(|&n| if mt { n.next_multiple_of(64) } else { n }).collect();
        if pf {
            for op in &g.ops {
                if let Op::QsaSelect { scores, cap, .. } = *op
                    && scores.off == 0
                    && cap == g.bufs[scores.buf]
                {
                    tsz[scores.buf] = qsa_workspace(cap, tokens);
                }
            }
        }
        let mut total = 0usize;
        let mut region = |bytes: usize| {
            let o = total;
            total += bytes.next_multiple_of(256);
            o
        };
        let boff: Vec<usize> = tsz.iter().map(|&n| region(n * tokens * 4)).collect();
        let sp_off = region(16 * tokens);
        let cs_off = region(tokens * 2 * g.rope_halves.iter().sum::<usize>() * 4);
        let kv_rows: Vec<usize> = g.kv.iter().map(|&(n, hd)| n * hd).collect();
        let kvout_len = 2 * tokens * kv_rows.iter().sum::<usize>();
        let kvout_off = region(kvout_len * 4);
        let lora_tile = |name: &str, rank: usize, width: usize| {
            if tokens >= 32 && self.sm == (12, 1) && self.integrated && (8..=256).contains(&rank) && rank.is_multiple_of(8) && width >= 1024
            {
                self.func(name)
            } else {
                Some(std::ptr::null_mut())
            }
        };
        let str_off = region(g.strengths.len().max(1) * 4);
        let str_p = P {
            a: A | str_off as u64,
            ts: 0,
        };
        // `OXINFER_CUDA_GDN_SPLIT`: `0` the prefill plans' Gated DeltaNet rule in one kernel
        // (`dgdn_rule_t`), `exact` the split rule in its order of sums on fast plans too.
        let gdn_split = std::env::var("OXINFER_CUDA_GDN_SPLIT").unwrap_or_default();
        // The block recurrence (`dgdn_seqb*`, in `dgdn_seq`'s order): on a
        // unified-memory device from 32 value heads on, where a warp per state column leaves
        // its few SMs many more blocks than they hold (DGX Spark, the rule of a 512-token step:
        // Qwen3.5-9B's 32 heads and Qwen3.8-27B's 48, docs/platforms.md; Qwen3.5-0.8B's 16 were
        // level and take the chunks below). `OXINFER_CUDA_GDN_SPLIT=block` / `warp` takes one
        // always.
        let gdn_block = |r: &crate::gpu::decode::GdnRule| {
            r.hdk / 32 * r.hdv <= 512
                && r.hdk <= 256
                && match gdn_split.as_str() {
                    "block" => true,
                    "" => super::integrated() && r.nv >= 32,
                    _ => false,
                }
        };
        // The chunked rule (`dgdn_ca_HDK` / `dgdn_cb_HDK_JW`) where the recurrence would be a
        // warp per column (fast plans, the rule split; a unified-memory device's heads of 32
        // and more keep the block recurrence, which `OXINFER_CUDA_GDN_SPLIT=chunk` overrides):
        // the state's columns a block takes, so that the blocks are about as many as the SMs
        // (each holds one: up to 94 KB of shared memory). On a DGX Spark, a 512-token step of
        // Qwen3.5-0.8B 11.2k -> 12.3k tok/s against the warps, Qwen3.5-4B Q4_K_M 4.41k with the
        // block per head against 4.35k (docs/performance.md). `OXINFER_CUDA_GDN_SPLIT=warp`
        // keeps the warps; `OXINFER_CUDA_GDN_JW=16`, `32` or `64` takes that width.
        let gdn_jw: Option<u32> = std::env::var("OXINFER_CUDA_GDN_JW").ok().and_then(|v| v.parse().ok());
        let gdn_chunk = |r: &crate::gpu::decode::GdnRule| -> Option<u32> {
            let on = matches!(gdn_split.as_str(), "" | "chunk");
            if !(pf && fast_gemm && on && !gdn_block(r) && matches!(r.hdk, 32 | 64 | 128) && r.hdv.is_multiple_of(16)) {
                return None;
            }
            let sms = super::sms().max(1) as usize;
            let jw = gdn_jw.unwrap_or_else(|| {
                [16u32, 32]
                    .into_iter()
                    .find(|&jw| r.nv * r.hdv.div_ceil(jw as usize) <= sms)
                    .unwrap_or(64)
            });
            (matches!(jw, 16 | 32 | 64) && (jw == 16 || r.hdv.is_multiple_of(jw as usize))).then_some(jw)
        };
        let mut part_floats = 0usize;
        let mut pair_floats = 0usize;
        // A gate / up pair can round its output for the next matmul (q8y).
        let mut pair_out_max = 0usize;
        // Groups a row of the widest affine Q4 matrix of a prefill plan (`COp::QaFix`'s sums).
        let mut qa_gpr = 0usize;
        // A token's row of the split Gated DeltaNet rule's scratch (prefill plans).
        let mut gdn_floats = 0usize;
        // The widest input of a GGUF matmul (the fast prefill GEMM's f16 rows).
        let mut gemm_in_max = 0usize;
        // The grouped routed experts of prefill plans (`MoeBufs`): the most experts a token, the
        // widest experts, the widest input, the most experts.
        let mut moe_need = (0usize, 0usize, 0usize, 0usize);
        // The int8 expert matvecs' activations: k inter values a token at most.
        let mut q8a_need = 0usize;
        let mut consts: Vec<f32> = Vec::new();
        let mut cst = |v: &[f32]| -> P {
            consts.resize(consts.len().next_multiple_of(16), 0.0);
            let o = consts.len() * 4;
            consts.extend_from_slice(v);
            P { a: C | o as u64, ts: 0 }
        };
        let byte = |v: View| P {
            a: A | (boff[v.buf] + v.off * 4) as u64,
            ts: (tsz[v.buf] * 4) as u64,
        };
        // Replay inputs of the recurrent ops (multi-token plans): consecutive rows after the rest.
        let mut saves: Vec<usize> = Vec::new();
        let mut save = |n: usize| -> P {
            saves.push(n * tokens);
            P {
                a: S | (saves.len() - 1) as u64,
                ts: (n * 4) as u64,
            }
        };
        let mut kvout_at = Vec::with_capacity(kv_rows.len());
        let mut o = 0usize;
        for &r in &kv_rows {
            let ts = (r * 4) as u64;
            kvout_at.push((
                P {
                    a: A | (kvout_off + o * 4) as u64,
                    ts,
                },
                P {
                    a: A | (kvout_off + (o + tokens * r) * 4) as u64,
                    ts,
                },
            ));
            o += 2 * tokens * r;
        }
        let cs_table = |r: usize| P {
            a: A | (cs_off + 4 * tokens * 2 * g.rope_halves[..r].iter().sum::<usize>()) as u64,
            ts: (2 * g.rope_halves[r] * 4) as u64,
        };
        let mut owned: Vec<u64> = Vec::new();
        // References to the shared expert weights, released with the plan.
        let mut cached: Vec<super::CacheRefs> = Vec::new();
        let free = |owned: &[u64]| {
            for &p in owned {
                super::mem_free(&self.cu, p);
            }
        };
        let mut ops: Vec<COp> = Vec::new();
        let mut df_workspace = 0;
        let mut df_sizes = std::collections::HashMap::new();
        // The outputs of the NVFP4 MLPs' quantizers (`Ew::Nvfp4Act`), whose NVFP4 matvecs read
        // them as exact integers ([`MODE_F4`]), and whether any does.
        let mut f4_src: Vec<u64> = Vec::new();
        let mut f4_any = false;
        // The planes of the affine Q4 matvecs' rows ([`COp::Mq4a`]; 1 without them).
        let mut q4a_np = 1usize;
        // The graph op of the last norm pushed (one-token plans join the next one's row to it).
        let mut last_norm: Option<usize> = None;
        let mut head_from = usize::MAX;
        let mut failed = String::new();
        // A Q8 or Q4 matrix went to the ggml kernels (fast prefill plans).
        let quant = std::cell::Cell::new(false);
        // Every layer's experts the shared cache lacks, up in one go before the ops take them
        // (rather than layer after layer).
        {
            let groups: Vec<&[WeightRef]> = g
                .ops
                .iter()
                .enumerate()
                .filter_map(|(i, op)| match op {
                    Op::Experts(ex) if parts_of(i).is_none() => Some(ex),
                    _ => None,
                })
                .flat_map(|ex| [Some(&ex.gate[..]), ex.up.as_deref(), Some(&ex.down[..])].into_iter().flatten())
                .collect();
            if !groups.is_empty() && !g.card {
                self.upload_new_gguf(&groups);
            }
        }
        // A matrix as the kernels take it: the device copy, or a streamed one's pages in place.
        let host_addrs: std::cell::RefCell<Vec<u64>> = Default::default();
        let cw_of = |w: &WeightRef, dev: &crate::gpu::DeviceWeight| -> Option<CudaWeight> {
            if streamed(dev) {
                let Some(cw) = self.host_weight(w) else {
                    debug(&format!(
                        "streamed weights: no kernels over a {} matrix in place at {:#x}",
                        fmt(w).unwrap_or("?"),
                        match w {
                            WeightRef::Bf16(v) => v.as_ptr() as usize,
                            WeightRef::Q8(m) => m.q.as_ptr() as usize,
                            WeightRef::Q4(m) => m.q.as_ptr() as usize,
                            WeightRef::Gguf(m) => m.data.as_ptr() as usize,
                        }
                    ));
                    return None;
                };
                host_addrs
                    .borrow_mut()
                    .extend([cw.data, cw.scales, cw.offsets].into_iter().filter(|&a| a != 0));
                Some(cw)
            } else if crate::gpu::decode::is_card(dev) {
                card.borrow().as_ref()?.weight(self, w)
            } else {
                dev.downcast_ref::<CudaWeightBox>().map(|b| b.0)
            }
        };
        // Streaming units: where each starts among the plan's ops (see `Graph::units`).
        let mut unit_at: Vec<(usize, usize)> = Vec::new();
        // The plan's ops over routed experts read in place (`parts_of`).
        let mut part_ops: Vec<usize> = Vec::new();
        // A card plan's routed experts ops in pieces ([`Piece`]): per plan op its piece; the
        // graph op lowered last when its experts go in pieces (op, its first plan op, experts a
        // piece, pieces), expanded once lowered.
        let mut pieces: std::collections::HashMap<usize, Piece> = Default::default();
        let mut pieced: Option<(usize, usize, usize, usize)> = None;
        let mut moe_np = 1usize;
        let built: Option<()> = (|| {
            let mut expand = |ops: &mut Vec<COp>, pieced: &mut Option<(usize, usize, usize, usize)>| -> Option<()> {
                let Some((i, n0, per, np)) = pieced.take() else { return Some(()) };
                let j = expand_pieces(ops, n0, per, np, &mut pieces)?;
                card.borrow_mut().as_mut()?.mark_pieces(i, j);
                moe_np = moe_np.max(np);
                Some(())
            };
            for (i, op) in g.ops.iter().enumerate() {
                expand(&mut ops, &mut pieced)?;
                failed = format!("{i} ({})", op_name(op));
                if let Some((per, np)) = card.borrow().as_ref().and_then(|c| c.pieces(i)) {
                    pieced = Some((i, ops.len(), per, np));
                }
                if i == g.head_from {
                    head_from = ops.len();
                }
                if streams {
                    for &(_, u) in g.units.iter().filter(|x| x.0 == i) {
                        unit_at.push((ops.len(), u));
                    }
                }
                if let Some(c) = card.borrow_mut().as_mut() {
                    c.mark(i, ops.len());
                }
                match *op {
                    Op::Norm {
                        x,
                        out,
                        ref w,
                        pre,
                        n,
                        rows,
                        x_stride,
                        out_stride,
                        eps,
                        add,
                    } if w
                        .as_deref()
                        .is_none_or(|w| w.len() == n || (w.len() == rows * n && x_stride == n && out_stride == n)) =>
                    {
                        // (Weights per row: Mamba-2's norm over the groups of its output.)
                        let per_row = w.as_deref().is_some_and(|w| rows > 1 && w.len() == rows * n);
                        let f = self.func("dnorm")?;
                        let (xp, op, wp) = (byte(x), byte(out), w.as_deref().map_or(P::default(), &mut cst));
                        let p = NormP {
                            n: n as u32,
                            eps,
                            has_w: w.is_some() as u32,
                            add: add as u32,
                            x_stride: x_stride as u32,
                            o_stride: out_stride as u32,
                            pre,
                            w_stride: if per_row { n as u32 } else { 0 },
                        };
                        // Adjacent norms of contiguous rows and weights (Qwen4-Exp's
                        // streams) can share a launch. The prompt kernel already
                        // supports independent row and token strides. Keep separate
                        // launches for verification plans using one row per token.
                        let next = |a: P, r: u32| P {
                            a: a.a + 4 * (r * p.n) as u64,
                            ts: a.ts,
                        };
                        let joined = (!mt || pf)
                            && !per_row
                            && rows == 1
                            && x_stride == n
                            && out_stride == n
                            && last_norm == Some(i.wrapping_sub(1))
                            && i != g.head_from
                            && !g.units.iter().any(|u| u.0 == i)
                            && match ops.last_mut() {
                                Some(COp::Norm {
                                    f: lf,
                                    x: lx,
                                    out: lo,
                                    w: lw,
                                    p: lp,
                                    rows: lr,
                                    ..
                                }) if *lf == f
                                    && lp.n == p.n
                                    && lp.eps == p.eps
                                    && lp.has_w == p.has_w
                                    && lp.add == p.add
                                    && lp.pre == p.pre
                                    && lp.x_stride == p.n
                                    && lp.o_stride == p.n
                                    && (lp.w_stride == p.n || *lr == 1)
                                    && (!mt || {
                                        let span = 4 * (*lr as u64 + 1) * p.n as u64;
                                        lx.ts >= span && lo.ts >= span && (lx.a == lo.a || lx.a.abs_diff(lo.a) >= span)
                                    })
                                    && next(*lx, *lr) == xp
                                    && next(*lo, *lr) == op
                                    && (p.has_w == 0 || next(*lw, *lr) == wp) =>
                                {
                                    *lr += 1;
                                    if p.has_w != 0 {
                                        lp.w_stride = p.n;
                                    }
                                    true
                                }
                                _ => false,
                            };
                        if !joined {
                            ops.push(COp::Norm {
                                f,
                                x: xp,
                                out: op,
                                w: wp,
                                p,
                                rows: rows as u32,
                                threads: n.next_multiple_of(32).min(1024) as u32,
                            });
                        }
                        last_norm = Some(i);
                    }
                    Op::Linear {
                        ref w,
                        dev,
                        ref w2,
                        n_out,
                        n_in,
                        x,
                        y,
                        mode,
                    } => {
                        if !n_in.is_multiple_of(32) {
                            return None;
                        }
                        // Unpack before the kernels that read this projection.
                        // Both members of a pair must survive until the fused
                        // matvec (or both GEMMs) has consumed them.
                        let mut cursor = 0usize;
                        let mut prepare = |w: &WeightRef, dev: &crate::gpu::DeviceWeight| {
                            let Some(p) = dev.downcast_ref::<super::dfloat11::Packed>() else {
                                return cw_of(w, dev);
                            };
                            if !p.matches(w, n_out, n_in) {
                                return None;
                            }
                            let dst = D | cursor as u64;
                            ops.push(COp::Unpack { launch: p.launch, dst });
                            cursor += p.original.next_multiple_of(256);
                            df_workspace = df_workspace.max(cursor);
                            df_sizes.insert(std::ptr::from_ref(p), (p.original, p.stored));
                            Some(CudaWeight {
                                data: dst,
                                ..CudaWeight::default()
                            })
                        };
                        let cw = &prepare(w, dev)?;
                        let second = match w2 {
                            Some((w2, d2)) => Some(prepare(w2, d2)?),
                            None => None,
                        };
                        // Prefill plans read bf16 matrices as the ggml BF16 format (the same
                        // rows of bf16 values), through its GEMM.
                        let as_gg = |w: &WeightRef, cw: &CudaWeight| -> Option<Option<(super::GgKernels, Wg)>> {
                            Some(match w {
                                WeightRef::Gguf(_) => {
                                    let (k, w) = Wg::of(cw)?;
                                    Some((k.for_plan(low_iq_i8), w))
                                }
                                WeightRef::Bf16(v) if pf && v.len() == n_out * n_in => Some((
                                    self.gg_kernels(crate::ggml::GgmlType::BF16)?,
                                    Wg {
                                        q: cw.data,
                                        rb: 2 * n_in as u64,
                                        f: 1.0,
                                        sr: 1,
                                        sc: 1,
                                        ncb: 1,
                                        ..Wg::default()
                                    },
                                )),
                                // Affine Q4 (the INT4 releases): its codes' GEMM, then its offsets'
                                // part (`COp::QaFix`, [`affine_pf_on`]).
                                WeightRef::Q4(m) if pf && fast_gemm && m.offsets.is_some() && affine_pf_on() => {
                                    match self.quant_wg_affine(w, cw, n_in) {
                                        Some((k, g, _)) => {
                                            quant.set(true);
                                            Some((k, g))
                                        }
                                        None => None,
                                    }
                                }
                                // Q8 and Q4 (not affine) through the fast GEMM only.
                                WeightRef::Q8(_) | WeightRef::Q4(_) if pf && fast_gemm => match self.quant_wg(w, cw, n_in) {
                                    Some(g) => {
                                        quant.set(true);
                                        Some(g)
                                    }
                                    None => None,
                                },
                                _ => None,
                            })
                        };
                        // (An affine Q4 matrix's offsets in a prefill plan.)
                        let affine = |w: &WeightRef, cw: &CudaWeight| {
                            if pf && fast_gemm && affine_pf_on() {
                                self.quant_wg_affine(w, cw, n_in).map(|a| a.2)
                            } else {
                                None
                            }
                        };
                        if let Some((k, wg)) = as_gg(w, cw)? {
                            gemm_in_max = gemm_in_max.max(n_in);
                            // The kernel reads x four floats at a time.
                            if !x.off.is_multiple_of(4) {
                                return None;
                            }
                            let aw = affine(w, cw);
                            let (qa_sum, qa_fix) = (self.func("dq4a_sums")?, self.func("dq4a_fix")?);
                            // (An NVFP4 MLP's quantized input on the matvecs: as exact integers.)
                            let f4 = |k: &super::GgKernels| {
                                !gemm_k(k)
                                    && q8
                                    && super::f4_on()
                                    && !k.df4_x.is_null()
                                    && k.mvf4.iter().all(|f| !f.is_null())
                                    && f4_src.contains(&byte(x).a)
                            };
                            let mut mv = |k: super::GgKernels, w: Wg, y: P, mode: u32, aff: Option<(u64, u32, u32)>| {
                                // A store after one of the same format over the same x (q / k
                                // / v): one launch for up to three (`Gmv3`), not across the head.
                                let (xp, n_out, n_in) = (byte(x), n_out as u32, n_in as u32);
                                if let Some((off, gpr, group)) = aff {
                                    qa_gpr = qa_gpr.max(gpr as usize);
                                    ops.push(COp::Gmv {
                                        k,
                                        w,
                                        w2: None,
                                        x: xp,
                                        y,
                                        n_out,
                                        n_in,
                                        mode,
                                    });
                                    ops.push(COp::QaFix {
                                        sum: qa_sum,
                                        fix: qa_fix,
                                        x: xp,
                                        y,
                                        off,
                                        n_out,
                                        gpr,
                                        group,
                                    });
                                    return;
                                }
                                if aff.is_none() && f4(&k) {
                                    f4_any = true;
                                    ops.push(COp::Gmv {
                                        k,
                                        w,
                                        w2: None,
                                        x: xp,
                                        y,
                                        n_out,
                                        n_in,
                                        mode: mode | MODE_F4,
                                    });
                                    return;
                                }
                                if !gemm_k(&k) && mode == 0 && !k.mvq3.is_null() && head_from != ops.len() {
                                    let same = |a: &P| a.a == xp.a && a.ts == xp.ts;
                                    match ops.last_mut() {
                                        Some(&mut COp::Gmv {
                                            k: k0,
                                            w: w0,
                                            w2: None,
                                            x: x0,
                                            y: y0,
                                            n_out: n0,
                                            n_in: i0,
                                            mode: 0,
                                        }) if same(&x0) && i0 == n_in && k0.mvq3 == k.mvq3 && y0.a != xp.a => {
                                            *ops.last_mut().unwrap() = COp::Gmv3 {
                                                k: k0,
                                                w: [w0, w, w],
                                                x: x0,
                                                y: [y0, y, P::default()],
                                                n: [n0, n_out, 0],
                                                n_in,
                                            };
                                            return;
                                        }
                                        Some(COp::Gmv3 {
                                            k: k0,
                                            w: ws,
                                            x: x0,
                                            y: ys,
                                            n,
                                            n_in: i0,
                                        }) if same(x0) && *i0 == n_in && k0.mvq3 == k.mvq3 && n[2] == 0 && ys[1].a != xp.a => {
                                            ws[2] = w;
                                            ys[2] = y;
                                            n[2] = n_out;
                                            return;
                                        }
                                        _ => {}
                                    }
                                }
                                ops.push(COp::Gmv {
                                    k,
                                    w,
                                    w2: None,
                                    x: xp,
                                    y,
                                    n_out,
                                    n_in,
                                    mode,
                                })
                            };
                            match (mode, w2) {
                                (LinMode::Store, None) => mv(k, wg, byte(y), 0, aw),
                                (LinMode::Add, None) => mv(k, wg, byte(y), 1, aw),
                                (LinMode::AddGated(gv), None) => {
                                    // The product into the pair scratch, then y += sigmoid(g) * it.
                                    let ts = if mt { n_out.next_multiple_of(64) } else { n_out };
                                    pair_floats = pair_floats.max(ts);
                                    let tmp = P { a: G, ts: (ts * 4) as u64 };
                                    mv(k, wg, tmp, 0, aw);
                                    ops.push(COp::Ew {
                                        f: self.func("dew")?,
                                        a: tmp,
                                        b: byte(gv),
                                        out: byte(y),
                                        n: n_out as u32,
                                        kind: 7,
                                        p: [0.0; 3],
                                    });
                                }
                                (LinMode::SiluPair | LinMode::GeluPair, Some((w2, _))) => {
                                    let cw2 = second?;
                                    let (k2, wg2) = as_gg(w2, &cw2)??;
                                    let aw2 = affine(w2, &cw2);
                                    // One format: one launch for both and the activation (a
                                    // prefill plan's int8 GEMM over the pair, `gemmqp_K`).
                                    if k.mvp == k2.mvp
                                        && aw.is_none()
                                        && aw2.is_none()
                                        && (!gemm_k(&k) || (gemm_i8 && super::gemm_pair() && k.i8() && planes == 1))
                                    {
                                        if gemm {
                                            gemm_in_max = gemm_in_max.max(n_in);
                                        }
                                        let f4 = f4(&k);
                                        f4_any |= f4;
                                        pair_out_max = pair_out_max.max(n_out);
                                        ops.push(COp::Gmv {
                                            k,
                                            w: wg,
                                            w2: Some(wg2),
                                            x: byte(x),
                                            y: byte(y),
                                            n_out: n_out as u32,
                                            n_in: n_in as u32,
                                            mode: (mode == LinMode::GeluPair) as u32 | if f4 { MODE_F4 } else { 0 },
                                        });
                                        continue;
                                    }
                                    let ts = if mt { n_out.next_multiple_of(64) } else { n_out };
                                    pair_floats = pair_floats.max(ts);
                                    let gate = P { a: G, ts: (ts * 4) as u64 };
                                    mv(k, wg, gate, 0, aw);
                                    mv(k2, wg2, byte(y), 0, aw2);
                                    ops.push(COp::Glu {
                                        f: self.func("dglu")?,
                                        g: gate,
                                        u: byte(y),
                                        out: byte(y),
                                        n: n_out as u32,
                                        gelu: (mode == LinMode::GeluPair) as u32,
                                    });
                                }
                                (LinMode::Relu2, None) => {
                                    // The product, then relu(y)^2 in place.
                                    mv(k, wg, byte(y), 0, aw);
                                    ops.push(COp::Ew {
                                        f: self.func("dew")?,
                                        a: byte(y),
                                        b: byte(y),
                                        out: byte(y),
                                        n: n_out as u32,
                                        kind: 9,
                                        p: [0.0; 3],
                                    });
                                }
                                _ => return None,
                            }
                            continue;
                        }
                        // Prefill plans have GEMMs for the GGUF formats, bf16 and (fast plans) Q8
                        // and Q4 only.
                        if pf {
                            return None;
                        }
                        let name = fmt(w)?;
                        let cw2 = match w2 {
                            Some((w2, _)) => {
                                if fmt(w2)? != name || !crate::gpu::decode::pairable(w, w2) {
                                    return None;
                                }
                                Some(Dw::of(&second?))
                            }
                            None => None,
                        };
                        let relu2 = mode == LinMode::Relu2;
                        let (mode, gate) = match mode {
                            LinMode::Store | LinMode::Relu2 => (0, P::default()),
                            LinMode::Add => (1, P::default()),
                            LinMode::SiluPair => (2, P::default()),
                            LinMode::GeluPair => (3, P::default()),
                            LinMode::AddGated(v) => (4, byte(v)),
                        };
                        if cw2.is_some() != (mode == 2 || mode == 3) {
                            return None;
                        }
                        // Affine Q4 on int8 rows of x, as the CPU's decode kernels take it.
                        if name == "q4a" && q8 && mode < 4 && q4a_i8_on() {
                            gemm_in_max = gemm_in_max.max(n_in);
                            q4a_np = q4a_planes(g);
                            // A store after one over the same x (q / k / v): one launch for up to
                            // three (`Mq4a3`), not across the head.
                            let (xp, yp, ni, no) = (byte(x), byte(y), n_in as u32, n_out as u32);
                            let same = |a: &P| a.a == xp.a && a.ts == xp.ts;
                            if mode == 0 && q4a3_on() && head_from != ops.len() {
                                match ops.last_mut() {
                                    Some(&mut COp::Mq4a {
                                        quant,
                                        np,
                                        w: w0,
                                        x: x0,
                                        y: y0,
                                        n_out: n0,
                                        n_in: i0,
                                        mode: 0,
                                        ..
                                    }) if same(&x0) && i0 == ni && y0.a != xp.a => {
                                        *ops.last_mut().unwrap() = COp::Mq4a3 {
                                            quant,
                                            f: [self.func("dmvq3_q4a")?, self.func("dmvq3t_q4a")?],
                                            np,
                                            w: [w0, Dw::of(cw), Dw::default()],
                                            x: x0,
                                            y: [y0, yp, P::default()],
                                            n: [n0, no, 0],
                                            n_in: ni,
                                        };
                                        continue;
                                    }
                                    Some(COp::Mq4a3 {
                                        w: ws,
                                        x: x0,
                                        y: ys,
                                        n,
                                        n_in: i0,
                                        ..
                                    }) if same(x0) && *i0 == ni && n[2] == 0 && ys[1].a != xp.a => {
                                        ws[2] = Dw::of(cw);
                                        ys[2] = yp;
                                        n[2] = no;
                                        continue;
                                    }
                                    _ => {}
                                }
                            }
                            ops.push(COp::Mq4a {
                                np: q4a_np as u32,
                                quant: self.func("dq8a_x")?,
                                f: [
                                    self.func("dmvq_q4a")?,
                                    self.func("dmvqp_q4a")?,
                                    self.func("dmvqt_q4a")?,
                                    self.func("dmvqpt_q4a")?,
                                ],
                                w: Dw::of(cw),
                                w2: cw2.unwrap_or_default(),
                                x: byte(x),
                                y: byte(y),
                                n_out: n_out as u32,
                                n_in: n_in as u32,
                                mode,
                            });
                            continue;
                        }
                        let (f, row) = self.mv_single(name, n_out, n_in, mode)?;
                        ops.push(COp::Mv {
                            f,
                            row,
                            fk: if mt {
                                Some(self.mv_multi(name, cw2.is_some(), n_in)?)
                            } else {
                                None
                            },
                            ft: std::ptr::null_mut(),
                            w: Dw::of(cw),
                            w2: cw2.unwrap_or_default(),
                            x: byte(x),
                            y: byte(y),
                            n_out: n_out as u32,
                            n_in: n_in as u32,
                            mode,
                            gate,
                        });
                        if relu2 {
                            // relu(y)^2 in place.
                            ops.push(COp::Ew {
                                f: self.func("dew")?,
                                a: byte(y),
                                b: byte(y),
                                out: byte(y),
                                n: n_out as u32,
                                kind: 9,
                                p: [0.0; 3],
                            });
                        }
                    }
                    Op::QkRope {
                        qkv,
                        q_out,
                        kv,
                        nh,
                        nkv,
                        hd,
                        half_rot,
                        q_stride,
                        k_off,
                        v_off,
                        interleaved,
                        q_norm,
                        k_norm,
                        eps,
                        rope,
                        v_norm,
                        v_from_k,
                    } => {
                        if hd > 512 || !hd.is_multiple_of(32) || 2 * half_rot > hd || g.rope_halves.get(rope) != Some(&half_rot) {
                            return None;
                        }
                        if nkv > 0 && g.kv.get(kv) != Some(&(nkv, hd)) {
                            return None;
                        }
                        let (kout, vout) = kvout_at.get(kv).copied().unwrap_or_default();
                        ops.push(COp::QkRope {
                            f: self.func("dqk_rope")?,
                            qkv: byte(qkv),
                            qo: byte(q_out),
                            kv,
                            kout,
                            vout,
                            qn: q_norm.map_or(P::default(), &mut cst),
                            kn: k_norm.map_or(P::default(), &mut cst),
                            cs: cs_table(rope),
                            p: QkP {
                                nh: nh as u32,
                                nkv: nkv as u32,
                                hd: hd as u32,
                                half_rot: half_rot as u32,
                                q_stride: q_stride as u32,
                                k_off: k_off as u32,
                                v_off: v_off as u32,
                                interleaved: interleaved as u32,
                                has_qn: q_norm.is_some() as u32,
                                has_kn: k_norm.is_some() as u32,
                                v_norm: v_norm as u32,
                                v_from_k: v_from_k as u32,
                                eps,
                                ring: if nkv > 0 { ring[kv] as u32 } else { 0 },
                                kvh: if nkv == 0 {
                                    0
                                } else {
                                    match kv_half[kv] {
                                        KvFmt::F16 => 1,
                                        KvFmt::Q8 => 2,
                                        _ => 0,
                                    }
                                },
                                _p: 0,
                            },
                        });
                    }
                    Op::AddNorm {
                        y,
                        x,
                        ref wy,
                        scale,
                        next,
                        n,
                        eps,
                    } => {
                        if wy.len() != n || next.is_some_and(|(_, w)| w.len() != n) {
                            return None;
                        }
                        ops.push(COp::AddNorm {
                            f: self.func("dadd_norm")?,
                            y: byte(y),
                            x: byte(x),
                            out: next.map_or(byte(x), |(o, _)| byte(o)),
                            wy: cst(wy),
                            wn: next.map_or(P::default(), |(_, w)| cst(w)),
                            n: n as u32,
                            eps,
                            scale,
                            has_next: next.is_some() as u32,
                            threads: n.next_multiple_of(32).min(1024) as u32,
                        });
                    }
                    Op::Ew { kind, a, b, out, n } => {
                        let (k, p) = match kind {
                            Ew::Scale(s) => (0, [s, 0.0, 0.0]),
                            Ew::Softcap(c) => (1, [c, 0.0, 0.0]),
                            Ew::Combine { sa, sb, s } => (2, [sa, sb, s]),
                            Ew::SiluScale(s) => (3, [s, 0.0, 0.0]),
                            Ew::Nvfp4Act { gs } => (8, [gs, 0.0, 0.0]),
                        };
                        if k == 2 && b.is_none() {
                            return None;
                        }
                        // (Blocks of 16 read whole: not in place.)
                        if k == 8 && (!n.is_multiple_of(16) || a.buf == out.buf) {
                            return None;
                        }
                        ops.push(COp::Ew {
                            f: self.func("dew")?,
                            a: byte(a),
                            b: byte(b.unwrap_or(a)),
                            out: byte(out),
                            n: n as u32,
                            kind: k,
                            p,
                        });
                        if k == 8 {
                            f4_src.push(byte(out).a);
                        }
                    }
                    Op::LoraDown { ref a, x, u, r, n_in } => ops.push(COp::LoraDown {
                        f: self.func("dlora_down")?,
                        tile: lora_tile("dlora_down8", r, n_in)?,
                        a: cst(a),
                        x: byte(x),
                        u: byte(u),
                        n_in: n_in as u32,
                        r: r as u32,
                        nch: crate::gpu::decode::lora_chunks(n_in) as u32,
                    }),
                    Op::LoraUp {
                        ref bt,
                        ref scale,
                        u,
                        y,
                        gate,
                        r,
                        n_in,
                        n_out,
                    } => {
                        let sc: Vec<f32> = scale.iter().map(|&i| f32::from_bits(i)).collect();
                        ops.push(COp::LoraUp {
                            f: self.func("dlora_up")?,
                            tile: lora_tile("dlora_up8", r, n_out)?,
                            bt: cst(bt),
                            sc: cst(&sc),
                            str: str_p,
                            u: byte(u),
                            y: byte(y),
                            gate: gate.map_or(P::default(), byte),
                            r: r as u32,
                            nch: crate::gpu::decode::lora_chunks(n_in) as u32,
                            n_out: n_out as u32,
                        });
                    }
                    Op::Glu { g: gv, u, out, n, gelu } => ops.push(COp::Glu {
                        f: self.func("dglu")?,
                        g: byte(gv),
                        u: byte(u),
                        out: byte(out),
                        n: n as u32,
                        gelu: gelu as u32,
                    }),
                    Op::Attend {
                        q,
                        out,
                        kv,
                        nh,
                        nkv,
                        hd,
                        scale,
                        window,
                        gate,
                        block,
                    } => {
                        let d = hd / 32;
                        if (block.is_some() && !mt)
                            || !hd.is_multiple_of(32)
                            || !matches!(d, 2 | 4 | 8 | 16)
                            || nkv == 0
                            || !nh.is_multiple_of(nkv)
                        {
                            return None;
                        }
                        if g.kv.get(kv) != Some(&(nkv, hd)) {
                            return None;
                        }
                        // A GQA group of 16 heads of 128 on half rows: `dattng_4`'s family.
                        let gqa = gqa_attn(nh / nkv, hd, kv_half[kv]);
                        let grp = if gqa { 16 } else { attn_grp(nh / nkv, d) };
                        let (window, block) = match block {
                            Some((causal, w, own)) => (w, 1 | (causal as u32) << 1 | (own as u32) << 3),
                            None => (window.unwrap_or(0), 0),
                        };
                        // A draft block can see keys of the step in addition to its window.
                        let splits = attn_splits(if block == 0 { window } else { 0 }, gqa);
                        // Preserve the prefill plan's room for QSA masks (launch_pf).
                        let parts = if pf { ATTN_SPLIT * PF_ATTN } else { splits * tokens };
                        part_floats = part_floats.max(nh * parts * (hd + 2));
                        // (`dattnh_*` and the others' `h` variants: over half rows; `q`: q8 rows.)
                        let h = match kv_half[kv] {
                            KvFmt::F16 => "h",
                            KvFmt::Q8 => "q",
                            _ => "",
                        };
                        let name = |v: &str| {
                            if gqa {
                                format!("dattn{v}g_4")
                            } else {
                                format!("dattn{v}{h}_{d}_{grp}")
                            }
                        };
                        ops.push(COp::Attn {
                            f: self.graph_func(hd, kv_half[kv], &name(""))?,
                            ft: if mt {
                                self.graph_func(hd, kv_half[kv], &name("t"))?
                            } else {
                                std::ptr::null_mut()
                            },
                            fr: if mt && !pf {
                                self.graph_func(hd, kv_half[kv], &name("r"))?
                            } else {
                                std::ptr::null_mut()
                            },
                            fa: if (fast_attn || split_attn) && (matches!(hd, 64 | 128 | 256) || (hd == 512 && fattn_512())) {
                                let f = self.graph_func(hd, kv_half[kv], &format!("{fa_name}{h}_{hd}"))?;
                                // (Head dimension 512: its tiles are dynamic shared memory.)
                                let shm = crate::cuda::dfattn_shmem(hd) as std::ffi::c_int;
                                (shm == 0 || unsafe { self.cu.cuFuncSetAttribute(f, 8, shm) } == 0).then_some(f)?
                            } else {
                                std::ptr::null_mut()
                            },
                            fa2_from: fattn2_from(hd),
                            fa2: if fast_attn && matches!(hd, 64 | 128) {
                                let f = self.graph_func(hd, kv_half[kv], &format!("dfattn2{h}_{hd}"))?;
                                // Its tiles take more than the 48 KB of shared memory a block
                                // gets by default.
                                let shm = crate::cuda::dfattn2_shmem(hd) as std::ffi::c_int;
                                (unsafe { self.cu.cuFuncSetAttribute(f, 8, shm) } == 0).then_some(f)?
                            } else {
                                std::ptr::null_mut()
                            },
                            fs: std::ptr::null_mut(),
                            mask: std::ptr::null_mut(),
                            combine: self.func("dattn_combine")?,
                            q: byte(q),
                            out: byte(out),
                            kv,
                            gate: gate.map_or(P::default(), |(v, _)| byte(v)),
                            p: AttnP {
                                nh: nh as u32,
                                nkv: nkv as u32,
                                window: window as u32,
                                has_gate: gate.is_some() as u32,
                                g_stride: gate.map_or(0, |(_, s)| s as u32),
                                block,
                                scale,
                                _q: 0,
                                ring: ring[kv] as u32,
                                tile: gqa as u32,
                                splits: splits as u32,
                            },
                            grp: grp as u32,
                            hd: hd as u32,
                            idx: P::default(),
                        });
                    }
                    Op::AttendSel {
                        q,
                        out,
                        kv,
                        nh,
                        nkv,
                        hd,
                        scale,
                        gate,
                        sel,
                        ratio,
                        top,
                    } => {
                        let d = hd / 32;
                        if !hd.is_multiple_of(32)
                            || !matches!(d, 2 | 4 | 8 | 16)
                            || nkv == 0
                            || !nh.is_multiple_of(nkv)
                            || ratio == 0
                            || top == 0
                            || g.kv.get(kv) != Some(&(nkv, hd))
                        {
                            return None;
                        }
                        // QSA keeps up to top complete blocks and the trailing
                        // positions in an incomplete block. A prefill plan also
                        // uses this room for the tensor-core path's selection mask.
                        let keys = top.saturating_mul(ratio).saturating_add(ratio - 1);
                        let splits = attn_splits(keys, false);
                        let parts = if pf { ATTN_SPLIT * PF_ATTN } else { splits * tokens };
                        part_floats = part_floats.max(nh * parts * (hd + 2));
                        let rep = nh / nkv;
                        let grp = [8, 4, 2, 1]
                            .into_iter()
                            .find(|&g| rep.is_multiple_of(g) && g * d <= 16)
                            .unwrap_or(1);
                        // The tensor-core kernels: blocks of a power of two of positions, at
                        // most a key tile and at least 1/32 of it ([`qsa_fa_on`]).
                        let kt = if split_attn {
                            fax_kt(hd)
                        } else if hd == 256 {
                            32
                        } else {
                            64
                        };
                        let sel_fast = (fast_attn || split_attn)
                            && qsa_fa_on()
                            && matches!(hd, 64 | 128 | 256)
                            && ratio.is_power_of_two()
                            && ratio <= kt
                            && kt / ratio <= 32;
                        ops.push(COp::Attn {
                            f: self.graph_func(hd, kv_half[kv], &format!("dattns_{d}_{grp}"))?,
                            ft: if mt {
                                self.graph_func(hd, kv_half[kv], &format!("dattnst_{d}_{grp}"))?
                            } else {
                                std::ptr::null_mut()
                            },
                            fr: if mt && !pf {
                                self.graph_func(hd, kv_half[kv], &format!("dattnsr_{d}_{grp}"))?
                            } else {
                                std::ptr::null_mut()
                            },
                            fa: if sel_fast {
                                self.graph_func(hd, kv_half[kv], &format!("{fa_name}_{hd}"))?
                            } else {
                                std::ptr::null_mut()
                            },
                            fa2: std::ptr::null_mut(),
                            fa2_from: usize::MAX,
                            fs: if sel_fast {
                                self.graph_func(hd, kv_half[kv], &format!("{fa_name}s_{hd}"))?
                            } else {
                                std::ptr::null_mut()
                            },
                            mask: if sel_fast {
                                self.func("dqsa_mask_t")?
                            } else {
                                std::ptr::null_mut()
                            },
                            combine: self.func("dattn_combine")?,
                            q: byte(q),
                            out: byte(out),
                            kv,
                            gate: gate.map_or(P::default(), |(v, _)| byte(v)),
                            p: AttnP {
                                nh: nh as u32,
                                nkv: nkv as u32,
                                window: ratio as u32,
                                has_gate: gate.is_some() as u32,
                                g_stride: gate.map_or(0, |(_, s)| s as u32),
                                block: 4,
                                scale,
                                _q: top as u32,
                                ring: 0,
                                tile: 0,
                                splits: splits as u32,
                            },
                            grp: grp as u32,
                            hd: hd as u32,
                            idx: byte(sel),
                        });
                    }
                    Op::QsaKey {
                        k,
                        kv,
                        d,
                        ratio,
                        norm,
                        eps,
                        half_rot,
                        rope,
                    } => {
                        if d > 1024
                            || !d.is_multiple_of(32)
                            || norm.len() != d
                            || ratio == 0
                            || 2 * half_rot > d
                            || g.rope_halves.get(rope) != Some(&half_rot)
                            || g.kv.get(kv) != Some(&(1, d))
                        {
                            return None;
                        }
                        let (kout, vout) = kvout_at.get(kv).copied()?;
                        ops.push(COp::QsaKey {
                            f: self.func("dqsa_key")?,
                            k: byte(k),
                            kv,
                            kout,
                            vout,
                            w: cst(norm),
                            cs: cs_table(rope),
                            p: QkeyP {
                                d: d as u32,
                                r: ratio as u32,
                                half_rot: half_rot as u32,
                                _p: 0,
                                eps,
                                inv_r: 1.0 / ratio as f32,
                                _q: [0; 2],
                            },
                        });
                    }
                    Op::QsaSelect {
                        q,
                        kv,
                        nh,
                        d,
                        ratio,
                        top,
                        norm,
                        eps,
                        scale,
                        half_rot,
                        rope,
                        scores,
                        cap,
                        sel,
                    } => {
                        if nh == 0
                            || nh > 32
                            || nh * d > 1024
                            || !d.is_multiple_of(8)
                            || norm.len() != d
                            || ratio == 0
                            || top == 0
                            || 2 * half_rot > d
                            || g.rope_halves.get(rope) != Some(&half_rot)
                            || g.kv.get(kv) != Some(&(1, d))
                        {
                            return None;
                        }
                        let four = self.sm == (12, 1) && self.integrated && nh == 4 && d == 128;
                        ops.push(COp::QsaSel {
                            score: self.func(if four { "dqsa_score4" } else { "dqsa_score" })?,
                            score_t: self.func(if four { "dqsa_score4_t" } else { "dqsa_score_t" })?,
                            score_r: self.func(if four { "dqsa_score4_r" } else { "dqsa_score_r" })?,
                            topk: self.func("dqsa_topk")?,
                            q: byte(q),
                            kv,
                            w: cst(norm),
                            cs: cs_table(rope),
                            scores: byte(scores),
                            sel: byte(sel),
                            p: QselP {
                                nh: nh as u32,
                                d: d as u32,
                                half_rot: half_rot as u32,
                                r: ratio as u32,
                                top: top as u32,
                                eps,
                                scale,
                                _p: 0,
                            },
                            blocks: cap.div_ceil(256).max(1) as u32,
                        });
                    }
                    Op::PleGate { k, q, v, out, n, hc } => ops.push(COp::PleGate {
                        f: self.func("dple_gate")?,
                        k: byte(k),
                        q: byte(q),
                        v: byte(v),
                        out: byte(out),
                        n: n as u32,
                        hc: hc as u32,
                    }),
                    Op::LoopBlend {
                        a,
                        u,
                        v,
                        out,
                        coef,
                        n,
                        hc,
                        eps,
                    } => {
                        if coef.len() != if u.is_some() { 3 } else { 2 } * hc * n {
                            return None;
                        }
                        ops.push(COp::LoopBlend {
                            f: self.func("dloop_blend")?,
                            a: byte(a),
                            u: byte(u.unwrap_or(a)),
                            v: byte(v),
                            out: byte(out),
                            coef: cst(coef),
                            n: n as u32,
                            hc: hc as u32,
                            has_u: u.is_some() as u32,
                            eps,
                        })
                    }
                    Op::BlockConv {
                        x,
                        k,
                        out,
                        base,
                        n,
                        taps,
                        group,
                    } => {
                        if taps == 0 || group == 0 || !n.is_multiple_of(group) || base.len() != taps * n || x.buf == out.buf {
                            return None;
                        }
                        ops.push(COp::BlockConv {
                            f: self.func("dblock_conv")?,
                            x: byte(x),
                            k: byte(k),
                            base: cst(base),
                            out: byte(out),
                            n: n as u32,
                            taps: taps as u32,
                            group: group as u32,
                        })
                    }
                    Op::HcPre { gate, xn, out, n, hc } => ops.push(COp::Ew {
                        f: self.func("dew")?,
                        a: byte(gate),
                        b: byte(xn),
                        out: byte(out),
                        n: n as u32,
                        kind: 4,
                        p: [hc as f32, 1.0 / hc as f32, 0.0],
                    }),
                    Op::HcPost { x, y, inj, n, hc } => ops.push(COp::Ew {
                        f: self.func("dew")?,
                        a: byte(y),
                        b: byte(inj),
                        out: byte(x),
                        n: (hc * n) as u32,
                        kind: 5,
                        p: [n as f32, 1.0 / hc as f32, 0.0],
                    }),
                    Op::GdnConv {
                        x,
                        out,
                        state,
                        w,
                        dim,
                        kc,
                        bias,
                    } if bias.is_none_or(|b| b.len() == dim) => {
                        // Prefill plans: every token at once (no history in registers: any kernel
                        // size, Qwen4-Exp's n-gram conv of 10), or in turn with kc <= 9.
                        let par = pf && x.buf != out.buf && std::env::var("OXINFER_CUDA_GDN_CONV").map_or(true, |v| v != "0");
                        if kc < 2 || w.len() != dim * kc || g.states.get(state) != Some(&((kc - 1) * dim)) || (pf && !par && kc > 9) {
                            return None;
                        }
                        ops.push(COp::GdnConv {
                            f: self.func("dgdn_conv")?,
                            x: byte(x),
                            out: byte(out),
                            state,
                            w: cst(w),
                            dim: dim as u32,
                            kc: kc as u32,
                            save: if mt && !pf { save(dim) } else { P::default() },
                            par,
                            bias: bias.map_or(P::default(), &mut cst),
                        });
                    }
                    Op::Mamba2(ref m) => {
                        // (A multi-token decode plan runs it for the rows of several
                        // conversations, a launch each; it keeps no inputs for a rewind inside
                        // a step, `replay_at`: no model with Mamba-2 verifies drafts.)
                        let ok = m.ns.is_multiple_of(32)
                            && m.ns <= 256
                            && m.ng > 0
                            && m.nh.is_multiple_of(m.ng)
                            && g.states.get(m.state) == Some(&(m.nh * m.hd * m.ns))
                            && [m.a, m.d, m.dt_bias].iter().all(|v| v.len() == m.nh);
                        if !ok {
                            return None;
                        }
                        let mut v = m.a.to_vec();
                        v.extend_from_slice(m.d);
                        v.extend_from_slice(m.dt_bias);
                        ops.push(COp::Mamba2 {
                            f: self.func("dmamba2_t")?,
                            xbc: byte(m.xbc),
                            z: byte(m.z),
                            dt: byte(m.dt),
                            out: byte(m.out),
                            state: m.state,
                            cst: cst(&v),
                            p: Mamba2P {
                                nh: m.nh as u32,
                                hd: m.hd as u32,
                                ng: m.ng as u32,
                                ns: m.ns as u32,
                                dt_min: m.dt_min,
                                dt_max: m.dt_max,
                            },
                        });
                    }
                    Op::GdnRule(ref r) => {
                        let ok = r.hdk.is_multiple_of(32)
                            && r.hdk <= 256
                            && r.hdv.is_multiple_of(32)
                            && r.hdk / 32 * r.hdv <= 1024
                            && r.nk > 0
                            && r.nv.is_multiple_of(r.nk)
                            && g.states.get(r.state) == Some(&(r.nv * r.hdk * r.hdv))
                            && r.norm_w.len() == r.hdv;
                        if !ok {
                            return None;
                        }
                        let mut v = r.decay_coef.to_vec();
                        v.extend_from_slice(r.dt_bias);
                        v.extend_from_slice(r.norm_w);
                        let key_dim = r.nk * r.hdk;
                        let lens = [2 * key_dim + r.nv * r.hdv, r.nv * r.hdv, r.nv, r.nv];
                        let block = gdn_block(r).then(|| gdn_block_kernel(self, r.hdk, r.hdv));
                        ops.push(COp::GdnRule {
                            f: self.func("dgdn_rule")?,
                            c: byte(r.c),
                            z: byte(r.z),
                            b: byte(r.b),
                            a: byte(r.a),
                            out: byte(r.out),
                            state: r.state,
                            cst: cst(&v),
                            p: GdnP {
                                nk: r.nk as u32,
                                nv: r.nv as u32,
                                key_dim: key_dim as u32,
                                flags: r.tiled as u32 | (r.sigmoid_gate as u32) << 1,
                                eps: r.eps,
                                qscale: (r.hdk as f32).powf(-0.5),
                                hdk: r.hdk as u32,
                                hdv: r.hdv as u32,
                            },
                            threads: (r.hdk / 32 * r.hdv) as u32,
                            save: if mt && !pf { lens.map(&mut save) } else { [P::default(); 4] },
                            lens: lens.map(|n| n as u32),
                            seq: if pf
                                && matches!(r.hdk, 32 | 64 | 128)
                                && (fast_gemm || r.hdv <= 256)
                                && r.nv <= 1024
                                && [r.c, r.z, r.b, r.a].iter().all(|v| v.buf != r.out.buf)
                                && gdn_split != "0"
                            {
                                gdn_floats = gdn_floats.max(2 * key_dim + 2 * r.nv);
                                if let Some((name, _)) = block {
                                    self.func(name)?
                                } else {
                                    let name = if fast_gemm && gdn_split != "exact" {
                                        "dgdn_seqw"
                                    } else {
                                        "dgdn_seq"
                                    };
                                    self.func(&format!("{name}_{}", r.hdk))?
                                }
                            } else {
                                std::ptr::null_mut()
                            },
                            seq_warp: fast_gemm && gdn_split != "exact" && block.is_none(),
                            seq_blocks: block.map_or(0, |(_, n)| n),
                            chunk: if let Some(jw) = gdn_chunk(r) {
                                gdn_floats = gdn_floats.max(gdn_chunk_floats(key_dim, r.nv, r.hdk));
                                let b = self.func(&format!("dgdn_cb_{}_{jw}", r.hdk))?;
                                // CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
                                if unsafe { self.cu.cuFuncSetAttribute(b, 8, gdn_cb_shmem(r.hdk as u32, jw) as std::ffi::c_int) } != 0 {
                                    return None;
                                }
                                [self.func(&format!("dgdn_ca_{}", r.hdk))?, b]
                            } else {
                                [std::ptr::null_mut(); 2]
                            },
                            chunk_jw: gdn_chunk(r).unwrap_or(0),
                        });
                    }
                    Op::Route {
                        x,
                        router,
                        gate,
                        n_exp,
                        h,
                        k,
                        logits,
                        sel,
                        expert_scale,
                        sigmoid,
                        renorm,
                    } => {
                        if router.len() != n_exp * h
                            || gate.is_some_and(|g| g.len() != h)
                            || expert_scale.is_some_and(|s| s.len() != n_exp)
                            || sigmoid.is_some_and(|(b, _)| b.len() != n_exp || expert_scale.is_some())
                            || (!renorm && (sigmoid.is_some() || expert_scale.is_some()))
                            || n_exp > 1024
                            || k == 0
                            || k > 64
                            || k > n_exp
                            || !h.is_multiple_of(8)
                        {
                            return None;
                        }
                        let mut w = router.to_vec();
                        w.extend_from_slice(gate.unwrap_or(&[]));
                        let rows = n_exp + gate.is_some() as usize;
                        let (f, row) = self.mv_single("f32", rows, h, 0)?;
                        ops.push(COp::Mv {
                            f,
                            row,
                            fk: None,
                            ft: if mt { self.func("dmv_f32_t")? } else { std::ptr::null_mut() },
                            w: Dw {
                                q: cst(&w).a,
                                ..Dw::default()
                            },
                            w2: Dw::default(),
                            x: byte(x),
                            y: byte(logits),
                            n_out: rows as u32,
                            n_in: h as u32,
                            mode: 0,
                            gate: P::default(),
                        });
                        ops.push(COp::Topk {
                            f: self.func("dtopk")?,
                            logits: byte(logits),
                            sel: byte(sel),
                            n: n_exp as u32,
                            k: k as u32,
                            scale: match (sigmoid, expert_scale) {
                                // The selection bias, then the factor.
                                (Some((b, sc)), _) => cst(&[b, &[sc][..]].concat()),
                                (None, s) => s.map_or(P::default(), &mut cst),
                            },
                            // (Plus 4: the softmax over all the logits.)
                            mode: if sigmoid.is_some() { 2 } else { expert_scale.is_some() as u32 } | (!renorm as u32) << 2,
                        });
                    }
                    Op::Experts(ref ex) => {
                        // (At most 32 slots: `mvxs_K`'s `MVXS_SLOTS`.)
                        // (Squared-ReLU experts, Nemotron-H's: the gate matrix in both slots of
                        // the pair kernels, activation 3, which takes the gate product alone.)
                        if ex.k > 32
                            || (ex.relu2 && (ex.up.is_some() || ex.gelu || ex.lora.is_some()))
                            || ex.edits.is_some()
                            || !ex.h.is_multiple_of(32)
                            || !ex.inter.is_multiple_of(32)
                            || ex.gate.is_empty()
                        {
                            return None;
                        }
                        let n = ex.gate.len();
                        if ex.down.len() != n || ex.up.as_ref().is_some_and(|u| u.len() != n) {
                            return None;
                        }
                        let lora = match &ex.lora {
                            Some(l) => {
                                let mut stack = |st: &Option<crate::gpu::decode::LoraStack>| {
                                    st.as_ref().map(|st| {
                                        let sc: Vec<f32> = st.scale.iter().map(|&i| f32::from_bits(i)).collect();
                                        (cst(&st.a), cst(&st.bt), cst(&sc), st.r as u32)
                                    })
                                };
                                let (gate_up, dn) = (stack(&l.gate_up), stack(&l.down));
                                Some(Box::new(CxLora {
                                    down: self.func("dxlora_down")?,
                                    act: self.func("dxlora_act")?,
                                    up: self.func("dxlora_up")?,
                                    gate_up,
                                    dn,
                                    str: str_p,
                                    raw: byte(l.raw),
                                    u: byte(l.u),
                                }))
                            }
                            None => None,
                        };
                        // Prefill plans: bf16 experts as the ggml BF16 format (the same rows of
                        // bf16 values), on the GGUF experts' kernels and their GEMMs grouped by
                        // expert.
                        let all_bf16 = |ws: &[WeightRef]| ws.iter().all(|w| matches!(w, WeightRef::Bf16(_)));
                        if pf
                            && fast_gemm
                            && lora.is_none()
                            && n <= 1024
                            && all_bf16(&ex.gate)
                            && all_bf16(&ex.down)
                            && ex.up.as_deref().is_none_or(all_bf16)
                            && let Some(kb) = self.gg_kernels(crate::ggml::GgmlType::BF16)
                            && !kb.gemmhx.is_null()
                            && !kb.mvx.is_null()
                            && !kb.mvxs.is_null()
                        {
                            let mut groups: Vec<&[WeightRef]> = vec![&ex.gate, &ex.down];
                            if let Some(u) = &ex.up {
                                groups.push(u);
                            }
                            let carded = match card.borrow().as_ref() {
                                Some(c) => Some(c.weights(self, &groups)?),
                                None => None,
                            };
                            let all = match (carded, parts_of(i)) {
                                (Some(all), _) => all,
                                (None, Some(u)) => {
                                    part_ops.push(ops.len());
                                    self.part_weights(g.gate.as_deref()?, u, &groups)?
                                }
                                (None, None) => {
                                    let (all, r) = self.upload_all(&groups)?;
                                    cached.push(r);
                                    all
                                }
                            };
                            let mut tab = |ws: &[CudaWeight], n_in: usize| -> Option<u64> {
                                let t: Vec<Wg> = ws
                                    .iter()
                                    .map(|cw| Wg {
                                        q: cw.data,
                                        rb: 2 * n_in as u64,
                                        f: 1.0,
                                        sr: 1,
                                        sc: 1,
                                        ncb: 1,
                                        ..Wg::default()
                                    })
                                    .collect();
                                let p = self.upload_bytes(t.as_ptr() as *const u8, std::mem::size_of_val(&t[..]))?;
                                owned.push(p);
                                Some(p)
                            };
                            let tab_g = tab(&all[0], ex.h)?;
                            let tab_d = tab(&all[1], ex.inter)?;
                            let tab_u = match all.get(2) {
                                Some(u) => tab(u, ex.h)?,
                                None => tab_g,
                            };
                            moe_need = (
                                moe_need.0.max(ex.k),
                                moe_need.1.max(ex.inter),
                                moe_need.2.max(ex.h),
                                moe_need.3.max(n),
                            );
                            ops.push(COp::GExperts {
                                pair: kb.mvx,
                                sum: kb.mvxs,
                                tab_g,
                                tab_u,
                                tab_d,
                                x: byte(ex.x),
                                act: byte(ex.act),
                                y: byte(ex.y),
                                sel: byte(ex.sel),
                                h: ex.h as u32,
                                inter: ex.inter as u32,
                                k: ex.k as u32,
                                r2off: if ex.up.is_some() || ex.relu2 { 0 } else { ex.inter as u32 },
                                gelu: if ex.relu2 { 3 } else { ex.gelu as u32 },
                                add: ex.add as u32,
                                gpair: if ex.k <= 16 { kb.mvxg } else { std::ptr::null_mut() },
                                qpair: std::ptr::null_mut(),
                                qpair_t: std::ptr::null_mut(),
                                qsum: std::ptr::null_mut(),
                                qsum_t: std::ptr::null_mut(),
                                dq8: std::ptr::null_mut(),
                                lora: None,
                                gx: (kb.gemmhx, kb.gemmhx),
                                gx2: if self.integrated && self.sm == (12, 1) && (ex.h, ex.inter) == (2048, 512) {
                                    kb.gemmhx2
                                } else {
                                    std::ptr::null_mut()
                                },
                                gq: (std::ptr::null_mut(), std::ptr::null_mut()),
                                gq4: Default::default(),
                                gi: (std::ptr::null_mut(), std::ptr::null_mut()),
                                dq8t: std::ptr::null_mut(),
                                dq8p: std::ptr::null_mut(),
                                n_exp: n as u32,
                            });
                            continue;
                        }
                        // Prefill plans: `--quant q8` / `q4` experts (not affine Q4) through
                        // `K_OQ8` / `K_OQ4` ([`super::CudaBackend::quant_wg`]), as the dense
                        // matrices of such a plan go, on the same kernels and GEMMs grouped by
                        // expert. (Until December 20 a plan with such experts was declined
                        // and the prompt was the host's pass; a plan with planes still is:
                        // the f16 GEMMs are one plane's rounding.)
                        let own = |ws: &[WeightRef]| {
                            ws.iter().all(|w| matches!(w, WeightRef::Q8(_)))
                                || ws.iter().all(|w| matches!(w, WeightRef::Q4(m) if m.offsets.is_none()))
                        };
                        if pf
                            && fast_gemm
                            && lora.is_none()
                            && n <= 1024
                            && planes == 1
                            && own_experts_on()
                            && own(&ex.gate)
                            && own(&ex.down)
                            && ex
                                .up
                                .as_deref()
                                .is_none_or(|u| own(u) && std::mem::discriminant(&u[0]) == std::mem::discriminant(&ex.gate[0]))
                        {
                            let mut groups: Vec<&[WeightRef]> = vec![&ex.gate, &ex.down];
                            if let Some(u) = &ex.up {
                                groups.push(u);
                            }
                            let carded = match card.borrow().as_ref() {
                                Some(c) => Some(c.weights(self, &groups)?),
                                None => None,
                            };
                            let all = match (carded, parts_of(i)) {
                                (Some(all), _) => all,
                                (None, Some(u)) => {
                                    part_ops.push(ops.len());
                                    self.part_weights(g.gate.as_deref()?, u, &groups)?
                                }
                                (None, None) => {
                                    let (all, r) = self.upload_all(&groups)?;
                                    cached.push(r);
                                    all
                                }
                            };
                            let mut tab = |ws: &[WeightRef], cws: &[CudaWeight], n_in: usize| -> Option<(super::GgKernels, u64)> {
                                let both: Vec<(super::GgKernels, Wg)> = ws
                                    .iter()
                                    .zip(cws)
                                    .map(|(w, cw)| self.quant_wg(w, cw, n_in))
                                    .collect::<Option<_>>()?;
                                let t: Vec<Wg> = both.iter().map(|b| b.1).collect();
                                let p = self.upload_bytes(t.as_ptr() as *const u8, std::mem::size_of_val(&t[..]))?;
                                owned.push(p);
                                Some((both[0].0, p))
                            };
                            let (kgk, tab_g) = tab(&ex.gate, &all[0], ex.h)?;
                            let (kdk, tab_d) = tab(&ex.down, &all[1], ex.inter)?;
                            let tab_u = match (&ex.up, all.get(2)) {
                                (Some(u), Some(cu)) => tab(u, cu, ex.h)?.1,
                                _ => tab_g,
                            };
                            if kgk.mvx.is_null() || kdk.mvxs.is_null() || kgk.gemmhx.is_null() || kdk.gemmhx.is_null() {
                                return None;
                            }
                            moe_need = (
                                moe_need.0.max(ex.k),
                                moe_need.1.max(ex.inter),
                                moe_need.2.max(ex.h),
                                moe_need.3.max(n),
                            );
                            ops.push(COp::GExperts {
                                pair: kgk.mvx,
                                sum: kdk.mvxs,
                                tab_g,
                                tab_u,
                                tab_d,
                                x: byte(ex.x),
                                act: byte(ex.act),
                                y: byte(ex.y),
                                sel: byte(ex.sel),
                                h: ex.h as u32,
                                inter: ex.inter as u32,
                                k: ex.k as u32,
                                r2off: if ex.up.is_some() || ex.relu2 { 0 } else { ex.inter as u32 },
                                gelu: if ex.relu2 { 3 } else { ex.gelu as u32 },
                                add: ex.add as u32,
                                gpair: if ex.k <= 16 { kgk.mvxg } else { std::ptr::null_mut() },
                                qpair: std::ptr::null_mut(),
                                qpair_t: std::ptr::null_mut(),
                                qsum: std::ptr::null_mut(),
                                qsum_t: std::ptr::null_mut(),
                                dq8: std::ptr::null_mut(),
                                lora: None,
                                gx: (kgk.gemmhx, kdk.gemmhx),
                                gx2: std::ptr::null_mut(),
                                gq: (std::ptr::null_mut(), std::ptr::null_mut()),
                                gq4: Default::default(),
                                gi: (std::ptr::null_mut(), std::ptr::null_mut()),
                                dq8t: std::ptr::null_mut(),
                                dq8p: std::ptr::null_mut(),
                                n_exp: n as u32,
                            });
                            continue;
                        }
                        if matches!(ex.gate[0], WeightRef::Gguf(_)) {
                            // GGUF experts: one ggml format per projection (the gate's and the
                            // up's alike), read as stored through tables of their matrices.
                            let kind = |ws: &[WeightRef]| -> Option<crate::ggml::GgmlType> {
                                let WeightRef::Gguf(m0) = &ws[0] else { return None };
                                ws.iter()
                                    .all(|w| matches!(w, WeightRef::Gguf(m) if m.kind == m0.kind))
                                    .then_some(m0.kind)
                            };
                            let kg = kind(&ex.gate)?;
                            kind(&ex.down)?;
                            if ex.up.as_ref().is_some_and(|u| kind(u) != Some(kg)) {
                                return None;
                            }
                            let mut groups: Vec<&[WeightRef]> = vec![&ex.gate, &ex.down];
                            if let Some(u) = &ex.up {
                                groups.push(u);
                            }
                            let all = match parts_of(i) {
                                Some(u) => {
                                    part_ops.push(ops.len());
                                    self.part_weights(g.gate.as_deref()?, u, &groups)?
                                }
                                None => match card.borrow().as_ref() {
                                    Some(c) => c.weights(self, &groups)?,
                                    None => {
                                        let (all, r) = self.upload_all(&groups)?;
                                        cached.push(r);
                                        all
                                    }
                                },
                            };
                            let mut tab = |ws: &[CudaWeight]| -> Option<(super::GgKernels, u64)> {
                                let t: Vec<Wg> = ws.iter().map(|cw| Wg::of(cw).map(|(_, w)| w)).collect::<Option<_>>()?;
                                let p = self.upload_bytes(t.as_ptr() as *const u8, std::mem::size_of_val(&t[..]))?;
                                owned.push(p);
                                Some((Wg::of(&ws[0])?.0.for_plan(low_iq_i8), p))
                            };
                            let (kgk, tab_g) = tab(&all[0])?;
                            let (kdk, tab_d) = tab(&all[1])?;
                            let tab_u = match all.get(2) {
                                Some(u) => tab(u)?.1,
                                None => tab_g,
                            };
                            // A prefill plan with planes: the experts' exact GEMM grouped by
                            // expert (the formats that store integers).
                            let float = |k: crate::ggml::GgmlType| {
                                use crate::ggml::GgmlType as T;
                                matches!(k, T::F32 | T::F16 | T::BF16)
                            };
                            let gi_ok = pf
                                && fast_gemm
                                && planes > 1
                                && n <= 1024
                                && !float(kg)
                                && !kind(&ex.down).is_some_and(float)
                                && !kgk.gemmix.is_null()
                                && !kdk.gemmix.is_null();
                            if kgk.mvx.is_null() || kdk.mvxs.is_null() {
                                return None;
                            }
                            // The int8 expert matvecs: x rounded in the plan's int8 rows
                            // (`q8x`), the activations in rows of their own (`q8a`).
                            let (qpair, qsum, dq8) = if planes > 1 {
                                (kgk.mvxqp, kdk.mvxsqp, kgk.dq8_p)
                            } else {
                                (kgk.mvxq, kdk.mvxsq, kgk.dq8_x)
                            };
                            let q8e = q8
                                && (planes == 1 || !planes_mv_f32())
                                && !qpair.is_null()
                                && !qsum.is_null()
                                && !dq8.is_null()
                                && ex.h % 32 == 0
                                && ex.inter % 32 == 0
                                && ex.k <= MVXQ_SLOTS;
                            if q8e {
                                gemm_in_max = gemm_in_max.max(ex.h);
                                q8a_need = q8a_need.max(ex.k * ex.inter);
                            }
                            ops.push(COp::GExperts {
                                pair: kgk.mvx,
                                sum: kdk.mvxs,
                                tab_g,
                                tab_u,
                                tab_d,
                                x: byte(ex.x),
                                act: byte(ex.act),
                                y: byte(ex.y),
                                sel: byte(ex.sel),
                                h: ex.h as u32,
                                inter: ex.inter as u32,
                                k: ex.k as u32,
                                r2off: if ex.up.is_some() || ex.relu2 { 0 } else { ex.inter as u32 },
                                gelu: if ex.relu2 { 3 } else { ex.gelu as u32 },
                                add: ex.add as u32,
                                // (The ballots of `mvxg_K` take at most 16 experts a token.)
                                gpair: if ex.k <= 16 { kgk.mvxg } else { std::ptr::null_mut() },
                                qpair: if q8e { qpair } else { std::ptr::null_mut() },
                                qpair_t: if planes > 1 { kgk.mvxqpt } else { kgk.mvxqt },
                                qsum_t: if planes > 1 {
                                    kdk.mvxsqpt
                                } else if ex.k == 8 {
                                    kdk.mvxsqt8
                                } else {
                                    kdk.mvxsqt
                                },
                                qsum: if q8e { qsum } else { std::ptr::null_mut() },
                                dq8: if q8e { dq8 } else { std::ptr::null_mut() },
                                lora,
                                // (With planes only beside the int8 GEMMs below, which take the
                                // planes: on its own the f16 GEMM is one plane's rounding, and
                                // a format without `gemmqx_K` keeps its experts token by token.)
                                gx2: std::ptr::null_mut(),
                                gx: if fast_gemm
                                    && pf
                                    && !kgk.gemmhx.is_null()
                                    && !kdk.gemmhx.is_null()
                                    && n <= 1024
                                    && (planes == 1 || gi_ok || (gemm_i8 && moe_q8_on() && !kgk.gemmqx.is_null() && !kdk.gemmqx.is_null()))
                                {
                                    moe_need = (
                                        moe_need.0.max(ex.k),
                                        moe_need.1.max(ex.inter),
                                        moe_need.2.max(ex.h),
                                        moe_need.3.max(n),
                                    );
                                    (kgk.gemmhx, kdk.gemmhx)
                                } else {
                                    (std::ptr::null_mut(), std::ptr::null_mut())
                                },
                                gq: if gemm_i8 && pf && moe_q8_on() && !kgk.gemmqx.is_null() && !kdk.gemmqx.is_null() && n <= 1024 {
                                    gemm_in_max = gemm_in_max.max(ex.h);
                                    (kgk.gemmqx, kdk.gemmqx)
                                } else {
                                    (std::ptr::null_mut(), std::ptr::null_mut())
                                },
                                gq4: if (ex.h, ex.inter) == (2048, 512) {
                                    (kgk.gemmqxp4, kdk.gemmqx4)
                                } else {
                                    Default::default()
                                },
                                gi: if gi_ok {
                                    (kgk.gemmix, kdk.gemmix)
                                } else {
                                    (std::ptr::null_mut(), std::ptr::null_mut())
                                },
                                dq8t: kgk.dq8_t,
                                dq8p: kgk.dq8_p,
                                n_exp: n as u32,
                            });
                            continue;
                        }
                        // One format per projection (the gate's and the up's alike: one kernel).
                        let one = |ws: &[WeightRef]| -> Option<&'static str> {
                            let f = fmt(&ws[0])?;
                            ws.iter()
                                .all(|w| fmt(w) == Some(f) && crate::gpu::decode::pairable(&ws[0], w))
                                .then_some(f)
                        };
                        let (fg, fd) = (one(&ex.gate)?, one(&ex.down)?);
                        if ex
                            .up
                            .as_ref()
                            .is_some_and(|u| one(u) != Some(fg) || !crate::gpu::decode::pairable(&ex.gate[0], &u[0]))
                        {
                            return None;
                        }
                        let mut groups: Vec<&[WeightRef]> = vec![&ex.gate, &ex.down];
                        if let Some(u) = &ex.up {
                            groups.push(u);
                        }
                        let all = match parts_of(i) {
                            Some(u) => {
                                part_ops.push(ops.len());
                                self.part_weights(g.gate.as_deref()?, u, &groups)?
                            }
                            None => match card.borrow().as_ref() {
                                Some(c) => c.weights(self, &groups)?,
                                None => {
                                    let (all, r) = self.upload_all(&groups)?;
                                    cached.push(r);
                                    all
                                }
                            },
                        };
                        let mut tab = |ws: &[CudaWeight]| -> Option<u64> {
                            let t: Vec<Dw> = ws.iter().map(Dw::of).collect();
                            let p = self.upload_bytes(t.as_ptr() as *const u8, std::mem::size_of_val(&t[..]))?;
                            owned.push(p);
                            Some(p)
                        };
                        let tab_g = tab(&all[0])?;
                        let tab_d = tab(&all[1])?;
                        let tab_u = match all.get(2) {
                            Some(u) => tab(u)?,
                            None => tab_g,
                        };
                        ops.push(COp::Experts {
                            pair: self.func(&format!("dmvx_{fg}_pair"))?,
                            sum: self.func(&format!("dmvx_{fd}_sum"))?,
                            tiled: if self.integrated
                                && self.sm == (12, 1)
                                && (fg, fd) == ("bf", "bf")
                                && (ex.h, ex.inter) == (2048, 512)
                                && matches!(ex.k, 8 | 16)
                                && lora.is_none()
                            {
                                Some((self.func("dmvxt_bf_pair")?, self.func("dmvxt_bf_sum")?))
                            } else {
                                None
                            },
                            tab_g,
                            tab_u,
                            tab_d,
                            x: byte(ex.x),
                            act: byte(ex.act),
                            y: byte(ex.y),
                            sel: byte(ex.sel),
                            h: ex.h as u32,
                            inter: ex.inter as u32,
                            k: ex.k as u32,
                            r2off: if ex.up.is_some() || ex.relu2 { 0 } else { ex.inter as u32 },
                            gelu: if ex.relu2 { 3 } else { ex.gelu as u32 },
                            add: ex.add as u32,
                            lora,
                        });
                    }
                    // ComfyUI's ConvRot input rotation (regular Hadamard over groups of 256): an
                    // elementwise op of kind 10, a block per group.
                    Op::Fold { x, out, n, fold }
                        if fold.regular && fold.signs.is_empty() && fold.perm.is_none() && fold.block == 256 && n.is_multiple_of(256) =>
                    {
                        ops.push(COp::Ew {
                            f: self.func("dew")?,
                            a: byte(x),
                            b: byte(x),
                            out: byte(out),
                            n: n as u32,
                            kind: 10,
                            p: [0.0; 3],
                        })
                    }
                    Op::Steer { .. } | Op::NeuronEdit { .. } | Op::Fold { .. } => return None,
                    // (A norm or a conv of another shape than the kernels'.)
                    Op::Norm { .. } | Op::GdnConv { .. } => return None,
                }
            }
            expand(&mut ops, &mut pieced)?;
            Some(())
        })();
        if built.is_none() {
            debug(&format!(
                "plan of {tokens} token(s) declined at graph op {failed} of {}",
                g.ops.len()
            ));
            free(&owned);
            return None;
        }
        // Q8 and Q4 weights have an op-by-op prompt path with batched kernels for every op (their
        // experts' among them): their plan is taken only when each of its ops runs a step's
        // tokens together. LoRA handles all rows in `launch_tokens`
        // even when its graph uses no other batched side paths.
        let batched = |op: &COp| match op {
            COp::Unpack { .. }
            | COp::LoraDown { .. }
            | COp::LoraUp { .. }
            | COp::Gmv { w2: None, .. }
            | COp::Norm { .. }
            | COp::Glu { .. }
            | COp::Ew { .. }
            | COp::QkRope { .. }
            | COp::GdnConv { .. }
            | COp::GdnRule { .. }
            | COp::Mamba2 { .. }
            | COp::AddNorm { .. }
            | COp::PleGate { .. }
            | COp::Topk { .. }
            | COp::QsaKey { .. }
            | COp::QsaSel { .. }
            | COp::QaFix { .. }
            | COp::GExperts { .. } => true,
            // (A prefill plan's only `Mv` is a router: `dmv_f32_t`.)
            COp::Mv { fk: None, .. } => true,
            COp::Attn { fa, ft, p, .. } => (!fa.is_null() || !ft.is_null()) && (p.block == 0 || (p.block == 4 && !ft.is_null())),
            _ => false,
        };
        if pf
            && quant.get()
            && let Some(op) = ops.iter().find(|op| !batched(op))
        {
            debug(&format!(
                "plan of {tokens} token(s) declined: an op without a kernel over a step's tokens ({})",
                op.describe()
            ));
            free(&owned);
            return None;
        }
        // A fast multi-token plan without a matmul for the GEMMs is the exact one.
        if fast_mt && !ops.iter().any(|op| matches!(op, COp::Gmv { k, .. } if gemm_all || gemm_format(k))) {
            debug(&format!(
                "fast plan of {tokens} token(s): no matmul takes the GEMMs (the exact plan)"
            ));
            free(&owned);
            return None;
        }
        if head_from == usize::MAX {
            head_from = ops.len();
        }
        // Streaming units: in op order, and every streamed matrix inside the memory of the unit
        // its op runs in, a unit that is not resident (else a kernel would read pages nobody
        // holds); routed experts in one only as its parts, read in place (copies would be the
        // whole layer's).
        let units: Vec<PlanUnit> = match (streams, g.gate.as_ref()) {
            (true, Some(gate)) => {
                let mut units: Vec<PlanUnit> = unit_at
                    .iter()
                    .map(|&(start, unit)| PlanUnit {
                        start,
                        unit,
                        spans: (!gate.resident(unit)).then(|| gate.spans(unit)),
                        parts: Vec::new(),
                    })
                    .collect();
                for &j in &part_ops {
                    match units.partition_point(|u| u.start <= j).checked_sub(1) {
                        Some(k) => units[k].parts.push(j),
                        None => {
                            debug(&format!(
                                "streamed weights: op {j} ({}): routed experts outside every unit",
                                ops[j].describe()
                            ));
                            free(&owned);
                            return None;
                        }
                    }
                }
                let unit_of = |j: usize| units.partition_point(|u| u.start <= j).checked_sub(1);
                let inside = |a: u64, sp: &[(usize, usize)]| sp.iter().any(|&(s, l)| a as usize >= s && (a as usize) < s + l);
                // (A streamed matrix outside every streamed unit's memory is a copy the model
                // holds in memory, as a tied LM head converted at the load: read in place.)
                let host: std::collections::HashSet<u64> = host_addrs
                    .borrow()
                    .iter()
                    .copied()
                    .filter(|&a| units.iter().any(|u| u.spans.as_deref().is_some_and(|sp| inside(a, sp))))
                    .collect();
                let bad = if units.windows(2).any(|w| w[0].start > w[1].start) {
                    Some("units out of order".to_string())
                } else {
                    ops.iter().enumerate().find_map(|(j, op)| {
                        let own = unit_of(j).and_then(|k| units[k].spans.as_deref());
                        if own.is_some() && matches!(op, COp::Experts { .. } | COp::GExperts { .. }) && !part_ops.contains(&j) {
                            return Some(format!(
                                "op {j} ({}): routed experts in a streamed unit, not as its parts",
                                op.describe()
                            ));
                        }
                        let out = op
                            .weight_addrs()
                            .into_iter()
                            .find(|&a| host.contains(&a) && !own.is_some_and(|sp| inside(a, sp)))?;
                        Some(format!(
                            "op {j} ({}): a matrix at {out:#x} outside the memory of its unit ({:?})",
                            op.describe(),
                            unit_of(j).map(|k| (units[k].unit, units[k].spans.as_ref().map(|s| s.len())))
                        ))
                    })
                };
                if let Some(why) = bad {
                    debug(&format!("streamed weights: {why}"));
                    free(&owned);
                    return None;
                }
                units
            }
            _ => Vec::new(),
        };
        // The flag, then a word per block of an int8 GEMM's launch (a block per SM at most).
        let flag_off = region(4 * (1 + super::sms() as usize));
        let xh_bytes = if fast_gemm { gemm_in_max * tokens * 2 } else { 4 };
        let tops_off = region(4 * ops.len().max(1));
        let fix_bytes = if fast_gemm {
            super::gemmh_fix_floats().max(if gemm_i8 { super::gemmq_fix_floats() } else { 0 }) * 4
        } else {
            4
        };
        let qa_bytes = (qa_gpr * tokens).max(1) * 4;
        // (`df4_x`'s rows: two bytes a value.)
        let q8x_off = region(if q8 {
            gemm_in_max * tokens * planes.max(if f4_any { 2 } else { 1 }).max(q4a_np)
        } else {
            4
        });
        let q8d_off = region(if q8 {
            gemm_in_max / 32 * 8 * tokens * planes.max(q4a_np)
        } else {
            4
        });
        // Expert matvecs: scales after the last plane of the rounded activations.
        let q8a_bytes = (q8a_need * tokens * planes).next_multiple_of(256);
        let q8ad_bytes = q8a_need / 32 * 8 * tokens * planes;
        // (Prefill plans: the int8 pairs' outputs rounded for the GEMM after them.)
        let q8y_need = pair_out_max.min(gemm_in_max);
        let q8y_on = q8 && q8y_need > 0 && planes == 1 && (!pf || (gemm_i8 && super::gemm_pair() && epi_q8_on()));
        let q8y_off = region(if q8y_on { q8y_need * tokens } else { 4 });
        let q8yd_off = region(if q8y_on { q8y_need / 32 * 8 * tokens } else { 4 });
        let part_bytes = part_floats.max(1) * 4;
        let pair_off = region(pair_floats.max(1) * tokens * 4);
        let df_off = region(df_workspace);
        let gdn_floats = gdn_floats.next_multiple_of(16);
        let gdn_bytes = gdn_floats.max(1) * tokens * 4;
        // Batched rows: per cache and token, the addresses of the row's keys and values.
        let kvt_off = region(g.kv.len().max(1) * tokens * 16);
        let stt_off = region(g.states.len().max(1) * tokens * 8);
        let (mk, mi, mh, mn) = moe_need;
        let ment = tokens * mk;
        let moe_tiles = 1 + 3 * (ment.div_ceil(MOE_BM as usize) + mn + 1);
        let moe_off = (ment > 0 && gx_min() <= tokens).then(|| (region(ment * 4), region(moe_tiles * 4 * moe_np)));
        // Grouped gate / up finishes reading the fast GEMM's input rows before
        // the down projections need their activations (f16 or int8 with float2
        // scales per 32 elements per plane). The input cache is invalidated in
        // launch_moe, including for a card plan's pieces.
        let acts = if moe_off.is_some() { ment * mi } else { 0 };
        let xh_off = region(xh_bytes.max(acts * 2).max(acts * planes + acts / 32 * 8 * planes));
        // These products live only within one operation on the compute stream.
        // Even in a card plan the pieces of a grouped expert op are consecutive,
        // and those steps bypass the expert matvecs (q8a). Keep the cached input
        // rows, gate/up pair scratch, and KV and state transfers separate.
        let proj_bytes = if moe_off.is_some() { ment * mh.max(2 * mi) * 4 } else { 0 };
        let scratch = region(
            proj_bytes
                .max(gdn_bytes)
                .max(part_bytes)
                .max(fix_bytes)
                .max(qa_bytes)
                .max(q8a_bytes + q8ad_bytes),
        );
        let save_off: Vec<usize> = saves.iter().map(|&n| region(n * 4)).collect();
        // Greedy chains: the two token slots and the argmax's partials (one-token plans).
        let chain_off = match g.logits {
            Some((_, vocab)) if !mt && !pf && g.embed.is_some() && g.gate.is_none() => {
                Some((region(256), region(chain::part_bytes(vocab))))
            }
            _ => None,
        };
        if std::env::var_os("OXINFER_GPU_PLAN_DEBUG").is_some() {
            let (mut free, mut all) = (0usize, 0usize);
            unsafe { self.cu.cuMemGetInfo_v2(&mut free, &mut all) };
            debug(&format!(
                "plan of {tokens} token(s){}: {} floats a token, arena {} MB, {} of {} MB of VRAM free",
                if pf { " (prefill)" } else { "" },
                g.bufs.iter().sum::<usize>(),
                total >> 20,
                super::usable_free(free, all) >> 20,
                all >> 20
            ));
        }
        let id = PLAN_ID.fetch_add(1, Ordering::Relaxed);
        // (A card plan: each unit of its weights starts at a plan op, its pieces' among them.)
        if let Some(c) = card.borrow_mut().as_mut() {
            c.mark(usize::MAX, ops.len());
            if !c.built() {
                debug("card weights: routed experts in pieces the plan did not take in pieces");
                free(&owned);
                return None;
            }
        }
        // A card plan measured ([`crate::gpu::decode::card_measure`]): its arena and slots.
        if let Some(c) = card.borrow().as_ref()
            && crate::gpu::decode::card_measuring()
        {
            crate::gpu::decode::card_measured(total.next_multiple_of(256) + c.bytes());
            free(&owned);
            return None;
        }
        // The arena: a card plan's in the device layers' prompt plan's where it fits beside the
        // slots there; that plan's lent ([`crate::gpu::decode::card_pair`]: as large as the
        // card plan needs at least).
        let (arena, share) = match card.borrow().as_ref() {
            Some(c) => {
                let in_share = if c.owns_slots() { 0 } else { c.bytes() };
                match lender.filter(|sh| !c.owns_slots() || total + in_share <= sh.bytes) {
                    Some(sh) if total + in_share <= sh.bytes => (Some(sh.base), Some(sh)),
                    sh => (None, sh),
                }
            }
            None if pf && crate::gpu::decode::arena_least() > 0 => {
                let Some(sh) = card::ArenaShare::new(self, total.max(crate::gpu::decode::arena_least()), id) else {
                    debug("no VRAM for the activation arena");
                    free(&owned);
                    return None;
                };
                (Some(sh.base), Some(sh))
            }
            None => (None, None),
        };
        if share.is_some() {
            debug(&format!(
                "plan arena shared: {} MB of {} MB{}",
                total >> 20,
                share.as_ref().map_or(0, |s| s.bytes) >> 20,
                if g.card {
                    " (the host layers' card plan)"
                } else {
                    " (lent to the host layers' card plan)"
                }
            ));
        }
        let arena = match arena {
            Some(a) => a,
            None => {
                let Some(a) = self.alloc_zeroed(total) else {
                    debug("no VRAM for the activation arena");
                    free(&owned);
                    return None;
                };
                owned.push(a);
                a
            }
        };
        consts.push(0.0);
        let Some(cbuf) = self.upload_bytes(consts.as_ptr() as *const u8, consts.len() * 4) else {
            free(&owned);
            return None;
        };
        owned.push(cbuf);
        if df_workspace > 0 {
            let raw: usize = df_sizes.values().map(|p| p.0).sum();
            let stored: usize = df_sizes.values().map(|p| p.1).sum();
            debug(&format!(
                "DFloat11: {} BF16 matrices, {raw} -> {stored} device bytes, {df_workspace} workspace bytes in this {tokens}-token plan",
                df_sizes.len(),
            ));
        }
        for op in ops.iter_mut() {
            for p in op.ptrs() {
                if *p & A != 0 {
                    *p = arena + (*p & !A);
                } else if *p & C != 0 {
                    *p = cbuf + (*p & !C);
                } else if *p & S != 0 {
                    *p = arena + save_off[(*p & !S) as usize] as u64;
                } else if *p & G != 0 {
                    *p = arena + pair_off as u64;
                } else if *p & D != 0 {
                    *p = arena + df_off as u64 + (*p & !D);
                }
            }
        }
        if tokens == 1 || pf || !moe_group_on() {
            for op in ops.iter_mut() {
                if let COp::GExperts { gpair, .. } = op {
                    *gpair = std::ptr::null_mut();
                }
            }
        }
        let (first_writer, last_writer): (Vec<Vec<usize>>, Vec<Vec<usize>>) = {
            let (mut first, mut last) = (vec![usize::MAX; g.states.len()], vec![usize::MAX; g.states.len()]);
            for (i, op) in ops.iter().enumerate() {
                if let COp::GdnConv { state, .. } | COp::GdnRule { state, .. } | COp::Mamba2 { state, .. } = op {
                    last[*state] = i;
                    first[*state] = first[*state].min(i);
                }
            }
            let by_op = |at: &[usize]| {
                let mut v = vec![Vec::new(); ops.len()];
                for (st, &i) in at.iter().enumerate() {
                    if i != usize::MAX {
                        v[i].push(st);
                    }
                }
                v
            };
            (by_op(&first), by_op(&last))
        };
        let kv_writer: Vec<Vec<usize>> = {
            let mut last = vec![usize::MAX; g.kv.len()];
            for (i, op) in ops.iter().enumerate() {
                if let COp::QkRope { kv, kout, .. } | COp::QsaKey { kv, kout, .. } = op
                    && kout.a != 0
                    && *kv < last.len()
                {
                    last[*kv] = i;
                }
            }
            let mut v = vec![Vec::new(); ops.len()];
            if last.iter().all(|&i| i != usize::MAX) {
                for (c, &i) in last.iter().enumerate() {
                    v[i].push(c);
                }
            }
            v
        };
        let kv_async = pf
            && kvout_len > 0
            && kv_writer.iter().map(|w| w.len()).sum::<usize>() == g.kv.len()
            && std::env::var("OXINFER_CUDA_KV_ASYNC").map_or(true, |v| v != "0");
        let at = |v: View| arena + (boff[v.buf] + v.off * 4) as u64;
        // (Plans whose caches are rings of other sizes keep copies of their own.)
        let layout =
            g.kv.iter()
                .flat_map(|&(n, hd)| [n, hd])
                .chain([usize::MAX])
                .chain(ring.iter().copied())
                .chain([usize::MAX])
                .chain(kv_half.iter().map(|&h| h as usize))
                .chain([usize::MAX])
                .chain(g.states.iter().copied())
                .fold(0xcbf29ce484222325u64, |h, v| (h ^ v as u64).wrapping_mul(0x100000001b3));
        let ops_len = ops.len();
        let chain = match (chain_off, g.logits) {
            (Some((tok, part)), Some((lv, vocab))) => {
                let input2 = g.input2.map(|(v, _)| at(v));
                let c = self.chain_dev(
                    g,
                    at(g.input),
                    input2,
                    arena + tok as u64,
                    arena + part as u64,
                    (at(lv), vocab),
                    &mut owned,
                );
                if c.is_none() {
                    debug("one-token plan: no greedy chains (its token table is not read on the device)");
                }
                c
            }
            _ => {
                if tokens == 1 && !pf {
                    debug("one-token plan: no greedy chains (no token table or logits)");
                }
                None
            }
        };
        let mut unit_events: Vec<*mut c_void> = Vec::new();
        if !units.is_empty() {
            for _ in 0..=UnitRun::DEPTH {
                let mut e: *mut c_void = std::ptr::null_mut();
                // CU_EVENT_DISABLE_TIMING
                if unsafe { self.cu.cuEventCreate(&mut e, 2) } != 0 {
                    free(&owned);
                    return None;
                }
                unit_events.push(e);
            }
        }
        Some(CudaPlan {
            be: self,
            id,
            layout,
            owner: kv_owner(g, layout),
            tokens,
            lock: Mutex::new(()),
            owned,
            sp: arena + sp_off as u64,
            cs: arena + cs_off as u64,
            kvout: (arena + kvout_off as u64, kvout_len),
            arena_bytes: total,
            df_workspace,
            part: arena + scratch as u64,
            part_bytes,
            copy_rows: self.func("dcopy_rows")?,
            router: if mt { RouterTiles::get(self) } else { None },
            ops,
            head_from,
            input: (at(g.input), if g.n_input == 0 { g.n_hidden } else { g.n_input }, tsz[g.input.buf]),
            input2: g.input2.map(|(v, n)| (at(v), n, tsz[v.buf])),
            hidden: (at(g.hidden), g.n_hidden, tsz[g.hidden.buf]),
            logits: g.logits.map(|(v, n)| (at(v), n, tsz[v.buf])),
            capture: g.capture.map(|(v, n)| (at(v), n, tsz[v.buf])),
            rope_halves: g.rope_halves.clone(),
            kv: g.kv.clone(),
            ring,
            kv_half,
            kv_window: (0..g.kv.len()).map(|i| g.kv_window.get(i).copied().unwrap_or(0)).collect(),
            kv_least: crate::gpu::decode::split_kv_least(g.card),
            states: g.states.clone(),
            copy_stream: {
                let mut st: *mut c_void = std::ptr::null_mut();
                // CU_STREAM_NON_BLOCKING: no implicit ordering with the default stream.
                if !g.states.is_empty() && unsafe { self.cu.cuStreamCreate(&mut st, 1) } != 0 {
                    st = std::ptr::null_mut();
                }
                st
            },
            events: g
                .states
                .iter()
                .map_while(|_| {
                    let mut e: *mut c_void = std::ptr::null_mut();
                    // CU_EVENT_DISABLE_TIMING
                    (unsafe { self.cu.cuEventCreate(&mut e, 2) } == 0).then_some(e)
                })
                .collect(),
            last_writer,
            first_writer,
            strengths: (arena + str_off as u64, g.strengths.clone()),
            _cached: cached,
            q8x: if q8 {
                (arena + q8x_off as u64, arena + q8d_off as u64)
            } else {
                (0, 0)
            },
            q8m: q8 && (planes == 1 || !planes_mv_f32()),
            norm_q8: if q8 && norm_q8_on() {
                self.func("dnorm_q8").unwrap_or(std::ptr::null_mut())
            } else {
                std::ptr::null_mut()
            },
            norm_q8a: if q8 && norm_q8_on() {
                self.func("dnorm_q8a").unwrap_or(std::ptr::null_mut())
            } else {
                std::ptr::null_mut()
            },
            planes: planes as u32,
            pf_i8,
            q8p: ((gemm_in_max * tokens) as u64, (gemm_in_max / 32 * tokens) as u64),
            q8ap: ((q8a_need * tokens) as u64, (q8a_need / 32 * tokens) as u64),
            q8a: (arena + scratch as u64, arena + (scratch + q8a_bytes) as u64),
            q8_last: Default::default(),
            q8_y: Default::default(),
            q8_made: Default::default(),
            q8y: if q8y_on {
                (arena + q8y_off as u64, arena + q8yd_off as u64)
            } else {
                (0, 0)
            },
            combine_q8: if q8 && epi_q8_on() {
                self.func("dattn_combine_q8").unwrap_or(std::ptr::null_mut())
            } else {
                std::ptr::null_mut()
            },
            combine_tq8: if q8 && epi_q8_on() {
                self.func("dattn_combine_tq8").unwrap_or(std::ptr::null_mut())
            } else {
                std::ptr::null_mut()
            },
            attn_q8: Default::default(),
            pair_q8: pair_q8_on(),
            q8_np: Default::default(),
            xh_last: Default::default(),
            xh_next: Default::default(),
            rscale: (0..ops_len).map(|_| std::cell::Cell::new(1.0)).collect(),
            xh_scale: std::cell::Cell::new(1.0),
            cur_op: Default::default(),
            rescaled: Default::default(),
            graph: Default::default(),
            graph_seen: Default::default(),
            // (Streamed units are entered between their launches: no graphs.)
            graph_off: std::cell::Cell::new(
                !units.is_empty() || card.borrow().is_some() || std::env::var("OXINFER_CUDA_GRAPH").is_ok_and(|v| v == "0"),
            ),
            ran: AtomicBool::new(false),
            kv_stream: {
                let mut st: *mut c_void = std::ptr::null_mut();
                if !kv_async || unsafe { self.cu.cuStreamCreate(&mut st, 1) } != 0 {
                    st = std::ptr::null_mut();
                }
                st
            },
            kv_events: if kv_async {
                g.kv.iter()
                    .map_while(|_| {
                        let (mut a, mut b): (*mut c_void, *mut c_void) = (std::ptr::null_mut(), std::ptr::null_mut());
                        (unsafe { self.cu.cuEventCreate(&mut a, 2) == 0 && self.cu.cuEventCreate(&mut b, 2) == 0 }).then_some((a, b))
                    })
                    .collect()
            } else {
                Vec::new()
            },
            kv_writer,
            kv_pinned: {
                let mut p: *mut c_void = std::ptr::null_mut();
                if !pf || kvout_len == 0 || unsafe { self.cu.cuMemAllocHost_v2(&mut p, kvout_len * 4) } != 0 {
                    p = std::ptr::null_mut();
                }
                p as *mut f32
            },
            // (Prefill plans take its token kernels for the ops without a GEMM of their own.)
            rows: if mt {
                Some(RowFuncs {
                    glu: self.func("dglu_t")?,
                    ew: self.func("dew_t")?,
                    qk: self.func("dqk_rope_r")?,
                    qkey: self.func("dqsa_key_r")?,
                    combine: self.func("dattn_combine_t")?,
                    kvt: arena + kvt_off as u64,
                    conv: self.func("dgdn_conv_r")?,
                    rule: self.func("dgdn_rule_r")?,
                    stt: arena + stt_off as u64,
                    tok: TokFuncs {
                        on: std::env::var("OXINFER_CUDA_MT_BATCH").map_or(true, |v| v != "0"),
                        qk: self.func("dqk_rope_t")?,
                        topk: self.func("dtopk_t")?,
                        qkey: self.func("dqsa_key_t")?,
                        qtopk: self.func("dqsa_topk_t")?,
                        ple: self.func("dple_gate_t")?,
                        blend: self.func("dloop_blend_t")?,
                        conv: self.func("dgdn_conv_t")?,
                        conv_p: self.func("dgdn_conv_p")?,
                        conv_st: self.func("dgdn_conv_st")?,
                        rule: self.func("dgdn_rule_t")?,
                        rule1k: self.func("dgdn_rule_t1k")?,
                        add_norm: self.func("dadd_norm_t")?,
                    },
                })
            } else {
                None
            },
            fast_mt,
            gemm_all,
            moe: match moe_off {
                Some((list, tiles)) => Some(MoeBufs {
                    stride: moe_tiles as u32,
                    group: self.func("dmoe_group")?,
                    glu: self.func("dmoe_glu")?,
                    glu_f: self.func("dmoe_glu_f")?,
                    comb: self.func("dmoe_comb")?,
                    list: arena + list as u64,
                    tiles: arena + tiles as u64,
                    proj: arena + scratch as u64,
                }),
                None => None,
            },
            pf: if gemm {
                Some(PfFuncs {
                    guard: self.func("dguard_t")?,
                    flag: arena + flag_off as u64,
                    half: if fast_gemm { self.func("dhalf_t")? } else { std::ptr::null_mut() },
                    xh: arena + xh_off as u64,
                    xh_n: gemm_in_max as u32,
                    tops: arena + tops_off as u64,
                    norm_h: if fast_gemm { self.func("dnorm_h")? } else { std::ptr::null_mut() },
                    glu_h: if fast_gemm { self.func("dglu_th")? } else { std::ptr::null_mut() },
                    nvfp4_h: if fast_gemm { self.func("dnvfp4_th")? } else { std::ptr::null_mut() },
                    fix: arena + scratch as u64,
                    qa: arena + scratch as u64,
                    qst: if gemm_i8 { arena + flag_off as u64 + 4 } else { 0 },
                    glu: self.func("dglu_t")?,
                    ew: self.func("dew_t")?,
                    qk: self.func("dqk_rope_t")?,
                    combine: self.func("dattn_combine_t")?,
                    conv: self.func("dgdn_conv_t")?,
                    conv_p: self.func("dgdn_conv_p")?,
                    conv_st: self.func("dgdn_conv_st")?,
                    rule: self.func("dgdn_rule_t")?,
                    rule1k: self.func("dgdn_rule_t1k")?,
                    rule_qk: self.func("dgdn_qk_t")?,
                    rule_bd: self.func("dgdn_bd_t")?,
                    rule_out: self.func("dgdn_out_t")?,
                    gdn: (arena + scratch as u64, gdn_floats as u32),
                    mv_f32: self.func("dmv_f32")?,
                    mv_f32t: self.func("dmvk_f32_t")?,
                    topk: self.func("dtopk_t")?,
                    qkey: self.func("dqsa_key_t")?,
                    qscore_tile: self.func("dqsa_score_tile")?,
                    qtopk: self.func("dqsa_topk_t")?,
                    ple: self.func("dple_gate_t")?,
                    add_norm: self.func("dadd_norm_t")?,
                    norm_rt: self.func("dnorm_rt")?,
                    hc_norm: self.func("dhc_norm")?,
                    epi_q8: epi_q8_on(),
                })
            } else {
                None
            },
            pinned: {
                let n: usize = g.states.iter().sum();
                let mut p: *mut c_void = std::ptr::null_mut();
                if n > 0 && unsafe { self.cu.cuMemAllocHost_v2(&mut p, n * 4) } != 0 {
                    p = std::ptr::null_mut();
                }
                (p as *mut f32, if p.is_null() { 0 } else { n })
            },
            chain,
            chain_rt: Default::default(),
            chain_io: Default::default(),
            stage: std::cell::RefCell::new((std::ptr::null_mut(), 0)),
            pipe_ev: Default::default(),
            kv_pack: Default::default(),
            gate: match &g.gate {
                Some(gt) if !units.is_empty() => {
                    // (The streamer maps what the device reads, takes the mapping's huge pages
                    // away and drops whole runs of entries only, `UnitGate::device_maps`.)
                    gt.device_maps(true);
                    Some(gt.weak().unwrap_or_else(|| {
                        let gt = gt.clone();
                        Box::new(move || Some(gt.clone()))
                    }))
                }
                _ => None,
            },
            unit_events,
            units,
            card: card.into_inner(),
            share,
            pieces,
            tail: None,
        })
    }
}

/// Rows a sliding layer's ring holds past its window ([`kv_rings`]): the most tokens of a step
/// (a prompt's chunk: [`PF_TOKENS_MOE`] at most but with `OXINFER_CUDA_PREFILL_TOKENS`; 1024
/// for graphs without routed experts, more than their chunks and the 256 positions a greedy
/// chain takes room for), so that a step's queries never read a row its own keys overwrote. A
/// cut back of up to this many positions less the step's finds the window's rows still on the
/// device; a longer one copies them up again from the host (Inkling-2's rings hold 1024 rows
/// past the window too, `inkling_cuda.rs`). `OXINFER_KV_RING=N`: N rows (tests: small rings
/// that wrap often), `0`: no rings.
fn ring_slack(g: &Graph) -> usize {
    let moe = g.ops.iter().any(|op| matches!(op, Op::Experts(_)));
    let pf = std::env::var("OXINFER_CUDA_PREFILL_TOKENS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .map_or(0, |n| n.clamp(2, PF_MAX_TOKENS));
    let set = std::env::var("OXINFER_KV_RING").ok().and_then(|v| v.parse::<usize>().ok());
    match set {
        Some(0) => 0,
        Some(n) => n.max(pf),
        None => ring_slack_default(moe).max(pf),
    }
}

/// [`ring_slack`] as set by nothing: a prompt plan's longest step ([`PF_TOKENS_MOE`] for
/// graphs with routed experts), 1024 rows otherwise. What a split between host and device
/// counts for a sliding layer's copy (`crate::gpu::decode::hybrid_window_rows`).
pub(super) fn ring_slack_default(moe: bool) -> usize {
    if moe { PF_TOKENS_MOE } else { 1024 }
}

/// Per KV cache of `g`, the rows of its device copy's ring (0: a row per position): for the
/// caches of sliding layers ([`Graph::kv_window`]) whose every reader attends over that window
/// (`Op::Attend`, no draft block), the window and [`ring_slack`] rows. The host caches keep
/// every position (going back to any of them, snapshots, the prompt cache); the device holds
/// the rows the attention reads (Gemma 3 4B at 32k positions: 29 of its 34 caches hold 2,048
/// rows, not 32k; docs/sessions.md). None for plans of more than the slack's tokens.
fn kv_rings(g: &Graph, tokens: usize) -> Vec<usize> {
    let slack = ring_slack(g);
    crate::gpu::decode::kv_rings(g, if tokens > slack { 0 } else { slack })
}

/// Per KV cache of `g`, how its device copy holds its rows: half (`gpu_kv=f16`,
/// [`crate::gpu::set_kv_half`]), q8 (`gpu_kv=q8`, [`crate::gpu::set_kv_fmt`]: head rows of whole
/// blocks of 32, others half; `crate::kv_q8`) or f32: every plan of a model decides alike (the
/// plans share a session's copies, [`CudaPlan::layout`]). Not with [`crate::gpu::exact_attention`]
/// (nor so [`crate::gpu::exact`]), and not the caches QSA reads (`Op::QsaKey`, `Op::QsaSelect`,
/// `Op::AttendSel`: their kernels read f32 rows), as on Metal.
fn kv_fmts(g: &Graph) -> Vec<KvFmt> {
    let fmt = if crate::gpu::exact_attention() {
        KvFmt::F32
    } else {
        crate::gpu::kv_fmt()
    };
    let mut h: Vec<KvFmt> = g.kv.iter().map(|&(_, hd)| crate::model::kv_fmt_for(fmt, hd)).collect();
    for op in &g.ops {
        if let Op::QsaKey { kv, .. } | Op::QsaSelect { kv, .. } | Op::AttendSel { kv, .. } = *op
            && let Some(x) = h.get_mut(kv)
        {
            *x = KvFmt::F32;
        }
    }
    h
}

/// `src` (f32 rows of head rows of `hd`) as q8 head rows into `dst` (replacing what it held),
/// as the kernels' `kv_q8_put` writes them ([`crate::kv_q8::quant_rows`]). By all threads when
/// long.
fn kv_to_q8(src: &[f32], hd: usize, dst: &mut Vec<u8>) {
    dst.clear();
    crate::kv_q8::extend(dst, src, hd);
}

/// `src` rounded to half rows into `dst` (replacing what it held) as the kernels' `kv_f2h`
/// rounds them: to nearest even, clamped to half's finite range. By all threads when long.
fn kv_to_half(src: &[f32], dst: &mut Vec<half::f16>) {
    const CHUNK: usize = 1 << 15;
    dst.clear();
    dst.resize(src.len(), half::f16::ZERO);
    let d = dst.as_mut_ptr() as usize;
    let n = src.len();
    let job = |i: usize| {
        let a = i * CHUNK;
        let len = CHUNK.min(n - a);
        // SAFETY: chunk `i` of `dst`, written by this job only.
        let out = unsafe { std::slice::from_raw_parts_mut((d as *mut half::f16).add(a), len) };
        crate::model::round_half(out, &src[a..a + len]);
    };
    if n <= CHUNK {
        if n > 0 {
            job(0);
        }
    } else {
        crate::pool::run(n.div_ceil(CHUNK), &job);
    }
}

/// Positions of a session's device KV copies when they must hold `need` and hold `cap` now:
/// the host caches' rule ([`crate::model::kv_grow`]: an eighth more than `need`, a quarter more
/// than `cap` at least), 256 at least. (It was the next power of two of `need`: a 33,000-token
/// prompt's copies, zeroed device memory, held 65,536 positions; docs/performance.md.)
/// At most `limit` (the host caches' [`crate::model::LayerCache::limit`]) unless `need` is.
fn kv_least(cap: usize, need: usize, limit: usize) -> usize {
    let g = crate::model::kv_grow(cap, need, limit).max(256);
    if need <= limit { g.min(limit) } else { g }
}

impl CudaPlan<'_> {
    /// Brings the device KV copies in line with the host caches (`pos` positions each) with room
    /// for `t` more.
    fn sync_kv(&self, slot: &mut CudaSlot, kv: &mut [&mut crate::model::LayerCache], pos: usize, t: usize) -> bool {
        let cu = &self.be.cu;
        // A ring's rows of the positions before `hi - ring` hold later ones now.
        for m in slot.kv.iter_mut().filter(|m| m.ring > 0) {
            m.lo = m.lo.max(m.hi.saturating_sub(m.ring));
        }
        // The positions whose keys the device holds as the host's (values rewritten in place,
        // `LayerCache::set_v`, leave the keys).
        let mut sks: Vec<usize> = slot
            .kv
            .iter()
            .zip(kv.iter())
            .map(|(m, c)| m.synced.min(c.len).min(c.kept.max(c.kept_k)))
            .collect();
        // Room for pos + t positions in every mirror: one new arena for all of them.
        if slot.kv.iter().any(|m| !m.holds(pos + t)) {
            // As many positions as the host caches have room for (a prompt reserves its whole
            // length at the first chunk: no growth, each a new arena and a copy of the old one,
            // every few chunks), when the device has the memory; at least the host caches' rule
            // gives (`kv_least`).
            let limit = kv.iter().map(|c| c.limit()).min().unwrap_or(usize::MAX);
            let least = kv_least(slot.kv.iter().map(|m| m.cap).min().unwrap_or(0), pos + t, limit);
            // (A split's plans: the positions its room counted at once, the host caches' limit at
            // most, while the session is within them: a conversation that stays there never
            // makes them again, nor takes more than was counted, the host caches' eighth ahead.)
            let counted = self.kv_least.min(limit);
            let room = if pos + t <= counted {
                counted
            } else {
                kv.iter().map(|c| c.room()).min().unwrap_or(0).max(least)
            };
            // (Each mirror's shape: its rows and bytes a position do not change with its copy.)
            let shape: Vec<(usize, usize)> = slot
                .kv
                .iter()
                .zip(&self.kv)
                .map(|(m, &(n, hd))| (m.rows(usize::MAX), m.rb(n, hd)))
                .collect();
            let size_of = |cap: usize| -> (Vec<usize>, usize) {
                let sizes: Vec<usize> = shape.iter().map(|&(most, rb)| (cap.min(most) * rb).next_multiple_of(256)).collect();
                let bytes = 2 * sizes.iter().sum::<usize>();
                (sizes, bytes)
            };
            // (Tests: a card with `kv_budget` for the copies.)
            let alloc = |bytes: usize| {
                if kv_budget().is_some_and(|b| KV_HELD.load(Ordering::Relaxed) + bytes > b) {
                    return None;
                }
                self.be.alloc_zeroed(bytes)
            };
            let mut cap = room;
            let (mut sizes, mut bytes) = size_of(cap);
            let t0 = crate::clock::Instant::now();
            let mut arena = alloc(bytes);
            if trace() {
                eprintln!(
                    "[cuda decode: KV copies for {cap} positions ({:.1} MB) made in {:.2} ms]",
                    bytes as f64 / 1e6,
                    t0.elapsed().as_secs_f64() * 1e3
                );
            }
            if arena.is_none() && cap > least {
                cap = least;
                (sizes, bytes) = size_of(cap);
                arena = alloc(bytes);
            }
            // (A kept card-plan slot's copies go first: its next prompt sends them up again.)
            if arena.is_none() && slot.card.release_kv() > 0 {
                cap = room;
                (sizes, bytes) = size_of(cap);
                arena = alloc(bytes);
                if arena.is_none() && cap > least {
                    cap = least;
                    (sizes, bytes) = size_of(cap);
                    arena = alloc(bytes);
                }
            }
            // No memory for it beside the old copy: the new one in the old one's place, and the
            // rows up again from the host's caches (the session's truth: the bits the copy
            // held, rounded as the kernels round them when the host's are f32), so that growing
            // takes the new size and not both (near a full card, the old and the new one did
            // not fit where the new one alone did: the step ran on the CPU). A request's own
            // step let go of its copy before (`await_kv_room`); batched rows did not.
            if arena.is_none() && slot.kv_arena != 0 {
                super::mem_free(cu, slot.kv_arena);
                kv_held(slot.owner, 0, slot.kv_bytes);
                (slot.kv_arena, slot.kv_bytes) = (0, 0);
                for m in slot.kv.iter_mut() {
                    (m.k, m.v, m.cap, m.synced, m.lo) = (0, 0, 0, 0, 0);
                }
                sks.iter_mut().for_each(|s| *s = 0);
                KV_REGROWN.fetch_add(1, Ordering::Relaxed);
                debug(&format!("KV copies made again in the old ones' place ({} MB)", bytes >> 20));
                cap = room;
                (sizes, bytes) = size_of(cap);
                arena = alloc(bytes);
                if arena.is_none() && cap > least {
                    cap = least;
                    (sizes, bytes) = size_of(cap);
                    arena = alloc(bytes);
                }
            }
            // No memory for it: the copies idle sessions hold go first (the host has their
            // caches; `gpu::decode::add_room_hook`). Before, the step ran on the CPU, and
            // every step after it while the idle sessions kept theirs.
            while arena.is_none() && crate::gpu::decode::make_room() {
                arena = alloc(bytes);
            }
            let Some(arena) = arena else {
                KV_FAILED.fetch_add(1, Ordering::Relaxed);
                debug(&format!("no VRAM for the KV caches ({} MB)", bytes >> 20));
                crate::batch::on_host(&format!(
                    "no memory for the copy of the session's KV caches ({} MB for {cap} positions)",
                    bytes >> 20
                ));
                return false;
            };
            let mut at = arena;
            for (i, (m, c)) in slot.kv.iter_mut().zip(kv.iter()).enumerate() {
                let rb = m.rb(self.kv[i].0, self.kv[i].1);
                let (k, v) = (at, at + sizes[i] as u64);
                at += 2 * sizes[i] as u64;
                let keep = m.synced.min(c.len).min(c.kept);
                // (A ring that wraps keeps its rows where they are: all of them.)
                let wraps = m.ring > 0 && m.cap >= m.ring;
                let (nk, nv) = if wraps { (m.ring, m.ring) } else { (sks[i], keep) };
                unsafe {
                    if nk > 0 && m.k != 0 {
                        cu.cuMemcpyDtoD_v2(k, m.k, nk * rb);
                    }
                    if nv > 0 && m.v != 0 {
                        cu.cuMemcpyDtoD_v2(v, m.v, nv * rb);
                    }
                }
                (m.k, m.v, m.cap, m.synced) = (k, v, cap, keep);
            }
            let old = if slot.kv_arena != 0 {
                super::mem_free(cu, slot.kv_arena);
                slot.kv_bytes
            } else {
                0
            };
            kv_held(slot.owner, bytes, old);
            let _ = KV_FIRST.compare_exchange(0, bytes, Ordering::Relaxed, Ordering::Relaxed);
            slot.kv_arena = arena;
            slot.kv_bytes = bytes;
        }
        // (`OXINFER_CUDA_DECODE_TRACE`: the rows sent up and what sending them took.)
        let (t_up, mut sent) = (crate::clock::Instant::now(), 0usize);
        for (i, (m, c)) in slot.kv.iter_mut().zip(kv.iter_mut()).enumerate() {
            let row = self.kv[i].0 * self.kv[i].1;
            if c.len != pos || c.n_kv * c.hd != row {
                debug(&format!(
                    "KV cache {i} holds {} positions of {} floats, the step expects {pos} of {row}",
                    c.len,
                    c.n_kv * c.hd
                ));
                return false;
            }
            // A truncation (rewind) since the last step invalidates the copy from there on; values
            // rewritten in place (`LayerCache::set_v`) only the values.
            let mut sk = sks[i];
            m.synced = m.synced.min(c.len).min(c.kept);
            if m.ring > 0 {
                // A ring needs the window's rows before `pos`: when it lost some (a cut back past
                // what it holds, positions the host computed), all of them again.
                let need = pos.saturating_sub(self.kv_window[i]);
                if m.lo > need || m.synced < need {
                    (m.lo, m.synced, sk) = (need, need, need);
                }
            }
            if m.synced < c.len {
                if trace() {
                    eprintln!(
                        "[cuda decode: KV cache {i}: keys of positions {sk} to {}, values from {} up]",
                        c.len, m.synced
                    );
                }
                let (n_kv, hd) = self.kv[i];
                let rb = m.rb(n_kv, hd);
                let runs = [(m.k, sk), (m.v, m.synced)].map(|(dst, from)| (dst, crate::gpu::decode::ring_runs(from, c.len, m.ring)));
                // (Rows of the copy's format as they are; f32 ones rounded as the kernels round
                // them, `kv_to_half` / `kv_to_q8`; others widened first.)
                let ok = match (m.fmt, c.fmt()) {
                    (KvFmt::F32, KvFmt::F32) => {
                        let (hk, hv) = c.data();
                        runs.into_iter().zip([hk, hv]).all(|((dst, mut rr), src)| {
                            rr.all(|(p, r, n)| self.be.htod(dst + (r * rb) as u64, &src[p * row..(p + n) * row]))
                        })
                    }
                    (KvFmt::F16, KvFmt::F16) => {
                        let (hk, hv) = c.data_half();
                        runs.into_iter().zip([hk, hv]).all(|((dst, mut rr), src)| {
                            rr.all(|(p, r, n)| self.be.htod(dst + (r * rb) as u64, &src[p * row..(p + n) * row]))
                        })
                    }
                    (KvFmt::Q8, KvFmt::Q8) => {
                        let (hk, hv) = c.data_q8();
                        runs.into_iter()
                            .zip([hk, hv])
                            .all(|((dst, mut rr), src)| rr.all(|(p, r, n)| self.be.htod(dst + (r * rb) as u64, &src[p * rb..(p + n) * rb])))
                    }
                    (KvFmt::F16, KvFmt::F32) => {
                        let (hk, hv) = c.data();
                        let mut tmp = Vec::new();
                        runs.into_iter().zip([hk, hv]).all(|((dst, mut rr), src)| {
                            rr.all(|(p, r, n)| {
                                kv_to_half(&src[p * row..(p + n) * row], &mut tmp);
                                self.be.htod(dst + (r * rb) as u64, &tmp)
                            })
                        })
                    }
                    (dev, _) => {
                        // (Widened from the first position either sends.)
                        let lo = sk.min(m.synced);
                        let (hk, hv) = c.rows_f32(lo, c.len);
                        let (mut th, mut tq) = (Vec::new(), Vec::new());
                        runs.into_iter().zip([&*hk, &*hv]).all(|((dst, mut rr), src)| {
                            rr.all(|(p, r, n)| {
                                let rows = &src[(p - lo) * row..(p - lo + n) * row];
                                let at = dst + (r * rb) as u64;
                                match dev {
                                    KvFmt::F16 => {
                                        kv_to_half(rows, &mut th);
                                        self.be.htod(at, &th)
                                    }
                                    KvFmt::Q8 => {
                                        kv_to_q8(rows, hd, &mut tq);
                                        self.be.htod(at, &tq)
                                    }
                                    _ => self.be.htod(at, rows),
                                }
                            })
                        })
                    }
                };
                if !ok {
                    return false;
                }
                sent += (c.len - sk.min(m.synced)) * 2 * rb;
                m.synced = c.len;
            }
            c.kept = c.len;
            c.kept_k = c.len;
            m.hi = pos + t;
        }
        if trace() && sent > 0 {
            eprintln!(
                "[cuda decode: KV copies: {:.1} MB of rows sent up in {:.2} ms]",
                sent as f64 / 1e6,
                t_up.elapsed().as_secs_f64() * 1e3
            );
        }
        true
    }

    /// The session's device state for this plan (made fresh for another plan's or none), with its
    /// recurrent states' buffers.
    fn slot<'s>(&self, slot: &'s mut Slot) -> Option<&'s mut CudaSlot> {
        let be = self.be;
        if !matches!(slot.0.as_ref().and_then(|b| b.downcast_ref::<CudaSlot>()), Some(m) if m.layout == self.layout) {
            // (A card-plan slot held before the session's device layers had one goes into it;
            // one kept beside another plan's slot goes with that slot.)
            let card = match slot.0.take() {
                Some(b) => b.downcast::<CardHold>().map_or(Slot(None), |h| h.0),
                None => Slot(None),
            };
            slot.0 = Some(Box::new(CudaSlot {
                layout: self.layout,
                owner: self.owner,
                generation: SLOT_ID.fetch_add(1, Ordering::Relaxed),
                kv: self
                    .ring
                    .iter()
                    .zip(&self.kv_half)
                    .map(|(&ring, &fmt)| Mirror {
                        k: 0,
                        v: 0,
                        cap: 0,
                        synced: 0,
                        ring,
                        lo: 0,
                        hi: 0,
                        fmt,
                    })
                    .collect(),
                kv_arena: 0,
                kv_bytes: 0,
                states: Vec::new(),
                states_valid: false,
                snap: Vec::new(),
                host_at: Vec::new(),
                host_touched: false,
                pend: Vec::new(),
                pend_on: false,
                last: (0, 0),
                card,
                cu: be.cu.clone(),
                ctx: be.ctx,
            }));
        }
        let ms = slot.0.as_mut()?.downcast_mut::<CudaSlot>()?;
        if ms.states.len() != self.states.len() {
            let t0 = crate::clock::Instant::now();
            // A fresh slot uploads every state before use (or uses the host
            // state in place). A memset on the default stream can finish
            // after the upload on the nonblocking copy stream and erase it.
            ms.states_valid = false;
            ms.states = self.states.iter().map(|&n| (be.alloc_uninit(n * 4).unwrap_or(0), n)).collect();
            if trace() {
                eprintln!(
                    "[cuda decode: a session's {} state buffers ({:.1} MB) made in {:.2} ms]",
                    self.states.len(),
                    self.states.iter().sum::<usize>() as f64 * 4.0 / 1e6,
                    t0.elapsed().as_secs_f64() * 1e3
                );
            }
        }
        if ms.states.iter().any(|&(p, _)| p == 0) {
            debug("no VRAM for the recurrent states");
            for &(p, _) in &ms.states {
                if p != 0 {
                    super::mem_free(&be.cu, p);
                }
            }
            ms.states.clear();
            ms.states_valid = false;
            return None;
        }
        if self.snapshots() && ms.snap.len() != ms.states.len() {
            ms.snap = ms.states.iter().map(|&(_, n)| be.alloc_zeroed(n * 4).unwrap_or(0)).collect();
            if ms.snap.contains(&0) {
                debug("no VRAM for the recurrent states' snapshot");
                for &p in &ms.snap {
                    if p != 0 {
                        super::mem_free(&be.cu, p);
                    }
                }
                ms.snap.clear();
                return None;
            }
        }
        Some(ms)
    }

    /// Whether this plan's steps keep the recurrent states from before them on the device
    /// ([`DecodePlan::snapshots_states`]): multi-token decode plans with recurrent states.
    fn snapshots(&self) -> bool {
        self.tokens > 1 && !self.states.is_empty() && self.pf.is_none() && snap_on()
    }

    fn copy_rows(&self, src: P, dst: P, n: u32, t: usize) -> bool {
        let (s, d, ss, tt) = (src.a, dst.a, (src.ts / 4) as u32, t as u32);
        self.be
            .launch(self.copy_rows, (n.div_ceil(256), tt), 256, &mut args![s, ss, d, n, tt])
    }

    /// Launches `op` for token `j` of the step (`sp` its parameters).
    fn launch_op(&self, op: &COp, slot: &CudaSlot, j: usize) -> bool {
        let be = self.be;
        let sp = self.sp + 16 * j as u64;
        match *op {
            COp::Unpack { launch, dst } => launch.run(be, dst),
            COp::Mv {
                f,
                row,
                w,
                w2,
                x,
                y,
                n_out,
                n_in,
                mode,
                gate,
                ..
            } => {
                let (x, y, gate) = (x.at(j), y.at(j), gate.at(j));
                if row {
                    return be.launch(f, (n_out, 1), 256, &mut args![w, x, y, n_in]);
                }
                be.launch(
                    f,
                    (n_out.div_ceil(MV_ROWS * MV_NR), 1),
                    32 * MV_ROWS,
                    &mut args![w, w2, x, y, n_out, n_in, mode, gate],
                )
            }
            COp::Gmv3 { k, w, x, y, n, n_in } => {
                self.launch_gmv3(&k, w, x.at(j), 1, [y[0].at(j), y[1].at(j), y[2].at(j)], [0; 3], n, n_in, 1)
            }
            COp::Mq4a { .. } | COp::Mq4a3 { .. } => self.launch_mq4a(op, j, 1),
            COp::Gmv {
                k,
                w,
                x,
                y,
                n_out,
                n_in,
                mode,
                w2,
            } => {
                let (x, y, one) = (x.at(j), y.at(j), 0u32);
                if mode & MODE_F4 != 0 {
                    return self.launch_mvf4(&k, w, w2, x, 1, y, 0, n_in, n_out, mode, 1);
                }
                if self.mvq_on(&k) {
                    if let Some(w2) = w2
                        && let Some(ok) = self.launch_pair_q8(&k, w, w2, x, y, n_in, n_out, mode, j)
                    {
                        return ok;
                    }
                    return self.launch_mvq(&k, w, w2, x, 1, y, 0, n_in, n_out, mode, 1);
                }
                match w2 {
                    Some(w2) => be.launch(
                        k.mvp,
                        (n_out.div_ceil(k.mvp_block), 1),
                        k.mv_threads,
                        &mut args![w, w2, x, y, n_in, n_out, one, one, mode],
                    ),
                    None => be.launch(
                        k.mv,
                        (n_out.div_ceil(k.mv_block), 1),
                        k.mv_threads,
                        &mut args![w, x, y, n_in, n_out, one, one, mode],
                    ),
                }
            }
            COp::Topk {
                f,
                logits,
                sel,
                n,
                k,
                scale,
                mode,
            } => {
                let (logits, sel, scale) = (logits.at(j), sel.at(j), scale.a);
                be.launch(f, (1, 1), n.next_multiple_of(32), &mut args![logits, sel, n, k, mode, scale])
            }
            COp::Experts {
                pair,
                sum,
                tiled: _,
                tab_g,
                tab_u,
                tab_d,
                x,
                act,
                y,
                sel,
                h,
                inter,
                k,
                r2off,
                gelu,
                add,
                ref lora,
            } => {
                let (x, act, y, sel) = (x.at(j), act.at(j), y.at(j), sel.at(j));
                let Some(l) = lora else {
                    return be.launch(
                        pair,
                        (inter.div_ceil(MV_ROWS), k),
                        32 * MV_ROWS,
                        &mut args![tab_g, tab_u, x, act, inter, h, r2off, gelu, sel],
                    ) && be.launch(
                        sum,
                        (h.div_ceil(MV_ROWS), 1),
                        32 * MV_ROWS,
                        &mut args![tab_d, act, y, h, inter, k, add, sel],
                    );
                };
                let (raw, u, st, z) = (l.raw.at(j), l.u.at(j), l.str.a, 0u32);
                // With a gate / up update: the raw outputs, their updates, then the activation.
                let pre = match l.gate_up {
                    Some((a, bt, sc, r)) => {
                        let (a, bt, sc, zero, two) = (a.a, bt.a, sc.a, 0u32, 2u32);
                        be.launch(
                            pair,
                            (inter.div_ceil(MV_ROWS), k),
                            32 * MV_ROWS,
                            &mut args![tab_g, tab_u, x, raw, inter, h, r2off, two, sel],
                        ) && be.launch(l.down, (r, k), 128, &mut args![a, x, u, sel, h, r, zero, z, z, z])
                            && be.launch(
                                l.act,
                                (inter.div_ceil(256), k),
                                256,
                                &mut args![raw, u, bt, sc, st, sel, act, inter, r, gelu, z, z, z, z],
                            )
                    }
                    None => be.launch(
                        pair,
                        (inter.div_ceil(MV_ROWS), k),
                        32 * MV_ROWS,
                        &mut args![tab_g, tab_u, x, act, inter, h, r2off, gelu, sel],
                    ),
                };
                pre && be.launch(
                    sum,
                    (h.div_ceil(MV_ROWS), 1),
                    32 * MV_ROWS,
                    &mut args![tab_d, act, y, h, inter, k, add, sel],
                ) && l.dn.is_none_or(|(a, bt, sc, r)| {
                    let (a, bt, sc) = (a.a, bt.a, sc.a);
                    be.launch(l.down, (r, k), 128, &mut args![a, act, u, sel, inter, r, inter, z, z, z])
                        && be.launch(l.up, (h.div_ceil(256), 1), 256, &mut args![u, bt, sc, st, sel, y, h, r, k, z, z, z])
                })
            }
            COp::GExperts { .. } => self.launch_gx(op, j, 1),
            COp::PleGate { f, k, q, v, out, n, hc } => {
                let (k, q, v, out) = (k.at(j), q.at(j), v.at(j), out.at(j));
                be.launch(f, (hc, 1), 256, &mut args![k, q, v, out, n])
            }
            COp::LoopBlend {
                f,
                a,
                u,
                v,
                out,
                coef,
                n,
                hc,
                has_u,
                eps,
            } => {
                let (a, u, v, out, coef) = (a.at(j), u.at(j), v.at(j), out.at(j), coef.a);
                be.launch(f, (hc, 1), 256, &mut args![a, u, v, out, coef, n, has_u, eps])
            }
            COp::BlockConv {
                f,
                x,
                k,
                base,
                out,
                n,
                taps,
                group,
            } => self.launch_block_conv(f, x, k, base, out, n, taps, group, j, 1),
            COp::QsaKey {
                f,
                k,
                kv,
                kout,
                vout,
                w,
                cs,
                p,
            } => {
                let m = &slot.kv[kv];
                let (k, kc, vc, kout, vout, w, cs) = (k.at(j), m.k, m.v, kout.at(j), vout.at(j), w.a, cs.at(j));
                be.launch(f, (1, 1), p.d, &mut args![k, kc, vc, kout, vout, w, cs, sp, p])
            }
            COp::QsaSel {
                score,
                topk,
                q,
                kv,
                w,
                cs,
                scores,
                sel,
                p,
                blocks,
                ..
            } => {
                let vc = slot.kv[kv].v;
                // Sequential launches finish top-k before the next token
                // writes the same scratch, including a prompt plan's tail.
                let (q, w, cs, sc, sel, top, r) = (q.at(j), w.a, cs.at(j), scores.a, sel.at(j), p.top, p.r);
                be.launch(score, (blocks, 1), 256, &mut args![q, vc, w, sc, cs, sp, p])
                    && be.launch(topk, (1, 1), 1024, &mut args![sc, sel, sp, top, r])
            }
            COp::Norm {
                f,
                x,
                out,
                w,
                p,
                rows,
                threads,
            } => {
                let (x, out, w) = (x.at(j), out.at(j), w.a);
                be.launch(f, (rows, 1), threads, &mut args![x, out, w, p])
            }
            COp::AddNorm {
                f,
                y,
                x,
                out,
                wy,
                wn,
                n,
                eps,
                scale,
                has_next,
                threads,
            } => {
                let (y, x, out, wy, wn) = (y.at(j), x.at(j), out.at(j), wy.a, wn.a);
                be.launch(f, (1, 1), threads, &mut args![y, x, out, wy, wn, n, eps, scale, has_next])
            }
            COp::QkRope {
                f,
                qkv,
                qo,
                kv,
                kout,
                vout,
                qn,
                kn,
                cs,
                p,
            } => {
                let (kc, vc) = slot.kv.get(kv).map_or((0, 0), |m| (m.k, m.v));
                let (qkv, qo, kout, vout, qn, kn, cs) = (qkv.at(j), qo.at(j), kout.at(j), vout.at(j), qn.a, kn.a, cs.at(j));
                be.launch(
                    f,
                    (p.nh + 2 * p.nkv, 1),
                    p.hd,
                    &mut args![qkv, qo, kc, vc, kout, vout, qn, kn, cs, sp, p],
                )
            }
            COp::Attn {
                f,
                combine,
                q,
                out,
                kv,
                gate,
                p,
                grp,
                hd,
                idx,
                ..
            } => {
                let m = &slot.kv[kv];
                let (q, out, gate, part) = (q.at(j), out.at(j), gate.at(j), self.part);
                (if idx.a != 0 {
                    let idx = idx.at(j);
                    be.launch(f, (p.nh / grp, p.splits), 256, &mut args![q, m.k, m.v, out, gate, part, sp, p, idx])
                } else {
                    be.launch(f, (p.nh / grp, p.splits), 256, &mut args![q, m.k, m.v, out, gate, part, sp, p])
                }) && self.launch_combine(combine, part, out, gate, sp, p, hd)
            }
            COp::GdnConv {
                f,
                x,
                out,
                state,
                w,
                dim,
                kc,
                bias,
                ..
            } => {
                let (x, out, w, bias) = (x.at(j), out.at(j), w.a, bias.a);
                let (si, so) = self.state_io(slot, state);
                be.launch(f, (dim.div_ceil(256), 1), 256, &mut args![x, out, si, so, w, dim, kc, bias])
            }
            COp::Mamba2 {
                f,
                xbc,
                z,
                dt,
                out,
                state,
                cst,
                p,
            } => {
                let (xa, za, da, oa, sa, cst) = (xbc.at(j), z.at(j), dt.at(j), out.at(j), slot.state(state), cst.a);
                let (one, zero) = (1u32, 0u32);
                be.launch(
                    f,
                    (p.nh, p.hd.div_ceil(8)),
                    256,
                    &mut args![xa, za, da, oa, sa, cst, p, one, zero, zero, zero, zero],
                )
            }
            COp::GdnRule {
                f,
                c,
                z,
                b,
                a,
                out,
                state,
                cst,
                p,
                threads,
                ..
            } => {
                let (c, z, b, a, out, cst) = (c.at(j), z.at(j), b.at(j), a.at(j), out.at(j), cst.a);
                let (si, so) = self.state_io(slot, state);
                be.launch(f, (p.nv, 1), threads, &mut args![c, z, b, a, out, si, so, cst, p])
            }
            COp::Glu { f, g, u, out, n, gelu } => {
                let (g, u, out) = (g.at(j), u.at(j), out.at(j));
                be.launch(f, (n.div_ceil(256), 1), 256, &mut args![g, u, out, n, gelu])
            }
            COp::Ew { f, a, b, out, n, kind, p } => {
                let (a, b, out) = (a.at(j), b.at(j), out.at(j));
                be.launch(f, (n.div_ceil(256), 1), 256, &mut args![a, b, out, n, kind, p[0], p[1], p[2]])
            }
            COp::LoraDown {
                f, a, x, u, n_in, r, nch, ..
            } => {
                let (a, x, u, z) = (a.a, x.at(j), u.at(j), 0u32);
                be.launch(f, (r * nch, 1), 256, &mut args![a, x, u, n_in, r, z, z])
            }
            COp::QaFix {
                sum,
                fix,
                x,
                y,
                off,
                n_out,
                gpr,
                group,
            } => {
                let Some(pf) = &self.pf else { return false };
                let (x, y, s, z, one) = (x.at(j), y.at(j), pf.qa, 0u32, 1u32);
                be.launch(sum, (gpr, 1), 256, &mut args![x, z, s, group, gpr])
                    && be.launch(fix, (n_out.div_ceil(256), 1), 256, &mut args![s, y, z, off, n_out, gpr, one])
            }
            COp::LoraUp {
                f,
                bt,
                sc,
                str,
                u,
                y,
                gate,
                r,
                nch,
                n_out,
                ..
            } => {
                let (bt, sc, st, u, y, gate, z) = (bt.a, sc.a, str.a, u.at(j), y.at(j), gate.at(j), 0u32);
                let has_gate = (gate != 0) as u32;
                be.launch(
                    f,
                    (n_out.div_ceil(256), 1),
                    256,
                    &mut args![bt, sc, st, u, y, gate, r, nch, n_out, has_gate, z, z, z],
                )
            }
        }
    }

    /// A `GExperts` over tokens `j0..j0 + nt` of the step: each token's experts as its one-token
    /// launch takes them (grid z), the pairs then the down sums; the pairs grouped by expert over
    /// several tokens where the plan has the kernel (`COp::GExperts::gpair`).
    fn launch_gx(&self, op: &COp, j0: usize, nt: usize) -> bool {
        let COp::GExperts {
            pair,
            sum,
            tab_g,
            tab_u,
            tab_d,
            x,
            act,
            y,
            sel,
            h,
            inter,
            k,
            r2off,
            gelu,
            add,
            gpair,
            qpair,
            qpair_t,
            qsum,
            qsum_t,
            dq8,
            ref lora,
            ..
        } = *op
        else {
            return false;
        };
        let be = self.be;
        let st = |p: P| (p.ts / 4) as u32;
        let (xa, aa, ya, sa) = (x.at(j0), act.at(j0), y.at(j0), sel.at(j0));
        let (xs, as_, ys, ss) = (st(x), st(act), st(y), st(sel));
        let n = nt as u32;
        // With a gate / up update the pairs write their raw outputs (`gelu` 2) for `dxlora_act`.
        let gu = lora.as_ref().and_then(|l| l.gate_up.map(|g| (l, g)));
        let (pa, pas, pgelu) = match gu {
            Some((l, _)) => (l.raw.at(j0), st(l.raw), 2u32),
            None => (aa, as_, gelu),
        };
        let q8 = !qpair.is_null() && self.q8m;
        let ((xq, xd), (aq, ad)) = (self.q8x, self.q8a);
        // x's rounded rows stay for the matvecs after over the same x (`q8_last`: the shared
        // expert's), unless the op writes over that x (`before_op` leaves `q8_last` to this).
        let kept = self.q8_last.replace(Default::default());
        // (Rows in `q8y`, which these kernels do not read: rounded again.)
        let kept = if self.q8_y.replace(false) { Default::default() } else { kept };
        // (As a one-token step's matvecs key one row: a stride of 1.)
        let key = (xa, if n == 1 { 1 } else { xs }, h, n);
        let span = |a: u64, s: u32, w: u32| (a, a + 4 * ((n as u64 - 1) * s as u64 + w as u64));
        let (x0, x1) = span(xa, xs, h);
        let clear = |(a, b): (u64, u64)| b <= x0 || x1 <= a;
        let keep = q8 && lora.is_none() && clear(span(ya, ys, h)) && clear(span(aa, as_, k * inter));
        // 4 warps a block, a row each (int8: `32 / sub` rows each).
        let (np, (xqs, xds), (aqs, ads), no_flag) = (self.planes, self.q8p, self.q8ap, 0u64);
        let had = self.q8_np.replace(np);
        let paired = if q8 && np > 1 {
            let sub = mvxq_sub(h);
            let (pair, grid) = if !qpair_t.is_null() && n >= 6 && np == 3 && h == 2048 && inter == 512 {
                // Qwen4: four rows a block, four blocks a strip.
                (qpair_t, (4 * n, k, inter / 16))
            } else {
                (qpair, (inter.div_ceil(4 * 32 / sub), k, n))
            };
            ((kept == key && had >= np)
                || be.launch(
                    dq8,
                    ((h / 32).div_ceil(8), n),
                    256,
                    &mut args![xa, h, xs, xq, xd, no_flag, np, xqs, xds],
                ))
                && be.launch3(
                    pair,
                    grid,
                    128,
                    &mut args![tab_g, tab_u, xq, xd, pa, inter, h, r2off, pgelu, sa, pas, ss, sub, np, xqs, xds],
                )
        } else if q8 {
            let sub = mvxq_sub(h);
            let tiled = (k == 16 && n >= 4) || (k == 8 && n >= 7);
            let (pair, grid) = if !qpair_t.is_null() && tiled && h == 2048 && inter == 512 {
                (qpair_t, (4 * n, k, inter / 16))
            } else {
                (qpair, (inter.div_ceil(4 * 32 / sub), k, n))
            };
            (kept == key || be.launch(dq8, ((h / 32).div_ceil(8), n), 256, &mut args![xa, h, xs, xq, xd]))
                && be.launch3(
                    pair,
                    grid,
                    128,
                    &mut args![tab_g, tab_u, xq, xd, pa, inter, h, r2off, pgelu, sa, pas, ss, sub],
                )
        } else if nt > 1 && !gpair.is_null() {
            be.launch3(
                gpair,
                (inter.div_ceil(4), k, n),
                128,
                &mut args![tab_g, tab_u, xa, pa, inter, h, r2off, pgelu, sa, xs, pas, ss, k, n],
            )
        } else {
            be.launch3(
                pair,
                (inter.div_ceil(4), k, n),
                128,
                &mut args![tab_g, tab_u, xa, pa, inter, h, r2off, pgelu, sa, xs, pas, ss],
            )
        };
        if !paired {
            return false;
        }
        if let Some((l, (a, bt, sc, r))) = gu {
            let (ua, us, sp, zero) = (l.u.at(j0), st(l.u), l.str.a, 0u32);
            let (a, bt, sc) = (a.a, bt.a, sc.a);
            if !(be.launch3(l.down, (r, k, n), 128, &mut args![a, xa, ua, sa, h, r, zero, xs, us, ss])
                && be.launch3(
                    l.act,
                    (inter.div_ceil(256), k, n),
                    256,
                    &mut args![pa, ua, bt, sc, sp, sa, aa, inter, r, gelu, pas, us, ss, as_],
                ))
            {
                return false;
            }
        }
        // A block per row, a warp per slot (`mvxs_K`); int8: per `32 / sub` rows.
        let summed = if q8 && np > 1 {
            let (sub, ki) = (mvxq_sub(inter), k * inter);
            let (sum, grid) = if !qsum_t.is_null() && np == 3 && h == 2048 && inter == 512 && k == 8 {
                // Interleave 64 outputs at a time across sessions in
                // larger batches, keeping common expert weights in L2.
                let strip = if n > 8 { 32 } else { h / 2 };
                (qsum_t, (strip, n, h / 2 / strip))
            } else {
                (qsum, (h.div_ceil(32 / sub), 1, n))
            };
            be.launch(
                dq8,
                ((ki / 32).div_ceil(8), n),
                256,
                &mut args![aa, ki, as_, aq, ad, no_flag, np, aqs, ads],
            ) && be.launch3(
                sum,
                grid,
                32 * k.next_power_of_two().clamp(1, 8),
                &mut args![tab_d, aq, ad, ya, h, inter, k, add, sa, ys, ss, sub, np, aqs, ads],
            )
        } else if q8 {
            let (sub, ki) = (mvxq_sub(inter), k * inter);
            let tiled = k == 16 || (k == 8 && n >= 2);
            let (sum, grid) = if !qsum_t.is_null() && tiled && h == 2048 && inter == 512 {
                // A block handles two rows. MiniCPM-o's Q5_K projections
                // use 64-row strips and MiniCPM5's use 128-row strips.
                let strip = if k == 8 {
                    32
                } else if n >= 5 {
                    64
                } else {
                    h / 2
                };
                (qsum_t, (strip, n, h / 2 / strip))
            } else {
                (qsum, (h.div_ceil(32 / sub), 1, n))
            };
            be.launch(dq8, ((ki / 32).div_ceil(8), n), 256, &mut args![aa, ki, as_, aq, ad])
                && be.launch3(
                    sum,
                    grid,
                    32 * k.next_power_of_two().clamp(1, 8),
                    &mut args![tab_d, aq, ad, ya, h, inter, k, add, sa, ys, ss, sub],
                )
        } else {
            be.launch3(
                sum,
                (h, 1, n),
                32 * k.next_power_of_two().clamp(1, 8),
                &mut args![tab_d, aa, ya, h, inter, k, add, sa, as_, ys, ss],
            )
        };
        if keep {
            self.q8_last.set(key);
        }
        summed
            && lora.as_ref().is_none_or(|l| {
                l.dn.is_none_or(|(a, bt, sc, r)| {
                    let (ua, us, sp) = (l.u.at(j0), st(l.u), l.str.a);
                    let (a, bt, sc) = (a.a, bt.a, sc.a);
                    be.launch3(l.down, (r, k, n), 128, &mut args![a, aa, ua, sa, inter, r, inter, as_, us, ss])
                        && be.launch3(
                            l.up,
                            (h.div_ceil(256), 1, n),
                            256,
                            &mut args![ua, bt, sc, sp, sa, ya, h, r, k, us, ss, ys],
                        )
                })
            })
    }

    /// A prefill plan's `GExperts` over the step's `t` tokens as GEMMs grouped by expert: the
    /// entries listed by expert (`dmoe_group`), the tokens' rows as f16, the gate / up GEMM
    /// (`gemmhx_K`, the raw pair outputs), the activation as f16 rows (`dmoe_glu`), the down
    /// GEMM, then each token's weighted sum of its slots (`dmoe_comb`). None when the plan has
    /// no room for it.
    fn launch_moe(&self, op: &COp, t: usize, pc: Option<Piece>) -> Option<bool> {
        // (Its outputs may overwrite the x of the int8 rows kept: `before_op` leaves them to it.)
        self.q8_last.set(Default::default());
        let COp::GExperts {
            tab_g,
            tab_u,
            tab_d,
            x,
            y,
            sel,
            h,
            inter,
            k,
            gelu,
            add,
            gx: (gxg, gxd),
            gx2,
            gq: (gqg, gqd),
            gq4: (pair, small_d),
            gi: (gig, gid),
            dq8t,
            dq8p,
            n_exp,
            act,
            ref lora,
            ..
        } = *op
        else {
            return None;
        };
        let (m, pf) = (self.moe.as_ref()?, self.pf.as_ref()?);
        // With a LoRA update of the down projections: the f32 activations in the op's rows (each
        // token's k slots of inter), for its side path.
        let dn = match lora {
            Some(l) => {
                if l.gate_up.is_some() || (act.ts / 4) as u32 != k * inter {
                    return None;
                }
                l.dn.map(|d| (l, d))
            }
            None => None,
        };
        // The int8 path (`gemmqx_K`): the activations as f32 in the op's rows, then rounded.
        let q8 = !gqg.is_null() && self.q8x.0 != 0 && (act.ts / 4) as u32 == k * inter && h <= pf.xh_n;
        // The exact path (`gemmix_K`: this op in planes, unless `OXINFER_CUDA_PLANES_EXPERTS=N`
        // asks for the int8 GEMMs over N planes): the activations as f32 in the op's rows.
        let xi = !gig.is_null() && planes_experts(self.pf_i8).is_none() && self.op_planes() > 1 && (act.ts / 4) as u32 == k * inter;
        let q8 = q8 && !xi;
        if self.expert_planes() > 1 && !xi && !q8 {
            // (The f16 GEMMs below are one plane's rounding: token by token instead.)
            return None;
        }
        let actf = if dn.is_some() || q8 || xi { act.a } else { 0 };
        if pf.half.is_null() || h > pf.xh_n || !h.is_multiple_of(32) || !inter.is_multiple_of(32) {
            return None;
        }
        let be = self.be;
        let st = |p: P| (p.ts / 4) as u32;
        let (tt, flag, xh) = (t as u32, pf.flag, pf.xh);
        let (sa, ss, xa, xs, ya, ys) = (sel.a, st(sel), x.a, st(x), y.a, st(y));
        let (list, tiles, raw, acth, d) = (m.list, m.tiles, m.proj, xh, m.proj);
        // With enough tokens per expert, larger groups cut the number of
        // passes over the BF16 weights. A partial tile still reads the
        // whole matrix. Keep the 64-row tile on shorter steps.
        let (bm, gxg, gxd) = if !gx2.is_null() && tt * k >= 96 * n_exp {
            (128u32, gx2, gx2)
        } else {
            (MOE_BM, gxg, gxd)
        };
        let one = 1u32;
        // A piece of the op (a card plan's, [`Piece`]): the tiles of its experts, and its part of
        // the launches (the grouping and x's rows at the first gate / up piece, the activation
        // at the first down piece, the combination at the last).
        let (per, stride) = pc.map_or((n_exp, 0), |c| (c.per, m.stride));
        let tiles_all = tiles;
        let tiles = tiles + pc.map_or(0, |c| 4 * c.p as u64 * m.stride as u64);
        let (first_gu, do_gu) = (pc.is_none_or(|c| !c.down && c.p == 0), pc.is_none_or(|c| !c.down));
        let (first_dn, do_dn) = (pc.is_none_or(|c| c.down && c.p == 0), pc.is_none_or(|c| c.down));
        let last_dn = pc.is_none_or(|c| c.down && c.p + 1 == c.np);
        let opi = pc.map_or(self.cur_op.get(), |c| c.base);
        // The most tiles: an expert's entries end a partial tile at most once.
        let maxt = (tt * k).div_ceil(bm) + n_exp;
        self.xh_last.set(Default::default());
        let gu = |tab: u64, y: u64, n_out: u32| {
            let p = super::GemmH {
                xh,
                y,
                n_in: h,
                n_out,
                rows: 0,
                xs: h,
                ys: 2 * inter,
                mode: 0,
            };
            be.launch(gxg, (n_out.div_ceil(128), maxt), 256, &mut args![tab, p, list, tiles, k])
        };
        let pd = super::GemmH {
            xh: acth,
            y: d,
            n_in: inter,
            n_out: h,
            rows: 0,
            xs: inter,
            ys: h,
            mode: 0,
        };
        // The activations' f16 rows take the op's input scale ([`CudaPlan::rescale`]), which the
        // combination undoes; the tokens' rows (normed) stay unscaled.
        let (sc, top) = (self.rscale_of(opi), self.top_of(pf, opi));
        let (one_f, inv, no_top) = (1f32, 1.0 / sc, 0u64);
        let glu = |dst: u64, q: u64, d: u64| {
            be.launch(
                m.glu_f,
                (inter.div_ceil(256), tt * k),
                256,
                &mut args![raw, dst, inter, gelu, q, d, flag],
            )
        };
        if xi {
            // The exact GEMMs (`gemmix_K`) over the f32 rows: x's, then the activations'.
            let gp = |x: u64, xs: u32, y: u64, n_in: u32, n_out: u32, ys: u32| GemmP {
                x,
                y,
                n_in,
                n_out,
                rows: 0,
                xs,
                ys,
                mode: 0,
                ..GemmP::default()
            };
            let gu = |tab: u64, y: u64, n_out: u32| {
                let p = gp(xa, xs, y, h, n_out, 2 * inter);
                be.launch(gig, (n_out.div_ceil(64), maxt), 128, &mut args![tab, p, list, tiles, k])
            };
            let pd = gp(actf, inter, d, inter, h, h);
            return Some(
                (!first_gu
                    || be.launch(
                        m.group,
                        (1, 1),
                        1024,
                        &mut args![sa, ss, tt, k, n_exp, bm, list, tiles_all, per, stride],
                    ))
                    && (!do_gu
                        || if gelu == 3 {
                            // (Squared ReLU: the gate rows alone.)
                            gu(tab_g, raw, inter)
                        } else if tab_u == tab_g {
                            gu(tab_g, raw, 2 * inter)
                        } else {
                            gu(tab_g, raw, inter) && gu(tab_u, raw + 4 * inter as u64, inter)
                        })
                    && (!first_dn || glu(actf, 0, 0))
                    && (!do_dn || be.launch(gid, (h.div_ceil(64), maxt), 128, &mut args![tab_d, pd, list, tiles, one]))
                    && (!last_dn || be.launch(m.comb, (h.div_ceil(256), tt), 256, &mut args![d, sa, ya, h, k, add, ss, ys, one_f]))
                    && dn.is_none_or(|(l, (a, bt, sc, r))| {
                        let (ua, us, sp, as_) = (l.u.a, st(l.u), l.str.a, k * inter);
                        let (a, bt, sc) = (a.a, bt.a, sc.a);
                        be.launch3(l.down, (r, k, tt), 128, &mut args![a, actf, ua, sa, inter, r, inter, as_, us, ss])
                            && be.launch3(
                                l.up,
                                (h.div_ceil(256), 1, tt),
                                256,
                                &mut args![ua, bt, sc, sp, sa, ya, h, r, k, us, ss, ys],
                            )
                    }),
            );
        }
        if q8 {
            // x's rows and the activations' (one per entry, in the f16 rows' room: int8 values
            // then their blocks' scales) rounded to int8, the GEMMs over them.
            let ((xq, xd), (aq, nent)) = (self.q8x, (acth, tt * k));
            // With planes (`act_planes`): each GEMM once per plane of its rows, the first
            // storing and the others adding. x's planes lie as the dense GEMMs' do, the
            // activations' one after the other, then their scales.
            let (np, (xqs, xds)) = (self.expert_planes(), self.q8p);
            self.q8_np.set(np);
            let (aqs, ads) = ((nent * inter) as u64, (nent * (inter / 32)) as u64);
            let ad = aq + np as u64 * aqs;
            if np > 1 && dq8p.is_null() {
                return None;
            }
            let q = |xq: u64, xd: u64, y: u64, n_in: u32, n_out: u32, ys: u32, pl: u32| super::GemmQ {
                xq,
                xd,
                y,
                st: 0,
                flag: 0,
                n_in,
                n_out,
                rows: 0,
                ys,
                mode: (pl > 0) as u32,
                seq: 0,
                ..Default::default()
            };
            // Four steps halve the space for the tile's inputs, allowing
            // two blocks per SM. Keep the original kernels for short prompts.
            let shm4 = super::gemmq_shmem(64, 128, 4);
            let busy = tt * k >= 24 * n_exp;
            let (gqd, shd) = if busy && !small_d.is_null() {
                (small_d, shm4)
            } else {
                (gqd, super::GEMMQX_SHMEM)
            };
            // A fused pair keeps the activation in registers. Use it for
            // full, single-plane steps that need only the int8 output.
            let fused = busy && !pair.is_null() && np == 1 && pf.epi_q8 && dn.is_none() && pc.is_none() && tab_g != tab_u && gelu <= 1;
            let gu = |tab: u64, y: u64, n_out: u32| {
                (0..np).all(|pl| {
                    let p = q(xq + pl as u64 * xqs, xd + 8 * pl as u64 * xds, y, h, n_out, 2 * inter, pl);
                    be.launch_shm(
                        gqg,
                        (n_out.div_ceil(128), maxt, 1),
                        256,
                        super::GEMMQX_SHMEM,
                        &mut args![tab, p, list, tiles, k],
                    )
                })
            };
            let round = |x: u64, n: u32, xs: u32, rows: u32, q: u64, d: u64, qs: u64, ds: u64| {
                let grid = ((n / 32).div_ceil(8), rows);
                if np > 1 {
                    be.launch(dq8p, grid, 256, &mut args![x, n, xs, q, d, flag, np, qs, ds])
                } else {
                    be.launch(dq8t, grid, 256, &mut args![x, n, xs, q, d, flag])
                }
            };
            return Some(
                (!first_gu
                    || (be.launch(
                        m.group,
                        (1, 1),
                        1024,
                        &mut args![sa, ss, tt, k, n_exp, bm, list, tiles_all, per, stride],
                    ) && round(xa, h, xs, tt, xq, xd, xqs, xds)))
                    && (!do_gu
                        || if fused {
                            let p = super::GemmQ {
                                oq: aq,
                                od: ad,
                                flag,
                                mode: gelu,
                                ..q(xq, xd, 0, h, inter, inter, 0)
                            };
                            be.launch_shm(
                                pair,
                                (inter.div_ceil(64), maxt, 1),
                                256,
                                shm4,
                                &mut args![tab_g, tab_u, p, list, tiles, k],
                            )
                        } else if gelu == 3 {
                            // (Squared ReLU: the gate rows alone.)
                            gu(tab_g, raw, inter)
                        } else if tab_u == tab_g {
                            gu(tab_g, raw, 2 * inter)
                        } else {
                            gu(tab_g, raw, inter) && gu(tab_u, raw + 4 * inter as u64, inter)
                        })
                    && (!first_dn
                        || fused
                        || if np == 1 && pf.epi_q8 {
                            // The down LoRA side path still needs the f32 activations.
                            glu(if dn.is_some() { actf } else { 0 }, aq, ad)
                        } else {
                            glu(actf, 0, 0) && round(actf, inter, inter, nent, aq, ad, aqs, ads)
                        })
                    && (!do_dn
                        || (0..np).all(|pl| {
                            let pd = q(aq + pl as u64 * aqs, ad + 8 * pl as u64 * ads, d, inter, h, h, pl);
                            be.launch_shm(gqd, (h.div_ceil(128), maxt, 1), 256, shd, &mut args![tab_d, pd, list, tiles, one])
                        }))
                    && (!last_dn || be.launch(m.comb, (h.div_ceil(256), tt), 256, &mut args![d, sa, ya, h, k, add, ss, ys, one_f]))
                    && dn.is_none_or(|(l, (a, bt, sc, r))| {
                        let (ua, us, sp, as_) = (l.u.a, st(l.u), l.str.a, k * inter);
                        let (a, bt, sc) = (a.a, bt.a, sc.a);
                        be.launch3(l.down, (r, k, tt), 128, &mut args![a, actf, ua, sa, inter, r, inter, as_, us, ss])
                            && be.launch3(
                                l.up,
                                (h.div_ceil(256), 1, tt),
                                256,
                                &mut args![ua, bt, sc, sp, sa, ya, h, r, k, us, ss, ys],
                            )
                    }),
            );
        }
        Some(
            (!first_gu
                || (be.launch(
                    m.group,
                    (1, 1),
                    1024,
                    &mut args![sa, ss, tt, k, n_exp, bm, list, tiles_all, per, stride],
                ) && be.launch(
                    pf.half,
                    ((h / 2).div_ceil(256).min(8), tt),
                    256,
                    &mut args![xa, h, xs, xh, flag, one_f, no_top],
                )))
                && (!do_gu
                    || if gelu == 3 {
                        // (Squared ReLU: the gate rows alone.)
                        gu(tab_g, raw, inter)
                    } else if tab_u == tab_g {
                        // The fused gate / up matrix: its 2 inter rows at once.
                        gu(tab_g, raw, 2 * inter)
                    } else {
                        gu(tab_g, raw, inter) && gu(tab_u, raw + 4 * inter as u64, inter)
                    })
                && (!first_dn
                    || be.launch(
                        m.glu,
                        (inter.div_ceil(256), tt * k),
                        256,
                        &mut args![raw, acth, actf, inter, gelu, flag, sc, top],
                    ))
                && (!do_dn || be.launch(gxd, (h.div_ceil(128), maxt), 256, &mut args![tab_d, pd, list, tiles, one]))
                && (!last_dn || be.launch(m.comb, (h.div_ceil(256), tt), 256, &mut args![d, sa, ya, h, k, add, ss, ys, inv]))
                && dn.is_none_or(|(l, (a, bt, sc, r))| {
                    // As `launch_gx`'s: u from each slot's activations, then the weighted updates.
                    let (ua, us, sp, as_) = (l.u.a, st(l.u), l.str.a, k * inter);
                    let (a, bt, sc) = (a.a, bt.a, sc.a);
                    be.launch3(l.down, (r, k, tt), 128, &mut args![a, actf, ua, sa, inter, r, inter, as_, us, ss])
                        && be.launch3(
                            l.up,
                            (h.div_ceil(256), 1, tt),
                            256,
                            &mut args![ua, bt, sc, sp, sa, ya, h, r, k, us, ss, ys],
                        )
                }),
        )
    }

    /// Whether the op launching writes the input (`out`, `n` floats a row) of a fast GEMM right
    /// after it, which then takes its f16 rows from it (fast prefill plans; the GEMM over at
    /// least [`gemm_min`] rows).
    fn feeds_gemm(&self, pf: &PfFuncs, out: u64, n: u32, t: usize) -> bool {
        !pf.norm_h.is_null() && t >= gemm_min() && n <= pf.xh_n && self.xh_next.get() == (out, n)
    }

    /// The int8 GEMM of a prefill plan over the step's `tt` rows of `x` (`gemmq_K`; with `w2` the
    /// gate / up pair and its activation, `gemmqp_K`, `mode` then 0 SiLU, 1 GELU): the rows
    /// rounded to int8 per block of 32 once (as the decode plans' int8 matvecs round them, kept
    /// for the GEMMs that follow over the same x), then stream-K in one launch. None for a
    /// format without the kernels.
    #[allow(clippy::too_many_arguments)]
    fn launch_gemmq(
        &self,
        pf: &PfFuncs,
        k: &super::GgKernels,
        w: Wg,
        w2: Option<Wg>,
        x: P,
        y: P,
        n_out: u32,
        n_in: u32,
        mode: u32,
        tt: u32,
    ) -> Option<bool> {
        let be = self.be;
        let (f, g, threads, shm) = super::gemmq_launch(k, w2.is_some(), n_out, tt, n_in)?;
        let (xa, xs, flag, fix) = (x.a, (x.ts / 4) as u32, pf.flag, pf.fix);
        let key = (xa, xs, n_in, tt);
        let (np, (qs, ds)) = (self.dense_planes(), self.q8p);
        let fresh = self.q8_last.get() == key && self.q8_np.get() >= np;
        // (Rows the pair before rounded in its epilogue are in `q8y`.)
        let in_y = fresh && self.q8_y.get();
        let (xq, xd) = if in_y { self.q8y } else { self.q8x };
        self.q8_last.set(key);
        self.q8_y.set(in_y);
        if !fresh {
            self.q8_np.set(np);
        }
        // A pair whose output the next op, an int8 GEMM, takes as its input: its outputs rounded
        // in its epilogue too, into `q8y`, the rows marked as made for that GEMM.
        let (oq, od) = match (w2, self.ops.get(self.cur_op.get() + 1)) {
            (
                Some(_),
                Some(&COp::Gmv {
                    k: nk,
                    x: nx,
                    n_in: nn,
                    w2: None,
                    n_out: no,
                    ..
                }),
            ) if np == 1
                && !in_y
                && self.q8y.0 != 0
                && nx.a == y.a
                && nx.ts == y.ts
                && nn == n_out
                && n_out.is_multiple_of(32)
                && no > PF_MV_MAX_OUT
                && nk.i8()
                && super::gemmq_pair_rounds(super::gemmq_tile_for(true, n_out, tt, n_in)) =>
            {
                self.q8y
            }
            _ => (0, 0),
        };
        // Plane `pl` of the rows: the first stores (or adds, as `mode` says), the others add.
        let p = |pl: u32| super::GemmQ {
            xq: xq + pl as u64 * qs,
            xd: xd + 8 * pl as u64 * ds,
            y: y.a,
            st: pf.qst,
            flag,
            n_in,
            n_out,
            rows: tt,
            ys: (y.ts / 4) as u32,
            mode: if pl == 0 { mode } else { 1 },
            seq: super::gemmq_seq(),
            oq,
            od,
        };
        let grid = ((n_in / 32).div_ceil(8), tt);
        if np > 1 {
            // (A pair's activation takes the planes' sum: the plans build none with planes.)
            if w2.is_some() || k.dq8_p.is_null() {
                return None;
            }
            return Some(
                (fresh || be.launch(k.dq8_p, grid, 256, &mut args![xa, n_in, xs, xq, xd, flag, np, qs, ds]))
                    && (0..np).all(|pl| {
                        let p = p(pl);
                        be.launch_shm(f, (g, 1, 1), threads, shm, &mut args![w, p, fix])
                    }),
            );
        }
        let p = p(0);
        let ok = (fresh || be.launch(k.dq8_t, grid, 256, &mut args![xa, n_in, xs, xq, xd, flag]))
            && match w2 {
                Some(w2) => be.launch_shm(f, (g, 1, 1), threads, shm, &mut args![w, w2, p, fix]),
                None => be.launch_shm(f, (g, 1, 1), threads, shm, &mut args![w, p, fix]),
            };
        if oq != 0 {
            self.q8_last.set((y.a, (y.ts / 4) as u32, n_out, tt));
            self.q8_y.set(true);
            self.q8_np.set(1);
            self.q8_made.set(true);
        }
        Some(ok)
    }

    // Qwen4's gate is temporary, consumed only by the following HcPre.
    // Keep the separate path for other layouts, intervening LoRA updates,
    // multiple activation planes, or a nonstandard Stream-K partition.
    fn launch_hc_read(&self, op: &COp, next: &COp, t: usize) -> Option<bool> {
        let COp::Gmv {
            k,
            w,
            w2: None,
            x,
            y,
            n_out: 8192,
            n_in: 256,
            mode: 0,
        } = *op
        else {
            return None;
        };
        let COp::Ew {
            a,
            b: xn,
            out,
            n: 2048,
            kind: 4,
            p: [4.0, 0.25, _],
            ..
        } = *next
        else {
            return None;
        };
        let pf = self.pf.as_ref()?;
        if k.gemmq_hc.is_null()
            || !k.i8()
            || !pf.epi_q8
            || pf.qst == 0
            || self.dense_planes() != 1
            || t < gemm_min().max(256)
            || t > 65535
            || a != y
            || w.rb != 272
            || !w.q.is_multiple_of(4)
            || x.ts < 256 * 4
            || xn.ts < 8192 * 4
            || out.ts < 2048 * 4
            || !(xn.a | xn.ts | out.a | out.ts).is_multiple_of(8)
            || (xn.a < out.at(t - 1) + 2048 * 4 && out.a < xn.at(t - 1) + 8192 * 4)
        {
            return None;
        }
        let tt = t as u32;
        let tile = super::gemmq_tile_for(false, 8192, tt, 256);
        let (_, bm, bn, _, ks, _) = super::GEMMQ_TILES[tile];
        let (_, blocks, _, _) = super::gemmq_launch_on(&k, false, tile, 8192, tt, 256)?;
        if ks != 0 || bn != 128 || !bm.is_multiple_of(64) || !blocks.is_multiple_of(4) || blocks > 64 {
            return None;
        }
        let (xq, xd) = self.q8x;
        let (xa, xs, flag) = (x.a, (x.ts / 4) as u32, pf.flag);
        let (na, ns) = (xn.a, (xn.ts / 4) as u32);
        let p = super::GemmQ {
            xq,
            xd,
            y: out.a,
            rows: tt,
            ys: (out.ts / 4) as u32,
            ..Default::default()
        };
        // The elementwise op ends any run of matvecs sharing input rows.
        self.q8_last.set(Default::default());
        self.q8_y.set(false);
        self.xh_last.set(Default::default());
        Some(
            self.be.launch(k.dq8_t, (1, tt), 256, &mut args![xa, 256u32, xs, xq, xd, flag])
                && self
                    .be
                    .launch(k.gemmq_hc, (128, tt.div_ceil(64)), 128, &mut args![w, p, na, ns, bm, blocks]),
        )
    }

    // A prompt's HcPost followed immediately by the grouped stream
    // norms. Only use this where the original launches also operate on
    // all tokens at once, with independent rows and no intervening load.
    fn launch_hc_norm(&self, op: &COp, next: &COp, after: Option<&COp>, t: usize) -> Option<bool> {
        let pf = self.pf.as_ref()?;
        let COp::Ew {
            a: y,
            b: inj,
            out: x,
            n: 8192,
            kind: 5,
            p: [2048.0, 0.25, _],
            ..
        } = *op
        else {
            return None;
        };
        let COp::Norm {
            x: nx,
            out,
            w,
            p,
            rows: 4,
            threads: 1024,
            ..
        } = *next
        else {
            return None;
        };
        // A norm may otherwise reuse a buffer HcPost has finished
        // reading. In the fused launch the four streams run concurrently.
        let separate = |a: P, n: u64| out.at(t - 1) + 8192 * 4 <= a.a || a.at(t - 1) + n * 4 <= out.a;
        if nx != x
            || p.n != 2048
            || p.has_w != 1
            || p.add != 0
            || p.pre != 1.0
            || p.x_stride != p.n
            || p.o_stride != p.n
            || p.w_stride != p.n
            || y.ts < 2048 * 4
            || inj.ts < 4 * 4
            || x.ts < 8192 * 4
            || out.ts < 8192 * 4
            || !separate(x, 8192)
            || !separate(y, 2048)
            || !separate(inj, 4)
        {
            return None;
        }
        let tt = t as u32;
        let st = |v: P| (v.ts / 4) as u32;
        let (ys, is, xs, os) = (st(y), st(inj), st(x), st(out));
        // As in launch_gemmq, round only the rows the next int8 GEMM
        // consumes. The inject projection may then reuse those same rows.
        let (q, d) = match after {
            Some(&COp::Gmv {
                k,
                x,
                n_in: 8192,
                n_out,
                w2: None,
                ..
            }) if x == out && pf.qst != 0 && self.planes == 1 && k.i8() && n_out > PF_MV_MAX_OUT && t >= gemm_min() && pf.epi_q8 => {
                self.q8_last.set((out.a, os, 8192, tt));
                self.q8_np.set(1);
                self.q8x
            }
            _ => (0, 0),
        };
        let (y, inj, x, out, w, eps, flag) = (y.a, inj.a, x.a, out.a, w.a, p.eps, pf.flag);
        Some(self.be.launch(
            pf.hc_norm,
            (4, tt),
            1024,
            &mut args![y, inj, x, out, w, eps, ys, is, xs, os, q, d, flag],
        ))
    }

    /// A prefill plan's launch of `op` over the step's `t` tokens at once; None for the ops
    /// without such a kernel (they run token by token).
    fn launch_pf(&self, pf: &PfFuncs, op: &COp, slot: &CudaSlot, t: usize) -> Option<bool> {
        let be = self.be;
        let tt = t as u32;
        let st = |p: P| (p.ts / 4) as u32;
        Some(match *op {
            // A gate / up pair of one format: both products and the activation in one launch of
            // the int8 GEMM (plans with it only: `build_plan_mode`).
            COp::Gmv {
                k,
                w,
                w2: Some(w2),
                x,
                y,
                n_out,
                n_in,
                mode,
            } if t >= gemm_min() && pf.qst != 0 => self.launch_gemmq(pf, &k, w, Some(w2), x, y, n_out, n_in, mode, tt)?,
            COp::Gmv {
                k,
                w,
                w2: None,
                x,
                y,
                n_out,
                n_in,
                mode,
            } if t >= gemm_min() && n_out > PF_MV_MAX_OUT => {
                let (xa, xs, flag) = (x.a, st(x), pf.flag);
                if pf.qst != 0
                    && k.i8()
                    && !(self.dense_planes() > 1 && planes_dense_exact(self.pf_i8))
                    && let Some(ok) = self.launch_gemmq(pf, &k, w, None, x, y, n_out, n_in, mode, tt)
                {
                    return Some(ok);
                }
                // (With planes a format without the int8 GEMM takes the exact one below: the
                // f16 GEMM rounds the weights' values as well as the rows.)
                if !pf.half.is_null() && self.dense_planes() == 1 {
                    // The fast GEMM: the rows as f16 once (times the input's scale, which the
                    // outputs undo), then 128 x 128 tiles.
                    let xh = pf.xh;
                    let p = super::GemmH {
                        xh,
                        y: y.a,
                        n_in,
                        n_out,
                        rows: tt,
                        xs: n_in,
                        ys: st(y),
                        mode,
                    };
                    let key = (xa, xs, n_in, tt);
                    let fresh = self.xh_last.get() == key;
                    self.xh_last.set(key);
                    let (sc, top) = (self.rscale_of(self.cur_op.get()), self.top_of(pf, self.cur_op.get()));
                    if !fresh {
                        self.xh_scale.set(sc);
                    }
                    let mut w = w;
                    // (1 / 1 leaves the factor's bits: a GEMM whose input stays in range is
                    // unchanged.)
                    w.f /= self.xh_scale.get();
                    return Some(
                        (fresh
                            || be.launch(
                                pf.half,
                                ((n_in / 2).div_ceil(256).min(8), tt),
                                256,
                                &mut args![xa, n_in, xs, xh, flag, sc, top],
                            ))
                            && if let Some((f, g, threads, bm, bn, shm)) = super::gemmh_stream_k(&k, n_out, tt, n_in, w.rb) {
                                let fix = pf.fix;
                                be.launch_shm(f, (g, 1, 1), threads, shm, &mut args![w, p, fix])
                                    && be.launch(k.gemmhk_fix, (g, bm * bn / 1024), 256, &mut args![p, fix, bm, bn])
                            } else {
                                let (f, bm, bn) = super::gemmh_tile(&k, n_out, tt);
                                be.launch(f, (n_out.div_ceil(bn), tt.div_ceil(bm)), 256, &mut args![w, p])
                            },
                    );
                }
                if !be.launch(pf.guard, (n_in.div_ceil(256).min(8), tt), 256, &mut args![xa, n_in, xs, flag]) {
                    return Some(false);
                }
                let p = GemmP {
                    x: x.a,
                    y: y.a,
                    n_in,
                    n_out,
                    rows: tt,
                    xs: st(x),
                    ys: st(y),
                    mode,
                    ..GemmP::default()
                };
                be.gemm_gg_p(k, w, p)
            }
            COp::Norm {
                f,
                x,
                out,
                w,
                mut p,
                rows: 1,
                threads,
            } => {
                // A row per token.
                (p.x_stride, p.o_stride) = (st(x), st(out));
                let (x, out, w) = (x.a, out.a, w.a);
                if self.feeds_gemm(pf, out, p.n, t) {
                    let (xh, flag) = (pf.xh, pf.flag);
                    // The f16 rows the GEMM's `dhalf_t` would make (`xh_last`'s key as its).
                    self.xh_last.set((out, p.o_stride, p.n, tt));
                    let next = self.cur_op.get() + 1;
                    let (sc, top) = (self.rscale_of(next), self.top_of(pf, next));
                    self.xh_scale.set(sc);
                    be.launch(pf.norm_h, (tt, 1), threads, &mut args![x, out, w, p, xh, flag, sc, top])
                } else {
                    be.launch(f, (tt, 1), threads, &mut args![x, out, w, p])
                }
            }
            COp::Glu { g, u, out, n, gelu, .. } => {
                let (ga, ua, oa, gs, us, os) = (g.a, u.a, out.a, st(g), st(u), st(out));
                if self.feeds_gemm(pf, oa, n, t) {
                    let (xh, flag) = (pf.xh, pf.flag);
                    self.xh_last.set((oa, os, n, tt));
                    let next = self.cur_op.get() + 1;
                    let (sc, top) = (self.rscale_of(next), self.top_of(pf, next));
                    self.xh_scale.set(sc);
                    be.launch(
                        pf.glu_h,
                        (n.div_ceil(256), tt),
                        256,
                        &mut args![ga, ua, oa, n, gelu, gs, us, os, xh, flag, sc, top],
                    )
                } else {
                    be.launch(pf.glu, (n.div_ceil(256), tt), 256, &mut args![ga, ua, oa, n, gelu, gs, us, os])
                }
            }
            COp::Ew { a, b, out, n, kind, p, .. } => {
                let (aa, ba, oa, sa, sb, so) = (a.a, b.a, out.a, st(a), st(b), st(out));
                if kind == 8 && self.feeds_gemm(pf, oa, n, t) {
                    let (xh, flag) = (pf.xh, pf.flag);
                    self.xh_last.set((oa, so, n, tt));
                    let next = self.cur_op.get() + 1;
                    let (sc, top) = (self.rscale_of(next), self.top_of(pf, next));
                    self.xh_scale.set(sc);
                    return Some(be.launch(
                        pf.nvfp4_h,
                        (n.div_ceil(256), tt),
                        256,
                        &mut args![aa, oa, n, p[0], sa, so, xh, flag, sc, top],
                    ));
                }
                be.launch(
                    pf.ew,
                    (n.div_ceil(256), tt),
                    256,
                    &mut args![aa, ba, oa, n, kind, p[0], p[1], p[2], sa, sb, so],
                )
            }
            COp::QkRope {
                qkv,
                qo,
                kv,
                kout,
                vout,
                qn,
                kn,
                cs,
                p,
                ..
            } => {
                let (kc, vc) = slot.kv.get(kv).map_or((0, 0), |m| (m.k, m.v));
                let (qa, oa, ko, vo, qn, kn, cs, sp, qs, os) = (qkv.a, qo.a, kout.a, vout.a, qn.a, kn.a, cs.a, self.sp, st(qkv), st(qo));
                be.launch(
                    pf.qk,
                    (p.nh + 2 * p.nkv, tt),
                    p.hd,
                    &mut args![qa, oa, kc, vc, ko, vo, qn, kn, cs, sp, p, qs, os],
                )
            }
            COp::Attn {
                fa,
                fs,
                mask,
                q,
                out,
                kv,
                gate,
                p,
                idx,
                ..
            } if !fs.is_null() && p.block == 4 && {
                // The step's selections fit the bits' room at `part` (one word per 32 blocks a
                // token).
                let r = p.window as usize;
                let mw = (slot.kv[kv].synced + t).div_ceil(r).div_ceil(32);
                t * mw * 4 <= self.part_bytes
            } =>
            {
                let m = &slot.kv[kv];
                let (qa, oa, ga, sp, qs, os, gs, is) = (q.a, out.a, gate.a, self.sp, st(q), st(out), st(gate), st(idx));
                let (r, top) = (p.window, p._q);
                // Causal while the last token's complete blocks fit the budget (`qsa_pick`).
                let dense = (m.synced + t) / r as usize <= top as usize;
                let pd = AttnP {
                    window: 0,
                    block: 0,
                    _q: 0,
                    ..p
                };
                if dense {
                    be.launch(
                        fa,
                        (tt.div_ceil(64), p.nh),
                        128,
                        &mut args![qa, m.k, m.v, oa, ga, sp, pd, tt, qs, os, gs],
                    )
                } else {
                    let (msk, rsh) = (self.part, r.trailing_zeros());
                    let mw = ((m.synced + t).div_ceil(r as usize).div_ceil(32)) as u32;
                    let ia = idx.a;
                    be.launch(mask, (tt, 1), 256, &mut args![ia, sp, msk, top, rsh, is, mw])
                        && be.launch(
                            fs,
                            (tt.div_ceil(64), p.nh),
                            128,
                            &mut args![qa, m.k, m.v, oa, ga, sp, pd, tt, qs, os, gs, msk, mw, rsh],
                        )
                }
            }
            COp::Attn {
                fa,
                fa2,
                fa2_from,
                q,
                out,
                kv,
                gate,
                p,
                hd,
                ..
            } if !fa.is_null() && p.block == 0 => {
                let m = &slot.kv[kv];
                let (qa, oa, ga, sp, qs, os, gs) = (q.a, out.a, gate.a, self.sp, st(q), st(out), st(gate));
                // During a step the device cache holds the positions before it (`synced`).
                if !fa2.is_null() && m.synced + t >= fa2_from {
                    // The group's heads per block, 128 query rows: longer steps and head
                    // dimension 64 (measured: Qwen3-8B 512 tokens after 1536 110 -> 91 us).
                    let hb = crate::cuda::dfattn2_heads(p.nh as usize, p.nkv as usize);
                    be.launch_shm(
                        fa2,
                        (tt.div_ceil(128 / hb), p.nh / hb, 1),
                        256,
                        crate::cuda::dfattn2_shmem(hd as usize),
                        &mut args![qa, m.k, m.v, oa, ga, sp, p, tt, qs, os, gs, hb],
                    )
                } else if crate::cuda::dfattn_shmem(hd as usize) != 0 {
                    be.launch_shm(
                        fa,
                        (tt.div_ceil(64), p.nh, 1),
                        128,
                        crate::cuda::dfattn_shmem(hd as usize),
                        &mut args![qa, m.k, m.v, oa, ga, sp, p, tt, qs, os, gs],
                    )
                } else {
                    // 64 queries of a head per block.
                    be.launch(
                        fa,
                        (tt.div_ceil(64), p.nh),
                        128,
                        &mut args![qa, m.k, m.v, oa, ga, sp, p, tt, qs, os, gs],
                    )
                }
            }
            COp::Attn {
                ft,
                q,
                out,
                kv,
                gate,
                p,
                grp,
                hd,
                idx,
                ..
            } if !ft.is_null() && (p.block == 0 || p.block == 4) => {
                let m = &slot.kv[kv];
                let (qs, os, gs, is, part) = (st(q), st(out), st(gate), st(idx), self.part);
                (0..t).step_by(PF_ATTN).all(|j0| {
                    let nb = (t - j0).min(PF_ATTN) as u32;
                    let (qa, oa, ga, sp) = (q.at(j0), out.at(j0), gate.at(j0), self.sp + 16 * j0 as u64);
                    (if p.block == 4 {
                        // QSA's sparse attention over each token's selected blocks.
                        let ia = idx.at(j0);
                        be.launch3(
                            ft,
                            (p.nh / grp, p.splits, nb),
                            256,
                            &mut args![qa, m.k, m.v, oa, ga, part, sp, p, ia, qs, os, gs, is],
                        )
                    } else {
                        be.launch3(
                            ft,
                            (p.nh / grp, p.splits, nb),
                            256,
                            &mut args![qa, m.k, m.v, oa, ga, part, sp, p, qs, os, gs],
                        )
                    }) && be.launch(pf.combine, (p.nh, nb), 256, &mut args![part, oa, ga, sp, p, hd, os, gs])
                })
            }
            COp::QsaKey {
                k,
                kv,
                kout,
                vout,
                w,
                cs,
                p,
                ..
            } => {
                let (m, sp) = (&slot.kv[kv], self.sp);
                let (ka, kc, vc, ko, vo, wa, ca, ks, os, css) = (k.a, m.k, m.v, kout.a, vout.a, w.a, cs.a, st(k), st(kout), st(cs));
                be.launch(pf.qkey, (1, tt), p.d, &mut args![ka, kc, vc, ko, vo, wa, ca, sp, p, ks, os, css])
            }
            COp::QsaSel {
                score_t,
                q,
                kv,
                w,
                cs,
                scores,
                sel,
                p,
                blocks,
                ..
            } => {
                // As in AttendSel, the cache is synced through the start
                // of this prompt step. Multi-token prefill is not recorded
                // as a graph, so the launch sizes may follow the context.
                let m = &slot.kv[kv];
                let (top, r) = (p.top, p.r);
                let room = self.tokens * st(scores) as usize;
                let Some((stride, rows)) = qsa_rows(m.synced + t, r as usize, top as usize, room) else {
                    return Some(true);
                };
                let grid = stride.div_ceil(256) as u32;
                if rows == 0 || grid > blocks {
                    return Some(false);
                }
                let (qs, ss, css, ls) = (st(q), stride as u32, st(cs), st(sel));
                let (vc, wa, sa) = (m.v, w.a, scores.a);
                (0..t).step_by(rows).all(|j| {
                    let count = rows.min(t - j) as u32;
                    let (qa, ca, sp, la) = (q.at(j), cs.at(j), self.sp + (16 * j) as u64, sel.at(j));
                    let ok = if p.nh == 4 && p.d == 128 && count >= 32 {
                        let keys = ss / 64;
                        be.launch(
                            pf.qscore_tile,
                            (keys, count.div_ceil(16)),
                            512,
                            &mut args![qa, vc, wa, sa, ca, sp, p, qs, ss, css, count],
                        )
                    } else {
                        be.launch(score_t, (grid, count), 256, &mut args![qa, vc, wa, sa, ca, sp, p, qs, ss, css])
                    };
                    // More concurrent queries until a thread scans over 16 keys.
                    let threads = if ss <= 8192 { 512 } else { 1024 };
                    ok && be.launch(pf.qtopk, (count, 1), threads, &mut args![sa, la, sp, top, r, ss, ls])
                })
            }
            COp::PleGate { k, q, v, out, n, hc, .. } => {
                let (ka, qa, va, oa, ks, qs, vs, os) = (k.a, q.a, v.a, out.a, st(k), st(q), st(v), st(out));
                be.launch(pf.ple, (hc, tt), 256, &mut args![ka, qa, va, oa, n, ks, qs, vs, os])
            }
            COp::Norm {
                x,
                out,
                w,
                p,
                rows,
                threads,
                ..
            } if rows > 1 => {
                // Rows (heads) of each token: grid (rows, tokens), rows `p.x_stride` apart.
                let (xa, oa, wa, xts, ots) = (x.a, out.a, w.a, st(x), st(out));
                be.launch(pf.norm_rt, (rows, tt), threads, &mut args![xa, oa, wa, p, xts, ots])
            }
            COp::AddNorm {
                y,
                x,
                out,
                wy,
                wn,
                n,
                eps,
                scale,
                has_next,
                threads,
                ..
            } => {
                let (ya, xa, oa, wy, wn, ys, xs, os) = (y.a, x.a, out.a, wy.a, wn.a, st(y), st(x), st(out));
                be.launch(
                    pf.add_norm,
                    (tt, 1),
                    threads,
                    &mut args![ya, xa, oa, wy, wn, n, eps, scale, has_next, ys, xs, os],
                )
            }
            COp::GdnConv {
                x,
                out,
                state,
                w,
                dim,
                kc,
                par,
                bias,
                ..
            } => {
                let (xa, oa, sa, w, xs, os, bias) = (x.a, out.a, slot.state(state), w.a, st(x), st(out), bias.a);
                if par {
                    be.launch(
                        pf.conv_p,
                        (dim.div_ceil(256), tt),
                        256,
                        &mut args![xa, oa, sa, w, dim, kc, xs, os, bias],
                    ) && be.launch(pf.conv_st, (dim.div_ceil(256), 1), 256, &mut args![xa, sa, dim, kc, tt, xs])
                } else {
                    be.launch(
                        pf.conv,
                        (dim.div_ceil(256), 1),
                        256,
                        &mut args![xa, oa, sa, w, dim, kc, tt, xs, os, bias],
                    )
                }
            }
            COp::Mamba2 {
                f,
                xbc,
                z,
                dt,
                out,
                state,
                cst,
                p,
            } => {
                let (xa, za, da, oa, sa, cst) = (xbc.a, z.a, dt.a, out.a, slot.state(state), cst.a);
                let (xs, zs, ds, os) = (st(xbc), st(z), st(dt), st(out));
                be.launch(
                    f,
                    (p.nh, p.hd.div_ceil(8)),
                    256,
                    &mut args![xa, za, da, oa, sa, cst, p, tt, xs, zs, ds, os],
                )
            }
            COp::GdnRule {
                c,
                z,
                b,
                a,
                out,
                state,
                cst,
                p,
                threads,
                seq,
                seq_warp,
                seq_blocks,
                chunk,
                chunk_jw,
                ..
            } => {
                let (ca, za, ba, aa, oa, sa, cst) = (c.a, z.a, b.a, a.a, out.a, slot.state(state), cst.a);
                let (cs, zs, bs, as_, os) = (st(c), st(z), st(b), st(a), st(out));
                if !seq.is_null() {
                    let (sc, ss) = pf.gdn;
                    return Some(
                        be.launch(pf.rule_qk, (p.nk, tt), p.hdk, &mut args![ca, sc, p, cs, ss])
                            && be.launch(
                                pf.rule_bd,
                                (tt, 1),
                                p.nv.next_multiple_of(32),
                                &mut args![ba, aa, sc, cst, p, bs, as_, ss],
                            )
                            && if !chunk[0].is_null() {
                                be.launch(
                                    chunk[0],
                                    (tt.div_ceil(GDN_C as u32), p.nv),
                                    256,
                                    &mut args![ca, aa, sc, oa, cst, p, tt, cs, as_, ss, os],
                                ) && be.launch_shm(
                                    chunk[1],
                                    (p.hdv.div_ceil(chunk_jw), p.nv, 1),
                                    8 * chunk_jw,
                                    gdn_cb_shmem(p.hdk, chunk_jw),
                                    &mut args![sc, oa, sa, p, tt, ss, os],
                                )
                            } else if seq_blocks > 0 {
                                be.launch(
                                    seq,
                                    (p.nv, seq_blocks),
                                    threads / seq_blocks,
                                    &mut args![ca, sc, oa, sa, p, tt, cs, ss, os],
                                )
                            } else if seq_warp {
                                be.launch(seq, (p.hdv.div_ceil(4), p.nv), 128, &mut args![ca, sc, oa, sa, p, tt, cs, ss, os])
                            } else {
                                be.launch(seq, (p.nv, 1), p.hdv, &mut args![ca, sc, oa, sa, p, tt, cs, ss, os])
                            }
                            && be.launch(pf.rule_out, (p.nv, tt), p.hdv, &mut args![za, oa, cst, p, zs, os]),
                    );
                }
                be.launch(
                    if threads > 512 { pf.rule1k } else { pf.rule },
                    (p.nv, 1),
                    threads,
                    &mut args![ca, za, ba, aa, oa, sa, cst, p, tt, cs, zs, bs, as_, os],
                )
            }
            COp::Topk {
                logits,
                sel,
                n,
                k,
                scale,
                mode,
                ..
            } => {
                // Every token's top-k in one launch (each token's the one-token kernel's).
                let (la, sa, ls, ss, sc) = (logits.a, sel.a, st(logits), st(sel), scale.a);
                be.launch(pf.topk, (tt, 1), n.next_multiple_of(32), &mut args![la, sa, n, k, mode, sc, ls, ss])
            }
            COp::Mv {
                f,
                w,
                w2,
                x,
                y,
                n_out,
                n_in,
                mode,
                gate,
                ..
            } if f == pf.mv_f32 => {
                // A router: every token's matvec in one launch (each token's sums the one-token
                // kernel's).
                let (xa, ya, ga, xs, ys, gs) = (x.a, y.a, gate.a, st(x), st(y), st(gate));
                be.launch(
                    pf.mv_f32t,
                    (n_out.div_ceil(32), tt.div_ceil(8)),
                    256,
                    &mut args![w, w2, xa, xs, ya, ys, n_out, n_in, mode, ga, gs, tt],
                )
            }
            COp::QaFix {
                sum,
                fix,
                x,
                y,
                off,
                n_out,
                gpr,
                group,
            } => {
                let (xa, ya, xs, ys, s) = (x.a, y.a, st(x), st(y), pf.qa);
                be.launch(sum, (gpr, tt), 256, &mut args![xa, xs, s, group, gpr])
                    && be.launch(
                        fix,
                        (n_out.div_ceil(256), tt.div_ceil(16)),
                        256,
                        &mut args![s, ya, ys, off, n_out, gpr, tt],
                    )
            }
            _ => return None,
        })
    }

    /// A `Gmv3`: the int8 kernel over the three at once, or (int8 off) each with `mv_K`.
    #[allow(clippy::too_many_arguments)]
    fn launch_gmv3(
        &self,
        k: &super::GgKernels,
        w: [Wg; 3],
        x: u64,
        xs: u32,
        y: [u64; 3],
        ys: [u32; 3],
        n: [u32; 3],
        n_in: u32,
        t: u32,
    ) -> bool {
        let be = self.be;
        if !self.mvq_on(k) || (self.planes > 1 && k.mvq3s.is_null()) {
            return (0..3).filter(|&i| n[i] > 0).all(|i| {
                let (wi, yi, ni, ysi) = (w[i], y[i], n[i], ys[i]);
                if t > 1 && k.mvft_on && !k.mvft.is_null() && mvqt_on() {
                    // One sweep of the weights for up to `MVQT` tokens, the same bits.
                    return (0..t).step_by(super::MVQT as usize).all(|j0| {
                        let nt = (t - j0).min(super::MVQT);
                        let (x, yi, mode) = (x + 4 * (j0 * xs) as u64, yi + 4 * (j0 * ysi) as u64, 0u32);
                        be.launch(
                            k.mvft,
                            (ni.div_ceil(k.mv_block), 1),
                            k.mv_threads,
                            &mut args![wi, x, yi, n_in, ni, xs, ysi, mode, nt],
                        )
                    });
                }
                be.launch(
                    k.mv,
                    (ni.div_ceil(k.mv_block), t),
                    k.mv_threads,
                    &mut args![wi, x, yi, n_in, ni, xs, ysi, 0u32],
                )
            });
        }
        let (xq, xd) = self.q8x;
        let rows = k.mv_threads / 32;
        let key = (x, xs, n_in, t);
        let fresh = self.q8_last.get() == key && self.q8_np.get() >= self.planes;
        // (Rows the pair before rounded in its epilogue are in `q8y`.)
        let in_y = fresh && self.q8_y.get();
        let (xq, xd) = if in_y { self.q8y } else { (xq, xd) };
        self.q8_last.set(key);
        self.q8_y.set(in_y);
        self.q8_np.set(self.planes);
        let blocks: u32 = n.iter().map(|&m| m.div_ceil(rows)).sum();
        // (The sweeps' blocks: `mvqt_rows` rows a warp.)
        let blocks_t: u32 = n.iter().map(|&m| m.div_ceil(rows * k.mvqt_rows)).sum();
        let ([w0, w1, w2], [y0, y1, y2], [n0, n1, n2], [s0, s1, s2]) = (w, y, n, ys);
        if self.planes > 1 {
            let (np, (qs, ds), no_flag) = (self.planes, self.q8p, 0u64);
            // Above eight tokens the two-token grid is faster.
            let mixer = t <= super::MVQT && np == 3 && n_in == 8192 && !k.mvq3s4.is_null() && k.mvqt_rows == 1 && blocks_t <= super::sms();
            return (fresh
                || be.launch(
                    k.dq8_p,
                    ((n_in / 32).div_ceil(8), t),
                    256,
                    &mut args![x, n_in, xs, xq, xd, no_flag, np, qs, ds],
                ))
                && if (t > 1 || mixer) && !k.mvq3st.is_null() && mvqt_on() {
                    let step = k.mvqst_step(t, np, n_in, &w);
                    (0..t).step_by(step as usize).all(|j0| {
                        let nt = (t - j0).min(step);
                        let (xq, xd) = (xq + (j0 * n_in) as u64, xd + (j0 * (n_in / 32) * 8) as u64);
                        let at = |y: u64, s: u32| y + 4 * (j0 * s) as u64;
                        let (y0, y1, y2) = (at(y0, s0), at(y1, s1), at(y2, s2));
                        // Use smaller blocks when even all the joined
                        // projections leave SMs idle on GB10.
                        let (f3, gx, gy, th) = if mixer {
                            (k.mvq3s4, n.iter().map(|m| m.div_ceil(2)).sum(), nt.div_ceil(4), 64)
                        } else if !k.mvq3s2.is_null()
                            && nt >= 3
                            && blocks_t <= super::sms()
                            && (2048..=8192).contains(&n_in)
                            && k.mvqt_rows == 1
                        {
                            (k.mvq3s2, blocks_t, nt.div_ceil(2), k.mv_threads)
                        } else {
                            let (f3, rb, th) = k.mvqst_pick(nt, np, n_in, &w);
                            (f3, n.iter().map(|&m| m.div_ceil(rb)).sum(), 1, th)
                        };
                        be.launch(
                            f3,
                            (gx, gy),
                            th,
                            &mut args![w0, w1, w2, xq, xd, y0, y1, y2, n_in, n0, n1, n2, s0, s1, s2, np, qs, ds, nt],
                        )
                    })
                } else {
                    let nt = 1u32;
                    be.launch(
                        k.mvq3s,
                        (blocks, t),
                        k.mv_threads,
                        &mut args![w0, w1, w2, xq, xd, y0, y1, y2, n_in, n0, n1, n2, s0, s1, s2, np, qs, ds, nt],
                    )
                };
        }
        if !(fresh || be.launch(k.dq8_x, ((n_in / 32).div_ceil(8), t), 256, &mut args![x, n_in, xs, xq, xd])) {
            return false;
        }
        if t > 1 && !k.mvq3t.is_null() && mvqt_on() {
            if let Some(f) = k.single_plane_mma(t, n_in, &[w0, w1, w2]) {
                let blocks = n0.div_ceil(16) + n1.div_ceil(16) + n2.div_ceil(16);
                return be.launch(
                    f,
                    (blocks, 1),
                    256,
                    &mut args![w0, w1, w2, xq, xd, y0, y1, y2, n_in, n0, n1, n2, s0, s1, s2, t],
                );
            }
            let wide = (9..=32).contains(&t) && !k.mvq3t16.is_null();
            let (step, kernel) = if wide { (16, k.mvq3t16) } else { (super::MVQT, k.mvq3t) };
            return (0..t).step_by(step as usize).all(|j0| {
                let nt = (t - j0).min(step);
                let (xq, xd) = (xq + (j0 * n_in) as u64, xd + (j0 * (n_in / 32) * 8) as u64);
                let at = |y: u64, s: u32| y + 4 * (j0 * s) as u64;
                let (y0, y1, y2) = (at(y0, s0), at(y1, s1), at(y2, s2));
                be.launch(
                    kernel,
                    (blocks_t, 1),
                    k.mv_threads,
                    &mut args![w0, w1, w2, xq, xd, y0, y1, y2, n_in, n0, n1, n2, s0, s1, s2, nt],
                )
            });
        }
        be.launch(
            k.mvq3,
            (blocks, t),
            k.mv_threads,
            &mut args![w0, w1, w2, xq, xd, y0, y1, y2, n_in, n0, n1, n2, s0, s1, s2],
        )
    }

    /// Whether the op after this one is an int8 matvec (no pair) over `t` rows of `n` floats
    /// at `x` (`xs` floats apart, any stride for one row) of a one-plane decode plan: the op
    /// launching may then round its output for it ([`CudaPlan::launch_pair_q8`],
    /// [`CudaPlan::launch_attn_q8`], [`CudaPlan::combine_t_q8`]).
    fn q8_next(&self, x: u64, xs: u64, n: u32, t: usize) -> bool {
        if self.pf.is_some() || self.planes != 1 || !n.is_multiple_of(32) {
            return false;
        }
        match self.ops.get(self.cur_op.get() + 1) {
            Some(COp::Gmv {
                k, x: nx, n_in, w2: None, ..
            }) => nx.a == x && (t == 1 || nx.ts == xs) && *n_in == n && self.mvq_on(k),
            _ => false,
        }
    }

    /// A one-token step's int8 gate / up pair whose output the next op, an int8 matvec, rounds
    /// with `dq8_x`: `mvqpq_K` writes it and its rounding (into `q8y`, the pair reading `q8x`)
    /// in one launch, the rows marked as made for that matvec. None where that does not apply.
    #[allow(clippy::too_many_arguments)]
    fn launch_pair_q8(
        &self,
        k: &super::GgKernels,
        w: Wg,
        w2: Wg,
        x: u64,
        y: u64,
        n_in: u32,
        n_out: u32,
        mode: u32,
        j: usize,
    ) -> Option<bool> {
        let f = k.mvqpq;
        let next_x = match self.ops.get(self.cur_op.get() + 1)? {
            COp::Gmv { x, .. } => x.at(j),
            _ => return None,
        };
        if f.is_null()
            || !self.pair_q8
            || !pair_q8_fits(n_out, n_in)
            || self.q8y.0 == 0
            || self.combine_q8.is_null()
            || next_x != y
            || !self.q8_next(y, 0, n_out, 1)
        {
            return None;
        }
        let key = (x, 1, n_in, 1);
        let fresh = self.q8_last.get() == key && self.q8_np.get() >= 1;
        if fresh && self.q8_y.get() {
            // (Its input in `q8y`, which it would write.)
            return None;
        }
        let be = self.be;
        let ((xq, xd), (oq, od), one, zero) = (self.q8x, self.q8y, 1u32, 0u32);
        if !(fresh || be.launch(k.dq8_x, ((n_in / 32).div_ceil(8), 1), 256, &mut args![x, n_in, one, xq, xd])) {
            return Some(false);
        }
        let ok = be.launch(
            f,
            (n_out / 32, 1),
            256,
            &mut args![w, w2, xq, xd, y, n_in, n_out, zero, mode, oq, od],
        );
        self.q8_last.set((y, 1, n_out, 1));
        self.q8_y.set(true);
        self.q8_np.set(1);
        self.q8_made.set(true);
        Some(ok)
    }

    /// A one-token step's attention whose output the next op, an int8 matvec, rounds with
    /// `dq8_x`: its combine (`dattn_combine_q8`) rounds it, the rows marked as made for that
    /// matvec. None where that does not apply.
    fn launch_attn_q8(&self, op: &COp, slot: &CudaSlot) -> Option<bool> {
        let COp::Attn { out, p, hd, .. } = *op else {
            return None;
        };
        let n = p.nh * hd;
        if self.combine_q8.is_null() || !hd.is_multiple_of(32) || !self.q8_next(out.at(0), 0, n, 1) {
            return None;
        }
        self.attn_q8.set(true);
        let ok = self.launch_op(op, slot, 0);
        self.attn_q8.set(false);
        self.q8_last.set((out.at(0), 1, n, 1));
        self.q8_y.set(false);
        self.q8_np.set(1);
        Some(ok)
    }

    /// The one-token attention's combine (`dattn_combine`), or with its output's rounding
    /// (`dattn_combine_q8`, [`CudaPlan::launch_attn_q8`]).
    #[allow(clippy::too_many_arguments)]
    fn launch_combine(&self, f: F, part: u64, out: u64, gate: u64, sp: u64, p: AttnP, hd: u32) -> bool {
        if self.attn_q8.get() {
            let (xq, xd) = self.q8x;
            return self
                .be
                .launch(self.combine_q8, (p.nh, 1), 256, &mut args![part, out, gate, sp, p, hd, xq, xd]);
        }
        self.be.launch(f, (p.nh, 1), 256, &mut args![part, out, gate, sp, p, hd])
    }

    /// The combine over `t` rows (`dattn_combine_t`, `f`) of an attention whose output the next
    /// op, an int8 matvec, rounds: `dattn_combine_tq8` rounds it, the rows marked as made for
    /// that matvec.
    #[allow(clippy::too_many_arguments)]
    fn launch_combine_t(&self, f: F, part: u64, out: P, gate: P, sp: u64, p: AttnP, hd: u32, t: u32) -> bool {
        let st = |p: P| (p.ts / 4) as u32;
        let (oa, ga, os, gs) = (out.a, gate.a, st(out), st(gate));
        let n = p.nh * hd;
        if self.combine_tq8.is_null() || !hd.is_multiple_of(32) || !self.q8_next(oa, out.ts, n, t as usize) {
            return self.be.launch(f, (p.nh, t), 256, &mut args![part, oa, ga, sp, p, hd, os, gs]);
        }
        let (xq, xd) = self.q8x;
        let ok = self.be.launch(
            self.combine_tq8,
            (p.nh, t),
            256,
            &mut args![part, oa, ga, sp, p, hd, os, gs, xq, xd],
        );
        self.q8_last.set((oa, if t == 1 { 1 } else { os }, n, t));
        self.q8_y.set(false);
        self.q8_np.set(1);
        ok
    }

    /// A norm (one row per token, nothing added) whose output the next op, a matvec on the
    /// int8 kernels, rounds with `dq8_x`: both in one launch of `dnorm_q8` (its rows' bits and
    /// the rounding's), the rounded rows marked as made for that matvec (`q8_last`), so that it
    /// launches no `dq8_x`. None where that does not apply (the norm then runs alone).
    fn launch_norm_q8(&self, op: &COp, t: usize) -> Option<bool> {
        let COp::Norm {
            x,
            out,
            w,
            p,
            rows: 1,
            threads,
            ..
        } = *op
        else {
            return None;
        };
        if self.pf.is_some() || self.planes != 1 || p.add != 0 || p.n % 32 != 0 || threads % 32 != 0 {
            return None;
        }
        // (An affine Q4 matvec after it: its rows as `dq8a_x` rounds them, `dnorm_q8a`.)
        if let COp::Mq4a { x: xn, n_in, np, .. } | COp::Mq4a3 { x: xn, n_in, np, .. } = *self.ops.get(self.cur_op.get() + 1)? {
            if self.norm_q8a.is_null() || n_in != p.n || xn != out {
                return None;
            }
            let tt = t as u32;
            let (xts, ots) = ((x.ts / 4) as u32, (out.ts / 4) as u32);
            // (Keyed as `launch_mq4a` keys its rows.)
            self.q8_last.set((out.a, if t == 1 { 1 } else { ots } | 1 << 31, n_in, tt));
            self.q8_y.set(false);
            let ((xq, xd), (qs, ds)) = (self.q8x, self.q8p);
            let (xa, oa, wa, f) = (x.a, out.a, w.a, self.norm_q8a);
            return Some(self.be.launch(
                f,
                ((p.n / 32).div_ceil(threads / 32), tt),
                threads,
                &mut args![xa, oa, wa, p, xts, ots, xq, xd, np, qs, ds],
            ));
        }
        if self.norm_q8.is_null() {
            return None;
        }
        let (n_in, k, xn) = match self.ops.get(self.cur_op.get() + 1)? {
            COp::Gmv { k, x, n_in, .. } | COp::Gmv3 { k, x, n_in, .. } => (*n_in, *k, *x),
            _ => return None,
        };
        if n_in != p.n || xn != out || !self.mvq_on(&k) {
            return None;
        }
        let tt = t as u32;
        // The strides the matvec's rows are keyed with (`launch_mvq`, `launch_gmv3`): 1 for one
        // token, else the rows' own.
        let (xts, ots) = ((x.ts / 4) as u32, (out.ts / 4) as u32);
        self.q8_last.set((out.a, if t == 1 { 1 } else { ots }, n_in, tt));
        self.q8_y.set(false);
        self.q8_np.set(self.planes);
        let (xq, xd) = self.q8x;
        let (xa, oa, wa, f) = (x.a, out.a, w.a, self.norm_q8);
        Some(self.be.launch(
            f,
            ((p.n / 32).div_ceil(threads / 32), tt),
            threads,
            &mut args![xa, oa, wa, p, xts, ots, xq, xd],
        ))
    }

    /// The planes of this op's dense GEMM and of its grouped experts' in a prefill plan: the
    /// plan's, less with the attribution switches ([`planes_dense_fast`]).
    fn op_planes(&self) -> u32 {
        match planes_ops() {
            Some((a, b)) if self.planes > 1 => {
                let (i, n) = (self.cur_op.get(), self.ops.len().max(1));
                if i * 100 >= a * n && i * 100 < b * n { self.planes } else { 1 }
            }
            _ => self.planes,
        }
    }
    fn dense_planes(&self) -> u32 {
        if planes_dense_fast() { 1 } else { self.op_planes() }
    }
    fn expert_planes(&self) -> u32 {
        planes_experts(self.pf_i8).map_or(self.op_planes(), |n| n.clamp(1, self.planes))
    }

    /// Whether a matvec of format `k` runs on the int8 kernels here: the plan's int8 rows on,
    /// and with planes the format's kernels over them.
    fn mvq_on(&self, k: &super::GgKernels) -> bool {
        self.q8m && !k.mvq.is_null() && (self.planes == 1 || !(k.mvqs.is_null() || k.mvqps.is_null() || k.dq8_p.is_null()))
    }

    /// [`COp::Mq4a`] over `t` tokens from token `j`: x's rows rounded by `dq8a_x` into the plan's
    /// int8 rows (once for the matvecs over the same rows in a row: q / k / v), then a grid row
    /// per token for one, sweeps of up to `MVQT` for more.
    fn launch_mq4a(&self, op: &COp, j: usize, t: usize) -> bool {
        if let COp::Mq4a3 {
            quant,
            f,
            np,
            w,
            x,
            y,
            n,
            n_in,
        } = *op
        {
            return self.launch_mq4a3(quant, f, np, w, x, y, n, n_in, j, t);
        }
        let COp::Mq4a {
            quant,
            f,
            np,
            w,
            w2,
            x,
            y,
            n_out,
            n_in,
            mode,
        } = *op
        else {
            return false;
        };
        let be = self.be;
        let (xa, ya) = (x.at(j), y.at(j));
        let (xs, ys) = if t > 1 { ((x.ts / 4) as u32, (y.ts / 4) as u32) } else { (1, 0) };
        let ((xq, xd), (qs, ds)) = (self.q8x, self.q8p);
        let tt = t as u32;
        // (Keyed apart from the int8 matvecs' rows, which `dq8_x` rounds with other sums.)
        let key = (xa, xs | 1 << 31, n_in, tt);
        if self.q8_last.get() != key
            && !be.launch(
                quant,
                ((n_in / 32).div_ceil(8), tt),
                256,
                &mut args![xa, n_in, xs, xq, xd, np, qs, ds],
            )
        {
            return false;
        }
        self.q8_last.set(key);
        self.q8_y.set(false);
        let pair = mode == 2 || mode == 3;
        let rows = 8u32;
        let sweep = t > 1 && mvqt_on();
        let step = if sweep { super::MVQT } else { tt };
        (0..tt).step_by(step as usize).all(|j0| {
            let nt = if sweep { (tt - j0).min(step) } else { 1u32 };
            let (xq, xd, y) = (
                xq + (j0 * n_in) as u64,
                xd + (j0 * (n_in / 32) * 8) as u64,
                ya + 4 * (j0 * ys) as u64,
            );
            let (k, r) = match (pair, sweep) {
                (false, false) => (f[0], q4a1_rows()),
                (true, false) => (f[1], q4a1_rows()),
                (false, true) => (f[2], Q4AT_ROWS),
                (true, true) => (f[3], Q4AT_ROWS),
            };
            let grid = (n_out.div_ceil(rows * r), if sweep { 1 } else { tt });
            be.launch(
                k,
                grid,
                32 * rows,
                &mut args![w, w2, xq, xd, y, n_in, n_out, ys, mode, nt, np, qs, ds],
            )
        })
    }

    /// [`COp::Mq4a3`] over `t` tokens from token `j`: as [`Self::launch_mq4a`], the three
    /// matrices' blocks in one grid.
    #[allow(clippy::too_many_arguments)]
    fn launch_mq4a3(&self, quant: F, f: [F; 2], np: u32, w: [Dw; 3], x: P, y: [P; 3], n: [u32; 3], n_in: u32, j: usize, t: usize) -> bool {
        let be = self.be;
        let xa = x.at(j);
        let xs = if t > 1 { (x.ts / 4) as u32 } else { 1 };
        let ys: [u32; 3] = std::array::from_fn(|i| if t > 1 { (y[i].ts / 4) as u32 } else { 0 });
        let ((xq, xd), (qs, ds)) = (self.q8x, self.q8p);
        let tt = t as u32;
        let key = (xa, xs | 1 << 31, n_in, tt);
        if self.q8_last.get() != key
            && !be.launch(
                quant,
                ((n_in / 32).div_ceil(8), tt),
                256,
                &mut args![xa, n_in, xs, xq, xd, np, qs, ds],
            )
        {
            return false;
        }
        self.q8_last.set(key);
        self.q8_y.set(false);
        let rows = 8u32;
        let sweep = t > 1 && mvqt_on();
        let step = if sweep { super::MVQT } else { tt };
        let (k, r) = if sweep { (f[1], Q4AT_ROWS) } else { (f[0], q4a1_rows()) };
        let blocks: u32 = n.iter().map(|&m| m.div_ceil(rows * r)).sum();
        let [w0, w1, w2] = w;
        (0..tt).step_by(step as usize).all(|j0| {
            let nt = if sweep { (tt - j0).min(step) } else { 1u32 };
            let (xq, xd) = (xq + (j0 * n_in) as u64, xd + (j0 * (n_in / 32) * 8) as u64);
            let at = |i: usize| y[i].at(j) + 4 * (j0 * ys[i]) as u64;
            let (y0, y1, y2) = (at(0), at(1), at(2));
            let ([n0, n1, n2], [s0, s1, s2]) = (n, ys);
            be.launch(
                k,
                (blocks, if sweep { 1 } else { tt }),
                32 * rows,
                &mut args![w0, w1, w2, xq, xd, y0, y1, y2, n_in, n0, n1, n2, s0, s1, s2, nt, np, qs, ds],
            )
        })
    }

    /// An NVFP4 matvec (or gate / up pair) over `t` rows of an NVFP4 MLP's quantized input (`xs`
    /// floats apart; [`MODE_F4`] in `mode`): the rows as exact integers in the plan's int8 rows
    /// (`df4_x`, two bytes a value), then `mvf4_K` / `mvf4p_K` with a grid row per token for one
    /// token, sweeps of up to `MVQT` tokens (`mvf4t_K` / `mvf4pt_K`) for more, the same bits.
    #[allow(clippy::too_many_arguments)]
    fn launch_mvf4(
        &self,
        k: &super::GgKernels,
        w: Wg,
        w2: Option<Wg>,
        x: u64,
        xs: u32,
        y: u64,
        ys: u32,
        n_in: u32,
        n_out: u32,
        mode: u32,
        t: u32,
    ) -> bool {
        let be = self.be;
        let (xq, xd) = self.q8x;
        // (The int8 rows hold no matvec's x after this.)
        self.q8_last.set(Default::default());
        self.q8_y.set(false);
        let mode = mode & !MODE_F4;
        let rows = k.mv_threads / 32;
        let sweep = t > 1 && mvqt_on();
        let (rs, rp) = super::f4t_rows();
        let step = if sweep { super::MVQT } else { t };
        be.launch(k.df4_x, ((n_in / 32).div_ceil(8), t), 256, &mut args![x, n_in, xs, xq, xd])
            && (0..t).step_by(step as usize).all(|j0| {
                let nt = if sweep { (t - j0).min(step) } else { 1u32 };
                let (xq, xd, y) = (
                    xq + 2 * (j0 * n_in) as u64,
                    xd + (j0 * (n_in / 32) * 8) as u64,
                    y + 4 * (j0 * ys) as u64,
                );
                let (f, r) = match (w2.is_some(), sweep) {
                    (false, false) => (k.mvf4[0], 1),
                    (true, false) => (k.mvf4[1], 1),
                    (false, true) => (k.mvf4[2], rs),
                    (true, true) => (k.mvf4[3], rp),
                };
                let grid = (n_out.div_ceil(rows * r), if sweep { 1 } else { t });
                match w2 {
                    Some(w2) => be.launch(f, grid, k.mv_threads, &mut args![w, w2, xq, xd, y, n_in, n_out, ys, mode, nt]),
                    None => be.launch(f, grid, k.mv_threads, &mut args![w, xq, xd, y, n_in, n_out, ys, mode, nt]),
                }
            })
    }

    /// The int8 matvec (or gate / up pair) over `t` rows of x (`xs` floats apart): x rounded to
    /// int8 into the plan's rows (`dq8_x`), then `mvq_K` / `mvqp_K` with a grid row per token.
    #[allow(clippy::too_many_arguments)]
    fn launch_mvq(
        &self,
        k: &super::GgKernels,
        w: Wg,
        w2: Option<Wg>,
        x: u64,
        xs: u32,
        y: u64,
        ys: u32,
        n_in: u32,
        n_out: u32,
        mode: u32,
        t: u32,
    ) -> bool {
        let be = self.be;
        let (xq, xd) = self.q8x;
        let rows = k.mv_threads / 32;
        let key = (x, xs, n_in, t);
        let fresh = self.q8_last.get() == key && self.q8_np.get() >= self.planes;
        // (Rows the pair before rounded in its epilogue are in `q8y`.)
        let in_y = fresh && self.q8_y.get();
        let (xq, xd) = if in_y { self.q8y } else { (xq, xd) };
        self.q8_last.set(key);
        self.q8_y.set(in_y);
        self.q8_np.set(self.planes);
        if self.planes > 1 {
            // A sweep of the weights per group of tokens, or a grid row
            // per token for a few outputs over a prefill step's many.
            let (np, (qs, ds), no_flag) = (self.planes, self.q8p, 0u64);
            let few = n_out <= PF_MV_MAX_OUT && t > 8 * super::MVQT;
            let sweep = t > 1 && !few && mvqt_on() && !k.mvqst.is_null() && !k.mvqpst.is_null();
            let (step, gy) = if !sweep {
                (t, t)
            } else if w2.is_some() {
                (super::MVQT, 1)
            } else {
                (k.mvqst_step(t, np, n_in, std::slice::from_ref(&w)), 1)
            };
            let (fp, f1) = if sweep { (k.mvqpst, k.mvqst) } else { (k.mvqps, k.mvqs) };
            let rows_p = if sweep { rows * k.mvqt_rows } else { rows };
            return (fresh
                || be.launch(
                    k.dq8_p,
                    ((n_in / 32).div_ceil(8), t),
                    256,
                    &mut args![x, n_in, xs, xq, xd, no_flag, np, qs, ds],
                ))
                && (0..t).step_by(step as usize).all(|j0| {
                    let nt = if sweep { (t - j0).min(step) } else { 1u32 };
                    let (xq, xd, y) = (
                        xq + (j0 * n_in) as u64,
                        xd + (j0 * (n_in / 32) * 8) as u64,
                        y + 4 * (j0 * ys) as u64,
                    );
                    match w2 {
                        Some(w2) => be.launch(
                            fp,
                            (n_out.div_ceil(rows_p), gy),
                            k.mv_threads,
                            &mut args![w, w2, xq, xd, y, n_in, n_out, ys, mode, np, qs, ds, nt],
                        ),
                        None => {
                            let (f, rs, th) = if matches!(n_in, 256 | 512) && n_out >= 2048 && !k.mvqs_short.is_null() {
                                // A lane per block of 32 inputs. Covers both a
                                // grid row per token and sweeps of up to MVQT.
                                (k.mvqs_short, 128 / (n_in / 32), 128)
                            } else if sweep {
                                k.mvqst_pick(nt, np, n_in, std::slice::from_ref(&w))
                            } else {
                                (f1, rows, k.mv_threads)
                            };
                            be.launch(
                                f,
                                (n_out.div_ceil(rs), gy),
                                th,
                                &mut args![w, xq, xd, y, n_in, n_out, ys, mode, np, qs, ds, nt],
                            )
                        }
                    }
                });
        }
        if !(fresh || be.launch(k.dq8_x, ((n_in / 32).div_ceil(8), t), 256, &mut args![x, n_in, xs, xq, xd])) {
            return false;
        }
        // (Not for a few rows over a prefill step's many tokens: a launch of one block per 8
        // tokens; a grid row per token there.)
        let few = n_out <= PF_MV_MAX_OUT && t > 8 * super::MVQT;
        if t > 1 && !few && !k.mvqt.is_null() && !k.mvqpt.is_null() && mvqt_on() {
            if mode <= 1 {
                let mma = |f, w, mode: u32| be.launch(f, (n_out.div_ceil(16), 1), 256, &mut args![w, xq, xd, y, n_in, n_out, ys, mode, t]);
                match w2 {
                    Some(up) => {
                        if let Some(f) = k.single_plane_mma(t, n_in, &[w, up]) {
                            return mma(f, w, 0) && mma(f, up, mode + 2);
                        }
                    }
                    None => {
                        if let Some(f) = k.single_plane_mma(t, n_in, std::slice::from_ref(&w)) {
                            return mma(f, w, mode);
                        }
                    }
                }
            }
            let wide = (9..=32).contains(&t) && !k.mvqt16.is_null() && !k.mvqpt16.is_null();
            let (step, single, pair) = if wide {
                (16, k.mvqt16, k.mvqpt16)
            } else {
                (super::MVQT, k.mvqt, k.mvqpt)
            };
            return (0..t).step_by(step as usize).all(|j0| {
                let nt = (t - j0).min(step);
                let (xq, xd, y) = (
                    xq + (j0 * n_in) as u64,
                    xd + (j0 * (n_in / 32) * 8) as u64,
                    y + 4 * (j0 * ys) as u64,
                );
                match w2 {
                    Some(w2) => be.launch(
                        pair,
                        (n_out.div_ceil(rows * k.mvqt_rows), 1),
                        k.mv_threads,
                        &mut args![w, w2, xq, xd, y, n_in, n_out, ys, mode, nt],
                    ),
                    None => be.launch(
                        single,
                        (n_out.div_ceil(rows * k.mvqt_rows), 1),
                        k.mv_threads,
                        &mut args![w, xq, xd, y, n_in, n_out, ys, mode, nt],
                    ),
                }
            });
        }
        match w2 {
            Some(w2) => be.launch(
                k.mvqp,
                (n_out.div_ceil(rows), t),
                k.mv_threads,
                &mut args![w, w2, xq, xd, y, n_in, n_out, ys, mode],
            ),
            None => be.launch(
                k.mvq,
                (n_out.div_ceil(rows), t),
                k.mv_threads,
                &mut args![w, xq, xd, y, n_in, n_out, ys, mode],
            ),
        }
    }

    /// Launches `op` over the step's `t` tokens: matvecs at once, the rest token by token; the
    /// recurrent ops keep their inputs first (multi-token plans).
    /// [`COp::BlockConv`] over rows `r0..r0 + rows` of a step.
    #[allow(clippy::too_many_arguments)]
    fn launch_block_conv(&self, f: F, x: P, k: P, base: P, out: P, n: u32, taps: u32, group: u32, r0: usize, rows: usize) -> bool {
        let st = |p: P| (p.ts / 4) as u32;
        let (xa, ka, ba, oa, xs, ks, os, r0) = (x.a, k.a, base.a, out.a, st(x), st(k), st(out), r0 as u32);
        self.be.launch(
            f,
            (n.div_ceil(256), rows as u32),
            256,
            &mut args![xa, ka, ba, oa, n, taps, group, xs, ks, os, r0],
        )
    }

    fn launch_tokens(&self, op: &COp, slot: &CudaSlot, t: usize) -> bool {
        let be = self.be;
        if let COp::Unpack { launch, dst } = *op {
            return launch.run(be, dst);
        }
        // (A piece of a routed experts op: its grouped GEMMs alone; its slot holds its experts'
        // matrices only.)
        if !self.pieces.is_empty()
            && let Some(&pc) = self.pieces.get(&self.cur_op.get())
        {
            return t >= gx_min() && self.launch_moe(op, t, Some(pc)).unwrap_or(false);
        }
        // Only router matvecs have ft without fk. Use the same tiles
        // in a prompt, a speculative step and a batch of sessions.
        if t > 1
            && let COp::Mv {
                fk: None,
                ft,
                w,
                x,
                y,
                n_out,
                n_in,
                mode: 0,
                ..
            } = *op
            && !ft.is_null()
            && let Some(tiles) = &self.router
            && let Some(ok) = tiles.launch(be, w.q, x, y, n_out, n_in, t as u32)
        {
            return ok;
        }
        // (A fast multi-token plan: the GEMMs of the formats that take them and the ops without
        // state or cache; the others token by token below, the recurrent ones keeping their
        // inputs.)
        if let Some(pf) = &self.pf
            && t > 1
            && (!self.fast_mt
                || match op {
                    COp::Gmv { k, .. } => self.gemm_all || gemm_format(k),
                    COp::Norm { rows: 1, .. } | COp::Glu { .. } | COp::Ew { .. } => true,
                    _ => false,
                })
            && let Some(ok) = self.launch_pf(pf, op, slot, t)
        {
            return ok;
        }
        match *op {
            COp::Mq4a { .. } | COp::Mq4a3 { .. } if t > 1 => return self.launch_mq4a(op, 0, t),
            COp::Mv {
                fk: Some(fk),
                w,
                w2,
                x,
                y,
                n_out,
                n_in,
                mode,
                gate,
                ..
            } if t > 1 => {
                let (xs, ys, gs) = ((x.ts / 4) as u32, (y.ts / 4) as u32, (gate.ts / 4) as u32);
                return (0..t).step_by(fk.width()).all(|j0| {
                    let (xa, ya, ga, nt) = (x.at(j0), y.at(j0), gate.at(j0), (t - j0).min(fk.width()) as u32);
                    let (kernel, rows) = fk.tile(nt);
                    be.launch(
                        kernel,
                        (n_out.div_ceil(rows), 1),
                        256,
                        &mut args![w, w2, xa, xs, ya, ys, n_out, n_in, mode, ga, gs, nt],
                    )
                });
            }
            COp::Mv {
                fk: None,
                ft,
                w,
                w2,
                x,
                y,
                n_out,
                n_in,
                mode,
                gate,
                ..
            } if t > 1 && !ft.is_null() => {
                let (xa, ya, ga, xs, ys, gs) = (x.a, y.a, gate.a, (x.ts / 4) as u32, (y.ts / 4) as u32, (gate.ts / 4) as u32);
                return be.launch(
                    ft,
                    (n_out.div_ceil(MV_ROWS * MV_NR), t as u32),
                    32 * MV_ROWS,
                    &mut args![w, w2, xa, ya, n_out, n_in, mode, ga, xs, ys, gs],
                );
            }
            COp::Gmv3 { k, w, x, y, n, n_in } if t > 1 => {
                let st = |p: P| (p.ts / 4) as u32;
                return self.launch_gmv3(
                    &k,
                    w,
                    x.a,
                    st(x),
                    [y[0].a, y[1].a, y[2].a],
                    [st(y[0]), st(y[1]), st(y[2])],
                    n,
                    n_in,
                    t as u32,
                );
            }
            COp::Gmv {
                k,
                w,
                x,
                y,
                n_out,
                n_in,
                mode,
                w2,
            } if t > 1 => {
                // A grid row per token: each token's sums are the single-token launch's.
                let (xa, ya, xs, ys) = (x.a, y.a, (x.ts / 4) as u32, (y.ts / 4) as u32);
                if mode & MODE_F4 != 0 {
                    return self.launch_mvf4(&k, w, w2, xa, xs, ya, ys, n_in, n_out, mode, t as u32);
                }
                if self.mvq_on(&k) {
                    return self.launch_mvq(&k, w, w2, xa, xs, ya, ys, n_in, n_out, mode, t as u32);
                }
                // One sweep of the weights for up to `MVQT` tokens (`mvft_K` / `mvpft_K`), each
                // token's sums the same bits. (Not for a few rows over a prefill step's many
                // tokens, as `launch_mvq`.)
                let few = n_out <= PF_MV_MAX_OUT && t > 8 * super::MVQT as usize;
                let sweep = if w2.is_some() { k.mvpft } else { k.mvft };
                if !few && k.mvft_on && !sweep.is_null() && mvqt_on() {
                    return (0..t as u32).step_by(super::MVQT as usize).all(|j0| {
                        let nt = (t as u32 - j0).min(super::MVQT);
                        let (xa, ya) = (xa + 4 * (j0 * xs) as u64, ya + 4 * (j0 * ys) as u64);
                        match w2 {
                            Some(w2) => be.launch(
                                sweep,
                                (n_out.div_ceil(k.mvp_block), 1),
                                k.mv_threads,
                                &mut args![w, w2, xa, ya, n_in, n_out, xs, ys, mode, nt],
                            ),
                            None => be.launch(
                                sweep,
                                (n_out.div_ceil(k.mv_block), 1),
                                k.mv_threads,
                                &mut args![w, xa, ya, n_in, n_out, xs, ys, mode, nt],
                            ),
                        }
                    });
                }
                return match w2 {
                    Some(w2) => be.launch(
                        k.mvp,
                        (n_out.div_ceil(k.mvp_block), t as u32),
                        k.mv_threads,
                        &mut args![w, w2, xa, ya, n_in, n_out, xs, ys, mode],
                    ),
                    None => be.launch(
                        k.mv,
                        (n_out.div_ceil(k.mv_block), t as u32),
                        k.mv_threads,
                        &mut args![w, xa, ya, n_in, n_out, xs, ys, mode],
                    ),
                };
            }
            COp::Experts {
                tiled: Some((pair, sum)),
                tab_g,
                tab_u,
                tab_d,
                x,
                act,
                y,
                sel,
                h,
                inter,
                k,
                r2off,
                gelu,
                add,
                ..
            } => {
                let n = t as u32;
                let st = |p: P| (p.ts / 4) as u32;
                let (xs, as_, ys, ss) = (st(x), st(act), st(y), st(sel));
                let (xa, aa, ya, sa) = (x.a, act.a, y.a, sel.a);
                // Four blocks of gate/up rows or sixteen blocks of down
                // rows across all tokens before starting the next strip.
                return be.launch3(
                    pair,
                    (4 * n, k, inter / (4 * MV_ROWS)),
                    32 * MV_ROWS,
                    &mut args![tab_g, tab_u, xa, aa, inter, h, r2off, gelu, sa, xs, as_, ss],
                ) && be.launch3(
                    sum,
                    (16, n, h / (16 * MV_ROWS)),
                    32 * MV_ROWS,
                    &mut args![tab_d, aa, ya, h, inter, k, add, sa, as_, ys, ss],
                );
            }
            COp::GExperts { gx, ref lora, .. } if t >= gx_min() && !gx.0.is_null() && lora.as_ref().is_none_or(|l| l.gate_up.is_none()) => {
                if let Some(ok) = self.launch_moe(op, t, None) {
                    return ok;
                }
                return self.launch_gx(op, 0, t);
            }
            COp::GExperts { .. } if t > 1 => return self.launch_gx(op, 0, t),
            // The LoRA side paths over every token at once (grid z), each token's sums its
            // one-token launch's.
            COp::LoraDown {
                f,
                tile,
                a,
                x,
                u,
                n_in,
                r,
                nch,
            } if t > 1 => {
                let st = |p: P| (p.ts / 4) as u32;
                let (aa, xa, ua, tx, tu) = (a.a, x.a, u.a, st(x), st(u));
                if n_in.is_multiple_of(1024) && lora_tiled(tile, t, n_in) {
                    let rows = t as u32;
                    return be.launch3(
                        tile,
                        (r / 8, nch, rows.div_ceil(8)),
                        256,
                        &mut args![aa, xa, ua, n_in, r, tx, tu, rows],
                    );
                }
                return be.launch3(f, (r * nch, 1, t as u32), 256, &mut args![aa, xa, ua, n_in, r, tx, tu]);
            }
            COp::LoraUp {
                f,
                bt,
                sc,
                str,
                u,
                y,
                gate,
                r,
                nch,
                n_out,
                tile,
            } if t > 1 => {
                let st = |p: P| (p.ts / 4) as u32;
                let (bt, sc, sa, ua, ya, ga) = (bt.a, sc.a, str.a, u.a, y.a, gate.a);
                let (tu, ty, tg, has_gate) = (st(u), st(y), st(gate), (ga != 0) as u32);
                if lora_tiled(tile, t, n_out) {
                    let rows = t as u32;
                    return be.launch3(
                        tile,
                        (n_out.div_ceil(256), 1, rows.div_ceil(8)),
                        256,
                        &mut args![bt, sc, sa, ua, ya, ga, r, nch, n_out, has_gate, tu, ty, tg, rows],
                    );
                }
                return be.launch3(
                    f,
                    (n_out.div_ceil(256), 1, t as u32),
                    256,
                    &mut args![bt, sc, sa, ua, ya, ga, r, nch, n_out, has_gate, tu, ty, tg],
                );
            }
            COp::GdnConv { x, save, dim, .. } if save.a != 0 => {
                if !self.copy_rows(x, save, dim, t) {
                    return false;
                }
            }
            COp::GdnRule {
                c, z, b, a, save, lens, ..
            } if save[0].a != 0 => {
                for (i, src) in [c, z, b, a].into_iter().enumerate() {
                    if !self.copy_rows(src, save[i], lens[i], t) {
                        return false;
                    }
                }
            }
            COp::Norm { rows: 1, .. } => {
                if let Some(ok) = self.launch_norm_q8(op, t) {
                    return ok;
                }
            }
            COp::Attn { .. } if t == 1 => {
                if let Some(ok) = self.launch_attn_q8(op, slot) {
                    return ok;
                }
            }
            // (Every row in one launch: a row reads the rows before it.)
            COp::BlockConv {
                f,
                x,
                k,
                base,
                out,
                n,
                taps,
                group,
            } => return self.launch_block_conv(f, x, k, base, out, n, taps, group, 0, t),
            _ => {}
        }
        if t > 1
            && let Some(ok) = self.launch_batched(op, slot, t)
        {
            return ok;
        }
        (0..t).all(|j| self.launch_op(op, slot, j))
    }

    /// A multi-token step's op without a matmul over its `t` tokens in one launch (a few for the
    /// QSA selection, the attention and the n-gram conv), each token's arithmetic its one-token
    /// launch's ([`TokFuncs`]); None for an op that runs token by token.
    fn launch_batched(&self, op: &COp, slot: &CudaSlot, t: usize) -> Option<bool> {
        let be = self.be;
        let rf = self.rows.as_ref()?;
        let tf = &rf.tok;
        if !tf.on {
            return None;
        }
        let tt = t as u32;
        let st = |p: P| (p.ts / 4) as u32;
        let sp = self.sp;
        Some(match *op {
            COp::Norm {
                f,
                x,
                out,
                w,
                mut p,
                rows: 1,
                threads,
            } => {
                (p.x_stride, p.o_stride) = (st(x), st(out));
                let (x, out, w) = (x.a, out.a, w.a);
                be.launch(f, (tt, 1), threads, &mut args![x, out, w, p])
            }
            COp::Glu { g, u, out, n, gelu, .. } => {
                let (ga, ua, oa, gs, us, os) = (g.a, u.a, out.a, st(g), st(u), st(out));
                be.launch(rf.glu, (n.div_ceil(256), tt), 256, &mut args![ga, ua, oa, n, gelu, gs, us, os])
            }
            COp::Ew { a, b, out, n, kind, p, .. } => {
                let (aa, ba, oa, sa, sb, so) = (a.a, b.a, out.a, st(a), st(b), st(out));
                be.launch(
                    rf.ew,
                    (n.div_ceil(256), tt),
                    256,
                    &mut args![aa, ba, oa, n, kind, p[0], p[1], p[2], sa, sb, so],
                )
            }
            COp::Topk {
                logits,
                sel,
                n,
                k,
                scale,
                mode,
                ..
            } => {
                let (la, sa, ls, ss, sc) = (logits.a, sel.a, st(logits), st(sel), scale.a);
                be.launch(tf.topk, (tt, 1), n.next_multiple_of(32), &mut args![la, sa, n, k, mode, sc, ls, ss])
            }
            COp::PleGate { k, q, v, out, n, hc, .. } => {
                let (ka, qa, va, oa, ks, qs, vs, os) = (k.a, q.a, v.a, out.a, st(k), st(q), st(v), st(out));
                be.launch(tf.ple, (hc, tt), 256, &mut args![ka, qa, va, oa, n, ks, qs, vs, os])
            }
            COp::AddNorm {
                y,
                x,
                out,
                wy,
                wn,
                n,
                eps,
                scale,
                has_next,
                threads,
                ..
            } => {
                let (ya, xa, oa, wya, wna, ys, xs, os) = (y.a, x.a, out.a, wy.a, wn.a, st(y), st(x), st(out));
                be.launch(
                    tf.add_norm,
                    (tt, 1),
                    threads,
                    &mut args![ya, xa, oa, wya, wna, n, eps, scale, has_next, ys, xs, os],
                )
            }
            COp::LoopBlend {
                a,
                u,
                v,
                out,
                coef,
                n,
                hc,
                has_u,
                eps,
                ..
            } => {
                let (aa, ua, va, oa, ca, sa, su, sv, so) = (a.a, u.a, v.a, out.a, coef.a, st(a), st(u), st(v), st(out));
                be.launch(
                    tf.blend,
                    (hc, tt),
                    256,
                    &mut args![aa, ua, va, oa, ca, n, has_u, eps, sa, su, sv, so],
                )
            }
            COp::QsaKey {
                k,
                kv,
                kout,
                vout,
                w,
                cs,
                p,
                ..
            } => {
                let m = &slot.kv[kv];
                let (ka, kc, vc, ko, vo, wa, ca, ks, os, css) = (k.a, m.k, m.v, kout.a, vout.a, w.a, cs.a, st(k), st(kout), st(cs));
                be.launch(tf.qkey, (1, tt), p.d, &mut args![ka, kc, vc, ko, vo, wa, ca, sp, p, ks, os, css])
            }
            COp::QsaSel {
                score_t,
                q,
                kv,
                w,
                cs,
                scores,
                sel,
                p,
                blocks,
                ..
            } => {
                let vc = slot.kv[kv].v;
                let (qa, wa, ca, sa, la, qs, ss, css, ls, top, r) =
                    (q.a, w.a, cs.a, scores.a, sel.a, st(q), st(scores), st(cs), st(sel), p.top, p.r);
                be.launch(score_t, (blocks, tt), 256, &mut args![qa, vc, wa, sa, ca, sp, p, qs, ss, css])
                    && be.launch(tf.qtopk, (tt, 1), 1024, &mut args![sa, la, sp, top, r, ss, ls])
            }
            COp::QkRope {
                qkv,
                qo,
                kv,
                kout,
                vout,
                qn,
                kn,
                cs,
                p,
                ..
            } => {
                let (kc, vc) = slot.kv.get(kv).map_or((0, 0), |m| (m.k, m.v));
                let (qa, oa, ko, vo, qn, kn, cs, qs, os) = (qkv.a, qo.a, kout.a, vout.a, qn.a, kn.a, cs.a, st(qkv), st(qo));
                be.launch(
                    tf.qk,
                    (p.nh + 2 * p.nkv, tt),
                    p.hd,
                    &mut args![qa, oa, kc, vc, ko, vo, qn, kn, cs, sp, p, qs, os],
                )
            }
            COp::Attn {
                ft,
                combine: _,
                q,
                out,
                kv,
                gate,
                p,
                grp,
                hd,
                idx,
                ..
            } if !ft.is_null() && (p.block == 0 || p.block == 4) => {
                let m = &slot.kv[kv];
                let (qa, oa, ga, qs, os, gs, part) = (q.a, out.a, gate.a, st(q), st(out), st(gate), self.part);
                (if p.block == 4 {
                    let (ia, is) = (idx.a, st(idx));
                    be.launch3(
                        ft,
                        (p.nh / grp, p.splits, tt),
                        256,
                        &mut args![qa, m.k, m.v, oa, ga, part, sp, p, ia, qs, os, gs, is],
                    )
                } else {
                    be.launch3(
                        ft,
                        (p.nh / grp, p.splits, tt),
                        256,
                        &mut args![qa, m.k, m.v, oa, ga, part, sp, p, qs, os, gs],
                    )
                }) && self.launch_combine_t(rf.combine, part, out, gate, sp, p, hd, tt)
            }
            COp::GdnConv {
                x,
                out,
                state,
                w,
                dim,
                kc,
                bias,
                ..
            } => {
                let (xa, oa, sa, wa, xs, os, bias) = (x.a, out.a, slot.state(state), w.a, st(x), st(out), bias.a);
                if kc <= 9 {
                    be.launch(
                        tf.conv,
                        (dim.div_ceil(256), 1),
                        256,
                        &mut args![xa, oa, sa, wa, dim, kc, tt, xs, os, bias],
                    )
                } else {
                    // Every token at once: the outputs must not overlap the inputs.
                    let end = |p: P| p.a + (t as u64 - 1) * p.ts + 4 * dim as u64;
                    if xa < end(out) && oa < end(x) {
                        return None;
                    }
                    be.launch(
                        tf.conv_p,
                        (dim.div_ceil(256), tt),
                        256,
                        &mut args![xa, oa, sa, wa, dim, kc, xs, os, bias],
                    ) && be.launch(tf.conv_st, (dim.div_ceil(256), 1), 256, &mut args![xa, sa, dim, kc, tt, xs])
                }
            }
            COp::GdnRule {
                c,
                z,
                b,
                a,
                out,
                state,
                cst,
                p,
                threads,
                ..
            } => {
                let (ca, za, ba, aa, oa, sa, cst) = (c.a, z.a, b.a, a.a, out.a, slot.state(state), cst.a);
                let (cs, zs, bs, as_, os) = (st(c), st(z), st(b), st(a), st(out));
                be.launch(
                    if threads > 512 { tf.rule1k } else { tf.rule },
                    (p.nv, 1),
                    threads,
                    &mut args![ca, za, ba, aa, oa, sa, cst, p, tt, cs, zs, bs, as_, os],
                )
            }
            _ => return None,
        })
    }
}

impl CudaPlan<'_> {
    /// The input scale of the fast GEMM of op `i` (1 past the ops).
    fn rscale_of(&self, i: usize) -> f32 {
        self.rscale.get(i).map_or(1.0, |c| c.get())
    }

    /// The word of `PfFuncs::tops` for op `i` (0: none).
    fn top_of(&self, pf: &PfFuncs, i: usize) -> u64 {
        if i < self.rscale.len() { pf.tops + 4 * i as u64 } else { 0 }
    }

    /// After a step declined for a GEMM input out of f16's range: each fast GEMM whose input
    /// went past it (by finite values) takes a power-of-two scale bringing its largest value
    /// to at most 16384 (its f16 rows are its input times the scale, its outputs times the
    /// inverse: exact), and the step is to be run again (`rescaled`). Gemma 4's MLP products
    /// reach 1.6e6 (E4B's first layer); without this every prompt step was declined and ran on
    /// the CPU. Returns whether a scale changed.
    fn rescale(&self, pf: &PfFuncs) -> bool {
        let n = self.rscale.len();
        let mut tops = vec![0u32; n];
        if n == 0 || unsafe { self.be.cu.cuMemcpyDtoH_v2(tops.as_mut_ptr() as *mut c_void, pf.tops, n * 4) } != 0 {
            return false;
        }
        let mut changed = false;
        for (c, &b) in self.rscale.iter().zip(&tops) {
            if b == 0 || b >= 0x7f80_0000 {
                continue;
            }
            // The largest scaled value, then the power of two that brings it under 2^14.
            let e = (f32::from_bits(b) / 16384.0).log2().ceil().max(1.0) as i32;
            let s = c.get() * (2f32).powi(-e);
            if s > 0.0 && s.is_normal() {
                c.set(s);
                changed = true;
            }
        }
        if changed {
            debug(&format!(
                "a GEMM input past f16's range: {} input scale(s) now {:?}",
                tops.iter().filter(|&&b| b != 0 && b < 0x7f80_0000).count(),
                self.rscale.iter().map(|c| c.get()).filter(|&s| s != 1.0).collect::<Vec<_>>()
            ));
        }
        changed
    }

    /// Before op `i` of a step over `ops[..end]` launches: the rounded / converted rows of x kept
    /// from the matvec before it hold only across consecutive matvecs.
    fn before_op(&self, i: usize, end: usize) {
        self.cur_op.set(i);
        self.q8_made.set(false);
        if !matches!(
            self.ops[i],
            COp::Gmv { .. } | COp::Gmv3 { .. } | COp::GExperts { .. } | COp::Mq4a { .. } | COp::Mq4a3 { .. }
        ) {
            self.q8_last.set(Default::default());
            self.q8_y.set(false);
            self.xh_last.set(Default::default());
        }
        let i8 = self.pf.as_ref().is_some_and(|pf| pf.qst != 0);
        self.xh_next.set(match self.ops[..end].get(i + 1) {
            Some(&COp::Gmv { k, x, n_in, w2: None, .. }) if !(i8 && k.i8()) && !(self.fast_mt && !self.gemm_all && !gemm_format(&k)) => {
                (x.a, n_in)
            }
            _ => Default::default(),
        });
    }

    /// After `op` launched over `t` tokens: a matvec writing into the rounded / converted x's rows
    /// makes them stale.
    fn after_op(&self, op: &COp, t: usize) {
        let outs: [(P, u32); 3] = match *op {
            COp::Gmv { y, n_out, .. } | COp::Mq4a { y, n_out, .. } => [(y, n_out), Default::default(), Default::default()],
            COp::Gmv3 { y, n, .. } | COp::Mq4a3 { y, n, .. } => [(y[0], n[0]), (y[1], n[1]), (y[2], n[2])],
            _ => Default::default(),
        };
        for (y, n_out) in outs.into_iter().filter(|o| o.1 > 0) {
            let y1 = y.a + (t as u64 - 1) * y.ts + 4 * n_out as u64;
            // (Not the rows this op rounded from its own output.)
            let made = self.q8_made.get();
            for c in [&self.q8_last, &self.xh_last].into_iter().skip(made as usize) {
                let (x0, xs, n, tt) = c.get();
                let x1 = x0 + 4 * ((tt.max(1) as u64 - 1) * xs as u64 + n as u64);
                if y.a < x1 && x0 < y1 {
                    c.set(Default::default());
                }
            }
        }
    }

    /// [`DecodePlan::step_rows`]: a multi-token step's launches over `rows.len()` tokens.
    /// Ops that touch caches or recurrent states take each row's own device copies and
    /// position, through the address tables in [`RowFuncs`] or a launch per session.
    ///
    /// `capture`: the rows' captured values too (`[rows, n]`, [`DecodePlan::step_rows_capture`]).
    fn step_rows_impl(
        &self,
        rows: &mut [crate::gpu::decode::Row],
        hidden: &mut [f32],
        logits: Option<&mut [f32]>,
        capture: Option<&mut [f32]>,
    ) -> bool {
        let be = self.be;
        let b = rows.len();
        let halves: usize = self.rope_halves.iter().sum();
        if b == 0
            || b > self.tokens
            || self.tokens < 2
            || (self.pf.is_some() && !self.fast_mt)
            || self.rows.is_none()
            || hidden.len() < b * self.hidden.1
            || logits.as_ref().is_some_and(|l| self.logits.is_none_or(|(_, n, _)| l.len() < b * n))
            || capture.as_ref().is_some_and(|c| self.capture.is_none_or(|(_, n, _)| c.len() < b * n))
            || rows.iter().any(|r| {
                r.kv.len() != self.kv.len()
                    || r.rope_cs.len() != 2 * halves
                    || r.x.len() != self.input.1
                    || self.input2.is_some_and(|(_, n, _)| r.x2.len() != n)
                    || r.states.len() != self.states.len()
                    || r.states.iter().zip(&self.states).any(|(a, &n)| a.len() != n)
            })
            // Ops tying a step's tokens together (a draft block's attention): not batched.
            || self.ops.iter().any(|op| matches!(op, COp::Attn { p, .. } if p.block & 3 != 0))
            || !be.bind()
        {
            debug("step_rows: the rows do not match the plan");
            return false;
        }
        let Some(_g) = self.step_lock(false) else { return false };
        // On a device that reads the host's pages ([`super::host_states`]): the rows' states
        // read and written where the host has them (as a one-token step's), or, where a check
        // may decline the step after its kernels ran (`pf`), brought down by a kernel once it
        // has passed instead of through the pinned buffer, one session after the other.
        let host = !self.states.is_empty() && super::host_states();
        let in_place = host && self.pf.is_none();
        // The rows' device slots (distinct sessions): caches brought up to date, states up.
        let mut mss: Vec<*mut CudaSlot> = Vec::with_capacity(b);
        for r in rows.iter_mut() {
            let Some(ms) = self.slot(r.slot) else { return false };
            let ms: *mut CudaSlot = ms;
            if mss.contains(&ms) {
                return false;
            }
            // SAFETY: each pointer is a distinct slot, borrowed from its row for this call.
            let ms_ref = unsafe { &mut *ms };
            if !self.sync_kv(ms_ref, r.kv, r.pos, 1) {
                debug("step_rows: KV caches could not be synced (VRAM?)");
                return false;
            }
            if in_place {
                ms_ref.host_at = r.states.iter_mut().map(|st| st.as_mut_ptr() as u64).collect();
            } else if !(r.states_kept && ms_ref.states_valid) {
                // (What the device kept of them from an earlier step comes down first: the
                // host's are what goes up.)
                kept_down(ms_ref.generation);
                for (&(p, _), st) in ms_ref.states.iter().zip(r.states.iter()) {
                    if !be.htod(p, st) {
                        return false;
                    }
                }
            }
            ms_ref.states_valid = false;
            // No replay of a multi-token step's recurrent inputs past this step.
            ms_ref.last = (0, 0);
            mss.push(ms);
        }
        // Inputs: rows `ts` floats apart; each row its own position, a step of one token.
        let spread = |n: usize, ts: usize, src: &dyn Fn(usize) -> *const f32| -> Vec<f32> {
            let mut v = vec![0f32; (b - 1) * ts + n];
            for j in 0..b {
                // SAFETY: `src(j)` is row j's `n` floats (checked above).
                v[j * ts..j * ts + n].copy_from_slice(unsafe { std::slice::from_raw_parts(src(j), n) });
            }
            v
        };
        let sp: Vec<u32> = rows.iter().flat_map(|r| [r.pos as u32, r.pos as u32, 1, 0]).collect();
        if !be.htod(self.input.0, &spread(self.input.1, self.input.2, &|j| rows[j].x.as_ptr()))
            || self
                .input2
                .is_some_and(|(p, n, ts)| !be.htod(p, &spread(n, ts, &|j| rows[j].x2.as_ptr())))
            || !be.htod(self.sp, &sp)
        {
            return false;
        }
        let (mut src, mut dst) = (0, self.cs);
        for &half in &self.rope_halves {
            let n = 2 * half;
            if n > 0 {
                let v: Vec<f32> = rows.iter().flat_map(|r| r.rope_cs[src..src + n].iter().copied()).collect();
                if !be.htod(dst, &v) {
                    return false;
                }
            }
            src += n;
            dst += (self.tokens * n * 4) as u64;
        }
        if !self.strengths.1.is_empty() {
            let v: Vec<f32> = self.strengths.1.iter().map(|s| s.get()).collect();
            if !be.htod(self.strengths.0, &v) {
                return false;
            }
        }
        if let Some(pf) = &self.pf
            && !be.htod(pf.flag, &[0u32])
        {
            return false;
        }
        let Some(rf) = &self.rows else { return false };
        // Per cache, the rows' keys and values (`tokens` pairs reserved for each).
        let mut kvt = vec![0u64; self.kv.len() * self.tokens * 2];
        for (j, &ms) in mss.iter().enumerate() {
            // SAFETY: as above.
            for (c, m) in unsafe { &*ms }.kv.iter().enumerate() {
                (kvt[(c * self.tokens + j) * 2], kvt[(c * self.tokens + j) * 2 + 1]) = (m.k, m.v);
            }
        }
        if !kvt.is_empty() && !be.htod(rf.kvt, &kvt) {
            return false;
        }
        let kv_table = |kv: usize| rf.kvt + (kv * self.tokens * 16) as u64;
        // Per recurrent state, the rows' own (the host's pages where the device reads them).
        let mut stt = vec![0u64; self.states.len() * self.tokens];
        for (j, &ms) in mss.iter().enumerate() {
            for i in 0..self.states.len() {
                // SAFETY: as above.
                stt[i * self.tokens + j] = unsafe { &*ms }.state(i);
            }
        }
        if !stt.is_empty() && !be.htod(rf.stt, &stt) {
            return false;
        }
        // (`OXINFER_CUDA_ROWS_FUSED=0`: a launch per row of every such op, as the rows' first form.)
        let per_row = std::env::var("OXINFER_CUDA_ROWS_FUSED").is_ok_and(|v| v == "0");
        let bb = b as u32;
        let st = |p: P| (p.ts / 4) as u32;
        let want_logits = logits.is_some() && self.logits.is_some();
        let end = if want_logits { self.ops.len() } else { self.head_from };
        let tr = trace();
        // (`OXINFER_CUDA_DECODE_TRACE=2`: the device time of the step's ops summed per kind of
        // op, from an event after each; `3`: per kind and matvec shape. As a one-token step's.)
        let trace_level = std::env::var("OXINFER_CUDA_DECODE_TRACE").ok();
        let per_op = tr && matches!(trace_level.as_deref(), Some("2" | "3"));
        let by_shape = per_op && trace_level.as_deref() == Some("3");
        let mut events: Vec<(*mut c_void, String)> = Vec::new();
        let mark = |events: &mut Vec<(*mut c_void, String)>, kind: String| {
            let mut e = std::ptr::null_mut();
            // SAFETY: an event of the current context, recorded on the default stream.
            if unsafe { be.cu.cuEventCreate(&mut e, 0) } == 0 {
                unsafe { be.cu.cuEventRecord(e, std::ptr::null_mut()) };
                events.push((e, kind));
            }
        };
        if per_op {
            mark(&mut events, String::new());
        }
        let t0 = std::time::Instant::now();
        self.q8_last.set(Default::default());
        self.xh_last.set(Default::default());
        for &ms in &mss {
            // SAFETY: as above.
            unsafe { &mut *ms }.host_touched = in_place;
        }
        // The step as a graph, as a one-token step's ([`Self::graph`]): what its launches read
        // of a row is in the arena (the inputs, the positions, the tables of the rows' caches
        // and states, written above) or one of the row's device buffers, so a graph serves the
        // steps of the same rows in the same order, on the same buffers. Recorded the second
        // time its rows come; not on prefill plans, whose check may decline a step.
        // On a device with memory of its own, every row's states go down to its session's
        // page-locked ones as their last writer is done, under the later layers' kernels (on
        // the copy stream, or as copy nodes of the graph), as a one-token step's: after the
        // step they are a transfer of every session's states that nothing runs beside. Once
        // the plan has run a step (an op that cannot launch shows at the first), and not on
        // prefill plans, which may decline a step after its kernels.
        // A row whose caller allows it keeps them on the device instead ([`states_kept_on`]):
        // nothing of them crosses the link in the step.
        let lazy = !host && !self.states.is_empty() && self.pf.is_none() && states_kept_on();
        let pins: Vec<Option<Vec<usize>>> = rows
            .iter()
            .map(|r| (lazy && r.states_lazy).then(|| self.pinned_states(r.states)).flatten())
            .collect();
        let keep = pins.iter().any(Option::is_some);
        let directs: Option<Vec<Vec<usize>>> = (!host
            && !keep
            && !self.states.is_empty()
            && self.pf.is_none()
            && !per_row
            && self.async_states()
            && self.ran.load(Ordering::Relaxed)
            && rows_states_async_on())
        .then(|| rows.iter().map(|r| self.pinned_states(r.states)).collect())
        .flatten();
        // (The rows' new keys and values packed as the copies hold them, [`KvPack`]: every row's
        // host caches of their copies' formats.)
        let pack = rows.iter().zip(&mss).all(|(r, &ms)| {
            // SAFETY: as above.
            self.kv_pack_on(unsafe { &*ms }, r.kv.iter().map(|c| c.fmt()))
        });
        let graph_key = (self.pf.is_none() && !per_op && !per_row && rows_graph_on() && !self.graph_off.get()).then(|| {
            let mut k = vec![u64::MAX, end as u64, b as u64];
            for &ms in &mss {
                // SAFETY: as above.
                let m = unsafe { &*ms };
                k.push(m.generation);
                k.extend(m.kv.iter().flat_map(|c| [c.k, c.v]));
                k.extend((0..m.states.len()).map(|i| m.state(i)));
            }
            // (The copy nodes' destinations.)
            k.extend(directs.iter().flatten().flatten().map(|&p| p as u64));
            if pack {
                k.push(KV_PACK_KEY);
            }
            k
        });
        let replay = graph_key
            .as_ref()
            .and_then(|k| self.graph.borrow().iter().find(|(gk, _)| gk == k).map(|g| g.1));
        if let Some(exec) = replay
            && !be.graph_launch(exec)
        {
            return false;
        }
        let replayed = replay.is_some();
        let second = !replayed
            && graph_key.as_ref().is_some_and(|k| {
                let mut seen = self.graph_seen.borrow_mut();
                if let Some(i) = seen.iter().position(|s| s == k) {
                    seen.remove(i);
                    true
                } else {
                    if seen.len() >= self.graphs_kept() {
                        seen.remove(0);
                    }
                    seen.push(k.clone());
                    false
                }
            });
        let recording = second && be.graph_begin();
        // (A recording that ends early: not as graphs from now on.)
        let give_up = || {
            if let Some(exec) = be.graph_end() {
                be.graph_free(exec);
            }
            self.graph_off.set(true);
        };
        let mut states_queued = 0;
        let mut units = UnitRun::new(self);
        for (i, op) in self.ops[..end].iter().enumerate() {
            if replayed {
                break;
            }
            if units.as_mut().is_some_and(|u| !u.at(i, b)) {
                return false;
            }
            self.before_op(i, end);
            let fused = if per_row { None } else { self.launch_norm_q8(op, b) };
            let ok = match *op {
                _ if fused.is_some() => fused == Some(true),
                // One launch for every row where a kernel takes a row per token (the one-token
                // kernel's arithmetic on each).
                COp::Norm {
                    f,
                    x,
                    out,
                    w,
                    mut p,
                    rows: 1,
                    threads,
                } if !per_row => {
                    (p.x_stride, p.o_stride) = (st(x), st(out));
                    let (x, out, w) = (x.a, out.a, w.a);
                    be.launch(f, (bb, 1), threads, &mut args![x, out, w, p])
                }
                COp::Glu { g, u, out, n, gelu, .. } if !per_row => {
                    let (ga, ua, oa, gs, us, os) = (g.a, u.a, out.a, st(g), st(u), st(out));
                    be.launch(rf.glu, (n.div_ceil(256), bb), 256, &mut args![ga, ua, oa, n, gelu, gs, us, os])
                }
                COp::Ew {
                    a, b: eb, out, n, kind, p, ..
                } if !per_row => {
                    let (aa, ba, oa, sa, sb, so) = (a.a, eb.a, out.a, st(a), st(eb), st(out));
                    be.launch(
                        rf.ew,
                        (n.div_ceil(256), bb),
                        256,
                        &mut args![aa, ba, oa, n, kind, p[0], p[1], p[2], sa, sb, so],
                    )
                }
                COp::QsaKey {
                    k,
                    kv,
                    kout,
                    vout,
                    w,
                    cs,
                    p,
                    ..
                } if !per_row => {
                    let kvt = kv_table(kv);
                    let (ka, ko, vo, wa, ca, sp, ks, os, css) = (k.a, kout.a, vout.a, w.a, cs.a, self.sp, st(k), st(kout), st(cs));
                    be.launch(rf.qkey, (1, bb), p.d, &mut args![ka, kvt, ko, vo, wa, ca, sp, p, ks, os, css])
                }
                COp::QsaSel {
                    score_r,
                    q,
                    kv,
                    w,
                    cs,
                    scores,
                    sel,
                    p,
                    blocks,
                    ..
                } if !per_row => {
                    // Each row here has its full score workspace. Only a
                    // prompt plan shares one between tokens.
                    let kvt = kv_table(kv);
                    let (qa, wa, ca, sa, la, sp) = (q.a, w.a, cs.a, scores.a, sel.a, self.sp);
                    let (qs, ss, css, ls, top, r) = (st(q), st(scores), st(cs), st(sel), p.top, p.r);
                    be.launch(score_r, (blocks, bb), 256, &mut args![qa, kvt, wa, sa, ca, sp, p, qs, ss, css])
                        && be.launch(rf.tok.qtopk, (bb, 1), 1024, &mut args![sa, la, sp, top, r, ss, ls])
                }
                COp::QkRope {
                    qkv,
                    qo,
                    kv,
                    kout,
                    vout,
                    qn,
                    kn,
                    cs,
                    p,
                    ..
                } if !per_row && kv < self.kv.len() => {
                    let kvt = kv_table(kv);
                    let (qa, oa, ko, vo, qn, kn, cs, sp, qs, os) =
                        (qkv.a, qo.a, kout.a, vout.a, qn.a, kn.a, cs.a, self.sp, st(qkv), st(qo));
                    be.launch(
                        rf.qk,
                        (p.nh + 2 * p.nkv, bb),
                        p.hd,
                        &mut args![qa, oa, kvt, ko, vo, qn, kn, cs, sp, p, qs, os],
                    )
                }
                COp::Attn {
                    fr,
                    q,
                    out,
                    kv,
                    gate,
                    p,
                    grp,
                    hd,
                    idx,
                    ..
                } if !per_row && !fr.is_null() => {
                    let kvt = kv_table(kv);
                    let (qa, oa, ga, sp, qs, os, gs, part) = (q.a, out.a, gate.a, self.sp, st(q), st(out), st(gate), self.part);
                    let grid = (p.nh / grp, p.splits, bb);
                    (if p.block == 4 {
                        let (ia, is) = (idx.a, st(idx));
                        be.launch3(fr, grid, 256, &mut args![qa, kvt, oa, ga, part, sp, p, ia, qs, os, gs, is])
                    } else {
                        be.launch3(fr, grid, 256, &mut args![qa, kvt, oa, ga, part, sp, p, qs, os, gs])
                    }) && self.launch_combine_t(rf.combine, part, out, gate, sp, p, hd, bb)
                }
                // The recurrent ops: a grid row per row of the step, each on its session's state.
                COp::GdnConv {
                    x,
                    out,
                    state,
                    w,
                    dim,
                    kc,
                    bias,
                    ..
                } if !per_row && x.a != 0 && out.a != 0 => {
                    let stt = rf.stt + (state * self.tokens * 8) as u64;
                    let (xa, oa, wa, xs, os, bias) = (x.a, out.a, w.a, st(x), st(out), bias.a);
                    be.launch(
                        rf.conv,
                        (dim.div_ceil(256), bb),
                        256,
                        &mut args![xa, oa, stt, wa, dim, kc, xs, os, bias],
                    )
                }
                COp::GdnRule {
                    c,
                    z,
                    b: gb,
                    a,
                    out,
                    state,
                    cst,
                    p,
                    threads,
                    ..
                } if !per_row && [c.a, z.a, gb.a, a.a, out.a].iter().all(|&v| v != 0) => {
                    let stt = rf.stt + (state * self.tokens * 8) as u64;
                    let (ca, za, ba, aa, oa, ka) = (c.a, z.a, gb.a, a.a, out.a, cst.a);
                    let (cs, zs, bs, as_, os) = (st(c), st(z), st(gb), st(a), st(out));
                    be.launch(
                        rf.rule,
                        (p.nv, bb),
                        threads,
                        &mut args![ca, za, ba, aa, oa, stt, ka, p, cs, zs, bs, as_, os],
                    )
                }
                // (Its rows are one conversation's.)
                COp::BlockConv { .. } => false,
                COp::QkRope { .. }
                | COp::Attn { .. }
                | COp::GdnConv { .. }
                | COp::GdnRule { .. }
                | COp::Mamba2 { .. }
                | COp::QsaKey { .. }
                | COp::QsaSel { .. } => {
                    // SAFETY: as above; the slots are only read here.
                    (0..b).all(|j| self.launch_op(op, unsafe { &*mss[j] }, j))
                }
                _ => self.launch_tokens(op, unsafe { &*mss[0] }, b),
            };
            if !ok {
                debug(&format!("step of {b} row(s): op {i} of {} did not launch", self.ops.len()));
                if recording {
                    give_up();
                }
                return false;
            }
            self.after_op(op, b);
            if per_op {
                mark(&mut events, if by_shape { op.describe() } else { op.kind().to_string() });
            }
            if let Some(d) = &directs {
                for &st in &self.last_writer[i] {
                    let ok = mss.iter().zip(d).all(|(&ms, d)| {
                        // SAFETY: as above; the slots are only read here.
                        let dev = &unsafe { &*ms }.states;
                        if recording {
                            self.record_state(dev, st, Some(d))
                        } else {
                            self.queue_state(dev, st, Some(d))
                        }
                    });
                    if !ok {
                        if recording {
                            give_up();
                        }
                        // (Copies queued so far land before anything else is done with the states.)
                        unsafe { be.cu.cuStreamSynchronize(self.copy_stream) };
                        return false;
                    }
                    states_queued += 1;
                }
            }
        }
        if pack && !replayed && !self.kv_pack_launch(b) {
            if recording {
                give_up();
            }
            unsafe { be.cu.cuStreamSynchronize(self.copy_stream) };
            return false;
        }
        if units.as_mut().is_some_and(|u| !u.finish()) {
            return false;
        }
        if replayed && directs.is_some() {
            // (The graph's copy nodes, recorded as above.)
            states_queued = self.last_writer[..end].iter().map(|w| w.len()).sum();
        }
        // States no op wrote (none in practice) go down after everything.
        let states_queued = directs.is_some() && states_queued == self.states.len();
        if recording {
            let Some(exec) = be.graph_end() else {
                self.graph_off.set(true);
                return false;
            };
            let mut gs = self.graph.borrow_mut();
            if gs.len() >= self.graphs_kept() {
                be.graph_free(gs.remove(0).1);
            }
            gs.push((graph_key.unwrap_or_default(), exec));
            debug(&format!(
                "plan of {} token(s): a step of {b} rows recorded as a graph ({} kept)",
                self.tokens,
                gs.len()
            ));
            drop(gs);
            if !be.graph_launch(exec) {
                return false;
            }
        }
        if per_op {
            let mut kinds: std::collections::BTreeMap<String, (usize, f64)> = Default::default();
            unsafe { be.cu.cuCtxSynchronize() };
            for w in events.windows(2) {
                let mut ms = 0f32;
                // SAFETY: two recorded events of this context.
                if unsafe { be.cu.cuEventElapsedTime(&mut ms, w[0].0, w[1].0) } == Some(0) {
                    let e = kinds.entry(w[1].1.clone()).or_default();
                    e.0 += 1;
                    e.1 += f64::from(ms) * 1e3;
                }
            }
            for (e, _) in events.drain(..) {
                unsafe { be.cu.cuEventDestroy_v2(e) };
            }
            eprintln!(
                "[cuda decode ops of {b} rows: {:?}]",
                kinds.iter().map(|(k, (n, us))| format!("{k} {n}x {us:.0}us")).collect::<Vec<_>>()
            );
        }
        // A GEMM input out of the f16 halves' range (fast plans): nothing of the step is kept.
        if let Some(pf) = &self.pf {
            let mut flag = 1u32;
            if unsafe { be.cu.cuMemcpyDtoH_v2(&mut flag as *mut u32 as *mut c_void, pf.flag, 4) } != 0 || flag != 0 {
                debug(&format!("step of {b} row(s) declined: an activation outside the GEMMs' range"));
                return false;
            }
        }
        // Results down (each copy waits for the kernels before it on the stream). A step of
        // several tokens writes the pages of its buffers first on a unified-memory device
        // (`be.dtoh`): a prompt's freshly allocated outputs filled by the driver took 80 ms for
        // 10 MB on a DGX Spark, 3 ms written first; one token's reused buffers go straight.
        let dtoh = |dst: &mut [f32], src: u64| {
            if b > 1 {
                be.dtoh(dst, src)
            } else {
                unsafe { be.cu.cuMemcpyDtoH_v2(dst.as_mut_ptr() as *mut c_void, src, dst.len() * 4) == 0 }
            }
        };
        let down = |dst: &mut [f32], (p, n, ts): (u64, usize, usize)| -> bool {
            if ts == n {
                return dtoh(&mut dst[..b * n], p);
            }
            let mut v = vec![0f32; (b - 1) * ts + n];
            if !dtoh(&mut v, p) {
                return false;
            }
            for j in 0..b {
                dst[j * n..(j + 1) * n].copy_from_slice(&v[j * ts..j * ts + n]);
            }
            true
        };
        if !down(hidden, self.hidden) {
            return false;
        }
        let t1 = std::time::Instant::now();
        if let (Some(l), Some((p, n, ts))) = (logits, self.logits)
            && want_logits
            && !(if ts == n {
                self.logits_down(&mut l[..b * n], p)
            } else {
                down(l, (p, n, ts))
            })
        {
            return false;
        }
        let tl = std::time::Instant::now();
        if let (Some(c), Some(cap)) = (capture, self.capture)
            && !down(c, cap)
        {
            return false;
        }
        // Each row's recurrent states, then its new keys and values, back to its session.
        if host && !in_place {
            for (j, r) in rows.iter_mut().enumerate() {
                // SAFETY: as above.
                let ms = unsafe { &mut *mss[j] };
                for (&(p, n), st) in ms.states.iter().zip(r.states.iter_mut()) {
                    let (d, n, one) = (st.as_mut_ptr() as u64, n as u32, 1u32);
                    if !be.launch(self.copy_rows, (n.div_ceil(256), 1), 256, &mut args![p, n, d, n, one]) {
                        return false;
                    }
                }
                ms.states_valid = true;
            }
            if unsafe { be.cu.cuCtxSynchronize() } != 0 {
                return false;
            }
        } else if !in_place {
            for (j, r) in rows.iter_mut().enumerate() {
                // SAFETY: as above.
                let ms = unsafe { &mut *mss[j] };
                if let Some(pin) = &pins[j] {
                    // The states stay where the kernels left them: the host's are stale until
                    // it reads them.
                    let mut v = LAZY.lock().unwrap_or_else(|p| p.into_inner());
                    v.kept.retain(|k| k.slot != ms.generation);
                    v.kept.push(Kept {
                        slot: ms.generation,
                        cu: be.cu.clone(),
                        ctx: be.ctx as usize,
                        items: pin.iter().zip(&ms.states).map(|(&h, &(d, n))| (h, d, n * 4)).collect(),
                    });
                    v.flag();
                    ms.states_valid = true;
                    continue;
                }
                let direct = states_queued || self.pinned_states(r.states).is_some();
                if !self.states_down(&ms.states, r.states, states_queued, direct) {
                    return false;
                }
                // (The host's are the device's again.)
                kept_forget(ms.generation);
                ms.states_valid = true;
            }
        }
        self.ran.store(true, Ordering::Relaxed);
        let ts = std::time::Instant::now();
        // The new keys and values: into the page-locked buffer (on a discrete card), then from
        // there into every row's caches in one parallel region (8 rows of Llama-3.2-1B: 0.5
        // MB, 75 us down into pageable memory and 100 us of appends one after the other
        // before).
        if pack {
            let Some(bytes) = self.kv_pack_down(b) else {
                return false;
            };
            let tk = std::time::Instant::now();
            for (j, r) in rows.iter_mut().enumerate() {
                // SAFETY: as above.
                let ms = unsafe { &mut *mss[j] };
                for (i, (m, c)) in ms.kv.iter_mut().zip(r.kv.iter_mut()).enumerate() {
                    // SAFETY: down just now.
                    unsafe { self.kv_pack_put(None, i, c, b, j, 1) };
                    c.kept = c.len;
                    c.kept_k = c.len;
                    m.synced = r.pos + 1;
                }
            }
            if tr {
                eprintln!(
                    "[cuda decode step of {b} rows: ops {:.0} us, the head's rows, states and caches {:.0} us (logits {:.0}, states {:.0}, new keys and values down ({:.3} MB, as the copies hold them) {:.0} and into the caches {:.0})]",
                    (t1 - t0).as_secs_f64() * 1e6,
                    t1.elapsed().as_secs_f64() * 1e6,
                    (tl - t1).as_secs_f64() * 1e6,
                    (ts - tl).as_secs_f64() * 1e6,
                    bytes as f64 / 1e6,
                    (tk - ts).as_secs_f64() * 1e6,
                    tk.elapsed().as_secs_f64() * 1e6
                );
            }
            return true;
        }
        let kvb = self.kvout.1 * 4;
        let pinned = if kvb > 0 && !super::integrated() && stage_on() {
            match self.staged(self.kvout.0, kvb) {
                Some(Some(p)) => Some(p),
                Some(None) => return false,
                None => None,
            }
        } else {
            None
        };
        let mut kvo_own = Vec::new();
        let kvo: &[f32] = match pinned {
            // SAFETY: the page-locked buffer holds the `kvout.1` floats just copied, untouched
            // until the next copy into it (after this step).
            Some(p) => unsafe { std::slice::from_raw_parts(p, self.kvout.1) },
            None => {
                kvo_own.resize(self.kvout.1, 0f32);
                if !kvo_own.is_empty() && !dtoh(&mut kvo_own, self.kvout.0) {
                    return false;
                }
                &kvo_own
            }
        };
        let tk = std::time::Instant::now();
        {
            let mut items: Vec<(&mut crate::model::LayerCache, &[f32], &[f32])> = Vec::new();
            for (j, r) in rows.iter_mut().enumerate() {
                // SAFETY: as above.
                let ms = unsafe { &mut *mss[j] };
                let mut o = 0;
                for (i, (m, c)) in ms.kv.iter_mut().zip(r.kv.iter_mut()).enumerate() {
                    let row = self.kv[i].0 * self.kv[i].1;
                    let tr = self.tokens * row;
                    items.push((
                        &mut **c,
                        &kvo[o + j * row..o + (j + 1) * row],
                        &kvo[o + tr + j * row..o + tr + (j + 1) * row],
                    ));
                    m.synced = r.pos + 1;
                    o += 2 * tr;
                }
            }
            crate::model::LayerCache::push_all(&mut items, 1);
            for (c, _, _) in items.iter_mut() {
                c.kept = c.len;
                c.kept_k = c.len;
            }
        }
        if tr {
            eprintln!(
                "[cuda decode step of {b} rows: ops {:.0} us, the head's rows, states and caches {:.0} us (logits {:.0}, states {:.0}, new keys and values down {:.0} and into the caches {:.0})]",
                (t1 - t0).as_secs_f64() * 1e6,
                t1.elapsed().as_secs_f64() * 1e6,
                (tl - t1).as_secs_f64() * 1e6,
                (ts - tl).as_secs_f64() * 1e6,
                (tk - ts).as_secs_f64() * 1e6,
                tk.elapsed().as_secs_f64() * 1e6
            );
        }
        true
    }
}

/// Whether the room a request waits for on the card may come back: other requests of its
/// model run, or requests of other models do ([`crate::batch::others_running_anywhere`])
/// while sessions hold memory of the card (the waiting request has let go of its own: KV
/// copies of the sessions requests run on, since the idle ones' were freed, or the buffers
/// of a model whose sessions live on the device). The card is every model's: a request
/// alone on its model went on on the CPU while another model's requests held the card for
/// the length of their replies.
fn others_hold_room() -> bool {
    crate::batch::others_running()
        || (crate::batch::others_running_anywhere() && (KV_HELD.load(Ordering::Relaxed) > 0 || crate::inkling::device_sessions_bytes() > 0))
}

impl CudaPlan<'_> {
    /// Before a step of the request's own (not a row of a batched one) takes the plan: when
    /// the session's KV copy must be made anew to hold `pos + t` positions and the device
    /// (a discrete card, or the system's memory on a unified-memory device, where the copy
    /// is an allocation of its own too) has no memory for it, the copies of idle sessions are freed
    /// ([`crate::gpu::decode::make_room`]); and when that is not enough while other requests
    /// run on the model, this one lets go of its own copy and waits for memory, out of the
    /// model's turn ([`crate::batch::parked`]), instead of running the step, and every step
    /// after it, on the CPU; so too while requests of other models run and hold the card
    /// ([`others_hold_room`]) (8 requests with prompts of 15k tokens on Qwen3.5-4B on a 16 GB
    /// card: the prompts read at 64 tok/s and answered at 16 tok/s; docs/server.md). With no
    /// other request running, of any model, nothing would end the wait: the step goes on once the request
    /// has let go of its own copies, on the CPU when the memory is still not there.
    fn await_kv_room(&self, slot: &mut Slot, pos: usize, t: usize) {
        if crate::batch::in_batch() {
            return;
        }
        let ms = slot
            .0
            .as_mut()
            .and_then(|b| b.downcast_mut::<CudaSlot>())
            .filter(|m| m.layout == self.layout);
        if ms
            .as_ref()
            .is_some_and(|m| m.kv_arena != 0 && m.kv.iter().all(|k| k.holds(pos + t)))
        {
            return;
        }
        let mut ms = ms;
        // (As `sync_kv` takes it.)
        let cap = ms
            .as_ref()
            .filter(|m| m.kv_arena != 0)
            .and_then(|m| m.kv.iter().map(|k| k.cap).min())
            .unwrap_or(0);
        // (The host caches' limit is not known here: the estimate may be past it.)
        let least = kv_least(cap, pos + t, usize::MAX);
        let bytes = 2 * self
            .kv
            .iter()
            .zip(&self.ring)
            .zip(&self.kv_half)
            .map(|((&(n, hd), &r), &f)| {
                (if r > 0 { least.min(r) } else { least } * crate::model::kv_row_bytes(f, n, hd)).next_multiple_of(256)
            })
            .sum::<usize>();
        let cu = &self.be.cu;
        // What the request's other slots gave up while it waits ([`crate::gpu::decode::beside`]):
        // their next passes make those copies again, so the wait is for that room too
        // (waiting for this copy alone, a round's target and draft took each other's in turn).
        let beside = std::cell::Cell::new(0usize);
        // (The old copy is held until the new one has its rows: both at once.)
        let fits = || {
            let free = match kv_budget() {
                Some(b) => b.saturating_sub(KV_HELD.load(Ordering::Relaxed)) + KV_MARGIN,
                None => {
                    let (mut free, mut all) = (0usize, 0usize);
                    unsafe { cu.cuMemGetInfo_v2(&mut free, &mut all) };
                    super::usable_free(free, all)
                }
            };
            free >= bytes + beside.get() + KV_MARGIN
        };
        let mut waited = false;
        while !fits() {
            if crate::gpu::decode::make_room() {
                continue;
            }
            if crate::batch::cancelled() {
                return;
            }
            // Its own copy goes before it waits, and also when no other request runs: a copy
            // that grows is made beside the old one, and a reply that passed 8192 positions
            // alone on a 16 GB card (4.6 GB beside 2.3, Qwen3-8B) found no memory for both
            // and went on on the CPU, where the new one alone fits (the host's caches are
            // copied up again).
            // (A kept card-plan slot's copies first: its next prompt sends them up again.)
            if let Some(m) = ms.as_deref_mut()
                && (m.card.release_kv() > 0 || m.release_kv() > 0)
            {
                continue;
            }
            // A request that waits holds no copy: not its other sessions' either (a drafted
            // request's target and draft).
            let more = crate::gpu::decode::release_beside();
            if more > 0 {
                beside.set(beside.get() + more);
                continue;
            }
            if !others_hold_room() {
                return;
            }
            if !std::mem::replace(&mut waited, true) {
                KV_WAITS.fetch_add(1, Ordering::Relaxed);
                debug(&format!("a step waits for {} kB for its KV copies", bytes >> 10));
            }
            // Without the model's turn and as a request that is not running, until the
            // memory is there, an idle session can give it, or no other request runs. (And
            // every second in the model's turn again: an idle session whose state the device
            // has to move is asked there.)
            let t0 = std::time::Instant::now();
            crate::batch::parked(|| {
                loop {
                    std::thread::sleep(std::time::Duration::from_millis(50));
                    if fits() || !others_hold_room() || crate::batch::cancelled() || t0.elapsed().as_secs() >= 1 {
                        return;
                    }
                    if crate::gpu::decode::make_room() {
                        return;
                    }
                }
            });
            if !self.be.bind() {
                return;
            }
        }
    }

    /// [`DecodePlan::step`], but for the end of a step on the host's states in place.
    fn step_at(&self, slot: &mut Slot, s: Step) -> bool {
        let be = self.be;
        let t = s.t;
        if t == 0
            || t > self.tokens
            || s.kv.len() != self.kv.len()
            || s.rope_cs.len() != 2 * t * self.rope_halves.iter().sum::<usize>()
            || s.x.len() != t * self.input.1
            || self.input2.is_some_and(|(_, n, _)| s.x2.len() != t * n)
            || s.hidden.len() < t * self.hidden.1
            || s.capture
                .as_ref()
                .is_some_and(|c| self.capture.is_none_or(|(_, n, _)| c.len() < t * n))
            || s.states.len() != self.states.len()
            || s.states.iter().zip(&self.states).any(|(a, &n)| a.len() != n)
            || s.params.is_some()
            || !be.bind()
        {
            debug("step: inputs do not match the plan");
            return false;
        }
        self.await_kv_room(slot, s.pos, t);
        let Some(_g) = self.step_lock(false) else { return false };
        check(be, || format!("what ran before a step of {t} token(s)"));
        let Some(ms) = self.slot(slot) else { return false };
        check(be, || "the session's buffers were made".into());
        let pos = s.pos;
        let tk = std::time::Instant::now();
        if !self.sync_kv(ms, s.kv, pos, t) {
            debug("step: KV caches could not be synced (VRAM?)");
            return false;
        }
        check(be, || "the KV caches were synced".into());
        let tr = trace();
        let t0 = std::time::Instant::now();
        // On a device that reads the host's pages, steps read and write the session's states
        // where they are (no copy up or down; the device's copies are then stale; a rewind
        // replays on them in place too). Not with a check that may decline the step after its
        // kernels ran (`pf`: the fast multi-token plans).
        let in_place = self.in_place();
        // States a rewind is still sending down (`replay_at`): the kernels wait for each one's
        // copy before writing it, unless the host's states are read first.
        let was_pend = ms.pend_on;
        if ms.pend_on && (in_place || !(s.states_kept && ms.states_valid)) {
            settle_host();
            ms.pend_on = false;
        }
        if in_place {
            ms.host_at = s.states.iter_mut().map(|st| st.as_mut_ptr() as u64).collect();
        } else if !(s.states_kept && ms.states_valid) {
            // (What a batched step left on the device only comes down first.)
            kept_down(ms.generation);
            if !self.states_up(ms, s.states) {
                return false;
            }
        }
        // Until this step has written its states back.
        ms.states_valid = false;
        if self.snapshots() {
            // The states before the step, for a rewind inside it (`replay_recurrent`): from the
            // host's in place, by a kernel.
            for (i, (&(p, n), &d)) in ms.states.iter().zip(&ms.snap).enumerate() {
                let ok = if in_place {
                    let (h, n, one) = (ms.host_at[i], n as u32, 1u32);
                    be.launch(self.copy_rows, (n.div_ceil(256), 1), 256, &mut args![h, n, d, n, one])
                } else {
                    unsafe { be.cu.cuMemcpyDtoD_v2(d, p, n * 4) == 0 }
                };
                if !ok {
                    return false;
                }
            }
        }
        let t1 = std::time::Instant::now();
        let n_launch0 = super::LAUNCHES.get();
        // Inputs: rows `ts` floats apart; per token (position, first position, tokens, index);
        // each RoPE table's rows.
        let rows = |src: &[f32], n: usize, ts: usize| -> Vec<f32> {
            let mut v = vec![0f32; (t - 1) * ts + n];
            for j in 0..t {
                v[j * ts..j * ts + n].copy_from_slice(&src[j * n..(j + 1) * n]);
            }
            v
        };
        let sp: Vec<u32> = (0..t).flat_map(|j| [(pos + j) as u32, pos as u32, t as u32, j as u32]).collect();
        if !be.htod(self.input.0, &rows(s.x, self.input.1, self.input.2))
            || self.input2.is_some_and(|(p, n, ts)| !be.htod(p, &rows(s.x2, n, ts)))
            || !be.htod(self.sp, &sp)
        {
            return false;
        }
        let (mut src, mut dst) = (0, self.cs);
        for &half in &self.rope_halves {
            let n = t * 2 * half;
            if n > 0 && !be.htod(dst, &s.rope_cs[src..src + n]) {
                return false;
            }
            src += n;
            dst += (self.tokens * 2 * half * 4) as u64;
        }
        if let Some(pf) = &self.pf
            && !(be.htod(pf.flag, &[0u32]) && be.htod(pf.tops, &vec![0u32; self.rscale.len().max(1)]))
        {
            return false;
        }
        if !self.strengths.1.is_empty() {
            let v: Vec<f32> = self.strengths.1.iter().map(|s| s.get()).collect();
            if !be.htod(self.strengths.0, &v) {
                return false;
            }
        }
        let want_logits = s.logits.is_some() && self.logits.is_some();
        let end = if want_logits { self.ops.len() } else { self.head_from };
        // The states go down as their last writer is done, under the later layers' kernels: on
        // the copy stream, or in a graph a copy node after that writer. (Measured on
        // Qwen4-35B-A3B, RTX PRO 6000: one-token steps as a CUDA graph with the states down after
        // it decoded at 109 tok/s, against 121 with the states going down on the copy stream.)
        let queue = !in_place && self.async_states();
        // Straight into page-locked host states only where a failed step cannot leave them
        // half written: once this plan has run a step (an op that cannot launch shows at the
        // first), and on prefill plans (which may decline a step after its kernels) with the
        // states from before the step kept on the device to put back ([`Self::pf_snapshot`]).
        let ran = ms.last.0 == self.id || self.ran.load(Ordering::Relaxed);
        let direct = if self.pf.is_none() {
            ran.then(|| self.pinned_states(s.states)).flatten()
        } else if ran && queue && pf_direct_on() {
            self.pinned_states(s.states).filter(|_| self.pf_snapshot(ms))
        } else {
            None
        };
        let restore = self.pf.is_some() && direct.is_some();
        let mut queued = 0;
        let trace_level = std::env::var("OXINFER_CUDA_DECODE_TRACE").ok();
        let per_op = tr && matches!(trace_level.as_deref(), Some("2" | "3"));
        let by_shape = per_op && trace_level.as_deref() == Some("3");
        let mut kinds: std::collections::BTreeMap<String, (usize, f64)> = Default::default();
        // (`OXINFER_CUDA_DECODE_TRACE=2`: an event after each op, the device time between them
        // summed per kind of op; `3`: per kind and matvec shape.)
        let mut events: Vec<(*mut c_void, String)> = Vec::new();
        let mark = |events: &mut Vec<(*mut c_void, String)>, kind: String| {
            let mut e = std::ptr::null_mut();
            // SAFETY: an event of the current context, recorded on the default stream.
            if unsafe { be.cu.cuEventCreate(&mut e, 0) } == 0 {
                unsafe { be.cu.cuEventRecord(e, std::ptr::null_mut()) };
                events.push((e, kind));
            }
        };
        if per_op {
            mark(&mut events, String::new());
        }
        self.q8_last.set(Default::default());
        self.xh_last.set(Default::default());
        // The new keys and values down under the later layers' kernels (prefill plans).
        let row_floats: usize = self.kv.iter().map(|&(n, hd)| n * hd).sum();
        let mut stager = (!self.kv_stream.is_null()
            && !self.kv_pinned.is_null()
            && !s.scratch
            && self.kv_events.len() == self.kv.len()
            && s.kv.len() == self.kv.len()
            && t * row_floats >= KV_ASYNC_MIN)
            .then(|| {
                let mut o = 0;
                let mut jobs = Vec::with_capacity(self.kv.len());
                for (i, c) in s.kv.iter_mut().enumerate() {
                    let row = self.kv[i].0 * self.kv[i].1;
                    let tr = self.tokens * row;
                    let (dk, dv) = c.stage(t);
                    // SAFETY: offsets within the `kvout.1` floats of the pinned buffer.
                    let (sk, sv) = unsafe { (self.kv_pinned.add(o), self.kv_pinned.add(o + tr)) };
                    // (A half or q8 cache beside a copy of its format takes that copy's rows:
                    // fewer bytes down and nothing to round, the bits the kernels wrote.)
                    let same = ms.kv.get(i).is_some_and(|m| m.fmt == c.fmt() && m.k != 0) && kv_down_half();
                    let kind = match (c.fmt(), same) {
                        (KvFmt::F16, false) => StageKind::Round,
                        (KvFmt::F16, true) => StageKind::Half,
                        (KvFmt::Q8, false) => StageKind::Quant,
                        (KvFmt::Q8, true) => StageKind::Q8,
                        _ => StageKind::F32,
                    };
                    jobs.push(StageJob {
                        ev: self.kv_events[i].1 as usize,
                        sk: sk as usize,
                        sv: sv as usize,
                        dk: dk as usize,
                        dv: dv as usize,
                        n: t * row,
                        kind,
                        hd: self.kv[i].1,
                    });
                    o += 2 * tr;
                }
                KvStager::new(be, jobs)
            });
        let kv_offsets: Vec<usize> = self
            .kv
            .iter()
            .scan(0usize, |o, &(n, hd)| {
                let at = *o;
                *o += 2 * self.tokens * n * hd;
                Some(at)
            })
            .collect();
        // A single-token step without copies interleaved runs as a graph: replayed when recorded
        // for the same ops and device buffers, else recorded (the launches below become its
        // nodes) and then run.
        // (Steps of several tokens: the decode plans', not a prompt's, whose checks may decline
        // a step; the states' copies down as copy nodes of the graph.)
        let graph_t = t == 1 || (t <= GRAPH_MAX_T && self.pf.is_none() && mt_graph_on());
        // (The new keys and values packed as the copies hold them for host caches of their
        // formats, [`KvPack`]: the pack's launch the step's last, and in its graph.)
        let pack = stager.is_none() && !s.scratch && self.kv_pack_on(ms, s.kv.iter().map(|c| c.fmt()));
        let graph_key = (graph_t && !per_op && stager.is_none() && !self.graph_off.get()).then(|| {
            let mut k = vec![ms.generation, end as u64, t as u64, queue as u64];
            k.extend(ms.kv.iter().flat_map(|m| [m.k, m.v]));
            k.extend((0..ms.states.len()).map(|i| ms.state(i)));
            if queue {
                k.extend(direct.iter().flatten().map(|&p| p as u64));
            }
            if pack {
                k.push(KV_PACK_KEY);
            }
            k
        });
        let replay = graph_key
            .as_ref()
            .and_then(|k| self.graph.borrow().iter().find(|(gk, _)| gk == k).map(|g| g.1));
        if ms.pend_on && graph_key.is_some() {
            // (Outside the graph: all of them first.)
            for &e in &ms.pend {
                if unsafe { be.cu.cuStreamWaitEvent(std::ptr::null_mut(), e, 0) } != 0 {
                    return false;
                }
            }
            ms.pend_on = false;
        }
        if let Some(exec) = replay
            && !be.graph_launch(exec)
        {
            return false;
        }
        ms.host_touched = in_place;
        let replayed = replay.is_some();
        // A step is recorded the second time its key comes (recording one costs about as much
        // as running it op by op: 1800 nodes, 4-5 ms on Qwen4-35B-A3B; a verification's last
        // passes, cut short by the reply's length, have lengths that never come again).
        let second = !replayed
            && graph_key.as_ref().is_some_and(|k| {
                let mut seen = self.graph_seen.borrow_mut();
                if let Some(i) = seen.iter().position(|s| s == k) {
                    seen.remove(i);
                    true
                } else {
                    if seen.len() >= self.graphs_kept() {
                        seen.remove(0);
                    }
                    seen.push(k.clone());
                    false
                }
            });
        let recording = second && be.graph_begin();
        let mut units = UnitRun::new(self);
        // (A card plan's layers: each one's weights into its slot, the next one's under it.)
        let mut card = match self.card.as_ref().map(|c| c.run()) {
            Some(None) => return false,
            r => r.flatten(),
        };
        let can_pair = units.is_none() && card.is_none() && self.pf.is_some() && !self.fast_mt && t > 1;
        let mut paired = false;
        for (i, op) in self.ops[..end].iter().enumerate() {
            if replayed {
                break;
            }
            if paired {
                paired = false;
                continue;
            }
            if units.as_mut().is_some_and(|u| !u.at(i, t)) || card.as_mut().is_some_and(|c| !c.at(i)) {
                return false;
            }
            self.before_op(i, end);
            if ms.pend_on {
                for &st in &self.first_writer[i] {
                    if unsafe { be.cu.cuStreamWaitEvent(std::ptr::null_mut(), ms.pend[st], 0) } != 0 {
                        return false;
                    }
                }
            }
            let launched = if can_pair
                && let Some(next) = self.ops[..end].get(i + 1)
                && let Some(ok) = self
                    .launch_hc_norm(op, next, self.ops[..end].get(i + 2), t)
                    .or_else(|| self.launch_hc_read(op, next, t))
            {
                paired = true;
                ok
            } else {
                self.launch_tokens(op, ms, t)
            };
            if !recording {
                check(be, || {
                    format!("op {i} of {} ({}) in a step of {t} token(s)", self.ops.len(), op.describe())
                });
            }
            if !launched {
                debug(&format!("step of {t} token(s): op {i} of {} did not launch", self.ops.len()));
                if recording {
                    // Not as a graph from now on (the step falls back as before).
                    if let Some(exec) = be.graph_end() {
                        be.graph_free(exec);
                    }
                    self.graph_off.set(true);
                }
                return false;
            }
            self.after_op(op, t);
            if per_op {
                mark(&mut events, if by_shape { op.describe() } else { op.kind().to_string() });
            }
            if let Some(sg) = &stager {
                for &c in &self.kv_writer[i] {
                    let cu = &be.cu;
                    let row = self.kv[c].0 * self.kv[c].1;
                    let (o, tr, (ev, done)) = (kv_offsets[c], self.tokens * row, self.kv_events[c]);
                    let src = self.kvout.0 + 4 * o as u64;
                    let kind = sg.kind(c);
                    let half = matches!(kind, Some(StageKind::Half | StageKind::Q8));
                    // SAFETY: the pinned buffer holds `kvout.1` floats (the half rows of the
                    // device's copy, of positions `pos .. pos + t` from its ring's rows, in the
                    // first half of each cache's room); the stager waits for `done`.
                    let ok = unsafe {
                        cu.cuEventRecord(ev, std::ptr::null_mut()) == 0
                            && cu.cuStreamWaitEvent(self.kv_stream, ev, 0) == 0
                            && if half {
                                let m = &ms.kv[c];
                                let rb = m.rb(self.kv[c].0, self.kv[c].1);
                                [(m.k, o), (m.v, o + tr)].into_iter().all(|(d, at)| {
                                    let pin = self.kv_pinned.add(at) as *mut u8;
                                    crate::gpu::decode::ring_runs(pos, pos + t, m.ring).all(|(p, r, n)| {
                                        cu.cuMemcpyDtoHAsync_v2(
                                            pin.add((p - pos) * rb) as *mut c_void,
                                            d + (r * rb) as u64,
                                            n * rb,
                                            self.kv_stream,
                                        ) == 0
                                    })
                                })
                            } else {
                                cu.cuMemcpyDtoHAsync_v2(self.kv_pinned.add(o) as *mut c_void, src, t * row * 4, self.kv_stream) == 0
                                    && cu.cuMemcpyDtoHAsync_v2(
                                        self.kv_pinned.add(o + tr) as *mut c_void,
                                        src + 4 * tr as u64,
                                        t * row * 4,
                                        self.kv_stream,
                                    ) == 0
                            }
                            && cu.cuEventRecord(done, self.kv_stream) == 0
                    };
                    if !ok {
                        return false;
                    }
                    sg.send(c);
                }
            }
            if queue {
                for &st in &self.last_writer[i] {
                    let ok = if recording {
                        self.record_state(&ms.states, st, direct.as_deref())
                    } else {
                        self.queue_state(&ms.states, st, direct.as_deref())
                    };
                    if !ok {
                        if recording {
                            if let Some(exec) = be.graph_end() {
                                be.graph_free(exec);
                            }
                            self.graph_off.set(true);
                        }
                        return false;
                    }
                    queued += 1;
                }
            }
        }
        if pack && !replayed && !self.kv_pack_launch(t) {
            if recording {
                if let Some(exec) = be.graph_end() {
                    be.graph_free(exec);
                }
                self.graph_off.set(true);
            }
            return false;
        }
        if units.as_mut().is_some_and(|u| !u.finish()) || card.take().is_some_and(|c| !c.finish()) {
            return false;
        }
        if replayed && queue {
            // (The graph's copy nodes, recorded as above.)
            queued = self.last_writer[..end].iter().map(|w| w.len()).sum();
        }
        if recording {
            let Some(exec) = be.graph_end() else {
                self.graph_off.set(true);
                return false;
            };
            let mut gs = self.graph.borrow_mut();
            if gs.len() >= self.graphs_kept() {
                be.graph_free(gs.remove(0).1);
            }
            gs.push((graph_key.unwrap_or_default(), exec));
            debug(&format!(
                "plan of {} token(s): a step of {t} recorded as a graph ({} kept)",
                self.tokens,
                gs.len()
            ));
            drop(gs);
            if !be.graph_launch(exec) {
                return false;
            }
        }
        if ms.pend_on {
            // States no op of the step wrote (none in practice): their copies before what follows.
            for &e in &ms.pend {
                if unsafe { be.cu.cuStreamWaitEvent(std::ptr::null_mut(), e, 0) } != 0 {
                    return false;
                }
            }
            ms.pend_on = false;
        }
        // States no op wrote (none in practice) go down after everything.
        let queued = queue && queued == self.states.len();
        if per_op {
            unsafe { be.cu.cuCtxSynchronize() };
            for w in events.windows(2) {
                let mut ms = 0f32;
                // SAFETY: two recorded events of this context.
                if unsafe { be.cu.cuEventElapsedTime(&mut ms, w[0].0, w[1].0) } == Some(0) {
                    let e = kinds.entry(w[1].1.clone()).or_default();
                    e.0 += 1;
                    e.1 += f64::from(ms) * 1e3;
                }
            }
            for (e, _) in events.drain(..) {
                unsafe { be.cu.cuEventDestroy_v2(e) };
            }
            eprintln!(
                "[cuda decode ops t={t}: {:?}]",
                kinds.iter().map(|(k, (n, us))| format!("{k} {n}x {us:.0}us")).collect::<Vec<_>>()
            );
        }
        let tl = std::time::Instant::now();
        let n_launch = super::LAUNCHES.get() - n_launch0;
        if tr {
            unsafe { be.cu.cuCtxSynchronize() };
        }
        let t2 = std::time::Instant::now();
        // A GEMM input out of the f16 halves' range: nothing of the step is kept (the caches and
        // the states are still the host's).
        if let Some(pf) = &self.pf {
            let mut flag = 1u32;
            if unsafe { be.cu.cuMemcpyDtoH_v2(&mut flag as *mut u32 as *mut c_void, pf.flag, 4) } != 0 || flag != 0 {
                debug(&format!("step of {t} token(s) declined: an activation outside the GEMMs' range"));
                if self.rescale(pf) {
                    self.rescaled.set(true);
                }
                // Copies queued for the states must not land in the pinned buffer later.
                if !self.copy_stream.is_null() {
                    unsafe { be.cu.cuStreamSynchronize(self.copy_stream) };
                }
                if restore {
                    // The host's states as they were before the step.
                    let ok = unsafe { be.cu.cuCtxSynchronize() } == 0
                        && ms
                            .snap
                            .iter()
                            .zip(s.states.iter_mut())
                            .all(|(&d, st)| unsafe { be.cu.cuMemcpyDtoH_v2(st.as_mut_ptr() as *mut c_void, d, st.len() * 4) == 0 });
                    assert!(
                        ok,
                        "CUDA: the recurrent states from before a declined prompt step could not be read back"
                    );
                }
                return false;
            }
        }
        // Results down (each copy waits for the kernels before it on the stream). A step of
        // several tokens writes the pages of its buffers first on a unified-memory device
        // (`be.dtoh`): a prompt's freshly allocated outputs filled by the driver took 80 ms for
        // 10 MB on a DGX Spark, 3 ms written first; one token's reused buffers go straight.
        let dtoh = |dst: &mut [f32], src: u64| {
            if t > 1 {
                be.dtoh(dst, src)
            } else {
                unsafe { be.cu.cuMemcpyDtoH_v2(dst.as_mut_ptr() as *mut c_void, src, dst.len() * 4) == 0 }
            }
        };
        let down = |dst: &mut [f32], (p, n, ts): (u64, usize, usize)| -> bool {
            if t == 1 || ts == n {
                return dtoh(&mut dst[..t * n], p);
            }
            let mut v = vec![0f32; (t - 1) * ts + n];
            if !dtoh(&mut v, p) {
                return false;
            }
            for j in 0..t {
                dst[j * n..(j + 1) * n].copy_from_slice(&v[j * ts..j * ts + n]);
            }
            true
        };
        if !down(s.hidden, self.hidden) {
            return false;
        }
        if let (Some(l), Some((p, n, ts))) = (s.logits, self.logits)
            && want_logits
        {
            // Callers may take fewer logits per token than the head computes.
            let n2 = n.min(l.len() / t);
            if n2 == n {
                let ok = if ts == n || t == 1 {
                    self.logits_down(&mut l[..t * n], p)
                } else {
                    down(l, (p, n, ts))
                };
                if !ok {
                    return false;
                }
            } else {
                for j in 0..t {
                    if !dtoh(&mut l[j * n2..(j + 1) * n2], p + (j * ts * 4) as u64) {
                        return false;
                    }
                }
            }
        }
        if let (Some(c), Some(cap)) = (s.capture, self.capture)
            && !down(c, cap)
        {
            return false;
        }
        let t3 = std::time::Instant::now();
        if was_pend {
            // (Landed before the kernels that just ran: only the host's flag is left.)
            settle_host();
        }
        if !in_place && !self.states_down(&ms.states, s.states, queued, direct.is_some()) {
            return false;
        }
        // (The host's states are the device's again.)
        kept_forget(ms.generation);
        if tr {
            // The host's time between the last step's end and this one's start.
            static LAST: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
            let mut last = LAST.lock().unwrap();
            let gap = last.map_or(0.0, |l| tk.saturating_duration_since(l).as_secs_f64() * 1e6);
            eprintln!(
                "[cuda decode step t={t}: KV caches up {:.0} us, states up {:.0} us, ops {:.0} us ({n_launch} launches in {:.0}), results {:.0} us, states down {:.0} us; {gap:.0} us since the last step]",
                (t0 - tk).as_secs_f64() * 1e6,
                (t1 - t0).as_secs_f64() * 1e6,
                (t2 - t1).as_secs_f64() * 1e6,
                (tl - t1).as_secs_f64() * 1e6,
                (t3 - t2).as_secs_f64() * 1e6,
                t3.elapsed().as_secs_f64() * 1e6
            );
            *last = Some(std::time::Instant::now());
        }
        // (In place, the device's copies are not the states.)
        ms.states_valid = !in_place;
        ms.last = (self.id, t);
        self.ran.store(true, Ordering::Relaxed);
        if s.scratch {
            for m in ms.kv.iter_mut() {
                m.synced = m.synced.min(pos);
            }
            return true;
        }
        if let Some(mut sg) = stager.take() {
            let t4 = std::time::Instant::now();
            if !sg.finish() {
                return false;
            }
            if tr {
                eprintln!(
                    "[cuda decode step t={t}: {:.0} us more for the new keys and values to be in the session's caches]",
                    t4.elapsed().as_secs_f64() * 1e6
                );
            }
            for (m, c) in ms.kv.iter_mut().zip(s.kv.iter_mut()) {
                // SAFETY: the stager wrote every staged key and value.
                unsafe { c.commit(t) };
                c.kept = c.len;
                c.kept_k = c.len;
                m.synced = pos + t;
            }
            return true;
        }
        if pack {
            let t4 = std::time::Instant::now();
            let Some(bytes) = self.kv_pack_down(t) else {
                return false;
            };
            let t5 = std::time::Instant::now();
            for (i, (m, c)) in ms.kv.iter_mut().zip(s.kv.iter_mut()).enumerate() {
                // SAFETY: down just now.
                unsafe { self.kv_pack_put(None, i, c, t, 0, t) };
                c.kept = c.len;
                c.kept_k = c.len;
                m.synced = pos + t;
            }
            if tr {
                eprintln!(
                    "[cuda decode step t={t}: the new keys and values ({:.3} MB, as the copies hold them) down in {:.0} us, into the session's caches in {:.0} us]",
                    bytes as f64 / 1e6,
                    (t5 - t4).as_secs_f64() * 1e6,
                    t5.elapsed().as_secs_f64() * 1e6
                );
            }
            return true;
        }
        let t4 = std::time::Instant::now();
        let mut kvo_vec = Vec::new();
        let kvo: &mut [f32] = if self.kv_pinned.is_null() {
            kvo_vec.resize(self.kvout.1, 0f32);
            &mut kvo_vec
        } else {
            // SAFETY: `kvout.1` floats of pinned memory owned by the plan; steps hold its lock.
            unsafe { std::slice::from_raw_parts_mut(self.kv_pinned, self.kvout.1) }
        };
        if !kvo.is_empty() && !dtoh(kvo, self.kvout.0) {
            return false;
        }
        let t5 = std::time::Instant::now();
        let mut o = 0;
        let mut items = Vec::with_capacity(ms.kv.len());
        for (i, (m, c)) in ms.kv.iter_mut().zip(s.kv.iter_mut()).enumerate() {
            let row = self.kv[i].0 * self.kv[i].1;
            let tr = self.tokens * row;
            items.push((&mut **c, &kvo[o..o + t * row], &kvo[o + tr..o + tr + t * row]));
            o += 2 * tr;
            m.synced = pos + t;
        }
        // One parallel copy for every layer (a region per layer was ~10 ms of a 512-token step).
        if items.iter().map(|(_, k, v)| k.len() + v.len()).sum::<usize>() >= 1 << 17 {
            crate::model::LayerCache::push_all(&mut items, t);
        } else {
            for (c, k, v) in items.iter_mut() {
                c.push(k, v, t);
            }
        }
        for (c, ..) in items {
            c.kept = c.len;
            c.kept_k = c.len;
        }
        if tr {
            // (What the host does of a pass after the kernels: a prompt's time past them.)
            eprintln!(
                "[cuda decode step t={t}: the new keys and values ({:.1} MB) down in {:.0} us, into the session's caches in {:.0} us]",
                kvo.len() as f64 * 4.0 / 1e6,
                (t5 - t4).as_secs_f64() * 1e6,
                t5.elapsed().as_secs_f64() * 1e6
            );
        }
        true
    }
}

impl CudaPlan<'_> {
    /// [`Self::step_rows_impl`], then the rows' slots left as a one-token step leaves them.
    fn step_rows_done(
        &self,
        rows: &mut [crate::gpu::decode::Row],
        hidden: &mut [f32],
        logits: Option<&mut [f32]>,
        capture: Option<&mut [f32]>,
    ) -> bool {
        // The rows in the order of their sessions' slots: the server gathers them in the order
        // their requests asked for a step, which changes from step to step, and a step's graph
        // is recorded for an order of the rows. (A row's results do not depend on its place.)
        let b = rows.len();
        let mut order: Vec<usize> = (0..b).collect();
        order.sort_by_key(|&i| &*rows[i].slot as *const Slot as usize);
        let moved = order.iter().enumerate().any(|(i, &o)| i != o) && self.pf.is_none() && rows_graph_on();
        // `v[j] = v[at[j]]` for every j, in place.
        fn place<T>(v: &mut [T], at: &[usize]) {
            for i in 0..v.len() {
                let mut j = at[i];
                while j < i {
                    j = at[j];
                }
                v.swap(i, j);
            }
        }
        let mut logits = logits;
        let mut capture = capture;
        let ok = if moved {
            place(rows, &order);
            let ok = self.step_rows_impl(rows, hidden, logits.as_deref_mut(), capture.as_deref_mut());
            let mut back = vec![0usize; b];
            for (j, &o) in order.iter().enumerate() {
                back[o] = j;
            }
            place(rows, &back);
            // Row j of the step is row `order[j]` of the caller's.
            let unsort = |buf: &mut [f32], w: usize| {
                if w > 0 && buf.len() >= b * w {
                    let was = buf[..b * w].to_vec();
                    for (j, &o) in order.iter().enumerate() {
                        buf[o * w..(o + 1) * w].copy_from_slice(&was[j * w..(j + 1) * w]);
                    }
                }
            };
            if ok {
                unsort(hidden, self.hidden.1);
                if let (Some(l), Some((_, n, _))) = (logits.as_deref_mut(), self.logits) {
                    unsort(l, n);
                }
                if let (Some(c), Some((_, n, _))) = (capture.as_deref_mut(), self.capture) {
                    unsort(c, n);
                }
            }
            ok
        } else {
            self.step_rows_impl(rows, hidden, logits, capture)
        };
        for r in rows.iter_mut() {
            if let Some(ms) = r.slot.0.as_mut().and_then(|b| b.downcast_mut::<CudaSlot>())
                && !ms.host_at.is_empty()
            {
                // (As a one-token step's: see `step`.)
                assert!(
                    ok || !ms.host_touched,
                    "CUDA: a batched decode step on the host's recurrent states failed"
                );
                ms.host_at.clear();
                ms.host_touched = false;
            }
        }
        PASSES.fetch_add(ok as u64, Ordering::Relaxed);
        if ok && wrong_injected() {
            let n = (b * self.hidden.1).min(hidden.len());
            make_wrong(&mut hidden[..n], None);
        }
        ok
    }
}

impl CudaPlan<'_> {
    /// The lock of a step: the plan's own, or that of the arena it shares
    /// ([`card::ArenaShare::take`]: zeroed where the other plan ran in it last; `keep`: None
    /// then instead, for what needs the plan's own last step in it).
    fn step_lock(&self, keep: bool) -> Option<StepLock<'_>> {
        match &self.share {
            None => Some(StepLock::Own(self.lock.lock().unwrap_or_else(|p| p.into_inner()))),
            Some(sh) => {
                let mut g = sh.owner.lock().unwrap_or_else(|p| p.into_inner());
                let ok = if keep { *g == self.id } else { sh.take(&mut g, self.id) };
                ok.then_some(StepLock::Shared(g))
            }
        }
    }
}

/// The arena the device layers' prompt plan lends a card plan being built
/// ([`crate::gpu::decode::card_pair`]), or None.
fn card_lender() -> Option<Arc<card::ArenaShare>> {
    crate::gpu::decode::card_lent()?.downcast::<card::ArenaShare>().ok()
}

impl DecodePlan for CudaPlan<'_> {
    fn tokens(&self) -> usize {
        self.tokens
    }

    fn device_bytes(&self) -> Option<(usize, usize)> {
        Some((self.arena_bytes, self.kvout.1 * 4))
    }

    fn fixed_workspace(&self) -> usize {
        self.df_workspace
    }

    fn card_bytes(&self) -> usize {
        self.card.as_ref().filter(|c| c.owns_slots()).map_or(0, |c| c.bytes())
    }

    fn arena_share(&self) -> Option<Arc<dyn std::any::Any + Send + Sync>> {
        self.share
            .as_ref()
            .filter(|_| self.card.is_none())
            .map(|s| s.clone() as Arc<dyn std::any::Any + Send + Sync>)
    }

    fn kv_copies_held(&self) -> Option<u64> {
        Some(kv_copies_bytes_of(self.owner) as u64)
    }

    fn kv_counted(&self) -> u64 {
        if self.kv_least == 0 {
            return 0;
        }
        // (As `sync_kv` sizes them: a ring's rows at most, each buffer a multiple of 256.)
        2 * self
            .kv
            .iter()
            .zip(&self.ring)
            .zip(&self.kv_half)
            .map(|((&(n, hd), &r), &f)| {
                (if r > 0 { self.kv_least.min(r) } else { self.kv_least } * crate::model::kv_row_bytes(f, n, hd)).next_multiple_of(256)
            })
            .sum::<usize>() as u64
    }

    fn step_rows(&self, rows: &mut [crate::gpu::decode::Row], hidden: &mut [f32], logits: Option<&mut [f32]>) -> bool {
        self.step_rows_done(rows, hidden, logits, None)
    }

    fn step_rows_capture(
        &self,
        rows: &mut [crate::gpu::decode::Row],
        hidden: &mut [f32],
        logits: Option<&mut [f32]>,
        capture: &mut [f32],
    ) -> bool {
        self.step_rows_done(rows, hidden, logits, Some(capture))
    }

    fn step(&self, slot: &mut Slot, mut s: Step) -> bool {
        if self.pf.is_none() && self.tokens > MAX_TOKENS {
            // A wider plan accepts only independent session rows.
            return false;
        }
        // (A card plan's step of fewer tokens than its pieces' grouped GEMMs take: the plan of
        // its experts whole.)
        if let Some(tail) = &self.tail
            && s.t < gx_min()
        {
            return tail.step(slot, s);
        }
        // A step declined for a GEMM input past f16's range runs again with that input scaled
        // ([`CudaPlan::rescale`]; nothing of the declined step was kept), a few times at most.
        let mut ok = false;
        for _ in 0..4 {
            self.rescaled.set(false);
            ok = self.step_at(
                slot,
                Step {
                    pos: s.pos,
                    t: s.t,
                    rope_cs: s.rope_cs,
                    x: s.x,
                    x2: s.x2,
                    kv: &mut *s.kv,
                    states: &mut *s.states,
                    hidden: &mut *s.hidden,
                    logits: s.logits.as_deref_mut(),
                    params: s.params,
                    capture: s.capture.as_deref_mut(),
                    scratch: s.scratch,
                    states_kept: s.states_kept,
                },
            );
            if ok || !self.rescaled.get() {
                break;
            }
        }
        if let Some(ms) = slot.0.as_mut().and_then(|b| b.downcast_mut::<CudaSlot>())
            && !ms.host_at.is_empty()
        {
            // The host's states were the kernels' own: a step that failed once they ran has left
            // them half written, which nothing can take back (the device's error is the
            // context's from then on in practice).
            assert!(ok || !ms.host_touched, "CUDA: a decode step on the host's recurrent states failed");
            ms.host_at.clear();
            ms.host_touched = false;
        }
        PASSES.fetch_add(ok as u64, Ordering::Relaxed);
        if ok && wrong_injected() {
            make_wrong(s.hidden, s.logits.as_deref_mut());
        }
        ok
    }

    fn snapshots_states(&self) -> bool {
        self.snapshots()
    }

    fn greedy(&self, slot: &mut Slot, g: crate::gpu::decode::Greedy) -> Option<usize> {
        self.greedy_at(slot, g, None)
    }

    fn sampled(
        &self,
        slot: &mut Slot,
        g: crate::gpu::decode::Greedy,
        samp: &crate::sampler::DeviceSampling,
        draw: &mut dyn FnMut(usize) -> f32,
    ) -> Option<usize> {
        self.greedy_at(slot, g, Some((samp, draw)))
    }

    fn replay_recurrent(&self, slot: &mut Slot, states: &mut [&mut [f32]], keep: usize) -> bool {
        let ok = self.replay_at(slot, states, keep);
        if let Some(ms) = slot.0.as_mut().and_then(|b| b.downcast_mut::<CudaSlot>()) {
            ms.host_at.clear();
            ms.host_touched = false;
        }
        ok
    }
}

impl CudaPlan<'_> {
    /// Whether this plan's steps take the host's recurrent states in place
    /// ([`super::host_states`]; not the plans whose f16 range check may decline a step after its
    /// kernels ran).
    fn in_place(&self) -> bool {
        self.pf.is_none() && !self.states.is_empty() && super::host_states()
    }

    /// [`DecodePlan::replay_recurrent`], but for the end of one on the host's states in place.
    fn replay_at(&self, slot: &mut Slot, states: &mut [&mut [f32]], keep: usize) -> bool {
        let be = self.be;
        if self.tokens < 2 || states.len() != self.states.len() || states.iter().zip(&self.states).any(|(a, &n)| a.len() != n) || !be.bind()
        {
            return false;
        }
        // (Mamba-2's inputs are not kept.)
        if self.ops.iter().any(|o| matches!(o, COp::Mamba2 { .. })) {
            return false;
        }
        // (Not after the other plan of a shared arena ran in it: what this replays is gone.)
        let Some(_g) = self.step_lock(true) else { return false };
        let Some(ms) = self.slot(slot) else { return false };
        if keep == 0 || ms.last.0 != self.id || keep > ms.last.1 {
            return false;
        }
        kept_down(ms.generation);
        ms.states_valid = false;
        let in_place = self.in_place();
        if ms.pend_on {
            // Another rewind's copies down read the states this one writes.
            for &e in &ms.pend {
                if unsafe { be.cu.cuStreamWaitEvent(std::ptr::null_mut(), e, 0) } != 0 {
                    return false;
                }
            }
            ms.pend_on = false;
        }
        let snap = self.snapshots() && ms.snap.len() == ms.states.len();
        if in_place {
            ms.host_at = states.iter_mut().map(|st| st.as_mut_ptr() as u64).collect();
            if snap {
                // The states from before the step, kept on the device, back into the host's.
                for (&(_, n), (&d, &h)) in ms.states.iter().zip(ms.snap.iter().zip(&ms.host_at)) {
                    let (n, one) = (n as u32, 1u32);
                    if !be.launch(self.copy_rows, (n.div_ceil(256), 1), 256, &mut args![d, n, h, n, one]) {
                        return false;
                    }
                }
            }
        } else if snap {
            // The states from before the step, kept on the device.
            for (&(p, n), &d) in ms.states.iter().zip(&ms.snap) {
                if unsafe { be.cu.cuMemcpyDtoD_v2(p, d, n * 4) } != 0 {
                    return false;
                }
            }
        } else {
            for (&(p, _), st) in ms.states.iter().zip(states.iter()) {
                if !be.htod(p, st) {
                    return false;
                }
            }
        }
        // The recurrent ops again over the first `keep` tokens, from the inputs they kept (the
        // outputs land in the arena, unused): every kept token in one launch where the step's
        // ops take its tokens in one (`launch_batched`, each token's arithmetic its one-token
        // launch's; on Qwen4-35B-A3B a rewind took 1.5-1.6 ms with a launch per token).
        for op in &self.ops {
            let ok = match *op {
                COp::GdnConv {
                    f,
                    out,
                    state,
                    w,
                    dim,
                    kc,
                    save,
                    par,
                    bias,
                    ..
                } => {
                    let kept = COp::GdnConv {
                        f,
                        x: save,
                        out,
                        state,
                        w,
                        dim,
                        kc,
                        save,
                        par,
                        bias,
                    };
                    match (keep > 1).then(|| self.launch_batched(&kept, ms, keep)).flatten() {
                        Some(ok) => ok,
                        None => (0..keep).all(|j| {
                            let (x, out, st, w, bias) = (save.at(j), out.at(j), ms.state(state), w.a, bias.a);
                            be.launch(f, (dim.div_ceil(256), 1), 256, &mut args![x, out, st, st, w, dim, kc, bias])
                        }),
                    }
                }
                COp::GdnRule {
                    f,
                    out,
                    state,
                    cst,
                    p,
                    threads,
                    save,
                    lens,
                    seq,
                    seq_warp,
                    seq_blocks,
                    chunk,
                    chunk_jw,
                    ..
                } => {
                    let kept = COp::GdnRule {
                        f,
                        c: save[0],
                        z: save[1],
                        b: save[2],
                        a: save[3],
                        out,
                        state,
                        cst,
                        p,
                        threads,
                        save,
                        lens,
                        seq,
                        seq_warp,
                        seq_blocks,
                        chunk,
                        chunk_jw,
                    };
                    match (keep > 1).then(|| self.launch_batched(&kept, ms, keep)).flatten() {
                        Some(ok) => ok,
                        None => (0..keep).all(|j| {
                            let (c, z, b, a) = (save[0].at(j), save[1].at(j), save[2].at(j), save[3].at(j));
                            let (out, st, cst) = (out.at(j), ms.state(state), cst.a);
                            be.launch(f, (p.nv, 1), threads, &mut args![c, z, b, a, out, st, st, cst, p])
                        }),
                    }
                }
                _ => true,
            };
            if !ok {
                return false;
            }
        }
        if in_place {
            // (The kernels' writes are the host's once they are done.)
            return unsafe { be.cu.cuCtxSynchronize() } == 0;
        }
        let direct = self.pinned_states(states);
        if lazy_rewind_on()
            && let Some(d) = &direct
            && self.async_states()
        {
            // Down to the page-locked host states on the copy stream without waiting (1.3 ms for
            // Qwen4-35B-A3B's 63 MB on an RTX PRO 6000, most of a rewind): the next step's
            // kernels wait for each state's copy, the host's first look at them for all.
            if ms.pend.len() != ms.states.len() {
                for &e in &ms.pend {
                    unsafe { be.cu.cuEventDestroy_v2(e) };
                }
                ms.pend = ms
                    .states
                    .iter()
                    .map_while(|_| {
                        let mut e: *mut c_void = std::ptr::null_mut();
                        // CU_EVENT_DISABLE_TIMING
                        (unsafe { be.cu.cuEventCreate(&mut e, 2) } == 0).then_some(e)
                    })
                    .collect();
            }
            if ms.pend.len() == ms.states.len() {
                let cu = &be.cu;
                for i in 0..ms.states.len() {
                    let ok = self.queue_state(&ms.states, i, Some(d)) && unsafe { cu.cuEventRecord(ms.pend[i], self.copy_stream) } == 0;
                    if !ok {
                        // (What was queued lands before the host's copy below.)
                        return self.states_down(&ms.states, states, false, true) && {
                            ms.states_valid = true;
                            true
                        };
                    }
                }
                let last = *ms.pend.last().unwrap_or(&std::ptr::null_mut());
                let mut v = LAZY.lock().unwrap_or_else(|p| p.into_inner());
                v.events.push((be.cu.clone(), be.ctx as usize, last as usize));
                v.flag();
                drop(v);
                ms.pend_on = true;
                ms.states_valid = true;
                return true;
            }
        }
        if !self.states_down(&ms.states, states, false, direct.is_some()) {
            return false;
        }
        ms.states_valid = true;
        true
    }
}
