//! CUDA backend (Linux / Windows, NVIDIA): the driver API and NVRTC are loaded at run time with
//! `dlsym`, so the binary has no CUDA dependency and runs unchanged on machines without a GPU.
//! The GEMM kernels are compiled from source by NVRTC for the detected compute capability.
//!
//! Only prefill-sized work is offloaded (see `wants`): matmuls, convolutions, attention, and the
//! routed experts of MoE layers (gathered per expert, one GEMM pair per expert, combined on the
//! device; a layer's experts go up all at once or not at all). Weights are copied to device memory
//! the first time a layer is used (skipped when VRAM is short, that layer then stays on the CPU),
//! activations are copied up and results down per batch. Discrete GPUs pay for those transfers,
//! so the threshold is higher than Metal's. Whole decode steps (single tokens, and the
//! multi-token passes of speculative verification) run as compiled plans (`cuda_decode.rs`), and
//! whole FLUX.1 / Chroma transformer passes with the activations kept on the device
//! (`cuda_flux.rs`).
//!
//! Every kernel is tested against references from the definitions (`cargo test --lib cuda::` on a
//! machine with an NVIDIA GPU) and has run on real models on an RTX 5080; see the README.

use crate::gpu::{Backend, DeviceWeight, Job, WeightRef};
use crate::model::KvFmt;
use anyhow::{Result, anyhow, bail};
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

#[path = "cuda_decode.rs"]
mod decode;
#[path = "cuda_dfloat11.rs"]
pub(crate) mod dfloat11;
#[path = "cuda_flux.rs"]
mod flux;
#[path = "cuda_gdn.rs"]
mod gdn;
#[path = "cuda_gdp.rs"]
mod gdp;
#[path = "lamq_cuda.rs"]
pub(crate) mod lamq;
#[path = "cuda_magi2_refiner.rs"]
pub(crate) mod magi2_refiner;
#[path = "cuda_sparse.rs"]
mod sparse;
#[path = "lora_train_cuda.rs"]
pub mod train;

const TILE: usize = 64;
/// The largest grid y dimension a launch takes.
const GRID_Y_MAX: usize = 65535;
/// The fewest rows and the least work (2 * rows * outputs * inputs) of a single matrix
/// product that a pass on the host hands to the card ([`crate::gpu::Backend::wants`]: the
/// families without a device plan for their prompt passes). A family may run its passes
/// with a lower one ([`crate::gpu::with_matmul_floor`]); `OXINFER_CUDA_MIN_T` and
/// `OXINFER_CUDA_MIN_FLOPS` set other ones for every model, to measure with
/// ([`matmul_floor`]).
const MIN_T: usize = 32;
const MIN_FLOPS: f64 = 1e9;

/// The floor of this thread's products now: the environment's where it sets one (read once),
/// else the running pass's own ([`crate::gpu::with_matmul_floor`]: Raon) on a
/// unified-memory device, else [`MIN_T`] and [`MIN_FLOPS`].
///
/// A pass's own floor is not taken on a card with memory of its own. There a product on the
/// card needs the matrix's copy on it: Raon-1 nano with its floor on an RTX 5080 held 2.1 GB
/// more of the card (4,317 MiB at the peak of a run against 2,199) and read a first prompt
/// of 72 tokens in 0.37 to 0.39 s against 0.27 to 0.28 (the copies going up), for next turns
/// 3% to 10% sooner (125 to 127 ms against 133 to 140 at 21 tokens read). A unified-memory
/// device reads the weights where the host has them: nothing more is held, the first prompt
/// is 0.33 s against 0.27, and next turns come 13% to 30% sooner.
fn matmul_floor() -> (usize, f64) {
    static ENV: std::sync::OnceLock<(Option<usize>, Option<f64>)> = std::sync::OnceLock::new();
    let (env_t, env_flops) = *ENV.get_or_init(|| {
        let env = |name: &str| std::env::var(name).ok();
        (
            env("OXINFER_CUDA_MIN_T").and_then(|v| v.parse().ok()).filter(|&t| t >= 1),
            env("OXINFER_CUDA_MIN_FLOPS")
                .and_then(|v| v.parse().ok())
                .filter(|f: &f64| f.is_finite() && *f >= 0.0),
        )
    });
    let (t, flops) = crate::gpu::matmul_floor().filter(|_| integrated()).unwrap_or((MIN_T, MIN_FLOPS));
    (env_t.unwrap_or(t), env_flops.unwrap_or(flops))
}
const VRAM_RESERVE: usize = 512 << 20;

/// Whether the device in use shares the system's memory (`CU_DEVICE_ATTRIBUTE_INTEGRATED`: Jetson,
/// DGX Spark). Set when a backend opens its device.
static INTEGRATED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether the device in use reads and writes the host's pageable memory through the host's page
/// tables (`CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES`: a DGX Spark's GB10,
/// ATS). Set when a backend opens its device.
static HOST_PAGES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Streaming multiprocessors of the device in use (set when a backend opens it).
static SMS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(1);

/// The fast prefill GEMM's kernel and its tile (rows, outputs) for `n_out` outputs over `rows`
/// rows: the largest of 128 x 128, 64 x 128 and 64 x 64 that gives at least half the SMs a
/// block. On an RTX PRO 6000 (188 SMs), 512 tokens: the 1024-wide key / value projections of
/// Qwen3-8B take 64 x 64 tiles (128 blocks; 9.2 -> 5.4 ms over a pass); the 4096-wide ones keep
/// 128 x 128 (128 blocks), which 64 x 128 tiles made slower (8.9 -> 10.5 ms).
fn gemmh_tile(k: &GgKernels, n_out: u32, rows: u32) -> (*mut c_void, u32, u32) {
    let half = SMS.load(Ordering::Relaxed).div_ceil(2);
    let blocks = |bm: u32, bn: u32| n_out.div_ceil(bn) * rows.div_ceil(bm);
    if blocks(128, 128) >= half {
        (k.gemmh, 128, 128)
    } else if blocks(64, 128) >= half {
        (k.gemmhm, 64, 128)
    } else {
        (k.gemmhs, 64, 64)
    }
}

/// Dynamic shared memory of `gemmhk2_K`: two stages of 256 + 128 rows of 40 halves.
pub(crate) const GEMMHK2_SHMEM: u32 = 2 * (256 + 128) * 40 * 2;
/// Dynamic shared memory of `gemmhk5_K`: two stages of 512 + 64 rows of 40 halves.
pub(crate) const GEMMHK5_SHMEM: u32 = 2 * (512 + 64) * 40 * 2;

/// Whether a step of more than 256 rows over a matrix of `n_out` rows of `rb` bytes (`n_in`
/// values each) takes the 512 x 64 stream-K tile (`gemmhk5_K`), which reads each weight once per
/// 512 rows and the activations for every 64 outputs. `OXINFER_CUDA_GEMM_512=0|1`: never / always.
/// By default on a unified-memory device for matrices of 8 bits a weight and more (Q8, bf16,
/// f16, f32) of [`GEMM_512_BYTES`] and more: there the 256-row tiles are bound by reading the
/// weights twice. Measured on a DGX Spark (docs/platforms.md, "Prompts on the GB10"): bf16
/// gains 18 to 20% on Qwen3.5-9B's prompts and Q8 5 to 6%, the 4-bit and 3-bit block formats
/// lose 5 to 10%, and Qwen3.5-0.8B's bf16 matrices (13 MB and less) 2 to 4%. Discrete cards keep
/// the 256-row tiles (on an RTX 5080 `ggml_bench` has the 512 x 64 tile 4 to 6% behind on Q4_K;
/// the other formats were not timed there).
fn gemm_512(n_out: u32, n_in: u32, rb: u64) -> bool {
    static ON: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    ON.get_or_init(|| std::env::var("OXINFER_CUDA_GEMM_512").ok().map(|v| v != "0"))
        .unwrap_or_else(|| integrated() && rb >= n_in as u64 && n_out as u64 * rb >= GEMM_512_BYTES)
}
const GEMM_512_BYTES: u64 = 16 << 20;

/// The stream-K launch of the fast GEMM ([`GgKernels::gemmhk`]) for `n_out` outputs over `rows`
/// rows of `n_in` (a matrix of `rb` bytes a row): (kernel, blocks, threads, tile rows, tile
/// outputs, dynamic shared memory), or None when the tiles of [`gemmh_tile`] fill the GPU's
/// blocks evenly enough. From 256 rows on, 256 x 128 tiles on one 256-thread block per SM
/// ([`GgKernels::gemmhk2`]), or 512 x 64 ones where [`gemm_512`] says so
/// ([`GgKernels::gemmhk5`]); else 128 x 128 on two 256-thread blocks per SM.
/// `OXINFER_CUDA_STREAM_K=0` never takes it, `=1` always; `OXINFER_CUDA_GEMM_256=0` keeps the
/// 128-row tiles.
fn gemmh_stream_k(k: &GgKernels, n_out: u32, rows: u32, n_in: u32, rb: u64) -> Option<(*mut c_void, u32, u32, u32, u32, u32)> {
    static MODE: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    static BIG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let mode = *MODE.get_or_init(|| std::env::var("OXINFER_CUDA_STREAM_K").ok().map(|v| v != "0"));
    let big = *BIG.get_or_init(|| std::env::var("OXINFER_CUDA_GEMM_256").map_or(true, |v| v != "0")) && rows >= 256;
    let sms = SMS.load(Ordering::Relaxed);
    let (f, g, threads, bm, bn, shm) = if big && rows > 256 && gemm_512(n_out, n_in, rb) {
        (k.gemmhk5, sms, 256, 512, 64, GEMMHK5_SHMEM)
    } else if big {
        (k.gemmhk2, sms, 256, 256, 128, GEMMHK2_SHMEM)
    } else {
        (k.gemmhk, 2 * sms, 256, 128, 128, 0)
    };
    let tiles = n_out.div_ceil(bn) * rows.div_ceil(bm);
    let steps = tiles as u64 * (n_in / 32) as u64;
    let g = (g as u64).min(steps / 8).max(1) as u32;
    let even = tiles.is_multiple_of(g) || tiles >= 8 * g;
    let on = match mode {
        Some(m) => m,
        None => big || !even,
    };
    on.then_some((f, g, threads, bm, bn, shm))
}

/// Floats of the stream-K GEMM's scratch: a 128 x 128 tile per block of its largest grid.
pub(crate) fn gemmh_fix_floats() -> usize {
    2 * SMS.load(Ordering::Relaxed) as usize * 128 * 128
}

/// Dynamic shared memory of `gemmq*_K` over tiles of `bm` rows x `bn` outputs. `ks` 0: two
/// stages of a 32-wide step, 48 bytes (32 int8 and padding) and a pair of floats per row and per
/// output; else one stage of a group of `ks` steps, 32 `ks` + 16 bytes and `ks` pairs.
pub(crate) const fn gemmq_shmem(bm: u32, bn: u32, ks: u32) -> u32 {
    if ks == 0 { 2 * 56 * (bm + bn) } else { (bm + bn) * (40 * ks + 16) }
}

/// Whether the fast prefill plans take the int8 GEMM (`gemmq_K`, `cuda_gemmq.cu`) for the formats
/// that have one ([`GgKernels::i8`]): the step's rows rounded to int8 per block of 32, as the
/// decode plans' int8 matvecs and the CPU's default prompt GEMM round them, instead of f16 rows
/// against f16 weight values. With the CPU's opt-out of that rounding (`prefill_gemm=exact`,
/// `f32` or `sme`: [`crate::kernels::PrefillGemm`]) the plans keep the f16 GEMM;
/// `OXINFER_CUDA_GEMM_I8=0` / `1`: never / always, for every format with the kernels.
pub(crate) fn gemm_i8() -> bool {
    use crate::kernels::PrefillGemm::*;
    gemm_i8_env().unwrap_or_else(|| !matches!(crate::kernels::prefill_gemm(), Exact | F32 | Sme))
}
/// [`gemm_i8`] for a plan whose int8 rows have `planes` planes (`cuda_decode.rs`): with more
/// than one the int8 GEMM is the plan's near-exact one (the f16 GEMM rounds the weights'
/// values too), so it stays whatever the CPU's prompt GEMM is; `OXINFER_CUDA_GEMM_I8=0` still
/// turns it off.
pub(crate) fn gemm_i8_planes(planes: usize) -> bool {
    if planes > 1 { gemm_i8_env().unwrap_or(true) } else { gemm_i8() }
}
fn gemm_i8_env() -> Option<bool> {
    static ON: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OXINFER_CUDA_GEMM_I8").ok().map(|v| v != "0"))
}

/// Whether a prefill plan with the int8 GEMM runs a gate / up pair of one format as one launch
/// (`gemmqp_K`: both products over one tile of activations, then the activation), not as two
/// GEMMs and a pass over their outputs. `OXINFER_CUDA_GEMM_PAIR=0`: never.
pub(crate) fn gemm_pair() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OXINFER_CUDA_GEMM_PAIR").map_or(true, |v| v != "0"))
}

/// The int8 GEMM's tiles (`GEMMQ` in `cuda_gemmq.cu`): kernel suffix, rows, outputs, threads,
/// 32-wide steps per group (0: a step at a time, two stages), blocks per SM.
pub(crate) const GEMMQ_TILES: [(&str, u32, u32, u32, u32, u32); 3] =
    [("", 256, 128, 256, 0, 1), ("s", 128, 128, 256, 0, 1), ("g", 64, 128, 256, 8, 1)];

/// Dynamic shared memory of the grouped experts' int8 GEMM (`gemmqx_K`: the 64 x 128 tile over
/// groups of 8 steps).
pub(crate) const GEMMQX_SHMEM: u32 = gemmq_shmem(64, 128, 8);

/// The launch of the int8 GEMM for `n_out` outputs over `rows` rows of `n_in` (`pair`: a gate /
/// up pair with its activation, `gemmqp*_K`): (kernel, blocks, threads, dynamic shared memory),
/// or None for a format without one. Always by stream-K, as many blocks as are resident at once
/// at most (the blocks of a launch wait for each other).
/// `OXINFER_CUDA_GEMMQ_TILE=RxN` or `=RxNg` (the kernels over groups of steps) takes one tile of
/// [`GEMMQ_TILES`] always; `OXINFER_CUDA_GEMMQ_STEPS=N` sets the least steps or groups a block.
fn gemmq_launch(k: &GgKernels, pair: bool, n_out: u32, rows: u32, n_in: u32) -> Option<(*mut c_void, u32, u32, u32)> {
    gemmq_launch_on(k, pair, gemmq_tile_for(pair, n_out, rows, n_in), n_out, rows, n_in)
}

/// The tile of [`GEMMQ_TILES`] [`gemmq_launch`] takes.
pub(crate) fn gemmq_tile_for(pair: bool, n_out: u32, rows: u32, n_in: u32) -> usize {
    static TILE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let forced = *TILE.get_or_init(|| {
        let v = std::env::var("OXINFER_CUDA_GEMMQ_TILE").ok()?;
        GEMMQ_TILES
            .iter()
            .position(|t| format!("{}x{}{}", t.1, t.2, if t.4 == 0 { "" } else { "g" }) == v)
    });
    // The weight rows a launch covers: both matrices' of a pair.
    let wrows = if pair { 2 * n_out } else { n_out };
    forced.unwrap_or_else(|| gemmq_tile(wrows, rows, n_in, SMS.load(Ordering::Relaxed)))
}

/// Whether a gate / up pair on tile `i` of [`GEMMQ_TILES`] can round its outputs for the int8
/// GEMM after it (`GemmQ::oq`): its warps hold 32 outputs of a row (the tiles a step at a time).
pub(crate) fn gemmq_pair_rounds(i: usize) -> bool {
    GEMMQ_TILES[i].4 == 0
}

/// [`gemmq_launch`] on tile `i` of [`GEMMQ_TILES`].
fn gemmq_launch_on(k: &GgKernels, pair: bool, i: usize, n_out: u32, rows: u32, n_in: u32) -> Option<(*mut c_void, u32, u32, u32)> {
    static MIN: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    let min = *MIN.get_or_init(|| std::env::var("OXINFER_CUDA_GEMMQ_STEPS").ok().and_then(|v| v.parse().ok()));
    let sms = SMS.load(Ordering::Relaxed);
    let nb = (n_in / 32) as u64;
    let wrows = if pair { 2 * n_out } else { n_out };
    let (_, bm, bn, threads, ks, per_sm) = GEMMQ_TILES[i];
    let f = if pair { k.gemmqp[i] } else { k.gemmq[i] };
    if f.is_null() || k.dq8_t.is_null() {
        return None;
    }
    let tiles = (wrows.div_ceil(bn) * rows.div_ceil(bm)) as u64;
    let cap = (sms * per_sm) as u64;
    let g = if ks == 0 {
        cap.min(tiles * nb / min.unwrap_or(8).max(1))
    } else {
        // A whole tile to each block (no parts through the scratch, which cost a block about
        // what 8 groups do) unless shares of the tiles' groups over every SM are shorter by
        // more than that; by 4 for a matrix of one tile's width (`gemmq_tile`: a few outputs
        // over many rows, 128 outputs by 2560 over 2048 rows 38 -> 23 us on an RTX 5080).
        let ng = nb.div_ceil(ks as u64);
        let margin = min.unwrap_or(if wrows <= bn { 4 } else { 8 });
        if tiles < cap && ng * (cap - tiles) > margin * cap {
            cap.min(tiles * ng / 2)
        } else {
            cap.min(tiles)
        }
    };
    Some((f, g.max(1) as u32, threads, gemmq_shmem(bm, bn, ks)))
}

/// The tile of [`GEMMQ_TILES`] for `wrows` weight rows over `rows` rows of `n_in`, on `sms` SMs.
/// Measured on an RTX 5080 and a GB10 (docs/platforms.md, "The int8 prefill GEMM"): up to 64
/// rows the 64 x 128 tile over groups of 8 steps (a step of so few MMAs waits for its loads);
/// past that a step at a time, 256 x 128 where a block's share is long (64 steps of those
/// tiles and more) and 128 x 128 where it is shorter (most blocks then leave a part of a tile
/// in the scratch, and the smaller tile is less to write and read back).
///
/// A matrix of at most 128 weight rows (Qwen3.5's beta and decay projections: 32 outputs) takes
/// the 64-row tile whatever the rows: its tiles of 128 or 256 rows are few, each split over many
/// blocks (RTX 5080, Q8_0 32 x 2560 over 512 rows 26 -> 14 us, over 2048 25 -> 20).
fn gemmq_tile(wrows: u32, rows: u32, n_in: u32, sms: u32) -> usize {
    let steps = (wrows.div_ceil(128) * rows.div_ceil(256)) as u64 * (n_in / 32) as u64;
    if rows <= 64 || wrows <= 128 {
        2
    } else if rows > 128 && steps >= 64 * sms as u64 {
        0
    } else {
        1
    }
}

/// Floats of the int8 GEMM's scratch: a tile per block of its largest grid.
pub(crate) fn gemmq_fix_floats() -> usize {
    SMS.load(Ordering::Relaxed) as usize * GEMMQ_TILES.iter().map(|t| (t.1 * t.2 * t.5) as usize).max().unwrap_or(0)
}

/// The launch counter of the int8 GEMMs (`GemmQ::seq`: the value a block writes to its word when
/// its part of a tile is in the scratch; never 0, what the words start as).
pub(crate) fn gemmq_seq() -> u32 {
    static SEQ: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    loop {
        let v = SEQ.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
        if v != 0 {
            return v;
        }
    }
}

/// Streaming multiprocessors of the device in use.
pub(crate) fn sms() -> u32 {
    SMS.load(Ordering::Relaxed)
}

/// Whether the device in use shares the system's memory ([`INTEGRATED`]).
/// Whether multi-token decode steps (speculative verification, batched rows) take the fast
/// plans (`CudaBackend::build_plan_fast`: the GEMMs for the formats without an int8 sweep,
/// whose rows are not their one-token steps). Off: every format's multi-token step reads its
/// weights once on the exact sweeps (`mvqt_K`, `mvft_K`), which on a DGX Spark are also the
/// faster ones (docs/performance.md, "DGX Spark, CUDA: exact rows"). `OXINFER_CUDA_MULTI_FAST=1`
/// takes the fast plans on any device.
pub(crate) fn multi_fast() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OXINFER_CUDA_MULTI_FAST").is_ok_and(|v| v == "1"))
}

/// The driver and context [`pinned_alloc`] allocates with (a discrete card's).
static PINNED_CU: std::sync::OnceLock<(std::sync::Arc<Cu>, usize)> = std::sync::OnceLock::new();

/// Page-locked host memory for buffers a discrete card copies every step (a Gated DeltaNet
/// session's recurrent states, `crate::quant::PageVec::zeroed_pinned`): the plans then copy
/// them with the copy engine straight from and into them, without the CPU copy through a staging
/// buffer (Qwen3.5-4B's 50 MB: 2.3 ms a token on an RTX 5080). Null (ordinary memory) with GPU
/// decoding off or `OXINFER_CUDA_PINNED_STATES=0`. Not on an integrated device, whose plans
/// read host memory where it is.
fn pinned_alloc(bytes: usize) -> *mut u8 {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *OFF.get_or_init(|| std::env::var("OXINFER_CUDA_PINNED_STATES").is_ok_and(|v| v == "0")) || !crate::gpu::decode_enabled() {
        return std::ptr::null_mut();
    }
    let Some((cu, ctx)) = PINNED_CU.get() else {
        return std::ptr::null_mut();
    };
    let mut p: *mut c_void = std::ptr::null_mut();
    // SAFETY: the primary context, current on this thread for the call.
    let ok = unsafe { cu.cuCtxSetCurrent(*ctx as *mut c_void) == 0 && cu.cuMemAllocHost_v2(&mut p, bytes) == 0 };
    if ok { p as *mut u8 } else { std::ptr::null_mut() }
}

fn pinned_free(p: *mut u8) {
    if let Some((cu, ctx)) = PINNED_CU.get() {
        // SAFETY: `p` came from `pinned_alloc`.
        unsafe {
            cu.cuCtxSetCurrent(*ctx as *mut c_void);
            cu.cuMemFreeHost(p as *mut c_void);
        }
    }
}

/// Whether `p` is page-locked memory of this context (`cuMemHostGetFlags` knows it).
pub(crate) fn is_pinned(cu: &Cu, p: *const c_void) -> bool {
    let mut flags = 0u32;
    // SAFETY: a query; `flags` outlives the call.
    let rc = unsafe { cu.cuMemHostGetFlags(&mut flags, p as *mut c_void) };
    rc == Some(0)
}

/// [`crate::gpu::decode::Slot::kv_grows`] for a CUDA decode slot. On a unified-memory device
/// too: a session's copy of its KV caches is an allocation of its own there as well
/// (`cuMemAlloc` takes system memory: the conversation is held twice), so the room rule is
/// the same, with the system's memory for the card's.
pub(crate) fn slot_kv_grows(s: &(dyn std::any::Any + Send + Sync), pos: usize) -> bool {
    decode::slot_kv_grows(s, pos)
}

/// [`crate::gpu::decode::Slot::release_kv`] for a CUDA decode slot (a discrete card's memory,
/// or system memory on a unified-memory device: [`slot_kv_grows`]).
pub(crate) fn slot_release_kv(s: &mut (dyn std::any::Any + Send + Sync)) -> usize {
    decode::slot_release_kv(s)
}

/// The card-plan slot a session's slot keeps (`crate::gpu::decode::card_front`), taken out of
/// it: empty when it keeps none.
pub(crate) fn slot_take_card(s: &mut crate::gpu::decode::Slot) -> crate::gpu::decode::Slot {
    decode::slot_take_card(s)
}

/// A session's slot keeps a split's card-plan slot `card` between prompts.
pub(crate) fn slot_keep_card(s: &mut crate::gpu::decode::Slot, card: crate::gpu::decode::Slot) {
    decode::slot_keep_card(s, card)
}

/// The bytes of a session slot's own KV copies.
pub(crate) fn slot_kv_bytes(s: &crate::gpu::decode::Slot) -> usize {
    decode::slot_kv_bytes(s)
}

/// How many times a session's device copy of its KV caches was freed to make room for another
/// session's, and how many steps waited for such room, in this process (tests).
pub fn kv_room_counts() -> (u64, u64) {
    decode::kv_room_counts()
}

/// How many steps found no memory for their session's device copy of its KV caches, in this
/// process: each ran on the CPU (tests and measurements: on a card that requests share, none
/// should while another request runs).
pub fn kv_copy_failures() -> u64 {
    decode::kv_copy_failures()
}

/// How many times a session's device copy of its KV caches grew in the old copy's place (no
/// memory for the new one beside it: the old one freed, the rows sent up again from the host's
/// caches), in this process (tests).
pub fn kv_copies_regrown() -> u64 {
    decode::kv_regrown()
}

/// A card with `bytes` for its sessions' KV copies in all, from now on (None: the card's own
/// memory), as `OXINFER_CUDA_KV_BUDGET` and whatever it says (tests).
pub fn set_kv_budget(bytes: Option<usize>) {
    decode::set_kv_budget(bytes);
}

/// [`set_plan_room`]'s.
static PLAN_ROOM_DENIED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// With `false`, the device has no memory for a model's weights, a decode plan's buffers or
/// a session's copies from now on, as when another process holds the card (tests; `true`:
/// its own again).
pub fn set_plan_room(room: bool) {
    PLAN_ROOM_DENIED.store(!room, Ordering::Relaxed);
}

/// [`set_plan_room`] said false.
pub(crate) fn plan_room_denied() -> bool {
    PLAN_ROOM_DENIED.load(Ordering::Relaxed)
}

/// [`set_card`]'s card: its bytes (0: the device's own memory), those another process
/// holds that its free memory does not show yet, and those it shows since an allocation
/// found them taken.
static CARD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static CARD_HIDDEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static CARD_TAKEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// The device allocations made while [`set_card`] stands (weights, plans' buffers, KV copies),
/// by address, and their bytes in all.
static CARD_ALLOCS: Mutex<Option<std::collections::HashMap<u64, usize>>> = Mutex::new(None);
static CARD_HELD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// The bytes of the device allocations made since [`set_card`] (freed or not).
static CARD_MADE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// [`card_spike`]: the bytes this process allocates before it (`u64::MAX`: none), and the
/// bytes another process holds during it.
static SPIKE_AFTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);
static SPIKE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A card of `bytes` from now on (tests; None: the device's own memory): its free memory is
/// `bytes` less what this process allocated for weights, plans' buffers and KV copies since
/// (the device's free memory at most), so that a test's split decisions do not depend on what
/// other processes hold of the real card. `hidden` of those bytes are another process's that
/// the free memory a decision reads does not show, taken at this process's next allocation
/// (a process that took memory between the look and the build).
pub fn set_card(bytes: Option<u64>, hidden: u64) {
    let mut a = CARD_ALLOCS.lock().unwrap_or_else(|p| p.into_inner());
    if bytes.is_some() && a.is_none() {
        *a = Some(Default::default());
    }
    CARD_HIDDEN.store(hidden, Ordering::Relaxed);
    CARD_TAKEN.store(0, Ordering::Relaxed);
    CARD_MADE.store(0, Ordering::Relaxed);
    SPIKE_AFTER.store(u64::MAX, Ordering::Relaxed);
    SPIKE.store(0, Ordering::Relaxed);
    CARD.store(bytes.unwrap_or(0), Ordering::Relaxed);
}

/// [`set_card_pin`]'s choice: 0 the default (`OXINFER_CUDA_CARD_PIN`), 1 on, 2 off.
pub(crate) static CARD_PIN: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Whether the prompt plans of a split's host layers send their weights from the weights' own
/// pages registered with the driver (`Some(true)`), or through page-locked buffers the host
/// copies them into (`Some(false)`); None: the default (tests).
pub fn set_card_pin(on: Option<bool>) {
    CARD_PIN.store(on.map_or(0, |o| if o { 1 } else { 2 }), Ordering::Relaxed);
}

/// Another process's passing use of [`set_card`]'s card (tests): once this process has
/// allocated `after` bytes more, it holds all of the card's free memory but the reserve a
/// weight's upload leaves beside it (so that weights find no room), until an allocation of
/// this process finds none; then it gives it back. A build of a split's plans that sent up
/// some of its weights and then found no room, where the room returns at the next look.
pub fn card_spike(after: u64) {
    SPIKE.store(0, Ordering::Relaxed);
    SPIKE_AFTER.store(after, Ordering::Relaxed);
}

/// The bytes of the device allocations made since [`set_card`], freed or not (tests).
pub fn card_made() -> u64 {
    CARD_MADE.load(Ordering::Relaxed)
}

/// The bytes of the device allocations [`set_card`]'s card counts now (tests).
pub fn card_held() -> u64 {
    CARD_HELD.load(Ordering::Relaxed)
}

/// What [`set_card`]'s card has free: as a decision sees it and as allocations find it.
fn card_free() -> Option<(u64, u64)> {
    let card = CARD.load(Ordering::Relaxed);
    (card != 0).then(|| {
        let seen =
            card.saturating_sub(CARD_HELD.load(Ordering::Relaxed) + CARD_TAKEN.load(Ordering::Relaxed) + SPIKE.load(Ordering::Relaxed));
        (seen, seen.saturating_sub(CARD_HIDDEN.load(Ordering::Relaxed)))
    })
}

/// An allocation is made on [`set_card`]'s card: the memory another process took meanwhile
/// is taken, and shown, from now on.
fn card_taken() {
    CARD_TAKEN.fetch_add(CARD_HIDDEN.swap(0, Ordering::Relaxed), Ordering::Relaxed);
}

/// An allocation of `bytes` at `p` made: counted against [`set_card`]'s card.
pub(crate) fn card_alloc(p: u64, bytes: usize) {
    if CARD.load(Ordering::Relaxed) == 0 {
        return;
    }
    card_taken();
    if let Some(m) = CARD_ALLOCS.lock().unwrap_or_else(|p| p.into_inner()).as_mut() {
        m.insert(p, bytes);
        CARD_HELD.fetch_add(bytes as u64, Ordering::Relaxed);
    }
    CARD_MADE.fetch_add(bytes as u64, Ordering::Relaxed);
    let after = SPIKE_AFTER.load(Ordering::Relaxed);
    if after != u64::MAX {
        let left = after.saturating_sub(bytes as u64);
        SPIKE_AFTER.store(if left == 0 { u64::MAX } else { left }, Ordering::Relaxed);
        if left == 0
            && let Some((seen, _)) = card_free()
        {
            SPIKE.store(seen.saturating_sub(VRAM_RESERVE as u64), Ordering::Relaxed);
        }
    }
}

/// An allocation found no room on [`set_card`]'s card: [`card_spike`]'s process gives its
/// memory back.
fn card_spike_end() {
    SPIKE.store(0, Ordering::Relaxed);
}

/// Whether [`set_card`]'s card has no room for an allocation of `bytes`.
pub(crate) fn card_short(bytes: usize) -> bool {
    let short = card_free().is_some_and(|(_, room)| room < bytes as u64);
    card_taken();
    if short {
        card_spike_end();
    }
    short
}

/// Frees the device allocation `p` (and takes it off [`set_card`]'s count).
pub(crate) fn mem_free(cu: &Cu, p: u64) {
    if let Some(m) = CARD_ALLOCS.lock().unwrap_or_else(|p| p.into_inner()).as_mut()
        && let Some(b) = m.remove(&p)
    {
        CARD_HELD.fetch_sub(b as u64, Ordering::Relaxed);
    }
    unsafe { cu.cuMemFree_v2(p) };
}

/// The bytes of every session's device copy of its KV caches now (tests).
pub fn kv_copies_bytes() -> usize {
    decode::kv_copies_bytes()
}

/// Whether a step's new keys and values come down as the device's copies hold them (half or
/// q8 rows, for host caches of the copies' formats) from now on (tests; None: as
/// `OXINFER_CUDA_KV_DOWN_HALF` says, on unless `0`).
pub fn set_kv_down_half(on: Option<bool>) {
    decode::set_kv_down_half(on)
}

/// How many steps (a chain's passes, batched rows' steps) brought their new keys and values
/// down packed as the device's copies hold them, in this process (tests).
pub fn kv_packed_steps() -> u64 {
    decode::kv_packed_steps()
}

/// How many sessions have their recurrent states on the device only just now: a batched decode
/// step left them there (`gpu::decode::Row::states_lazy`, a discrete card) and the host has not
/// read them since (tests and benchmarks).
pub fn states_on_device() -> usize {
    decode::states_kept_count()
}

/// How many passes decode plans ran on the device in this process
/// ([`crate::gpu::device_passes`]).
pub(crate) fn decode_passes() -> u64 {
    decode::passes()
}

/// A pass of a model's own device engine gave `hidden` ([`decode::pass_ran`]).
pub(crate) fn pass_ran(hidden: &mut [f32]) {
    decode::pass_ran(hidden);
}

/// How many submissions of a host pass's matrix products the device ran in this process
/// ([`crate::gpu::device_products`]).
pub(crate) fn products() -> u64 {
    decode::products()
}

/// A host pass's attention, routed experts or few-row products ran on the device and gave
/// `y`: counted with its matrix products ([`products`]) and made wrong when a test asks
/// (`OXINFER_CUDA_WRONG`). True.
fn product_ran(y: &mut [f32]) -> bool {
    if decode::products_ran() {
        decode::product_wrong(y);
    }
    true
}

/// Tests, and `OXINFER_CUDA_WRONG=1`: the decode plans' passes return wrong hidden states, and
/// a host pass's matrix products wrong results ([`crate::gpu::inject_wrong`]).
pub(crate) fn inject_wrong(on: bool) {
    decode::inject_wrong(on);
}

/// Whether batched decode steps leave their sessions' recurrent states on the device: a device
/// with memory of its own (on unified memory the kernels work on the host's in place), unless
/// `OXINFER_CUDA_STATES_KEPT=0`.
pub fn keeps_states() -> bool {
    !integrated() && decode::states_kept_on()
}

/// Whether greedy and sampled chains (`TextLm::decode_greedy`, `generate::decode_chain`) run
/// for models with recurrent states (Gated DeltaNet, Mamba-2): not where the plans update the
/// host's states in place (an integrated device such as a DGX Spark: `host_states`), whose
/// chains are declined and whose replies keep one-token steps (tests).
pub fn chains_recurrent() -> bool {
    !host_states()
}

pub(crate) fn integrated() -> bool {
    INTEGRATED.load(Ordering::Relaxed)
}

/// Whether kernels may keep a session's recurrent states where the host has them (its own
/// pageable memory, read and written in place by the kernels: no copy up before a step or down
/// after it): on a unified-memory device whose GPU walks the host's page tables ([`HOST_PAGES`]).
/// `OXINFER_CUDA_HOST_STATES=0` copies them as on other devices.
pub(crate) fn host_states() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    integrated()
        && HOST_PAGES.load(Ordering::Relaxed)
        && *ON.get_or_init(|| std::env::var("OXINFER_CUDA_HOST_STATES").map_or(true, |v| v != "0"))
}

/// Whether the weights of a whole-pass session that asks for views ([`crate::gpu::with_weight_views`]:
/// LTX's transformer) are read where the host has them (the mapped file's pages, locked) rather
/// than copied into device allocations: on a unified-memory device whose GPU walks the host's
/// page tables (a DGX Spark's GB10). The same speed as the copies (two full-size blocks of
/// LTX-2.3 over 6144 + 126 rows: 0.49-0.55 s a forward either way, the first one 0.60-0.63 s
/// against 0.69-0.73 s), without their memory. `OXINFER_CUDA_WEIGHTS_IN_PLACE=0` copies them.
/// Bytes of weights made views by [`CudaBackend::view_weight`] (for `--profile`).
static VIEW_BYTES: AtomicU64 = AtomicU64::new(0);

pub(crate) fn weights_in_place() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    integrated()
        && HOST_PAGES.load(Ordering::Relaxed)
        && *ON.get_or_init(|| std::env::var("OXINFER_CUDA_WEIGHTS_IN_PLACE").map_or(true, |v| v != "0"))
}

/// `OXINFER_CUDA_FP8_IN_PLACE`: where FP8 E4M3 matrices are read where the host has them on a
/// device that reads weights in place ([`weights_in_place`]). Unset: as the other formats are
/// (the whole-pass sessions that ask for views, [`crate::gpu::with_weight_views`], and the
/// streamed units of decode plans, [`CudaBackend::host_weight`]); `0`: nowhere, copied as
/// before December 27; `1`: also a language model's resident layers ([`fp8_in_place`]).
fn fp8_place() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("OXINFER_CUDA_FP8_IN_PLACE").as_deref() {
        Ok("0") => 0,
        Ok("1") => 2,
        _ => 1,
    })
}

/// Whether an FP8 E4M3 matrix is read in place whoever uploads it, not only inside
/// [`crate::gpu::with_weight_views`]: a language model's resident layers too
/// (`OXINFER_CUDA_FP8_IN_PLACE=1`, [`fp8_place`]). The backend's FP8 matrices are the models'
/// own layers' ([`crate::model::Lin`], whose device state lives no longer than its host
/// weight), so a view outlives none of them. Not by default: on a DGX Spark's GB10 the decode
/// plans read the mapped file's pages slower than their device copies (nvidia/Qwen3-8B-FP8,
/// 128 tokens: 22.0 tok/s against 27.3, the same text and logits; 5.3 GB of the system's
/// memory taken against 8.9, docs/platforms.md).
fn fp8_in_place(w: &WeightRef) -> bool {
    matches!(w, WeightRef::Gguf(m) if m.kind == crate::ggml::GgmlType::F8E4M3) && fp8_place() == 2
}

/// A weight read in place ([`CudaBackend::view_weight`]): as the kernels take it, the host ranges
/// locked for it, and a device allocation of its own (FP8 scales copied; 0 for none).
type WeightView = (CudaWeight, Vec<(usize, usize)>, u64);

/// The unit block scale of an FP8 matrix read in place with its single scale as the factor
/// ([`CudaBackend::host_fp8`]): host memory the device reads, as the copy's `[1.0]`.
#[repr(align(16))]
struct Align16([f32; 4]);
static FP8_ONE: Align16 = Align16([1.0; 4]);

/// The scales of an FP8 matrix as the kernels take them ([`fp8_layout`]).
enum Fp8Scales<'a> {
    /// One value for the whole matrix: the factor, over a unit block scale.
    One,
    /// The stored f32 scales.
    Stored(&'a [f32]),
    /// MXFP8's E8M0 bytes expanded to f32.
    Expanded(Vec<f32>),
}

/// An FP8 E4M3 matrix's layout for the `K_F8` kernels: its scales, the factor on its outputs
/// and the scale blocks' rows and columns (`u32::MAX` for the factor's unit scale). None where
/// the kernels decline it (rows not whole runs of 32, scale blocks narrower than 32 columns).
fn fp8_layout(m: &crate::ggml::GgufMatrix) -> Option<(Fp8Scales<'_>, f32, u32, u32)> {
    if !m.n_in.is_multiple_of(32) || m.data.len() < m.n_out * m.n_in {
        return None;
    }
    let Some(bs) = &m.block_scales else {
        return Some((Fp8Scales::One, 1.0, u32::MAX, u32::MAX));
    };
    let n = bs.len();
    let first = (n > 0).then(|| bs.get(0))?;
    if (0..n).all(|i| bs.get(i).to_bits() == first.to_bits()) {
        return Some((Fp8Scales::One, first, u32::MAX, u32::MAX));
    }
    let cols = bs.cols.min(m.n_in);
    if bs.rows == 0 || !cols.is_multiple_of(32) || n != m.n_out.div_ceil(bs.rows) * m.n_in.div_ceil(cols) {
        return None;
    }
    let sc = match &bs.e8m0 {
        Some(e) => Fp8Scales::Expanded(e.iter().map(|&b| crate::ggml::e8m0_to_f32(b)).collect()),
        None => Fp8Scales::Stored(&bs.s[..]),
    };
    Some((sc, 1.0, bs.rows as u32, cols as u32))
}

/// The address of an FP8 matrix's stored f32 block scales (0 for none).
fn bs_addr(m: &crate::ggml::GgufMatrix) -> u64 {
    m.block_scales
        .as_ref()
        .filter(|bs| bs.e8m0.is_none())
        .map_or(0, |bs| bs.s.as_ptr() as u64)
}

/// Whether decode plans take the layers of a streamed model that are not resident as streamed
/// units (`crate::gpu::decode::Graph::units`): their matrices read in place from the mapped
/// file's pages, each unit entered before its kernels launch and left once they ran, as Metal
/// does. On a unified-memory device whose GPU walks the host's page tables (a DGX Spark's GB10):
/// a card with memory of its own would copy every streamed layer over the bus each token, and
/// its plans decline such graphs (the model's steps stay the host's). `OXINFER_CUDA_STREAM_UNITS=0`
/// declines them here too.
pub fn stream_units() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    integrated()
        && HOST_PAGES.load(Ordering::Relaxed)
        && *ON.get_or_init(|| std::env::var("OXINFER_CUDA_STREAM_UNITS").map_or(true, |v| v != "0"))
}

/// The system's page size.
fn page_size() -> usize {
    #[cfg(unix)]
    {
        unsafe extern "C" {
            fn getpagesize() -> i32;
        }
        // SAFETY: no arguments, no state.
        (unsafe { getpagesize() } as usize).max(1)
    }
    #[cfg(not(unix))]
    {
        4096
    }
}

/// Locks the pages `m` lies in into memory and reads them in ([`pin_span`]).
#[cfg(test)]
fn pin_pages(m: &[u8]) -> bool {
    if m.is_empty() {
        return true;
    }
    let ps = page_size();
    pin_span(m.as_ptr() as usize / ps * ps, (m.as_ptr() as usize + m.len()).next_multiple_of(ps))
}

/// Locks the whole pages `a..e` into memory and brings them in: memory of a mapped file that
/// the device is to read where the host has it ([`Backend::matvec_packed`],
/// [`Backend::matvec_inplace`]). False where the system refuses (`RLIMIT_MEMLOCK`, too many
/// mappings) and off unix. The lock lasts as long as the mapping, or until [`unpin_span`].
///
/// On Linux the lock is taken on fault (`mlock2`, `MLOCK_ONFAULT`) and a byte of every page
/// is read after it: plain `mlock` moves the pages in one at a time and took 0.5 ms more for
/// a matrix of 1.5 MB, 3 s of a 97-token prompt of Mistral 5 Nano whose experts were all in
/// the page cache, and with `madvise(MADV_POPULATE_READ)` in place of the reads a first
/// prompt of 110 tokens took 2.9 to 3.0 s where it takes 1.55 to 1.63.
fn pin_span(a: usize, e: usize) -> bool {
    #[cfg(unix)]
    {
        unsafe extern "C" {
            fn mlock(addr: *const c_void, len: usize) -> i32;
            #[cfg(all(target_os = "linux", any(target_arch = "aarch64", target_arch = "x86_64")))]
            fn syscall(num: std::ffi::c_long, ...) -> std::ffi::c_long;
        }
        if e <= a {
            return true;
        }
        #[cfg(all(target_os = "linux", any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            /// `mlock2`'s number.
            const SYS_MLOCK2: std::ffi::c_long = if cfg!(target_arch = "aarch64") { 284 } else { 325 };
            const MLOCK_ONFAULT: std::ffi::c_int = 1;
            // SAFETY: whole pages of the caller's mapping; nothing is written.
            if unsafe { syscall(SYS_MLOCK2, a as *const c_void, e - a, MLOCK_ONFAULT) } == 0 {
                let ps = page_size();
                let mut sum = 0u8;
                for at in (a..e).step_by(ps) {
                    // SAFETY: inside the caller's mapping.
                    sum = sum.wrapping_add(unsafe { std::ptr::read_volatile(at as *const u8) });
                }
                std::hint::black_box(sum);
                return true;
            }
        }
        // SAFETY: as above.
        unsafe { mlock(a as *const c_void, e - a) == 0 }
    }
    #[cfg(not(unix))]
    {
        let _ = (a, e);
        false
    }
}

/// Gives the whole pages `a..e` back to the system's care ([`pin_span`]'s lock ends).
fn unpin_span(a: usize, e: usize) {
    #[cfg(unix)]
    {
        unsafe extern "C" {
            fn munlock(addr: *const c_void, len: usize) -> i32;
        }
        if e > a {
            // SAFETY: whole pages; a range that is not mapped any more is an error the call
            // returns, not a fault.
            unsafe { munlock(a as *const c_void, e - a) };
        }
    }
    #[cfg(not(unix))]
    {
        let _ = (a, e);
    }
}

/// [`set_lock_room`]'s: `u64::MAX` for the system's own.
static LOCK_ROOM: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);

/// The memory the device may still lock for matrices it reads where the host has them is
/// `bytes` from now on (None: what the system can give less its reserve,
/// [`crate::platform::memory_headroom`]), as when other processes hold the rest (tests).
pub fn set_lock_room(bytes: Option<u64>) {
    LOCK_ROOM.store(bytes.unwrap_or(u64::MAX), Ordering::Relaxed);
}

/// Whether `bytes` more of locked memory leave the system its reserve. Locked pages are not
/// given back under pressure, as the page cache they were is: without this a model whose
/// experts no longer fit beside what other processes took since its load would push the
/// machine into its swap, where it now leaves them to the host's kernels.
fn lock_room(held: u64, bytes: u64) -> bool {
    match LOCK_ROOM.load(Ordering::Relaxed) {
        u64::MAX => crate::platform::memory_headroom_after_locks(held).is_none_or(|h| h >= bytes),
        room => room >= bytes,
    }
}

/// `OXINFER_CUDA_LOCK_MAX_GB`: the most memory of weights the device reads in place that is
/// locked (a number of GB, fractions allowed; none by default). Locked pages stay resident
/// as long as their model is loaded: Mistral 5 Nano's routed experts are 48 GB of the
/// release, as many of them as replies used. Past the cap the matrices not yet locked are
/// left to the host's kernels, which is said once a request.
fn lock_cap() -> Option<u64> {
    static CAP: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        let gb: f64 = std::env::var("OXINFER_CUDA_LOCK_MAX_GB").ok()?.trim().parse().ok()?;
        (gb >= 0.0).then_some((gb * (1u64 << 30) as f64) as u64)
    })
}

/// Most rows of one [`Backend::matvec_rows`] call: what the sweep kernels take (`MVFT` in
/// `inkling_cuda.cu`).
const ROWS_MAX: usize = 8;

/// Most floats in a matvec result written in place (64 pages) on a GPU with [`CudaBackend::host_rows`].
const HOST_ROWS_MAX: usize = 1 << 16;

/// The memory an allocation on the device can still take, from what `cuMemGetInfo` gave. On an
/// integrated device the driver reports the system's free pages (`MemFree`, measured on a DGX
/// Spark), which leaves out the page cache the kernel gives back on demand: the files a model was
/// just read from would count against it. There the figure is what the system can give without
/// swapping, less the reserve every load leaves it ([`crate::platform::memory_headroom`]).
/// Nothing while [`set_plan_room`] stands for a full card (the figure a plan without room
/// waits to see grow: `gpu::decode`).
pub(crate) fn usable_free(free: usize, total: usize) -> usize {
    if plan_room_denied() {
        return 0;
    }
    if let Some((_, room)) = card_free() {
        return free.min(room as usize);
    }
    if !INTEGRATED.load(Ordering::Relaxed) {
        return free;
    }
    crate::platform::memory_headroom().map_or(free, |h| h.min(total as u64) as usize)
}

/// `CUDA_KERNEL_NODE_PARAMS_v2`.
#[repr(C)]
pub struct KernelNodeParams {
    func: *mut c_void,
    grid: [u32; 3],
    block: [u32; 3],
    shmem: u32,
    params: *mut *mut c_void,
    extra: *mut *mut c_void,
    kern: *mut c_void,
    ctx: *mut c_void,
}

impl KernelNodeParams {
    /// A launch of `f` with `shmem` bytes of dynamic shared memory; `params` point at each
    /// kernel argument, whose values are read when the node is added.
    pub(crate) fn new(f: *mut c_void, grid: (u32, u32, u32), block: u32, shmem: u32, params: *mut *mut c_void) -> Self {
        KernelNodeParams {
            func: f,
            grid: [grid.0, grid.1, grid.2],
            block: [block, 1, 1],
            shmem,
            params,
            extra: std::ptr::null_mut(),
            kern: std::ptr::null_mut(),
            ctx: std::ptr::null_mut(),
        }
    }
}

/// `CUDA_MEMCPY3D`, for a graph's copy nodes (`CudaBackend::graph_dtoh`: one row of bytes).
#[repr(C)]
pub struct Memcpy3d {
    src_x: usize,
    src_y: usize,
    src_z: usize,
    src_lod: usize,
    src_type: u32,
    src_host: *const c_void,
    src_device: u64,
    src_array: *mut c_void,
    reserved0: *mut c_void,
    src_pitch: usize,
    src_height: usize,
    dst_x: usize,
    dst_y: usize,
    dst_z: usize,
    dst_lod: usize,
    dst_type: u32,
    dst_host: *mut c_void,
    dst_device: u64,
    dst_array: *mut c_void,
    reserved1: *mut c_void,
    dst_pitch: usize,
    dst_height: usize,
    width: usize,
    height: usize,
    depth: usize,
}

impl Memcpy3d {
    /// `bytes` from device memory at `src` to host memory at `dst`.
    fn dtoh(dst: *mut c_void, src: u64, bytes: usize) -> Self {
        // CU_MEMORYTYPE_HOST, CU_MEMORYTYPE_DEVICE
        let (host, device) = (1, 2);
        Memcpy3d {
            src_x: 0,
            src_y: 0,
            src_z: 0,
            src_lod: 0,
            src_type: device,
            src_host: std::ptr::null(),
            src_device: src,
            src_array: std::ptr::null_mut(),
            reserved0: std::ptr::null_mut(),
            src_pitch: bytes,
            src_height: 1,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            dst_lod: 0,
            dst_type: host,
            dst_host: dst,
            dst_device: 0,
            dst_array: std::ptr::null_mut(),
            reserved1: std::ptr::null_mut(),
            dst_pitch: bytes,
            dst_height: 1,
            width: bytes,
            height: 1,
            depth: 1,
        }
    }
}

/// The kernels that wait for the grids before them (`PDL_WAIT`) before they touch memory: in a
/// recorded graph they follow the node before them by a programmatic edge (programmatic
/// dependent launch, compute capability 9.0 on), so their blocks are resident and waiting when
/// the kernel before them lets them start (`PDL_GO`), instead of launching once it has ended.
static PDL_FUNCS: std::sync::RwLock<Vec<usize>> = std::sync::RwLock::new(Vec::new());

/// Whether recorded graphs take programmatic edges into the kernels that allow them
/// ([`PDL_FUNCS`]; `OXINFER_CUDA_PDL=0`: none, every node after the one before it has ended).
fn pdl_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OXINFER_CUDA_PDL").map_or(true, |v| v != "0"))
}

/// Marks the kernels `names` of `module` as waiting for the grids before them ([`PDL_FUNCS`]).
fn pdl_mark(cu: &Cu, module: *mut c_void, names: &[String]) {
    let mut v = PDL_FUNCS.write().unwrap_or_else(|p| p.into_inner());
    for n in names {
        let Ok(c) = CString::new(n.as_str()) else { continue };
        let mut f = std::ptr::null_mut();
        if unsafe { cu.cuModuleGetFunction(&mut f, module, c.as_ptr()) } == 0 && !v.contains(&(f as usize)) {
            v.push(f as usize);
        }
    }
}

fn pdl_func(f: *mut c_void) -> bool {
    PDL_FUNCS.read().unwrap_or_else(|p| p.into_inner()).contains(&(f as usize))
}

std::thread_local! {
    /// While a decode plan records a step as a CUDA graph (`graph_begin`): the graph and its last
    /// node; launches on this thread become nodes after it instead of running.
    static GRAPH_REC: std::cell::Cell<Option<(*mut c_void, *mut c_void)>> = const { std::cell::Cell::new(None) };
    /// Kernels launched (or recorded) on this thread, for the decode traces.
    pub(crate) static LAUNCHES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

dlsym::library! {
    pub struct Cu {
        unsafe extern "C" {
            pub fn cuInit(flags: u32) -> c_int;
            pub fn cuDeviceGet(dev: *mut c_int, ordinal: c_int) -> c_int;
            pub fn cuDeviceGetAttribute(v: *mut c_int, attr: c_int, dev: c_int) -> c_int;
            #[optional]
            pub fn cuDeviceGetName(name: *mut c_char, len: c_int, dev: c_int) -> c_int;
            #[optional]
            pub fn cuDriverGetVersion(version: *mut c_int) -> c_int;
            pub fn cuDevicePrimaryCtxRetain(ctx: *mut *mut c_void, dev: c_int) -> c_int;
            pub fn cuCtxSetCurrent(ctx: *mut c_void) -> c_int;
            pub fn cuModuleLoadData(module: *mut *mut c_void, image: *const c_void) -> c_int;
            pub fn cuModuleGetFunction(f: *mut *mut c_void, module: *mut c_void, name: *const c_char) -> c_int;
            pub fn cuMemAlloc_v2(ptr: *mut u64, bytes: usize) -> c_int;
            pub fn cuMemFree_v2(ptr: u64) -> c_int;
            pub fn cuMemcpyHtoD_v2(dst: u64, src: *const c_void, bytes: usize) -> c_int;
            pub fn cuMemcpyDtoH_v2(dst: *mut c_void, src: u64, bytes: usize) -> c_int;
            pub fn cuMemcpyDtoD_v2(dst: u64, src: u64, bytes: usize) -> c_int;
            pub fn cuMemsetD8_v2(dst: u64, value: u8, bytes: usize) -> c_int;
            pub fn cuMemAllocHost_v2(p: *mut *mut c_void, bytes: usize) -> c_int;
            pub fn cuMemFreeHost(p: *mut c_void) -> c_int;
            pub fn cuStreamCreate(stream: *mut *mut c_void, flags: u32) -> c_int;
            pub fn cuStreamSynchronize(stream: *mut c_void) -> c_int;
            pub fn cuStreamWaitEvent(stream: *mut c_void, event: *mut c_void, flags: u32) -> c_int;
            pub fn cuEventCreate(event: *mut *mut c_void, flags: u32) -> c_int;
            pub fn cuEventRecord(event: *mut c_void, stream: *mut c_void) -> c_int;
            pub fn cuEventSynchronize(event: *mut c_void) -> c_int;
            #[optional]
            pub fn cuEventElapsedTime(ms: *mut f32, start: *mut c_void, end: *mut c_void) -> c_int;
            #[optional]
            pub fn cuEventDestroy_v2(event: *mut c_void) -> c_int;
            #[optional]
            pub fn cuStreamDestroy_v2(stream: *mut c_void) -> c_int;
            #[optional]
            pub fn cuMemHostRegister_v2(p: *mut c_void, bytes: usize, flags: u32) -> c_int;
            #[optional]
            pub fn cuMemHostUnregister(p: *mut c_void) -> c_int;
            pub fn cuFuncSetAttribute(f: *mut c_void, attrib: c_int, value: c_int) -> c_int;
            pub fn cuMemcpyDtoHAsync_v2(dst: *mut c_void, src: u64, bytes: usize, stream: *mut c_void) -> c_int;
            #[optional]
            pub fn cuMemcpyHtoDAsync_v2(dst: u64, src: *const c_void, bytes: usize, stream: *mut c_void) -> c_int;
            #[optional]
            pub fn cuMemcpyDtoDAsync_v2(dst: u64, src: u64, bytes: usize, stream: *mut c_void) -> c_int;
            pub fn cuMemGetInfo_v2(free: *mut usize, total: *mut usize) -> c_int;
            pub fn cuLaunchKernel(
                f: *mut c_void, gx: u32, gy: u32, gz: u32, bx: u32, by: u32, bz: u32,
                shmem: u32, stream: *mut c_void, params: *mut *mut c_void, extra: *mut *mut c_void,
            ) -> c_int;
            pub fn cuCtxSynchronize() -> c_int;
            #[optional]
            pub fn cuGetErrorString(err: c_int, s: *mut *const c_char) -> c_int;
            #[optional]
            pub fn cuMemHostGetFlags(flags: *mut u32, p: *mut c_void) -> c_int;
            #[optional]
            pub fn cuGraphCreate(g: *mut *mut c_void, flags: u32) -> c_int;
            #[optional]
            pub fn cuGraphAddKernelNode_v2(
                node: *mut *mut c_void, g: *mut c_void, deps: *const *mut c_void, n: usize, p: *const KernelNodeParams,
            ) -> c_int;
            #[optional]
            pub fn cuGraphInstantiateWithFlags(exec: *mut *mut c_void, g: *mut c_void, flags: u64) -> c_int;
            #[optional]
            pub fn cuGraphLaunch(exec: *mut c_void, stream: *mut c_void) -> c_int;
            #[optional]
            pub fn cuGraphExecDestroy(exec: *mut c_void) -> c_int;
            #[optional]
            pub fn cuGraphDestroy(g: *mut c_void) -> c_int;
            #[optional]
            pub fn cuGraphAddDependencies_v2(
                g: *mut c_void, from: *const *mut c_void, to: *const *mut c_void, edges: *const [u8; 8], n: usize,
            ) -> c_int;
            #[optional]
            pub fn cuGraphAddMemcpyNode(
                node: *mut *mut c_void, g: *mut c_void, deps: *const *mut c_void, n: usize, p: *const Memcpy3d, ctx: *mut c_void,
            ) -> c_int;
        }
    }
}

dlsym::library! {
    pub struct Nvrtc {
        unsafe extern "C" {
            pub fn nvrtcCreateProgram(
                prog: *mut *mut c_void, src: *const c_char, name: *const c_char,
                n_headers: c_int, headers: *const *const c_char, include_names: *const *const c_char,
            ) -> c_int;
            pub fn nvrtcCompileProgram(prog: *mut c_void, n_opts: c_int, opts: *const *const c_char) -> c_int;
            pub fn nvrtcGetPTXSize(prog: *mut c_void, size: *mut usize) -> c_int;
            pub fn nvrtcGetPTX(prog: *mut c_void, ptx: *mut c_char) -> c_int;
            #[optional]
            pub fn nvrtcGetCUBINSize(prog: *mut c_void, size: *mut usize) -> c_int;
            #[optional]
            pub fn nvrtcGetCUBIN(prog: *mut c_void, cubin: *mut c_char) -> c_int;
            pub fn nvrtcGetProgramLogSize(prog: *mut c_void, size: *mut usize) -> c_int;
            pub fn nvrtcGetProgramLog(prog: *mut c_void, log: *mut c_char) -> c_int;
            pub fn nvrtcDestroyProgram(prog: *mut *mut c_void) -> c_int;
        }
    }
}

const NVRTC_CANDIDATES: &[&str] = &[
    "libnvrtc.so",
    "libnvrtc.so.13",
    "libnvrtc.so.12",
    "libnvrtc.so.11.2",
    "nvrtc64_130_0.dll",
    "nvrtc64_120_0.dll",
    "nvrtc64_112_0.dll",
];

/// Helpers shared by the initial dense module and the on-demand decode module.
/// Keep unrelated kernels out of each module's source and disk cache key.
const CUDA_COMMON: &str = r#"
// Programmatic dependent launch (`PDL_FUNCS` in `cuda.rs`): PDL_GO lets the grids after this one
// launch, PDL_WAIT waits until the grids before it have ended and their writes are seen (a kernel
// marked as taking a programmatic edge calls it before it touches memory). Nothing before 9.0, and
// in a launch without such an edge.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define PDL_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#define PDL_GO() asm volatile("griddepcontrol.launch_dependents;" ::: "memory")
#else
#define PDL_WAIT()
#define PDL_GO()
#endif
__device__ __forceinline__ float bf16f(unsigned short u) { return __uint_as_float(((unsigned int)u) << 16); }
__device__ __forceinline__ float f16f(unsigned short h) {
    unsigned int e = (h >> 10) & 31, m = h & 1023, sign = ((unsigned int)(h & 0x8000)) << 16;
    if (e == 31) return __uint_as_float(sign | 0x7f800000u | (m << 13));
    if (e == 0) return __uint_as_float(sign | __float_as_uint((float)m * 5.9604644775390625e-8f));
    return __uint_as_float(sign | ((e + 112) << 23) | (m << 13));
}

__device__ __forceinline__ float warp_sum(float v) { for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o); return v; }
__device__ __forceinline__ float warp_max(float v) { for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o)); return v; }
"#;

/// Tiled f32 GEMM: a 256-thread block computes 64 (out rows) x 64 (tokens); per 32-wide K block the
/// weights are dequantized into shared memory (transposed, `[k][row]`) next to the x tile
/// (`[k][tok]`), then each thread accumulates a 4x4 register tile with float4 shared loads.
/// The host pads the token count to a multiple of 64.
const KERNEL_SRC: &str = r#"
struct Q4W { const unsigned char* q; const unsigned short* s; };
struct Q8W { const signed char* q; const float* s; };
struct BfW { const unsigned short* w; };

// 8 consecutive values (k0 .. k0+8, k0 % 8 == 0) of block b of one row.
__device__ __forceinline__ void load8(Q4W w, unsigned int n_in, unsigned int row, unsigned int b, unsigned int k0, float* out) {
    float d = f16f(w.s[(size_t)row * (n_in / 32) + b]);
    const unsigned char* blk = w.q + (size_t)row * (n_in / 2) + b * 16;
    if (k0 < 16) { for (int i = 0; i < 8; i++) out[i] = (float)((int)(blk[k0 + i] & 15) - 8) * d; }
    else { for (int i = 0; i < 8; i++) out[i] = (float)((int)(blk[k0 - 16 + i] >> 4) - 8) * d; }
}
// Affine Q4 (MLX): a bf16 offset per group of `gk` blocks is added to every element.
struct Q4A { Q4W b; const unsigned short* o; unsigned int gpr; unsigned int gk; };
__device__ __forceinline__ void load8(Q4A w, unsigned int n_in, unsigned int row, unsigned int b, unsigned int k0, float* out) {
    load8(w.b, n_in, row, b, k0, out);
    float m = bf16f(w.o[(size_t)row * w.gpr + b / w.gk]);
    for (int i = 0; i < 8; i++) out[i] += m;
}
__device__ __forceinline__ void load8(Q8W w, unsigned int n_in, unsigned int row, unsigned int b, unsigned int k0, float* out) {
    float d = w.s[(size_t)row * (n_in / 32) + b];
    const signed char* p = w.q + (size_t)row * n_in + b * 32 + k0;
    for (int i = 0; i < 8; i++) out[i] = (float)p[i] * d;
}
struct F32W { const float* w; };
__device__ __forceinline__ void load8(F32W w, unsigned int n_in, unsigned int row, unsigned int b, unsigned int k0, float* out) {
    const float4* p = (const float4*)(w.w + (size_t)row * n_in + b * 32 + k0);
    float4 a = p[0], c = p[1];
    out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w; out[4] = c.x; out[5] = c.y; out[6] = c.z; out[7] = c.w;
}
__device__ __forceinline__ void load8(BfW w, unsigned int n_in, unsigned int row, unsigned int b, unsigned int k0, float* out) {
    const unsigned short* p = w.w + (size_t)row * n_in + b * 32 + k0;
    for (int i = 0; i < 8; i++) out[i] = bf16f(p[i]);
}

// Activation loaders: 8 consecutive k values of one token row of block b.
struct XDense {
    const float* x; unsigned int n_in;
    __device__ __forceinline__ void load8(unsigned int tok, unsigned int b, unsigned int k0, float* out) const {
        const float4* p = (const float4*)(x + (size_t)tok * n_in + b * 32 + k0);
        float4 a = p[0], c = p[1];
        out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w; out[4] = c.x; out[5] = c.y; out[6] = c.z; out[7] = c.w;
    }
};
// Convolution as an implicit GEMM: K runs over (ky, kx, ci) with cin % 32 == 0, so block b is one
// tap's contiguous channel slice of the input pixel (zeros outside the image).
// mode: 0 plain, 1 group norm (stats per group of cpg channels), 2 layer norm (per input pixel);
// st holds (mean, 1/std), gb holds gamma[cin] then beta[cin].
struct ConvP { unsigned int h, w, cin, k, stride, ow, npix, pad, mode, silu, cpg, _p; };
struct XConv {
    const float* x; ConvP p; const float2* st; const float* gb;
    __device__ __forceinline__ void load8(unsigned int tok, unsigned int b, unsigned int k0, float* out) const {
        unsigned int kk = b * 32, tap = kk / p.cin, ci0 = kk - tap * p.cin;
        int ky = (int)(tap / p.k), kx = (int)(tap % p.k);
        int oy = (int)(tok / p.ow), ox = (int)(tok % p.ow);
        int iy = oy * (int)p.stride + ky - (int)p.pad, ix = ox * (int)p.stride + kx - (int)p.pad;
        if (tok < p.npix && iy >= 0 && ix >= 0 && iy < (int)p.h && ix < (int)p.w) {
            const float4* s = (const float4*)(x + ((size_t)iy * p.w + ix) * p.cin + ci0 + k0);
            float4 a = s[0], c = s[1];
            out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w; out[4] = c.x; out[5] = c.y; out[6] = c.z; out[7] = c.w;
            if (p.mode != 0) {
                unsigned int pin = (unsigned int)iy * p.w + (unsigned int)ix;
                for (int i = 0; i < 8; i++) {
                    unsigned int ch = ci0 + k0 + i;
                    float2 m = p.mode == 1 ? st[ch / p.cpg] : st[pin];
                    float yv = (out[i] - m.x) * m.y * gb[ch] + gb[p.cin + ch];
                    out[i] = p.silu ? yv / (1.f + __expf(-yv)) : yv;
                }
            }
        } else {
            for (int i = 0; i < 8; i++) out[i] = 0.f;
        }
    }
};

template <typename W, typename X>
__device__ __forceinline__ void gemm_body(W w, X xl, float* __restrict__ y, unsigned int n_out, unsigned int n_in) {
    __shared__ __align__(16) float Ws[32][64];
    __shared__ __align__(16) float Xs[32][64];
    const unsigned int o0 = blockIdx.x * 64, t0 = blockIdx.y * 64;
    const unsigned int tid = threadIdx.x, tx = tid % 16, ty = tid / 16;
    const unsigned int lrow = tid / 4, lk = (tid % 4) * 8;
    float acc[4][4];
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) acc[i][j] = 0.f;
    for (unsigned int b = 0; b < n_in / 32; b++) {
        float wv[8];
        load8(w, n_in, o0 + lrow, b, lk, wv);
        for (int i = 0; i < 8; i++) Ws[lk + i][lrow] = wv[i];
        float xv[8];
        xl.load8(t0 + lrow, b, lk, xv);
        for (int i = 0; i < 8; i++) Xs[lk + i][lrow] = xv[i];
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 32; k++) {
            float4 wr = *(const float4*)&Ws[k][ty * 4];
            float4 xr = *(const float4*)&Xs[k][tx * 4];
            float wa[4] = { wr.x, wr.y, wr.z, wr.w };
            float xa[4] = { xr.x, xr.y, xr.z, xr.w };
            for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) acc[i][j] += wa[i] * xa[j];
        }
        __syncthreads();
    }
    for (int j = 0; j < 4; j++) {
        float* yp = y + (size_t)(t0 + tx * 4 + j) * n_out + o0 + ty * 4;
        *(float4*)yp = make_float4(acc[0][j], acc[1][j], acc[2][j], acc[3][j]);
    }
}

extern "C" __global__ void gemm_q4(const unsigned char* q, const unsigned short* s, const float* x, float* y, unsigned int n_out, unsigned int n_in) {
    Q4W w = { q, s }; XDense xl = { x, n_in }; gemm_body(w, xl, y, n_out, n_in);
}
extern "C" __global__ void gemm_q4a(const unsigned char* q, const unsigned short* s, const float* x, float* y, unsigned int n_out, unsigned int n_in, const unsigned short* o, unsigned int gpr, unsigned int gk) {
    Q4A w = { { q, s }, o, gpr, gk }; XDense xl = { x, n_in }; gemm_body(w, xl, y, n_out, n_in);
}
extern "C" __global__ void gemm_q8(const signed char* q, const float* s, const float* x, float* y, unsigned int n_out, unsigned int n_in) {
    Q8W w = { q, s }; XDense xl = { x, n_in }; gemm_body(w, xl, y, n_out, n_in);
}
extern "C" __global__ void gemm_bf(const unsigned short* wp, const void* unused, const float* x, float* y, unsigned int n_out, unsigned int n_in) {
    BfW w = { wp }; XDense xl = { x, n_in }; gemm_body(w, xl, y, n_out, n_in);
}
extern "C" __global__ void gemm_f32(const float* wp, const void* unused, const float* x, float* y, unsigned int n_out, unsigned int n_in) {
    F32W w = { wp }; XDense xl = { x, n_in }; gemm_body(w, xl, y, n_out, n_in);
}
extern "C" __global__ void conv_q4(const unsigned char* q, const unsigned short* s, const float* x, float* y, unsigned int n_out, unsigned int n_in, ConvP p, const float2* st, const float* gb) {
    Q4W w = { q, s }; XConv xl = { x, p, st, gb }; gemm_body(w, xl, y, n_out, n_in);
}
extern "C" __global__ void conv_q8(const signed char* q, const float* s, const float* x, float* y, unsigned int n_out, unsigned int n_in, ConvP p, const float2* st, const float* gb) {
    Q8W w = { q, s }; XConv xl = { x, p, st, gb }; gemm_body(w, xl, y, n_out, n_in);
}
extern "C" __global__ void conv_bf(const unsigned short* wp, const void* unused, const float* x, float* y, unsigned int n_out, unsigned int n_in, ConvP p, const float2* st, const float* gb) {
    BfW w = { wp }; XConv xl = { x, p, st, gb }; gemm_body(w, xl, y, n_out, n_in);
}

// ---- normalization statistics and softmax (two passes: mean, then mean squared deviation) ----
__device__ __forceinline__ float block_sum256(float v, float* red) {
    red[threadIdx.x] = v;
    __syncthreads();
    for (unsigned int o = 128; o > 0; o >>= 1) { if (threadIdx.x < o) red[threadIdx.x] += red[threadIdx.x + o]; __syncthreads(); }
    float t = red[0];
    __syncthreads();
    return t;
}
// One 256-thread block per group.
extern "C" __global__ void group_stats(const float* x, float2* st, unsigned int n, unsigned int c, unsigned int groups, float eps) {
    __shared__ float red[256];
    unsigned int g = blockIdx.x, cpg = c / groups;
    size_t total = (size_t)n * cpg;
    float s = 0.f;
    for (size_t i = threadIdx.x; i < total; i += 256) s += x[(i / cpg) * c + g * cpg + i % cpg];
    float mean = block_sum256(s, red) / (float)total;
    float v = 0.f;
    for (size_t i = threadIdx.x; i < total; i += 256) { float d = x[(i / cpg) * c + g * cpg + i % cpg] - mean; v += d * d; }
    float var = block_sum256(v, red) / (float)total;
    if (threadIdx.x == 0) st[g] = make_float2(mean, rsqrtf(var + eps));
}
// One warp per row.
extern "C" __global__ void row_stats(const float* x, float2* st, unsigned int c, float eps) {
    const float* row = x + (size_t)blockIdx.x * c;
    float s = 0.f;
    for (unsigned int i = threadIdx.x; i < c; i += 32) s += row[i];
    float mean = warp_sum(s) / (float)c;
    float v = 0.f;
    for (unsigned int i = threadIdx.x; i < c; i += 32) { float d = row[i] - mean; v += d * d; }
    float var = warp_sum(v) / (float)c;
    if (threadIdx.x == 0) st[blockIdx.x] = make_float2(mean, rsqrtf(var + eps));
}
// Row softmax of scaled scores in place, one warp per row; padding columns become 0.
extern "C" __global__ void softmax_rows(float* s, unsigned int cols, unsigned int ld, float scale, unsigned int causal) {
    unsigned int r = blockIdx.x;
    float* row = s + (size_t)r * ld;
    unsigned int lim = causal ? min(r + 1, cols) : cols;
    float m = -__uint_as_float(0x7f800000u);
    for (unsigned int i = threadIdx.x; i < lim; i += 32) m = fmaxf(m, row[i] * scale);
    m = warp_max(m);
    float sum = 0.f;
    for (unsigned int i = threadIdx.x; i < lim; i += 32) { float e = expf(row[i] * scale - m); row[i] = e; sum += e; }
    float inv = 1.f / warp_sum(sum);
    for (unsigned int i = threadIdx.x; i < ld; i += 32) row[i] = i < lim ? row[i] * inv : 0.f;
}
// softmax_rows (not causal) with a rank-one bias: qb[row] * kb[column] added to the scaled score.
extern "C" __global__ void softmax_rows_bias(float* s, unsigned int cols, unsigned int ld, float scale, const float* qb, const float* kb) {
    unsigned int r = blockIdx.x;
    float* row = s + (size_t)r * ld;
    float a = qb[r];
    float m = -__uint_as_float(0x7f800000u);
    for (unsigned int i = threadIdx.x; i < cols; i += 32) m = fmaxf(m, row[i] * scale + a * kb[i]);
    m = warp_max(m);
    float sum = 0.f;
    for (unsigned int i = threadIdx.x; i < cols; i += 32) { float e = expf(row[i] * scale + a * kb[i] - m); row[i] = e; sum += e; }
    float inv = 1.f / warp_sum(sum);
    for (unsigned int i = threadIdx.x; i < ld; i += 32) row[i] = i < cols ? row[i] * inv : 0.f;
}

// MoE experts. Gather: row r of the per-expert segments is token src[r] (t: a padding row, zero).
extern "C" __global__ void moe_gather(const float* x, const unsigned int* src, float* xs, unsigned int h, unsigned int t) {
    unsigned int r = blockIdx.y, s = src[r];
    for (unsigned int c = blockIdx.x * blockDim.x + threadIdx.x; c < h; c += gridDim.x * blockDim.x)
        xs[(size_t)r * h + c] = s < t ? x[(size_t)s * h + c] : 0.f;
}
// a = act(gate) * up over [rows, mi]: gate and up side by side per row ([rows, 2 mi]), or with
// `split` gate rows [rows, mi] then up rows [rows, mi]. kind: 0 SiLU, 1 tanh GELU, 2 clamped SiLU,
// 3 GPT-OSS's "swigluoai" (`(clamp(u, -l, l) + 1) g sigmoid(alpha g)`, `g = min(gate, l)`).
extern "C" __global__ void moe_act(const float* gu, float* a, unsigned int rows, unsigned int mi, unsigned int split, unsigned int kind, float limit, float alpha) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)rows * mi) return;
    size_t r = i / mi, j = i % mi;
    float g, u;
    if (split) { g = gu[i]; u = gu[(size_t)rows * mi + i]; }
    else { g = gu[r * 2 * mi + j]; u = gu[r * 2 * mi + mi + j]; }
    float v;
    if (kind == 3) {
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit) + 1.f;
        v = g / (1.f + expf(-alpha * g));
    } else if (kind == 1) {
        float k = 1.5957692f * (g + 0.044715f * g * g * g);
        v = g / (1.f + expf(-k));
    } else {
        if (kind == 2) { g = fminf(g, limit); u = fminf(fmaxf(u, -limit), limit); }
        v = g / (1.f + expf(-g));
    }
    a[i] = v * u;
}
// y[t] += weight * o[row] for each of token t's k (row, weight bits) slots, in order, unfused
// (the CPU's axpy).
extern "C" __global__ void moe_combine(const float* o, const unsigned int* slots, float* y, unsigned int h, unsigned int k) {
    unsigned int t = blockIdx.y;
    for (unsigned int c = blockIdx.x * blockDim.x + threadIdx.x; c < h; c += gridDim.x * blockDim.x) {
        float acc = y[(size_t)t * h + c];
        for (unsigned int j = 0; j < k; j++) {
            unsigned int row = slots[2 * (t * k + j)];
            float w = __uint_as_float(slots[2 * (t * k + j) + 1]);
            acc = __fadd_rn(acc, __fmul_rn(w, o[(size_t)row * h + c]));
        }
        y[(size_t)t * h + c] = acc;
    }
}
"#;

#[derive(Clone, Copy, Default)]
struct CudaWeight {
    data: u64,
    scales: u64,
    /// Affine Q4: device offsets (0 if none), offsets per row, blocks of 32 per offset group.
    offsets: u64,
    gpr: u32,
    gk: u32,
    /// A ggml block format (`WeightRef::Gguf`): its kernels, the bytes per row and the factor on
    /// every output; `data` holds the rows as stored (FP8: `scales` its block scales, `gpr` /
    /// `gk` their blocks' rows and columns).
    gg: Option<(GgKernels, u64, f32)>,
}

/// Tokens per group of the multi-token int8 matvecs (`MVQT` in `inkling_cuda.cu`).
/// Most sweeps run one group. GB10's Q8_0 in three planes can run four.
pub(crate) const MVQT: u32 = 8;

/// Rows a warp of the int8 sweeps over a step's tokens of ggml kernel id `id` (`mvqt_K`, `mvqpt_K`,
/// `mvq3t_K` and their plane kernels: `MVQT_ROWS` in `inkling_cuda.cu`, defined from this, and
/// [`GgKernels::mvqt_rows`]): each token's row of x is read once for that many rows, which at 8
/// tokens over a 19968-wide input is most of what a sweep reads (every row's sums are its
/// one-row kernel's: the same bits). 2, and 4 for NVFP4, whose rows are three planes in Muse
/// Glimmer's plans. The server with `parallel=8`, 8 requests at once, Muse Glimmer on an RTX
/// PRO 6000, tok/s at 1 / 2 / 4 rows a warp: Q4_K_M 366.0 / 393.1 / 358.5, Q8_0 307.8 / 311.7 /
/// 302.1, AD-IQ2_V2 444.7 / 470.0 / 423.5, NVFP4 174.6 / 220.4 / 227.9 (docs/muse-glimmer.md).
/// 1 on a unified-memory device but for NVFP4: on a DGX Spark's GB10 two rows a warp cost Muse
/// Glimmer's `Q4_K` GGUF 13% of the server's rate at 8 requests (98.4 tok/s at 1, 85.2 at 2).
/// `OXINFER_CUDA_MVQT_ROWS` (1 to 4) sets it for every format.
pub(crate) fn mvqt_rows(id: u32) -> u32 {
    static R: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    let env = *R.get_or_init(|| {
        std::env::var("OXINFER_CUDA_MVQT_ROWS")
            .ok()
            .and_then(|v| v.parse().ok())
            .map(|r: u32| r.clamp(1, 4))
    });
    env.unwrap_or(if id == crate::ggml::GgmlType::NVFP4 as u32 {
        4
    } else if integrated() {
        1
    } else {
        2
    })
}

/// Rows a warp of the NVFP4 sweeps over an MLP's exact quantized inputs, of `mvf4t_K` and of the
/// pairs' `mvf4pt_K` (`F4T_ROWS`, `F4PT_ROWS` in `inkling_cuda.cu`); every row's sums are its
/// one-row kernel's whatever they are. `OXINFER_CUDA_F4_ROWS=S,P` (1 to 4) sets them.
pub(crate) fn f4t_rows() -> (u32, u32) {
    static R: std::sync::OnceLock<(u32, u32)> = std::sync::OnceLock::new();
    *R.get_or_init(|| {
        let v = std::env::var("OXINFER_CUDA_F4_ROWS").unwrap_or_default();
        let mut it = v.split(',').map(|r| r.trim().parse::<u32>().ok().map(|r| r.clamp(1, 4)));
        let s = it.next().flatten().unwrap_or(3);
        (s, it.next().flatten().unwrap_or(2))
    })
}

/// Minimum tokens for tensor-core sweeps of NVFP4 and GB10's Q8_0, Q4_K, Q5_K and
/// IQ4_XS in planes, excluding pairs. Each block's dot product and each row's sum
/// match the operations and order of the one-row kernel.
/// `OXINFER_CUDA_PLANES_MMA=N` sets it (`0` keeps the dp4a sweeps).
pub(crate) fn mvqs_mma_min() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("OXINFER_CUDA_PLANES_MMA")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(MVQS_MMA_MIN)
    })
}

/// The default of [`mvqs_mma_min`].
const MVQS_MMA_MIN: u32 = 6;

/// Rows a block of `mvqs_mma` (16 or 32: `MVQS_MMA_ROWS`); `OXINFER_CUDA_PLANES_MMA_ROWS` sets it.
fn mvqs_mma_rows() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("OXINFER_CUDA_PLANES_MMA_ROWS")
            .ok()
            .and_then(|v| v.parse().ok())
            .map_or(MVQS_MMA_ROWS, |r: u32| if r <= 16 { 16 } else { 32 })
    })
}

/// The default of [`mvqs_mma_rows`].
const MVQS_MMA_ROWS: u32 = 32;

/// The tokens from which `mvqst_K` and `mvq3st_K` of kernel id `id` are `mvqs_mma`'s, launched in
/// blocks of 256 threads and 32 rows (the plain sweep's 8 warps of 4 rows where the operands are
/// not 16-byte aligned); 0: never.
fn mvqst_mma(id: u32) -> u32 {
    if id == crate::ggml::GgmlType::NVFP4 as u32 && mvqt_rows(id) == 4 {
        mvqs_mma_min().min(MVQT + 1)
    } else {
        0
    }
}

/// Whether decode plans read an NVFP4 MLP's quantized inputs as exact integers (`df4_x` and
/// `mvf4*_K`) rather than in the plan's int8 planes (`dq8_p`); `OXINFER_CUDA_F4=0` keeps the
/// planes.
pub(crate) fn f4_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OXINFER_CUDA_F4").map_or(true, |v| v != "0"))
}

/// Just the matvecs used for short rows and weights read in place.
/// Native matrices can use these without loading the graph's GEMMs,
/// int8 sweeps and routed expert kernels.
#[derive(Clone, Copy)]
struct RowKernels {
    mv: *mut c_void,
    mvp: *mut c_void,
    mvft: *mut c_void,
    mvj: *mut c_void,
    mvj4: *mut c_void,
    mvj4t16: *mut c_void,
    mvjr: *mut c_void,
    mv_threads: u32,
    mv_block: u32,
    mvp_block: u32,
    mvft_on: bool,
}

impl From<GgKernels> for RowKernels {
    fn from(k: GgKernels) -> Self {
        Self {
            mv: k.mv,
            mvp: k.mvp,
            mvft: k.mvft,
            mvj: k.mvj,
            mvj4: std::ptr::null_mut(),
            mvj4t16: std::ptr::null_mut(),
            mvjr: k.mvjr,
            mv_threads: k.mv_threads,
            mv_block: k.mv_block,
            mvp_block: k.mvp_block,
            mvft_on: k.mvft_on,
        }
    }
}

/// The kernels over one ggml block format: `inkling_cuda.cu` compiled for that format alone
/// (`GGML_ONLY`) the first time a weight of it is uploaded, and kept on disk
/// ([`CudaBackend::cached_module`]).
#[derive(Clone, Copy, PartialEq)]
struct GgKernels {
    /// `mv_K`: matrix-vector products, a warp per row, a grid row per token.
    mv: *mut c_void,
    /// `gemmi_K`: the tensor-core GEMM with the weights' exact values and split activations.
    gemmi: *mut c_void,
    /// Rows a block of `mv` takes: 8, a row per warp, or `8 N` when the kernel was compiled with
    /// `MV_ROWS` N ([`mv_rows`]).
    mv_block: u32,
    /// Threads per block of `mv` and `mvp` (`mv_block / rows` warps).
    mv_threads: u32,
    /// `mvp_K`: a gate / up pair of this format with the activation (decode plans), and the
    /// rows a block of it takes (`MVP_ROWS` per warp).
    mvp: *mut c_void,
    mvp_block: u32,
    /// `gemmh_K`: the fast prefill GEMM (f16 activations and weight values, f32 accumulation),
    /// 128 x 128 tiles; `gemmhm_K` 64 x 128, `gemmhs_K` 64 x 64 ([`gemmh_tile`]).
    pub(crate) gemmh: *mut c_void,
    pub(crate) gemmhm: *mut c_void,
    pub(crate) gemmhs: *mut c_void,
    /// `gemmhk_K` and `gemmhk_fix`: the fast GEMM by stream-K over 128 x 128 tiles
    /// ([`gemmh_stream_k`]).
    pub(crate) gemmhk: *mut c_void,
    pub(crate) gemmhk_fix: *mut c_void,
    /// `gemmhk2_K`: stream-K over 256 x 128 tiles (256 threads of 64 x 64 outputs, one block
    /// per SM, the tiles' [`GEMMHK2_SHMEM`] bytes of dynamic shared memory): half the weights' unpacking per
    /// product of the 128-row tiles.
    pub(crate) gemmhk2: *mut c_void,
    /// `gemmhk5_K`: stream-K over 512 x 64 tiles (the same warps; [`GEMMHK5_SHMEM`]): a step of
    /// up to 512 rows unpacks each weight once ([`gemm_512`]).
    pub(crate) gemmhk5: *mut c_void,
    /// `gemmq*_K`: the int8 prefill GEMM by stream-K, a kernel per tile of [`GEMMQ_TILES`]
    /// (null for unsupported formats), over x rounded by `dq8_x`
    /// ([`gemmq_launch`]).
    pub(crate) gemmq: [*mut c_void; GEMMQ_TILES.len()],
    /// `gemmqp*_K`: the same over a gate / up pair of one format, writing act(gate) * up.
    pub(crate) gemmqp: [*mut c_void; GEMMQ_TILES.len()],
    /// GB10 Q8_0 projection followed by Qwen4's four-stream read.
    pub(crate) gemmq_hc: *mut c_void,
    /// The format scales per 16 values (Q6_K, Q3_K, IQ2_XS, IQ2_S, IQ1_M).
    pub(crate) k16: bool,
    /// IQ1 and IQ2 prefill keeps f16 operands unless the plan requests int8 explicitly.
    low_iq: bool,
    /// `mvq_K` / `mvqp_K`: the int8 matvec and gate / up pair (Q4_K, Q6_K, Q8_0; null for the
    /// other formats) over x rounded by `dq8_x`.
    pub(crate) mvq: *mut c_void,
    pub(crate) mvqp: *mut c_void,
    /// `mvqpq_K`: `mvqp_K` (32 rows a block of 256 threads, 4 a warp) that also rounds its
    /// output for the int8 matvec after it as `dq8_x` would (the same bits, a launch fewer).
    /// Null where `mvqp` is.
    pub(crate) mvqpq: *mut c_void,
    /// `mvq3_K`: two or three int8 matvecs over one x in one launch (decode plans' q / k / v).
    pub(crate) mvq3: *mut c_void,
    /// `mvft_K` / `mvpft_K`: `mv` and `mvp` over up to [`MVQT`] tokens in one sweep of the
    /// weights, each token its one-token launch's bits (the multi-token steps of the formats on
    /// the f32 matvecs).
    pub(crate) mvft: *mut c_void,
    pub(crate) mvpft: *mut c_void,
    /// `mvj_K`: several `mvft` products in one launch, and `mvjr_K`: several one-row `mv`
    /// products in one launch ([`CudaBackend::rows_in_place`]: the matrices a device reads
    /// where the host has them).
    mvj: *mut c_void,
    mvjr: *mut c_void,
    /// Whether the plans take `mvft` / `mvpft` for this format ([`mvft_kind`]).
    pub(crate) mvft_on: bool,
    /// Rows a warp of the int8 sweeps (`MVQT_ROWS` of the module, [`mvqt_rows`]).
    pub(crate) mvqt_rows: u32,
    /// The sweeps in planes from this many tokens may use the tensor cores
    /// ([`mvqs_mma_min`], 0: none): `mvqsm_K`, `mvq3sm_K` in place of
    /// `mvqst_K`, `mvq3st_K` ([`Self::mvqst_pick`]).
    pub(crate) mvqst_mma: u32,
    /// The GB10 tensor-core kernels for residuals require three planes and aligned weights.
    pub(crate) mvqsm_gb10: bool,
    pub(crate) mvqsm: *mut c_void,
    pub(crate) mvq3sm: *mut c_void,
    /// GB10 tensor-core sweeps over two or four groups of eight tokens.
    mvqsm16: *mut c_void,
    mvq3sm16: *mut c_void,
    mvqsm32: *mut c_void,
    mvq3sm32: *mut c_void,
    /// `mvqt_K`, `mvqpt_K`, `mvq3t_K`: the three over up to [`MVQT`] tokens in one sweep of the
    /// weights (null with `mvq`).
    pub(crate) mvqt: *mut c_void,
    pub(crate) mvqpt: *mut c_void,
    pub(crate) mvq3t: *mut c_void,
    /// The same sweeps for 9 to 16 single-plane rows on GB10.
    pub(crate) mvqt16: *mut c_void,
    pub(crate) mvqpt16: *mut c_void,
    pub(crate) mvq3t16: *mut c_void,
    /// Single-plane tensor-core sweeps for Q4_K, Q5_K, IQ4_XS and Q8_0
    /// (from 17 rows). Each pair holds the single and triple projection.
    mvqm16: [*mut c_void; 2],
    mvqm24: [*mut c_void; 2],
    mvqm32: [*mut c_void; 2],
    mvqm32_half: [*mut c_void; 2],
    mvqm_min: u32,
    pub(crate) dq8_x: *mut c_void,
    /// `dq8_t`: `dq8_x` that also sets a flag when a value is not finite (the int8 GEMM's
    /// input; null with `gemmq`).
    pub(crate) dq8_t: *mut c_void,
    /// `dq8_p`: `dq8_t` in several planes (plane 0 its rows, each further one the residual of
    /// those before it, rounded the same way); null with `gemmq`.
    pub(crate) dq8_p: *mut c_void,
    /// `mvqs_K`, `mvqps_K`, `mvq3s_K`: `mvq_K`, `mvqp_K` and `mvq3_K` over rows rounded in
    /// several planes (`dq8_p`), a block of the weights unpacked once for a row's planes and
    /// a block's products over the planes added; a grid row per token. Null where `mvq` is.
    pub(crate) mvqs: *mut c_void,
    pub(crate) mvqps: *mut c_void,
    pub(crate) mvq3s: *mut c_void,
    /// `mvqst_K`, `mvqpst_K`, `mvq3st_K`: the same over up to `MVQT` tokens in one sweep of the
    /// weights (as `mvqt_K` beside `mvq_K`), each token its `mvqs_K` bits.
    pub(crate) mvqst: *mut c_void,
    /// GB10's Q8_0 projection of 256 or 512 inputs in planes, one
    /// subgroup of 8 or 16 lanes per row.
    pub(crate) mvqs_short: *mut c_void,
    pub(crate) mvqpst: *mut c_void,
    pub(crate) mvq3st: *mut c_void,
    /// GB10's Q8_0 sweep in planes of two tokens per grid row.
    pub(crate) mvq3s2: *mut c_void,
    /// GB10's four-token sweep for 8192 columns over three Q8_0 planes.
    pub(crate) mvq3s4: *mut c_void,
    /// NVFP4 only (else null): `df4_x`, an NVFP4 MLP's quantized input (`Ew::Nvfp4Act`) as
    /// exact int16 integers and a power of two per 16, and the matvecs over such rows: `mvf4_K`,
    /// `mvf4p_K` (a grid row per token) and `mvf4t_K`, `mvf4pt_K` (up to [`MVQT`] tokens a sweep,
    /// [`f4t_rows`] rows a warp), each token's sums the same bits in all ([`f4_on`]).
    pub(crate) df4_x: *mut c_void,
    pub(crate) mvf4: [*mut c_void; 4],
    /// `mvxqp_K` / `mvxsqp_K`: `mvxq_K` / `mvxsq_K` over rows in several planes. Null where
    /// they are.
    pub(crate) mvxqp: *mut c_void,
    /// GB10: the same pairs in four-block strips shared across sessions.
    pub(crate) mvxqpt: *mut c_void,
    pub(crate) mvxsqp: *mut c_void,
    /// GB10's three-plane sum over eight experts of 512 inputs.
    pub(crate) mvxsqpt: *mut c_void,
    /// GB10's single-plane pairs and sums for 16 or 8 experts of 512 inputs.
    pub(crate) mvxqt: *mut c_void,
    pub(crate) mvxsqt: *mut c_void,
    pub(crate) mvxsqt8: *mut c_void,
    /// `mvx_K` / `mvxs_K`: the routed experts of a decode plan over a table of the experts'
    /// matrices (the gate / up pair with its activation, the weighted down sum; null when the
    /// module has none).
    pub(crate) mvx: *mut c_void,
    pub(crate) mvxs: *mut c_void,
    /// `mvxg_K`: `mvx_K` over a multi-token step grouped by expert (each chosen expert's rows
    /// unpacked once for the tokens that chose it; null when absent).
    pub(crate) mvxg: *mut c_void,
    /// `mvxq_K` / `mvxsq_K`: `mvx_K` / `mvxs_K` over x and the activations rounded to int8
    /// (`dq8_x`), the stored integers against them with dp4a; null for the formats without them
    /// ([`mvxq_kind`]).
    pub(crate) mvxq: *mut c_void,
    pub(crate) mvxsq: *mut c_void,
    /// `mq_dump_K`: the integers and scales `MQ` reads (tests).
    #[cfg(test)]
    pub(crate) mq_dump: *mut c_void,
    /// `gemmhx_K`: the routed experts of a prefill step grouped by expert, a launch for all of
    /// them over the tiles `dmoe_group` lists (null when absent).
    pub(crate) gemmhx: *mut c_void,
    /// `gemmhxa_K`: `gemmhx_K` over gate / up pairs fused with their clamped SwiGLU, f16 outputs
    /// (MAGI-2's routed experts, `cuda_magi2.rs`; null when absent).
    pub(crate) gemmhxa: *mut c_void,
    /// `gemmhx_K` / `gemmhxa_K` in tiles of 128 entries (null when absent).
    pub(crate) gemmhx2: *mut c_void,
    pub(crate) gemmhxa2: *mut c_void,
    /// `gemmix_K`: the same on the exact GEMM (`gemmi_K`'s products: the stored integers against
    /// the rows' two f16 halves), for the plans of a graph with planes; 64 x 64 tiles.
    pub(crate) gemmix: *mut c_void,
    /// `gemmqx_K`: `gemmhx_K` on int8 (`cuda_gemmq.cu`: rows rounded by `dq8_t`, the formats with
    /// the int8 GEMM; null for the others), [`GEMMQX_SHMEM`] bytes of dynamic shared memory.
    pub(crate) gemmqx: *mut c_void,
    /// GB10: four steps per group in shared memory, with an optional
    /// gate / up pair that writes the down projection's int8 inputs.
    pub(crate) gemmqx4: *mut c_void,
    pub(crate) gemmqxp4: *mut c_void,
}

impl GgKernels {
    /// Four superblocks per tile. The 24-row and 32-row kernels can
    /// also finish with two. Short rows and unaligned weights keep dp4a.
    fn single_plane_mma(&self, nt: u32, n_in: u32, weights: &[Wg]) -> Option<*mut c_void> {
        if !(self.mvqm_min..=32).contains(&nt) || n_in < 1024 || !n_in.is_multiple_of(512) {
            return None;
        }
        let whole = n_in.is_multiple_of(1024);
        let pair = match nt {
            ..=15 if weights.len() == 2 => return None,
            ..=16 if !whole => return None,
            ..=16 => self.mvqm16,
            17..=24 => self.mvqm24,
            _ if whole => self.mvqm32,
            _ => self.mvqm32_half,
        };
        let f = pair[usize::from(weights.len() == 3)];
        (!f.is_null() && weights.iter().all(|w| (w.q | w.rb) & 15 == 0)).then_some(f)
    }

    /// A GB10 tile copies 32 blocks of each row in aligned pieces of 16 bytes.
    fn plane_mma(&self, np: u32, n_in: u32, w: &[Wg]) -> bool {
        self.mvqsm_gb10 && np == 3 && (1024..=8192).contains(&n_in) && n_in.is_multiple_of(1024) && w.iter().all(|v| (v.q | v.rb) & 15 == 0)
    }

    /// Only the wider GB10 kernels can take more than MVQT rows.
    /// All other sweeps, including gate/up pairs, keep the original bound.
    fn mvqst_step(&self, t: u32, np: u32, n_in: u32, w: &[Wg]) -> u32 {
        let (wide, widest) = if w.len() == 3 {
            (self.mvq3sm16, self.mvq3sm32)
        } else {
            (self.mvqsm16, self.mvqsm32)
        };
        if t <= MVQT || wide.is_null() || !(1..=MVQT).contains(&self.mvqst_mma) || !self.plane_mma(np, n_in, w) {
            MVQT
        } else if t > 2 * MVQT && !widest.is_null() {
            4 * MVQT
        } else {
            2 * MVQT
        }
    }

    /// The sweep over rows in planes of `nt` tokens, of one matrix or of three (`mvqst_K` or
    /// `mvq3st_K`, or their tensor-core kernels), its rows a block and its threads.
    pub(crate) fn mvqst_pick(&self, nt: u32, np: u32, n_in: u32, w: &[Wg]) -> (*mut c_void, u32, u32) {
        let three = w.len() == 3;
        if nt > MVQT {
            debug_assert!(nt <= self.mvqst_step(nt, np, n_in, w));
            if nt > 2 * MVQT {
                return (if three { self.mvq3sm32 } else { self.mvqsm32 }, 16, 256);
            }
            return (if three { self.mvq3sm16 } else { self.mvqsm16 }, 16, 256);
        }
        let m = if three { self.mvq3sm } else { self.mvqsm };
        if self.mvqst_mma > 0 && nt >= self.mvqst_mma && !m.is_null() {
            if !self.mvqsm_gb10 {
                // NVFP4. The kernel itself checks its operands' alignment.
                return (m, mvqs_mma_rows(), 256);
            }
            if self.plane_mma(np, n_in, w) {
                return (m, 16, 256);
            }
        }
        (
            if three { self.mvq3st } else { self.mvqst },
            self.mv_threads / 32 * self.mvqt_rows,
            self.mv_threads,
        )
    }
    /// The model's weights and kernels can serve plans with different rounding choices.
    /// Apply the plan's choice to its own copy, including paired and grouped products.
    fn for_plan(mut self, low_iq_i8: bool) -> Self {
        if self.low_iq && !low_iq_i8 {
            self.gemmq.fill(std::ptr::null_mut());
            self.gemmqp.fill(std::ptr::null_mut());
            self.gemmqx = std::ptr::null_mut();
        }
        self
    }

    /// Whether the format has the int8 GEMM's kernels.
    pub(crate) fn has_gemmq(&self) -> bool {
        !self.gemmq[0].is_null() && !self.gemmqp[0].is_null() && !self.dq8_t.is_null()
    }

    /// A plan with the int8 GEMM ([`gemm_i8`]) takes it for every enabled format on a discrete
    /// card. On unified memory, formats with a scale per 16 values keep the f16 GEMM unless
    /// `OXINFER_CUDA_GEMM_I8=1` forces int8. They take two 16-wide MMAs and twice the scaling
    /// per step. See the Q6_K and Q3_K results on a GB10 in docs/platforms.md.
    pub(crate) fn i8(&self) -> bool {
        self.has_gemmq() && (!self.k16 || !integrated() || gemm_i8_env() == Some(true))
    }
}

/// Rows per warp of the ggml matvec kernel of `kind` (`MV_ROWS` in `inkling_cuda.cu`), 0 for the
/// kernel with a warp per row and four values per lane. On a discrete card that kernel runs at
/// what the card's memory gives (docs/platforms.md) and is kept; on a unified-memory device (the
/// GB10 of a DGX Spark) it is bound by its loads and arithmetic, and a lane takes whole blocks of
/// 32 values, for the number of rows that measured fastest per format there
/// (`cargo test --profile ci --lib ggml_bench -- --ignored --nocapture` with
/// `OXINFER_CUDA_MV_ROWS=N`, which sets it for every format).
fn mv_rows(kind: crate::ggml::GgmlType, unified: bool) -> u32 {
    use crate::ggml::GgmlType::*;
    static ROWS: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    if let Some(n) = *ROWS.get_or_init(|| std::env::var("OXINFER_CUDA_MV_ROWS").ok().and_then(|v| v.parse().ok())) {
        return n.min(8);
    }
    // On a discrete card (an RTX PRO 6000 Blackwell), with the gate / up pairs fused (`mvp`): a
    // row per warp with blocks of 32 per lane in 128-thread blocks ([`mv_threads`]) decodes
    // Llama-3.2-1B Q4_K_M at 768 tok/s and Qwen3-8B Q4_K_M at 169, against 666 / 161 for the
    // warp per row with four values per lane and the pairs unfused; two rows per warp 671 / 172,
    // 256-thread blocks 713 / 170, 64-thread blocks 750 / 171.
    if !unified {
        return 1;
    }
    // GB/s of weights over 17408 x 5120 and 5120 x 17408, two passes each, against the warp
    // per row: IQ4_XS 201 against 156, IQ3_XXS 167 / 148, Q5_K 180 / 154, Q6_K 172 / 153, Q4_K
    // 161 / 146, IQ4_NL 204 / 154, Q8_0 207 / 184, Q4_0 222 / 180, Q2_K 221 / 208, Q3_K 136 /
    // 129, IQ3_S 154 / 148; the IQ2 formats level at two rows and ahead at eight (IQ2_XXS 222 /
    // 155, IQ2_XS 226 / 187, IQ2_S 197 / 186). The other formats were not measured.
    match kind {
        IQ2_XXS | IQ2_XS | IQ2_S => 8,
        IQ4_XS | IQ4_NL | IQ3_S | IQ3_XXS | Q2_K | Q3_K | Q4_K | Q5_K | Q6_K | Q8_0 | Q4_0 => 2,
        _ => 0,
    }
}

/// Whether the routed experts of ggml kind `id` take the int8 matvecs (`mvxq_K` / `mvxsq_K`:
/// `MQ` in `inkling_cuda.cu` reads the format as int8): Q8_0, Q4_0, the K-quants (Q2_K to
/// Q6_K), IQ4_NL, IQ4_XS, and the i-quants of grid values (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS,
/// IQ3_S, IQ1_S, IQ1_M), which llama.cpp's MMVQ reads the same way: every format the dense
/// int8 matvecs take ([`mvq_rest`]'s among them: Q4_0, Q2_K, Q3_K and IQ4_NL kept the f32
/// expert matvecs until `MQ` read them). `OXINFER_CUDA_MVXQ=0` keeps every format on the f32
/// expert matvecs (as `gpu::exact` does, with the other int8 matvecs); `OXINFER_CUDA_MVXQ_REST=0`
/// those four alone.
pub(crate) fn mvxq_kind(id: u32) -> bool {
    static ON: std::sync::OnceLock<(bool, bool)> = std::sync::OnceLock::new();
    let on = |name: &str| std::env::var(name).map_or(true, |v| v != "0");
    let (all, rest) = *ON.get_or_init(|| (on("OXINFER_CUDA_MVXQ"), on("OXINFER_CUDA_MVXQ_REST")));
    all && (matches!(id, 8 | 12 | 13 | 14 | 16 | 17 | 18 | 19 | 21 | 22 | 23 | 29) || (rest && matches!(id, 2 | 10 | 11 | 20)))
}

/// Whether Q5_K and IQ4_XS get the int8 matvecs (`mvq_K` and the rest, as Q4_K, Q6_K and Q8_0
/// have). First on a unified-memory device, where the f32 matvecs of those formats are bound by
/// their arithmetic (docs/performance.md, "DGX Spark, CUDA: decode kernels"); on a discrete card
/// too since they were measured there (an RTX 5080, Llama-3.2-1B, ms a step of 1 / 8 rows:
/// Q5_K_M 1.85 / 8.75 -> 1.53 / 3.18, IQ4_XS 2.13 / 10.81 -> 1.48 / 2.92: the f32 matvec read
/// the weights once per row, the int8 sweep once). `OXINFER_CUDA_MVQ_MORE=0` keeps them on the
/// f32 matvec.
pub(crate) fn mvq_more() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OXINFER_CUDA_MVQ_MORE").map_or(true, |v| v != "0"))
}

/// Whether `kind` is one of the other formats `MQ` reads as int8 and gets the int8 matvecs too,
/// as [`mvq_more`]'s two (`OXINFER_CUDA_MVQ_REST=0`: none). A step of several tokens then reads
/// their weights once on the int8 sweep (`mvqt_K`), each token its one-token step's bits, where
/// the f32 matvec's sweep costs as much as a read per token (DGX Spark, 17408 x 5120 at 8
/// tokens: IQ3_S 1165 us a grid row per token, 1555 on the f32 sweep; docs/performance.md). x
/// is rounded to int8 per block of 32 as for the other int8 matvecs, the CPU's decode kernels
/// and the routed experts. On a discrete card too (an RTX 5080, ms a step of 1 / 8 rows:
/// Llama-3.2-1B Q4_0 1.90 / 9.42 -> 1.45 / 3.29, Q3_K_L 2.15 / 11.30 -> 1.36 / 3.05, IQ3_M
/// 1.88 / 9.05 -> 1.31 / 2.93; Qwen3.5-4B Q3_K_M 5.69 / 27.14 -> 3.98 / 8.98; and every other
/// format of the list on Llama-3.2-1B files of mostly that format: IQ4_NL 1.87 / 9.72 -> 1.32 /
/// 2.65, Q2_K 1.82 / 8.92 -> 1.14 / 2.63, IQ3_S 1.90 / 9.42 -> 1.25 / 2.76, IQ3_XXS 1.88 /
/// 11.55 -> 1.14 / 2.66, IQ2_S 1.87 / 11.44 -> 1.10 / 2.56, IQ2_XS 1.83 / 11.07 -> 1.06 /
/// 2.64, IQ2_XXS 1.76 / 10.85 -> 1.00 / 2.47, IQ1_M 1.90 / 11.42 -> 1.05 / 2.76, IQ1_S 1.85 /
/// 11.04 -> 1.01 / 2.63; rows the bits of one-token steps in each; docs/performance.md).
pub(crate) fn mvq_rest(kind: crate::ggml::GgmlType) -> bool {
    use crate::ggml::GgmlType::*;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OXINFER_CUDA_MVQ_REST").map_or(true, |v| v != "0"))
        && matches!(
            kind,
            IQ4_NL | Q4_0 | Q3_K | Q2_K | IQ3_S | IQ3_XXS | IQ2_XXS | IQ2_XS | IQ2_S | IQ1_S | IQ1_M
        )
}

/// Whether NVFP4 blocks get the int8 matvecs (`MQ<K_NVFP4>`: the E2M1 codes as twice their
/// value, a float scale per 16), so that a step of several rows reads them once: on the float
/// matvec a row more cost 0.43 of a step (Muse Glimmer 1.5 NVFP4 on a DGX Spark: 8 requests at
/// once 23.7 tok/s for 12.0 alone; docs/muse-glimmer.md). The graphs that hold such matrices ask
/// for three planes of x where their inputs must be exact ([`crate::gpu_decode::Graph::act_planes`]).
/// `OXINFER_CUDA_MVQ_NVFP4=0` keeps the float matvec.
pub(crate) fn mvq_nvfp4(kind: crate::ggml::GgmlType) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    kind == crate::ggml::GgmlType::NVFP4 && *ON.get_or_init(|| std::env::var("OXINFER_CUDA_MVQ_NVFP4").map_or(true, |v| v != "0"))
}

/// Whether a step of several tokens runs the f32 matvecs of `kind` as one sweep of the weights
/// (`mvft_K` / `mvpft_K`, each token its one-token step's bits) instead of a grid row per token
/// (a read of the weights per token): on a unified-memory device, for the formats where the
/// sweep measured faster there (a DGX Spark, 8 tokens over 17408 x 5120 / 5120 x 17408, us a
/// grid row per token -> the sweep). Those on the matvec with a warp per row and four values a
/// lane ([`mv_rows`] 0): F32 11832 / 11647 -> 2363 / 2457, F16 5779 / 5595 -> 957 / 1918, BF16
/// 5774 / 5569 -> 920 / 1918, Q5_0 2396 / 2312 -> 472 / 822, Q4_1 2254 / 2137 -> 450 / 878, Q5_1
/// 2622 / 2586 -> 453 / 1071, IQ1_S 1137 / 1141 -> 462 / 487, IQ1_M 1464 / 1496 -> 418 / 456;
/// and Q8_0 3012 / 3008 -> 1629 / 1901, Q5_K 1929 / 1876 -> 1567 / 1617. The other formats
/// with a lane per block of 32 were level or behind (each lane loads 8 tokens' 32 floats, 1
/// KB of x for 18 bytes of weights: IQ3_S 1239 / 1177 -> 1555 / 1611, IQ2_S 721 / 744 -> 1631 /
/// 1832, Q2_K 877 / 877 -> 1533 / 1589); on such a device they are on the int8 matvecs
/// ([`mvq_rest`]), whose sweep of 8 tokens costs a one-token step (IQ3_S 147 -> 190 us).
/// Not on a discrete card: an RTX 5080 gained nothing from it (Qwen3.5-0.8B and 4B in bf16
/// level, 6.84 / 6.88 and 19.9 / 19.8 ms a step of 8 rows; Llama-3.2-1B IQ3_M on the f32
/// matvecs 9.05 -> 11.14). `OXINFER_CUDA_MVFT=0` / `1`: no format / every format, on any
/// device.
pub(crate) fn mvft_kind(kind: crate::ggml::GgmlType, unified: bool) -> bool {
    use crate::ggml::GgmlType::*;
    static ON: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    match *ON.get_or_init(|| std::env::var("OXINFER_CUDA_MVFT").ok().map(|v| v != "0")) {
        Some(on) => on,
        None => unified && (mv_rows(kind, unified) == 0 || matches!(kind, Q8_0 | Q5_K)),
    }
}

/// Whether Q5_K and IQ4_XS with the int8 matvecs ([`mvq_more`]) also take their multi-token
/// sweep (`mvqt_K`: each token its one-token step's bits), as Q4_K, Q6_K and Q8_0 do. On a DGX
/// Spark, Qwen3.8-27B UD-Q4_K_M's exact steps of 2 / 4 / 8 rows took 79 / 88 / 110 ms with it
/// against 117 / 209 / 393 without (a read of those weights per token) and 92 / 100 / 120 on the
/// fast plans' GEMMs, before [`mvq_rest`] gave the file's other formats their sweep (76 / 82 /
/// 93; docs/performance.md). `OXINFER_CUDA_MVQT_MORE=0` reads them once per
/// token again (and gives them to the GEMMs of a fast plan, [`multi_fast`]).
pub(crate) fn mvqt_more() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OXINFER_CUDA_MVQT_MORE").map_or(true, |v| v != "0"))
}

/// Whether the matvecs of `kind` read their rows through shared memory (`MV_STAGE` in
/// `inkling_cuda.cu`: a warp's lanes load 4 superblocks of its rows together as consecutive
/// words, then each lane takes its block from there). On a unified-memory device, for the formats
/// where it measured faster there (a DGX Spark's GB10, GB/s of weights over 17408 x 5120 / 5120 x
/// 17408, int8 matvec where the format has one: Q4_K 195 / 191 -> 229 / 226, Q5_K 185 / 182 ->
/// 229 / 227, Q6_K 173 / 169 -> 220 / 218, Q8_0 227 / 228 -> 231 / 229; f32 matvec: Q3_K 140-146
/// / 121-127 -> 186-195 / 178-182, IQ3_S 156-165 / 139-142 -> 204-211 / 193-194, IQ3_XXS 173-177 /
/// 151-152 -> 214-217 / 189-195, the IQ2 formats and Q2_K level or ahead; IQ4_XS, IQ4_NL and Q4_0
/// level or behind, not taken; docs/performance.md). `OXINFER_CUDA_MV_STAGE=0` / `1`: never / for
/// those formats on any device.
pub(crate) fn mv_stage(kind: crate::ggml::GgmlType, unified: bool) -> bool {
    use crate::ggml::GgmlType::*;
    static ON: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    ON.get_or_init(|| std::env::var("OXINFER_CUDA_MV_STAGE").ok().map(|v| v != "0"))
        .unwrap_or(unified)
        && matches!(
            kind,
            Q4_K | Q5_K | Q6_K | Q8_0 | Q2_K | Q3_K | IQ3_S | IQ3_XXS | IQ2_XXS | IQ2_XS | IQ2_S
        )
}

/// Threads per block of the ggml matvec: 128 on discrete cards (faster than 256 there, see
/// [`mv_rows`]), 256 on unified-memory devices (as measured there).
fn mv_threads(unified: bool) -> u32 {
    static T: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    if let Some(n) = *T.get_or_init(|| std::env::var("OXINFER_CUDA_MV_THREADS").ok().and_then(|v| v.parse().ok())) {
        return n.clamp(32, 1024) / 32 * 32;
    }
    if unified { 256 } else { 128 }
}

/// A weight matrix as the ggml kernels take it (`W` in `inkling_cuda.cu`).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Wg {
    q: u64,
    s: u64,
    ef: u64,
    rb: u64,
    es: u64,
    ss: u64,
    f: f32,
    sr: u32,
    sc: u32,
    ncb: u32,
}

impl Wg {
    fn of(cw: &CudaWeight) -> Option<(GgKernels, Wg)> {
        let (k, rb, f) = cw.gg?;
        // Block scales (FP8, [`CudaBackend::upload_fp8`]): `gpr` x `gk` blocks over rows of
        // `rb` one-byte values.
        let (s, sr, sc, ncb) = match cw.scales {
            0 => (0, 1, 1, 1),
            s => (s, cw.gpr, cw.gk, rb.div_ceil(cw.gk.max(1) as u64) as u32),
        };
        Some((
            k,
            Wg {
                q: cw.data,
                s,
                rb,
                f,
                sr,
                sc,
                ncb,
                ..Wg::default()
            },
        ))
    }
}

/// The GEMM kernels' parameters (`GemmP` in `inkling_cuda.cu`): `rows` rows of `x` (`xs` floats
/// apart) into rows of `y` (`ys` apart); mode 0 stores, 1 adds.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GemmP {
    x: u64,
    y: u64,
    gidx: u64,
    tiles: u64,
    ntiles: u64,
    wrow: u64,
    xh: u64,
    xl: u64,
    n_in: u32,
    n_out: u32,
    rows: u32,
    xs: u32,
    ys: u32,
    mode: u32,
    mi: u32,
    inter: u32,
    beta: f32,
    lbeta: f32,
    /// A table of the experts' matrices (`W` entries) for the tiles' experts, or 0.
    wtab: u64,
}

/// The fast prefill GEMM's parameters (`GemmH` in `inkling_cuda.cu`): `rows` f16 rows of `xh`
/// (`xs` halves apart) into rows of `y` (`ys` floats apart); mode 0 stores, 1 adds.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct GemmH {
    pub xh: u64,
    pub y: u64,
    pub n_in: u32,
    pub n_out: u32,
    pub rows: u32,
    pub xs: u32,
    pub ys: u32,
    pub mode: u32,
}

/// The int8 prefill GEMM's parameters (`GemmQ` in `cuda_gemmq.cu`): `rows` rows of `n_in` int8 at
/// `xq` with their blocks' (d, d sum q) at `xd` (rows of `n_in / 32` pairs), into rows of `y`
/// (`ys` floats apart; `mode` 1 adds); `st`: a word per block of the launch, `flag`: set when a
/// block gave up waiting for another's, `seq`: this launch ([`gemmq_seq`]).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct GemmQ {
    pub(crate) xq: u64,
    pub(crate) xd: u64,
    pub(crate) y: u64,
    pub(crate) st: u64,
    pub(crate) flag: u64,
    pub(crate) n_in: u32,
    pub(crate) n_out: u32,
    pub(crate) rows: u32,
    pub(crate) ys: u32,
    pub(crate) mode: u32,
    pub(crate) seq: u32,
    /// A pair's outputs also rounded to int8 rows here (`oq`) and their blocks' scales (`od`), as
    /// `dq8_t` rounds them, for the int8 GEMM after it; 0: not.
    pub(crate) oq: u64,
    pub(crate) od: u64,
}

/// Rows per routed expert from which a pass's GGUF experts go to the device
/// (`Backend::moe_transient_min_rows`).
const GGUF_MOE_MIN_ROWS: usize = 24;

/// The bound of [`fits_halves`] as a float.
const HALVES_MAX: f32 = 32768.0;

/// Whether every value is finite and below 32768 in magnitude: what the ggml GEMMs' split into
/// f16 halves holds (`split_h2` in `inkling_cuda.cu`). Checked across the thread pool.
fn fits_halves(x: &[f32]) -> bool {
    const CHUNK: usize = 1 << 16;
    let bad = std::sync::atomic::AtomicBool::new(false);
    crate::pool::run(x.len().div_ceil(CHUNK), &|i| {
        let c = &x[i * CHUNK..((i + 1) * CHUNK).min(x.len())];
        if c.iter().fold(0u32, |m, v| m.max(v.to_bits() & 0x7fff_ffff)) >= 0x4700_0000 {
            bad.store(true, Ordering::Relaxed);
        }
    });
    !bad.load(Ordering::Relaxed)
}

/// The ggml formats with device kernels (`dq<K>` in `inkling_cuda.cu`): every block format but
/// the ternary and 1-bit ones, the float ones, and NVFP4 in ggml's blocks (how the loaders
/// hold a release's NVFP4 matrices, `model::nvfp4_blocks`; its tensor's factor is `W::f`).
fn gg_supported(kind: crate::ggml::GgmlType) -> bool {
    use crate::ggml::GgmlType::*;
    matches!(
        kind,
        F32 | F16
            | BF16
            | Q4_0
            | Q4_1
            | Q5_0
            | Q5_1
            | Q8_0
            | Q2_K
            | Q3_K
            | Q4_K
            | Q5_K
            | Q6_K
            | IQ1_S
            | IQ1_M
            | IQ2_XXS
            | IQ2_XS
            | IQ2_S
            | IQ3_XXS
            | IQ3_S
            | IQ4_NL
            | IQ4_XS
            | MXFP4
            | NVFP4
    )
}

type GgCache = std::collections::HashMap<u32, std::sync::OnceLock<Option<GgKernels>>>;

/// The supported GGUF formats and three native variants. Reserve the slots up front so
/// lookups need no global lock. The modules themselves still load on demand.
fn gg_cache() -> GgCache {
    use crate::ggml::GgmlType;
    GgmlType::ALL
        .into_iter()
        .chain([GgmlType::NVFP4])
        .filter(|&k| gg_supported(k))
        .map(GgmlType::id)
        .chain(200..=202)
        .map(|id| (id, std::sync::OnceLock::new()))
        .collect()
}

/// Matrix formats worth compiling together. On GB10, automatically prepare
/// repeated formats only. Singletons can be large embedding tables which the
/// device never multiplies. An explicit warmup still takes all formats.
fn gg_prepare_formats(ids: &mut Vec<u32>, automatic: bool) {
    ids.sort_unstable();
    if automatic {
        *ids = ids
            .chunk_by(|a, b| a == b)
            .filter(|group| group.len() > 1)
            .map(|group| group[0])
            .collect();
        // The IQ2 modules each cost roughly twice as much to build on
        // GB10 as a K-quant. Start them before the shorter jobs.
        use crate::ggml::GgmlType::{IQ2_S, IQ2_XS, IQ2_XXS};
        ids.sort_by_key(|&id| !matches!(crate::ggml::GgmlType::from_id(id), Some(IQ2_S | IQ2_XS | IQ2_XXS)));
    } else {
        ids.dedup();
    }
}

/// At most one load runs compilers in parallel. Other callers can
/// still acquire the modules they need individually.
static WARMUP: Mutex<()> = Mutex::new(());

/// Keep at least one GiB of host memory headroom per compiler. Increase
/// the cap only when eight independent jobs still leave half the CPU
/// threads and memory headroom for the rest of the process.
fn gg_compile_workers(requested: usize, cpus: usize, threads: usize, headroom: Option<u64>) -> usize {
    let room = (headroom.unwrap_or_default() >> 30) as usize;
    let slots = cpus / threads.max(1);
    let cap = if slots >= 16 && room >= 16 { 8 } else { 4 };
    requested.min(cap).min(slots).min(room)
}

/// The i-quant grids and value tables, as device arrays.
pub(crate) fn ggml_tables_src() -> String {
    use crate::ggml::tables::*;
    use std::fmt::Write;
    let mut s = String::new();
    let mut arr = |ty: &str, name: &str, vals: Vec<String>| {
        let _ = write!(s, "__device__ const {ty} {name}[{}] = {{", vals.len());
        s.push_str(&vals.join(","));
        s.push_str("};\n");
    };
    arr("float", "kvalues_iq4nl", KVALUES_IQ4NL.iter().map(|v| format!("{v}.f")).collect());
    // The same as bytes, four to a word (`gq_iq4` in `cuda_gemmq.cu`).
    arr(
        "unsigned int",
        "kvalues_iq4nl_w",
        KVALUES_IQ4NL
            .chunks(4)
            .map(|c| format!("{:#x}u", u32::from_le_bytes([c[0] as u8, c[1] as u8, c[2] as u8, c[3] as u8])))
            .collect(),
    );
    arr("float", "kvalues_mxfp4", KVALUES_MXFP4.iter().map(|v| format!("{v}.f")).collect());
    // The same as bytes, four to a word (`MQ<K_NVFP4>`).
    arr(
        "unsigned int",
        "kvalues_mxfp4_w",
        KVALUES_MXFP4
            .chunks(4)
            .map(|c| format!("{:#x}u", u32::from_le_bytes([c[0] as u8, c[1] as u8, c[2] as u8, c[3] as u8])))
            .collect(),
    );
    for (name, t) in [
        ("iq2xxs_grid", &IQ2XXS_GRID[..]),
        ("iq2xs_grid", &IQ2XS_GRID[..]),
        ("iq2s_grid", &IQ2S_GRID[..]),
        ("iq1s_grid", &IQ1S_GRID[..]),
    ] {
        arr("unsigned long long", name, t.iter().map(|v| format!("{v:#x}ull")).collect());
    }
    for (name, t) in [("iq3xxs_grid", &IQ3XXS_GRID[..]), ("iq3s_grid", &IQ3S_GRID[..])] {
        arr("unsigned int", name, t.iter().map(|v| format!("{v:#x}u")).collect());
    }
    s
}

/// Reads a byte of every page of `[ptr, ptr + bytes)` on the thread pool, so that each is in
/// this process's page table. On a unified-memory device the driver copies host memory that is
/// not (the pages of a mapped file nothing has read yet) at 0.3 GB/s, and at 17 GB/s once it is
/// (measured on a DGX Spark, driver 580.173: docs/platforms.md).
fn touch_pages(ptr: *const u8, bytes: usize) {
    const PIECE: usize = 8 << 20;
    let base = ptr as usize;
    crate::pool::run(bytes.div_ceil(PIECE), &|i| {
        let (a, b) = (base + i * PIECE, base + ((i + 1) * PIECE).min(bytes));
        let mut sum = 0u8;
        for p in (a..b).step_by(4096) {
            // SAFETY: inside the caller's buffer.
            sum = sum.wrapping_add(unsafe { std::ptr::read_volatile(p as *const u8) });
        }
        std::hint::black_box(sum);
    });
}

/// [`touch_pages`] before an upload by an engine with driver bindings of its own (MiniMax-H3's
/// blocks, copied from the mapped checkpoint): on a unified-memory device only.
pub(crate) fn touch_before_upload(src: &[u8]) {
    if integrated() && src.len() >= (1 << 20) {
        touch_pages(src.as_ptr(), src.len());
    }
}

/// [`touch_before_upload`] for many buffers in one pass of the thread pool (every weight of the
/// Inkling-2 engine, whose experts are a few megabytes each).
pub(crate) fn touch_all_before_upload(srcs: &[&[u8]]) {
    if !integrated() {
        return;
    }
    const PIECE: usize = 4 << 20;
    let pieces: Vec<(usize, usize)> = srcs
        .iter()
        .flat_map(|s| {
            let (base, n) = (s.as_ptr() as usize, s.len());
            (0..n.div_ceil(PIECE)).map(move |i| (base + i * PIECE, base + ((i + 1) * PIECE).min(n)))
        })
        .collect();
    crate::pool::run(pieces.len(), &|i| {
        let (a, b) = pieces[i];
        let mut sum = 0u8;
        for p in (a..b).step_by(4096) {
            // SAFETY: inside one of the caller's buffers.
            sum = sum.wrapping_add(unsafe { std::ptr::read_volatile(p as *const u8) });
        }
        std::hint::black_box(sum);
    });
}

/// [`touch_pages`] for memory about to be written by the driver: a float of every page is
/// written back, so the page is this process's own (not the shared zero page of a fresh
/// allocation).
fn touch_pages_mut(dst: &mut [f32]) {
    const PIECE: usize = 1 << 20;
    let (base, n) = (dst.as_mut_ptr() as usize, dst.len());
    crate::huge_alloc::advise(base as *mut u8, 4 * n);
    crate::pool::run(n.div_ceil(PIECE), &|i| {
        for k in (i * PIECE..((i + 1) * PIECE).min(n)).step_by(1024) {
            let p = (base + 4 * k) as *mut f32;
            // SAFETY: inside `dst`, which this call holds exclusively; pieces are disjoint.
            unsafe { std::ptr::write_volatile(p, std::ptr::read_volatile(p)) };
        }
    });
    // An unaligned range may end on a page the loop did not visit.
    if let Some(last) = dst.last_mut() {
        // SAFETY: inside `dst` and the workers have returned.
        unsafe { std::ptr::write_volatile(last, std::ptr::read_volatile(last)) };
    }
}

/// The same as [`touch_pages_mut`] before a download by an engine with driver bindings of its own
/// (the Inkling-2 engine's hidden states and logits of a prompt, a session's caches going back to
/// the host), on a unified-memory device and for buffers of 1 MB and more: smaller ones are a
/// decode step's, whose memory the allocator hands back with its pages in place.
pub(crate) fn touch_before_download<T: Copy>(dst: &mut [T]) {
    let bytes = std::mem::size_of_val(dst);
    if !integrated() || bytes < (1 << 20) {
        return;
    }
    crate::huge_alloc::advise(dst.as_mut_ptr() as *mut u8, bytes);
    const PIECE: usize = 4 << 20;
    let base = dst.as_mut_ptr() as usize;
    crate::pool::run(bytes.div_ceil(PIECE), &|i| {
        for at in (i * PIECE..((i + 1) * PIECE).min(bytes)).step_by(4096) {
            let p = (base + at) as *mut u8;
            // SAFETY: inside `dst`, which this call holds exclusively; pieces are disjoint, and
            // a byte of a `Copy` value is written back as it was read.
            unsafe { std::ptr::write_volatile(p, std::ptr::read_volatile(p)) };
        }
    });
}

/// The page-locked buffers of [`CudaBackend::upload_many`]: while the copy engine sends one, the
/// thread pool fills the next from the (pageable, usually mapped) source.
struct UpStage {
    bufs: Vec<(*mut u8, *mut c_void)>,
    stream: *mut c_void,
    cu: std::sync::Arc<Cu>,
    ctx: *mut c_void,
}

impl Drop for UpStage {
    fn drop(&mut self) {
        // The last copy can still be in flight after an error.
        unsafe {
            if self.cu.cuCtxSetCurrent(self.ctx) != 0 {
                return;
            }
            self.cu.cuStreamSynchronize(self.stream);
            for &(p, event) in &self.bufs {
                self.cu.cuEventDestroy_v2(event);
                self.cu.cuMemFreeHost(p.cast());
            }
            self.cu.cuStreamDestroy_v2(self.stream);
        }
    }
}

/// Bytes of each [`UpStage`] buffer, and their number, on a discrete GPU.
const UP_BUF: usize = 32 << 20;
const UP_BUFS: usize = 4;

#[derive(Default)]
struct Staging {
    x: u64,
    x_cap: usize,
    y: u64,
    y_cap: usize,
    /// Fused-norm statistics and gamma/beta; attention operands (Q, K, transposed V, one head's
    /// scores, outputs). Each is (device pointer, capacity in bytes).
    stats: (u64, usize),
    gb: (u64, usize),
    aq: (u64, usize),
    ak: (u64, usize),
    av: (u64, usize),
    asc: (u64, usize),
    ao: (u64, usize),
    /// MoE: input, gather sources, gathered rows, gate/up outputs, activations, expert outputs,
    /// combination slots.
    mx: (u64, usize),
    msrc: (u64, usize),
    mxs: (u64, usize),
    mgu: (u64, usize),
    ma: (u64, usize),
    mo: (u64, usize),
    mslots: (u64, usize),
}

/// The routed experts of one MoE layer in device memory (`upload_moe`): per expert the gate/up
/// projection (fused `[2 mi, h]`, or the gate `[mi, h]` with `up` holding the up projections) and
/// the down projection, each projection's GEMM kernel (one format per projection).
struct MoeDev {
    gu: Vec<CudaWeight>,
    up: Option<Vec<CudaWeight>>,
    down: Vec<CudaWeight>,
    funcs: [*mut c_void; 3],
    act: crate::gpu::MoeAct,
    /// Transient copies (`upload_moe_transient`): freed with this state, with the context to
    /// make current for that. Resident ones live in the shared cache.
    owner: Option<(std::sync::Arc<Cu>, *mut c_void)>,
    /// Resident ones: this state's references to the shared cache (freed with the last one).
    _refs: Option<CacheRefs>,
}
unsafe impl Send for MoeDev {}
unsafe impl Sync for MoeDev {}

impl Drop for MoeDev {
    fn drop(&mut self) {
        let Some((cu, ctx)) = &self.owner else { return };
        unsafe {
            if cu.cuCtxSetCurrent(*ctx) != 0 {
                return;
            }
            for cw in self.gu.iter().chain(self.up.iter().flatten()).chain(&self.down) {
                for p in [cw.data, cw.scales, cw.offsets] {
                    if p != 0 {
                        mem_free(cu, p);
                    }
                }
            }
        }
    }
}

#[derive(Default)]
struct Stats {
    calls: AtomicU64,
    copy_in_ns: AtomicU64,
    gpu_ns: AtomicU64,
    copy_out_ns: AtomicU64,
    /// [`Backend::matvec_rows`]: its calls, the products of them, and their time.
    rows_calls: AtomicU64,
    rows_products: AtomicU64,
    rows_ns: AtomicU64,
}

type WKey = (usize, usize, u64);
/// The shared weights by key, with the number of references to each and, for one uploaded with
/// others in one allocation ([`CudaBackend::upload_new_keyed`]), that allocation (freed with the
/// last of them).
type WCache = std::sync::Arc<Mutex<std::collections::HashMap<WKey, (CudaWeight, usize, Option<std::sync::Arc<DevBlock>>)>>>;

/// A device allocation shared by several cached weights.
struct DevBlock {
    cu: std::sync::Arc<Cu>,
    ctx: *mut c_void,
    ptr: u64,
}
// SAFETY: as [`CacheRefs`].
unsafe impl Send for DevBlock {}
unsafe impl Sync for DevBlock {}

impl Drop for DevBlock {
    fn drop(&mut self) {
        if unsafe { self.cu.cuCtxSetCurrent(self.ctx) } == 0 {
            mem_free(&self.cu, self.ptr);
        }
    }
}

/// References to weights of the backend's shared cache: released on drop, each weight freed with
/// its last reference.
struct CacheRefs {
    cache: WCache,
    cu: std::sync::Arc<Cu>,
    ctx: *mut c_void,
    keys: Vec<WKey>,
}
// SAFETY: the context pointer is only made current; the cache is behind its lock.
unsafe impl Send for CacheRefs {}
unsafe impl Sync for CacheRefs {}

impl Drop for CacheRefs {
    fn drop(&mut self) {
        if self.keys.is_empty() {
            return;
        }
        let mut c = self.cache.lock().unwrap_or_else(|p| p.into_inner());
        let current = unsafe { self.cu.cuCtxSetCurrent(self.ctx) } == 0;
        for k in &self.keys {
            let Some(e) = c.get_mut(k) else { continue };
            e.1 -= 1;
            if e.1 == 0 {
                let (cw, _, block) = c.remove(k).unwrap();
                if current && block.is_none() {
                    for p in [cw.data, cw.scales, cw.offsets] {
                        if p != 0 {
                            mem_free(&self.cu, p);
                        }
                    }
                }
            }
        }
    }
}

/// The direct-read mappings and their total length. Keeping the sum
/// here avoids walking every previously seen expert at each lock.
#[derive(Default)]
struct LockedWeights {
    ranges: std::collections::HashMap<usize, usize>,
    bytes: u64,
}

pub struct CudaBackend {
    /// Shared with per-session decode state, which frees its buffers on drop.
    cu: std::sync::Arc<Cu>,
    /// The primary context; current per thread, so every entry point makes it current (`bind`).
    ctx: *mut c_void,
    /// Graph kernels are optional for models with their own device paths.
    /// A failed compile is cached so successive plan attempts fall back promptly.
    /// Slot zero holds common operations, the rest one head width and KV format each.
    decode_modules: [std::sync::OnceLock<Option<usize>>; 13],
    /// Multi-token Q4 products, symmetric and affine. The affine module
    /// also includes its int8 activation kernels.
    q4_sweeps: [std::sync::OnceLock<Option<usize>>; 2],
    /// GB10 native BF16 projections. Loaded only by multi-token plans.
    bf_sweep: std::sync::OnceLock<Option<usize>>,
    /// Native Q8 products have their own module to avoid compiling them
    /// for models that use only BF16.
    q8_sweep: std::sync::OnceLock<Option<usize>>,
    /// Some(true) compresses each eligible upload. Auto only acts when
    /// a model can avoid a split, before its plans are built.
    dfloat11: Option<bool>,
    dfloat11_kernel: std::sync::OnceLock<Option<usize>>,
    /// Device where the graph will run, captured before another backend can initialize.
    integrated: bool,
    /// This GPU walks the host's page tables and may read or write caller
    /// buffers directly. Capture it before another backend can initialize.
    /// `OXINFER_CUDA_HOST_ROWS=0` always stages these rows.
    host_rows: bool,
    /// Expert weights by host address and length: uploaded once, shared by the prefill MoE path
    /// and decode plans, freed with the last [`CacheRefs`] holding them (the model's unload).
    wcache: WCache,
    /// One initialization per format, even when several model loads reach the same weight
    /// format together. Independent formats can compile in parallel. The loaded modules live
    /// as long as the backend. A failed compile or load caches None.
    gg: GgCache,
    /// Immutable UNet / ViT / CLIP kernels, shared by all models and their adapter variants.
    unet: std::sync::OnceLock<Option<flux::unet::Funcs>>,
    /// Row-only modules for native matrices. Each has its own source and cache file.
    packed_rows: std::sync::OnceLock<Option<RowKernels>>,
    bf16_rows: std::sync::OnceLock<Option<RowKernels>>,
    quant_rows: [std::sync::OnceLock<Option<RowKernels>>; 2],
    /// The memory [`Backend::matvec_packed`] and [`Backend::matvec_inplace`] read in place,
    /// by address with its length: its pages are locked ([`CudaBackend::pin_ranges`]).
    packed_seen: Mutex<LockedWeights>,
    /// Set when a lock of such a matrix's pages was refused: no more of them are taken until
    /// locked memory is given back ([`Backend::unlock_inplace`]).
    packed_off: std::sync::atomic::AtomicBool,
    /// Why (the line of the refusal): every request whose matrices stay on the host for it
    /// is told ([`CudaBackend::lock_declined`]).
    packed_why: Mutex<String>,
    /// [`INDEX_SRC`]'s kernel, compiled at its first use (0: it did not compile, or gave
    /// other bits than the host once: [`Backend::index_scores`] declines from then on).
    index: std::sync::OnceLock<usize>,
    /// Exact router for unified-memory prompt passes.
    router: std::sync::OnceLock<(usize, usize)>,
    router_off: std::sync::atomic::AtomicBool,
    sparse: sparse::Sparse,
    gdp: gdp::Gdp,
    gdn: gdn::Gdn,
    /// The greedy chains' kernels (`cuda_chain.cu`), compiled at their first use (None: they
    /// did not compile).
    chain: std::sync::OnceLock<Option<[usize; 15]>>,
    index_off: std::sync::atomic::AtomicBool,
    /// bf16, q8, q4
    funcs: [*mut c_void; 3],
    /// Corresponding GB10 kernels over 128 tokens with 64 and 128 outputs.
    wide: [std::sync::OnceLock<Option<[usize; 2]>>; 3],
    /// GEMM over affine Q4 weights.
    func_q4a: *mut c_void,
    /// Implicit-GEMM convolutions, same order.
    conv_funcs: [*mut c_void; 3],
    /// gemm_f32, group_stats, row_stats, softmax_rows, softmax_rows_bias.
    aux_funcs: [*mut c_void; 5],
    /// moe_gather, moe_act, moe_combine.
    moe_funcs: [*mut c_void; 3],
    staging: Mutex<Staging>,
    /// Page-locked buffers bulk uploads go through ([`CudaBackend::upload_many`]), made on first use.
    up_stage: Mutex<Option<UpStage>>,
    stats: Stats,
    name: String,
    /// Compute capability (major, minor).
    sm: (c_int, c_int),
    /// The device as the driver names it, and the driver's CUDA version (`oxinfer doctor`).
    device_name: String,
    driver: c_int,
}
unsafe impl Send for CudaBackend {}
unsafe impl Sync for CudaBackend {}

impl CudaBackend {
    /// Makes the context current on the calling thread (a host may load on one thread and generate
    /// on another). Cheap: a thread-local store in the driver.
    fn bind(&self) -> bool {
        unsafe { self.cu.cuCtxSetCurrent(self.ctx) == 0 }
    }

    /// GB10 requires both compute capability 12.1 and integrated memory.
    pub(crate) fn is_gb10(&self) -> bool {
        self.sm == (12, 1) && self.integrated
    }

    fn check(&self, rc: c_int, what: &str) -> Result<()> {
        check(&self.cu, rc, what)
    }

    pub fn new(ordinal: usize) -> Result<Self> {
        Self::new_for_reply(ordinal, None)
    }

    pub(crate) fn new_for_reply(ordinal: usize, limit: Option<usize>) -> Result<Self> {
        let cu = {
            use dlsym::Bindings;
            // SAFETY: libcuda's initialisers have no preconditions.
            unsafe { Cu::open_first(crate::platform::gpu::cuda::CANDIDATES.iter().copied()) }.map_err(|e| anyhow!("libcuda: {e}"))?
        };
        check(&cu, unsafe { cu.cuInit(0) }, "cuInit")?;
        let mut dev: c_int = 0;
        check(&cu, unsafe { cu.cuDeviceGet(&mut dev, ordinal as c_int) }, "cuDeviceGet")?;
        let (mut major, mut minor) = (0, 0);
        unsafe {
            cu.cuDeviceGetAttribute(&mut major, 75, dev); // COMPUTE_CAPABILITY_MAJOR
            cu.cuDeviceGetAttribute(&mut minor, 76, dev);
        }
        let mut sms = 0;
        // CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT
        unsafe { cu.cuDeviceGetAttribute(&mut sms, 16, dev) };
        SMS.store(sms.max(1) as u32, Ordering::Relaxed);
        let mut integrated = 0;
        // CU_DEVICE_ATTRIBUTE_INTEGRATED
        if unsafe { cu.cuDeviceGetAttribute(&mut integrated, 18, dev) } == 0 {
            INTEGRATED.store(integrated != 0, Ordering::Relaxed);
        }
        let mut host_pages = 0;
        // CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES
        if unsafe { cu.cuDeviceGetAttribute(&mut host_pages, 100, dev) } == 0 {
            HOST_PAGES.store(host_pages != 0, Ordering::Relaxed);
        }
        let mut ctx: *mut c_void = std::ptr::null_mut();
        check(
            &cu,
            unsafe { cu.cuDevicePrimaryCtxRetain(&mut ctx, dev) },
            "cuDevicePrimaryCtxRetain",
        )?;
        check(&cu, unsafe { cu.cuCtxSetCurrent(ctx) }, "cuCtxSetCurrent")?;

        // Start with dense products, convolutions and their helpers. Models
        // such as Mistral 5 use these without building any decode graph.
        let module = cached_module_current(
            &cu,
            (major, minor),
            &format!("{CUDA_COMMON}{KERNEL_SRC}"),
            "dense-fast-{sm}",
            "oxinfer.cu",
            true,
        )?;
        let mut funcs = [std::ptr::null_mut(); 3];
        for (i, fname) in [c"gemm_bf", c"gemm_q8", c"gemm_q4"].iter().enumerate() {
            check(
                &cu,
                unsafe { cu.cuModuleGetFunction(&mut funcs[i], module, fname.as_ptr()) },
                "cuModuleGetFunction",
            )?;
        }
        let mut func_q4a = std::ptr::null_mut();
        check(
            &cu,
            unsafe { cu.cuModuleGetFunction(&mut func_q4a, module, c"gemm_q4a".as_ptr()) },
            "cuModuleGetFunction",
        )?;
        let mut aux_funcs = [std::ptr::null_mut(); 5];
        for (i, fname) in [c"gemm_f32", c"group_stats", c"row_stats", c"softmax_rows", c"softmax_rows_bias"]
            .iter()
            .enumerate()
        {
            check(
                &cu,
                unsafe { cu.cuModuleGetFunction(&mut aux_funcs[i], module, fname.as_ptr()) },
                "cuModuleGetFunction",
            )?;
        }
        let mut moe_funcs = [std::ptr::null_mut(); 3];
        for (i, fname) in [c"moe_gather", c"moe_act", c"moe_combine"].iter().enumerate() {
            check(
                &cu,
                unsafe { cu.cuModuleGetFunction(&mut moe_funcs[i], module, fname.as_ptr()) },
                "cuModuleGetFunction",
            )?;
        }
        let mut conv_funcs = [std::ptr::null_mut(); 3];
        for (i, fname) in [c"conv_bf", c"conv_q8", c"conv_q4"].iter().enumerate() {
            check(
                &cu,
                unsafe { cu.cuModuleGetFunction(&mut conv_funcs[i], module, fname.as_ptr()) },
                "cuModuleGetFunction",
            )?;
        }
        let mut name_buf = [0 as c_char; 128];
        // SAFETY: the driver writes at most the length given, NUL-terminated.
        let device_name = if unsafe { cu.cuDeviceGetName(name_buf.as_mut_ptr(), name_buf.len() as c_int - 1, dev) } == Some(0) {
            // SAFETY: NUL-terminated by the driver, and the buffer's last byte is 0.
            unsafe { std::ffi::CStr::from_ptr(name_buf.as_ptr()) }
                .to_string_lossy()
                .into_owned()
        } else {
            String::new()
        };
        let mut driver: c_int = 0;
        // SAFETY: one int written.
        let _ = unsafe { cu.cuDriverGetVersion(&mut driver) };
        let cu = std::sync::Arc::new(cu);
        if integrated == 0 {
            let _ = PINNED_CU.set((cu.clone(), ctx as usize));
            crate::quant::set_pinned_alloc(crate::quant::PinnedAlloc {
                alloc: pinned_alloc,
                free: pinned_free,
            });
            let _ = crate::quant::PINNED_SETTLE.set(decode::settle_host_at);
        }
        Ok(Self {
            cu,
            ctx,
            decode_modules: Default::default(),
            q4_sweeps: Default::default(),
            bf_sweep: Default::default(),
            q8_sweep: Default::default(),
            dfloat11: dfloat11::setting(std::env::var("OXINFER_CUDA_DFLOAT11").ok().as_deref(), limit),
            dfloat11_kernel: Default::default(),
            integrated: integrated != 0,
            host_rows: integrated != 0 && host_pages != 0 && std::env::var("OXINFER_CUDA_HOST_ROWS").map_or(true, |v| v != "0"),
            wcache: Default::default(),
            gg: gg_cache(),
            unet: Default::default(),
            packed_rows: Default::default(),
            bf16_rows: Default::default(),
            quant_rows: Default::default(),
            packed_seen: Mutex::new(LockedWeights::default()),
            packed_off: std::sync::atomic::AtomicBool::new(false),
            packed_why: Mutex::new(String::new()),
            index: std::sync::OnceLock::new(),
            router: std::sync::OnceLock::new(),
            router_off: std::sync::atomic::AtomicBool::new(false),
            sparse: Default::default(),
            gdn: Default::default(),
            gdp: Default::default(),
            chain: std::sync::OnceLock::new(),
            index_off: std::sync::atomic::AtomicBool::new(false),
            funcs,
            wide: Default::default(),
            func_q4a,
            conv_funcs,
            aux_funcs,
            moe_funcs,
            staging: Mutex::new(Staging::default()),
            up_stage: Mutex::new(None),
            stats: Stats::default(),
            name: format!("cuda (sm_{major}{minor})"),
            sm: (major, minor),
            device_name,
            driver,
        })
    }

    /// Device storage for a weight, keeping a reserve for activations.
    fn alloc_weight(&self, bytes: usize) -> Option<u64> {
        let (mut free, mut total) = (0usize, 0usize);
        unsafe { self.cu.cuMemGetInfo_v2(&mut free, &mut total) };
        let room = usable_free(free, total);
        let short = (bytes + VRAM_RESERVE).saturating_sub(room) as u64;
        card_taken();
        if plan_room_denied() || short > 0 {
            card_spike_end();
            crate::gpu::decode::alloc_failed_short(room >> 20, short);
            return None;
        }
        let mut d = 0u64;
        if unsafe { self.cu.cuMemAlloc_v2(&mut d, bytes) } != 0 {
            crate::gpu::decode::alloc_failed_short(room >> 20, bytes as u64);
            return None;
        }
        card_alloc(d, bytes);
        Some(d)
    }

    /// Device copy of `bytes`, or None when VRAM is short.
    fn upload_bytes(&self, ptr: *const u8, bytes: usize) -> Option<u64> {
        let d = self.alloc_weight(bytes)?;
        if integrated() && bytes >= (1 << 20) {
            touch_pages(ptr, bytes);
        }
        if unsafe { self.cu.cuMemcpyHtoD_v2(d, ptr as *const c_void, bytes) } != 0 {
            mem_free(&self.cu, d);
            return None;
        }
        Some(d)
    }

    /// Makes a device buffer at least `need` bytes long.
    fn grow(&self, b: &mut (u64, usize), need: usize) -> bool {
        if b.1 >= need && b.0 != 0 {
            return true;
        }
        if b.0 != 0 {
            mem_free(&self.cu, b.0);
            *b = (0, 0);
        }
        let cap = need.max(256) * 2;
        if unsafe { self.cu.cuMemAlloc_v2(&mut b.0, cap) } != 0 {
            b.0 = 0;
            return false;
        }
        b.1 = cap;
        true
    }

    /// Run host checks alongside launches on this thread's current CUDA
    /// context. Keep every buffer the GPU may access outside `work`. Even
    /// on a launch failure or unwind, wait before those borrows can end.
    fn with_device_work<T>(&self, work: impl FnOnce() -> Option<T>) -> Option<T> {
        let mut complete = false;
        let result = {
            struct Wait<'a>(&'a CudaBackend, &'a mut bool);
            impl Drop for Wait<'_> {
                fn drop(&mut self) {
                    // SAFETY: this thread remains bound to the context and all
                    // slices are kept alive outside the guard's scope.
                    *self.1 = unsafe { self.0.cu.cuCtxSynchronize() == 0 };
                }
            }
            let _wait = Wait(self, &mut complete);
            work()?
        };
        complete.then_some(result)
    }

    /// Launches `f` on the default stream; `params` point at each kernel argument.
    fn launch(&self, f: *mut c_void, grid: (u32, u32), block: u32, params: &mut [*mut c_void]) -> bool {
        self.launch3(f, (grid.0, grid.1, 1), block, params)
    }

    /// [`Self::launch`] with a three-dimensional grid.
    fn launch3(&self, f: *mut c_void, grid: (u32, u32, u32), block: u32, params: &mut [*mut c_void]) -> bool {
        self.launch_shm(f, (grid.0, grid.1, grid.2), block, 0, params)
    }

    /// Starts recording this thread's launches into a CUDA graph, in order (false without the
    /// driver's graph API).
    pub(crate) fn graph_begin(&self) -> bool {
        let mut g = std::ptr::null_mut();
        if GRAPH_REC.get().is_some() || unsafe { self.cu.cuGraphCreate(&mut g, 0) } != Some(0) {
            return false;
        }
        GRAPH_REC.set(Some((g, std::ptr::null_mut())));
        true
    }

    /// Whether the driver adds programmatic edges to graphs (`cuGraphAddDependencies_v2`, CUDA
    /// 12.3 on): asked once, with no edge, of graph `g`.
    fn pdl_edges(&self, g: *mut c_void) -> bool {
        static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        // SAFETY: no edges given.
        *OK.get_or_init(|| {
            unsafe {
                self.cu
                    .cuGraphAddDependencies_v2(g, std::ptr::null(), std::ptr::null(), std::ptr::null(), 0)
            }
            .is_some()
        })
    }

    /// Ends the recording: the graph instantiated (None when nothing was recorded or it failed).
    pub(crate) fn graph_end(&self) -> Option<*mut c_void> {
        let (g, last) = GRAPH_REC.take()?;
        let mut exec = std::ptr::null_mut();
        let ok = !last.is_null() && unsafe { self.cu.cuGraphInstantiateWithFlags(&mut exec, g, 0) } == Some(0);
        unsafe { self.cu.cuGraphDestroy(g) };
        ok.then_some(exec)
    }

    /// Runs an instantiated graph on the default stream.
    pub(crate) fn graph_launch(&self, exec: *mut c_void) -> bool {
        (unsafe { self.cu.cuGraphLaunch(exec, std::ptr::null_mut()) }) == Some(0)
    }

    /// While recording: a copy of `bytes` from the device at `src` into page-locked host memory
    /// at `dst`, after the last node recorded, on a branch of its own (the nodes recorded after
    /// it do not wait for it; the graph's end does). False when not recording or without the
    /// driver's copy nodes.
    pub(crate) fn graph_dtoh(&self, dst: *mut c_void, src: u64, bytes: usize) -> bool {
        let Some((g, last)) = GRAPH_REC.get() else { return false };
        let p = Memcpy3d::dtoh(dst, src, bytes);
        let mut node = std::ptr::null_mut();
        let n = (!last.is_null()) as usize;
        // SAFETY: a graph of this thread being recorded; `p` describes one row of `bytes`.
        (unsafe { self.cu.cuGraphAddMemcpyNode(&mut node, g, &last, n, &p, self.ctx) }) == Some(0)
    }

    pub(crate) fn graph_free(&self, exec: *mut c_void) {
        unsafe { self.cu.cuGraphExecDestroy(exec) };
    }

    /// [`Self::launch3`] with `shmem` bytes of dynamic shared memory.
    fn launch_shm(&self, f: *mut c_void, grid: (u32, u32, u32), block: u32, shmem: u32, params: &mut [*mut c_void]) -> bool {
        LAUNCHES.set(LAUNCHES.get() + 1);
        if let Some((g, last)) = GRAPH_REC.get() {
            // Recording: a node after the last one (its argument values copied now).
            let p = KernelNodeParams::new(f, grid, block, shmem, params.as_mut_ptr());
            let mut node = std::ptr::null_mut();
            let n = (!last.is_null()) as usize;
            // A kernel that waits for the grids before it: after the last node by a programmatic
            // edge (from its programmatic port), so it launches when that one lets it.
            if n == 1 && self.sm.0 >= 9 && pdl_on() && pdl_func(f) && self.pdl_edges(g) {
                // CU_GRAPH_KERNEL_NODE_PORT_PROGRAMMATIC, to port 0, CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC
                let edge: [u8; 8] = [1, 0, 1, 0, 0, 0, 0, 0];
                let ok = unsafe { self.cu.cuGraphAddKernelNode_v2(&mut node, g, std::ptr::null(), 0, &p) } == Some(0)
                    && unsafe { self.cu.cuGraphAddDependencies_v2(g, &last, &node, &edge, 1) } == Some(0);
                if ok {
                    GRAPH_REC.set(Some((g, node)));
                }
                return ok;
            }
            let ok = unsafe { self.cu.cuGraphAddKernelNode_v2(&mut node, g, &last, n, &p) } == Some(0);
            if ok {
                GRAPH_REC.set(Some((g, node)));
            }
            return ok;
        }
        let rc = unsafe {
            self.cu.cuLaunchKernel(
                f,
                grid.0,
                grid.1,
                grid.2,
                block,
                1,
                1,
                shmem,
                std::ptr::null_mut(),
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        if rc != 0 {
            let _ = self.check(rc, "cuLaunchKernel").map_err(|e| eprintln!("[cuda: {e}]"));
        }
        rc == 0
    }

    /// Copies device memory into `dst`. On a unified-memory device the pages of `dst` are
    /// written first: the driver fills pages that are not in the page table yet (a buffer just
    /// allocated, as the callers' outputs are) many times slower ([`touch_pages`]). That first
    /// write was most of a copy: a fault per 4 kB page of the allocator's new mapping, 2.4 GB/s
    /// over the pool's threads on a DGX Spark (3.0 GB of a 463-token DeepSeek V4.1 prompt's
    /// results: 1.29 to 1.33 s written first, 0.19 s copied). The buffers ask for huge pages
    /// ([`crate::huge_alloc::advise`]): 0.14 s, and 0.70 s for the 20 GB of a 2,496-token prompt.
    fn dtoh(&self, dst: &mut [f32], src: u64) -> bool {
        if integrated() && dst.len() >= (1 << 16) {
            touch_pages_mut(dst);
        }
        unsafe { self.cu.cuMemcpyDtoH_v2(dst.as_mut_ptr() as *mut c_void, src, dst.len() * 4) == 0 }
    }

    fn htod<T>(&self, dst: u64, src: &[T]) -> bool {
        let rc = unsafe {
            self.cu
                .cuMemcpyHtoD_v2(dst, src.as_ptr() as *const c_void, std::mem::size_of_val(src))
        };
        if rc != 0 {
            // Not a full device (an allocation fails first): a kernel's fault stays with the
            // context, and every plan step from then on is declined and runs on the CPU.
            crate::gpu::warn(format!(
                "cuda: a copy to the device failed with error {rc}; the steps that need it run on the CPU"
            ));
            if std::env::var_os("OXINFER_GPU_PLAN_DEBUG").is_some() {
                eprintln!(
                    "[cuda: copy of {} bytes to the device failed: error {rc}]",
                    std::mem::size_of_val(src)
                );
            }
        }
        rc == 0
    }

    /// The kernels for ggml format `kind`, compiled on first use.
    fn gg_kernels(&self, kind: crate::ggml::GgmlType) -> Option<GgKernels> {
        *self
            .gg
            .get(&kind.id())?
            .get_or_init(|| self.gg_compile(kind, mv_rows(kind, integrated())))
    }

    /// [`Self::gg_kernels`] with the matvec compiled for `rows` rows per warp (`MV_ROWS`; 0: the
    /// kernel with a warp per row and four values per lane).
    fn gg_compile(&self, kind: crate::ggml::GgmlType, rows: u32) -> Option<GgKernels> {
        let q8 = {
            use crate::ggml::GgmlType::*;
            matches!(kind, Q4_K | Q6_K | Q8_0) || (matches!(kind, Q5_K | IQ4_XS) && mvq_more()) || mvq_rest(kind) || mvq_nvfp4(kind)
        };
        let defs = if mv_stage(kind, integrated()) { "#define MV_STAGE 1\n" } else { "" };
        let mut k = self.gg_compile_id(kind.id(), &kind.to_string(), rows, q8, defs)?;
        k.mvft_on = mvft_kind(kind, integrated());
        if matches!(kind, crate::ggml::GgmlType::Q5_K | crate::ggml::GgmlType::IQ4_XS) && !mvqt_more() {
            // Their multi-token steps keep the GEMM ([`mvqt_more`]).
            (k.mvqt, k.mvqpt, k.mvq3t) = (std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut());
        }
        Some(k)
    }

    /// A Q8 or Q4 matrix (`--quant`, not affine Q4) as the ggml kernels take it, for the fast
    /// prefill plans and the prompt's LM head, as bf16 matrices go through ggml's BF16: Q8 as
    /// `K_OQ8` (int8 values, an f32 scale per block of 32), Q4 as `K_OQ4` over the checkpoint's
    /// f16 block scales (`SCALES_F16`). The kernels are compiled on first use; the matvec is the
    /// one with a warp per row (a prefill plan takes it for steps of a few tokens only).
    fn quant_wg(&self, w: &WeightRef, cw: &CudaWeight, n_in: usize) -> Option<(GgKernels, Wg)> {
        match w {
            WeightRef::Q4(m) if m.offsets.is_some() => None,
            _ => self.quant_wg_codes(w, cw, n_in),
        }
    }

    /// An affine Q4 matrix (the offset per group of the INT4 releases) for the fast prefill
    /// plans: [`Self::quant_wg`] of its codes and scales, `(q - 8) d` (`K_OQ4`), and its offsets
    /// (device address, groups a row, values a group) for the GEMM's other part, which the plan
    /// adds (`dq4a_sums`, `dq4a_fix` in `cuda_decode.cu`). None for other matrices and above 256
    /// groups a row.
    fn quant_wg_affine(&self, w: &WeightRef, cw: &CudaWeight, n_in: usize) -> Option<(GgKernels, Wg, (u64, u32, u32))> {
        match w {
            WeightRef::Q4(m) if m.offsets.is_some() && cw.offsets != 0 && (1..=256).contains(&cw.gpr) => {
                let (k, wg) = self.quant_wg_codes(w, cw, n_in)?;
                Some((k, wg, (cw.offsets, cw.gpr, 32 * cw.gk)))
            }
            _ => None,
        }
    }

    /// [`Self::quant_wg`] of any Q8 or Q4 matrix's codes and block scales (an affine one's
    /// offsets left out).
    fn quant_wg_codes(&self, w: &WeightRef, cw: &CudaWeight, n_in: usize) -> Option<(GgKernels, Wg)> {
        let (i, wg) = Self::quant_layout(w, cw, n_in)?;
        let (id, name, defs) = Self::QUANT_FORMATS[i];
        Some((self.native_gg_kernels(id, name, defs)?, wg))
    }

    const QUANT_FORMATS: [(u32, &str, &str); 2] = [(200, "Q8", ""), (201, "Q4", "#define SCALES_F16 1\n")];

    fn quant_layout(w: &WeightRef, cw: &CudaWeight, n_in: usize) -> Option<(usize, Wg)> {
        let (i, rb) = match w {
            WeightRef::Q8(_) => (0, n_in),
            WeightRef::Q4(_) => (1, n_in / 2),
            _ => return None,
        };
        Some((
            i,
            Wg {
                q: cw.data,
                s: cw.scales,
                rb: rb as u64,
                f: 1.0,
                sr: 1,
                sc: 32,
                ncb: (n_in / 32) as u32,
                ..Wg::default()
            },
        ))
    }

    /// Build the source and cache tag of a GGML format. The row
    /// products keep the flags and tables of the full module.
    fn gg_source(id: u32, rows: u32, defs: &str, rows_only: bool) -> (String, String) {
        let body = include_str!("inkling_cuda.cu");
        // Tests may take the kernels from a file (`ggml_bench`: no rebuild per kernel edit).
        #[cfg(test)]
        let body = &std::env::var("OXINFER_GGML_CU")
            .ok()
            .and_then(|p| std::fs::read_to_string(p).ok())
            .unwrap_or_else(|| body.to_string());
        let (def, tag) = match rows {
            0 => (String::new(), String::new()),
            n => (format!("#define MV_ROWS {n}\n"), format!("-r{n}")),
        };
        let gemmq = include_str!("cuda_gemmq.cu");
        #[cfg(test)]
        let gemmq = &std::env::var("OXINFER_GEMMQ_CU")
            .ok()
            .and_then(|p| std::fs::read_to_string(p).ok())
            .unwrap_or_else(|| gemmq.to_string());
        let (subset, gemmq): (&str, &str) = if rows_only { ("#define ROWS_ONLY 1\n", "") } else { ("", gemmq) };
        let src = format!(
            "#define GGML_ONLY 1\n#define HAS_{id} 1\n#define MVQT_ROWS {}\n#define MVQS_MMA {}\n#define MVQS_MMA_ROWS {}\n#define F4T_ROWS {}\n#define F4PT_ROWS {}\n{defs}{def}{subset}{}{body}\n{gemmq}",
            mvqt_rows(id),
            mvqst_mma(id),
            mvqs_mma_rows(),
            f4t_rows().0,
            f4t_rows().1,
            ggml_tables_src()
        );
        // (A variant of a kind by its definitions is a module of its own.)
        let tag = if defs.contains("PACKED_MXFP4") {
            format!("{tag}-packed")
        } else {
            tag
        };
        let suffix = if rows_only { "-rows" } else { "" };
        (src, format!("ggml-{{sm}}-{id}{tag}{suffix}"))
    }

    fn gg_module(&self, id: u32, rows: u32, defs: &str, rows_only: bool) -> Result<*mut c_void> {
        let (src, tag) = Self::gg_source(id, rows, defs, rows_only);
        self.cached_module(&src, &tag, "ggml.cu")
    }

    fn module_kernel(&self, module: *mut c_void, name: &str) -> Option<*mut c_void> {
        let c = CString::new(name).ok()?;
        let mut f = std::ptr::null_mut();
        (unsafe { self.cu.cuModuleGetFunction(&mut f, module, c.as_ptr()) } == 0).then_some(f)
    }

    /// [`Self::gg_compile`] for kernel id `id` (`K_*` in `inkling_cuda.cu`; `name` for
    /// messages), with `defs` defined before the source; `q8`: the format has int8 matvecs.
    fn gg_compile_id(&self, id: u32, name: &str, rows: u32, q8: bool, defs: &str) -> Option<GgKernels> {
        let threads = mv_threads(integrated());
        match self.gg_module(id, rows, defs, false) {
            Ok(module) => {
                // (`mvq_body` and `dq8_x` wait for the grids before them.)
                pdl_mark(
                    &self.cu,
                    module,
                    &[
                        format!("mvq_{id}"),
                        format!("mvqp_{id}"),
                        format!("mvqpq_{id}"),
                        format!("mvq3_{id}"),
                        "dq8_x".to_string(),
                    ],
                );
                let get = |name: String| self.module_kernel(module, &name);
                let sweeps =
                    q8 && crate::ggml::GgmlType::from_id(id).is_some_and(|kind| self.wide_ggml_rows(kind) || self.wide_glimmer_rows(kind));
                let wide = |kernel: &str| {
                    if sweeps {
                        get(format!("{kernel}_{id}")).unwrap_or(std::ptr::null_mut())
                    } else {
                        std::ptr::null_mut()
                    }
                };
                let mvqm_min = {
                    use crate::ggml::GgmlType::*;
                    match crate::ggml::GgmlType::from_id(id) {
                        Some(Q4_K) => 9,
                        Some(Q5_K | IQ4_XS) => 12,
                        Some(Q8_0) => 17,
                        _ => 0,
                    }
                };
                let wide_mma = |suffix: &str, t| {
                    if (1..=t).contains(&mvqm_min) {
                        [wide(&format!("mvqm{suffix}")), wide(&format!("mvq3m{suffix}"))]
                    } else {
                        [std::ptr::null_mut(); 2]
                    }
                };
                let gb10 = self.is_gb10();
                let q8_0 = id == crate::ggml::GgmlType::Q8_0 as u32;
                let gb10_planes = gb10 && mvqm_min > 0;
                let mma = if gb10_planes && mvqt_rows(id) == 1 {
                    mvqs_mma_min().min(MVQT + 1)
                } else {
                    mvqst_mma(id)
                };
                let plane_sweep = |kernel: &str| {
                    (gb10_planes && mma > 0)
                        .then(|| get(format!("{kernel}_{id}")))
                        .flatten()
                        .unwrap_or(std::ptr::null_mut())
                };
                let gb10_q8 = |kernel: &str| {
                    if gb10 && q8_0 {
                        self.module_kernel(module, kernel).unwrap_or(std::ptr::null_mut())
                    } else {
                        std::ptr::null_mut()
                    }
                };
                let gb10_expert = |supported, kernel: &str| {
                    if gb10 && supported {
                        self.module_kernel(module, kernel).unwrap_or(std::ptr::null_mut())
                    } else {
                        std::ptr::null_mut()
                    }
                };
                Some(GgKernels {
                    mv: get(format!("mv_{id}"))?,
                    gemmi: get(format!("gemmi_{id}"))?,
                    mv_block: threads / 32 * rows.max(1),
                    mv_threads: threads,
                    mvp: get(format!("mvp_{id}"))?,
                    mvp_block: threads / 32 * rows.max(1),
                    gemmh: get(format!("gemmh_{id}"))?,
                    gemmhm: get(format!("gemmhm_{id}"))?,
                    gemmhs: get(format!("gemmhs_{id}"))?,
                    gemmhk: get(format!("gemmhk_{id}"))?,
                    gemmhk_fix: get("gemmhk_fix".to_string())?,
                    gemmhk2: get(format!("gemmhk2_{id}")).filter(|&f| {
                        // CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
                        unsafe { self.cu.cuFuncSetAttribute(f, 8, GEMMHK2_SHMEM as c_int) == 0 }
                    })?,
                    gemmhk5: get(format!("gemmhk5_{id}")).filter(|&f| {
                        // CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
                        unsafe { self.cu.cuFuncSetAttribute(f, 8, GEMMHK5_SHMEM as c_int) == 0 }
                    })?,
                    gemmq: GEMMQ_TILES.map(|(sfx, bm, bn, _, ks, _)| {
                        get(format!("gemmq{sfx}_{id}"))
                            .filter(|&f| unsafe { self.cu.cuFuncSetAttribute(f, 8, gemmq_shmem(bm, bn, ks) as c_int) == 0 })
                            .unwrap_or(std::ptr::null_mut())
                    }),
                    k16: matches!(id, 11 | 14 | 17 | 22 | 29),
                    low_iq: matches!(id, 16 | 17 | 19 | 22 | 29),
                    gemmqp: GEMMQ_TILES.map(|(sfx, bm, bn, _, ks, _)| {
                        get(format!("gemmqp{sfx}_{id}"))
                            .filter(|&f| unsafe { self.cu.cuFuncSetAttribute(f, 8, gemmq_shmem(bm, bn, ks) as c_int) == 0 })
                            .unwrap_or(std::ptr::null_mut())
                    }),
                    mvq: q8.then(|| get(format!("mvq_{id}"))).flatten().unwrap_or(std::ptr::null_mut()),
                    mvqp: q8.then(|| get(format!("mvqp_{id}"))).flatten().unwrap_or(std::ptr::null_mut()),
                    mvqpq: q8.then(|| get(format!("mvqpq_{id}"))).flatten().unwrap_or(std::ptr::null_mut()),
                    mvq3: q8.then(|| get(format!("mvq3_{id}"))).flatten().unwrap_or(std::ptr::null_mut()),
                    mvft: get(format!("mvft_{id}")).unwrap_or(std::ptr::null_mut()),
                    mvj: get(format!("mvj_{id}")).unwrap_or(std::ptr::null_mut()),
                    mvjr: get(format!("mvjr_{id}")).unwrap_or(std::ptr::null_mut()),
                    mvft_on: false,
                    mvqt_rows: mvqt_rows(id),
                    mvqst_mma: mma,
                    mvqsm_gb10: gb10_planes,
                    mvqsm16: plane_sweep("mvqsm16"),
                    mvq3sm16: plane_sweep("mvq3sm16"),
                    mvqsm32: plane_sweep("mvqsm32"),
                    mvq3sm32: plane_sweep("mvq3sm32"),
                    mvqsm: (q8 && mma > 0)
                        .then(|| get(format!("mvqsm_{id}")))
                        .flatten()
                        .unwrap_or(std::ptr::null_mut()),
                    mvq3sm: (q8 && mma > 0)
                        .then(|| get(format!("mvq3sm_{id}")))
                        .flatten()
                        .unwrap_or(std::ptr::null_mut()),
                    mvpft: get(format!("mvpft_{id}")).unwrap_or(std::ptr::null_mut()),
                    mvqt: q8.then(|| get(format!("mvqt_{id}"))).flatten().unwrap_or(std::ptr::null_mut()),
                    mvqpt: q8.then(|| get(format!("mvqpt_{id}"))).flatten().unwrap_or(std::ptr::null_mut()),
                    mvq3t: q8.then(|| get(format!("mvq3t_{id}"))).flatten().unwrap_or(std::ptr::null_mut()),
                    mvqt16: wide("mvqt16"),
                    mvqpt16: wide("mvqpt16"),
                    mvq3t16: wide("mvq3t16"),
                    mvqm16: wide_mma("16", 16),
                    mvqm24: wide_mma("24", 24),
                    mvqm32: wide_mma("32", 32),
                    mvqm32_half: wide_mma("32h", 32),
                    mvqm_min,
                    dq8_x: get("dq8_x".to_string())?,
                    dq8_t: get("dq8_t".to_string()).unwrap_or(std::ptr::null_mut()),
                    dq8_p: get("dq8_p".to_string()).unwrap_or(std::ptr::null_mut()),
                    mvqs: q8.then(|| get(format!("mvqs_{id}"))).flatten().unwrap_or(std::ptr::null_mut()),
                    mvqps: q8.then(|| get(format!("mvqps_{id}"))).flatten().unwrap_or(std::ptr::null_mut()),
                    mvq3s: q8.then(|| get(format!("mvq3s_{id}"))).flatten().unwrap_or(std::ptr::null_mut()),
                    mvqst: q8.then(|| get(format!("mvqst_{id}"))).flatten().unwrap_or(std::ptr::null_mut()),
                    gemmq_hc: gb10_q8("gemmq_hc_8"),
                    mvqs_short: gb10_q8("mvqs_short_8"),
                    mvq3s2: gb10_q8("mvq3s2_8"),
                    mvq3s4: gb10_q8("mvq3s4_8"),
                    mvqpst: q8.then(|| get(format!("mvqpst_{id}"))).flatten().unwrap_or(std::ptr::null_mut()),
                    mvq3st: q8.then(|| get(format!("mvq3st_{id}"))).flatten().unwrap_or(std::ptr::null_mut()),
                    df4_x: get("df4_x".to_string()).unwrap_or(std::ptr::null_mut()),
                    mvf4: ["mvf4", "mvf4p", "mvf4t", "mvf4pt"].map(|f| get(format!("{f}_{id}")).unwrap_or(std::ptr::null_mut())),
                    mvxqp: mvxq_kind(id)
                        .then(|| get(format!("mvxqp_{id}")))
                        .flatten()
                        .unwrap_or(std::ptr::null_mut()),
                    mvxqpt: gb10_expert(mvxq_kind(id), &format!("mvxqpt_{id}")),
                    mvxsqpt: gb10_expert(mvxq_kind(id), &format!("mvxsqpt_{id}")),
                    mvxqt: gb10_expert(id == 12, "mvxqt"),
                    mvxsqt: gb10_expert(matches!(id, 12 | 14), "mvxsqt"),
                    mvxsqt8: gb10_expert(id == 13, "mvxsqt8"),
                    mvxsqp: mvxq_kind(id)
                        .then(|| get(format!("mvxsqp_{id}")))
                        .flatten()
                        .unwrap_or(std::ptr::null_mut()),
                    mvx: get(format!("mvx_{id}")).unwrap_or(std::ptr::null_mut()),
                    mvxs: get(format!("mvxs_{id}")).unwrap_or(std::ptr::null_mut()),
                    mvxg: get(format!("mvxg_{id}")).unwrap_or(std::ptr::null_mut()),
                    mvxq: mvxq_kind(id)
                        .then(|| get(format!("mvxq_{id}")))
                        .flatten()
                        .unwrap_or(std::ptr::null_mut()),
                    mvxsq: mvxq_kind(id)
                        .then(|| get(format!("mvxsq_{id}")))
                        .flatten()
                        .unwrap_or(std::ptr::null_mut()),
                    #[cfg(test)]
                    mq_dump: get(format!("mq_dump_{id}")).unwrap_or(std::ptr::null_mut()),
                    gemmhx: get(format!("gemmhx_{id}")).unwrap_or(std::ptr::null_mut()),
                    gemmhxa: get(format!("gemmhxa_{id}")).unwrap_or(std::ptr::null_mut()),
                    gemmhx2: get(format!("gemmhx2_{id}")).unwrap_or(std::ptr::null_mut()),
                    gemmhxa2: get(format!("gemmhxa2_{id}")).unwrap_or(std::ptr::null_mut()),
                    gemmix: get(format!("gemmix_{id}")).unwrap_or(std::ptr::null_mut()),
                    gemmqx: get(format!("gemmqx_{id}"))
                        .filter(|&f| {
                            // CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
                            unsafe { self.cu.cuFuncSetAttribute(f, 8, GEMMQX_SHMEM as c_int) == 0 }
                        })
                        .unwrap_or(std::ptr::null_mut()),
                    gemmqx4: gb10_expert(matches!(id, 12..=14), &format!("gemmqx4_{id}")),
                    gemmqxp4: gb10_expert(id == 12, "gemmqxp4_12"),
                })
            }
            Err(e) => {
                eprintln!("[cuda: no kernels for {name} weights ({e}): they stay on the CPU]");
                None
            }
        }
    }

    /// Device copy of one weight matrix (None when VRAM is short, or for a GGUF format without
    /// device kernels: the ternary and 1-bit ones; FP8 E4M3: [`Self::upload_fp8`]).
    fn upload_weight(&self, w: &WeightRef) -> Option<CudaWeight> {
        Some(match w {
            WeightRef::Gguf(m) if m.kind == crate::ggml::GgmlType::F8E4M3 => return self.upload_fp8(m),
            WeightRef::Gguf(m) => {
                // A tensor-wide scale is a factor on the outputs; block scales have no kernel here.
                let f = match &m.block_scales {
                    None => 1.0,
                    Some(bs) if !m.kind.is_float() && bs.rows >= m.n_out && bs.cols >= m.n_in => bs.s[0],
                    Some(_) => return None,
                };
                if !m.n_in.is_multiple_of(32) {
                    return None;
                }
                let k = self.gg_kernels(m.kind)?;
                let rb = m.row_bytes();
                CudaWeight {
                    data: self.upload_bytes(m.data.as_ptr(), m.n_out * rb)?,
                    scales: 0,
                    offsets: 0,
                    gpr: 0,
                    gk: 0,
                    gg: Some((k, rb as u64, f)),
                }
            }
            WeightRef::Bf16(w) => CudaWeight {
                data: self.upload_bytes(w.as_ptr() as *const u8, w.len() * 2)?,
                scales: 0,
                offsets: 0,
                gpr: 0,
                gk: 0,
                gg: None,
            },
            WeightRef::Q8(m) => {
                let data = self.upload_bytes(m.q.as_ptr() as *const u8, m.q.len())?;
                let scales = match self.upload_bytes(m.scales.as_ptr() as *const u8, m.scales.len() * 4) {
                    Some(s) => s,
                    None => {
                        mem_free(&self.cu, data);
                        return None;
                    }
                };
                CudaWeight {
                    data,
                    scales,
                    offsets: 0,
                    gpr: 0,
                    gk: 0,
                    gg: None,
                }
            }
            WeightRef::Q4(m) => {
                let data = self.upload_bytes(m.q.as_ptr(), m.q.len())?;
                let scales = match self.upload_bytes(m.scales.as_ptr() as *const u8, m.scales.len() * 2) {
                    Some(s) => s,
                    None => {
                        mem_free(&self.cu, data);
                        return None;
                    }
                };
                let (mut offsets, mut gpr, mut gk) = (0, 0, 0);
                if let Some(o) = &m.offsets {
                    offsets = match self.upload_bytes(o.v.as_ptr() as *const u8, o.v.len() * 2) {
                        Some(p) => p,
                        None => {
                            mem_free(&self.cu, data);
                            mem_free(&self.cu, scales);
                            return None;
                        }
                    };
                    (gpr, gk) = ((m.n_in / o.group) as u32, (o.group / 32) as u32);
                }
                CudaWeight {
                    data,
                    scales,
                    offsets,
                    gpr,
                    gk,
                    gg: None,
                }
            }
        })
    }

    /// The kernels over FP8 E4M3 rows with f32 block scales (`K_F8` of `inkling_cuda.cu`, compiled
    /// on first use as [`Self::quant_wg`]'s; the matvec with a warp per row).
    fn fp8_kernels(&self) -> Option<GgKernels> {
        self.native_gg_kernels(202, "F8_E4M3", "")
    }

    /// A native format using the full ggml kernels.
    fn native_gg_kernels(&self, id: u32, name: &str, defs: &str) -> Option<GgKernels> {
        *self.gg.get(&id)?.get_or_init(|| {
            let mut k = self.gg_compile_id(id, name, 0, false, defs)?;
            k.mvft_on = mvft_kind(crate::ggml::GgmlType::F32, integrated());
            Some(k)
        })
    }

    /// Device copy of an FP8 E4M3 matrix: the bytes as stored and its block scales (f32;
    /// MXFP8's E8M0 bytes expanded), `gpr` / `gk` holding the scale blocks' rows and columns
    /// ([`Wg::of`]). One scale for the whole matrix (ComfyUI's "scaled" FP8, or blocks that all
    /// hold the same value) becomes the factor on the outputs over a unit block scale, so the
    /// GEMMs read the E4M3 values exactly (as halves) rather than their products with the scale
    /// rounded to half.
    fn upload_fp8(&self, m: &crate::ggml::GgufMatrix) -> Option<CudaWeight> {
        let (sc, f, gpr, gk) = fp8_layout(m)?;
        let k = self.fp8_kernels()?;
        let host: &[f32] = match &sc {
            Fp8Scales::One => &[1.0],
            Fp8Scales::Stored(s) => s,
            Fp8Scales::Expanded(v) => v,
        };
        let data = self.upload_bytes(m.data.as_ptr(), m.n_out * m.n_in)?;
        let Some(s) = self.upload_bytes(host.as_ptr() as *const u8, host.len() * 4) else {
            mem_free(&self.cu, data);
            return None;
        };
        Some(CudaWeight {
            data,
            scales: s,
            offsets: 0,
            gpr,
            gk,
            gg: Some((k, m.n_in as u64, f)),
        })
    }

    /// [`Self::upload_fp8`]'s matrix over the host's memory where the kernels can read it there
    /// ([`Self::host_weight`]): the E4M3 bytes in place (16-byte aligned), the f32 block scales
    /// in place (16-byte aligned), a single scale as the factor over [`FP8_ONE`]. With `copy`,
    /// scales that cannot be read in place (MXFP8's E8M0 bytes, expanded; misaligned ones) are
    /// copied to the device, their allocation the second value (for [`Self::view_weight`], whose
    /// box frees it); without, such a matrix is None. The same kernels over the same bytes and
    /// scales as the copy: the same results.
    fn host_fp8(&self, m: &crate::ggml::GgufMatrix, copy: bool) -> Option<(CudaWeight, u64)> {
        let at = |p: *const u8| -> Option<u64> { (p as usize).is_multiple_of(16).then_some(p as u64) };
        let (sc, f, gpr, gk) = fp8_layout(m)?;
        let data = at(m.data.as_ptr())?;
        let k = self.fp8_kernels()?;
        let in_place = match &sc {
            Fp8Scales::One => Some(FP8_ONE.0.as_ptr() as u64),
            Fp8Scales::Stored(s) => at(s.as_ptr() as *const u8),
            Fp8Scales::Expanded(_) => None,
        };
        let (scales, owned) = match in_place {
            Some(a) => (a, 0),
            None if copy => {
                let host: &[f32] = match &sc {
                    Fp8Scales::Stored(s) => s,
                    Fp8Scales::Expanded(v) => v,
                    Fp8Scales::One => return None,
                };
                let d = self.upload_bytes(host.as_ptr() as *const u8, host.len() * 4)?;
                (d, d)
            }
            None => return None,
        };
        let cw = CudaWeight {
            data,
            scales,
            offsets: 0,
            gpr,
            gk,
            gg: Some((k, m.n_in as u64, f)),
        };
        Some((cw, owned))
    }

    /// A weight as [`Self::host_weight`] describes it, its pages locked ([`Self::pin_ranges`]):
    /// what the kernels of a unified-memory device read in place of a device copy
    /// ([`weights_in_place`]). None where `host_weight` declines or the lock is refused; the
    /// ranges locked.
    fn view_weight(&self, w: &WeightRef) -> Option<WeightView> {
        // (FP8: its scales copied where they cannot be read in place, the bytes still viewed.)
        let (cw, owned) = match w {
            WeightRef::Gguf(m) if m.kind == crate::ggml::GgmlType::F8E4M3 && fp8_place() > 0 => self.host_fp8(m, true)?,
            _ => (self.host_weight(w)?, 0),
        };
        let main = match w {
            WeightRef::Bf16(v) => (v.as_ptr() as usize, v.len() * 2),
            WeightRef::Q8(m) => (m.q.as_ptr() as usize, m.q.len()),
            WeightRef::Q4(m) => (m.q.as_ptr() as usize, m.q.len()),
            WeightRef::Gguf(m) => (m.data.as_ptr() as usize, m.data.len()),
        };
        let mut ranges = vec![main];
        match w {
            WeightRef::Q8(m) => ranges.push((m.scales.as_ptr() as usize, m.scales.len() * 4)),
            WeightRef::Q4(m) => {
                ranges.push((m.scales.as_ptr() as usize, m.scales.len() * 2));
                if let Some(o) = &m.offsets {
                    ranges.push((o.v.as_ptr() as usize, o.v.len() * 2));
                }
            }
            // (Its block scales where they are read in place; the factor's unit scale is static.)
            WeightRef::Gguf(m) => {
                if let Some(bs) = m.block_scales.as_ref().filter(|_| owned == 0 && cw.scales == bs_addr(m)) {
                    ranges.push((bs.s.as_ptr() as usize, bs.s.len() * 4));
                }
            }
            _ => {}
        }
        if !self.pin_ranges(&ranges, false) {
            if owned != 0 {
                mem_free(&self.cu, owned);
            }
            return None;
        }
        VIEW_BYTES.fetch_add(ranges.iter().map(|r| r.1 as u64).sum(), Ordering::Relaxed);
        Some((cw, ranges, owned))
    }

    /// A weight matrix as [`Self::upload_weight`] describes it, but over the host's own memory
    /// (no copy): for streamed units ([`stream_units`]), whose kernels read the mapped file's
    /// pages through the host's page tables. None for what has no device kernels, as there, and
    /// for data the kernels' vector loads could not take (not 16-byte aligned; bf16 rows 8-byte
    /// aligned, which their kernels read in 8-byte halves: a safetensors file whose header leaves
    /// its data 8 bytes off).
    fn host_weight(&self, w: &WeightRef) -> Option<CudaWeight> {
        let at = |p: *const u8| -> Option<u64> { (p as usize).is_multiple_of(16).then_some(p as u64) };
        let at8 = |p: *const u8| -> Option<u64> { (p as usize).is_multiple_of(8).then_some(p as u64) };
        Some(match w {
            WeightRef::Gguf(m) if m.kind == crate::ggml::GgmlType::F8E4M3 => match fp8_place() {
                0 => return None,
                _ => self.host_fp8(m, false)?.0,
            },
            WeightRef::Gguf(m) => {
                let f = match &m.block_scales {
                    None => 1.0,
                    Some(bs) if !m.kind.is_float() && bs.rows >= m.n_out && bs.cols >= m.n_in => bs.s[0],
                    Some(_) => return None,
                };
                if !m.n_in.is_multiple_of(32) {
                    return None;
                }
                let k = self.gg_kernels(m.kind)?;
                CudaWeight {
                    data: at(m.data.as_ptr())?,
                    scales: 0,
                    offsets: 0,
                    gpr: 0,
                    gk: 0,
                    gg: Some((k, m.row_bytes() as u64, f)),
                }
            }
            WeightRef::Bf16(w) => CudaWeight {
                data: at8(w.as_ptr() as *const u8)?,
                scales: 0,
                offsets: 0,
                gpr: 0,
                gk: 0,
                gg: None,
            },
            WeightRef::Q8(m) => CudaWeight {
                data: at(m.q.as_ptr() as *const u8)?,
                scales: at(m.scales.as_ptr() as *const u8)?,
                offsets: 0,
                gpr: 0,
                gk: 0,
                gg: None,
            },
            WeightRef::Q4(m) => {
                let (mut offsets, mut gpr, mut gk) = (0, 0, 0);
                if let Some(o) = &m.offsets {
                    offsets = at(o.v.as_ptr() as *const u8)?;
                    (gpr, gk) = ((m.n_in / o.group) as u32, (o.group / 32) as u32);
                }
                CudaWeight {
                    data: at(m.q.as_ptr())?,
                    scales: at(m.scales.as_ptr() as *const u8)?,
                    offsets,
                    gpr,
                    gk,
                    gg: None,
                }
            }
        })
    }

    /// Run the warmup queue on the caller and up to `workers - 1`
    /// other threads. If a thread cannot start, the rest drain the queue.
    fn compile_jobs(&self, workers: usize, jobs: usize, run: impl Fn(usize) + Sync) {
        let next = std::sync::atomic::AtomicUsize::new(0);
        let compile = || {
            if self.bind() {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= jobs {
                        return;
                    }
                    run(i);
                }
            }
        };
        std::thread::scope(|scope| {
            for _ in 1..workers.min(jobs) {
                let _ = std::thread::Builder::new().spawn_scoped(scope, compile);
            }
            compile();
        });
    }

    /// Compiler budget shared by graph, GGUF and native warmup. Automatic
    /// parallelism is restricted to GB10 with ample host resources.
    fn compile_workers(&self) -> (usize, bool) {
        let setting = std::env::var("OXINFER_CUDA_PRECOMPILE").ok();
        let automatic = setting.is_none() && self.is_gb10();
        let requested = setting.and_then(|s| s.parse().ok()).unwrap_or(if automatic { 8 } else { 0 });
        if requested < 2 {
            return (0, automatic);
        }
        let cpus = std::thread::available_parallelism().map_or(1, |n| n.get());
        let threads = std::env::var("OXINFER_NVRTC_THREADS")
            .ok()
            .and_then(|v| nvrtc_threads(&v, cpus))
            .unwrap_or(1);
        let room = crate::platform::memory_headroom();
        if automatic && (cpus < 8 || room.unwrap_or(0) < 8 << 30) {
            return (0, automatic);
        }
        (gg_compile_workers(requested, cpus, threads, room), automatic)
    }

    /// The common kernels occupy slot 0. The four attention widths each
    /// reserve three slots. A graph can mix sizes and cache formats, and
    /// other graphs can reuse any module on the same backend.
    fn decode_module(&self, hd: usize, fmt: KvFmt) -> Option<*mut c_void> {
        let (lane, bits) = match fmt {
            KvFmt::F32 => (0, 32),
            KvFmt::F16 => (1, 16),
            KvFmt::Q8 => (2, 8),
        };
        let slot = match hd {
            0 => 0,
            64 => 1 + lane,
            128 => 4 + lane,
            256 => 7 + lane,
            512 => 10 + lane,
            _ => return None,
        };
        self.decode_modules[slot]
            .get_or_init(|| {
                let tag = if hd == 0 {
                    "decode-fast-{sm}".to_string()
                } else {
                    format!("attention-{hd}-{}-fast-{{sm}}", fmt.name())
                };
                self.compile_graph_module(hd, bits, 0, &tag)
            })
            .map(|m| m as *mut c_void)
    }

    fn q4_sweep_module(&self, affine: bool) -> Option<*mut c_void> {
        self.q4_sweeps[affine as usize]
            .get_or_init(|| {
                let tag = if affine { "sweep-q4a-fast-{sm}" } else { "sweep-q4-fast-{sm}" };
                self.compile_graph_module(0, 32, if affine { 2 } else { 1 }, tag)
            })
            .map(|m| m as *mut c_void)
    }

    fn compile_graph_module(&self, hd: usize, bits: usize, sweep: u8, tag: &str) -> Option<usize> {
        let decode_src = include_str!("cuda_decode.cu");
        // Tests can take the decode kernels from a file (dgdn_bench).
        #[cfg(test)]
        let decode_src = &std::env::var("OXINFER_DECODE_CU")
            .ok()
            .and_then(|p| std::fs::read_to_string(p).ok())
            .unwrap_or_else(|| decode_src.to_string());
        // Discrete cards prefetch the one-token matvec rows into L2.
        let src = format!(
            "#define DPREFETCH {}\n#define Q4A1_ROWS {}\n#define ATTN_WIDTH {hd}\n#define ATTN_KV {bits}\n#define DENSE_SWEEP {sweep}\n{CUDA_COMMON}{decode_src}",
            (!self.integrated) as u8,
            decode::q4a1_rows()
        );
        match self.cached_module(&src, tag, "cuda_decode.cu") {
            Ok(module) => {
                pdl_mark(&self.cu, module, &decode::pdl_kernels(self.integrated, hd));
                Some(module as usize)
            }
            Err(e) => {
                eprintln!("[cuda: could not load {} ({e})]", tag.trim_end_matches("-{sm}"));
                None
            }
        }
    }

    /// The large Q4 sweeps are independent of the one-token products and
    /// expert lookups. A model that uses neither format never loads them.
    fn func(&self, name: &str) -> Option<*mut c_void> {
        if (name.starts_with("dmvk") || name.starts_with("dmvq"))
            && let Some((_, fmt @ ("q4" | "q4a"))) = name.rsplit_once('_')
        {
            return self.module_kernel(self.q4_sweep_module(fmt == "q4a")?, name);
        }
        self.graph_func(0, KvFmt::F32, name)
    }

    fn graph_func(&self, hd: usize, fmt: KvFmt, name: &str) -> Option<*mut c_void> {
        self.module_kernel(self.decode_module(hd, fmt)?, name)
    }

    /// No references yet to the shared cache.
    fn cache_refs(&self) -> CacheRefs {
        CacheRefs {
            cache: self.wcache.clone(),
            cu: self.cu.clone(),
            ctx: self.ctx,
            keys: Vec::new(),
        }
    }

    /// [`Self::upload_weight`] through the cache of shared weights, the reference counted in `refs`.
    fn upload_cached_key(&self, w: &WeightRef, key: WKey, refs: &mut CacheRefs) -> Option<CudaWeight> {
        let mut c = self.wcache.lock().unwrap_or_else(|p| p.into_inner());
        let cw = match c.get_mut(&key) {
            Some(e) => {
                e.1 += 1;
                e.0
            }
            None => {
                let cw = self.upload_weight(w)?;
                c.insert(key, (cw, 1, None));
                cw
            }
        };
        refs.keys.push(key);
        Some(cw)
    }

    /// The GGUF matrices of `groups` the shared cache does not hold yet, into it at once
    /// ([`Self::upload_many`]): what [`Self::upload_cached_key`] would upload one after the other
    /// through pageable memory (a MoE layer's experts are hundreds of them). Nothing when one
    /// does not fit. On a unified-memory device too: there each expert matrix (under 1 MB, below
    /// [`touch_pages`]'s threshold) went up from pages of the mapped file not yet in the process's
    /// page table, at about 0.4 GB/s (Qwen4-35B-A3B's 19.2 GB of experts: a first prompt 42.7 s on
    /// a DGX Spark, 2.2 s this way).
    fn upload_new_gguf(&self, groups: &[&[WeightRef]]) {
        if std::env::var("OXINFER_CUDA_BULK_UPLOAD").is_ok_and(|v| v == "0") {
            return;
        }
        let ws: Vec<&WeightRef> = groups
            .iter()
            .flat_map(|g| g.iter())
            .filter(|w| matches!(w, WeightRef::Gguf(_)))
            .collect();
        let keys = weight_keys(&ws);
        self.upload_new_keyed(&ws, &keys);
    }

    /// Bulk upload with known keys (`keys[i]` for `ws[i]`). Includes
    /// native Q4/Q8 expert banks on cards with dedicated device memory.
    fn upload_new_keyed(&self, ws: &[&WeightRef], keys: &[Option<WKey>]) {
        if std::env::var("OXINFER_CUDA_BULK_UPLOAD").is_ok_and(|v| v == "0") {
            return;
        }
        let mut c = self.wcache.lock().unwrap_or_else(|p| p.into_inner());
        // Native Q4/Q8 experts carry separate scales and optional
        // offsets. Hundreds of small allocations per layer can consume
        // far more VRAM than the layer's bytes on a discrete GPU.
        let native = !integrated() && ws.iter().all(|w| matches!(w, WeightRef::Q4(_) | WeightRef::Q8(_)));
        let mut todo = Vec::new();
        let mut jobs = Vec::new();
        let mut total = 0usize;
        let mut seen = std::collections::HashSet::new();
        // Record offsets in one allocation. All the source slices live
        // through upload_many, which finishes its copies before returning.
        let mut put = |ptr: *const u8, len: usize| -> Option<u64> {
            if len == 0 {
                return None;
            }
            let at = total.checked_next_multiple_of(256)?;
            total = at.checked_add(len)?;
            jobs.push((at as u64, ptr, len));
            Some(at as u64)
        };
        for (&w, &key) in ws.iter().zip(keys) {
            let Some(key) = key else { continue };
            if c.contains_key(&key) || !seen.insert(key) {
                continue;
            }
            let mut cw = CudaWeight::default();
            match w {
                WeightRef::Gguf(m) => {
                    let f = match &m.block_scales {
                        None => 1.0,
                        Some(bs) if !m.kind.is_float() && bs.rows >= m.n_out && bs.cols >= m.n_in => bs.s[0],
                        Some(_) => continue,
                    };
                    if !m.n_in.is_multiple_of(32) {
                        continue;
                    }
                    let Some(k) = self.gg_kernels(m.kind) else { continue };
                    let rb = m.row_bytes();
                    let Some(data) = put(m.data.as_ptr(), m.n_out * rb) else { return };
                    cw.data = data;
                    cw.gg = Some((k, rb as u64, f));
                }
                WeightRef::Q4(m) if native => {
                    let Some(data) = put(m.q.as_ptr(), m.q.len()) else { return };
                    let Some(scales) = put(m.scales.as_ptr().cast(), std::mem::size_of_val(&m.scales[..])) else {
                        return;
                    };
                    cw.data = data;
                    cw.scales = scales;
                    if let Some(o) = &m.offsets {
                        let Some(offsets) = put(o.v.as_ptr().cast(), std::mem::size_of_val(&o.v[..])) else {
                            return;
                        };
                        cw.offsets = offsets;
                        cw.gpr = (m.n_in / o.group) as u32;
                        cw.gk = (o.group / 32) as u32;
                    }
                }
                WeightRef::Q8(m) if native => {
                    let Some(data) = put(m.q.as_ptr().cast(), m.q.len()) else { return };
                    let Some(scales) = put(m.scales.as_ptr().cast(), std::mem::size_of_val(&m.scales[..])) else {
                        return;
                    };
                    cw.data = data;
                    cw.scales = scales;
                }
                _ => continue,
            }
            todo.push((key, cw));
        }
        if todo.len() < 2 {
            return;
        }
        let (mut free, mut all) = (0usize, 0usize);
        unsafe { self.cu.cuMemGetInfo_v2(&mut free, &mut all) };
        if usable_free(free, all) < total.saturating_add(VRAM_RESERVE) {
            return;
        }
        let t0 = Instant::now();
        let mut base = 0u64;
        if unsafe { self.cu.cuMemAlloc_v2(&mut base, total) } != 0 {
            return;
        }
        card_alloc(base, total);
        let block = std::sync::Arc::new(DevBlock {
            cu: self.cu.clone(),
            ctx: self.ctx,
            ptr: base,
        });
        for (dst, _, _) in &mut jobs {
            *dst += base;
        }
        if native && total < UP_BUF {
            // A single buffer cannot overlap a fill with a transfer.
            // Avoid pinning all four 32 MiB buffers for small models.
            for &(dst, src, len) in &jobs {
                // SAFETY: each slice is live and lies within the allocation.
                if unsafe { self.cu.cuMemcpyHtoD_v2(dst, src.cast(), len) } != 0 {
                    return;
                }
            }
        } else if !self.upload_many(&jobs) {
            return;
        }
        if std::env::var_os("OXINFER_GPU_PLAN_DEBUG").is_some() {
            eprintln!(
                "[cuda: {} matrices up in one allocation, {} MB in {:.1} ms]",
                todo.len(),
                total >> 20,
                t0.elapsed().as_secs_f64() * 1e3
            );
        }
        for (key, mut cw) in todo {
            cw.data += base;
            if cw.scales != 0 {
                cw.scales += base;
            }
            if cw.offsets != 0 {
                cw.offsets += base;
            }
            // Unreferenced until `upload_cached_key` takes it (count 0: as if just made).
            c.insert(key, (cw, 0, Some(block.clone())));
        }
    }

    /// Copies `jobs` (device destination, host source, bytes) through the page-locked buffers:
    /// the thread pool fills one while the copy engine sends the one before (the sources are
    /// pageable, often a mapped file: a plain `cuMemcpyHtoD` from them stages them through the
    /// driver's own buffers one after the other). False (some copies may have landed) on an
    /// error.
    fn upload_many(&self, jobs: &[(u64, *const u8, usize)]) -> bool {
        // On unified memory two 8 MiB buffers already keep the copy
        // engine busy. Pinning 128 MiB at startup costs another 60 ms
        // on GB10. The layout is fixed for this backend's lifetime.
        let (capacity, max_bufs) = if self.integrated { (8 << 20, 2) } else { (UP_BUF, UP_BUFS) };
        // The pieces of each buffer: (destination, source, bytes, offset in the buffer).
        let mut fills: Vec<Vec<(u64, usize, usize, usize)>> = vec![Vec::new()];
        let mut used = 0usize;
        for &(d, s, n) in jobs {
            let mut o = 0;
            while o < n {
                if used == capacity {
                    fills.push(Vec::new());
                    used = 0;
                }
                let len = (n - o).min(capacity - used);
                fills.last_mut().unwrap().push((d + o as u64, s as usize + o, len, used));
                used += len;
                o += len;
            }
        }
        let mut guard = self.up_stage.lock().unwrap_or_else(|p| p.into_inner());
        if guard.is_none() {
            let mut stream = std::ptr::null_mut();
            if unsafe { self.cu.cuStreamCreate(&mut stream, 1) } != 0 {
                return false;
            }
            *guard = Some(UpStage {
                bufs: Vec::with_capacity(max_bufs),
                stream,
                cu: self.cu.clone(),
                ctx: self.ctx,
            });
        }
        let st = guard.as_mut().unwrap();
        // Pin only as many buffers as the upload can use. If the driver
        // refuses an extra buffer, reuse those already available.
        while st.bufs.len() < fills.len().min(max_bufs) {
            let (mut p, mut e) = (std::ptr::null_mut(), std::ptr::null_mut());
            if unsafe { self.cu.cuMemAllocHost_v2(&mut p, capacity) } != 0 {
                break;
            }
            if unsafe { self.cu.cuEventCreate(&mut e, 2) } != 0 {
                unsafe { self.cu.cuMemFreeHost(p) };
                break;
            }
            st.bufs.push((p as *mut u8, e));
        }
        if st.bufs.is_empty() {
            return false;
        }
        let mut pending = vec![false; st.bufs.len()];
        for (i, fill) in fills.iter().enumerate() {
            let b = i % st.bufs.len();
            let (buf, ev) = st.bufs[b];
            if pending[b] && unsafe { self.cu.cuEventSynchronize(ev) } != 0 {
                *guard = None;
                return false;
            }
            // 1 MB pieces over the pool.
            const PIECE: usize = 1 << 20;
            let pieces: Vec<(usize, usize, usize)> = fill
                .iter()
                .flat_map(|&(_, s, n, o)| (0..n).step_by(PIECE).map(move |a| (s + a, o + a, PIECE.min(n - a))))
                .collect();
            let base = buf as usize;
            crate::pool::run(pieces.len(), &|k| {
                let (s, o, n) = pieces[k];
                // SAFETY: disjoint pieces of the page-locked buffer, from the callers' sources.
                unsafe { std::ptr::copy_nonoverlapping(s as *const u8, (base + o) as *mut u8, n) };
            });
            // Staged bytes are consecutive. A run can cross matrix,
            // scale and offset boundaries until device alignment adds a gap.
            for span in fill.chunk_by(|a, b| a.0 + a.2 as u64 == b.0) {
                let (d, _, _, o) = span[0];
                let (_, _, last, end) = span[span.len() - 1];
                let n = end + last - o;
                // SAFETY: inside the buffer; the event below keeps it until the copy has run.
                let rc = unsafe { self.cu.cuMemcpyHtoDAsync_v2(d, buf.add(o) as *const c_void, n, st.stream) };
                if rc != Some(0) {
                    *guard = None;
                    return false;
                }
            }
            if unsafe { self.cu.cuEventRecord(ev, st.stream) } != 0 {
                *guard = None;
                return false;
            }
            pending[b] = true;
        }
        if unsafe { self.cu.cuStreamSynchronize(st.stream) } != 0 {
            *guard = None;
            return false;
        }
        true
    }

    /// Every weight of `groups` through the cache, or none: what this call uploaded is freed again
    /// when one does not fit (the references are dropped).
    fn upload_all(&self, groups: &[&[WeightRef]]) -> Option<(Vec<Vec<CudaWeight>>, CacheRefs)> {
        // (The keys once, for both: each reads three spans of every matrix.)
        let all: Vec<&WeightRef> = groups.iter().flat_map(|g| g.iter()).collect();
        let keys = weight_keys(&all);
        self.upload_new_keyed(&all, &keys);
        let mut refs = self.cache_refs();
        let mut keys = keys.into_iter();
        let mut out: Vec<Vec<CudaWeight>> = Vec::with_capacity(groups.len());
        for ws in groups {
            let v = ws
                .iter()
                .map(|w| self.upload_cached_key(w, keys.next()??, &mut refs))
                .collect::<Option<Vec<_>>>()?;
            out.push(v);
        }
        Some((out, refs))
    }

    /// `upload_moe` (`resident`: through the shared cache, kept) or `upload_moe_transient` (owned
    /// copies, freed with the returned state).
    #[allow(clippy::too_many_arguments)]
    fn moe_state(
        &self,
        gate_up: &[WeightRef],
        up: Option<&[WeightRef]>,
        down: &[WeightRef],
        h: usize,
        mi: usize,
        act: crate::gpu::MoeAct,
        resident: bool,
    ) -> Option<DeviceWeight> {
        let n = gate_up.len();

        if !crate::gpu::moe_offload() || n == 0 || down.len() != n || up.is_some_and(|u| u.len() != n) || !self.bind() {
            return None;
        }
        // The GEMM tiles: whole tiles of outputs, whole blocks of 32 inputs.
        let g_rows = if up.is_some() { mi } else { 2 * mi };
        if !g_rows.is_multiple_of(TILE) || !h.is_multiple_of(TILE) || !h.is_multiple_of(32) || !mi.is_multiple_of(32) {
            return None;
        }
        // GGUF experts (a streamed DeepSeek V4 / V4.1 prompt) take the exact ggml GEMM
        // (`gemm_gg`), which reads its rows as pairs of f16 halves: every projection in a ggml
        // format, and an activation that bounds the down projection's input (the clamped SiLU:
        // at most `l * l`), since those rows never pass through the host to be checked.
        let gguf = |ws: &[WeightRef]| ws.iter().all(|w| matches!(w, WeightRef::Gguf(_)));
        let all_gguf = gguf(gate_up) && gguf(down) && up.is_none_or(gguf);
        // Only as the copies of one pass of a streamed checkpoint. A resident one keeps its
        // experts on the CPU: copies kept here would hold them a second time in a unified
        // memory, and as the copies of each pass they were slower than the CPU's experts
        // (DeepSeek V4.1 UD-IQ1_S mapped with `--no-stream` on a DGX Spark, a warm 2,042-token
        // prompt: 60.5 to 60.7 s against 58.2 to 58.3 s; docs/deepseek-v4.md).
        if all_gguf && (resident || !matches!(act, crate::gpu::MoeAct::SiluClamp(l) if l > 0.0 && l * l < HALVES_MAX)) {
            return None;
        }
        // One kernel per projection: every expert in the same format.
        let func = |ws: &[WeightRef]| -> Option<*mut c_void> {
            if all_gguf {
                // (The kernels are the weights' own, by format: `Wg::of`.)
                return Some(std::ptr::null_mut());
            }
            let f = self.gemm_func(&ws[0])?;
            ws.iter().all(|w| self.gemm_func(w) == Some(f)).then_some(f)
        };
        let funcs = [func(gate_up)?, up.map_or(Some(std::ptr::null_mut()), func)?, func(down)?];
        // All experts or none (VRAM): a partial upload is freed again.
        let mut groups: Vec<&[WeightRef]> = vec![gate_up, down];
        groups.extend(up);
        let (all, refs) = if resident {
            let (a, r) = self.upload_all(&groups)?;
            (a, Some(r))
        } else {
            (self.upload_owned(&groups)?, None)
        };
        let mut all = all.into_iter();
        let (gu, dw) = (all.next()?, all.next()?);
        let upw = all.next();
        Some(Box::new(MoeDev {
            gu,
            up: upw,
            down: dw,
            funcs,
            act,
            owner: (!resident).then(|| (self.cu.clone(), self.ctx)),
            _refs: refs,
        }))
    }
    #[allow(clippy::too_many_arguments)]
    fn moe_run(&self, x: &[f32], t: usize, h: usize, mi: usize, routes: &[Vec<(usize, f32)>], dev: &DeviceWeight, y: &mut [f32]) -> bool {
        let Some(md) = dev.downcast_ref::<MoeDev>() else {
            return false;
        };
        let k = routes.first().map_or(0, |r| r.len());
        if !crate::gpu::moe_offload()
            || t == 0
            || k == 0
            || routes.len() != t
            || routes.iter().any(|r| r.len() != k || r.iter().any(|&(e, _)| e >= md.gu.len()))
            || x.len() < t * h
            || y.len() < t * h
            || !self.bind()
        {
            return false;
        }
        // One segment of rows per expert, in expert order, padded to whole GEMM tiles.
        let ne = md.gu.len();
        let mut count = vec![0usize; ne];
        for &(e, _) in routes.iter().flatten() {
            count[e] += 1;
        }
        let mut segs = Vec::with_capacity(ne);
        let mut rows = 0usize;
        for &c in &count {
            segs.push(rows);
            rows += c.next_multiple_of(TILE);
        }
        // Gathered row sources (t: padding), and each token's (row, weight bits) slots.
        let mut src = vec![t as u32; rows];
        let mut fill = segs.clone();
        let mut slots = vec![0u32; 2 * t * k];
        for (ti, r) in routes.iter().enumerate() {
            for (j, &(e, w)) in r.iter().enumerate() {
                let i = fill[e];
                fill[e] += 1;
                src[i] = ti as u32;
                slots[2 * (ti * k + j)] = i as u32;
                slots[2 * (ti * k + j) + 1] = w.to_bits();
            }
        }
        let split = md.up.is_some();
        // ggml experts: the rows as pairs of f16 halves (see `moe_state`).
        if md.gu.iter().any(|w| w.gg.is_some()) && !fits_halves(&x[..t * h]) {
            return false;
        }
        // A projection of one expert over its segment: the weight's ggml GEMM, else `func`.
        let gemm = |func: *mut c_void, cw: &CudaWeight, x: u64, y: u64, n_out: usize, n_in: usize, len: usize| match Wg::of(cw) {
            Some((k, w)) => self.gemm_gg(k, w, x, n_in, y, n_out, len, 0),
            None => self.gemm(func, cw, x, y, n_out, n_in, len),
        };
        let mut st = self.staging.lock().unwrap();
        let st = &mut *st;
        let ok = self.grow(&mut st.mx, t * h * 4)
            && self.grow(&mut st.msrc, rows * 4)
            && self.grow(&mut st.mxs, rows * h * 4)
            && self.grow(&mut st.mgu, rows * 2 * mi * 4)
            && self.grow(&mut st.ma, rows * mi * 4)
            && self.grow(&mut st.mo, rows * h * 4)
            && self.grow(&mut st.mslots, slots.len() * 4);
        if !ok {
            return false;
        }
        let t0 = Instant::now();
        // y goes up too: the combination adds to it in the CPU's order.
        if !(self.htod(st.mx.0, &x[..t * h]) && self.htod(st.msrc.0, &src) && self.htod(st.mslots.0, &slots)) {
            return false;
        }
        let t1 = Instant::now();
        let (mut h_u, mut t_u) = (h as u32, t as u32);
        let cols = (h as u32).div_ceil(256).min(64);
        // (In pieces of at most 65535 rows, the grid's y limit: thousands of experts padded to
        // whole tiles, MAGI-2's 3072 per layer, pass it.)
        for r0 in (0..rows).step_by(GRID_Y_MAX) {
            let n = (rows - r0).min(GRID_Y_MAX);
            let (mut p_x, mut p_src, mut p_xs) = (st.mx.0, st.msrc.0 + (r0 * 4) as u64, st.mxs.0 + (r0 * h * 4) as u64);
            if !self.launch(
                self.moe_funcs[0],
                (cols, n as u32),
                256,
                &mut [
                    &mut p_x as *mut u64 as *mut c_void,
                    &mut p_src as *mut u64 as *mut c_void,
                    &mut p_xs as *mut u64 as *mut c_void,
                    &mut h_u as *mut u32 as *mut c_void,
                    &mut t_u as *mut u32 as *mut c_void,
                ],
            ) {
                return false;
            }
        }
        // Gate/up and down GEMMs per expert over its segment (experts with no rows are skipped).
        for e in 0..ne {
            let len = count[e].next_multiple_of(TILE);
            if len == 0 {
                continue;
            }
            let r0 = segs[e];
            let xs = st.mxs.0 + (r0 * h * 4) as u64;
            let ok = match &md.up {
                Some(up) => {
                    gemm(md.funcs[0], &md.gu[e], xs, st.mgu.0 + (r0 * mi * 4) as u64, mi, h, len)
                        && gemm(md.funcs[1], &up[e], xs, st.mgu.0 + ((rows + r0) * mi * 4) as u64, mi, h, len)
                }
                None => gemm(md.funcs[0], &md.gu[e], xs, st.mgu.0 + (r0 * 2 * mi * 4) as u64, 2 * mi, h, len),
            };
            if !ok {
                return false;
            }
        }
        let (kind, limit, alpha) = match md.act {
            crate::gpu::MoeAct::Silu => (0u32, 0f32, 0f32),
            crate::gpu::MoeAct::GeluTanh => (1, 0.0, 0.0),
            crate::gpu::MoeAct::SiluClamp(l) => (2, l, 0.0),
            crate::gpu::MoeAct::SwigluOai { alpha, limit } => (3, limit, alpha),
            crate::gpu::MoeAct::Situ { .. } => return false,
        };
        let (mut p_gu, mut p_a, mut rows_u, mut mi_u, mut split_u, mut kind_u, mut limit_f, mut alpha_f) =
            (st.mgu.0, st.ma.0, rows as u32, mi as u32, split as u32, kind, limit, alpha);
        if !self.launch(
            self.moe_funcs[1],
            ((rows * mi).div_ceil(256) as u32, 1),
            256,
            &mut [
                &mut p_gu as *mut u64 as *mut c_void,
                &mut p_a as *mut u64 as *mut c_void,
                &mut rows_u as *mut u32 as *mut c_void,
                &mut mi_u as *mut u32 as *mut c_void,
                &mut split_u as *mut u32 as *mut c_void,
                &mut kind_u as *mut u32 as *mut c_void,
                &mut limit_f as *mut f32 as *mut c_void,
                &mut alpha_f as *mut f32 as *mut c_void,
            ],
        ) {
            return false;
        }
        for e in 0..ne {
            let len = count[e].next_multiple_of(TILE);
            if len == 0 {
                continue;
            }
            let r0 = segs[e];
            if !gemm(
                md.funcs[2],
                &md.down[e],
                st.ma.0 + (r0 * mi * 4) as u64,
                st.mo.0 + (r0 * h * 4) as u64,
                h,
                mi,
                len,
            ) {
                return false;
            }
        }
        // The input buffer is free again: it takes y for the combination.
        if !self.htod(st.mx.0, &y[..t * h]) {
            return false;
        }
        let mut k_u = k as u32;
        for t0 in (0..t).step_by(GRID_Y_MAX) {
            let n = (t - t0).min(GRID_Y_MAX);
            let (mut p_o, mut p_sl, mut p_y) = (st.mo.0, st.mslots.0 + (t0 * 2 * k * 4) as u64, st.mx.0 + (t0 * h * 4) as u64);
            if !self.launch(
                self.moe_funcs[2],
                (cols, n as u32),
                256,
                &mut [
                    &mut p_o as *mut u64 as *mut c_void,
                    &mut p_sl as *mut u64 as *mut c_void,
                    &mut p_y as *mut u64 as *mut c_void,
                    &mut h_u as *mut u32 as *mut c_void,
                    &mut k_u as *mut u32 as *mut c_void,
                ],
            ) {
                return false;
            }
        }
        if unsafe { self.cu.cuCtxSynchronize() } != 0 {
            return false;
        }
        let t2 = Instant::now();
        if !self.dtoh(&mut y[..t * h], st.mx.0) {
            return false;
        }
        self.stats.calls.fetch_add(1, Ordering::Relaxed);
        self.stats.copy_in_ns.fetch_add((t1 - t0).as_nanos() as u64, Ordering::Relaxed);
        self.stats.gpu_ns.fetch_add((t2 - t1).as_nanos() as u64, Ordering::Relaxed);
        self.stats.copy_out_ns.fetch_add(t2.elapsed().as_nanos() as u64, Ordering::Relaxed);
        true
    }

    /// Every weight of `groups` as owned copies (not cached), or none.
    fn upload_owned(&self, groups: &[&[WeightRef]]) -> Option<Vec<Vec<CudaWeight>>> {
        let mut out: Vec<Vec<CudaWeight>> = Vec::with_capacity(groups.len());
        for ws in groups {
            let mut v = Vec::with_capacity(ws.len());
            for w in ws.iter() {
                match self.upload_weight(w) {
                    Some(cw) => v.push(cw),
                    None => {
                        for cw in out.iter().flatten().chain(&v) {
                            self.free_weight(cw);
                        }
                        return None;
                    }
                }
            }
            out.push(v);
        }
        Some(out)
    }

    fn free_weight(&self, cw: &CudaWeight) {
        for p in [cw.data, cw.scales, cw.offsets] {
            if p != 0 {
                mem_free(&self.cu, p);
            }
        }
    }

    /// The GEMM kernel for a weight of this format.
    fn gemm_func(&self, w: &WeightRef) -> Option<*mut c_void> {
        Some(match w {
            WeightRef::Bf16(_) => self.funcs[0],
            WeightRef::Q8(_) => self.funcs[1],
            WeightRef::Q4(m) if m.offsets.is_some() => self.func_q4a,
            WeightRef::Q4(_) => self.funcs[2],
            WeightRef::Gguf(_) => return None,
        })
    }

    /// Compile GB10 tiles only for formats used in this process. Affine
    /// weights and failed module loads keep the original 64 x 64 kernels.
    fn wide_tiles(&self, func: *mut c_void) -> Option<[usize; 2]> {
        let index = self.funcs.iter().position(|&f| f == func)?;
        *self.wide[index].get_or_init(|| {
            let (format, tag) = [
                ("BF16", "bf16-wide-fast-{sm}"),
                ("Q8", "q8-wide-fast-{sm}"),
                ("Q4", "q4-wide-fast-{sm}"),
            ][index];
            let tile = include_str!("cuda_wide.cu");
            let src = format!("#define WIDE_{format}\n{CUDA_COMMON}{tile}");
            let module = self
                .cached_module(&src, tag, "cuda_wide.cu")
                .inspect_err(|e| eprintln!("[cuda: using 64-row {format} tiles ({e})]"))
                .ok()?;
            Some([
                self.module_kernel(module, "gemm_wide64")? as usize,
                self.module_kernel(module, "gemm_wide128")? as usize,
            ])
        })
    }

    /// Queues `y[t_pad][n_out] = x[t_pad][n_in] * W^T` (t_pad a multiple of TILE) with `func`
    /// (from `gemm_func`): the plain kernels take the first six parameters, the affine one all
    /// nine.
    #[allow(clippy::too_many_arguments)]
    fn gemm(&self, func: *mut c_void, cw: &CudaWeight, x: u64, y: u64, n_out: usize, n_in: usize, t_pad: usize) -> bool {
        let (mut p_w, mut p_s, mut p_x, mut p_y) = (cw.data, cw.scales, x, y);
        let (mut n_out_u, mut n_in_u) = (n_out as u32, n_in as u32);
        let (mut p_o, mut gpr, mut gk) = (cw.offsets, cw.gpr, cw.gk);
        let mut params: [*mut c_void; 9] = [
            &mut p_w as *mut u64 as *mut c_void,
            &mut p_s as *mut u64 as *mut c_void,
            &mut p_x as *mut u64 as *mut c_void,
            &mut p_y as *mut u64 as *mut c_void,
            &mut n_out_u as *mut u32 as *mut c_void,
            &mut n_in_u as *mut u32 as *mut c_void,
            &mut p_o as *mut u64 as *mut c_void,
            &mut gpr as *mut u32 as *mut c_void,
            &mut gk as *mut u32 as *mut c_void,
        ];
        if self.is_gb10()
            && t_pad >= 128
            && p_w.is_multiple_of(16)
            && n_out / TILE <= GRID_Y_MAX
            && let Some([skinny, wide]) = self.wide_tiles(func)
        {
            // Keep enough blocks for the 48 SMs of a GB10. Prefer
            // smaller tiles when there are fewer than two per SM.
            let blocks = t_pad / 128;
            let (f, cols) = if n_out.is_multiple_of(128) && blocks * (n_out / 128) >= 96 {
                (wide, 128)
            } else {
                (skinny, 64)
            };
            if !self.launch(f as *mut c_void, (blocks as u32, (n_out / cols) as u32), 256, &mut params) {
                return false;
            }
            // For an odd number of 64-row tiles, only the last needs
            // the narrow kernel. Both layouts have the same row strides.
            let rows = blocks * 128;
            if rows == t_pad {
                return true;
            }
            let mut tail_x = x + (rows * n_in * 4) as u64;
            let mut tail_y = y + (rows * n_out * 4) as u64;
            params[2] = &raw mut tail_x as *mut c_void;
            params[3] = &raw mut tail_y as *mut c_void;
            return self.launch(func, ((n_out / TILE) as u32, 1), 256, &mut params);
        }
        self.launch(func, ((n_out / TILE) as u32, (t_pad / TILE) as u32), 256, &mut params)
    }

    /// Queues `y[t][n_out] (+)= x[t][n_in] * W^T` over a ggml matrix (`gemmi_K`: the weights'
    /// values as stored, the activations as pairs of halves, f32 sums per 16 columns); rows of
    /// `x` are `n_in` floats apart and rows of `y` `n_out` (`mode` 1 adds).
    #[allow(clippy::too_many_arguments)]
    fn gemm_gg(&self, k: GgKernels, w: Wg, x: u64, n_in: usize, y: u64, n_out: usize, t: usize, mode: u32) -> bool {
        self.gemm_gg_p(
            k,
            w,
            GemmP {
                x,
                y,
                n_in: n_in as u32,
                n_out: n_out as u32,
                rows: t as u32,
                xs: n_in as u32,
                ys: n_out as u32,
                mode,
                ..GemmP::default()
            },
        )
    }

    /// Queues the GEMM `p` over a ggml matrix (`rows` rows of `x`, `xs` floats apart, into rows
    /// of `y`, `ys` apart).
    fn gemm_gg_p(&self, k: GgKernels, w: Wg, p: GemmP) -> bool {
        let mut params = [&w as *const Wg as *mut c_void, &p as *const GemmP as *mut c_void];
        self.launch(k.gemmi, (p.n_out.div_ceil(64), p.rows.div_ceil(64)), 128, &mut params)
    }

    fn ensure_staging(&self, st: &mut Staging, x_bytes: usize, y_bytes: usize) -> bool {
        let grow = |ptr: &mut u64, cap: &mut usize, need: usize| -> bool {
            if *cap >= need {
                return true;
            }
            if *ptr != 0 {
                mem_free(&self.cu, *ptr);
                *ptr = 0;
                *cap = 0;
            }
            let new_cap = need * 2;
            if unsafe { self.cu.cuMemAlloc_v2(ptr, new_cap) } != 0 {
                *ptr = 0;
                return false;
            }
            *cap = new_cap;
            true
        };
        grow(&mut st.x, &mut st.x_cap, x_bytes) && grow(&mut st.y, &mut st.y_cap, y_bytes)
    }
}

/// Compiles `src` with NVRTC for compute capability `sm` into a native binary (or PTX when NVRTC
/// cannot give one), NUL-terminated for `cuModuleLoadData`. Without `--use_fast_math` (`fast`
/// false) single-precision subnormals are not flushed to zero, as some kernels require.
fn nvrtc_image_as(src: &str, name: &str, sm: (c_int, c_int), fast: bool, threads: Option<usize>) -> Result<Vec<u8>> {
    let nvrtc = {
        use dlsym::Bindings;
        // SAFETY: libnvrtc's initialisers have no preconditions.
        unsafe { Nvrtc::open_first(NVRTC_CANDIDATES.iter().copied()) }
            .map_err(|e| anyhow!("libnvrtc (ships with the CUDA toolkit): {e}"))?
    };
    let src = CString::new(src)?;
    let name = CString::new(name)?;
    let mut prog: *mut c_void = std::ptr::null_mut();
    let rc = unsafe { nvrtc.nvrtcCreateProgram(&mut prog, src.as_ptr(), name.as_ptr(), 0, std::ptr::null(), std::ptr::null()) };
    if rc != 0 {
        bail!("nvrtcCreateProgram failed ({rc})");
    }
    let arch = CString::new(format!("--gpu-architecture=sm_{}{}", sm.0, sm.1))?;
    let mut opts = vec![arch.as_ptr()];
    if fast {
        opts.push(c"--use_fast_math".as_ptr());
    }
    let split = threads.map(|n| CString::new(format!("--split-compile={n}")).unwrap());
    if let Some(flag) = &split {
        opts.push(flag.as_ptr());
    }
    let mut rc = unsafe { nvrtc.nvrtcCompileProgram(prog, opts.len() as c_int, opts.as_ptr()) };
    if rc == 5 && split.is_some() {
        // NVRTC_ERROR_INVALID_OPTION. Older NVRTC versions do not know --split-compile.
        opts.pop();
        rc = unsafe { nvrtc.nvrtcCompileProgram(prog, opts.len() as c_int, opts.as_ptr()) };
    }
    if rc != 0 {
        let mut n = 0usize;
        unsafe { nvrtc.nvrtcGetProgramLogSize(prog, &mut n) };
        let mut log = vec![0u8; n.max(1)];
        unsafe { nvrtc.nvrtcGetProgramLog(prog, log.as_mut_ptr() as *mut c_char) };
        unsafe { nvrtc.nvrtcDestroyProgram(&mut prog) };
        bail!("NVRTC compilation failed ({rc}):\n{}", String::from_utf8_lossy(&log));
    }
    let mut n = 0usize;
    let cubin_rc = unsafe { nvrtc.nvrtcGetCUBINSize(prog, &mut n) };
    // Prefer a native binary: PTX carries the toolkit's version, which a driver older than the
    // toolkit refuses to load, whereas a binary for this exact core needs no driver JIT.
    let mut image;
    if cubin_rc == Some(0) && n > 0 {
        image = vec![0u8; n];
        unsafe { nvrtc.nvrtcGetCUBIN(prog, image.as_mut_ptr() as *mut c_char) };
    } else {
        unsafe { nvrtc.nvrtcGetPTXSize(prog, &mut n) };
        image = vec![0u8; n.max(1)];
        unsafe { nvrtc.nvrtcGetPTX(prog, image.as_mut_ptr() as *mut c_char) };
    }
    unsafe { nvrtc.nvrtcDestroyProgram(&mut prog) };
    if *image.last().unwrap_or(&1) != 0 {
        image.push(0);
    }
    Ok(image)
}

/// What model code that runs its own kernels needs of the backend ([`crate::inkling`]'s CUDA
/// path): the driver, the context, and modules compiled from its sources.
impl CudaBackend {
    pub(crate) fn driver(&self) -> &std::sync::Arc<Cu> {
        &self.cu
    }
    /// The primary context, made current on the calling thread.
    pub(crate) fn context(&self) -> Option<*mut c_void> {
        self.bind().then_some(self.ctx)
    }
    /// The dense module's float32 GEMM and row softmax for a VAE using this
    /// primary context. These handles stay valid for the life of the context.
    pub(crate) fn vae_attention_kernels(&self) -> [*mut c_void; 2] {
        [self.aux_funcs[0], self.aux_funcs[3]]
    }
    /// The module for `src` (compiled as `unit`), compiled once per machine: kept in
    /// `$OXINFER_KERNEL_CACHE` (default `~/.cache/oxinfer/kernels`; `0` turns it off) as one file
    /// (`tag` with `{sm}` standing for the compute capability) holding the source and the binary,
    /// used again only for exactly that source (NVRTC takes seconds for a large module).
    pub(crate) fn cached_module(&self, src: &str, tag: &str, unit: &str) -> Result<*mut c_void> {
        self.cached_module_as(src, tag, unit, true)
    }

    /// [`Self::cached_module`], compiled with or without `--use_fast_math`
    /// ([`nvrtc_image_as`]; the two under tags of their own).
    fn cached_module_as(&self, src: &str, tag: &str, unit: &str, fast: bool) -> Result<*mut c_void> {
        if !self.bind() {
            bail!("cuCtxSetCurrent failed");
        }
        cached_module_current(&self.cu, self.sm, src, tag, unit, fast)
    }
}

/// Upper bound on NVRTC's compiler workers. The default leaves its optimization passes alone:
/// splitting a module can change the generated instructions. Cache those images separately.
fn nvrtc_threads(requested: &str, available: usize) -> Option<usize> {
    requested.parse::<usize>().ok().map(|n| n.min(available)).filter(|&n| n > 1)
}

fn module_name(tag: &str, (ma, mi): (c_int, c_int), threads: Option<usize>) -> String {
    let tag = tag.replace("{sm}", &format!("sm{ma}{mi}"));
    match threads {
        Some(n) => format!("{tag}-split{n}.bin"),
        None => format!("{tag}.bin"),
    }
}

/// Separate backends own separate CUDA modules. Only a compilation in
/// progress can be shared, and only for the exact same compiler inputs.
/// Keeping weak entries drops both source and image with the last caller,
/// including failed compilations. No lock spans disk I/O or a compiler call.
struct Compilation {
    src: Box<str>,
    unit: Box<str>,
    name: Box<str>,
    sm: (c_int, c_int),
    fast: bool,
    threads: Option<usize>,
    image: std::sync::OnceLock<Result<Vec<u8>, String>>,
    published: std::sync::OnceLock<()>,
}

impl Compilation {
    fn join(src: &str, unit: &str, name: &str, sm: (c_int, c_int), fast: bool, threads: Option<usize>) -> std::sync::Arc<Self> {
        use std::sync::{Arc, Weak};
        static ACTIVE: Mutex<Vec<Weak<Compilation>>> = Mutex::new(Vec::new());
        let mut jobs = ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
        jobs.retain(|job| job.strong_count() != 0);
        for job in jobs.iter().filter_map(Weak::upgrade) {
            if job.name.as_ref() == name
                && job.sm == sm
                && job.fast == fast
                && job.threads == threads
                && job.unit.as_ref() == unit
                && job.src.as_ref() == src
            {
                return job;
            }
        }
        let job = Arc::new(Self {
            src: src.into(),
            unit: unit.into(),
            name: name.into(),
            sm,
            fast,
            threads,
            image: Default::default(),
            published: Default::default(),
        });
        jobs.push(Arc::downgrade(&job));
        job
    }
}

/// The primary context must already be current. Also used during backend construction, before
/// there is a `CudaBackend` to bind it. `tag` distinguishes compilation options such as fast math.
fn cached_module_current(cu: &Cu, sm: (c_int, c_int), src: &str, tag: &str, unit: &str, fast: bool) -> Result<*mut c_void> {
    let load = |image: &[u8]| -> Result<*mut c_void> {
        let mut module = std::ptr::null_mut();
        check(
            cu,
            unsafe { cu.cuModuleLoadData(&mut module, image.as_ptr() as *const c_void) },
            "cuModuleLoadData",
        )?;
        Ok(module)
    };
    let dir = match std::env::var("OXINFER_KERNEL_CACHE") {
        Ok(v) if v == "0" => None,
        Ok(v) => Some(std::path::PathBuf::from(v)),
        // (The library's own tests: a directory of theirs, not the user's.)
        #[cfg(test)]
        Err(_) => Some(crate::snapshot::test_kernel_dir()),
        #[cfg(not(test))]
        Err(_) => std::env::var("HOME")
            .ok()
            .map(|h| std::path::Path::new(&h).join(".cache").join("oxinfer").join("kernels")),
    };
    let threads = std::env::var("OXINFER_NVRTC_THREADS")
        .ok()
        .and_then(|v| nvrtc_threads(&v, std::thread::available_parallelism().ok()?.get()));
    let name = module_name(tag, sm, threads);
    if let Some(d) = &dir
        && let Ok(f) = std::fs::read(d.join(&name))
        && let Some(image) = cached_image(&f, src)
        && let Ok(m) = load(image)
    {
        return Ok(m);
    }
    let job = Compilation::join(src, unit, &name, sm, fast, threads);
    let img = job
        .image
        .get_or_init(|| nvrtc_image_as(src, unit, sm, fast, threads).map_err(|e| format!("{e:#}")))
        .as_ref()
        .map_err(|e| anyhow!("{e}"))?;
    let module = load(img)?;
    if let Some(d) = &dir {
        job.published.get_or_init(|| {
            let mut f = Vec::with_capacity(8 + src.len() + img.len());
            f.extend_from_slice(&(src.len() as u64).to_le_bytes());
            f.extend_from_slice(src.as_bytes());
            f.extend_from_slice(img);
            let _ = write_kernel_cache(d, &name, &f);
        });
    }
    Ok(module)
}

/// `[source length, u64][source][image]`. Match the whole source, including the defines for this
/// device, without trusting a length from the file. Both CUBIN and PTX are saved with a final NUL.
fn cached_image<'a>(f: &'a [u8], src: &str) -> Option<&'a [u8]> {
    let image = f.strip_prefix(&(src.len() as u64).to_le_bytes())?.strip_prefix(src.as_bytes())?;
    (image.len() > 1 && image.last() == Some(&0)).then_some(image)
}

/// Writes `bytes` as `dir/name` for [`CudaBackend::cached_module_as`] so that a reader sees
/// either no file or a whole one: written under a temporary name of its own (the process, the
/// thread, a counter of the process: two threads or processes compiling the same module never
/// share one), then renamed over `name` (atomic on one file system: the last writer wins, both
/// wrote the same bytes).
fn write_kernel_cache(dir: &std::path::Path, name: &str, bytes: &[u8]) -> std::io::Result<()> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    std::fs::create_dir_all(dir)?;
    let tmp = dir.join(format!(
        ".{name}.{}.{:?}.{}.tmp",
        std::process::id(),
        std::thread::current().id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let r = std::fs::write(&tmp, bytes).and_then(|()| std::fs::rename(&tmp, dir.join(name)));
    if r.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    r
}

#[cfg(test)]
mod kernel_cache_tests {
    #[test]
    fn overlapping_backends_share_only_identical_compilations() {
        use super::Compilation;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::{Arc, Barrier};
        let make = || Compilation::join("test", "unit.cu", "probe", (9, 0), true, None);
        let one = make();
        for other in [
            Compilation::join("TEST", "unit.cu", "probe", (9, 0), true, None),
            Compilation::join("test", "unit.cu", "probe", (8, 0), true, None),
            Compilation::join("test", "unit.cu", "probe", (9, 0), false, None),
            Compilation::join("test", "unit.cu", "probe", (9, 0), true, Some(4)),
            Compilation::join("test", "other.cu", "probe", (9, 0), true, None),
        ] {
            assert!(!Arc::ptr_eq(&one, &other));
        }
        let start = Barrier::new(8);
        let calls = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| {
                    start.wait();
                    let job = make();
                    assert!(Arc::ptr_eq(&one, &job));
                    let image = job.image.get_or_init(|| {
                        calls.fetch_add(1, Ordering::Relaxed);
                        Ok(vec![1, 2, 3])
                    });
                    assert_eq!(image.as_ref().unwrap(), &[1, 2, 3]);
                });
            }
        });
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        let weak = Arc::downgrade(&one);
        drop(one);
        assert!(weak.upgrade().is_none());
        assert!(make().image.get().is_none());
    }

    #[test]
    fn auto_warmup_skips_singletons() {
        let ids = vec![20, 8, 30, 12, 12, 23, 8, 8, 30, 12, 8, 14];
        let mut all = ids.clone();
        super::gg_prepare_formats(&mut all, false);
        assert_eq!(all, [8, 12, 14, 20, 23, 30]);
        let mut repeated = ids;
        super::gg_prepare_formats(&mut repeated, true);
        assert_eq!(repeated, [8, 12, 30]);
        super::gg_prepare_formats(&mut repeated, true);
        assert!(repeated.is_empty());
        let mut mixed = vec![8, 23, 22, 21, 16, 11, 8, 23, 22, 21, 16, 17];
        super::gg_prepare_formats(&mut mixed, true);
        assert_eq!(mixed, [16, 22, 8, 21, 23]);
    }

    #[test]
    fn gguf_compilers_are_bounded_by_cpus_and_headroom() {
        use super::gg_compile_workers;
        let room = Some(16 << 30);
        assert_eq!(gg_compile_workers(0, 64, 1, room), 0);
        assert_eq!(gg_compile_workers(8, 20, 1, room), 8);
        assert_eq!(gg_compile_workers(20, 64, 1, room), 8);
        assert_eq!(gg_compile_workers(8, 20, 2, room), 4);
        assert_eq!(gg_compile_workers(8, 15, 1, room), 4);
        assert_eq!(gg_compile_workers(8, 16, 1, Some(15 << 30)), 4);
        assert_eq!(gg_compile_workers(4, 16, 8, room), 2);
        assert_eq!(gg_compile_workers(4, 8, 8, room), 1);
        assert_eq!(gg_compile_workers(4, 16, 1, Some(3 << 30)), 3);
        assert_eq!(gg_compile_workers(4, 16, 1, None), 0);
    }

    #[test]
    fn split_compiles_get_a_separate_cache_entry() {
        use super::{module_name, nvrtc_threads};
        for value in ["", "bad", "-1", "0", "1"] {
            assert_eq!(nvrtc_threads(value, 32), None);
        }
        assert_eq!(nvrtc_threads("8", 1), None);
        assert_eq!(nvrtc_threads("8", 16), Some(8));
        assert_eq!(nvrtc_threads("8", 4), Some(4));
        assert_eq!(module_name("ggml-{sm}-14", (12, 0), None), "ggml-sm120-14.bin");
        assert_eq!(module_name("ggml-{sm}-14", (12, 1), Some(4)), "ggml-sm121-14-split4.bin");
    }

    #[test]
    fn image_requires_the_whole_source_and_a_terminated_binary() {
        use super::cached_image;

        let src = "#define DPREFETCH 0";
        let mut f = (src.len() as u64).to_le_bytes().to_vec();
        f.extend_from_slice(src.as_bytes());
        f.extend_from_slice(b"image\0");
        assert_eq!(cached_image(&f, src), Some(&b"image\0"[..]));
        assert!(cached_image(&f, "#define DPREFETCH 1").is_none());
        assert!(cached_image(&f, "#define DPREFETCH").is_none());
        for end in 0..f.len() {
            assert!(cached_image(&f[..end], src).is_none());
        }
        f[..8].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(cached_image(&f, src).is_none());
    }

    /// Threads writing the same cache file at once: every write lands, the file is always one
    /// writer's whole contents, and no temporary file is left behind.
    #[test]
    fn concurrent_writes_leave_one_whole_file() {
        let dir = std::env::temp_dir().join(format!("oxinfer-kcache-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let payload = |t: usize| -> Vec<u8> { std::iter::repeat_n(t as u8, 256 * 1024 + t).collect() };
        std::thread::scope(|s| {
            for t in 0..8 {
                let dir = &dir;
                s.spawn(move || {
                    let p = payload(t);
                    for _ in 0..20 {
                        // (Windows refuses to rename over a file another thread has open.)
                        let r = super::write_kernel_cache(dir, "m.bin", &p);
                        if cfg!(unix) {
                            r.unwrap();
                        }
                        let f = std::fs::read(dir.join("m.bin")).unwrap();
                        let w = f[0] as usize;
                        assert!(w < 8 && f == payload(w), "a torn cache file");
                    }
                });
            }
        });
        let names: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().file_name()).collect();
        assert_eq!(names, ["m.bin"], "temporary files left: {names:?}");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

/// Outputs from which `matvec_rows` takes a Q8 or Q4 matrix: a vocabulary's (the LM head after a
/// prompt), not a layer's.
const QUANT_ROWS_MIN: usize = 32768;

/// Dynamic shared memory of `dfattn2_D` (`DFA2_SHM` in `cuda_decode.cu`): f32 staging and f16
/// tiles of 64 keys and values.
pub(crate) const fn dfattn2_shmem(d: usize) -> u32 {
    (2 * 64 * d * 4 + 2 * 64 * (d + 8) * 2) as u32
}

/// Dynamic shared memory of `dfattn_D` and `dfattnx_D` (`DYN` in `dfattn_body`): none up to
/// head dimension 256; at 512 the f16 tiles of 16 keys and values, twice for the split
/// kernel's two halves (the plain one uses half of it).
pub(crate) const fn dfattn_shmem(d: usize) -> u32 {
    if d > 256 { (2 * 2 * 16 * (d + 8) * 2) as u32 } else { 0 }
}

/// `dfattn2`'s heads per block: the largest of 8, 4, 2, 1 dividing the GQA group (`nh / nkv`).
pub(crate) fn dfattn2_heads(nh: usize, nkv: usize) -> u32 {
    let g = nh / nkv.max(1);
    [8, 4, 2, 1].into_iter().find(|&b| g.is_multiple_of(b)).unwrap_or(1) as u32
}

/// [`weight_key`] of each of `ws`, over the thread pool when they are many: each key reads three
/// spans of its matrix, a page fault where a mapped file's page is not in the page table yet
/// (Qwen4-35B-A3B's 30720 expert matrices on an RTX PRO 6000's host: 0.19-0.23 s one after the
/// other, before the routed experts could go up).
fn weight_keys(ws: &[&WeightRef]) -> Vec<Option<WKey>> {
    if ws.len() < 64 {
        return ws.iter().map(|w| weight_key(w)).collect();
    }
    let out: Vec<std::sync::OnceLock<Option<WKey>>> = (0..ws.len()).map(|_| std::sync::OnceLock::new()).collect();
    const CHUNK: usize = 64;
    crate::pool::run(ws.len().div_ceil(CHUNK), &|i| {
        for j in i * CHUNK..((i + 1) * CHUNK).min(ws.len()) {
            let _ = out[j].set(weight_key(ws[j]));
        }
    });
    out.into_iter().map(|k| k.into_inner().flatten()).collect()
}

fn weight_key(w: &WeightRef) -> Option<(usize, usize, u64)> {
    fn sample(b: &[u8], h: &mut u64) {
        let n = b.len();
        for start in [0, n / 2, n.saturating_sub(256)] {
            for &x in &b[start.min(n)..(start + 256).min(n)] {
                *h = (*h ^ x as u64).wrapping_mul(0x100000001b3);
            }
        }
    }
    fn bytes<T>(v: &[T]) -> &[u8] {
        // SAFETY: plain numeric data viewed as bytes.
        unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
    }
    let mut h = 0xcbf29ce484222325u64;
    let (p, n) = match w {
        WeightRef::Bf16(v) => {
            sample(bytes(v), &mut h);
            (v.as_ptr() as usize, v.len() * 2)
        }
        WeightRef::Q8(m) => {
            sample(bytes(&m.q[..]), &mut h);
            sample(bytes(&m.scales[..]), &mut h);
            (m.q.as_ptr() as usize, m.q.len())
        }
        WeightRef::Q4(m) => {
            sample(&m.q[..], &mut h);
            sample(bytes(&m.scales[..]), &mut h);
            if let Some(o) = &m.offsets {
                sample(bytes(&o.v[..]), &mut h);
            }
            (m.q.as_ptr() as usize, m.q.len())
        }
        WeightRef::Gguf(m) => {
            // (The format and a tensor-wide factor too: the same bytes read otherwise.)
            sample(&m.data[..], &mut h);
            h = (h ^ m.kind.id() as u64).wrapping_mul(0x100000001b3);
            if let Some(bs) = &m.block_scales {
                sample(bytes(&bs.s[..]), &mut h);
                if let Some(e) = &bs.e8m0 {
                    sample(&e[..], &mut h);
                }
            }
            (m.data.as_ptr() as usize, m.data.len())
        }
    };
    Some((p, n, h))
}

fn check(cu: &Cu, rc: c_int, what: &str) -> Result<()> {
    if rc == 0 {
        return Ok(());
    }
    let mut s: *const c_char = std::ptr::null();
    let text = match unsafe { cu.cuGetErrorString(rc, &mut s) } {
        Some(0) if !s.is_null() => unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned(),
        _ => format!("error {rc}"),
    };
    Err(anyhow!("{what}: {text}"))
}

/// A device weight, freed when its model drops it (with the context to make current for that);
/// or, with the host ranges it reads (`3`, [`CudaBackend::view_weight`]), a view of the host's
/// memory, whose pages are unlocked instead. The UNet plan checks once whether a bf16
/// matrix fits exactly in one f16 plane (`5`), tied to this upload even as adapters change.
struct CudaWeightBox(
    CudaWeight,
    std::sync::Arc<Cu>,
    *mut c_void,
    Option<Vec<(usize, usize)>>,
    u64,
    std::sync::OnceLock<bool>,
);
unsafe impl Send for CudaWeightBox {}
unsafe impl Sync for CudaWeightBox {}

impl Drop for CudaWeightBox {
    fn drop(&mut self) {
        if let Some(ranges) = &self.3 {
            if let Some(be) = crate::gpu::installed().and_then(|b| b.as_any()?.downcast_ref::<CudaBackend>()) {
                be.unpin_ranges(ranges);
            }
            // (A view's own device allocation: FP8 scales copied, `4`.)
            if self.4 != 0 && unsafe { self.1.cuCtxSetCurrent(self.2) } == 0 {
                mem_free(&self.1, self.4);
            }
            return;
        }
        if unsafe { self.1.cuCtxSetCurrent(self.2) } != 0 {
            return;
        }
        for p in [self.0.data, self.0.scales, self.0.offsets] {
            if p != 0 {
                mem_free(&self.1, p);
            }
        }
    }
}

impl CudaBackend {
    /// [`Backend::attention`], with an optional rank-one score bias (per query, per key; see
    /// [`Backend::attention_bias`]).
    #[allow(clippy::too_many_arguments)]
    fn attention_with(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        tq: usize,
        tk: usize,
        heads: usize,
        dh: usize,
        causal: bool,
        bias: Option<(&[f32], &[f32])>,
        out: &mut [f32],
    ) -> bool {
        let d = heads * dh;
        if !self.bind() {
            return false;
        }
        if q.len() < tq * d || k.len() < tk * d || v.len() < tk * d || out.len() < tq * d || tq == 0 || tk == 0 {
            return false;
        }
        let (dhp, dho, tkp, tqp) = (
            dh.next_multiple_of(32),
            dh.next_multiple_of(64),
            tk.next_multiple_of(64),
            tq.next_multiple_of(64),
        );
        // Per-head operands, zero padded (padding contributes nothing to any product).
        let mut qh = vec![0f32; heads * tqp * dhp];
        let mut kh = vec![0f32; heads * tkp * dhp];
        let mut vt = vec![0f32; heads * dho * tkp];
        for h in 0..heads {
            for i in 0..tq {
                qh[(h * tqp + i) * dhp..][..dh].copy_from_slice(&q[i * d + h * dh..][..dh]);
            }
            for j in 0..tk {
                kh[(h * tkp + j) * dhp..][..dh].copy_from_slice(&k[j * d + h * dh..][..dh]);
                for c in 0..dh {
                    vt[(h * dho + c) * tkp + j] = v[j * d + h * dh + c];
                }
            }
        }
        let mut st = self.staging.lock().unwrap();
        let st = &mut *st;
        // The bias factors ride behind the queries: `[tqp]` per query, then `[tkp]` per key.
        let ok = self.grow(&mut st.aq, (qh.len() + tqp + tkp) * 4)
            && self.grow(&mut st.ak, kh.len() * 4)
            && self.grow(&mut st.av, vt.len() * 4)
            && self.grow(&mut st.asc, tqp * tkp * 4)
            && self.grow(&mut st.ao, heads * tqp * dho * 4);
        if !ok {
            return false;
        }
        let t0 = Instant::now();
        if !self.htod(st.aq.0, &qh) || !self.htod(st.ak.0, &kh) || !self.htod(st.av.0, &vt) {
            return false;
        }
        let bias_at = st.aq.0 + (qh.len() * 4) as u64;
        if let Some((qb, kb)) = bias {
            let mut b = vec![0f32; tqp + tkp];
            b[..tq].copy_from_slice(qb);
            b[tqp..tqp + tk].copy_from_slice(kb);
            if causal || !self.htod(bias_at, &b) {
                return false;
            }
        }
        let t1 = Instant::now();
        let (mut cols, mut ld, mut scale, mut causal_u) = (tk as u32, tkp as u32, 1.0 / (dh as f32).sqrt(), causal as u32);
        for h in 0..heads {
            // Scores: keys as the "weights" ([tkp, dhp]), queries as the input.
            let (mut w, mut un, mut x, mut y) = (
                st.ak.0 + (h * tkp * dhp * 4) as u64,
                0u64,
                st.aq.0 + (h * tqp * dhp * 4) as u64,
                st.asc.0,
            );
            let (mut no, mut ni) = (tkp as u32, dhp as u32);
            let mut p: [*mut c_void; 6] = [
                &mut w as *mut u64 as *mut c_void,
                &mut un as *mut u64 as *mut c_void,
                &mut x as *mut u64 as *mut c_void,
                &mut y as *mut u64 as *mut c_void,
                &mut no as *mut u32 as *mut c_void,
                &mut ni as *mut u32 as *mut c_void,
            ];
            if !self.launch(self.aux_funcs[0], ((tkp / TILE) as u32, (tqp / TILE) as u32), 256, &mut p) {
                return false;
            }
            let mut sp = st.asc.0;
            let launched = if bias.is_some() {
                let (mut qbp, mut kbp) = (bias_at, bias_at + (tqp * 4) as u64);
                let mut ps: [*mut c_void; 6] = [
                    &mut sp as *mut u64 as *mut c_void,
                    &mut cols as *mut u32 as *mut c_void,
                    &mut ld as *mut u32 as *mut c_void,
                    &mut scale as *mut f32 as *mut c_void,
                    &mut qbp as *mut u64 as *mut c_void,
                    &mut kbp as *mut u64 as *mut c_void,
                ];
                self.launch(self.aux_funcs[4], (tqp as u32, 1), 32, &mut ps)
            } else {
                let mut ps: [*mut c_void; 5] = [
                    &mut sp as *mut u64 as *mut c_void,
                    &mut cols as *mut u32 as *mut c_void,
                    &mut ld as *mut u32 as *mut c_void,
                    &mut scale as *mut f32 as *mut c_void,
                    &mut causal_u as *mut u32 as *mut c_void,
                ];
                self.launch(self.aux_funcs[3], (tqp as u32, 1), 32, &mut ps)
            };
            if !launched {
                return false;
            }
            // Output: transposed values as the "weights" ([dho, tkp]), probabilities as the input.
            let (mut w, mut x, mut y) = (st.av.0 + (h * dho * tkp * 4) as u64, st.asc.0, st.ao.0 + (h * tqp * dho * 4) as u64);
            let (mut no, mut ni) = (dho as u32, tkp as u32);
            let mut p: [*mut c_void; 6] = [
                &mut w as *mut u64 as *mut c_void,
                &mut un as *mut u64 as *mut c_void,
                &mut x as *mut u64 as *mut c_void,
                &mut y as *mut u64 as *mut c_void,
                &mut no as *mut u32 as *mut c_void,
                &mut ni as *mut u32 as *mut c_void,
            ];
            if !self.launch(self.aux_funcs[0], ((dho / TILE) as u32, (tqp / TILE) as u32), 256, &mut p) {
                return false;
            }
        }
        if unsafe { self.cu.cuCtxSynchronize() } != 0 {
            return false;
        }
        let t2 = Instant::now();
        let mut o = vec![0f32; heads * tqp * dho];
        if !self.dtoh(&mut o, st.ao.0) {
            return false;
        }
        for h in 0..heads {
            for i in 0..tq {
                out[i * d + h * dh..][..dh].copy_from_slice(&o[(h * tqp + i) * dho..][..dh]);
            }
        }
        self.stats.calls.fetch_add(1, Ordering::Relaxed);
        self.stats.copy_in_ns.fetch_add((t1 - t0).as_nanos() as u64, Ordering::Relaxed);
        self.stats.gpu_ns.fetch_add((t2 - t1).as_nanos() as u64, Ordering::Relaxed);
        self.stats.copy_out_ns.fetch_add(t2.elapsed().as_nanos() as u64, Ordering::Relaxed);
        true
    }
}

impl CudaBackend {
    /// Use the same rows per warp as the full module. Native Q8/Q4 and
    /// packed MXFP4 always use the single-row kernels.
    fn row_kernels(&self, id: u32, defs: &str, kind: crate::ggml::GgmlType) -> Option<RowKernels> {
        let rows = if kind == crate::ggml::GgmlType::BF16 {
            mv_rows(kind, self.integrated)
        } else {
            0
        };
        let module = self
            .gg_module(id, rows, defs, true)
            .inspect_err(|e| eprintln!("[cuda: no row kernels for format {id} ({e})]"))
            .ok()?;
        let get = |op: &str| self.module_kernel(module, &format!("{op}_{id}"));
        let threads = mv_threads(self.integrated);
        let packed = |op: &str| {
            if self.sm == (12, 1) && defs.contains("PACKED_MXFP4") {
                get(op).unwrap_or(std::ptr::null_mut())
            } else {
                std::ptr::null_mut()
            }
        };
        Some(RowKernels {
            mv: get("mv")?,
            mvp: get("mvp")?,
            mvft: get("mvft")?,
            mvj: get("mvj")?,
            mvj4: packed("mvj4"),
            mvj4t16: packed("mvj4t16"),
            mvjr: get("mvjr")?,
            mv_threads: threads,
            mv_block: threads / 32 * rows.max(1),
            mvp_block: threads / 32 * rows.max(1),
            mvft_on: mvft_kind(kind, self.integrated),
        })
    }

    /// The kernels of [`Backend::matvec_packed`]: `K_OQ4`'s compiled with `PACKED_MXFP4`
    /// (`inkling_cuda.cu`), once.
    fn packed_kernels(&self) -> Option<RowKernels> {
        *self
            .packed_rows
            .get_or_init(|| self.row_kernels(201, "#define PACKED_MXFP4 1\n", crate::ggml::GgmlType::F32))
    }

    /// Q8 and symmetric Q4 decode products only need the row entry
    /// points. On Turing the full module needs instructions from
    /// Ampere, so use the row kernels even after a failed graph load.
    fn quant_row_kernels(&self, i: usize) -> Option<RowKernels> {
        let (id, name, defs) = Self::QUANT_FORMATS[i];
        if self.sm != (7, 5) && (!self.host_rows || self.sm != (12, 1) || self.gg.get(&id)?.get().is_some()) {
            return self.native_gg_kernels(id, name, defs).map(RowKernels::from);
        }
        *self.quant_rows[i].get_or_init(|| self.row_kernels(id, defs, crate::ggml::GgmlType::F32))
    }

    /// Reuse a full BF16 module where present. Keep the full module for
    /// matvecs configured with `MV_ROWS` except on Turing.
    fn bf16_row_kernels(&self) -> Option<RowKernels> {
        use crate::ggml::GgmlType::BF16;
        if self.sm != (7, 5) && (mv_rows(BF16, self.integrated) != 0 || self.gg.get(&BF16.id())?.get().is_some()) {
            return self.gg_kernels(BF16).map(RowKernels::from);
        }
        *self.bf16_rows.get_or_init(|| self.row_kernels(BF16.id(), "", BF16))
    }
}

/// Positions and rows a block of [`INDEX_SRC`]'s kernel scores.
const INDEX_TP: usize = 32;
const INDEX_TR: usize = 8;

/// The scores of an indexer's rows over cached keys ([`Backend::index_scores`]): a thread a
/// (row, position), a block [`INDEX_TR`] rows by [`INDEX_TP`] positions with the keys and
/// the queries of the block in shared memory.
///
/// Every operation is the host's, in the host's order (`kernels::dot`: eight lanes, lane
/// `l` the products of elements `l`, `l + 8`, .. added in order from 0, the lanes then
/// added in order, then the elements past the last whole eight; a product and a sum are
/// two roundings, `__fmul_rn` and `__fadd_rn`, which the compiler does not fuse), and the
/// module is compiled without `--use_fast_math`, so a score has the host's bits.
const INDEX_SRC: &str = r#"
typedef unsigned int u32;
typedef unsigned long long u64;
#define TP 32
#define TR 8
template<bool wide, u32 heads>
__device__ __forceinline__ void score_tile(const float* q, const float* w, const float* keys, float* out,
                                            const u32* counts, u32 dim, u32 nin, u32 n, u64 stride, float* sh) {
    // Mistral 5 has four or eight heads. Keep the generic path for
    // any other shape, including widths with a tail of fewer than eight.
    constexpr u32 group = heads ? 4 : 1;
    const u32 ni = heads ? heads : nin;
    // Make the 16 iterations of the dot product known at compile time on Mistral 5.
    const u32 d = wide ? 128 : dim;
    float* sk = sh;
    float* sq = sh + TP * d;
    // Adjacent blocks reuse the same keys across groups of queries. The keys can be much
    // larger than the cache, the queries of a whole launch fit.
    const u64 tile = (u64)blockIdx.y * gridDim.x + blockIdx.x;
    u32 p0 = (tile / gridDim.y) * TP, r0 = (tile % gridDim.y) * TR;
    u32 nr = n - r0 < TR ? n - r0 : TR;
    u32 top = 0;
    for (u32 j = 0; j < nr; j++) top = counts[r0 + j] > top ? counts[r0 + j] : top;
    if (p0 >= top) return;
    u32 np = top - p0 < TP ? top - p0 : TP;
    // In a warp all 32 threads read the same column of 32 keys. At width 128 these
    // accesses all hit the same shared memory bank. XOR by the key
    // number in units of one load. A float4 stays together and each
    // group of eight lanes covers all 32 banks.
    constexpr bool vectors = __CUDA_ARCH__ == 1210 && heads != 0;
    constexpr u32 width = vectors ? 4 : 1;
    if (vectors && !(((u64)q | (u64)keys) & 15u)) {
        // Whole float4s across the host mapping too. With d = 128, XOR
        // the float4 index by the key number, as in the scalar copy below.
        for (u32 i = threadIdx.x; i < np * 32; i += blockDim.x)
            ((float4*)sk)[i ^ (i >> 5)] = ((const float4*)keys)[(u64)p0 * 32 + i];
        for (u32 i = threadIdx.x; i < nr * ni * 32; i += blockDim.x)
            ((float4*)sq)[i] = ((const float4*)q)[(u64)r0 * ni * 32 + i];
    } else {
        for (u32 i = threadIdx.x; i < np * d; i += blockDim.x) {
            u32 col = wide ? i ^ ((i >> 7) * width) : i;
            sk[col] = keys[(u64)p0 * d + i];
        }
        for (u32 i = threadIdx.x; i < nr * ni * d; i += blockDim.x) sq[i] = q[(u64)r0 * ni * d + i];
    }
    __syncthreads();
    u32 j = threadIdx.x / TP, pp = threadIdx.x % TP;
    if (j >= nr || pp >= np) return;
    u32 r = r0 + j, p = p0 + pp;
    if (p >= counts[r]) return;
    const float* key = sk + pp * d;
    float o = 0.f;
    u32 chunks = d / 8;
    // All heads of a row see the same key. Read each element once
    // from shared memory for four independent dot products.
    for (u32 h = 0; h < ni; h += group) {
        const float* qh = sq + (j * ni + h) * d;
        float a[group][8] = {};
        if constexpr (vectors) {
            // Read four adjacent elements of each shared row at once.
            // Keep the eight dot-product accumulators independent.
            #pragma unroll 4
            for (u32 i = 0; i < 16; i++) {
                #pragma unroll
                for (u32 lane = 0; lane < 8; lane += 4) {
                    u32 col = i * 8 + lane;
                    float4 k4 = *(const float4*)(key + (col ^ (pp * 4)));
                    float kv[4] = {k4.x, k4.y, k4.z, k4.w};
                    #pragma unroll
                    for (u32 g = 0; g < group; g++) {
                        float4 q4 = *(const float4*)(qh + g * d + col);
                        float qv[4] = {q4.x, q4.y, q4.z, q4.w};
                        #pragma unroll
                        for (u32 l = 0; l < 4; l++)
                            a[g][lane + l] = __fadd_rn(a[g][lane + l], __fmul_rn(qv[l], kv[l]));
                    }
                }
            }
        } else {
            for (u32 i = 0; i < chunks; i++) {
                #pragma unroll
                for (u32 lane = 0; lane < 8; lane++) {
                    u32 col = i * 8 + lane;
                    float v = key[wide ? col ^ pp : col];
                    #pragma unroll
                    for (u32 g = 0; g < group; g++) {
                        a[g][lane] = __fadd_rn(a[g][lane], __fmul_rn(qh[g * d + col], v));
                    }
                }
            }
        }
        #pragma unroll
        for (u32 g = 0; g < group; g++) {
            float s = 0.f;
            #pragma unroll
            for (u32 lane = 0; lane < 8; lane++) s = __fadd_rn(s, a[g][lane]);
            for (u32 i = chunks * 8; i < d; i++) s = __fadd_rn(s, __fmul_rn(qh[g * d + i], key[i]));
            // A NaN gives 0, as on the host. Keep the heads in order.
            float m = s > 0.f ? s : 0.f;
            o = __fadd_rn(o, __fmul_rn(w[r * ni + h + g], m));
        }
    }
    out[(u64)r * stride + p] = o;
}
extern "C" __global__ void index_scores(const float* q, const float* w, const float* keys, float* out,
                                        const u32* counts, u32 d, u32 ni, u32 n, u64 stride) {
    extern __shared__ float4 storage[];
    float* sh = (float*)storage;
    if (d == 128 && ni == 4) score_tile<true, 4>(q, w, keys, out, counts, d, ni, n, stride, sh);
    else if (d == 128 && ni == 8) score_tile<true, 8>(q, w, keys, out, counts, d, ni, n, stride, sh);
    else if (d == 128) score_tile<true, 0>(q, w, keys, out, counts, d, ni, n, stride, sh);
    else score_tile<false, 0>(q, w, keys, out, counts, d, ni, n, stride, sh);
}
"#;

impl CudaBackend {
    /// [`INDEX_SRC`]'s kernel, compiled once (None where it does not compile).
    fn index_kernel(&self) -> Option<*mut c_void> {
        let f = *self.index.get_or_init(|| {
            let Ok(module) = self.cached_module_as(INDEX_SRC, "index-{sm}", "index.cu", false) else {
                return 0;
            };
            let mut f = std::ptr::null_mut();
            // SAFETY: a module of this context, a name of its source.
            match unsafe { self.cu.cuModuleGetFunction(&mut f, module, c"index_scores".as_ptr()) } {
                0 => f as usize,
                _ => 0,
            }
        });
        (f != 0).then_some(f as *mut c_void)
    }
}

/// The multiple a ggml matrix's row length must be of for the matvec kernels to read it
/// where the host has it ([`Backend::matvec_inplace`]): the formats whose rows come through
/// shared memory on this device ([`mv_stage`]) are read a superblock of 256 values at a
/// time, the others a block of the format (32 values at least).
fn inplace_cols(kind: crate::ggml::GgmlType) -> usize {
    if mv_stage(kind, integrated()) {
        256
    } else {
        kind.block_size().max(32)
    }
}

/// One product of [`CudaBackend::rows_in_place`]: `y[t][n_out] = W x[t]`, `W` (`w`'s
/// pointers) in the host's memory `mem`.
struct HostJob<'a> {
    w: Wg,
    mem: [&'a [u8]; 2],
    n_out: usize,
    n_in: usize,
    t: usize,
    x: &'a [f32],
    y: &'a mut [f32],
}

impl CudaBackend {
    /// The products of `jobs` on the matvec kernels `k`, their weights, inputs and results the
    /// host's own memory ([`Self::host_rows`]'s device), each row of each product computed alone.
    ///
    /// A matrix's pages are locked in memory before its first product ([`pin_span`]), which
    /// also reads them in. They are a mapped file's, which the system takes back when it
    /// wants memory, and the device does not see that happen: with another file being read
    /// beside a 16,384-token prompt of Mistral 5 Nano, the logits after it were 0.36 from a
    /// quiet run's (KL 8e-4), and the same bytes once the pages were locked
    /// (docs/mistral-5.md). Where a lock is refused the matrix and every later one are the
    /// host's ([`Backend::takes_packed`] then says so), and so are they once the pages locked
    /// would leave the system less than its reserve ([`lock_room`]).
    ///
    /// One launch for the lot where the jobs are one shape (a mixture's experts): a table
    /// entry a job on the format's sweep (`mvj_K`), or a row on its one-row matvec
    /// (`mvjr_K`); else a launch a job.
    fn rows_in_place(
        &self,
        k: RowKernels,
        jobs: &mut [HostJob],
        packed: bool,
        activation: &mut Option<crate::mistral5::ExpertActivation<'_>>,
    ) -> bool {
        let fits = |j: &HostJob| {
            let limit = if packed { self.packed_rows_max(j.n_out, j.n_in) } else { ROWS_MAX };
            (1..=limit).contains(&j.t)
                // Packed and GGUF sweeps read each input as float4.
                && j.n_in > 0
                && (j.x.as_ptr() as usize).is_multiple_of(16)
                && j.x.len() >= j.t * j.n_in
                && j.y.len() >= j.t * j.n_out
                && (1..=HOST_ROWS_MAX).contains(&(j.t * j.n_out))
        };
        if jobs.is_empty() || !jobs.iter().all(fits) {
            return false;
        }
        let t_rows = Instant::now();
        if !self.pin_once(jobs) {
            return false;
        }
        /// `PkJob` in `inkling_cuda.cu`.
        #[repr(C)]
        struct PkJob {
            w: Wg,
            x: u64,
            y: u64,
            nt: u64,
        }
        for j in jobs.iter_mut() {
            // (Every page of a result the host's own: one float a page written back.)
            let y = &mut j.y[..j.t * j.n_out];
            let last = y.len() - 1;
            for i in (0..y.len()).step_by(1024).chain([last]) {
                // SAFETY: inside `y`, held exclusively.
                unsafe { std::ptr::write_volatile(&mut y[i], std::ptr::read_volatile(&y[i])) };
            }
        }
        let sweep = k.mvft_on && !k.mvft.is_null() && decode::mvqt_on();
        let (ni, no, zero) = (jobs[0].n_in as u32, jobs[0].n_out as u32, 0u32);
        let one_shape = jobs.iter().all(|j| (j.n_in as u32, j.n_out as u32) == (ni, no));
        // The shared input tile needs all eight warps at the barrier.
        // Keep the pairwise sweep for smaller batches and partial tiles.
        let four = sweep
            && packed
            && one_shape
            && !k.mvj4.is_null()
            && k.mv_threads == 256
            && jobs.len() >= 64
            && ni.is_multiple_of(128)
            && no.is_multiple_of(32);
        // A second set of accumulators reduces occupancy. Use it when
        // at least a third of the jobs need a second group of eight.
        let wide = four && !k.mvj4t16.is_null() && jobs.iter().filter(|j| j.t > ROWS_MAX).count() * 3 >= jobs.len();
        let mut table = Vec::with_capacity(jobs.len());
        for j in jobs.iter_mut() {
            let (w, x, y) = (j.w, j.x.as_ptr() as u64, j.y.as_mut_ptr() as u64);
            let step = if !sweep {
                1
            } else if wide {
                16
            } else {
                ROWS_MAX
            };
            for r in (0..j.t).step_by(step) {
                table.push(PkJob {
                    w,
                    x: x + (r * j.n_in * 4) as u64,
                    y: y + (r * j.n_out * 4) as u64,
                    nt: (j.t - r).min(step) as u64,
                });
            }
        }
        let block = if sweep && packed { 2 * k.mv_block } else { k.mv_block };
        let (table_kernel, table_block) = if four {
            (if wide { k.mvj4t16 } else { k.mvj4 }, 4 * k.mv_block)
        } else {
            (if sweep { k.mvj } else { k.mvjr }, block)
        };
        let ok = if one_shape && !table_kernel.is_null() && table.len() <= 65535 {
            let tp = table.as_ptr() as u64;
            self.launch(
                table_kernel,
                (no.div_ceil(table_block), table.len() as u32),
                k.mv_threads,
                &mut [
                    &tp as *const _ as *mut c_void,
                    &ni as *const _ as *mut c_void,
                    &no as *const _ as *mut c_void,
                ],
            )
        } else {
            jobs.iter_mut().all(|j| {
                let (tt, ni, no) = (j.t as u32, j.n_in as u32, j.n_out as u32);
                let (w, x, y) = (j.w, j.x.as_ptr() as u64, j.y.as_mut_ptr() as u64);
                let mut args = vec![
                    &w as *const _ as *mut c_void,
                    &x as *const _ as *mut c_void,
                    &y as *const _ as *mut c_void,
                    &ni as *const _ as *mut c_void,
                    &no as *const _ as *mut c_void,
                    &ni as *const _ as *mut c_void,
                    &no as *const _ as *mut c_void,
                    &zero as *const _ as *mut c_void,
                ];
                if tt > 1 && tt <= ROWS_MAX as u32 && sweep {
                    args.push(&tt as *const _ as *mut c_void);
                    self.launch(k.mvft, (no.div_ceil(block), 1), k.mv_threads, &mut args)
                } else {
                    self.launch(k.mv, (no.div_ceil(k.mv_block), tt), k.mv_threads, &mut args)
                }
            })
        };
        // Finish the CPU work on a disjoint group while the submitted
        // jobs run. On refusal leave the activation for the caller.
        let completed = self.with_device_work(|| {
            ok.then_some(())?;
            if let Some(a) = activation.take() {
                a.finish();
            }
            Some(())
        });
        if completed.is_none() {
            return false;
        }
        self.stats.rows_calls.fetch_add(1, Ordering::Relaxed);
        self.stats.rows_products.fetch_add(jobs.len() as u64, Ordering::Relaxed);
        self.stats.rows_ns.fetch_add(t_rows.elapsed().as_nanos() as u64, Ordering::Relaxed);
        if decode::products_ran() {
            for j in jobs.iter_mut() {
                decode::product_wrong(&mut j.y[..j.t * j.n_out]);
            }
        }
        true
    }

    /// Locks the pages of the matrices of `jobs` that were not seen yet
    /// ([`Self::pin_ranges`]).
    fn pin_once(&self, jobs: &[HostJob]) -> bool {
        let ranges: Vec<(usize, usize)> = jobs
            .iter()
            .flat_map(|j| j.mem.iter().map(|m| (m.as_ptr() as usize, m.len())))
            .collect();
        self.pin_ranges(&ranges, false)
    }

    /// Locks the pages of the memory `ranges` (address, length) that is not locked yet into
    /// memory and brings them in ([`pin_span`]), the ranges that touch as one span. False,
    /// with a line on stderr and the request counted among those left to the host
    /// ([`crate::batch::on_host`]), where the system refuses a lock (`RLIMIT_MEMLOCK`) or the
    /// pages would leave it less than its reserve ([`lock_room`]): no more matrices are read
    /// in place from then on, until locked memory is given back ([`Self::unpin_ranges`]).
    /// A speculative lock (`ahead`) can stop without disabling the
    /// device or charging a fallback to a request it has not served.
    fn pin_ranges(&self, ranges: &[(usize, usize)], ahead: bool) -> bool {
        if self.packed_off.load(Ordering::Relaxed) {
            return false;
        }
        let mut seen = self.packed_seen.lock().unwrap_or_else(|p| p.into_inner());
        let mut new: Vec<(usize, usize)> = ranges
            .iter()
            .copied()
            .filter(|r| r.1 > 0 && !seen.ranges.contains_key(&r.0))
            .collect();
        if new.is_empty() {
            return true;
        }
        new.sort_unstable();
        new.dedup_by_key(|r| r.0);
        let ps = page_size();
        let mut spans: Vec<(usize, usize)> = Vec::with_capacity(new.len());
        for &(at, len) in &new {
            let (a, e) = (at / ps * ps, (at + len).next_multiple_of(ps));
            match spans.last_mut() {
                Some(last) if a <= last.1 => last.1 = last.1.max(e),
                _ => spans.push((a, e)),
            }
        }
        let bytes: u64 = spans.iter().map(|s| (s.1 - s.0) as u64).sum();
        let held = seen.bytes;
        let refused = if lock_cap().is_some_and(|cap| bytes > cap.saturating_sub(held)) {
            Some(format!(
                "{} MB of weights are locked for the device already, as many as OXINFER_CUDA_LOCK_MAX_GB allows",
                held >> 20
            ))
        } else if !lock_room(held, bytes) {
            Some(format!(
                "no memory to lock {} MB more of the weights the device reads in place",
                bytes.div_ceil(1 << 20)
            ))
        } else {
            let mut done = 0;
            let ok = spans.iter().all(|&(a, e)| {
                let ok = pin_span(a, e);
                done += usize::from(ok);
                ok
            });
            if !ok {
                for &(a, e) in &spans[..done] {
                    unpin_span(a, e);
                }
            }
            (!ok).then(|| "the system refuses to lock the weights the device reads in place (RLIMIT_MEMLOCK)".to_string())
        };
        if let Some(why) = refused {
            if ahead {
                return false;
            }
            *self.packed_why.lock().unwrap_or_else(|p| p.into_inner()) = why.clone();
            self.packed_off.store(true, Ordering::Relaxed);
            drop(seen);
            crate::batch::on_host(&why);
            return false;
        }
        seen.bytes += new.iter().map(|r| r.1 as u64).sum::<u64>();
        seen.ranges.extend(new);
        true
    }

    /// Whether matrices read in place are left to the host after a refused lock
    /// ([`Self::pin_ranges`]); this thread's request is then told so, as the one that met
    /// the refusal was ([`crate::batch::on_host`], once a request): the requests after it
    /// run on the host for the same reason and are counted too.
    fn lock_declined(&self) -> bool {
        if !self.packed_off.load(Ordering::Relaxed) {
            return false;
        }
        let why = self.packed_why.lock().unwrap_or_else(|p| p.into_inner()).clone();
        crate::batch::on_host(&why);
        true
    }

    /// Unlocks the pages of the memory `ranges` (address, length) that [`Self::pin_ranges`]
    /// locked and forgets them: a mapping that goes away (another may come at its address).
    /// Matrices are read in place again after a refused lock.
    fn unpin_ranges(&self, ranges: &[(usize, usize)]) {
        let mut seen = self.packed_seen.lock().unwrap_or_else(|p| p.into_inner());
        let ps = page_size();
        let mut any = false;
        for r in ranges {
            if let Some(len) = seen.ranges.remove(&r.0) {
                seen.bytes -= len as u64;
                unpin_span(r.0 / ps * ps, (r.0 + len).next_multiple_of(ps));
                any = true;
            }
        }
        if any {
            self.packed_off.store(false, Ordering::Relaxed);
        }
    }
}

impl Backend for CudaBackend {
    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }
    fn kv_half_copies(&self) -> bool {
        // (As `cuda_decode::kv_half_caches` decides.)
        crate::gpu::kv_half_enabled() && !crate::gpu::exact_attention()
    }
    fn kv_q8_copies(&self) -> bool {
        // (As `cuda_decode::kv_fmts` decides.)
        crate::gpu::kv_q8_enabled() && !crate::gpu::exact_attention()
    }
    fn preload(&self, groups: &[&[WeightRef]]) {
        if self.bind() {
            self.upload_new_gguf(groups);
        }
    }
    fn name(&self) -> &str {
        &self.name
    }

    fn device_memory(&self) -> Option<(u64, u64)> {
        if !self.bind() {
            return None;
        }
        let (mut free, mut total) = (0usize, 0usize);
        if unsafe { self.cu.cuMemGetInfo_v2(&mut free, &mut total) } != 0 {
            return None;
        }
        // (A test's card: what it shows free, not what allocations find.)
        if let Some((seen, _)) = card_free().filter(|_| !plan_room_denied()) {
            return Some((seen.min(free as u64), CARD.load(Ordering::Relaxed)));
        }
        Some((usable_free(free, total) as u64, total as u64))
    }

    fn diagnostics(&self) -> Vec<String> {
        let gb = |b: usize| b as f64 / (1u64 << 30) as f64;
        let (mut free, mut total) = (0usize, 0usize);
        let mem = self.bind() && unsafe { self.cu.cuMemGetInfo_v2(&mut free, &mut total) } == 0;
        let on = |name: &str| std::env::var(name).map_or(true, |v| v != "0");
        vec![
            format!(
                "device: {}; compute capability {}.{}, {} multiprocessors; driver's CUDA version {}.{}",
                if self.device_name.is_empty() {
                    "(unnamed)"
                } else {
                    &self.device_name
                },
                self.sm.0,
                self.sm.1,
                SMS.load(Ordering::Relaxed),
                self.driver / 1000,
                self.driver % 1000 / 10
            ),
            format!(
                "memory: {}{}; {}",
                if mem {
                    format!("{:.1} GiB, {:.1} GiB free now", gb(total), gb(free))
                } else {
                    "not read".to_string()
                },
                if integrated() {
                    " (shared with the host: the kernels read the host's weights and states in place)"
                } else {
                    " (the card's own: weights, caches and states are copied to it)"
                },
                if HOST_PAGES.load(Ordering::Relaxed) {
                    "pageable host memory through the host's page tables"
                } else {
                    "host memory by copies"
                }
            ),
            format!(
                "decode: graphs {}; int8 matvecs {} (experts {}), swept over a step's tokens {}",
                if on("OXINFER_CUDA_GRAPH") { "on" } else { "off" },
                if on("OXINFER_CUDA_MVQ") { "on" } else { "off" },
                if on("OXINFER_CUDA_MVXQ") { "on" } else { "off" },
                if on("OXINFER_CUDA_MVQT") { "on" } else { "off" },
            ),
        ]
    }

    fn measure_bandwidth(&self) -> Option<f64> {
        let (free, _) = self.device_memory()?;
        // Two buffers of 256 MB (less when the device has little to spare): far beyond any cache.
        let bytes = (256usize << 20).min(free as usize / 8) & !0xfff;
        if bytes < 32 << 20 {
            return None;
        }
        let (mut a, mut b) = (0u64, 0u64);
        // SAFETY: the context is current (`device_memory` bound it); the buffers are this
        // function's own, freed before it returns, and every copy stays within them.
        unsafe {
            if self.cu.cuMemAlloc_v2(&mut a, bytes) != 0 {
                return None;
            }
            if self.cu.cuMemAlloc_v2(&mut b, bytes) != 0 {
                mem_free(&self.cu, a);
                return None;
            }
            const REPS: usize = 16;
            let mut best = 0f64;
            let ok = self.cu.cuMemsetD8_v2(a, 1, bytes) == 0 && self.cu.cuCtxSynchronize() == 0;
            // (The first round warms the device's clocks and is not counted.)
            for round in 0..4 {
                if !ok {
                    break;
                }
                let t0 = Instant::now();
                let copied = (0..REPS).all(|i| {
                    let (s, d) = if i % 2 == 0 { (a, b) } else { (b, a) };
                    self.cu.cuMemcpyDtoD_v2(d, s, bytes) == 0
                });
                if !copied || self.cu.cuCtxSynchronize() != 0 {
                    break;
                }
                let s = t0.elapsed().as_secs_f64();
                if round > 0 && s > 0.0 {
                    best = best.max(2.0 * (bytes * REPS) as f64 / s / 1e9);
                }
            }
            mem_free(&self.cu, a);
            mem_free(&self.cu, b);
            (best > 0.0).then_some(best)
        }
    }

    fn stats(&self) -> Option<String> {
        let n = self.stats.calls.load(Ordering::Relaxed);
        let rows = self.stats.rows_calls.load(Ordering::Relaxed);
        let rows = (rows > 0).then(|| {
            format!(
                "{rows} submissions of {} matrix-vector products: {:.1} ms",
                self.stats.rows_products.load(Ordering::Relaxed),
                self.stats.rows_ns.load(Ordering::Relaxed) as f64 / 1e6
            )
        });
        let parts: Vec<String> = [
            rows,
            flux::report(),
            flux::unet::report(),
            flux::cohere::report(),
            flux::ltx::report(),
            flux::magi2::report(),
            flux::ltx::voc::report(),
            crate::cuda_vae::ltx::report(),
            match VIEW_BYTES.load(Ordering::Relaxed) {
                0 => None,
                b => Some(format!("{} MB of weights read in place (no device copy)", b >> 20)),
            },
        ]
        .into_iter()
        .flatten()
        .collect();
        let passes = (!parts.is_empty()).then(|| parts.join("\n  "));
        if n == 0 {
            return passes;
        }
        let ms = |a: &AtomicU64| a.load(Ordering::Relaxed) as f64 / 1e6;
        let ops = format!(
            "{n} launches: copy-in {:.1} ms, gpu {:.1} ms, copy-out {:.1} ms",
            ms(&self.stats.copy_in_ns),
            ms(&self.stats.gpu_ns),
            ms(&self.stats.copy_out_ns)
        );
        Some(match passes {
            Some(p) => format!("{ops}\n  {p}"),
            None => ops,
        })
    }

    fn flux_session(&'static self) -> Option<Box<dyn crate::gpu::dit::FluxSession>> {
        flux::CudaFlux::new(self).map(|s| Box::new(s) as Box<dyn crate::gpu::dit::FluxSession>)
    }

    fn flux_session_masks(&self) -> bool {
        true
    }

    fn sd3_session(&'static self) -> Option<Box<dyn crate::gpu::dit::Sd3Session>> {
        flux::CudaFlux::new(self).map(|s| Box::new(s) as Box<dyn crate::gpu::dit::Sd3Session>)
    }

    fn clip_session(&'static self) -> Option<Box<dyn crate::gpu::dit::ClipSession>> {
        if crate::gpu::exact() || crate::sd::ops::gpu_check::on() {
            return None;
        }
        flux::unet::CudaUnet::new(self).map(|s| Box::new(s) as Box<dyn crate::gpu::dit::ClipSession>)
    }

    fn unet_session(&'static self) -> Option<Box<dyn crate::gpu::unet::Session>> {
        if std::env::var("OXINFER_SD_UNET_GPU").is_ok_and(|v| v == "0") {
            return None;
        }
        flux::unet::CudaUnet::new(self).map(|s| Box::new(s) as Box<dyn crate::gpu::unet::Session>)
    }

    fn ltx_voc_session(&'static self) -> Option<Box<dyn crate::gpu::dit::LtxVocSession>> {
        flux::ltx::voc::CudaLtxVoc::new(self).map(|s| Box::new(s) as Box<dyn crate::gpu::dit::LtxVocSession>)
    }

    fn ltx_vae_session(&'static self) -> Option<Box<dyn crate::gpu::dit::LtxVaeSession>> {
        crate::cuda_vae::ltx::session()
    }

    fn ltx_session(&'static self) -> Option<Box<dyn crate::gpu::dit::LtxSession>> {
        flux::ltx::CudaLtx::new(self).map(|s| Box::new(s) as Box<dyn crate::gpu::dit::LtxSession>)
    }

    fn magi2_session(&'static self) -> Option<Box<dyn crate::magi2::dit::dev::Session>> {
        flux::magi2::CudaMagi2::new(self).map(|s| Box::new(s) as Box<dyn crate::magi2::dit::dev::Session>)
    }

    fn na_session(&'static self) -> Option<Box<dyn crate::gpu::dit::NaSession>> {
        flux::ltx::na::CudaNa::new(self).map(|s| Box::new(s) as Box<dyn crate::gpu::dit::NaSession>)
    }

    fn cohere_session(&'static self) -> Option<Box<dyn crate::gpu::cohere::Session>> {
        flux::cohere::CudaCohere::new(self).map(|s| Box::new(s) as Box<dyn crate::gpu::cohere::Session>)
    }

    fn cohere_dec_session(&'static self) -> Option<Box<dyn crate::gpu::cohere::DecSession>> {
        Some(Box::new(flux::cohere::CudaCohereDec::new(self)?))
    }

    fn wants(&self, n_out: usize, n_in: usize, t: usize) -> bool {
        let (min_t, min_flops) = matmul_floor();
        t >= min_t && n_out.is_multiple_of(TILE) && n_in.is_multiple_of(32) && 2.0 * (t * n_out * n_in) as f64 >= min_flops
    }

    fn prepare_gguf(&self, kinds: &mut dyn Iterator<Item = u32>) {
        let Ok(_guard) = WARMUP.try_lock() else { return };
        let (workers, automatic) = self.compile_workers();
        if workers < 2 {
            return;
        }
        let mut ids: Vec<_> = kinds
            .filter(|id| self.gg.get(id).is_some_and(|cell| cell.get().is_none()))
            .collect();
        gg_prepare_formats(&mut ids, automatic);
        if ids.len() < 2 {
            return;
        }
        self.compile_jobs(workers, ids.len(), |i| {
            if let Some(kind) = crate::ggml::GgmlType::from_id(ids[i]) {
                self.gg_kernels(kind);
            }
        });
    }

    fn prepare_packed(&self, tokens: usize, trunk: crate::model::Quant) {
        if !self.host_rows || self.sm != (12, 1) || self.packed_rows.get().is_some() || self.lock_declined() {
            return;
        }
        let Ok(_guard) = WARMUP.try_lock() else { return };
        let (workers, _) = self.compile_workers();
        if workers < 2 {
            return;
        }
        // Independent row and prompt modules, largest first. A smaller
        // prompt may never use the wide kernel, so leave it lazy.
        let format = match trunk {
            crate::model::Quant::Bf16 => 0,
            crate::model::Quant::Q8 => 1,
            crate::model::Quant::Q4 => 2,
        };
        // The decay, update and indexer gates stay in BF16 even on
        // a quantized trunk (Mistral 5's Loader::lin_exact).
        let rows = if format == 0 { 2 } else { 3 };
        self.compile_jobs(workers, rows + usize::from(tokens > TILE), |i| match i {
            0 => {
                self.packed_kernels();
            }
            1 => {
                self.bf16_row_kernels();
            }
            2 if format > 0 => {
                self.quant_row_kernels(format - 1);
            }
            _ => {
                self.wide_tiles(self.funcs[format]);
            }
        });
    }

    fn upload(&self, w: &WeightRef, n_out: usize, n_in: usize) -> Option<DeviceWeight> {
        if !self.bind() {
            return None;
        }
        if (crate::gpu::weight_views() || fp8_in_place(w))
            && weights_in_place()
            && let Some((cw, ranges, owned)) = self.view_weight(w)
        {
            return Some(Box::new(CudaWeightBox(
                cw,
                self.cu.clone(),
                self.ctx,
                Some(ranges),
                owned,
                Default::default(),
            )));
        }
        if self.dfloat11 == Some(true)
            && let WeightRef::Bf16(v) = w
            && let Some(p) = self.try_dfloat11(v, n_out, n_in)
        {
            return Some(p);
        }
        Some(Box::new(CudaWeightBox(
            self.upload_weight(w)?,
            self.cu.clone(),
            self.ctx,
            None,
            0,
            Default::default(),
        )))
    }

    fn conv2d(&self, x: &[f32], g: &crate::gpu::ConvGeom, norm: Option<&crate::gpu::NormSpec>, job: &mut Job) -> bool {
        use crate::gpu::NormKind;
        if !self.bind() {
            return false;
        }
        if matches!(job.w, WeightRef::Gguf(_)) {
            return false;
        }
        let n_in = g.k * g.k * g.cin;
        let t = g.oh * g.ow;
        let npx = g.h * g.w;
        if !g.cin.is_multiple_of(32) || !job.n_out.is_multiple_of(TILE) || x.len() < npx * g.cin || job.y.len() < t * job.n_out {
            return false;
        }
        if let Some(n) = norm
            && (n.gamma.len() != g.cin
                || n.beta.len() != g.cin
                || matches!(n.kind, NormKind::Group(gr) if gr == 0 || !g.cin.is_multiple_of(gr)))
        {
            return false;
        }
        let t_pad = t.div_ceil(TILE) * TILE;
        let mut st = self.staging.lock().unwrap();
        let st = &mut *st;
        let packed = job.dev.downcast_ref::<dfloat11::Packed>();
        let x_bytes = npx * g.cin * 4;
        if !self.ensure_staging(st, x_bytes + packed.map_or(0, |p| p.original), t_pad * job.n_out * 4) {
            return false;
        }
        let cw = match packed {
            Some(p) if p.matches(&job.w, job.n_out, n_in) => p.unpack(self, st.x + x_bytes as u64),
            _ => job.dev.downcast_ref::<CudaWeightBox>().map(|b| b.0),
        };
        let Some(cw) = cw.as_ref().filter(|cw| cw.offsets == 0) else {
            return false; // no affine convolution kernel
        };
        let n_stats = match norm.map(|n| n.kind) {
            Some(NormKind::Group(gr)) => gr,
            Some(NormKind::Layer) => npx,
            None => 1,
        };
        if !self.grow(&mut st.stats, n_stats * 8) || !self.grow(&mut st.gb, 2 * g.cin * 4) {
            return false;
        }
        let t0 = Instant::now();
        if !self.htod(st.x, &x[..npx * g.cin]) {
            return false;
        }
        if let Some(n) = norm {
            let gb: Vec<f32> = n.gamma.iter().chain(n.beta).copied().collect();
            if !self.htod(st.gb.0, &gb) {
                return false;
            }
        }
        let t1 = Instant::now();
        // Statistics first; launches on one stream run in order.
        if let Some(n) = norm {
            let (mut px, mut sp, mut eps) = (st.x, st.stats.0, n.eps);
            let ok = match n.kind {
                NormKind::Group(gr) => {
                    let (mut nn, mut cc, mut gg) = (npx as u32, g.cin as u32, gr as u32);
                    let mut p: [*mut c_void; 6] = [
                        &mut px as *mut u64 as *mut c_void,
                        &mut sp as *mut u64 as *mut c_void,
                        &mut nn as *mut u32 as *mut c_void,
                        &mut cc as *mut u32 as *mut c_void,
                        &mut gg as *mut u32 as *mut c_void,
                        &mut eps as *mut f32 as *mut c_void,
                    ];
                    self.launch(self.aux_funcs[1], (gr as u32, 1), 256, &mut p)
                }
                NormKind::Layer => {
                    let mut cc = g.cin as u32;
                    let mut p: [*mut c_void; 4] = [
                        &mut px as *mut u64 as *mut c_void,
                        &mut sp as *mut u64 as *mut c_void,
                        &mut cc as *mut u32 as *mut c_void,
                        &mut eps as *mut f32 as *mut c_void,
                    ];
                    self.launch(self.aux_funcs[2], (npx as u32, 1), 32, &mut p)
                }
            };
            if !ok {
                return false;
            }
        }
        let fi = match job.w {
            WeightRef::Bf16(_) => 0,
            WeightRef::Q8(_) => 1,
            WeightRef::Q4(_) => 2,
            WeightRef::Gguf(_) => unreachable!("GGUF weights are never uploaded"),
        };
        #[repr(C)]
        struct ConvP {
            h: u32,
            w: u32,
            cin: u32,
            k: u32,
            stride: u32,
            ow: u32,
            npix: u32,
            pad: u32,
            mode: u32,
            silu: u32,
            cpg: u32,
            _p: u32,
        }
        let mut p = ConvP {
            h: g.h as u32,
            w: g.w as u32,
            cin: g.cin as u32,
            k: g.k as u32,
            stride: g.stride as u32,
            ow: g.ow as u32,
            npix: t as u32,
            pad: g.pad as u32,
            mode: match norm.map(|n| n.kind) {
                None => 0,
                Some(NormKind::Group(_)) => 1,
                Some(NormKind::Layer) => 2,
            },
            silu: norm.is_some_and(|n| n.silu) as u32,
            cpg: match norm.map(|n| n.kind) {
                Some(NormKind::Group(gr)) => (g.cin / gr) as u32,
                _ => 1,
            },
            _p: 0,
        };
        let (mut p_w, mut p_s, mut p_x, mut p_y, mut p_st, mut p_gb) = (cw.data, cw.scales, st.x, st.y, st.stats.0, st.gb.0);
        let (mut n_out, mut n_in_u) = (job.n_out as u32, n_in as u32);
        let mut params: [*mut c_void; 9] = [
            &mut p_w as *mut u64 as *mut c_void,
            &mut p_s as *mut u64 as *mut c_void,
            &mut p_x as *mut u64 as *mut c_void,
            &mut p_y as *mut u64 as *mut c_void,
            &mut n_out as *mut u32 as *mut c_void,
            &mut n_in_u as *mut u32 as *mut c_void,
            &mut p as *mut ConvP as *mut c_void,
            &mut p_st as *mut u64 as *mut c_void,
            &mut p_gb as *mut u64 as *mut c_void,
        ];
        if !self.launch(
            self.conv_funcs[fi],
            ((job.n_out / TILE) as u32, (t_pad / TILE) as u32),
            256,
            &mut params,
        ) {
            return false;
        }
        if unsafe { self.cu.cuCtxSynchronize() } != 0 {
            return false;
        }
        let t2 = Instant::now();
        if !self.dtoh(&mut job.y[..t * job.n_out], st.y) {
            return false;
        }
        self.stats.calls.fetch_add(1, Ordering::Relaxed);
        self.stats.copy_in_ns.fetch_add((t1 - t0).as_nanos() as u64, Ordering::Relaxed);
        self.stats.gpu_ns.fetch_add((t2 - t1).as_nanos() as u64, Ordering::Relaxed);
        self.stats.copy_out_ns.fetch_add(t2.elapsed().as_nanos() as u64, Ordering::Relaxed);
        true
    }

    fn gdn_rule(&self, j: &mut crate::gpu::GdnJob) -> bool {
        self.scan_gdn(j)
    }
    fn attention(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        tq: usize,
        tk: usize,
        heads: usize,
        dh: usize,
        causal: bool,
        out: &mut [f32],
    ) -> bool {
        self.attention_with(q, k, v, tq, tk, heads, dh, causal, None, out) && product_ran(out)
    }

    fn attention_bias(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        tq: usize,
        tk: usize,
        heads: usize,
        dh: usize,
        qb: &[f32],
        kb: &[f32],
        out: &mut [f32],
    ) -> bool {
        if qb.len() != tq || kb.len() != tk {
            return false;
        }
        self.attention_with(q, k, v, tq, tk, heads, dh, false, Some((qb, kb)), out) && product_ran(out)
    }

    fn matmul(&self, x: &[f32], t: usize, n_in: usize, jobs: &mut [Job]) -> bool {
        if !self.bind() {
            return false;
        }
        if jobs.is_empty() || !n_in.is_multiple_of(32) || x.len() < t * n_in {
            return false;
        }
        // The ggml GEMM takes the activations as pairs of f16 halves.
        if jobs.iter().any(|j| matches!(j.w, WeightRef::Gguf(_))) && !fits_halves(&x[..t * n_in]) {
            return false;
        }
        let t_pad = t.div_ceil(TILE) * TILE;
        let mut y_total = 0;
        let mut df_bytes = 0;
        for j in jobs.iter() {
            if j.n_out % TILE != 0 || j.y.len() < t * j.n_out {
                return false;
            }
            if !j.dev.is::<CudaWeightBox>() {
                let Some(p) = j.dev.downcast_ref::<dfloat11::Packed>().filter(|p| p.matches(&j.w, j.n_out, n_in)) else {
                    return false;
                };
                df_bytes = df_bytes.max(p.original);
            }
            y_total += t_pad * j.n_out;
        }
        // On GB10 the dense kernels can write the caller's output pages.
        // They store float4s and fill every row of the last tile. Keep
        // staging for unaligned slices, partial tiles and GGUF kernels.
        let direct = self.host_rows
            && t > 0
            && t == t_pad
            && jobs
                .iter()
                .all(|j| j.n_out > 0 && j.y.as_ptr().addr().is_multiple_of(16) && !matches!(j.w, WeightRef::Gguf(_)));
        // GB10 can read full BF16 prompts from the same pages too.
        // Its float4 loads require an aligned start on every row.
        let direct_x = direct
            && self.sm == (12, 1)
            && n_in > 0
            && x.as_ptr().addr().is_multiple_of(16)
            && jobs.iter().all(|j| matches!(j.w, WeightRef::Bf16(_)));
        let mut st = self.staging.lock().unwrap();
        let x_bytes = if direct_x { 0 } else { t_pad * n_in * 4 };
        if !self.ensure_staging(&mut st, x_bytes + df_bytes, if direct { 0 } else { y_total * 4 }) {
            return false;
        }
        let t0 = Instant::now();
        let input = if direct_x { x.as_ptr() as u64 } else { st.x };
        unsafe {
            if !direct_x && self.cu.cuMemcpyHtoD_v2(st.x, x.as_ptr() as *const c_void, t * n_in * 4) != 0 {
                return false;
            }
            if t_pad > t {
                let zeros = vec![0f32; (t_pad - t) * n_in];
                if self
                    .cu
                    .cuMemcpyHtoD_v2(st.x + (t * n_in * 4) as u64, zeros.as_ptr() as *const c_void, zeros.len() * 4)
                    != 0
                {
                    return false;
                }
            }
        }
        if direct {
            for j in jobs.iter_mut() {
                touch_pages_mut(&mut j.y[..t * j.n_out]);
            }
        }
        let t1 = Instant::now();
        // A later job can load a new kernel module while an earlier
        // product is reading or writing the caller's pages. Wait even on unwind.
        let submitted = self.with_device_work(|| {
            let mut y_off = 0usize;
            for j in jobs.iter_mut() {
                let cw = &match j.dev.downcast_ref::<CudaWeightBox>() {
                    Some(b) => b.0,
                    None => j.dev.downcast_ref::<dfloat11::Packed>()?.unpack(self, st.x + x_bytes as u64)?,
                };
                let y = if direct {
                    j.y.as_mut_ptr() as u64
                } else {
                    st.y + (y_off * 4) as u64
                };
                let ok = match Wg::of(cw) {
                    // GGUF rows: the tensor-core GEMM over the stored blocks.
                    Some((k, w)) => self.gemm_gg(k, w, input, n_in, y, j.n_out, t, 0),
                    None => match self.gemm_func(&j.w) {
                        Some(func) => self.gemm(func, cw, input, y, j.n_out, n_in, t_pad),
                        None => false,
                    },
                };
                ok.then_some(())?;
                y_off += t_pad * j.n_out;
            }
            Some(())
        });
        if submitted.is_none() {
            return false;
        }
        let t2 = Instant::now();
        if !direct {
            let mut y_off = 0usize;
            for j in jobs.iter_mut() {
                if !self.dtoh(&mut j.y[..t * j.n_out], st.y + (y_off * 4) as u64) {
                    return false;
                }
                y_off += t_pad * j.n_out;
            }
        }
        self.stats.calls.fetch_add(1, Ordering::Relaxed);
        self.stats.copy_in_ns.fetch_add((t1 - t0).as_nanos() as u64, Ordering::Relaxed);
        self.stats.gpu_ns.fetch_add((t2 - t1).as_nanos() as u64, Ordering::Relaxed);
        self.stats.copy_out_ns.fetch_add(t2.elapsed().as_nanos() as u64, Ordering::Relaxed);
        // (Counted, and made wrong when a test asks: `OXINFER_CUDA_WRONG`.)
        if decode::products_ran() {
            for j in jobs.iter_mut() {
                decode::product_wrong(&mut j.y[..t * j.n_out]);
            }
        }
        true
    }

    /// GGUF weights, and bf16 matrices as the ggml BF16 format (the LM head of a prompt's last
    /// token, a draft's few rows): the decode plans' matvec (`mv_K`, a grid row per input row;
    /// `mvp_K` for a gate / up pair, SiLU). Over Q8 and Q4 weights, unless `gpu::exact`, a matrix
    /// of `QUANT_ROWS_MIN` outputs or more alone (an LM head) through the same kernel
    /// (`Self::quant_wg`: f32 sums, where the CPU's head rounds the activations to int8); a
    /// draft's layers in those formats stay on the CPU, and a layer's go here only for a
    /// caller inside `gpu::quant_rows`.
    fn matvec_rows_max(&self) -> usize {
        ROWS_MAX
    }

    fn packed_rows_max(&self, n_out: usize, n_in: usize) -> usize {
        if self.host_rows && self.sm == (12, 1) && n_in.is_multiple_of(128) && n_out.is_multiple_of(32) && n_out <= HOST_ROWS_MAX / 16 {
            16
        } else {
            ROWS_MAX
        }
    }

    fn takes_packed(&self) -> bool {
        self.host_rows && !self.packed_off.load(Ordering::Relaxed) && self.bind() && self.packed_kernels().is_some()
    }

    fn takes_packed_weight(&self, bytes: usize) -> bool {
        if self.lock_declined() || !self.takes_packed() {
            return false;
        }
        // Already locked matrices still work up to the limit. Only a
        // single projection larger than the entire cap is impossible.
        if lock_cap().is_some_and(|cap| bytes as u64 > cap) {
            crate::batch::on_host("one expert matrix exceeds OXINFER_CUDA_LOCK_MAX_GB");
            return false;
        }
        true
    }

    /// On a device that walks the host's page tables (`host_rows`): the `K_OQ4` matvec
    /// compiled for the release's layout (`PACKED_MXFP4` in `inkling_cuda.cu`), its weight,
    /// input and result pointers the host's own.
    ///
    /// A matrix's pages are locked in memory before its first product (`pin_span`), which
    /// also reads them in. They are a mapped file's, which the system takes back when it
    /// wants memory, and the device does not see that happen: with another file being read
    /// beside a 16,384-token prompt of Mistral 5 Nano, the logits after it were 0.36 from a
    /// quiet run's (KL 8e-4), and the same bytes once the pages were locked
    /// (docs/mistral-5.md). Where a lock is refused the matrix and every later one are the
    /// host's ([`Backend::takes_packed`] then says so).
    fn matvec_packed(&self, jobs: &mut [crate::gpu::PackedJob]) -> bool {
        self.matvec_packed_with_activation(jobs, &mut None)
    }

    fn matvec_packed_with_activation(
        &self,
        jobs: &mut [crate::gpu::PackedJob],
        activation: &mut Option<crate::mistral5::ExpertActivation<'_>>,
    ) -> bool {
        let fits = |j: &crate::gpu::PackedJob| {
            j.n_in.is_multiple_of(32) && j.codes.len() == j.n_out * j.n_in / 2 && j.scales.len() == j.n_out * j.n_in / 32
        };
        if jobs.is_empty() || !self.host_rows || self.lock_declined() || !jobs.iter().all(fits) || !self.bind() {
            return false;
        }
        let Some(k) = self.packed_kernels() else { return false };
        let mut hj: Vec<HostJob> = jobs
            .iter_mut()
            .map(|j| HostJob {
                w: Wg {
                    q: j.codes.as_ptr() as u64,
                    s: j.scales.as_ptr() as u64,
                    rb: (j.n_in / 2) as u64,
                    f: 1.0,
                    sr: 1,
                    sc: 32,
                    ncb: (j.n_in / 32) as u32,
                    ..Wg::default()
                },
                mem: [j.codes, j.scales],
                n_out: j.n_out,
                n_in: j.n_in,
                t: j.t,
                x: j.x,
                y: &mut *j.y,
            })
            .collect();
        self.rows_in_place(k, &mut hj, true, activation)
    }

    fn can_prelock(&self, bytes: u64) -> bool {
        self.host_rows
            && !self.packed_off.load(Ordering::Relaxed)
            && lock_cap().is_none_or(|cap| bytes <= cap.saturating_sub(self.locked_inplace()))
    }

    fn lock_inplace(&self, ranges: &[(usize, usize)]) -> bool {
        self.host_rows && self.pin_ranges(ranges, true)
    }

    fn unlock_inplace(&self, ranges: &[(usize, usize)]) {
        self.unpin_ranges(ranges);
    }

    fn locked_inplace(&self) -> u64 {
        self.packed_seen.lock().unwrap_or_else(|p| p.into_inner()).bytes
    }

    fn router_logits(&self, router: &[f32], x: &[f32], h: usize, t: usize, out: &mut [f32]) -> bool {
        let ne = out.len() / t.max(1);
        if t == 0
            || t > 32 * GRID_Y_MAX
            || ne == 0
            || ne > u32::MAX as usize
            || h == 0
            || h > u32::MAX as usize
            || !h.is_multiple_of(32)
            || out.len() != t * ne
            || router.len() != ne * h
            || x.len() < t * h
            || !self.host_rows
            || self.router_off.load(Ordering::Relaxed)
            || !self.bind()
        {
            return false;
        }
        let (plain, vector) = *self.router.get_or_init(|| {
            let src = include_str!("cuda_router.cu");
            let Ok(module) = self.cached_module_as(src, "router-{sm}", "router.cu", false) else {
                return (0, 0);
            };
            let get = |name| self.module_kernel(module, name).map_or(0, |f| f as usize);
            let vector = if self.is_gb10() { get("router_logits4") } else { 0 };
            (get("router_logits"), vector)
        });
        // The pipelined kernel copies whole 32 × 32 tiles in aligned
        // groups of four floats. The row width is a multiple of 32 above.
        let f =
            if vector != 0 && t.is_multiple_of(32) && ne.is_multiple_of(32) && (router.as_ptr() as usize | x.as_ptr() as usize) & 15 == 0 {
                vector
            } else {
                plain
            };
        if f == 0 {
            return false;
        }
        touch_pages_mut(out);
        let (wp, xp, yp) = (router.as_ptr() as u64, x.as_ptr() as u64, out.as_mut_ptr() as u64);
        let (h32, ne32, t32) = (h as u32, ne as u32, t as u32);
        let ok = self.launch(
            f as *mut c_void,
            (ne32.div_ceil(32), t32.div_ceil(32)),
            256,
            &mut [
                &wp as *const _ as *mut c_void,
                &xp as *const _ as *mut c_void,
                &yp as *const _ as *mut c_void,
                &h32 as *const _ as *mut c_void,
                &ne32 as *const _ as *mut c_void,
                &t32 as *const _ as *mut c_void,
            ],
        );
        // SAFETY: the calling thread owns the context and holds all
        // three slices alive until the device has finished with them.
        if (unsafe { self.cu.cuCtxSynchronize() }) != 0 || !ok {
            return false;
        }
        if decode::products_ran() {
            decode::product_wrong(out);
        }
        for (r, e) in [(0, 0), (0, ne - 1), (t / 2, ne / 2), (t - 1, 0), (t - 1, ne - 1)] {
            let want = crate::kernels::dot(&router[e * h..(e + 1) * h], &x[r * h..(r + 1) * h]);
            if want.to_bits() != out[r * ne + e].to_bits() {
                self.router_off.store(true, Ordering::Relaxed);
                crate::batch::on_host("the device's router logits are not the host's");
                return false;
            }
        }
        true
    }

    fn short_mistral5_prompts(&self) -> bool {
        self.host_rows && self.sm == (12, 1)
    }

    fn takes_index_scores(&self) -> bool {
        self.host_rows && !self.index_off.load(Ordering::Relaxed) && self.index.get() != Some(&0)
    }

    /// On a device that reads the host's memory in place: the keys are read where the
    /// session's cache has them and the scores written where the caller wants them. A few
    /// scores of every call are computed on the host too: they must be the same bits, and
    /// a device that gives others is said to and not asked again
    /// ([`crate::batch::on_host`]; the caller then scores on the host).
    fn index_scores(
        &self,
        q: &[f32],
        w: &[f32],
        keys: &[f32],
        d: usize,
        ni: usize,
        counts: &[usize],
        stride: usize,
        out: &mut [f32],
    ) -> bool {
        self.index_scores_with_selection(q, w, keys, d, ni, counts, stride, out, None)
    }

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
        let n = counts.len();
        let top = counts.iter().copied().max().unwrap_or(0);
        let shmem = (INDEX_TP * d + INDEX_TR * ni * d) * 4;
        if n == 0
            || top == 0
            || d == 0
            || ni == 0
            || shmem > 48 << 10
            || top > stride
            || top > u32::MAX as usize
            || q.len() < n * ni * d
            || w.len() < n * ni
            || keys.len() < top * d
            || out.len() < n * stride
            || !self.takes_index_scores()
            || !self.bind()
        {
            return false;
        }
        let Some(f) = self.index_kernel() else { return false };
        let counts32: Vec<u32> = counts.iter().map(|&c| c as u32).collect();
        // Fault the output in parallel on long prompts. Arbitrary stride
        // padding and the last partial page must keep their previous bytes.
        touch_pages_mut(&mut out[..(n - 1) * stride + counts[n - 1]]);
        let (qp, wp, kp, op, cp) = (
            q.as_ptr() as u64,
            w.as_ptr() as u64,
            keys.as_ptr() as u64,
            out.as_mut_ptr() as u64,
            counts32.as_ptr() as u64,
        );
        let (d32, ni32, n32, st) = (d as u32, ni as u32, n as u32, stride as u64);
        let ok = self.launch_shm(
            f,
            (top.div_ceil(INDEX_TP) as u32, n.div_ceil(INDEX_TR) as u32, 1),
            (INDEX_TP * INDEX_TR) as u32,
            shmem as u32,
            &mut [
                &qp as *const _ as *mut c_void,
                &wp as *const _ as *mut c_void,
                &kp as *const _ as *mut c_void,
                &op as *const _ as *mut c_void,
                &cp as *const _ as *mut c_void,
                &d32 as *const _ as *mut c_void,
                &ni32 as *const _ as *mut c_void,
                &n32 as *const _ as *mut c_void,
                &st as *const _ as *mut c_void,
            ],
        );
        // The CPU can scan the previous, disjoint scores during the
        // launch. A panicking selection must still wait for the GPU
        // before letting these slices or counts32 go out of scope.
        let selected = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if let Some(p) = previous {
                p.finish();
            }
        }));
        // SAFETY: this thread is still bound to the launch context.
        let status = unsafe { self.cu.cuCtxSynchronize() };
        if let Err(panic) = selected {
            std::panic::resume_unwind(panic);
        }
        if status != 0 || !ok {
            return false;
        }
        if decode::products_ran() {
            for r in 0..n {
                decode::product_wrong(&mut out[r * stride..r * stride + counts[r]]);
            }
        }
        if !crate::mistral5::index_scores_match(q, w, keys, d, ni, counts, stride, out) {
            self.index_off.store(true, Ordering::Relaxed);
            crate::batch::on_host("the device's indexer scores are not the host's");
            return false;
        }
        true
    }

    fn takes_gdp_scan(&self) -> bool {
        self.gdp_enabled()
    }

    fn gdp_scan(&self, mixed: &[f32], factors: &[f32], t: usize, update_major: bool, state: &mut [f32], out: &mut [f32]) -> bool {
        self.scan_gdp(mixed, factors, t, update_major, state, out)
    }

    fn mistral5_attention(&self, job: &mut crate::gpu::AttnJob) -> bool {
        self.sparse_mqa(job)
    }

    fn takes_inplace(&self, kind: crate::ggml::GgmlType, n_in: usize) -> bool {
        n_in > 0
            && n_in.is_multiple_of(inplace_cols(kind))
            && self.host_rows
            && !self.packed_off.load(Ordering::Relaxed)
            && self.bind()
            && self.gg_kernels(kind).is_some()
    }

    /// [`Backend::matvec_packed`] for ggml matrices: the format's own f32 matvec (`mv_K`, or
    /// its sweep where the format has one), the rows read from the mapped file.
    fn matvec_inplace(&self, jobs: &mut [crate::gpu::InplaceJob]) -> bool {
        let Some(kind) = jobs.first().map(|j| j.w.kind) else { return false };
        let fits = |j: &crate::gpu::InplaceJob| {
            j.w.kind == kind
                && !j.w.x4
                && j.w.block_scales.is_none()
                && j.w.n_in.is_multiple_of(inplace_cols(kind))
                && j.w.data.len() == j.w.n_out * j.w.row_bytes()
                // (The kernels load words: a device copy starts on a page, a tensor of a GGUF
                // file on a multiple of the file's alignment, 32.)
                && (j.w.data.as_ptr() as usize).is_multiple_of(32)
        };
        if !self.host_rows || self.lock_declined() || !jobs.iter().all(fits) || !self.bind() {
            return false;
        }
        let Some(k) = self.gg_kernels(kind) else { return false };
        let mut hj: Vec<HostJob> = jobs
            .iter_mut()
            .map(|j| HostJob {
                w: Wg {
                    q: j.w.data.as_ptr() as u64,
                    rb: j.w.row_bytes() as u64,
                    f: 1.0,
                    sr: 1,
                    sc: 1,
                    ncb: 1,
                    ..Wg::default()
                },
                mem: [&j.w.data[..], &[]],
                n_out: j.w.n_out,
                n_in: j.w.n_in,
                t: j.t,
                x: j.x,
                y: &mut *j.y,
            })
            .collect();
        self.rows_in_place(k.into(), &mut hj, false, &mut None)
    }

    fn matvec_rows(&self, x: &[f32], t: usize, n_in: usize, jobs: &mut [crate::gpu::RowsJob]) -> bool {
        if jobs.is_empty() || !(1..=ROWS_MAX).contains(&t) || !n_in.is_multiple_of(32) || x.len() < t * n_in || !self.bind() {
            return false;
        }
        // Gate and up must use the same module even if another thread
        // finishes loading the full kernels between the two lookups.
        let bf16 = std::cell::OnceCell::new();
        let quant = [const { std::cell::OnceCell::new() }; 2];
        let mut ws = Vec::with_capacity(jobs.len());
        let mut y_total = 0usize;
        let mut df_bytes = 0;
        for j in jobs.iter() {
            // (Or any matrix of a caller that sends all of them here: `gpu::quant_rows`.)
            let head = (crate::gpu::quant_rows_here()
                || (jobs.len() == 1 && j.up.is_none() && j.n_out >= QUANT_ROWS_MIN && !crate::gpu::exact()))
                && crate::qwen::prefill_gpu(usize::MAX, "plan");
            let mut cursor = 0;
            let mut gg = |w: &WeightRef, d: &DeviceWeight| match w {
                WeightRef::Gguf(_) => d
                    .downcast_ref::<CudaWeightBox>()
                    .and_then(|b| Wg::of(&b.0))
                    .map(|(k, w)| (RowKernels::from(k), w)),
                // (With the prefill plans off, `OXINFER_PREFILL_GPU=0`, the CPU's head too: the
                // op-by-op prompt path then gives the CPU's logits bit for bit.)
                WeightRef::Bf16(v) if v.len() == j.n_out * n_in && crate::qwen::prefill_gpu(usize::MAX, "plan") => {
                    let k = (*bf16.get_or_init(|| self.bf16_row_kernels()))?;
                    let q = match d.downcast_ref::<CudaWeightBox>() {
                        Some(b) => b.0.data,
                        None => {
                            // Offset in staging, resolved immediately before the product.
                            let p = d.downcast_ref::<dfloat11::Packed>().filter(|p| p.matches(w, j.n_out, n_in))?;
                            let off = cursor;
                            cursor += p.original;
                            off as u64
                        }
                    };
                    Some((
                        k,
                        Wg {
                            q,
                            rb: 2 * n_in as u64,
                            f: 1.0,
                            sr: 1,
                            sc: 1,
                            ncb: 1,
                            ..Wg::default()
                        },
                    ))
                }
                // Q8 and Q4 (not affine): a vocabulary's matrix alone, unless exact.
                WeightRef::Q4(m) if m.offsets.is_some() => None,
                WeightRef::Q8(_) | WeightRef::Q4(_) if head => {
                    let b = d.downcast_ref::<CudaWeightBox>()?;
                    let (i, wg) = Self::quant_layout(w, &b.0, n_in)?;
                    let k = (*quant[i].get_or_init(|| self.quant_row_kernels(i)))?;
                    Some((k, wg))
                }
                _ => None,
            };
            let Some((k, w)) = gg(&j.w, j.dev) else { return false };
            let up = match &j.up {
                Some((u, d)) => match gg(u, d) {
                    Some((k2, w2)) if k2.mvp == k.mvp => Some(w2),
                    _ => return false,
                },
                None => None,
            };
            if j.y.len() < t * j.n_out {
                return false;
            }
            ws.push((k, w, up, y_total));
            df_bytes = df_bytes.max(cursor);
            y_total += t * j.n_out;
        }
        // Where the device reads and writes the host's memory through its page tables (a DGX
        // Spark), the kernels take the caller's buffers as they are: no copy of the input up
        // nor of the results down (two driver calls and more a product, of a few kilobytes
        // each: a quarter of a step of Mistral 5 Nano, whose 210 products a token come one at
        // a time). The staging buffers elsewhere, and for a result too large to be on pages
        // the host already wrote (a vocabulary's logits in a fresh allocation: the device's
        // first write to such a page is slow).
        let t_rows = Instant::now();
        // An offset slice can be aligned for f32 yet unsuitable for
        // float4 loads. The staging buffer has the required alignment.
        let direct = df_bytes == 0
            && self.host_rows
            && (x.as_ptr() as usize).is_multiple_of(16)
            && jobs.iter().all(|j| (1..=HOST_ROWS_MAX).contains(&(t * j.n_out)));
        let mut staging = None;
        let x_dev = if direct {
            for j in jobs.iter_mut() {
                // (Every page the host's own: one float a page written back.)
                let y = &mut j.y[..t * j.n_out];
                let last = y.len() - 1;
                for i in (0..y.len()).step_by(1024).chain([last]) {
                    // SAFETY: inside `y`, held exclusively.
                    unsafe { std::ptr::write_volatile(&mut y[i], std::ptr::read_volatile(&y[i])) };
                }
            }
            x.as_ptr() as u64
        } else {
            let mut st = self.staging.lock().unwrap_or_else(|p| p.into_inner());
            if !self.ensure_staging(&mut st, t * n_in * 4 + df_bytes, y_total * 4) || !self.htod(st.x, &x[..t * n_in]) {
                return false;
            }
            let x = st.x;
            staging = Some(st);
            x
        };
        let (tt, ni, xs) = (t as u32, n_in as u32, n_in as u32);
        for (j, &(k, mut w, mut up, off)) in jobs.iter_mut().zip(&ws) {
            if df_bytes != 0 {
                let unpack = |d: &DeviceWeight, wg: &mut Wg| {
                    let Some(p) = d.downcast_ref::<dfloat11::Packed>() else {
                        return true;
                    };
                    wg.q += x_dev + (t * n_in * 4) as u64;
                    p.launch.run(self, wg.q)
                };
                if !unpack(j.dev, &mut w) || j.up.as_ref().zip(up.as_mut()).is_some_and(|((_, d), wg)| !unpack(d, wg)) {
                    return false;
                }
            }
            let y = match &staging {
                Some(st) => st.y + (off * 4) as u64,
                None => j.y.as_mut_ptr() as u64,
            };
            let (no, zero) = (j.n_out as u32, 0u32);
            let x = x_dev;
            let ok = match up {
                Some(w2) => self.launch(
                    k.mvp,
                    (no.div_ceil(k.mvp_block), tt),
                    k.mv_threads,
                    &mut [
                        &w as *const _ as *mut c_void,
                        &w2 as *const _ as *mut c_void,
                        &x as *const _ as *mut c_void,
                        &y as *const _ as *mut c_void,
                        &ni as *const _ as *mut c_void,
                        &no as *const _ as *mut c_void,
                        &xs as *const _ as *mut c_void,
                        &no as *const _ as *mut c_void,
                        &zero as *const _ as *mut c_void,
                    ],
                ),
                // Several rows of a format with the sweep (`mvft_K`, [`mvft_kind`]): the weights
                // read once for all of them, each row its one-row launch's bits (as the decode
                // plans' steps of several tokens; a grid row per input row reads them `t` times).
                None if tt > 1 && k.mvft_on && !k.mvft.is_null() && decode::mvqt_on() => self.launch(
                    k.mvft,
                    (no.div_ceil(k.mv_block), 1),
                    k.mv_threads,
                    &mut [
                        &w as *const _ as *mut c_void,
                        &x as *const _ as *mut c_void,
                        &y as *const _ as *mut c_void,
                        &ni as *const _ as *mut c_void,
                        &no as *const _ as *mut c_void,
                        &xs as *const _ as *mut c_void,
                        &no as *const _ as *mut c_void,
                        &zero as *const _ as *mut c_void,
                        &tt as *const _ as *mut c_void,
                    ],
                ),
                None => self.launch(
                    k.mv,
                    (no.div_ceil(k.mv_block), tt),
                    k.mv_threads,
                    &mut [
                        &w as *const _ as *mut c_void,
                        &x as *const _ as *mut c_void,
                        &y as *const _ as *mut c_void,
                        &ni as *const _ as *mut c_void,
                        &no as *const _ as *mut c_void,
                        &xs as *const _ as *mut c_void,
                        &no as *const _ as *mut c_void,
                        &zero as *const _ as *mut c_void,
                    ],
                ),
            };
            if !ok {
                return false;
            }
        }
        match &staging {
            Some(st) => {
                for (j, &(_, _, _, off)) in jobs.iter_mut().zip(&ws) {
                    let n = t * j.n_out;
                    if unsafe {
                        self.cu
                            .cuMemcpyDtoH_v2(j.y.as_mut_ptr() as *mut c_void, st.y + (off * 4) as u64, n * 4)
                    } != 0
                    {
                        return false;
                    }
                }
            }
            // (The kernels wrote the results where they go: wait for them.)
            None => {
                if unsafe { self.cu.cuCtxSynchronize() } != 0 {
                    return false;
                }
            }
        }
        self.stats.rows_calls.fetch_add(1, Ordering::Relaxed);
        self.stats.rows_products.fetch_add(jobs.len() as u64, Ordering::Relaxed);
        self.stats.rows_ns.fetch_add(t_rows.elapsed().as_nanos() as u64, Ordering::Relaxed);
        // (Counted, and made wrong when a test asks, as the products of [`Self::matmul`].)
        if decode::products_ran() {
            for j in jobs.iter_mut() {
                decode::product_wrong(&mut j.y[..t * j.n_out]);
            }
        }
        true
    }

    fn decodes(&self) -> bool {
        true
    }

    /// Measured on an RTX 5080: Qwen3.5-9B Q4 decodes at 111 tok/s plainly, 32 with MTP (the MTP
    /// layer then drafted on the CPU; it now drafts on the card, see
    /// [`Self::drafts_mtp_on_device`], which keeps the MTP default); Qwen3-4B 4-bit at 173
    /// plainly, 140 with its DSpark draft. On a
    /// unified-memory device a plain step is bound by the read of the weights and a verification
    /// pass reads them once for its tokens, so the speculative defaults stay (DGX Spark:
    /// Qwen3.5-9B `--quant q4` 43 tok/s plainly, 50 to 62 with MTP; Qwen3.8-27B UD-Q4_K_M 11.3
    /// plainly, 17 to 31 with its DSpark draft; docs/performance.md).
    /// `OXINFER_CUDA_PLAIN_DECODE=1` / `0`: plain decoding preferred / not, whatever the device.
    fn prefers_plain_decode(&self) -> bool {
        crate::gpu::cuda_prefers_plain_decode(integrated())
    }

    /// On a discrete card (an RTX 5080, 300 tokens of Qwen3.5-4B bf16: 59 to 65 tok/s with MTP
    /// drafting on the CPU, 116 to 122 on the card, against 90 plainly) and on a DGX Spark's GB10
    /// (Qwen3.5-9B `--quant q4`, 400 tokens, prose / code: 58.2-58.7 / 65.4-65.5 tok/s drafting
    /// on the CPU, 60.1-60.5 / 67.2-67.6 on the device, the same replies; docs/performance.md).
    /// `OXINFER_MTP_GPU=0` drafts on the CPU.
    fn drafts_mtp_on_device(&self) -> bool {
        true
    }

    /// Measured on a DGX Spark's GB10 with Inkling-2-Mini at 4 bits
    /// (`AtomicChat/Inkling-2-Mini-GGUF:AD-Q4_K`, its drafter on the CPU): a one-token step takes
    /// 24 ms and a verification pass of 4 tokens 58 ms, so 3 drafts a round decode at 25 to 36
    /// tok/s against 42 to 43 plainly, and the cost-aware rounds at 38 to 39 (docs/inkling.md).
    fn passes_cost_steps(&self) -> bool {
        true
    }

    fn prefers_mapped_weights(&self) -> bool {
        integrated() && std::env::var("OXINFER_CUDA_MAP").map_or(true, |v| v != "0")
    }

    fn decode_plan<'s>(&'s self, g: &crate::gpu::decode::Graph) -> Option<Box<dyn crate::gpu::decode::DecodePlan + 's>> {
        self.build_plan(g, 1)
            .map(|p| Box::new(p) as Box<dyn crate::gpu::decode::DecodePlan + 's>)
    }

    fn decode_plan_multi<'s>(
        &'s self,
        g: &crate::gpu::decode::Graph,
        tokens: usize,
    ) -> Option<Box<dyn crate::gpu::decode::DecodePlan + 's>> {
        self.build_plan(g, tokens)
            .map(|p| Box::new(p) as Box<dyn crate::gpu::decode::DecodePlan + 's>)
    }

    fn steps_bound_by_reads(&self) -> bool {
        integrated()
    }

    fn wide_glimmer_rows(&self, kind: crate::ggml::GgmlType) -> bool {
        self.is_gb10()
            && decode::effective_planes(1) == 1
            && decode::mvqt_on()
            && ((mvq_nvfp4(kind) && mvqt_rows(kind as u32) == 4)
                || (matches!(kind, crate::ggml::GgmlType::Q4_K | crate::ggml::GgmlType::Q8_0) && mvqt_rows(kind as u32) == 1))
    }

    fn wide_ggml_rows(&self, kind: crate::ggml::GgmlType) -> bool {
        use crate::ggml::GgmlType::*;
        self.wide_qwen4_rows()
            && decode::effective_planes(1) == 1
            && decode::mvqt_on()
            && mvqt_rows(kind as u32) == 1
            && match kind {
                Q4_K | Q6_K | Q8_0 => true,
                Q5_K | IQ4_XS => mvq_more() && mvqt_more(),
                Q4_0 | Q3_K | IQ2_XS | IQ3_XXS | IQ4_NL | IQ3_S | IQ2_S => mvq_rest(kind),
                _ => false,
            }
    }

    fn wide_qwen4_rows(&self) -> bool {
        self.is_gb10()
    }

    fn decode_plan_rows<'s>(&'s self, g: &crate::gpu::decode::Graph, rows: usize) -> Option<Box<dyn crate::gpu::decode::DecodePlan + 's>> {
        if !self.wide_qwen4_rows() || rows != crate::qwen::QWEN4_ROWS {
            return None;
        }
        Some(Box::new(self.build_plan_rows(g, rows)?))
    }

    /// With the fast plans asked for (`multi_fast`, `OXINFER_CUDA_MULTI_FAST=1`), from two
    /// rows on. Not by default: the exact sweeps read each weight once for a step's rows too
    /// and run faster than the GEMMs on a DGX Spark (Qwen3.8-27B UD-Q4_K_M, 2 / 4 / 8 rows:
    /// 76 / 82 / 93 ms against 92 / 100 / 120; docs/performance.md).
    fn fast_rows_from(&self) -> Option<usize> {
        (multi_fast() && !crate::gpu::exact()).then_some(2)
    }

    /// The matmuls of the multi-token steps as the prefill plans' GEMMs
    /// (`CudaBackend::build_plan_fast`) when asked for (`OXINFER_CUDA_MULTI_FAST=1`); else, and
    /// for a graph those GEMMs do not take, the exact plan.
    fn decode_plan_multi_fast<'s>(
        &'s self,
        g: &crate::gpu::decode::Graph,
        tokens: usize,
    ) -> Option<Box<dyn crate::gpu::decode::DecodePlan + 's>> {
        multi_fast()
            .then(|| self.build_plan_fast(g, tokens))
            .flatten()
            .or_else(|| self.build_plan(g, tokens))
            .map(|p| Box::new(p) as Box<dyn crate::gpu::decode::DecodePlan + 's>)
    }

    /// A draft's block of 16 rows (Muse Glimmer's DFlash-2 drafters, the GGUF's dflash file
    /// and the NVFP4 one) on the GEMMs: 26.7 -> 17.5 ms a pass on a DGX Spark, 7.5-8.0 -> 6.0-6.6
    /// ms on an RTX PRO 6000 (docs/muse-glimmer.md). `OXINFER_CUDA_DRAFT_GEMM=0`: as the
    /// verification's plans.
    fn decode_plan_multi_draft<'s>(
        &'s self,
        g: &crate::gpu::decode::Graph,
        tokens: usize,
    ) -> Option<Box<dyn crate::gpu::decode::DecodePlan + 's>> {
        std::env::var("OXINFER_CUDA_DRAFT_GEMM")
            .map_or(true, |v| v != "0")
            .then(|| self.build_plan_gemm(g, tokens))
            .flatten()
            .or_else(|| self.build_plan(g, tokens))
            .map(|p| Box::new(p) as Box<dyn crate::gpu::decode::DecodePlan + 's>)
    }

    fn decode_plan_prefill<'s>(
        &'s self,
        g: &crate::gpu::decode::Graph,
        tokens: usize,
    ) -> Option<Box<dyn crate::gpu::decode::DecodePlan + 's>> {
        self.build_plan_pf(g, tokens)
            .map(|p| Box::new(p) as Box<dyn crate::gpu::decode::DecodePlan + 's>)
    }

    fn upload_moe(
        &self,
        gate_up: &[WeightRef],
        up: Option<&[WeightRef]>,
        down: &[WeightRef],
        h: usize,
        mi: usize,
        act: crate::gpu::MoeAct,
    ) -> Option<DeviceWeight> {
        self.moe_state(gate_up, up, down, h, mi, act, true)
    }

    fn upload_moe_transient(
        &self,
        gate_up: &[WeightRef],
        up: Option<&[WeightRef]>,
        down: &[WeightRef],
        h: usize,
        mi: usize,
        act: crate::gpu::MoeAct,
    ) -> Option<DeviceWeight> {
        self.moe_state(gate_up, up, down, h, mi, act, false)
    }

    /// GGUF experts of a streamed checkpoint are copied to the device for each pass, every expert
    /// the pass routes to whole: DeepSeek V4.1 UD-IQ1_S on a DGX Spark, 2.9 GB a layer, loses 30%
    /// of a 519-token prompt (8 rows an expert) and gains 10% of a 2044-token one (32).
    fn moe_transient_min_rows(&self, w: &WeightRef) -> usize {
        if matches!(w, WeightRef::Gguf(_)) { GGUF_MOE_MIN_ROWS } else { 0 }
    }

    fn moe(&self, x: &[f32], t: usize, h: usize, mi: usize, routes: &[Vec<(usize, f32)>], dev: &DeviceWeight, y: &mut [f32]) -> bool {
        self.moe_run(x, t, h, mi, routes, dev, y) && product_ran(y)
    }
}

#[cfg(test)]
#[path = "cuda_fp8_tests.rs"]
pub(crate) mod fp8_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::{ConvGeom, NormKind, NormSpec};
    use crate::kernels;
    use crate::quant::{Q4Matrix, QMatrix, dequantize_rows_q4, f16_to_f32, from_mlx_q4, mlx_dequant_row, quantize_bf16, quantize_q4};

    /// A split between host and device counts, for a sliding layer's device copy of its keys
    /// and values, every row of its ring (window and slack), up to the positions it counts for
    /// the others: counting the window alone left Gemma 4 31B's split no room for the keys of a
    /// 2048-token prompt, whose device layers then ran on the CPU.
    #[test]
    fn hybrid_split_counts_the_rings_rows() {
        use crate::gpu::decode::{HYBRID_KV_TOKENS, hybrid_window_rows};
        for moe in [false, true] {
            for w in [1usize, 24, 512, 1024, 4096, 16384] {
                let ring = (w + decode::ring_slack_default(moe)).min(HYBRID_KV_TOKENS);
                assert!(hybrid_window_rows(w, moe) >= ring, "window {w}, experts {moe}");
                assert!(hybrid_window_rows(w, moe) <= HYBRID_KV_TOKENS);
            }
        }
    }

    /// The backend, or None without an NVIDIA GPU. With one, only a missing NVRTC (a driver without
    /// the toolkit) may skip: a kernel that fails to compile or load must fail the tests, since
    /// the backend would otherwise never run anywhere.
    pub(super) fn backend() -> Option<CudaBackend> {
        let plat = crate::platform::detect();
        let g = plat.gpus.iter().find(|g| g.kind == crate::platform::GpuKind::Cuda)?;
        match CudaBackend::new(g.index) {
            Ok(b) => Some(b),
            Err(e) if e.to_string().starts_with("libnvrtc") => None,
            Err(e) => panic!("{e}"),
        }
    }

    #[test]
    fn small_upload_buffers_split_matrices_and_preserve_alignment_gaps() {
        let Some(mut be) = backend() else { return };
        // Exercise the small buffers on discrete cards too. Each pass
        // recycles a buffer in the middle of the second matrix.
        be.integrated = true;
        let n = (24 << 20) + 13;
        let first = (8 << 20) - 31;
        let skip = 31;
        let mut data = vec![0u8; n];
        let mut found = vec![0u8; n];
        let mut dst = 0;
        // SAFETY: both jobs and the readback lie inside the allocation.
        // The sources stay live until upload_many has synchronized.
        unsafe {
            assert_eq!(be.cu.cuMemAlloc_v2(&mut dst, n), 0);
            assert_eq!(be.cu.cuMemsetD8_v2(dst, 0xab, n), 0);
            for salt in [13, 89] {
                for (i, chunk) in data.chunks_mut(4096).enumerate() {
                    chunk.fill((i % 251) as u8 ^ salt);
                }
                assert!(be.upload_many(&[
                    (dst, data.as_ptr(), first),
                    (dst + (first + skip) as u64, data.as_ptr().add(first + skip), n - first - skip),
                ]));
                assert_eq!(be.cu.cuMemcpyDtoH_v2(found.as_mut_ptr().cast(), dst, n), 0);
                data[first..first + skip].fill(0xab);
                assert!(found == data);
            }
            assert_eq!(be.cu.cuMemFree_v2(dst), 0);
        }
        assert!(be.up_stage.lock().unwrap().as_ref().unwrap().bufs.len() <= 2);
    }

    #[test]
    fn concurrent_decode_load_is_lazy_and_marks_dependencies_before_use() {
        let Some(be) = backend() else { return };
        assert!(be.decode_modules.iter().all(|m| m.get().is_none()));
        let start = std::sync::Barrier::new(4);
        let load = || {
            start.wait();
            assert!(be.bind());
            let f = be.func("dnorm").expect("decode module");
            assert!(pdl_func(f));
            f as usize
        };
        std::thread::scope(|s| {
            let jobs: Vec<_> = (0..4).map(|_| s.spawn(load)).collect();
            let functions: Vec<_> = jobs.into_iter().map(|j| j.join().unwrap()).collect();
            assert!(functions.windows(2).all(|p| p[0] == p[1]));
        });
    }

    #[test]
    fn attention_modules_are_loaded_by_width_and_format() {
        let Some(be) = backend() else { return };
        assert!(be.decode_module(96, KvFmt::F32).is_none());
        let f = be.graph_func(128, KvFmt::F32, "dattn_4_1").unwrap();
        assert!(pdl_func(f));
        assert!(be.graph_func(128, KvFmt::F32, "dattn_2_1").is_none());
        assert!(be.graph_func(128, KvFmt::F32, "dattnh_4_1").is_none());
        let loaded = || be.decode_modules.iter().filter(|m| m.get().is_some()).count();
        assert_eq!(loaded(), 1);
        for (fmt, name) in [(KvFmt::F16, "dattnh_4_1"), (KvFmt::Q8, "dattnq_4_1")] {
            assert!(pdl_func(be.graph_func(128, fmt, name).unwrap()));
            assert!(be.graph_func(128, fmt, "dattns_4_1").is_none());
        }
        assert!(be.graph_func(64, KvFmt::F32, "dattn_2_1").is_some());
        assert_eq!(be.graph_func(128, KvFmt::F32, "dattn_4_1"), Some(f));
        assert_eq!(loaded(), 4);
    }

    #[test]
    fn q4_sweeps_load_only_for_their_weight_format() {
        let Some(be) = backend() else { return };
        for k in ["dmv_q4", "dmv_q4a", "dmvk_bf", "dmvk_q8", "dmvx_q4a_sum"] {
            assert!(be.func(k).is_some(), "{k}");
        }
        assert!(be.q4_sweeps.iter().all(|m| m.get().is_none()));
        assert!(be.func("dmvk2p_q4").is_some());
        assert!(be.q4_sweeps[0].get().is_some() && be.q4_sweeps[1].get().is_none());
        assert!(be.func("dmvq3t_q4a").is_some());
        assert!(be.func("dmvk4p_q4a").is_some());
        assert!(be.q4_sweeps[1].get().is_some());
    }

    #[test]
    fn unavailable_decode_module_leaves_dense_products_available() {
        let Some(be) = backend() else { return };
        let mut seed = 9;
        let w = bf16(64 * 128, &mut seed);
        let x = input(64, 128, &mut seed);
        let product = || run_matmul(&be, &WeightRef::Bf16(&w), 64, 128, &x, 64);
        let expected = product();
        // The dense path never asked for the graph kernels. Simulate
        // the cached result of a graph module that failed to load.
        be.decode_modules[0].set(None).unwrap();
        assert!(be.func("dnorm").is_none());
        assert_eq!(product(), expected);
    }

    #[test]
    fn ggml_concurrent_first_use_shares_a_module() {
        let Some(be) = backend() else { return };
        let start = std::sync::Barrier::new(4);
        let load = || {
            start.wait();
            assert!(be.bind());
            be.gg_kernels(crate::ggml::GgmlType::Q4_K).expect("Q4_K module").mv as usize
        };
        std::thread::scope(|s| {
            let jobs: Vec<_> = (0..4).map(|_| s.spawn(load)).collect();
            let functions: Vec<_> = jobs.into_iter().map(|j| j.join().unwrap()).collect();
            assert!(functions.windows(2).all(|p| p[0] == p[1]));
        });
    }

    fn rnd(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 40) as f32 / (1u64 << 24) as f32) - 0.5
    }
    fn bf16(n: usize, seed: &mut u64) -> Vec<u16> {
        (0..n).map(|_| (rnd(seed).to_bits() >> 16) as u16).collect()
    }
    fn f32s(n: usize, seed: &mut u64) -> Vec<f32> {
        (0..n).map(|_| rnd(seed) * 2.0).collect()
    }
    /// Token rows of very different magnitudes.
    fn input(t: usize, n: usize, seed: &mut u64) -> Vec<f32> {
        (0..t * n).map(|i| rnd(seed) * [1e-3, 1.0, 300.0, 2e5][(i / n) % 4]).collect()
    }
    /// Worst error of any row relative to that row's largest reference value.
    fn row_err(y: &[f32], r: &[f32], n: usize) -> f32 {
        assert_eq!(y.len(), r.len());
        y.chunks(n)
            .zip(r.chunks(n))
            .map(|(a, b)| {
                let m = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-30);
                a.iter().zip(b).fold(0f32, |e, (p, q)| e.max((p - q).abs())) / m
            })
            .fold(0f32, f32::max)
    }
    /// `[t, n_out]` product with `[n_out, n_in]` f32 weights, exactly (f64).
    fn gemm_ref(w: &[f32], n_out: usize, n_in: usize, x: &[f32], t: usize) -> Vec<f32> {
        let mut y = vec![0f32; t * n_out];
        for i in 0..t {
            for o in 0..n_out {
                y[i * n_out + o] = (0..n_in).map(|k| w[o * n_in + k] as f64 * x[i * n_in + k] as f64).sum::<f64>() as f32;
            }
        }
        y
    }
    fn dense_bf(w: &[u16]) -> Vec<f32> {
        w.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect()
    }
    fn dense_q8(m: &QMatrix) -> Vec<f32> {
        let mut f = vec![0f32; m.n_out * m.n_in];
        for (i, o) in f.iter_mut().enumerate() {
            let (r, k) = (i / m.n_in, i % m.n_in);
            *o = m.q[i] as f32 * m.scales[r * (m.n_in / 32) + k / 32];
        }
        f
    }
    fn dense_q4(m: &Q4Matrix) -> Vec<f32> {
        let mut f = vec![0f32; m.n_out * m.n_in];
        dequantize_rows_q4(m, 0, m.n_out, &mut f);
        f
    }
    fn wref<'a>(w: &'a WeightRef<'a>) -> WeightRef<'a> {
        match w {
            WeightRef::Bf16(v) => WeightRef::Bf16(v),
            WeightRef::Q8(m) => WeightRef::Q8(m),
            WeightRef::Q4(m) => WeightRef::Q4(m),
            WeightRef::Gguf(m) => WeightRef::Gguf(m),
        }
    }
    fn run_matmul(be: &CudaBackend, w: &WeightRef, n_out: usize, n_in: usize, x: &[f32], t: usize) -> Vec<f32> {
        let dev = be.upload(w, n_out, n_in).expect("upload");
        let mut y = vec![f32::NAN; t * n_out];
        let mut jobs = [Job {
            w: wref(w),
            dev: &dev,
            n_out,
            y: &mut y,
        }];
        assert!(be.matmul(x, t, n_in, &mut jobs), "matmul declined");
        y
    }
    /// An MLX-style affine matrix and its values straight from `w = scale * q + bias`.
    fn affine(n_out: usize, n_in: usize, group: usize, seed: &mut u64) -> (Q4Matrix, Vec<f32>) {
        let gpr = n_in / group;
        let words: Vec<u32> = (0..n_out * n_in / 8)
            .map(|_| {
                *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (*seed >> 32) as u32
            })
            .collect();
        let to = |v: f32| half::bf16::from_f32(v).to_bits();
        let scales: Vec<u16> = (0..n_out * gpr).map(|_| to(0.002 + rnd(seed).abs() * 0.02)).collect();
        let biases: Vec<u16> = (0..n_out * gpr).map(|_| to(rnd(seed))).collect();
        let m = from_mlx_q4(&words, &scales, &biases, n_out, n_in, group);
        let mut f = vec![0f32; n_out * n_in];
        for r in 0..n_out {
            let wr = &words[r * n_in / 8..(r + 1) * n_in / 8];
            mlx_dequant_row(
                wr,
                &scales[r * gpr..(r + 1) * gpr],
                &biases[r * gpr..(r + 1) * gpr],
                4,
                group,
                &mut f[r * n_in..(r + 1) * n_in],
            );
        }
        (m, f)
    }

    /// `dnorm_q8` (a decode plan's norm and the int8 rounding of its row for the matvec after
    /// it, in one launch) against `dnorm` and the rounding `dq8_x` makes (the CPU's
    /// `quantize_act`, which `gguf_matvec_kernels_match` checks `dq8_x` against): the norm's
    /// rows and the rounded bytes and scales bit for bit, over the widths the norms take (one
    /// block of up to 1024 threads, rows longer than it), with and without weights, rows apart,
    /// rows of very different magnitudes, a row of zeros and one with a single value.
    #[test]
    fn norm_q8_matches_norm_then_rounding() {
        let Some(be) = backend() else { return };
        assert!(be.bind());
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Dnp {
            n: u32,
            eps: f32,
            has_w: u32,
            add: u32,
            x_stride: u32,
            o_stride: u32,
            pre: f32,
            ws: u32,
        }
        let (fnorm, fq8) = (be.func("dnorm").unwrap(), be.func("dnorm_q8").unwrap());
        let alloc = |bytes: usize| -> u64 {
            let mut d = 0u64;
            assert_eq!(unsafe { be.cu.cuMemAlloc_v2(&mut d, bytes) }, 0);
            d
        };
        let mut seed = 5u64;
        for (n, has_w, pre) in [
            (2048usize, true, 1.0f32),
            (1024, true, 1.0),
            (896, false, 1.0),
            (1536, true, 0.5),
            (4096, true, 1.0),
            (64, true, 1.0),
        ] {
            let t = 5usize;
            let (xs, os) = (n + 64, n + 32);
            let mut x = input(t, xs, &mut seed);
            x[2 * xs..2 * xs + n].fill(0.0);
            x[3 * xs..3 * xs + n].fill(0.0);
            x[3 * xs + 7] = -3.5;
            let w: Vec<f32> = (0..n).map(|_| 1.0 + rnd(&mut seed)).collect();
            let threads = n.next_multiple_of(32).min(1024) as u32;
            let (dx, dw) = (alloc(x.len() * 4), alloc(n * 4));
            let (o1, o2) = (alloc(t * os * 4), alloc(t * os * 4));
            let (xq, xd) = (alloc(t * n), alloc(t * n / 32 * 8));
            assert!(be.htod(dx, &x) && be.htod(dw, &w));
            let p = Dnp {
                n: n as u32,
                eps: 1e-6,
                has_w: has_w as u32,
                add: 0,
                x_stride: 0,
                o_stride: 0,
                pre,
                ws: 0,
            };
            for j in 0..t {
                let (xa, oa) = (dx + (j * xs * 4) as u64, o1 + (j * os * 4) as u64);
                let mut a = [
                    &xa as *const _ as *mut c_void,
                    &oa as *const _ as *mut c_void,
                    &dw as *const _ as *mut c_void,
                    &p as *const _ as *mut c_void,
                ];
                assert!(be.launch(fnorm, (1, 1), threads, &mut a));
            }
            let (xsu, osu) = (xs as u32, os as u32);
            let mut a = [
                &dx as *const _ as *mut c_void,
                &o2 as *const _ as *mut c_void,
                &dw as *const _ as *mut c_void,
                &p as *const _ as *mut c_void,
                &xsu as *const _ as *mut c_void,
                &osu as *const _ as *mut c_void,
                &xq as *const _ as *mut c_void,
                &xd as *const _ as *mut c_void,
            ];
            assert!(be.launch(fq8, ((n as u32 / 32).div_ceil(threads / 32), t as u32), threads, &mut a));
            let (mut y1, mut y2) = (vec![0f32; t * os], vec![0f32; t * os]);
            assert!(be.dtoh(&mut y1, o1) && be.dtoh(&mut y2, o2));
            let rows: Vec<f32> = (0..t).flat_map(|j| y1[j * os..j * os + n].iter().copied()).collect();
            let got: Vec<f32> = (0..t).flat_map(|j| y2[j * os..j * os + n].iter().copied()).collect();
            let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&got), bits(&rows), "n {n}: dnorm_q8's rows against dnorm's");
            let qa = crate::quant::quantize_act(&rows, t, n);
            let nb = n / 32;
            let mut gq = vec![0i8; t * n];
            let mut gd = vec![0f32; 2 * t * nb];
            assert_eq!(unsafe { be.cu.cuMemcpyDtoH_v2(gq.as_mut_ptr() as *mut c_void, xq, gq.len()) }, 0);
            assert!(be.dtoh(&mut gd, xd));
            assert_eq!(gq, qa.q, "n {n}: the rounded bytes");
            for i in 0..t * nb {
                assert_eq!(gd[2 * i].to_bits(), qa.scales[i].to_bits(), "n {n}: scale {i}");
                assert_eq!(gd[2 * i + 1], qa.scales[i] * qa.sums[i] as f32, "n {n}: sum {i}");
            }
            for d in [dx, dw, o1, o2, xq, xd] {
                unsafe { be.cu.cuMemFree_v2(d) };
            }
        }
    }

    /// `dattn_combine_q8` / `dattn_combine_tq8` (the attention's combine and the int8 rounding
    /// of its output for the matvec after it) against `dattn_combine` / `dattn_combine_t` then
    /// `quantize_act` (which `dq8_x` matches): the outputs and the rounded bytes and scales bit
    /// for bit, split (the combine's sums) and not (the values the attention kernel left), with
    /// and without a gate, splits that saw no key, head dimensions 64 to 256, rows of very
    /// different magnitudes.
    #[test]
    fn attn_combine_q8_matches_combine_then_rounding() {
        let Some(be) = backend() else { return };
        assert!(be.bind());
        use super::decode::AttnP as Dap;
        let f = ["dattn_combine", "dattn_combine_q8", "dattn_combine_t", "dattn_combine_tq8"].map(|n| be.func(n).unwrap());
        let alloc = |bytes: usize| -> u64 {
            let mut d = 0u64;
            assert_eq!(unsafe { be.cu.cuMemAlloc_v2(&mut d, bytes) }, 0);
            d
        };
        let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        let mut seed = 11u64;
        for (hd, nh, pos, has_gate) in [
            (64usize, 32usize, 1000u32, false),
            (64, 32, 100, false),
            (128, 16, 3000, true),
            (128, 8, 10, true),
            (256, 4, 700, false),
        ] {
            let t = 4usize;
            let n = nh * hd;
            let (os, gs) = (n + 32, n + 16);
            let pl = nh * 64 * (hd + 2);
            let mut part: Vec<f32> = (0..t * pl).map(|_| rnd(&mut seed)).collect();
            for j in 0..t {
                let scale = [1e-3f32, 1.0, 300.0, 2e5][j % 4];
                for h in 0..nh {
                    for sl in 0..64 {
                        let b = j * pl + h * 64 * (hd + 2) + sl * (hd + 2);
                        for v in &mut part[b..b + hd] {
                            *v *= scale;
                        }
                        part[b + hd] = if (h + sl) % 5 == 3 {
                            f32::NEG_INFINITY
                        } else {
                            rnd(&mut seed) * 8.0
                        };
                        part[b + hd + 1] = rnd(&mut seed).abs() + 0.25;
                    }
                }
            }
            let out0 = input(t, os, &mut seed);
            let gate: Vec<f32> = (0..t * gs).map(|_| rnd(&mut seed) * 6.0).collect();
            let sp: Vec<u32> = (0..t as u32).flat_map(|j| [pos + 37 * j, 0, 0, 0]).collect();
            let (dpart, dgate) = (alloc(part.len() * 4), alloc(gate.len() * 4));
            let dsp = be.upload_bytes(sp.as_ptr() as *const u8, sp.len() * 4).unwrap();
            assert!(be.htod(dpart, &part) && be.htod(dgate, &gate));
            let outs = [alloc(t * os * 4), alloc(t * os * 4), alloc(t * os * 4), alloc(t * os * 4)];
            let (xq1, xd1, xq3, xd3) = (alloc(t * n), alloc(t * n / 32 * 8), alloc(t * n), alloc(t * n / 32 * 8));
            for &o in &outs {
                assert!(be.htod(o, &out0));
            }
            let p = Dap {
                nh: nh as u32,
                nkv: nh as u32,
                window: 0,
                has_gate: has_gate as u32,
                g_stride: hd as u32,
                block: 0,
                scale: 1.0,
                _q: 0,
                splits: 64,
                ring: 0,
                tile: 0,
            };
            let (hdu, osu, gsu) = (hd as u32, os as u32, gs as u32);
            let ptr = |v: &u64| v as *const _ as *mut c_void;
            for j in 0..t {
                let (pa, ga, sa) = (dpart + (j * pl * 4) as u64, dgate + (j * gs * 4) as u64, dsp + (j * 16) as u64);
                let (o0, o1) = (outs[0] + (j * os * 4) as u64, outs[1] + (j * os * 4) as u64);
                let (xq, xd) = (xq1 + (j * n) as u64, xd1 + (j * n / 32 * 8) as u64);
                let mut a = [
                    ptr(&pa),
                    ptr(&o0),
                    ptr(&ga),
                    ptr(&sa),
                    &p as *const _ as *mut c_void,
                    &hdu as *const _ as *mut c_void,
                ];
                assert!(be.launch(f[0], (nh as u32, 1), 256, &mut a));
                let mut a = [
                    ptr(&pa),
                    ptr(&o1),
                    ptr(&ga),
                    ptr(&sa),
                    &p as *const _ as *mut c_void,
                    &hdu as *const _ as *mut c_void,
                    ptr(&xq),
                    ptr(&xd),
                ];
                assert!(be.launch(f[1], (nh as u32, 1), 256, &mut a));
            }
            let (o2, o3) = (outs[2], outs[3]);
            let mut a = [
                ptr(&dpart),
                ptr(&o2),
                ptr(&dgate),
                ptr(&dsp),
                &p as *const _ as *mut c_void,
                &hdu as *const _ as *mut c_void,
                &osu as *const _ as *mut c_void,
                &gsu as *const _ as *mut c_void,
            ];
            assert!(be.launch(f[2], (nh as u32, t as u32), 256, &mut a));
            let mut a = [
                ptr(&dpart),
                ptr(&o3),
                ptr(&dgate),
                ptr(&dsp),
                &p as *const _ as *mut c_void,
                &hdu as *const _ as *mut c_void,
                &osu as *const _ as *mut c_void,
                &gsu as *const _ as *mut c_void,
                ptr(&xq3),
                ptr(&xd3),
            ];
            assert!(be.launch(f[3], (nh as u32, t as u32), 256, &mut a));
            let got: Vec<Vec<f32>> = outs
                .iter()
                .map(|&o| {
                    let mut y = vec![0f32; t * os];
                    assert!(be.dtoh(&mut y, o));
                    (0..t).flat_map(|j| y[j * os..j * os + n].iter().copied()).collect()
                })
                .collect();
            for (i, g) in got.iter().enumerate().skip(1) {
                assert_eq!(bits(g), bits(&got[0]), "hd {hd} pos {pos}: output {i} against dattn_combine's");
            }
            let qa = crate::quant::quantize_act(&got[0], t, n);
            for (xq, xd, what) in [(xq1, xd1, "dattn_combine_q8"), (xq3, xd3, "dattn_combine_tq8")] {
                let mut gq = vec![0i8; t * n];
                let mut gd = vec![0f32; 2 * t * n / 32];
                assert_eq!(unsafe { be.cu.cuMemcpyDtoH_v2(gq.as_mut_ptr() as *mut c_void, xq, gq.len()) }, 0);
                assert!(be.dtoh(&mut gd, xd));
                assert_eq!(gq, qa.q, "hd {hd} pos {pos}: {what}'s rounded bytes");
                for i in 0..t * n / 32 {
                    assert_eq!(gd[2 * i].to_bits(), qa.scales[i].to_bits(), "hd {hd} pos {pos}: {what}'s scale {i}");
                    assert_eq!(
                        gd[2 * i + 1],
                        qa.scales[i] * qa.sums[i] as f32,
                        "hd {hd} pos {pos}: {what}'s sum {i}"
                    );
                }
            }
            for d in [dpart, dgate, dsp, xq1, xd1, xq3, xd3].into_iter().chain(outs) {
                unsafe { be.cu.cuMemFree_v2(d) };
            }
        }
    }

    #[test]
    fn matmul_matches_cpu_and_reference() {
        let Some(be) = backend() else { return };
        let (n_out, n_in) = (128, 512);
        let mut seed = 1;
        let w = bf16(n_out * n_in, &mut seed);
        let (q8, q4) = (quantize_bf16(&w, n_out, n_in), quantize_q4(&w, n_out, n_in));
        let formats = [
            (WeightRef::Bf16(&w), dense_bf(&w)),
            (WeightRef::Q8(&q8), dense_q8(&q8)),
            (WeightRef::Q4(&q4), dense_q4(&q4)),
        ];
        // Whole tiles, a partial tile, and fewer tokens than one tile.
        for t in [64, 150, 37, 1] {
            let x = input(t, n_in, &mut seed);
            for (w, dense) in &formats {
                let y = run_matmul(&be, w, n_out, n_in, &x, t);
                let e = row_err(&y, &gemm_ref(dense, n_out, n_in, &x, t), n_out);
                assert!(e < 1e-4, "t {t}: error {e} against the reference");
                // Below a tile the CPU's quantized kernels are the int8 decode ones, approximate by
                // design (3e-3 here): the exact reference above is what binds there.
                if t < 32 {
                    continue;
                }
                let mut c = vec![0f32; t * n_out];
                match w {
                    WeightRef::Bf16(v) => kernels::matmul(v, n_out, n_in, &x, t, &mut c),
                    WeightRef::Q8(m) => kernels::matmul_quant_multi(&mut [(*m, &mut c[..])], &x, t),
                    WeightRef::Q4(m) => kernels::matmul_quant_multi(&mut [(*m, &mut c[..])], &x, t),
                    WeightRef::Gguf(_) => unreachable!(),
                }
                let e = row_err(&y, &c, n_out);
                assert!(e < 1e-4, "t {t}: error {e} against the CPU kernels");
            }
        }
    }

    /// How many outputs of the prefill GEMM differ in bits from the CPU prefill GEMM and from the
    /// product in its order (one f32 accumulator per output, one fused multiply-add per input in
    /// order). Not asserted: the kernels are compiled with `--use_fast_math`, so the order of the
    /// sums and their fusing are NVRTC's choice for the device.
    /// `cargo test --lib cuda::tests::bit_identity -- --nocapture` prints what this one does.
    #[test]
    fn bit_identity_report() {
        let Some(be) = backend() else { return };
        let (n_out, n_in, t) = (128, 1024, 150);
        let mut seed = 7;
        let w = bf16(n_out * n_in, &mut seed);
        let (q8, q4) = (quantize_bf16(&w, n_out, n_in), quantize_q4(&w, n_out, n_in));
        let x = input(t, n_in, &mut seed);
        let differ = |a: &[f32], b: &[f32]| a.iter().zip(b).filter(|(p, q)| p.to_bits() != q.to_bits()).count();
        for (name, w, dense) in [
            ("bf16", WeightRef::Bf16(&w), dense_bf(&w)),
            ("q8", WeightRef::Q8(&q8), dense_q8(&q8)),
            ("q4", WeightRef::Q4(&q4), dense_q4(&q4)),
        ] {
            let y = run_matmul(&be, &w, n_out, n_in, &x, t);
            let mut fma = vec![0f32; t * n_out];
            for i in 0..t {
                for o in 0..n_out {
                    fma[i * n_out + o] = (0..n_in).fold(0f32, |a, k| dense[o * n_in + k].mul_add(x[i * n_in + k], a));
                }
            }
            let mut c = vec![0f32; t * n_out];
            match &w {
                WeightRef::Bf16(v) => kernels::matmul(v, n_out, n_in, &x, t, &mut c),
                WeightRef::Q8(m) => kernels::matmul_quant_multi(&mut [(*m, &mut c[..])], &x, t),
                WeightRef::Q4(m) => kernels::matmul_quant_multi(&mut [(*m, &mut c[..])], &x, t),
                WeightRef::Gguf(_) => unreachable!(),
            }
            println!(
                "{} {name}: {} of {} outputs differ from the CPU kernels (worst row error {:e}), {} from the fma-ordered product; the CPU kernels differ from it in {}",
                be.name,
                differ(&y, &c),
                y.len(),
                row_err(&y, &c, n_out),
                differ(&y, &fma),
                differ(&c, &fma)
            );
        }
    }

    #[test]
    fn dense_outputs_respect_alignment_and_tile_boundaries() {
        let Some(be) = backend() else { return };
        let (ni, no, rows) = (256, 128, 128);
        let mut seed = 7;
        let weights = bf16(no * ni, &mut seed);
        let dev = be.upload(&WeightRef::Bf16(&weights), no, ni).unwrap();
        let mut buf = vec![0.; rows * ni + 4];
        let start = buf.as_ptr().align_offset(16);
        let x = &mut buf[start..start + rows * ni];
        x.copy_from_slice(&input(rows, ni, &mut seed));
        let run = |x: &[f32], t: usize, offset: usize| {
            let mut y = vec![f32::INFINITY; t * no + 16];
            let first = 4 + y.as_ptr().align_offset(16) + offset;
            let end = first + t * no;
            let mut jobs = [Job {
                w: WeightRef::Bf16(&weights),
                dev: &dev,
                n_out: no,
                y: &mut y[first..end],
            }];
            assert!(be.matmul(&x[..t * ni], t, ni, &mut jobs));
            assert!(y[..first].iter().chain(&y[end..]).all(|v| *v == f32::INFINITY));
            y[first..end].to_vec()
        };
        let full = run(x, rows, 0);
        assert_eq!(be.staging.lock().unwrap().y_cap == 0, be.host_rows);
        assert_eq!(be.staging.lock().unwrap().x_cap == 0, be.host_rows && be.sm == (12, 1));
        let mut shifted = vec![0.; x.len() + 4];
        let first = shifted.as_ptr().align_offset(16) + 1;
        shifted[first..first + x.len()].copy_from_slice(x);
        assert_eq!(run(&shifted[first..], rows, 0), full);
        assert!(be.staging.lock().unwrap().x_cap > 0);
        assert_eq!(be.staging.lock().unwrap().y_cap == 0, be.host_rows);
        assert_eq!(run(x, rows, 1), full);
        assert!(be.staging.lock().unwrap().y_cap > 0);
        assert_eq!(run(x, rows - 1, 0), full[..(rows - 1) * no]);
    }

    #[test]
    fn wide_prompt_tiles_match_the_narrow_kernels() {
        let Some(be) = backend() else { return };
        // A refused lazy module forces the original 64-row kernels.
        let narrow = backend().unwrap();
        for module in &narrow.wide {
            module.set(None).unwrap();
        }
        let mut seed = 13;
        for (t, ni, no) in [(128, 32, 192), (128, 256, 3072), (512, 224, 3072), (512, 128, 4096)] {
            let w = bf16(ni * no, &mut seed);
            let x = input(t + TILE, ni, &mut seed);
            let (q8, q4) = (quantize_bf16(&w, no, ni), quantize_q4(&w, no, ni));
            for format in [WeightRef::Bf16(&w), WeightRef::Q8(&q8), WeightRef::Q4(&q4)] {
                let original = run_matmul(&narrow, &format, no, ni, &x, t + TILE);
                // Both padded and full final tiles, with and without
                // a 64-row tail.
                for rows in [t - 1, t, t + 1, t + TILE] {
                    let wide = run_matmul(&be, &format, no, ni, &x, rows);
                    assert!(wide.iter().zip(&original).all(|(a, b)| a.to_bits() == b.to_bits()));
                }
            }
        }
        for module in &be.wide {
            if be.integrated && be.sm == (12, 1) {
                assert!(matches!(module.get(), Some(Some(_))));
            } else {
                assert!(module.get().is_none());
            }
        }
    }

    /// Several outputs per input in one submission, of different widths and formats, then a bigger
    /// batch (the staging buffers grow) and a smaller one again.
    #[test]
    fn matmul_batches_and_staging_growth() {
        let Some(be) = backend() else { return };
        let n_in = 256;
        let mut seed = 2;
        let (a, b) = (bf16(64 * n_in, &mut seed), bf16(192 * n_in, &mut seed));
        let q4 = quantize_q4(&b, 192, n_in);
        let (wa, wb) = (WeightRef::Bf16(&a), WeightRef::Q4(&q4));
        let (da, db) = (be.upload(&wa, 64, n_in).unwrap(), be.upload(&wb, 192, n_in).unwrap());
        let (ra, rb) = (dense_bf(&a), dense_q4(&q4));
        for t in [40, 700, 40] {
            let x = input(t, n_in, &mut seed);
            let (mut ya, mut yb) = (vec![0f32; t * 64], vec![0f32; t * 192]);
            let mut jobs = [
                Job {
                    w: wref(&wa),
                    dev: &da,
                    n_out: 64,
                    y: &mut ya,
                },
                Job {
                    w: wref(&wb),
                    dev: &db,
                    n_out: 192,
                    y: &mut yb,
                },
            ];
            assert!(be.matmul(&x, t, n_in, &mut jobs));
            assert!(row_err(&ya, &gemm_ref(&ra, 64, n_in, &x, t), 64) < 1e-4);
            assert!(row_err(&yb, &gemm_ref(&rb, 192, n_in, &x, t), 192) < 1e-4);
        }
    }

    #[test]
    fn affine_q4_matmul_matches_mlx_definition() {
        let Some(be) = backend() else { return };
        let (n_out, n_in) = (128, 512);
        let mut seed = 3;
        // MLX's group of 64, and groups of one block and of the whole row.
        for group in [64, 32, 512] {
            let (m, truth) = affine(n_out, n_in, group, &mut seed);
            assert!(m.offsets.is_some());
            for t in [64, 150, 37] {
                let x = input(t, n_in, &mut seed);
                let y = run_matmul(&be, &WeightRef::Q4(&m), n_out, n_in, &x, t);
                // The offset and the f16 scale are rounded from the definition's values.
                let e = row_err(&y, &gemm_ref(&dense_q4(&m), n_out, n_in, &x, t), n_out);
                assert!(e < 1e-4, "group {group} t {t}: error {e} against the dequantized matrix");
                let e = row_err(&y, &gemm_ref(&truth, n_out, n_in, &x, t), n_out);
                assert!(e < 2e-2, "group {group} t {t}: error {e} against w = scale * q + bias");
                let mut c = vec![0f32; t * n_out];
                kernels::matmul_quant_multi(&mut [(&m, &mut c[..])], &x, t);
                let e = row_err(&y, &c, n_out);
                assert!(e < 1e-4, "group {group} t {t}: error {e} against the CPU kernels");
            }
        }
    }

    fn qbuf<T: Copy>(v: &[T]) -> crate::quant::QBuf<T> {
        let mut p = crate::quant::PageVec::<T>::zeroed(v.len());
        // SAFETY: `p` holds `v.len()` elements.
        unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), p.as_mut_ptr(), v.len()) };
        p.into()
    }

    /// The kernels' hand-written f16 decoding, on every finite f16 scale (subnormals included).
    #[test]
    fn q4_scales_decode_every_finite_f16() {
        let Some(be) = backend() else { return };
        let (n_out, n_in) = (65536, 32);
        let f16s: Vec<u16> = (0..=u16::MAX).map(|h| if (h >> 10) & 31 == 31 { 0 } else { h }).collect();
        // Element 0 is +1 (low nibble 9), the rest 0 (nibble 8).
        let mut q = vec![0x88u8; n_out * n_in / 2];
        q.iter_mut().step_by(n_in / 2).for_each(|b| *b = 0x89);
        let m = Q4Matrix {
            q: qbuf(&q),
            scales: qbuf(&f16s),
            n_out,
            n_in,
            offsets: None,
        };
        let t = 64;
        let mut x = vec![0f32; t * n_in];
        x.chunks_mut(n_in).for_each(|r| r[0] = 1.0);
        let y = run_matmul(&be, &WeightRef::Q4(&m), n_out, n_in, &x, t);
        for (i, &h) in f16s.iter().enumerate() {
            assert_eq!(y[i], f16_to_f32(h), "f16 bits {h:#06x}");
        }
    }

    /// An identity prompt exposes every unpacked code in both the two-
    /// and four-thread layouts. Include signed subnormal scales, products
    /// that need rounding, and a partial output tile.
    #[test]
    fn gb10_native_quant_half_gemm_matches_rounding() {
        let Some(be) = backend() else { return };
        if be.sm != (12, 1) {
            return;
        }
        let (n_in, n_out) = (96, 144);
        let codes: Vec<_> = (0..n_in * n_out / 2)
            .map(|i| ((i & 15) | (((7 * i + 3) & 15) << 4)) as u8)
            .collect();
        let scales = [0, 1, 0x8002, 0x03ff, 0x8357, 0x0401, 0x3555, 0xb557, 0x3c01, 0x4501, 0xebff];
        let scales: Vec<_> = scales.into_iter().cycle().take(n_in * n_out / 32).collect();
        let m = Q4Matrix {
            q: qbuf(&codes),
            scales: qbuf(&scales),
            n_out,
            n_in,
            offsets: None,
        };
        let codes: Vec<_> = (0..n_in * n_out).map(|i| (i * 31) as i8).collect();
        let scales: Vec<_> = [0., 1e-8, 0.003, -0.11, 0.25, 1., -9.3]
            .into_iter()
            .cycle()
            .take(n_in * n_out / 32)
            .collect();
        let q8 = QMatrix {
            q: qbuf(&codes),
            scales: qbuf(&scales),
            n_in,
            n_out,
        };
        let mut identity = vec![0u16; n_in * n_in];
        identity.iter_mut().step_by(n_in + 1).for_each(|v| *v = half::f16::ONE.to_bits());
        let xh = be.upload_bytes(identity.as_ptr().cast(), 2 * identity.len()).unwrap();
        let init = vec![f32::NAN; n_in * n_out];
        let y = be.upload_bytes(init.as_ptr().cast(), 4 * init.len()).unwrap();
        let (ni, no) = (n_in as u32, n_out as u32);
        let p = GemmH {
            xh,
            y,
            n_in: ni,
            n_out: no,
            rows: ni,
            xs: ni,
            ys: no,
            mode: 0,
        };
        for (weight, dense) in [(WeightRef::Q4(&m), dense_q4(&m)), (WeightRef::Q8(&q8), dense_q8(&q8))] {
            let cw = be.upload_weight(&weight).unwrap();
            let (k, w) = be.quant_wg(&weight, &cw, n_in).unwrap();
            let mut args = [&w as *const _ as *mut c_void, &p as *const _ as *mut c_void];
            for (f, bm, bn) in [(k.gemmh, 128, 128), (k.gemmhm, 64, 128), (k.gemmhs, 64, 64), (k.gemmhk5, 512, 64)] {
                let mut result = init.clone();
                assert!(be.htod(y, &init));
                if bm == 512 {
                    // One block per tile, no split partial sums.
                    let fix = 0u64;
                    let mut stream_args = [args[0], args[1], std::ptr::from_ref(&fix).cast_mut().cast()];
                    assert!(be.launch_shm(f, (no.div_ceil(bn), 1, 1), 256, GEMMHK5_SHMEM, &mut stream_args));
                } else {
                    assert!(be.launch(f, (no.div_ceil(bn), ni.div_ceil(bm)), 256, &mut args));
                }
                assert!(be.dtoh(&mut result, y));
                for (r, row) in dense.chunks_exact(n_in).enumerate() {
                    for (i, &v) in row.iter().enumerate() {
                        let want = half::f16::from_f32(v).to_f32();
                        assert_eq!(result[i * n_out + r], want, "{bm} x {bn}, row {r}, column {i}");
                    }
                }
            }
            be.free_weight(&cw);
        }
        mem_free(&be.cu, xh);
        mem_free(&be.cu, y);
    }

    /// The input after an optional normalization, from its definition.
    fn normalized(x: &[f32], npx: usize, c: usize, n: Option<&NormSpec>) -> Vec<f32> {
        let Some(n) = n else { return x[..npx * c].to_vec() };
        let mut o = vec![0f32; npx * c];
        let stats = |vals: &mut dyn Iterator<Item = f32>| {
            let v: Vec<f64> = vals.map(|a| a as f64).collect();
            let mean = v.iter().sum::<f64>() / v.len() as f64;
            let var = v.iter().map(|a| (a - mean) * (a - mean)).sum::<f64>() / v.len() as f64;
            (mean, 1.0 / (var + n.eps as f64).sqrt())
        };
        let mut apply = |p: usize, ch: usize, (mean, inv): (f64, f64)| {
            let v = (x[p * c + ch] as f64 - mean) * inv * n.gamma[ch] as f64 + n.beta[ch] as f64;
            o[p * c + ch] = (if n.silu { v / (1.0 + (-v).exp()) } else { v }) as f32;
        };
        match n.kind {
            NormKind::Group(g) => {
                let cpg = c / g;
                for gi in 0..g {
                    let s = stats(&mut (0..npx).flat_map(|p| (gi * cpg..(gi + 1) * cpg).map(move |ch| x[p * c + ch])));
                    for p in 0..npx {
                        for ch in gi * cpg..(gi + 1) * cpg {
                            apply(p, ch, s);
                        }
                    }
                }
            }
            NormKind::Layer => {
                for p in 0..npx {
                    let s = stats(&mut (0..c).map(|ch| x[p * c + ch]));
                    for ch in 0..c {
                        apply(p, ch, s);
                    }
                }
            }
        }
        o
    }
    /// The convolution from its definition: weights `[n_out][ky][kx][cin]`, zeros outside the image.
    fn conv_ref(w: &[f32], n_out: usize, x: &[f32], g: &ConvGeom) -> Vec<f32> {
        let n_in = g.k * g.k * g.cin;
        let mut y = vec![0f32; g.oh * g.ow * n_out];
        for oy in 0..g.oh {
            for ox in 0..g.ow {
                for o in 0..n_out {
                    let mut s = 0f64;
                    for ky in 0..g.k {
                        for kx in 0..g.k {
                            let iy = (oy * g.stride + ky) as isize - g.pad as isize;
                            let ix = (ox * g.stride + kx) as isize - g.pad as isize;
                            if iy < 0 || ix < 0 || iy >= g.h as isize || ix >= g.w as isize {
                                continue;
                            }
                            for ci in 0..g.cin {
                                let wv = w[o * n_in + (ky * g.k + kx) * g.cin + ci];
                                s += wv as f64 * x[(iy as usize * g.w + ix as usize) * g.cin + ci] as f64;
                            }
                        }
                    }
                    y[(oy * g.ow + ox) * n_out + o] = s as f32;
                }
            }
        }
        y
    }

    #[test]
    fn conv2d_matches_definition() {
        let Some(be) = backend() else { return };
        let mut seed = 4;
        let geo = |h, w, cin, k, stride, pad, oh, ow| ConvGeom {
            h,
            w,
            cin,
            k,
            stride,
            pad,
            oh,
            ow,
        };
        let cases = [
            geo(20, 30, 32, 3, 1, 1, 20, 30), // "same"
            geo(20, 30, 64, 3, 2, 0, 10, 15), // stride 2, the zero padding after only (VAE encoder)
            geo(21, 31, 32, 3, 2, 1, 11, 16), // stride 2, padded on both sides, partial tile
            geo(16, 16, 64, 1, 1, 0, 16, 16), // 1x1
            geo(100, 1, 64, 1, 1, 0, 100, 1), // a linear layer as a convolution
            geo(9, 7, 32, 5, 1, 2, 9, 7),     // fewer pixels than one tile, wide kernel
        ];
        for g in cases {
            let (n_out, npx, n_in) = (64, g.h * g.w, g.k * g.k * g.cin);
            let x = f32s(npx * g.cin, &mut seed);
            let gamma: Vec<f32> = (0..g.cin).map(|_| 1.0 + rnd(&mut seed)).collect();
            let beta: Vec<f32> = (0..g.cin).map(|_| rnd(&mut seed)).collect();
            let gamma1 = vec![1f32; g.cin];
            let beta0 = vec![0f32; g.cin];
            let group = |silu| NormSpec {
                kind: NormKind::Group(8),
                eps: 1e-6,
                gamma: &gamma,
                beta: &beta,
                silu,
            };
            let layer = |silu| NormSpec {
                kind: NormKind::Layer,
                eps: 1e-6,
                gamma: &gamma,
                beta: &beta,
                silu,
            };
            let plain_scale = NormSpec {
                kind: NormKind::Group(1),
                eps: 1e-5,
                gamma: &gamma1,
                beta: &beta0,
                silu: false,
            };
            let norms = [
                None,
                Some(group(false)),
                Some(group(true)),
                Some(layer(false)),
                Some(layer(true)),
                Some(plain_scale),
            ];
            let w = bf16(n_out * n_in, &mut seed);
            let (q8, q4) = (quantize_bf16(&w, n_out, n_in), quantize_q4(&w, n_out, n_in));
            let formats = [
                (WeightRef::Bf16(&w), dense_bf(&w)),
                (WeightRef::Q8(&q8), dense_q8(&q8)),
                (WeightRef::Q4(&q4), dense_q4(&q4)),
            ];
            for (wr, dense) in &formats {
                let dev = be.upload(wr, n_out, n_in).unwrap();
                for n in &norms {
                    let mut y = vec![f32::NAN; g.oh * g.ow * n_out];
                    let mut job = Job {
                        w: wref(wr),
                        dev: &dev,
                        n_out,
                        y: &mut y,
                    };
                    assert!(be.conv2d(&x, &g, n.as_ref(), &mut job), "{g:?} declined");
                    let r = conv_ref(dense, n_out, &normalized(&x, npx, g.cin, n.as_ref()), &g);
                    let e = row_err(&y, &r, n_out);
                    assert!(e < 2e-3, "{g:?} norm {:?}: error {e}", n.map(|n| (n.kind, n.silu)));
                }
            }
        }
    }

    /// Cases the kernels cannot take are declined, so the caller runs the CPU path.
    #[test]
    fn conv2d_declines_what_it_cannot_run() {
        let Some(be) = backend() else { return };
        let mut seed = 5;
        let g = ConvGeom {
            h: 8,
            w: 8,
            cin: 32,
            k: 1,
            stride: 1,
            pad: 0,
            oh: 8,
            ow: 8,
        };
        let x = f32s(64 * 32, &mut seed);
        let (m, _) = affine(64, 32, 32, &mut seed);
        let wr = WeightRef::Q4(&m);
        let dev = be.upload(&wr, 64, 32).unwrap();
        let mut y = vec![0f32; 64 * 64];
        let mut job = Job {
            w: wref(&wr),
            dev: &dev,
            n_out: 64,
            y: &mut y,
        };
        assert!(!be.conv2d(&x, &g, None, &mut job), "no affine convolution kernel");
        // A group count that does not divide the channels.
        let w = bf16(64 * 32, &mut seed);
        let wr = WeightRef::Bf16(&w);
        let dev = be.upload(&wr, 64, 32).unwrap();
        let mut job = Job {
            w: wref(&wr),
            dev: &dev,
            n_out: 64,
            y: &mut y,
        };
        let (ga, be0) = (vec![1f32; 32], vec![0f32; 32]);
        let n = NormSpec {
            kind: NormKind::Group(5),
            eps: 1e-5,
            gamma: &ga,
            beta: &be0,
            silu: false,
        };
        assert!(!be.conv2d(&x, &g, Some(&n), &mut job));
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_ref(q: &[f32], k: &[f32], v: &[f32], tq: usize, tk: usize, heads: usize, dh: usize, causal: bool) -> Vec<f32> {
        let d = heads * dh;
        let mut o = vec![0f32; tq * d];
        let scale = 1.0 / (dh as f64).sqrt();
        for h in 0..heads {
            for i in 0..tq {
                let lim = if causal { (i + 1).min(tk) } else { tk };
                let s: Vec<f64> = (0..lim)
                    .map(|j| {
                        (0..dh)
                            .map(|c| q[i * d + h * dh + c] as f64 * k[j * d + h * dh + c] as f64)
                            .sum::<f64>()
                            * scale
                    })
                    .collect();
                let m = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let e: Vec<f64> = s.iter().map(|a| (a - m).exp()).collect();
                let sum: f64 = e.iter().sum();
                for c in 0..dh {
                    o[i * d + h * dh + c] = ((0..lim).map(|j| e[j] * v[j * d + h * dh + c] as f64).sum::<f64>() / sum) as f32;
                }
            }
        }
        o
    }

    #[test]
    fn attention_matches_definition() {
        let Some(be) = backend() else { return };
        let mut seed = 6;
        for (tq, tk, heads, dh) in [
            (100, 100, 8, 64),
            (64, 64, 4, 128),
            (70, 130, 3, 40), // dh not a multiple of 32, cross attention
            (130, 70, 2, 33), // more queries than keys
            (1, 5, 1, 32),
            (5, 1, 2, 16),
            (1024, 1024, 16, 64), // a prefill chunk
        ] {
            let d = heads * dh;
            let (q, k, v) = (f32s(tq * d, &mut seed), f32s(tk * d, &mut seed), f32s(tk * d, &mut seed));
            for causal in [false, true] {
                let mut out = vec![f32::NAN; tq * d];
                assert!(be.attention(&q, &k, &v, tq, tk, heads, dh, causal, &mut out));
                let r = attention_ref(&q, &k, &v, tq, tk, heads, dh, causal);
                let e = row_err(&out, &r, d);
                assert!(e < 1e-3, "{tq}x{tk} {heads}x{dh} causal {causal}: error {e}");
            }
        }
    }

    /// The rank-one score bias (Chroma's token mask): against the definition in f64.
    #[test]
    fn attention_bias_matches_definition() {
        let Some(be) = backend() else { return };
        let mut seed = 16;
        for (tq, tk, heads, dh) in [(100usize, 100usize, 4usize, 128usize), (70, 130, 3, 40), (5, 1, 2, 16)] {
            let d = heads * dh;
            let (q, k, v) = (f32s(tq * d, &mut seed), f32s(tk * d, &mut seed), f32s(tk * d, &mut seed));
            let qb: Vec<f32> = (0..tq).map(|i| (i % 3) as f32).collect();
            let kb: Vec<f32> = (0..tk).map(|j| if j % 4 == 0 { 0.0 } else { 1.0 }).collect();
            let mut out = vec![f32::NAN; tq * d];
            assert!(be.attention_bias(&q, &k, &v, tq, tk, heads, dh, &qb, &kb, &mut out));
            let mut r = vec![0f32; tq * d];
            let scale = 1.0 / (dh as f64).sqrt();
            for h in 0..heads {
                for i in 0..tq {
                    let s: Vec<f64> = (0..tk)
                        .map(|j| {
                            (0..dh)
                                .map(|c| q[i * d + h * dh + c] as f64 * k[j * d + h * dh + c] as f64)
                                .sum::<f64>()
                                * scale
                                + (qb[i] * kb[j]) as f64
                        })
                        .collect();
                    let m = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                    let e: Vec<f64> = s.iter().map(|a| (a - m).exp()).collect();
                    let sum: f64 = e.iter().sum();
                    for c in 0..dh {
                        r[i * d + h * dh + c] = ((0..tk).map(|j| e[j] * v[j * d + h * dh + c] as f64).sum::<f64>() / sum) as f32;
                    }
                }
            }
            let e = row_err(&out, &r, d);
            assert!(e < 1e-3, "{tq}x{tk} {heads}x{dh}: error {e}");
        }
    }

    /// CUDA contexts are per thread: everything must work from a thread other than the one that
    /// created the backend (a host loading on one thread and generating on another).
    #[test]
    fn works_from_another_thread() {
        let Some(be) = backend() else { return };
        let be = std::sync::Arc::new(be);
        let (n_out, n_in, t) = (64, 64, 64);
        let mut seed = 7;
        let w = bf16(n_out * n_in, &mut seed);
        let x = input(t, n_in, &mut seed);
        let (b2, w2, x2) = (be.clone(), w.clone(), x.clone());
        let y = std::thread::spawn(move || run_matmul(&b2, &WeightRef::Bf16(&w2), n_out, n_in, &x2, t))
            .join()
            .expect("matmul from another thread");
        assert!(row_err(&y, &gemm_ref(&dense_bf(&w), n_out, n_in, &x, t), n_out) < 1e-4);
        // Weights uploaded here, used there.
        let wr = WeightRef::Bf16(&w);
        let dev = be.upload(&wr, n_out, n_in).unwrap();
        let (r, b3, x3) = (gemm_ref(&dense_bf(&w), n_out, n_in, &x, t), be.clone(), x.clone());
        std::thread::scope(|s| {
            s.spawn(|| {
                let mut y = vec![0f32; t * n_out];
                let mut jobs = [Job {
                    w: WeightRef::Bf16(&w),
                    dev: &dev,
                    n_out,
                    y: &mut y,
                }];
                assert!(b3.matmul(&x3, t, n_in, &mut jobs));
                assert!(row_err(&y, &r, n_out) < 1e-4);
            });
        });
    }

    /// One device shared by racing threads: the staging buffers must not mix their work up.
    /// The routed experts against their definition in f64: fused affine Q4 gate/up with SiLU,
    /// split bf16 gate and up with tanh GELU and with the clamped SiLU; experts that get no
    /// tokens, segments of whole and partial tiles, and `y` added to rather than overwritten.
    #[test]
    fn moe_matches_definition() {
        use crate::gpu::MoeAct;
        let Some(be) = backend() else { return };
        let (n_exp, h, mi, k) = (6, 128, 64, 2);
        let mut seed = 11;
        for (case, act) in [
            MoeAct::Silu,
            MoeAct::GeluTanh,
            MoeAct::SiluClamp(0.4),
            MoeAct::SwigluOai { alpha: 1.702, limit: 0.4 },
        ]
        .into_iter()
        .enumerate()
        {
            let split = case > 0;
            // Dense values of each expert's projections next to their storage.
            let (mut gq, mut gd, mut ub, mut ud, mut dq, mut dd) = (vec![], vec![], vec![], vec![], vec![], vec![]);
            for _ in 0..n_exp {
                if split {
                    let (g, u) = (bf16(mi * h, &mut seed), bf16(mi * h, &mut seed));
                    gd.push(dense_bf(&g));
                    ud.push(dense_bf(&u));
                    gq.push(None);
                    ub.push(Some((g, u)));
                } else {
                    // The repacked matrix (its offsets are rounded from the MLX biases).
                    let (m, _) = affine(2 * mi, h, 64, &mut seed);
                    gd.push(dense_q4(&m));
                    gq.push(Some(m));
                    ub.push(None);
                }
                let (m, _) = affine(h, mi, 32, &mut seed);
                dd.push(dense_q4(&m));
                dq.push(m);
            }
            let gate_up: Vec<WeightRef> = (0..n_exp)
                .map(|e| match (&gq[e], &ub[e]) {
                    (Some(m), _) => WeightRef::Q4(m),
                    (_, Some((g, _))) => WeightRef::Bf16(g),
                    _ => unreachable!(),
                })
                .collect();
            let up: Vec<WeightRef> = ub.iter().flatten().map(|(_, u)| WeightRef::Bf16(u)).collect();
            let down: Vec<WeightRef> = dq.iter().map(WeightRef::Q4).collect();
            let dev = be
                .upload_moe(&gate_up, split.then_some(&up[..]), &down, h, mi, act)
                .expect("upload_moe");
            // Expert 4 gets no tokens; expert 0 more than one tile.
            let t = 90;
            let routes: Vec<Vec<(usize, f32)>> = (0..t)
                .map(|i| {
                    let a = if i < 70 { 0 } else { [1, 2, 3, 5][i % 4] };
                    vec![
                        (a, 0.25 + rnd(&mut seed).abs()),
                        ([1, 2, 3, 5][(i / 3) % 4], 0.1 + rnd(&mut seed).abs()),
                    ]
                })
                .map(|mut r: Vec<(usize, f32)>| {
                    if r[0].0 == r[1].0 {
                        r[1].0 = if r[0].0 == 1 { 2 } else { 1 };
                    }
                    r
                })
                .collect();
            assert_eq!(routes[0].len(), k);
            let x = f32s(t * h, &mut seed);
            let y0 = f32s(t * h, &mut seed);
            let mut y = y0.clone();
            assert!(be.moe(&x, t, h, mi, &routes, &dev, &mut y), "moe declined");
            let mut r = vec![0f32; t * h];
            for ti in 0..t {
                let xr = &x[ti * h..(ti + 1) * h];
                let mut acc: Vec<f64> = y0[ti * h..(ti + 1) * h].iter().map(|&v| v as f64).collect();
                for &(e, w) in &routes[ti] {
                    let dot = |m: &[f32], row: usize, n: usize, v: &[f64]| -> f64 { (0..n).map(|c| m[row * n + c] as f64 * v[c]).sum() };
                    let xv: Vec<f64> = xr.iter().map(|&v| v as f64).collect();
                    let a: Vec<f64> = (0..mi)
                        .map(|j| {
                            let (g, u) = if split {
                                (dot(&gd[e], j, h, &xv), dot(&ud[e], j, h, &xv))
                            } else {
                                (dot(&gd[e], j, h, &xv), dot(&gd[e], mi + j, h, &xv))
                            };
                            match act {
                                MoeAct::Silu => g / (1.0 + (-g).exp()) * u,
                                MoeAct::GeluTanh => 0.5 * g * (1.0 + (0.7978845608 * (g + 0.044715 * g * g * g)).tanh()) * u,
                                MoeAct::SiluClamp(l) => {
                                    let (g, l) = (g.min(l as f64), l as f64);
                                    g / (1.0 + (-g).exp()) * u.clamp(-l, l)
                                }
                                MoeAct::SwigluOai { alpha, limit } => {
                                    let (g, l) = (g.min(limit as f64), limit as f64);
                                    (u.clamp(-l, l) + 1.0) * g / (1.0 + (-(alpha as f64) * g).exp())
                                }
                                MoeAct::Situ { .. } => unreachable!("not a device activation"),
                            }
                        })
                        .collect();
                    for (c, o) in acc.iter_mut().enumerate() {
                        *o += w as f64 * dot(&dd[e], c, mi, &a);
                    }
                }
                for (c, o) in acc.iter().enumerate() {
                    r[ti * h + c] = *o as f32;
                }
            }
            let e = row_err(&y, &r, h);
            assert!(e < 1e-4, "{act:?}: error {e}");
            // The same experts as transient copies (streamed weights): the same result.
            let tdev = be
                .upload_moe_transient(&gate_up, split.then_some(&up[..]), &down, h, mi, act)
                .expect("upload_moe_transient");
            let mut y2 = y0.clone();
            assert!(be.moe(&x, t, h, mi, &routes, &tdev, &mut y2), "moe declined (transient)");
            assert!(y2 == y, "{act:?}: transient experts differ");
            drop(tdev);
        }
    }

    /// Routed experts stored as GGUF blocks (a streamed DeepSeek V4 / V4.1 prompt), fused and
    /// split gate / up, against the definition in f64 over the dequantized rows; an activation
    /// that does not bound the down projection's input is declined.
    #[test]
    fn moe_gguf_experts_match_definition() {
        use crate::ggml::{GgmlType, GgufMatrix, random_blocks};
        use crate::gpu::MoeAct;
        let Some(be) = backend() else { return };
        let (n_exp, h, mi, k, lim) = (5usize, 256usize, 256usize, 2usize, 10f32);
        let mut seed = 23;
        for (kind, split) in [
            (GgmlType::IQ1_S, false),
            (GgmlType::Q2_K, true),
            (GgmlType::IQ2_XXS, true),
            (GgmlType::Q4_K, false),
        ] {
            if !gg_supported(kind) {
                continue;
            }
            let mut mat = |n_out: usize, n_in: usize| {
                let bytes = random_blocks(kind, n_out * n_in / kind.block_size(), &mut seed);
                let m = GgufMatrix::from_bytes(kind, &bytes, n_out, n_in).unwrap();
                let mut d = vec![0f32; n_out * n_in];
                m.dequantize_rows(0, n_out, &mut d);
                (m, d)
            };
            let g_rows = if split { mi } else { 2 * mi };
            let gs: Vec<_> = (0..n_exp).map(|_| mat(g_rows, h)).collect();
            let us: Vec<_> = (0..if split { n_exp } else { 0 }).map(|_| mat(mi, h)).collect();
            let ds: Vec<_> = (0..n_exp).map(|_| mat(h, mi)).collect();
            let gate_up: Vec<WeightRef> = gs.iter().map(|(m, _)| WeightRef::Gguf(m)).collect();
            let up: Vec<WeightRef> = us.iter().map(|(m, _)| WeightRef::Gguf(m)).collect();
            let down: Vec<WeightRef> = ds.iter().map(|(m, _)| WeightRef::Gguf(m)).collect();
            let upo = split.then_some(&up[..]);
            assert!(
                be.upload_moe_transient(&gate_up, upo, &down, h, mi, MoeAct::Silu).is_none(),
                "{kind}: an unbounded activation was taken"
            );
            assert!(
                be.upload_moe(&gate_up, upo, &down, h, mi, MoeAct::SiluClamp(lim)).is_none(),
                "{kind}: resident experts were taken"
            );
            let Some(dev) = be.upload_moe_transient(&gate_up, upo, &down, h, mi, MoeAct::SiluClamp(lim)) else {
                // (A format without device kernels on this card.)
                continue;
            };
            // Expert 3 gets no tokens; expert 0 more than one tile.
            let t = 100;
            let routes: Vec<Vec<(usize, f32)>> = (0..t)
                .map(|i| {
                    let a = if i < 70 { 0 } else { [1, 2, 4][i % 3] };
                    let b = [1, 2, 4][(i / 3) % 3];
                    let b = if a == b { [2, 4, 1][(i / 3) % 3] } else { b };
                    vec![(a, 0.25 + rnd(&mut seed).abs()), (b, 0.1 + rnd(&mut seed).abs())]
                })
                .collect();
            assert_eq!(routes[0].len(), k);
            // Inputs large enough for the clamp to act on some rows.
            let x: Vec<f32> = f32s(t * h, &mut seed).iter().map(|v| v * 8.0).collect();
            let y0 = f32s(t * h, &mut seed);
            let mut y = y0.clone();
            assert!(be.moe(&x, t, h, mi, &routes, &dev, &mut y), "{kind}: moe declined");
            let dot = |m: &[f32], row: usize, n: usize, v: &[f64]| -> f64 { (0..n).map(|c| m[row * n + c] as f64 * v[c]).sum() };
            let (mut r, mut clamped) = (vec![0f32; t * h], 0usize);
            for ti in 0..t {
                let xv: Vec<f64> = x[ti * h..(ti + 1) * h].iter().map(|&v| v as f64).collect();
                let mut acc: Vec<f64> = y0[ti * h..(ti + 1) * h].iter().map(|&v| v as f64).collect();
                for &(e, w) in &routes[ti] {
                    let a: Vec<f64> = (0..mi)
                        .map(|j| {
                            let (g, u) = if split {
                                (dot(&gs[e].1, j, h, &xv), dot(&us[e].1, j, h, &xv))
                            } else {
                                (dot(&gs[e].1, j, h, &xv), dot(&gs[e].1, mi + j, h, &xv))
                            };
                            let l = lim as f64;
                            clamped += (g > l || u.abs() > l) as usize;
                            let g = g.min(l);
                            g / (1.0 + (-g).exp()) * u.clamp(-l, l)
                        })
                        .collect();
                    for (c, o) in acc.iter_mut().enumerate() {
                        *o += w as f64 * dot(&ds[e].1, c, mi, &a);
                    }
                }
                for (c, o) in acc.iter().enumerate() {
                    r[ti * h + c] = *o as f32;
                }
            }
            let e = row_err(&y, &r, h);
            eprintln!("{kind} split={split}: error {e:.2e}, {clamped} clamped");
            assert!(e < 1e-3, "{kind}: error {e}");
            // A row past what the f16 halves hold is declined, with nothing written.
            let mut big = x.clone();
            big[5] = 40000.0;
            let mut y2 = y0.clone();
            assert!(
                !be.moe(&big, t, h, mi, &routes, &dev, &mut y2),
                "{kind}: a row past the halves was taken"
            );
            assert!(y2 == y0);
        }
    }

    /// NVRTC only, no device required. The full GGML source uses
    /// Ampere warp reductions and async copies, absent on Turing.
    #[test]
    #[ignore = "requires NVRTC with sm_75 support"]
    fn turing_native_row_modules_compile() {
        for (id, rows, defs) in [
            (30, 1, ""),
            (30, 0, ""),
            (200, 0, ""),
            (201, 0, "#define SCALES_F16 1\n"),
            (201, 0, "#define PACKED_MXFP4 1\n"),
        ] {
            let (src, _) = CudaBackend::gg_source(id, rows, defs, true);
            nvrtc_image_as(&src, "ggml.cu", (7, 5), true, None).unwrap();
        }
    }

    #[test]
    fn native_rows_match_full_modules() {
        use crate::ggml::GgmlType::BF16;
        let Some(be) = backend() else { return };
        if !crate::qwen::prefill_gpu(usize::MAX, "plan") {
            return;
        }
        let (n_in, n_out) = (512, 320);
        let mut seed = 11;
        let a = bf16(n_in * n_out, &mut seed);
        let b = bf16(n_in * n_out, &mut seed);
        let (aq8, bq8) = (quantize_bf16(&a, n_out, n_in), quantize_bf16(&b, n_out, n_in));
        let (aq4, bq4) = (quantize_q4(&a, n_out, n_in), quantize_q4(&b, n_out, n_in));
        let x = input(8, n_in, &mut seed);
        for (fmt, (wa, wb)) in [
            (WeightRef::Bf16(&a), WeightRef::Bf16(&b)),
            (WeightRef::Q8(&aq8), WeightRef::Q8(&bq8)),
            (WeightRef::Q4(&aq4), WeightRef::Q4(&bq4)),
        ]
        .into_iter()
        .enumerate()
        {
            let da = be.upload(&wa, n_out, n_in).unwrap();
            let db = be.upload(&wb, n_out, n_in).unwrap();
            let run = |x: &[f32]| {
                let mut result = Vec::new();
                for t in [1, 3, 8] {
                    let (mut first, mut pair) = (vec![f32::NAN; t * n_out], vec![f32::NAN; t * n_out]);
                    let mut jobs = [
                        crate::gpu::RowsJob {
                            w: wref(&wa),
                            dev: &da,
                            up: None,
                            n_out,
                            y: &mut first,
                        },
                        crate::gpu::RowsJob {
                            w: wref(&wa),
                            dev: &da,
                            up: Some((wref(&wb), &db)),
                            n_out,
                            y: &mut pair,
                        },
                    ];
                    assert!(crate::gpu::quant_rows(|| be.matvec_rows(&x[..t * n_in], t, n_in, &mut jobs)));
                    result.extend(first.into_iter().chain(pair).map(f32::to_bits));
                }
                result
            };
            let short = run(&x);
            let mut buf = vec![0.0; x.len() + 1];
            let offset = usize::from((buf.as_ptr() as usize).is_multiple_of(16));
            let shifted = &mut buf[offset..offset + x.len()];
            shifted.copy_from_slice(&x);
            assert_eq!(short, run(shifted));
            if be.sm == (7, 5) {
                let id = if fmt == 0 {
                    BF16.id()
                } else {
                    CudaBackend::QUANT_FORMATS[fmt - 1].0
                };
                assert!(be.gg[&id].get().is_none());
                continue;
            }
            if fmt == 0 {
                let specialized = mv_rows(BF16, be.integrated) == 0;
                assert_eq!(be.bf16_rows.get().is_some(), specialized);
                assert_eq!(be.gg[&BF16.id()].get().is_none(), specialized);
                let full = be.gg_kernels(BF16).unwrap();
                assert_eq!(be.bf16_row_kernels().unwrap().mv, full.mv);
            } else {
                let i = fmt - 1;
                let specialized = be.host_rows && be.sm == (12, 1);
                let (id, name, defs) = CudaBackend::QUANT_FORMATS[i];
                assert_eq!(be.quant_rows[i].get().is_some(), specialized);
                assert_eq!(be.gg[&id].get().is_none(), specialized);
                let full = be.native_gg_kernels(id, name, defs).unwrap();
                assert_eq!(be.quant_row_kernels(i).unwrap().mv, full.mv);
            }
            assert_eq!(short, run(&x));
        }
    }

    /// `matvec_rows` over GGUF weights (the prompt's LM head, a draft's rows): 1 to 4 rows, a
    /// plain matrix and a gate / up pair, against the CPU's dequantized rows in f64.
    #[test]
    fn ggml_matvec_rows_match_definition() {
        use crate::ggml::{GgmlType, GgufMatrix, random_blocks};
        let Some(be) = backend() else { return };
        let (n_out, n_in) = (300usize, 512usize);
        let mut seed = 9;
        let mats: Vec<(GgufMatrix, Vec<f32>)> = [GgmlType::Q4_K, GgmlType::Q4_K, GgmlType::Q6_K]
            .into_iter()
            .map(|kind| {
                let bytes = random_blocks(kind, n_out * n_in / kind.block_size(), &mut seed);
                let m = GgufMatrix::from_bytes(kind, &bytes, n_out, n_in).unwrap();
                let mut d = vec![0f32; n_out * n_in];
                m.dequantize_rows(0, n_out, &mut d);
                (m, d)
            })
            .collect();
        let devs: Vec<DeviceWeight> = mats
            .iter()
            .map(|(m, _)| be.upload(&WeightRef::Gguf(m), n_out, n_in).unwrap())
            .collect();
        for t in 1..=8usize {
            let x: Vec<f32> = (0..t * n_in).map(|_| rnd(&mut seed) * 2.0).collect();
            let (mut y0, mut y1) = (vec![0f32; t * n_out], vec![0f32; t * n_out]);
            let mut jobs = [
                crate::gpu::RowsJob {
                    w: WeightRef::Gguf(&mats[2].0),
                    dev: &devs[2],
                    up: None,
                    n_out,
                    y: &mut y0,
                },
                crate::gpu::RowsJob {
                    w: WeightRef::Gguf(&mats[0].0),
                    dev: &devs[0],
                    up: Some((WeightRef::Gguf(&mats[1].0), &devs[1])),
                    n_out,
                    y: &mut y1,
                },
            ];
            assert!(be.matvec_rows(&x, t, n_in, &mut jobs), "matvec_rows declined {t} rows");
            let dot = |d: &[f32], j: usize, o: usize| -> (f64, f64) {
                let (row, xr) = (&d[o * n_in..(o + 1) * n_in], &x[j * n_in..(j + 1) * n_in]);
                let v = row.iter().zip(xr).map(|(&a, &b)| a as f64 * b as f64).sum();
                let m = row.iter().zip(xr).map(|(&a, &b)| (a as f64 * b as f64).abs()).sum();
                (v, m)
            };
            for j in 0..t {
                for o in 0..n_out {
                    let (v, m) = dot(&mats[2].1, j, o);
                    assert!((y0[j * n_out + o] as f64 - v).abs() < 2e-6 * (m + 1e-3), "plain row {j} {o}");
                    let ((g, mg), (u, mu)) = (dot(&mats[0].1, j, o), dot(&mats[1].1, j, o));
                    let want = g / (1.0 + (-g).exp()) * u;
                    let e = (y1[j * n_out + o] as f64 - want).abs() / ((mg + 1e-3) * (mu + 1e-3));
                    assert!(e < 2e-6, "pair row {j} {o}: {e:.2e}");
                }
            }
        }
    }

    #[test]
    fn packed_products_decline_misaligned_inputs() {
        let Some(be) = backend() else { return };
        let x = [1.0f32; 129];
        let offset = usize::from((x.as_ptr() as usize).is_multiple_of(16));
        let mut y = [5.0; 32];
        let mut jobs = [crate::gpu::PackedJob {
            codes: &[17; 2048],
            scales: &[127; 128],
            n_in: 128,
            n_out: 32,
            t: 1,
            x: &x[offset..offset + 128],
            y: &mut y,
        }];
        assert!(!be.matvec_packed(&mut jobs));
        assert_eq!(y, [5.0; 32]);
    }

    /// `pin_pages` locks the pages a slice lies in, wherever it starts and ends in them: the
    /// process's locked memory (`VmLck`) grows by them where the system allows the lock, and
    /// nothing is read or changed.
    #[test]
    fn pin_pages_locks_the_range() {
        fn locked_kb() -> Option<u64> {
            let s = std::fs::read_to_string("/proc/self/status").ok()?;
            s.lines().find(|l| l.starts_with("VmLck:"))?.split_whitespace().nth(1)?.parse().ok()
        }
        // (An empty range has no page to lock; where pages cannot be locked, Windows, any
        // other range is refused.)
        assert!(pin_pages(&[]));
        let v = vec![7u8; 1 << 20];
        let before = locked_kb();
        let ok = pin_pages(&v[1000..(1 << 20) - 1000]);
        if cfg!(not(unix)) {
            assert!(!ok, "a range was locked where it cannot be");
        }
        if let (true, Some(b), Some(a)) = (ok, before, locked_kb()) {
            assert!(a >= b + 512, "locked {b} kB before and {a} kB after a megabyte");
        }
        assert!(v.iter().all(|&x| x == 7));
    }

    /// `matvec_packed`: MXFP4 as Mistral 5's releases store it, read where the host has it, 1
    /// to 16 rows a matrix and several matrices a submission, against the stored values in
    /// f64; each row its own bits whatever the rows beside it, and whether the matrices are
    /// of one shape (one launch for them all) or not (a launch each). Declined (false) by a
    /// device that does not read the host's pages.
    #[test]
    fn packed_mxfp4_rows_match_definition() {
        let Some(be) = backend() else { return };
        for shape in [(97, 64), (96, 160), (97, 128), (98, 768), (18, 4096)] {
            // Each shape runs with all group sizes from one to eight. A
            // mixed shape also exercises the single-matrix launches,
            // including the plain matvec for one token.
            let one = packed_rows_case(&be, &[shape, shape]);
            for other in [(2, 256), (5, 32)] {
                let each = packed_rows_case(&be, &[shape, other]);
                if let (Some(a), Some(b)) = (&each, &one) {
                    assert!(
                        a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
                        "one launch and a launch each differ for {shape:?} beside {other:?}"
                    );
                }
            }
        }
        if be.host_rows {
            // Six groups of inputs exercise reuse of both shared tiles.
            let group = packed_rows_case(&be, &[(64, 768); 67]).unwrap();
            let single = packed_rows_case(&be, &[(64, 768)]).unwrap();
            assert_eq!(group, single);
            // A large heterogeneous batch takes individual launches,
            // including partial blocks in the final matrix.
            let mut mixed = [(64, 128); 65];
            mixed[64] = (67, 128);
            let one = packed_rows_case(&be, &mixed[..1]).unwrap();
            let each = packed_rows_case(&be, &mixed).unwrap();
            assert_eq!(one, each);
            if be.sm == (12, 1) {
                let kernels = be.packed_kernels().unwrap();
                assert!(!kernels.mvj4.is_null() && !kernels.mvj4t16.is_null());
                assert_eq!(be.packed_rows_max(4096, 768), 16);
                assert_eq!(be.packed_rows_max(8192, 768), ROWS_MAX);
                assert_eq!(be.packed_rows_max(63, 768), ROWS_MAX);
                packed_rows_case(&be, &[(64, 128), (32, 768)]).unwrap();
            }
        }
    }

    /// `matvec_inplace`: a GGUF file's matrices read where the host has them, 1 to 8 rows a
    /// matrix, several matrices a submission, against
    /// the dequantized rows in f64; each row its own bits whatever the rows beside it and
    /// whether the matrices go as one launch (one shape) or one each. A lock the system
    /// cannot give (no room) declines, says so once, and the matrices are read in place
    /// again once locked memory was given back.
    #[test]
    fn inplace_ggml_rows_match_definition() {
        use crate::ggml::{GgmlType, GgufMatrix, random_blocks};
        let Some(be) = backend() else { return };
        if !be.host_rows {
            let m = GgufMatrix::from_bytes(GgmlType::Q8_0, &random_blocks(GgmlType::Q8_0, 64, &mut 3), 32, 64).unwrap();
            let (x, mut y) = (vec![0.5f32; 64], vec![0f32; 32]);
            let mut jobs = [crate::gpu::InplaceJob {
                w: &m,
                t: 1,
                x: &x,
                y: &mut y,
            }];
            assert!(!be.takes_inplace(GgmlType::Q8_0, 64) && !be.matvec_inplace(&mut jobs));
            eprintln!("this device does not read the host's memory in place: skipped");
            return;
        }
        let mut seed = 31;
        for kind in [
            GgmlType::Q4_K,
            GgmlType::Q5_K,
            GgmlType::Q6_K,
            GgmlType::Q8_0,
            GgmlType::Q4_0,
            GgmlType::F16,
            GgmlType::MXFP4,
            GgmlType::Q3_K,
            GgmlType::IQ4_XS,
        ] {
            assert!(be.takes_inplace(kind, 256), "{kind}");
            let mut first: Vec<Vec<f32>> = Vec::new();
            // (And a tiny model's shapes, for the formats read a block of 32 values at a
            // time: the others are declined at that width.)
            let small = be.takes_inplace(kind, 64);
            if !small && kind.block_size() <= 32 {
                let m = GgufMatrix::from_bytes(kind, &random_blocks(kind, 64, &mut 5), 32, 64).unwrap();
                let (x, mut y) = (vec![0.5f32; 64], vec![0f32; 32]);
                let mut jobs = [crate::gpu::InplaceJob {
                    w: &m,
                    t: 1,
                    x: &x,
                    y: &mut y,
                }];
                assert!(!be.matvec_inplace(&mut jobs), "{kind}: rows of 64 values taken");
            }
            let mut cases = vec![vec![(96usize, 256usize); 3], vec![(96, 256), (40, 512)]];
            if small {
                cases.push(vec![(128, 64); 5]);
                cases.push(vec![(64, 128); 5]);
            }
            for (case, shapes) in cases.into_iter().enumerate() {
                // (Other values a matrix, the first one's the same in every case.)
                let mats: Vec<(GgufMatrix, Vec<f32>)> = shapes
                    .iter()
                    .enumerate()
                    .map(|(i, &(n_out, n_in))| {
                        let bytes = random_blocks(kind, n_out * n_in / kind.block_size(), &mut (77 + i as u64));
                        let m = GgufMatrix::from_bytes(kind, &bytes, n_out, n_in).unwrap();
                        let mut d = vec![0f32; n_out * n_in];
                        m.dequantize_rows(0, n_out, &mut d);
                        (m, d)
                    })
                    .collect();
                let mut alone: Vec<Vec<f32>> = Vec::new();
                for t in [1usize, 2, 3, 5, 8] {
                    let xs: Vec<Vec<f32>> = shapes
                        .iter()
                        .map(|&(_, n_in)| {
                            (0..t * n_in)
                                .map(|i| {
                                    if i < n_in {
                                        ((i * 13 + 5) % 31) as f32 / 9.0 - 1.5
                                    } else {
                                        rnd(&mut seed) * 2.0
                                    }
                                })
                                .collect()
                        })
                        .collect();
                    let mut ys: Vec<Vec<f32>> = shapes.iter().map(|&(n_out, _)| vec![0f32; t * n_out]).collect();
                    let mut jobs: Vec<crate::gpu::InplaceJob> = mats
                        .iter()
                        .zip(xs.iter().zip(ys.iter_mut()))
                        .map(|(m, (x, y))| crate::gpu::InplaceJob { w: &m.0, t, x, y })
                        .collect();
                    assert!(be.matvec_inplace(&mut jobs), "{kind}: matvec_inplace declined {t} rows");
                    drop(jobs);
                    for (k, &(n_out, n_in)) in shapes.iter().enumerate() {
                        for j in 0..t {
                            for o in 0..n_out {
                                let (row, xr) = (&mats[k].1[o * n_in..(o + 1) * n_in], &xs[k][j * n_in..(j + 1) * n_in]);
                                let v: f64 = row.iter().zip(xr).map(|(&a, &b)| a as f64 * b as f64).sum();
                                let m: f64 = row.iter().zip(xr).map(|(&a, &b)| (a as f64 * b as f64).abs()).sum();
                                let got = ys[k][j * n_out + o] as f64;
                                assert!(
                                    (got - v).abs() < 2e-6 * (m + 1e-3),
                                    "{kind}, matrix {k}, row {j} of {t}, output {o}: {got} against {v}"
                                );
                            }
                        }
                        if t == 1 {
                            alone.push(ys[k].clone());
                        }
                        assert!(
                            ys[k][..n_out].iter().zip(&alone[k]).all(|(a, b)| a.to_bits() == b.to_bits()),
                            "{kind}, matrix {k}: row 0 of {t} rows is not its own bits"
                        );
                    }
                }
                if case < 2 {
                    first.push(alone.swap_remove(0));
                }
                // The matrices go away: their pages are given back.
                let mem: Vec<(usize, usize)> = mats.iter().map(|m| (m.0.data.as_ptr() as usize, m.0.data.len())).collect();
                assert!(be.locked_inplace() > 0);
                be.unlock_inplace(&mem);
                assert_eq!(be.locked_inplace(), 0, "{kind}: locked memory left after the matrices");
            }
            assert!(
                first[0].iter().zip(&first[1]).all(|(a, b)| a.to_bits() == b.to_bits()),
                "{kind}: one launch and a launch each differ"
            );
        }
        // No room for a lock: declined, and nothing is read in place until memory is given back.
        let kind = GgmlType::Q4_K;
        let mk = |seed: &mut u64| GgufMatrix::from_bytes(kind, &random_blocks(kind, 64, seed), 64, 256).unwrap();
        let (a, b) = (mk(&mut seed), mk(&mut seed));
        let x = vec![0.25f32; 256];
        let run = |m: &GgufMatrix| {
            let mut y = vec![0f32; 64];
            let mut jobs = [crate::gpu::InplaceJob {
                w: m,
                t: 1,
                x: &x,
                y: &mut y,
            }];
            be.matvec_inplace(&mut jobs).then_some(y)
        };
        let want = run(&a).expect("a matrix read in place");
        assert_eq!(be.locked_inplace(), a.data.len() as u64);
        let lost = crate::batch::host_fallbacks().0;
        set_lock_room(Some(0));
        // A refused background prelock must leave the running request
        // free to use previously locked weights.
        assert!(!be.lock_inplace(&[(b.data.as_ptr() as usize, b.data.len())]));
        assert!(be.takes_inplace(kind, 256));
        assert_eq!(run(&a).as_ref(), Some(&want));
        assert_eq!(be.locked_inplace(), a.data.len() as u64);
        assert!(run(&b).is_none(), "a lock without room was taken");
        assert!(crate::batch::host_fallbacks().0 > lost, "the refused lock was not reported");
        assert!(
            !be.takes_inplace(kind, 256) && run(&a).is_none(),
            "read in place after a refused lock"
        );
        // (The next request is told as well: its matrices are the host's for the same reason.)
        let _ = crate::batch::take_on_host();
        let lost = crate::batch::host_fallbacks().0;
        assert!(run(&a).is_none());
        assert!(crate::batch::host_fallbacks().0 > lost, "a later request was not told");
        set_lock_room(None);
        be.unlock_inplace(&[(a.data.as_ptr() as usize, a.data.len())]);
        assert_eq!(be.locked_inplace(), 0);
        assert_eq!(run(&a), Some(want), "not read in place again once memory was given back");
        assert!(run(&b).is_some());
        assert_eq!(be.locked_inplace(), (a.data.len() + b.data.len()) as u64);
        be.unlock_inplace(&[(a.data.as_ptr() as usize, a.data.len()), (b.data.as_ptr() as usize, b.data.len())]);
    }

    /// The 2048 selected positions of a sparse Mistral 5 prompt on a
    /// device that reads host pages. Exercise both head counts, a partial
    /// final chunk and noncontiguous positions, comparing every bit.
    #[test]
    fn sparse_mqa_matches_cpu() {
        let Some(be) = backend() else { return };
        if !be.host_rows {
            return;
        }
        for (heads, rows) in [(16, 8), (32, 31)] {
            sparse_mqa_case(&be, heads, rows, 4096, false);
        }
        for (heads, rows) in [(16, 33), (16, 257), (32, 131)] {
            sparse_mqa_case(&be, heads, rows, 4096, false);
            if cfg!(target_arch = "aarch64") {
                sparse_mqa_case(&be, heads, rows, 1537, false);
            }
        }
    }

    #[test]
    #[ignore]
    fn sparse_mqa_bench() {
        let Some(be) = backend() else { return };
        if !be.host_rows {
            return;
        }
        for heads in [16, 32] {
            for rows in [4, 8, 16, 32, 128, 512] {
                sparse_mqa_case(&be, heads, rows, 65536, true);
                if cfg!(target_arch = "aarch64") && rows >= 32 {
                    sparse_mqa_case(&be, heads, rows, 2048, true);
                }
            }
        }
    }

    fn sparse_mqa_case(be: &CudaBackend, heads: usize, rows: usize, positions: usize, time: bool) {
        const HD: usize = 256;
        let mut seed = 123u64;
        let mut fill = |n| (0..n).map(|_| rnd(&mut seed) * 2.).collect::<Vec<f32>>();
        let q = fill(rows * heads * HD);
        let (k, v) = (fill(positions * HD), fill(positions * HD));
        let mut cache = crate::model::LayerCache::new(1, HD);
        cache.push(&k, &v, positions);
        let start = positions - rows;
        let dense = positions <= 2048;
        let step = (start / 2048).max(1);
        let sel: Vec<Option<Vec<u32>>> = (0..rows)
            .map(|r| Some((0..2048).map(|i| (r + i * step + ((73 * i + 7 * r) % step)) as u32).collect()))
            .collect();
        let mut want = vec![0f32; q.len()];
        let mut got = vec![0f32; q.len()];
        let run = |out: &mut [f32], p: Option<&[Option<Vec<u32>>]>| {
            be.mistral5_attention(&mut crate::gpu::AttnJob {
                q: &q,
                k: &k,
                v: &v,
                start,
                t: rows,
                nh: heads,
                nkv: 1,
                hd: HD,
                sel: p,
                out,
            })
        };
        let selected = (!dense).then_some(sel.as_slice());
        assert!(run(&mut got, selected), "device declined attention");
        for _ in 0..if time { 3 } else { 1 } {
            let ts = Instant::now();
            if dense {
                crate::model::attention_prefill(&q, &cache, heads, rows, start, None, None, &mut want);
            } else {
                crate::qwen4exp::attention_sel(&q, &cache, heads, rows, start, &sel, &mut want);
            }
            let ms = ts.elapsed().as_secs_f64() * 1e3;
            let ts = Instant::now();
            assert!(run(&mut got, selected));
            if time {
                eprintln!(
                    "heads {heads} rows {rows} dense {dense} CPU {ms:.3} ms CUDA {:.3} ms",
                    ts.elapsed().as_secs_f64() * 1e3
                );
            }
            for (i, (a, b)) in want.iter().zip(&got).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "heads {heads} row item {i}: {a} vs {b}");
            }
        }
        if dense {
            return;
        }
        assert!(!run(&mut got, None));
        let mut bad = sel;
        bad[0].as_mut().unwrap()[1] = positions as u32;
        assert!(!run(&mut got, Some(&bad)));
        bad[0] = None;
        assert!(!run(&mut got, Some(&bad)));
    }

    #[test]
    fn gdp_scan_matches_every_state_and_output() {
        let Some(be) = backend() else { return };
        if !be.takes_gdp_scan() {
            return;
        }
        for t in [1, 73, 127, 128, 257] {
            gdp_scan_case(&be, t, 5);
        }
        gdp_scan_case(&be, 33, 24);
    }

    fn gdp_scan_case(be: &CudaBackend, t: usize, nh: usize) {
        use crate::kernels::{axpy, dot, scale_inplace};
        let mut seed = 63;
        let mut floats = |n| (0..n).map(|_| rnd(&mut seed)).collect::<Vec<f32>>();
        let mixed = floats(t * nh * 704);
        let mut factors = floats(t * nh * 8);
        for f in factors.as_chunks_mut::<8>().0 {
            f[0] = 0.9;
            for v in &mut f[1..4] {
                *v += 0.5;
            }
            for v in &mut f[4..] {
                *v = 0.2 + *v * 0.1;
            }
        }
        for order in [false, true] {
            let mut state = floats(nh * 64 * 128);
            let mut reference = state.clone();
            let mut out = vec![0.0; nh * t * 64];
            assert!(!be.gdp_scan(&mixed, &factors[1..], t, order, &mut state, &mut out));
            assert_eq!(state, reference);
            assert!(be.gdp_scan(&mixed, &factors, t, order, &mut state, &mut out));
            if nh == 24 {
                // Either set of inputs can be a subslice with only f32 alignment.
                for shift_keys in [false, true] {
                    let mut shifted = vec![0.0];
                    shifted.extend_from_slice(if shift_keys { &mixed } else { &factors });
                    let (x, f) = if shift_keys {
                        (&shifted[1..], &factors[..])
                    } else {
                        (&mixed[..], &shifted[1..])
                    };
                    let mut saved = reference.clone();
                    let mut other = vec![0.0; out.len()];
                    assert!(be.gdp_scan(x, f, t, order, &mut saved, &mut other));
                    assert!(state.iter().zip(&saved).all(|(x, y)| x.to_bits() == y.to_bits()));
                    assert!(out.iter().zip(&other).all(|(x, y)| x.to_bits() == y.to_bits()));
                }
            }
            for h in 0..nh {
                let st = &mut reference[h * 8192..(h + 1) * 8192];
                for (ti, row) in mixed.chunks_exact(nh * 704).enumerate() {
                    let f = &factors[(ti * nh + h) * 8..];
                    scale_inplace(st, f[0]);
                    for j in 0..3 {
                        let u = if order { j * nh + h } else { h * 3 + j };
                        let mut k: [f32; 128] = row[(nh + u) * 128..][..128].try_into().unwrap();
                        scale_inplace(&mut k, f[4 + j]);
                        let v = &row[nh * 512 + u * 64..];
                        for (p, s) in st.as_chunks_mut::<128>().0.iter_mut().enumerate() {
                            let d = (v[p] - dot(s, &k)) * f[1 + j];
                            axpy(s, d, &k);
                        }
                    }
                    let mut q: [f32; 128] = row[h * 128..][..128].try_into().unwrap();
                    scale_inplace(&mut q, f[7]);
                    for (p, s) in st.as_chunks::<128>().0.iter().enumerate() {
                        assert_eq!(
                            dot(s, &q).to_bits(),
                            out[(h * t + ti) * 64 + p].to_bits(),
                            "head {h}, token {ti}, channel {p}"
                        );
                    }
                }
            }
            assert!(state.iter().zip(&reference).all(|(a, b)| a.to_bits() == b.to_bits()));
        }
    }

    #[test]
    fn router_logits_are_the_hosts_bits() {
        let Some(be) = backend() else { return };
        let mut seed = 49;
        for (t, ne, h) in [(1, 1, 32), (32, 32, 512), (64, 64, 3072), (67, 97, 96), (129, 65, 3072)] {
            let mut w: Vec<f32> = (0..ne * h).map(|_| rnd(&mut seed)).collect();
            let mut x: Vec<f32> = (0..t * h).map(|_| rnd(&mut seed)).collect();
            w[..h].fill(-0.0);
            x[..h].fill(0.0);
            w[5] = 1e-30;
            x[5] = 1e-12;
            let mut out = vec![-7.0; t * ne + 2];
            assert!(!be.router_logits(&w, &x, h - 1, t, &mut out[1..=t * ne]));
            assert!(!be.router_logits(&w, &x[1..], h, t, &mut out[1..=t * ne]));
            if !be.router_logits(&w, &x, h, t, &mut out[1..=t * ne]) {
                assert!(!be.host_rows, "declined exact router on a unified-memory device");
                return;
            }
            if t == 64 {
                // Unaligned inputs on an otherwise complete tile.
                let mut shifted = vec![0.0];
                shifted.extend_from_slice(&x);
                let mut other = vec![0f32; t * ne];
                assert!(be.router_logits(&w, &shifted[1..], h, t, &mut other));
                assert!(other.iter().zip(&out[1..]).all(|(x, y)| x.to_bits() == y.to_bits()));
            }
            assert_eq!((out[0], out[t * ne + 1]), (-7.0, -7.0));
            for (r, row) in x.chunks_exact(h).enumerate() {
                for (e, weight) in w.chunks_exact(h).enumerate() {
                    let want = crate::kernels::dot(weight, row);
                    assert_eq!(out[1 + r * ne + e].to_bits(), want.to_bits(), "row {r}, expert {e}");
                }
            }
        }
    }

    #[test]
    #[ignore]
    fn router_logits_bench() {
        let Some(be) = backend() else { return };
        assert!(be.host_rows);
        let mut seed = 61;
        for (t, ne, h) in [(32, 256, 2048), (128, 128, 4096), (128, 512, 3072), (512, 512, 3072)] {
            let w: Vec<f32> = (0..ne * h).map(|_| rnd(&mut seed)).collect();
            let x: Vec<f32> = (0..t * h).map(|_| rnd(&mut seed)).collect();
            let mut out = vec![0.0; t * ne];
            let mut want = vec![0.0; t * ne];
            let mut host = Vec::new();
            let mut device = Vec::new();
            for _ in 0..11 {
                let start = Instant::now();
                crate::gpu::on_cpu(|| crate::moe::router_logits(&w, &x, h, t, &mut want));
                host.push(start.elapsed().as_micros());
                let start = Instant::now();
                assert!(be.router_logits(&w, &x, h, t, &mut out));
                device.push(start.elapsed().as_micros());
                assert!(out.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()));
            }
            host.sort_unstable();
            device.sort_unstable();
            eprintln!("{t} tokens, {ne} experts, width {h}, host {} us, CUDA {} us", host[5], device[5]);
        }
    }

    /// `index_scores`: every score has the bits of the host's sum (`kernels::dot` of each
    /// head's query and the key, clamped at 0, times the head's weight, the heads added in
    /// order), for keys of a multiple of eight values and not, rows of other numbers of
    /// positions, more rows and positions than a block takes, a NaN and subnormal values.
    /// Declined by a device that does not read the host's memory in place.
    #[test]
    fn index_scores_are_the_hosts_bits() {
        let Some(be) = backend() else { return };
        let mut seed = 41;
        for (d, ni, positions, counts) in [
            (128usize, 4usize, 3000usize, vec![3000usize]),
            (128, 4, 4097, vec![4096, 4097]),
            (128, 4, 4096, vec![0, 100, 4096, 1, 0]),
            (128, 3, 100, vec![100, 31, 77]),
            (128, 4, 700, (0..21).map(|r| 100 + 30 * r).collect::<Vec<_>>()),
            (128, 8, 4097, (0..33).map(|r| 4097 - 17 * r).collect::<Vec<_>>()),
            (20, 3, 1000, vec![1, 33, 1000, 32, 999, 64, 7, 500, 31]),
            (8, 1, 70, vec![70, 69]),
        ] {
            let n = counts.len();
            let mut keys: Vec<f32> = (0..positions * d).map(|_| rnd(&mut seed) * 2.0).collect();
            let mut q: Vec<f32> = (0..n * ni * d).map(|_| rnd(&mut seed) * 2.0).collect();
            let w: Vec<f32> = (0..n * ni).map(|_| rnd(&mut seed)).collect();
            // (Values whose products are subnormal, zeros of both signs, and a NaN.)
            keys[3] = 1e-30;
            q[3] = 1e-12;
            keys[d + 1] = -0.0;
            q[1] = 0.0;
            keys[2 * d] = f32::NAN;
            let stride = positions + 5;
            let mut out = vec![-7f32; n * stride];
            if !be.index_scores(&q, &w, &keys, d, ni, &counts, stride, &mut out) {
                assert!(!be.host_rows, "index_scores declined on a device that reads the host's pages");
                eprintln!("this device does not read the host's memory in place: skipped");
                return;
            }
            if d == 128 && matches!(ni, 4 | 8) {
                // A subslice can be aligned only to f32. Either input
                // starting a float later must keep the same scores.
                let mut shifted = Vec::with_capacity(keys.len().max(q.len()) + 1);
                let mut other = vec![-7f32; out.len()];
                for query in [false, true] {
                    shifted.clear();
                    shifted.push(0.);
                    shifted.extend_from_slice(if query { &q } else { &keys });
                    let (qs, ks) = if query {
                        (&shifted[1..], &keys[..])
                    } else {
                        (&q[..], &shifted[1..])
                    };
                    other.fill(-7.);
                    assert!(be.index_scores(qs, &w, ks, d, ni, &counts, stride, &mut other));
                    assert!(out.iter().zip(&other).all(|(x, y)| x.to_bits() == y.to_bits()));
                }
            }
            for (r, &c) in counts.iter().enumerate() {
                for p in 0..c {
                    let mut o = 0f32;
                    for h in 0..ni {
                        let qh = &q[(r * ni + h) * d..(r * ni + h + 1) * d];
                        o += w[r * ni + h] * crate::kernels::dot(qh, &keys[p * d..(p + 1) * d]).max(0.0);
                    }
                    assert_eq!(
                        out[r * stride + p].to_bits(),
                        o.to_bits(),
                        "d {d}, {ni} heads: row {r}, position {p}: {} against {o}",
                        out[r * stride + p]
                    );
                }
                assert!(
                    out[r * stride + c..(r + 1) * stride].iter().all(|&x| x == -7.0),
                    "row {r}: written past its positions"
                );
            }
        }

        // More than two buffers' worth of scores, unequal lengths in
        // arbitrary order, with a final partial group and ties.
        let (n, positions, d) = (95, 98_304, 8);
        let counts: Vec<usize> = (0..n).map(|j| positions - (j * 191) % 1031).collect();
        let keys: Vec<f32> = (0..positions * d).map(|_| rnd(&mut seed)).collect();
        let q: Vec<f32> = (0..n * d).map(|_| rnd(&mut seed)).collect();
        let picked = crate::mistral5::index_select_groups(&be, &q, &vec![1.; n], &keys, d, 1, &counts, 2048).unwrap();
        for (j, chosen) in picked.iter().enumerate() {
            let scores: Vec<f32> = keys
                .chunks_exact(d)
                .take(counts[j])
                .map(|k| crate::kernels::dot(&q[j * d..(j + 1) * d], k).max(0.))
                .collect();
            assert_eq!(*chosen, crate::attn::top::top_positions(&scores, 2048));
        }
    }

    /// The first matrix's first row of results, or None where the device declines.
    fn packed_rows_case(be: &CudaBackend, shapes: &[(usize, usize)]) -> Option<Vec<f32>> {
        let mut seed = 77;
        let mats: Vec<(Vec<u8>, Vec<u8>, Vec<f32>)> = shapes
            .iter()
            .map(|&(n_out, n_in)| {
                let codes: Vec<u8> = (0..n_out * n_in / 2).map(|_| (rnd(&mut seed).to_bits() >> 9) as u8).collect();
                let scales: Vec<u8> = (0..n_out * n_in / 32)
                    .map(|_| 121 + ((rnd(&mut seed).to_bits() >> 12) % 6) as u8)
                    .collect();
                let mut dense = vec![0f32; n_out * n_in];
                for r in 0..n_out {
                    crate::ergo::mxfp4_row(
                        &codes[r * n_in / 2..(r + 1) * n_in / 2],
                        &scales[r * n_in / 32..(r + 1) * n_in / 32],
                        &mut dense[r * n_in..(r + 1) * n_in],
                    );
                }
                (codes, scales, dense)
            })
            .collect();
        let mut alone: Vec<Vec<f32>> = Vec::new();
        let max = shapes.iter().map(|&(o, i)| be.packed_rows_max(o, i)).min().unwrap();
        for t in 1..=max {
            let xs: Vec<Vec<f32>> = shapes
                .iter()
                .map(|&(_, n_in)| (0..t * n_in).map(|i| ((i * 13 + 5) % 31) as f32 / 9.0 - 1.5).collect())
                .collect();
            let mut ys: Vec<Vec<f32>> = shapes.iter().map(|&(n_out, _)| vec![0f32; t * n_out]).collect();
            let mut jobs: Vec<crate::gpu::PackedJob> = shapes
                .iter()
                .zip(&mats)
                .zip(xs.iter().zip(ys.iter_mut()))
                .map(|((&(n_out, n_in), m), (x, y))| crate::gpu::PackedJob {
                    codes: &m.0,
                    scales: &m.1,
                    n_out,
                    n_in,
                    t,
                    x,
                    y,
                })
                .collect();
            if !be.matvec_packed(&mut jobs) {
                assert!(
                    !be.host_rows,
                    "matvec_packed declined {t} rows on a device that reads the host's pages"
                );
                eprintln!("this device does not read the host's memory in place: skipped");
                return None;
            }
            if t == 16 && shapes.len() >= 64 {
                // Full expert groups and short tails share a launch.
                // Preserve the unused rows beyond each tail.
                let want: Vec<_> = jobs.iter().map(|j| j.y.to_vec()).collect();
                for (i, j) in jobs.iter_mut().enumerate() {
                    if i % 2 == 1 {
                        j.t = i % 15 + 1;
                        j.x = &j.x[..j.t * j.n_in];
                    }
                    j.y.fill(-9.0);
                }
                assert!(be.matvec_packed(&mut jobs));
                for (j, want) in jobs.iter_mut().zip(want) {
                    let n = j.t * j.n_out;
                    assert!(j.y[..n].iter().zip(&want).all(|(x, y)| x.to_bits() == y.to_bits()));
                    assert!(j.y[n..].iter().all(|&x| x == -9.0));
                    j.y.copy_from_slice(&want);
                }
            }
            drop(jobs);
            if shapes.len() >= 64 {
                // Compare every token of a tiled job with the smaller
                // kernel, including the final partial group of tokens.
                let (n_out, n_in) = shapes[0];
                let mut separate = vec![0.0; t * n_out];
                assert!(be.matvec_packed(&mut [crate::gpu::PackedJob {
                    codes: &mats[0].0,
                    scales: &mats[0].1,
                    n_out,
                    n_in,
                    t,
                    x: &xs[0],
                    y: &mut separate,
                }]));
                assert!(ys[0].iter().zip(&separate).all(|(x, y)| x.to_bits() == y.to_bits()));
            }
            for (k, &(n_out, n_in)) in shapes.iter().enumerate() {
                for j in 0..t {
                    for o in 0..n_out {
                        let (row, xr) = (&mats[k].2[o * n_in..(o + 1) * n_in], &xs[k][j * n_in..(j + 1) * n_in]);
                        let v: f64 = row.iter().zip(xr).map(|(&a, &b)| a as f64 * b as f64).sum();
                        let m: f64 = row.iter().zip(xr).map(|(&a, &b)| (a as f64 * b as f64).abs()).sum();
                        let got = ys[k][j * n_out + o] as f64;
                        assert!(
                            (got - v).abs() < 2e-6 * (m + 1e-3),
                            "matrix {k}, row {j} of {t}, output {o}: {got} against {v}"
                        );
                    }
                }
                // (The inputs' first row is the same at every `t`.)
                if t == 1 {
                    alone.push(ys[k].clone());
                }
                assert!(
                    ys[k][..n_out].iter().zip(&alone[k]).all(|(a, b)| a.to_bits() == b.to_bits()),
                    "matrix {k}: row 0 of {t} rows is not its own bits"
                );
            }
        }
        alone.into_iter().next()
    }

    /// `matvec_rows` over Q8 and Q4 weights (the prompt's LM head of a model in those formats):
    /// 1 to 8 rows of a vocabulary-sized matrix against the dense values in f64; a layer-sized
    /// matrix (outside `gpu::quant_rows`), a gate / up pair and affine Q4 are declined (the
    /// caller's CPU path).
    #[test]
    fn quant_matvec_rows_match_definition() {
        let Some(be) = backend() else { return };
        let (n_out, n_in) = (QUANT_ROWS_MIN + 40, 96usize);
        let mut seed = 21;
        let w = bf16(n_out * n_in, &mut seed);
        let (q8, q4) = (quantize_bf16(&w, n_out, n_in), quantize_q4(&w, n_out, n_in));
        let formats = [("q8", WeightRef::Q8(&q8), dense_q8(&q8)), ("q4", WeightRef::Q4(&q4), dense_q4(&q4))];
        for (fmt, wr, dense) in &formats {
            let dev = be.upload(wr, n_out, n_in).unwrap();
            for t in 1..=8usize {
                let x: Vec<f32> = (0..t * n_in).map(|_| rnd(&mut seed) * 2.0).collect();
                let mut y = vec![0f32; t * n_out];
                let mut jobs = [crate::gpu::RowsJob {
                    w: wref(wr),
                    dev: &dev,
                    up: None,
                    n_out,
                    y: &mut y,
                }];
                assert!(be.matvec_rows(&x, t, n_in, &mut jobs), "{fmt}: matvec_rows declined {t} rows");
                for j in 0..t {
                    for o in 0..n_out {
                        let (row, xr) = (&dense[o * n_in..(o + 1) * n_in], &x[j * n_in..(j + 1) * n_in]);
                        let v: f64 = row.iter().zip(xr).map(|(&a, &b)| a as f64 * b as f64).sum();
                        let m: f64 = row.iter().zip(xr).map(|(&a, &b)| (a as f64 * b as f64).abs()).sum();
                        assert!((y[j * n_out + o] as f64 - v).abs() < 2e-6 * (m + 1e-3), "{fmt}: row {j} {o}");
                    }
                }
            }
            // A layer's matrix, and a pair: not here.
            let small = 256usize;
            let x: Vec<f32> = (0..n_in).map(|_| rnd(&mut seed)).collect();
            let (mut y, mut y2) = (vec![0f32; small], vec![0f32; n_out]);
            let mut jobs = [crate::gpu::RowsJob {
                w: wref(wr),
                dev: &dev,
                up: None,
                n_out: small,
                y: &mut y,
            }];
            assert!(!be.matvec_rows(&x, 1, n_in, &mut jobs), "{fmt}: a layer-sized matrix");
            // ... but for a caller that sends all its layers' here (`gpu::quant_rows`): each
            // row of 1 to 8 its own bits, whatever the rows beside it.
            let mut alone = Vec::new();
            for t in [1usize, 3, 8] {
                let x: Vec<f32> = (0..t * n_in).map(|i| ((i * 7 + 3) % 23) as f32 / 11.0 - 1.0).collect();
                let mut y = vec![0f32; t * small];
                let mut jobs = [crate::gpu::RowsJob {
                    w: wref(wr),
                    dev: &dev,
                    up: None,
                    n_out: small,
                    y: &mut y,
                }];
                assert!(
                    crate::gpu::quant_rows(|| be.matvec_rows(&x, t, n_in, &mut jobs)),
                    "{fmt}: a layer-sized matrix of {t} rows inside quant_rows"
                );
                for o in 0..small {
                    let v: f64 = dense[o * n_in..(o + 1) * n_in]
                        .iter()
                        .zip(&x)
                        .map(|(&a, &b)| a as f64 * b as f64)
                        .sum();
                    let m: f64 = dense[o * n_in..(o + 1) * n_in]
                        .iter()
                        .zip(&x)
                        .map(|(&a, &b)| (a as f64 * b as f64).abs())
                        .sum();
                    assert!((y[o] as f64 - v).abs() < 2e-6 * (m + 1e-3), "{fmt}: layer row {o} of {t}");
                }
                if t == 1 {
                    alone = y.clone();
                }
                // (The inputs' first row is the same at every `t`.)
                assert!(
                    y[..small].iter().zip(&alone).all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{fmt}: row 0 of {t} rows is not its own bits"
                );
            }
            let x: Vec<f32> = (0..n_in).map(|_| rnd(&mut seed)).collect();
            let mut jobs = [crate::gpu::RowsJob {
                w: wref(wr),
                dev: &dev,
                up: Some((wref(wr), &dev)),
                n_out,
                y: &mut y2,
            }];
            assert!(!be.matvec_rows(&x, 1, n_in, &mut jobs), "{fmt}: a gate / up pair");
        }
        let (m, _) = affine(n_out, 128, 64, &mut seed);
        let dev = be.upload(&WeightRef::Q4(&m), n_out, 128).unwrap();
        let x: Vec<f32> = (0..128).map(|_| rnd(&mut seed)).collect();
        let mut y = vec![0f32; n_out];
        let mut jobs = [crate::gpu::RowsJob {
            w: WeightRef::Q4(&m),
            dev: &dev,
            up: None,
            n_out,
            y: &mut y,
        }];
        assert!(!be.matvec_rows(&x, 1, 128, &mut jobs), "affine Q4 has no matvec_rows kernel");
    }

    /// The attention kernels over caches of half rows (`gpu_kv=f16`: `dattnh_*`, `dattnth_*`,
    /// `dfattnh_D`, `dfattnxh_D`, `dfattn2h_D`) and of q8 rows (`gpu_kv=q8`: the `q` kernels)
    /// give their f32 kernels' bits over f32 rows that hold the same (widened) values: one token
    /// (split over chunks and not), a step's tokens, rings, windows, every head dimension and
    /// grouping the plans take.
    #[test]
    fn half_cache_attention_matches_f32_rows_of_its_values() {
        let Some(be) = backend() else { return };
        assert!(be.bind());
        use super::decode::AttnP as Dap;
        let up = |v: &[u8]| be.upload_bytes(v.as_ptr(), v.len()).unwrap();
        let f32b = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let alloc0 = |bytes: usize| -> u64 {
            let z = vec![0u8; bytes];
            up(&z)
        };
        let down = |d: u64, n: usize| {
            let mut y = vec![0f32; n];
            assert!(be.dtoh(&mut y, d));
            y.iter().map(|x| x.to_bits()).collect::<Vec<u32>>()
        };
        let ptr = |v: &u64| v as *const _ as *mut c_void;
        let mut seed = 5u64;
        // (head dimension, query heads, KV heads, cached positions with the step's, step's
        // tokens, window, ring rows)
        for (q8, (hd, nh, nkv, len, t, window, ring)) in [false, true].into_iter().flat_map(|q8| {
            [
                (64usize, 8usize, 2usize, 200usize, 1usize, 0u32, 0u32),
                (128, 32, 8, 1500, 1, 0, 0),
                // (Past both devices' long-path thresholds, `DATTN_LONG_*`: q8 rows take the
                // f32 rows' there.)
                (128, 32, 8, 2100, 1, 0, 0),
                (128, 16, 2, 900, 1, 300, 400),
                (256, 8, 1, 700, 1, 0, 0),
                (256, 2, 1, 333, 1, 0, 0),
                (512, 4, 1, 300, 1, 0, 0),
                // (Heads of 512 on the long path, two heads a block, and a step's tokens there.)
                (512, 8, 1, 2100, 1, 0, 0),
                (512, 4, 1, 2200, 9, 0, 0),
                (64, 8, 1, 300, 5, 0, 0),
                (128, 32, 8, 640, 130, 0, 0),
                (128, 8, 2, 700, 100, 128, 0),
                (256, 8, 2, 400, 70, 0, 0),
                (512, 4, 1, 200, 33, 0, 0),
            ]
            .map(|c| (q8, c))
        }) {
            // (Half rows start their long path at 8,192 keys on a discrete card, f32 rows at 2,048.)
            if !q8 && len >= 2048 {
                continue;
            }
            let d = hd / 32;
            let grp = super::decode::attn_grp(nh / nkv, d);
            let rows = if ring > 0 { ring as usize } else { len };
            let n = rows * nkv * hd;
            // Half values (a few larger ones), or q8 rows of such values, and the f32 rows
            // holding them.
            let raw: Vec<f32> = (0..2 * n).map(|i| rnd(&mut seed) * if i % 97 == 0 { 40.0 } else { 3.0 }).collect();
            let (kf, hb): (Vec<f32>, Vec<u8>) = if q8 {
                let mut b = vec![0u8; 2 * n / hd * crate::kv_q8::row_bytes(hd)];
                crate::kv_q8::quant_rows(&mut b, &raw, hd);
                (crate::kv_q8::dequant_rows(&b, hd), b)
            } else {
                let kh: Vec<half::f16> = raw.iter().map(|&x| half::f16::from_f32(x)).collect();
                (
                    kh.iter().map(|h| h.to_f32()).collect(),
                    kh.iter().flat_map(|h| h.to_le_bytes()).collect(),
                )
            };
            let (dkf, dvf) = (up(&f32b(&kf[..n])), up(&f32b(&kf[n..])));
            let (dkh, dvh) = (up(&hb[..hb.len() / 2]), up(&hb[hb.len() / 2..]));
            let (qs, os, gs) = (nh * hd + 64, nh * hd + 32, nh * hd);
            let q: Vec<f32> = (0..t * qs).map(|_| rnd(&mut seed)).collect();
            let gate: Vec<f32> = (0..t * gs).map(|_| rnd(&mut seed) * 4.0).collect();
            let (dq, dg) = (up(&f32b(&q)), up(&f32b(&gate)));
            let pos0 = len - t;
            let sp: Vec<u32> = (0..t).flat_map(|j| [(pos0 + j) as u32, pos0 as u32, t as u32, j as u32]).collect();
            let dsp = up(&sp.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
            let p = Dap {
                nh: nh as u32,
                nkv: nkv as u32,
                window,
                has_gate: (t % 2) as u32,
                g_stride: hd as u32,
                block: 0,
                scale: 1.0 / (hd as f32).sqrt(),
                _q: 0,
                splits: 64,
                ring,
                tile: 0,
            };
            let pl = t * nh * 64 * (hd + 2);
            let (tt, qsu, osu, gsu) = (t as u32, qs as u32, os as u32, gs as u32);
            // Per kind: (f32 kernel, half kernel) over the f32 rows, over the half rows.
            let h = if q8 { "q" } else { "h" };
            let mut kinds: Vec<(String, String)> = vec![if t == 1 {
                (format!("dattn_{d}_{grp}"), format!("dattn{h}_{d}_{grp}"))
            } else {
                (format!("dattnt_{d}_{grp}"), format!("dattnt{h}_{d}_{grp}"))
            }];
            // (Heads of 512 two to a block over f32 and half rows: each head's bits are the
            // one-head block's.)
            if grp == 2 && d == 16 {
                let k = if t == 1 { "dattn" } else { "dattnt" };
                kinds.push((format!("{k}_{d}_1"), format!("{k}{h}_{d}_2")));
            }
            if t > 1 && ring == 0 {
                kinds.push((format!("dfattn_{hd}"), format!("dfattn{h}_{hd}")));
                kinds.push((format!("dfattnx_{hd}"), format!("dfattnx{h}_{hd}")));
                if matches!(hd, 64 | 128) {
                    kinds.push((format!("dfattn2_{hd}"), format!("dfattn2{h}_{hd}")));
                }
            }
            for (kf_name, kh_name) in &kinds {
                let mut outs = Vec::new();
                for (name, kc, vc) in [(kf_name, dkf, dvf), (kh_name, dkh, dvh)] {
                    let fmt = if name == kf_name {
                        KvFmt::F32
                    } else if q8 {
                        KvFmt::Q8
                    } else {
                        KvFmt::F16
                    };
                    let f = be.graph_func(hd, fmt, name).unwrap();
                    let (out, part) = (alloc0(t * os * 4), alloc0(pl * 4));
                    let ok = if name.starts_with("dattn") {
                        // (The kernel's own grouping: its name's last number.)
                        let grp: usize = name.rsplit('_').next().unwrap().parse().unwrap();
                        let mut a = vec![ptr(&dq), ptr(&kc), ptr(&vc), ptr(&out), ptr(&dg), ptr(&part), ptr(&dsp)];
                        a.push(&p as *const _ as *mut c_void);
                        if t > 1 {
                            a.extend([
                                &qsu as *const _ as *mut c_void,
                                &osu as *const _ as *mut c_void,
                                &gsu as *const _ as *mut c_void,
                            ]);
                            let grid = ((nh / grp) as u32, 64, t as u32);
                            be.launch3(f, grid, 256, &mut a)
                        } else {
                            be.launch(f, ((nh / grp) as u32, 64), 256, &mut a)
                        }
                    } else {
                        let hbk = dfattn2_heads(nh, nkv);
                        let mut a = [
                            ptr(&dq),
                            ptr(&kc),
                            ptr(&vc),
                            ptr(&out),
                            ptr(&dg),
                            ptr(&dsp),
                            &p as *const _ as *mut c_void,
                            &tt as *const _ as *mut c_void,
                            &qsu as *const _ as *mut c_void,
                            &osu as *const _ as *mut c_void,
                            &gsu as *const _ as *mut c_void,
                            &hbk as *const _ as *mut c_void,
                        ];
                        if name.starts_with("dfattn2") {
                            assert_eq!(unsafe { be.cu.cuFuncSetAttribute(f, 8, dfattn2_shmem(hd) as c_int) }, 0);
                            let grid = ((t as u32).div_ceil(128 / hbk), nh as u32 / hbk, 1);
                            be.launch_shm(f, grid, 256, dfattn2_shmem(hd), &mut a)
                        } else if dfattn_shmem(hd) != 0 {
                            assert_eq!(unsafe { be.cu.cuFuncSetAttribute(f, 8, dfattn_shmem(hd) as c_int) }, 0);
                            let grid = ((t as u32).div_ceil(64), nh as u32, 1);
                            be.launch_shm(f, grid, 128, dfattn_shmem(hd), &mut a[..11])
                        } else {
                            be.launch(f, ((t as u32).div_ceil(64), nh as u32), 128, &mut a[..11])
                        }
                    };
                    assert!(ok, "{name}: launch");
                    unsafe { be.cu.cuCtxSynchronize() };
                    outs.push((down(out, t * os), down(part, pl)));
                    for d in [out, part] {
                        unsafe { be.cu.cuMemFree_v2(d) };
                    }
                }
                let what = format!("{kh_name} (hd {hd}, heads {nh}/{nkv}, {len} positions, {t} tokens, window {window}, ring {ring})");
                // (Split over chunks, the partials only.)
                assert!(outs[0].0.iter().chain(&outs[0].1).any(|&b| b != 0), "{what}: no output");
                assert!(outs[0].0 == outs[1].0, "{what}: outputs differ from the f32 kernel's");
                assert!(outs[0].1 == outs[1].1, "{what}: partials differ from the f32 kernel's");
            }
            for ptr in [dkf, dvf, dkh, dvh, dq, dg, dsp] {
                unsafe { be.cu.cuMemFree_v2(ptr) };
            }
        }
    }

    /// The one-token decode attention (`dattn_*`, `dattnh_*`) at long lengths, on both sides of
    /// its paths' thresholds (`DATTN_LONG_*`: keys a lane each, keys a row of lanes each) and of
    /// the chunk sizes (256 keys up to 16,384, 512 after): within a few 1e-6 of an f64 reference
    /// over the same values; and a step's tokens (`dattnt*`) and batched rows (`dattnr*`) at
    /// positions on both sides of the thresholds give each position's one-token bits. Every
    /// head dimension, groupings of 1 to 8, a window, a ring wrapped many times. The same of
    /// `dattng_4` and its two (the GQA kernel of 16 heads of 128 on half rows) from 4 positions
    /// to 70,001, on windows and rings.
    #[test]
    fn decode_attention_long_matches_reference() {
        let Some(be) = backend() else { return };
        assert!(be.bind());
        use super::decode::AttnP as Dap;
        let up = |v: &[u8]| be.upload_bytes(v.as_ptr(), v.len()).unwrap();
        let f32b = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let alloc0 = |bytes: usize| -> u64 { up(&vec![0u8; bytes]) };
        let down = |d: u64, n: usize| {
            let mut y = vec![0f32; n];
            assert!(be.dtoh(&mut y, d));
            y
        };
        let ptr = |v: &u64| v as *const _ as *mut c_void;
        let mut seed = 21u64;
        // (head dimension, query heads, KV heads, positions with the last token's, window, ring
        // rows, half rows)
        // (`half`: 0 f32 rows, 1 half rows, 2 q8 rows.)
        // (The last: `dattng_4`, the GQA kernel of 16 heads on half rows: Muse Glimmer's 32 heads
        // on 2, its sliding layers' window of 2048 on a ring of 2048 rows and its global ones.)
        let mut cases = Vec::new();
        for half in [0u8, 1, 2] {
            for len in [255usize, 1025, 2049, 8193, 16384, 16385, 33000] {
                cases.push((128usize, 32usize, 8usize, len, 0u32, 0u32, half, false));
            }
            cases.push((64, 8, 1, 9000, 0, 0, half, false));
            cases.push((256, 8, 2, 9000, 0, 0, half, false));
            cases.push((512, 4, 1, 5000, 0, 0, half, false));
            cases.push((128, 16, 2, 20000, 9000, 0, half, false));
            cases.push((128, 16, 2, 20000, 4000, 4096, half, false));
            cases.push((128, 16, 2, 20000, 0, 0, half, false));
        }
        for len in [4usize, 33, 64, 65, 97, 255, 2049, 4100, 8193, 33000, 70001] {
            cases.push((128, 32, 2, len, 0, 0, 1, true));
        }
        for (len, window, ring) in [
            (3000, 2048, 2048),
            (9000, 2048, 2048),
            (2047, 2048, 2048),
            (5000, 2048, 0),
            (20000, 4000, 4096),
        ] {
            cases.push((128, 32, 2, len, window, ring, 1, true));
        }
        cases.push((128, 16, 1, 3000, 0, 0, 1, true));
        for (hd, nh, nkv, len, window, ring, half, gq) in cases {
            let d = hd / 32;
            let rep = nh / nkv;
            let grp = if gq { 16 } else { super::decode::attn_grp(rep, d) };
            let rows = if ring > 0 { ring as usize } else { len };
            let n = rows * nkv * hd;
            // Keys and values (a few larger keys), as half values when half.
            let mut kv: Vec<f32> = (0..2 * n)
                .map(|i| rnd(&mut seed) * if i % 97 == 0 && i < n { 24.0 } else { 3.0 })
                .collect();
            let bytes: Vec<u8> = match half {
                1 => {
                    kv.iter_mut().for_each(|x| *x = half::f16::from_f32(*x).to_f32());
                    kv.iter().flat_map(|x| half::f16::from_f32(*x).to_le_bytes()).collect()
                }
                2 => {
                    let mut b = vec![0u8; 2 * n / hd * crate::kv_q8::row_bytes(hd)];
                    crate::kv_q8::quant_rows(&mut b, &kv, hd);
                    kv = crate::kv_q8::dequant_rows(&b, hd);
                    b
                }
                _ => f32b(&kv),
            };
            let (dk, dv) = (up(&bytes[..bytes.len() / 2]), up(&bytes[bytes.len() / 2..]));
            let t = 4usize;
            let q: Vec<f32> = (0..t * nh * hd).map(|_| rnd(&mut seed)).collect();
            let dq = up(&f32b(&q));
            let scale = 1.0 / (hd as f32).sqrt();
            let p = Dap {
                nh: nh as u32,
                nkv: nkv as u32,
                window,
                has_gate: 0,
                g_stride: 0,
                block: 0,
                scale,
                _q: 0,
                splits: 64,
                ring,
                tile: gq as u32,
            };
            let h = ["", "h", "q"][half as usize];
            let fmt = [KvFmt::F32, KvFmt::F16, KvFmt::Q8][half as usize];
            let name = |kind: &str| {
                if gq {
                    format!("dattn{kind}g_4")
                } else {
                    format!("dattn{kind}{h}_{d}_{grp}")
                }
            };
            let what = format!("hd {hd}, heads {nh}/{nkv}, {len} positions, window {window}, ring {ring}, rows {h:?}, gqa {gq}");
            // The last t tokens' positions, one launch each.
            let pos0 = len - t;
            let (out, part) = (alloc0(nh * hd * 4), alloc0(nh * 64 * (hd + 2) * 4));
            let f1 = be.graph_func(hd, fmt, &name("")).unwrap();
            let comb = be.func("dattn_combine").unwrap();
            let hdu = hd as u32;
            let mut one = Vec::new();
            for j in 0..t {
                let sp = [(pos0 + j) as u32, (pos0 + j) as u32, 1, 0];
                let dsp = up(&sp.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
                let qj = dq + (j * nh * hd * 4) as u64;
                let mut a = [
                    ptr(&qj),
                    ptr(&dk),
                    ptr(&dv),
                    ptr(&out),
                    ptr(&qj),
                    ptr(&part),
                    ptr(&dsp),
                    &p as *const _ as *mut c_void,
                ];
                assert!(be.launch(f1, ((nh / grp) as u32, 64), 256, &mut a), "{what}: launch");
                let mut c = [
                    ptr(&part),
                    ptr(&out),
                    ptr(&qj),
                    ptr(&dsp),
                    &p as *const _ as *mut c_void,
                    &hdu as *const _ as *mut c_void,
                ];
                assert!(be.launch(comb, (nh as u32, 1), 256, &mut c), "{what}: combine");
                unsafe { be.cu.cuCtxSynchronize() };
                one.push(down(out, nh * hd));
                unsafe { be.cu.cuMemFree_v2(dsp) };
            }
            // The f64 reference.
            let (kf, vf) = kv.split_at(n);
            for (j, got) in one.iter().enumerate() {
                let pos = pos0 + j;
                let lo = if window > 0 && pos + 1 > window as usize {
                    pos + 1 - window as usize
                } else {
                    0
                };
                let row = |i: usize| if ring > 0 { i % ring as usize } else { i };
                let mut worst = 0f64;
                for hh in 0..nh {
                    let kh = hh / rep;
                    let qh = &q[(j * nh + hh) * hd..][..hd];
                    let sc: Vec<f64> = (lo..=pos)
                        .map(|i| {
                            let kr = &kf[(row(i) * nkv + kh) * hd..][..hd];
                            qh.iter().zip(kr).map(|(&a, &b)| (a * scale) as f64 * b as f64).sum::<f64>()
                        })
                        .collect();
                    let mx = sc.iter().cloned().fold(f64::MIN, f64::max);
                    let w: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
                    let l: f64 = w.iter().sum();
                    for c in 0..hd {
                        let r: f64 = (lo..=pos)
                            .zip(&w)
                            .map(|(i, w)| w * vf[(row(i) * nkv + kh) * hd + c] as f64)
                            .sum::<f64>()
                            / l;
                        worst = worst.max((got[hh * hd + c] as f64 - r).abs());
                    }
                }
                // (Values up to 1.5: f32 sums over up to 33,000 keys, `--use_fast_math`'s expf.)
                assert!(worst < 2e-5, "{what}: position {pos} off the reference by {worst:e}");
            }
            // A step's tokens and batched rows (each on this cache): the one-token bits.
            let sp: Vec<u32> = (0..t).flat_map(|j| [(pos0 + j) as u32, pos0 as u32, t as u32, j as u32]).collect();
            let dsp = up(&sp.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
            let kvt: Vec<u64> = (0..t).flat_map(|_| [dk, dv]).collect();
            let dkvt = up(&kvt.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
            let (qs, os, gs) = ((nh * hd) as u32, (nh * hd) as u32, 0u32);
            let comb_t = be.func("dattn_combine_t").unwrap();
            for kind in ["t", "r"] {
                let f = be.graph_func(hd, fmt, &name(kind)).unwrap();
                let (out, part) = (alloc0(t * nh * hd * 4), alloc0(t * nh * 64 * (hd + 2) * 4));
                let mut a: Vec<*mut c_void> = if kind == "t" {
                    vec![ptr(&dq), ptr(&dk), ptr(&dv), ptr(&out), ptr(&dq), ptr(&part), ptr(&dsp)]
                } else {
                    vec![ptr(&dq), ptr(&dkvt), ptr(&out), ptr(&dq), ptr(&part), ptr(&dsp)]
                };
                a.push(&p as *const _ as *mut c_void);
                a.extend([
                    &qs as *const _ as *mut c_void,
                    &os as *const _ as *mut c_void,
                    &gs as *const _ as *mut c_void,
                ]);
                assert!(
                    be.launch3(f, ((nh / grp) as u32, 64, t as u32), 256, &mut a),
                    "{what}: {kind} launch"
                );
                let mut c = [
                    ptr(&part),
                    ptr(&out),
                    ptr(&dq),
                    ptr(&dsp),
                    &p as *const _ as *mut c_void,
                    &hdu as *const _ as *mut c_void,
                    &os as *const _ as *mut c_void,
                    &gs as *const _ as *mut c_void,
                ];
                assert!(be.launch(comb_t, (nh as u32, t as u32), 256, &mut c), "{what}: {kind} combine");
                unsafe { be.cu.cuCtxSynchronize() };
                let got = down(out, t * nh * hd);
                for (j, o) in one.iter().enumerate() {
                    let g = &got[j * nh * hd..][..nh * hd];
                    assert!(
                        g.iter().zip(o).all(|(a, b)| a.to_bits() == b.to_bits()),
                        "{what}: dattn{kind}{h} token {j} differs from the one-token step's"
                    );
                }
                for d in [out, part] {
                    unsafe { be.cu.cuMemFree_v2(d) };
                }
            }
            for d in [dk, dv, dq, out, part, dsp, dkvt] {
                unsafe { be.cu.cuMemFree_v2(d) };
            }
        }
    }

    fn bench_kv_fmt(kernel: &str) -> KvFmt {
        if kernel.ends_with('q') {
            KvFmt::Q8
        } else if kernel.ends_with(['h', 'g']) {
            KvFmt::F16
        } else {
            KvFmt::F32
        }
    }

    /// Timing of the prefill attention kernels (`FATTN_SHAPES=d:nh:nkv:t:pos0,...`, default
    /// Qwen3-8B's heads at 512 tokens after 0 and 1536 cached; `FATTN_KERNELS=dfattn,...`):
    /// best of 15 rounds of 20 launches each.
    /// `cargo test --release --lib cuda::tests::fattn_bench -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn fattn_bench() {
        let Some(be) = backend() else { return };
        assert!(be.bind());
        use super::decode::AttnP as Dap;
        let shapes = std::env::var("FATTN_SHAPES").unwrap_or("128:32:8:512:0,128:32:8:512:1536,128:32:8:64:448".into());
        let kernels = std::env::var("FATTN_KERNELS").unwrap_or("dfattn".into());
        let mut seed = 9;
        for sh in shapes.split(',') {
            let v: Vec<usize> = sh.split(':').map(|x| x.parse().unwrap()).collect();
            let (d, nh, nkv, t, pos0) = (v[0], v[1], v[2], v[3], v[4]);
            let len = pos0 + t;
            let k: Vec<f32> = (0..len * nkv * d).map(|_| rnd(&mut seed)).collect();
            let q: Vec<f32> = (0..t * nh * d).map(|_| rnd(&mut seed)).collect();
            let sp: Vec<u32> = (0..t).flat_map(|j| [(pos0 + j) as u32, pos0 as u32, t as u32, j as u32]).collect();
            let up = |v: &[f32]| be.upload_bytes(v.as_ptr() as *const u8, v.len() * 4).unwrap();
            let (dk, dv, dq) = (up(&k), up(&k), up(&q));
            let dsp = be.upload_bytes(sp.as_ptr() as *const u8, sp.len() * 4).unwrap();
            let mut dout = 0u64;
            assert_eq!(unsafe { be.cu.cuMemAlloc_v2(&mut dout, t * nh * d * 4) }, 0);
            let p = Dap {
                nh: nh as u32,
                nkv: nkv as u32,
                window: 0,
                has_gate: 0,
                g_stride: 0,
                block: 0,
                scale: 1.0 / (d as f32).sqrt(),
                _q: 0,
                splits: 64,
                ring: 0,
                tile: 0,
            };
            let (tt, qs, os, gs) = (t as u32, (nh * d) as u32, (nh * d) as u32, 0u32);
            for kn in kernels.split(',') {
                let f = be.graph_func(d, bench_kv_fmt(kn), &format!("{kn}_{d}")).unwrap();
                let two = kn.starts_with("dfattn2");
                let hb = dfattn2_heads(nh, nkv);
                if two {
                    assert_eq!(unsafe { be.cu.cuFuncSetAttribute(f, 8, dfattn2_shmem(d) as c_int) }, 0);
                } else if dfattn_shmem(d) != 0 {
                    assert_eq!(unsafe { be.cu.cuFuncSetAttribute(f, 8, dfattn_shmem(d) as c_int) }, 0);
                }
                let mut args = [
                    &dq as *const _ as *mut c_void,
                    &dk as *const _ as *mut c_void,
                    &dv as *const _ as *mut c_void,
                    &dout as *const _ as *mut c_void,
                    &dq as *const _ as *mut c_void,
                    &dsp as *const _ as *mut c_void,
                    &p as *const _ as *mut c_void,
                    &tt as *const _ as *mut c_void,
                    &qs as *const _ as *mut c_void,
                    &os as *const _ as *mut c_void,
                    &gs as *const _ as *mut c_void,
                    &hb as *const _ as *mut c_void,
                ];
                let mut best = f64::MAX;
                for _ in 0..15 {
                    unsafe { be.cu.cuCtxSynchronize() };
                    let t0 = std::time::Instant::now();
                    for _ in 0..20 {
                        assert!(if two {
                            let grid = ((t as u32).div_ceil(128 / hb), nh as u32 / hb, 1);
                            be.launch_shm(f, grid, 256, dfattn2_shmem(d), &mut args)
                        } else if dfattn_shmem(d) != 0 {
                            let grid = ((t as u32).div_ceil(64), nh as u32, 1);
                            be.launch_shm(f, grid, 128, dfattn_shmem(d), &mut args[..11])
                        } else {
                            be.launch(f, ((t as u32).div_ceil(64), nh as u32), 128, &mut args[..11])
                        });
                    }
                    unsafe { be.cu.cuCtxSynchronize() };
                    best = best.min(t0.elapsed().as_secs_f64() / 20.0);
                }
                println!("{kn:>10} d {d} heads {nh}/{nkv} t {t} after {pos0}: {:8.1} us", best * 1e6);
            }
            for ptr in [dk, dv, dq, dsp, dout] {
                unsafe { be.cu.cuMemFree_v2(ptr) };
            }
        }
    }

    /// Timing of the one-token decode attention (`DATTN_SHAPES=d:nh:nkv:len,...`, default
    /// Qwen3-8B's heads after 4k, 8k, 16k and 32k positions; `DATTN_KERNELS=dattn,dattnh`): the
    /// attention and its combine over a few layers' caches taken in turn (beyond the L2), best
    /// of 10 rounds of 36 launches, and the cache bytes read per second.
    /// `cargo test --release --lib cuda::tests::dattn_bench -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn dattn_bench() {
        let Some(be) = backend() else { return };
        assert!(be.bind());
        use super::decode::AttnP as Dap;
        let shapes = std::env::var("DATTN_SHAPES").unwrap_or("128:32:8:4096,128:32:8:8192,128:32:8:16384,128:32:8:32768".into());
        let kernels = std::env::var("DATTN_KERNELS").unwrap_or("dattn,dattnh,dattnq".into());
        let mut seed = 11;
        for sh in shapes.split(',') {
            let v: Vec<usize> = sh.split(':').map(|x| x.parse().unwrap()).collect();
            let (hd, nh, nkv, len) = (v[0], v[1], v[2], v[3]);
            let d = hd / 32;
            // (`DATTN_GRP`, `DATTN_SPLIT`: other groupings and chunk counts, for kernels being
            // tried with `OXINFER_DECODE_CU`.)
            let grp_env: Option<usize> = std::env::var("DATTN_GRP").ok().map(|v| v.parse().unwrap());
            let nsplit: u32 = std::env::var("DATTN_SPLIT").ok().map_or(64, |v| v.parse().unwrap());
            let q: Vec<f32> = (0..nh * hd).map(|_| rnd(&mut seed)).collect();
            let sp = [(len - 1) as u32, (len - 1) as u32, 1, 0];
            let dq = be.upload_bytes(q.as_ptr() as *const u8, q.len() * 4).unwrap();
            let dsp = be.upload_bytes(sp.as_ptr() as *const u8, 16).unwrap();
            let mut dout = 0u64;
            let mut part = 0u64;
            assert_eq!(unsafe { be.cu.cuMemAlloc_v2(&mut dout, nh * hd * 4) }, 0);
            assert_eq!(unsafe { be.cu.cuMemAlloc_v2(&mut part, nh * nsplit as usize * (hd + 2) * 4) }, 0);
            let p = Dap {
                nh: nh as u32,
                nkv: nkv as u32,
                window: 0,
                has_gate: 0,
                g_stride: 0,
                block: 0,
                scale: 1.0 / (hd as f32).sqrt(),
                _q: 0,
                splits: 64,
                ring: 0,
                tile: 0,
            };
            let hdu = hd as u32;
            for kn in kernels.split(',') {
                // (`dattng`: the GQA kernel of 16 heads of 128 on half rows, its own chunks.)
                let gq = kn == "dattng";
                let grp = if gq {
                    16
                } else {
                    grp_env.unwrap_or_else(|| super::decode::attn_grp(nh / nkv, d))
                };
                let p = Dap { tile: gq as u32, ..p };
                let bytes = match kn.chars().last() {
                    Some('h') | Some('g') => len * nkv * hd * 2,
                    Some('q') => len * nkv * crate::kv_q8::row_bytes(hd),
                    _ => len * nkv * hd * 4,
                };
                // Enough layers to pass the L2 (1 GB, 2 layers at least, 64 at most).
                let nl = (1usize << 30).div_ceil(2 * bytes).clamp(2, 64);
                let caches: Vec<(u64, u64)> = (0..nl)
                    .map(|_| {
                        let mut k = 0u64;
                        let mut v = 0u64;
                        assert_eq!(unsafe { be.cu.cuMemAlloc_v2(&mut k, bytes) }, 0);
                        assert_eq!(unsafe { be.cu.cuMemAlloc_v2(&mut v, bytes) }, 0);
                        // (Zeros: half, q8 and f32 zeros read the same.)
                        assert_eq!(unsafe { be.cu.cuMemsetD8_v2(k, 0, bytes) }, 0);
                        assert_eq!(unsafe { be.cu.cuMemsetD8_v2(v, 0, bytes) }, 0);
                        (k, v)
                    })
                    .collect();
                let f = be
                    .graph_func(
                        hd,
                        bench_kv_fmt(kn),
                        &if gq { "dattng_4".to_string() } else { format!("{kn}_{d}_{grp}") },
                    )
                    .unwrap();
                let comb = be.func("dattn_combine").unwrap();
                let mut best = f64::MAX;
                for _ in 0..10 {
                    unsafe { be.cu.cuCtxSynchronize() };
                    let t0 = std::time::Instant::now();
                    for i in 0..36 {
                        let (kc, vc) = caches[i % nl];
                        let mut a = [
                            &dq as *const _ as *mut c_void,
                            &kc as *const _ as *mut c_void,
                            &vc as *const _ as *mut c_void,
                            &dout as *const _ as *mut c_void,
                            &dq as *const _ as *mut c_void,
                            &part as *const _ as *mut c_void,
                            &dsp as *const _ as *mut c_void,
                            &p as *const _ as *mut c_void,
                        ];
                        assert!(be.launch(f, ((nh / grp) as u32, nsplit), 256, &mut a));
                        let mut c = [
                            &part as *const _ as *mut c_void,
                            &dout as *const _ as *mut c_void,
                            &dq as *const _ as *mut c_void,
                            &dsp as *const _ as *mut c_void,
                            &p as *const _ as *mut c_void,
                            &hdu as *const _ as *mut c_void,
                        ];
                        assert!(be.launch(comb, (nh as u32, 1), 256, &mut c));
                    }
                    unsafe { be.cu.cuCtxSynchronize() };
                    best = best.min(t0.elapsed().as_secs_f64() / 36.0);
                }
                println!(
                    "{kn:>8} hd {hd} heads {nh}/{nkv} len {len:6}: {:8.1} us a layer, {:6.1} GB/s",
                    best * 1e6,
                    2.0 * bytes as f64 / best / 1e9
                );
                for (k, v) in caches {
                    unsafe {
                        be.cu.cuMemFree_v2(k);
                        be.cu.cuMemFree_v2(v);
                    }
                }
            }
            for ptr in [dq, dsp, dout, part] {
                unsafe { be.cu.cuMemFree_v2(ptr) };
            }
        }
    }

    /// The prefill plans' Gated DeltaNet rule in three launches (`dgdn_qk_t`, `dgdn_bd_t`,
    /// `dgdn_seq_HDK`, `dgdn_out_t`) gives `dgdn_rule_t`'s states bit for bit, and its outputs too
    /// at a power-of-two value head dimension (within a rounding of the norm otherwise).
    #[test]
    fn dgdn_rule_split_matches() {
        let Some(be) = backend() else { return };
        assert!(be.bind());
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Dgr {
            nk: u32,
            nv: u32,
            key_dim: u32,
            flags: u32,
            eps: f32,
            qscale: f32,
            hdk: u32,
            hdv: u32,
        }
        let mut seed = 77;
        for (nk, nv, hdk, hdv, flags) in [
            (4usize, 4usize, 128usize, 128usize, 0u32),
            (2, 4, 128, 128, 1),
            (4, 4, 128, 96, 0),
            (4, 4, 64, 128, 0),
            (2, 4, 64, 96, 1),
            (2, 6, 32, 64, 2),
            (3, 3, 128, 256, 3),
        ] {
            let nt = 37usize;
            let key_dim = nk * hdk;
            let (cn, zn) = (2 * key_dim + nv * hdv, nv * hdv);
            // Rows a few floats apart, as a plan's (64-float aligned) rows are.
            let (cs, zs, bs, as_, os, ss) = (
                cn + 16,
                zn + 16,
                nv + 16,
                nv + 32,
                zn + 48,
                (2 * key_dim + 2 * nv).next_multiple_of(16),
            );
            let c: Vec<f32> = (0..nt * cs).map(|_| rnd(&mut seed) * 2.0).collect();
            let z: Vec<f32> = (0..nt * zs).map(|_| rnd(&mut seed) * 3.0).collect();
            let b: Vec<f32> = (0..nt * bs).map(|_| rnd(&mut seed) * 4.0).collect();
            let a: Vec<f32> = (0..nt * as_).map(|_| rnd(&mut seed) * 4.0).collect();
            let st0: Vec<f32> = (0..nv * hdk * hdv).map(|_| rnd(&mut seed)).collect();
            // decay coefficients (negative), dt bias, norm weights.
            let mut cst: Vec<f32> = (0..nv).map(|_| -rnd(&mut seed).abs() - 0.1).collect();
            cst.extend((0..nv).map(|_| rnd(&mut seed)));
            cst.extend((0..hdv).map(|_| 1.0 + rnd(&mut seed)));
            let p = Dgr {
                nk: nk as u32,
                nv: nv as u32,
                key_dim: key_dim as u32,
                flags,
                eps: 1e-6,
                qscale: (hdk as f32).powf(-0.5),
                hdk: hdk as u32,
                hdv: hdv as u32,
            };
            let up = |v: &[f32]| be.upload_bytes(v.as_ptr() as *const u8, v.len() * 4).unwrap();
            let (dc, dz, db, da, dcst) = (up(&c), up(&z), up(&b), up(&a), up(&cst));
            let (ds0, ds1) = (up(&st0), up(&st0));
            let zeros = vec![0f32; nt * os.max(ss)];
            let (do0, do1, dsc) = (up(&zeros), up(&zeros), up(&zeros));
            let (tt, csu, zsu, bsu, asu, osu, ssu) = (nt as u32, cs as u32, zs as u32, bs as u32, as_ as u32, os as u32, ss as u32);
            macro_rules! args {
                ($($v:expr),* $(,)?) => { [$( &$v as *const _ as *mut c_void ),*] };
            }
            let threads = (hdk / 32 * hdv) as u32;
            let whole = be.func(if threads > 512 { "dgdn_rule_t1k" } else { "dgdn_rule_t" }).unwrap();
            assert!(be.launch(
                whole,
                (nv as u32, 1),
                threads,
                &mut args![dc, dz, db, da, do0, ds0, dcst, p, tt, csu, zsu, bsu, asu, osu]
            ));
            let f = |n: &str| be.func(n).unwrap();
            assert!(be.launch(f("dgdn_qk_t"), (nk as u32, tt), hdk as u32, &mut args![dc, dsc, p, csu, ssu]));
            assert!(be.launch(
                f("dgdn_bd_t"),
                (tt, 1),
                (nv as u32).next_multiple_of(32),
                &mut args![db, da, dsc, dcst, p, bsu, asu, ssu]
            ));
            assert!(be.launch(
                f(&format!("dgdn_seq_{hdk}")),
                (nv as u32, 1),
                hdv as u32,
                &mut args![dc, dsc, do1, ds1, p, tt, csu, ssu, osu]
            ));
            // The block recurrence (`dgdn_seqb*`): dgdn_seq's states and raw outputs,
            // bit for bit.
            if threads <= 512 {
                let (ds2, do2) = (up(&st0), up(&zeros));
                let (name, blocks) = decode::gdn_block_kernel(&be, hdk, hdv);
                assert!(be.launch(
                    f(name),
                    (nv as u32, blocks),
                    threads / blocks,
                    &mut args![dc, dsc, do2, ds2, p, tt, csu, ssu, osu]
                ));
                let get = |d: u64, n: usize| {
                    let mut v = vec![0f32; n];
                    assert_eq!(unsafe { be.cu.cuMemcpyDtoH_v2(v.as_mut_ptr() as *mut c_void, d, n * 4) }, 0);
                    v
                };
                let (raw1, raw2) = (get(do1, nt * os), get(do2, nt * os));
                let (st1, st2) = (get(ds1, st0.len()), get(ds2, st0.len()));
                assert!(raw1.iter().any(|&v| v != 0.0));
                assert!(
                    st1.iter().zip(&st2).all(|(a, b)| a.to_bits() == b.to_bits()),
                    "dgdn_seqb: states differ at {hdk} x {hdv}"
                );
                assert!(
                    raw1.iter().zip(&raw2).all(|(a, b)| a.to_bits() == b.to_bits()),
                    "dgdn_seqb: outputs differ at {hdk} x {hdv}"
                );
                unsafe {
                    be.cu.cuMemFree_v2(ds2);
                    be.cu.cuMemFree_v2(do2);
                }
            }
            assert!(be.launch(f("dgdn_out_t"), (nv as u32, tt), hdv as u32, &mut args![dz, do1, dcst, p, zsu, osu]));
            let down = |d: u64, n: usize| {
                let mut v = vec![0f32; n];
                assert_eq!(unsafe { be.cu.cuMemcpyDtoH_v2(v.as_mut_ptr() as *mut c_void, d, n * 4) }, 0);
                v
            };
            let (o0, o1) = (down(do0, nt * os), down(do1, nt * os));
            let (s0, s1) = (down(ds0, st0.len()), down(ds1, st0.len()));
            assert!(o0.iter().any(|&v| v != 0.0) && o0.iter().all(|v| v.is_finite()), "{hdk} x {hdv}");
            assert!(
                s0.iter().zip(&s1).all(|(a, b)| a.to_bits() == b.to_bits()),
                "states differ at {hdk} x {hdv}"
            );
            if hdv.is_power_of_two() {
                assert!(
                    o0.iter().zip(&o1).all(|(a, b)| a.to_bits() == b.to_bits()),
                    "outputs differ at {hdk} x {hdv}"
                );
            } else {
                let worst = o0
                    .iter()
                    .zip(&o1)
                    .map(|(a, b)| (a - b).abs() / a.abs().max(1e-3))
                    .fold(0f32, f32::max);
                assert!(worst < 1e-6, "outputs differ at {hdk} x {hdv}: {worst:e}");
            }
            assert!(s0.iter().zip(&st0).any(|(a, b)| a != b));
            // The warp-per-column kernel sums in another order: to rounding.
            let (ds2, do2) = (up(&st0), up(&zeros));
            assert!(be.launch(
                f(&format!("dgdn_seqw_{hdk}")),
                ((hdv as u32).div_ceil(4), nv as u32),
                128,
                &mut args![dc, dsc, do2, ds2, p, tt, csu, ssu, osu]
            ));
            assert!(be.launch(f("dgdn_out_t"), (nv as u32, tt), hdv as u32, &mut args![dz, do2, dcst, p, zsu, osu]));
            let (o2, s2) = (down(do2, nt * os), down(ds2, st0.len()));
            let omax = o0.iter().fold(0f32, |m, v| m.max(v.abs()));
            let smax = s0.iter().fold(0f32, |m, v| m.max(v.abs()));
            let eo = o0.iter().zip(&o2).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max) / omax;
            let es = s0.iter().zip(&s2).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max) / smax;
            eprintln!("seqw {hdk} x {hdv}: outputs {eo:e} states {es:e}");
            assert!(eo < 2e-5 && es < 2e-5, "seqw at {hdk} x {hdv}: outputs {eo:e}, states {es:e}");
            for ptr in [dc, dz, db, da, dcst, ds0, ds1, ds2, do0, do1, do2, dsc] {
                unsafe { be.cu.cuMemFree_v2(ptr) };
            }
        }
    }

    /// The fast prefill plans' chunked Gated DeltaNet rule (`dgdn_ca_HDK`, `dgdn_cb_HDK_JW`
    /// between `dgdn_qk_t` / `dgdn_bd_t` and `dgdn_out_t`) against the token-by-token rule
    /// (`dgdn_rule_t`): outputs and states to f32 rounding, over passes of a chunk and less, at
    /// a chunk's end and past it, of many chunks, with decays near 1 and far from it, at every
    /// width of columns a block takes.
    #[test]
    fn dgdn_chunks_match_rule() {
        let Some(be) = backend() else { return };
        assert!(be.bind());
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Dgr {
            nk: u32,
            nv: u32,
            key_dim: u32,
            flags: u32,
            eps: f32,
            qscale: f32,
            hdk: u32,
            hdv: u32,
        }
        macro_rules! args {
            ($($v:expr),* $(,)?) => { [$( &$v as *const _ as *mut c_void ),*] };
        }
        let mut seed = 91;
        for (nk, nv, hdk, hdv, flags, nt, strong) in [
            (4usize, 4usize, 128usize, 128usize, 0u32, 300usize, false),
            (4, 4, 128, 128, 0, 1, false),
            (4, 4, 128, 128, 0, 31, true),
            (4, 4, 128, 128, 0, 32, false),
            (4, 4, 128, 128, 0, 33, true),
            (2, 4, 128, 128, 1, 97, false),
            (4, 4, 64, 128, 0, 70, true),
            (2, 4, 64, 96, 1, 65, false),
            (2, 6, 32, 64, 2, 40, false),
            (3, 3, 128, 256, 3, 129, true),
        ] {
            let key_dim = nk * hdk;
            let (cn, zn) = (2 * key_dim + nv * hdv, nv * hdv);
            let (cs, zs, bs, as_, os) = (cn + 16, zn + 16, nv + 16, nv + 32, zn + 48);
            let ss = decode::gdn_chunk_floats(key_dim, nv, hdk).next_multiple_of(16);
            let c: Vec<f32> = (0..nt * cs).map(|_| rnd(&mut seed) * 2.0).collect();
            let z: Vec<f32> = (0..nt * zs).map(|_| rnd(&mut seed) * 3.0).collect();
            let b: Vec<f32> = (0..nt * bs).map(|_| rnd(&mut seed) * 4.0).collect();
            let a: Vec<f32> = (0..nt * as_).map(|_| rnd(&mut seed) * 4.0).collect();
            let st0: Vec<f32> = (0..nv * hdk * hdv).map(|_| rnd(&mut seed)).collect();
            // Decay coefficients (negative: strong ones make decays near 0), dt bias, norm weights.
            let k = if strong { 8.0 } else { 0.05 };
            let mut cst: Vec<f32> = (0..nv).map(|_| -(rnd(&mut seed).abs() + 0.1) * k).collect();
            cst.extend((0..nv).map(|_| rnd(&mut seed)));
            cst.extend((0..hdv).map(|_| 1.0 + rnd(&mut seed)));
            let p = Dgr {
                nk: nk as u32,
                nv: nv as u32,
                key_dim: key_dim as u32,
                flags,
                eps: 1e-6,
                qscale: (hdk as f32).powf(-0.5),
                hdk: hdk as u32,
                hdv: hdv as u32,
            };
            let up = |v: &[f32]| be.upload_bytes(v.as_ptr() as *const u8, v.len() * 4).unwrap();
            let down = |d: u64, n: usize| {
                let mut v = vec![0f32; n];
                assert_eq!(unsafe { be.cu.cuMemcpyDtoH_v2(v.as_mut_ptr() as *mut c_void, d, n * 4) }, 0);
                v
            };
            let (dc, dz, db, da, dcst) = (up(&c), up(&z), up(&b), up(&a), up(&cst));
            let zeros = vec![0f32; nt * os.max(ss)];
            let (ds0, do0) = (up(&st0), up(&zeros));
            let (tt, csu, zsu, bsu, asu, osu, ssu) = (nt as u32, cs as u32, zs as u32, bs as u32, as_ as u32, os as u32, ss as u32);
            let threads = (hdk / 32 * hdv) as u32;
            let whole = be.func(if threads > 512 { "dgdn_rule_t1k" } else { "dgdn_rule_t" }).unwrap();
            assert!(be.launch(
                whole,
                (nv as u32, 1),
                threads,
                &mut args![dc, dz, db, da, do0, ds0, dcst, p, tt, csu, zsu, bsu, asu, osu]
            ));
            let (o0, s0) = (down(do0, nt * os), down(ds0, st0.len()));
            let omax = o0.iter().fold(0f32, |m, v| m.max(v.abs()));
            let smax = s0.iter().fold(0f32, |m, v| m.max(v.abs()));
            let f = |n: &str| be.func(n).unwrap();
            for jw in [16u32, 32, 64] {
                if !(hdv as u32).is_multiple_of(jw) && jw > 16 {
                    continue;
                }
                let (ds1, do1, dsc) = (up(&st0), up(&zeros), up(&zeros));
                assert!(be.launch(f("dgdn_qk_t"), (nk as u32, tt), hdk as u32, &mut args![dc, dsc, p, csu, ssu]));
                assert!(be.launch(
                    f("dgdn_bd_t"),
                    (tt, 1),
                    (nv as u32).next_multiple_of(32),
                    &mut args![db, da, dsc, dcst, p, bsu, asu, ssu]
                ));
                assert!(be.launch(
                    f(&format!("dgdn_ca_{hdk}")),
                    (tt.div_ceil(decode::GDN_C as u32), nv as u32),
                    256,
                    &mut args![dc, da, dsc, do1, dcst, p, tt, csu, asu, ssu, osu]
                ));
                let cb = f(&format!("dgdn_cb_{hdk}_{jw}"));
                let shm = decode::gdn_cb_shmem(hdk as u32, jw);
                assert_eq!(unsafe { be.cu.cuFuncSetAttribute(cb, 8, shm as c_int) }, 0);
                assert!(be.launch_shm(
                    cb,
                    ((hdv as u32).div_ceil(jw), nv as u32, 1),
                    8 * jw,
                    shm,
                    &mut args![dsc, do1, ds1, p, tt, ssu, osu]
                ));
                assert!(be.launch(f("dgdn_out_t"), (nv as u32, tt), hdv as u32, &mut args![dz, do1, dcst, p, zsu, osu]));
                let (o1, s1) = (down(do1, nt * os), down(ds1, st0.len()));
                assert!(
                    o1.iter().chain(&s1).all(|v| v.is_finite()),
                    "{hdk} x {hdv}, {nt} tokens, {jw} columns"
                );
                let eo = o0.iter().zip(&o1).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max) / omax;
                let es = s0.iter().zip(&s1).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max) / smax;
                eprintln!("chunks {hdk} x {hdv}, {nt} tokens, {jw} columns: outputs {eo:e} states {es:e}");
                assert!(
                    eo < 2e-5 && es < 2e-5,
                    "chunks at {hdk} x {hdv}, {nt} tokens, {jw} columns: outputs {eo:e}, states {es:e}"
                );
                for ptr in [ds1, do1, dsc] {
                    unsafe { be.cu.cuMemFree_v2(ptr) };
                }
            }
            for ptr in [dc, dz, db, da, dcst, ds0, do0] {
                unsafe { be.cu.cuMemFree_v2(ptr) };
            }
        }
    }

    /// Times the prefill plans' Gated DeltaNet rule by kernel at Qwen3.5's shapes
    /// (`BENCH_GDN=nk,nv,tokens`, default 16,16,512: Qwen3.5-0.8B), us, best of rounds:
    /// `cargo test --profile ci --lib dgdn_bench -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn dgdn_bench() {
        let Some(be) = backend() else { return };
        assert!(be.bind());
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Dgr {
            nk: u32,
            nv: u32,
            key_dim: u32,
            flags: u32,
            eps: f32,
            qscale: f32,
            hdk: u32,
            hdv: u32,
        }
        macro_rules! args {
            ($($v:expr),* $(,)?) => { [$( &$v as *const _ as *mut c_void ),*] };
        }
        let v: Vec<usize> = std::env::var("BENCH_GDN")
            .map(|v| v.split(',').map(|x| x.parse().unwrap()).collect())
            .unwrap_or_else(|_| vec![16, 16, 512]);
        let (nk, nv, nt, hdk, hdv) = (v[0], v[1], v[2], 128usize, 128usize);
        let mut seed = 3;
        let key_dim = nk * hdk;
        let (cs, zs, bs, as_, os) = (2 * key_dim + nv * hdv, nv * hdv, nv, nv, nv * hdv);
        let ss = decode::gdn_chunk_floats(key_dim, nv, hdk).next_multiple_of(16);
        let up = |v: &[f32]| be.upload_bytes(v.as_ptr() as *const u8, v.len() * 4).unwrap();
        let c: Vec<f32> = (0..nt * cs).map(|_| rnd(&mut seed)).collect();
        let small: Vec<f32> = (0..nt * zs.max(ss)).map(|_| rnd(&mut seed)).collect();
        let st0: Vec<f32> = (0..nv * hdk * hdv).map(|_| rnd(&mut seed) * 0.1).collect();
        let mut cst: Vec<f32> = (0..nv).map(|_| -0.5).collect();
        cst.extend((0..nv + hdv).map(|_| 1.0));
        let (dc, dz, db, da, dcst, ds, dout, dsc) = (
            up(&c),
            up(&small),
            up(&small),
            up(&small),
            up(&cst),
            up(&st0),
            up(&small),
            up(&small),
        );
        let p = Dgr {
            nk: nk as u32,
            nv: nv as u32,
            key_dim: key_dim as u32,
            flags: 0,
            eps: 1e-6,
            qscale: (hdk as f32).powf(-0.5),
            hdk: hdk as u32,
            hdv: hdv as u32,
        };
        let (tt, csu, zsu, bsu, asu, osu, ssu) = (nt as u32, cs as u32, zs as u32, bs as u32, as_ as u32, os as u32, ss as u32);
        let f = |n: &str| be.func(n).unwrap();
        let sync = || assert_eq!(unsafe { be.cu.cuCtxSynchronize() }, 0);
        let timed = |name: &str, g: &dyn Fn()| {
            let mut best = f64::MAX;
            for _ in 0..7 {
                sync();
                let t0 = Instant::now();
                for _ in 0..5 {
                    g();
                }
                sync();
                best = best.min(t0.elapsed().as_secs_f64() / 5.0);
            }
            eprintln!("{name:>16}: {:8.1} us", best * 1e6);
        };
        timed("dgdn_qk_t", &|| {
            assert!(be.launch(f("dgdn_qk_t"), (nk as u32, tt), hdk as u32, &mut args![dc, dsc, p, csu, ssu]))
        });
        timed("dgdn_bd_t", &|| {
            assert!(be.launch(
                f("dgdn_bd_t"),
                (tt, 1),
                (nv as u32).next_multiple_of(32),
                &mut args![db, da, dsc, dcst, p, bsu, asu, ssu]
            ))
        });
        timed("dgdn_seqw_128", &|| {
            assert!(be.launch(
                f("dgdn_seqw_128"),
                ((hdv as u32).div_ceil(4), nv as u32),
                128,
                &mut args![dc, dsc, dout, ds, p, tt, csu, ssu, osu]
            ))
        });
        timed("dgdn_ca_128", &|| {
            assert!(be.launch(
                f("dgdn_ca_128"),
                (tt.div_ceil(decode::GDN_C as u32), nv as u32),
                256,
                &mut args![dc, da, dsc, dout, dcst, p, tt, csu, asu, ssu, osu]
            ))
        });
        for jw in [16u32, 32, 64] {
            let cb = f(&format!("dgdn_cb_128_{jw}"));
            let shm = decode::gdn_cb_shmem(128, jw);
            assert_eq!(unsafe { be.cu.cuFuncSetAttribute(cb, 8, shm as c_int) }, 0);
            timed(&format!("dgdn_cb_128_{jw}"), &|| {
                assert!(be.launch_shm(
                    cb,
                    ((hdv as u32).div_ceil(jw), nv as u32, 1),
                    8 * jw,
                    shm,
                    &mut args![dsc, dout, ds, p, tt, ssu, osu]
                ))
            });
        }
        timed("dgdn_out_t", &|| {
            assert!(be.launch(
                f("dgdn_out_t"),
                (nv as u32, tt),
                hdv as u32,
                &mut args![dz, dout, dcst, p, zsu, osu]
            ))
        });
        for ptr in [dc, dz, db, da, dcst, ds, dout, dsc] {
            unsafe { be.cu.cuMemFree_v2(ptr) };
        }
    }

    /// A pass's own floor for its single matrix products ([`crate::gpu::with_matmul_floor`],
    /// Raon's): on this thread and for the length of the pass only, and never under the rows
    /// it names.
    #[test]
    fn a_pass_sets_the_floor_of_its_products() {
        let Some(be) = backend() else { return };
        if std::env::var_os("OXINFER_CUDA_MIN_T").is_some() || std::env::var_os("OXINFER_CUDA_MIN_FLOPS").is_some() {
            return;
        }
        use crate::gpu::Backend;
        // Raon-1 nano's MLP at a next turn of 21 tokens: 0.4e9 of work, under the card's floor.
        assert!(!be.wants(6144, 1536, 21) && be.wants(6144, 1536, 64));
        // (Taken where the weights are read in place, not on a card that would hold copies.)
        let taken = integrated();
        crate::gpu::with_matmul_floor(16, 0.0, || {
            assert_eq!(be.wants(6144, 1536, 21), taken);
            assert_eq!(be.wants(1536, 1536, 16), taken);
            assert!(!be.wants(6144, 1536, 15), "under the floor's rows");
            assert!(!be.wants(1500, 1536, 21), "a shape without a kernel");
            // (Another thread's products keep the card's floor.)
            std::thread::scope(|s| {
                s.spawn(|| assert!(!be.wants(6144, 1536, 21)));
            });
            // (Nested: the inner one, then the outer one again.)
            crate::gpu::with_matmul_floor(32, 1e12, || assert_eq!(be.wants(6144, 1536, 64), !taken));
            assert_eq!(be.wants(6144, 1536, 21), taken);
        });
        assert!(!be.wants(6144, 1536, 21), "the floor outlived its pass");
    }

    /// The prefill plans' tensor-core attention (`dfattn_D`): queries of a step after cached
    /// positions, causal, with and without a window and an output gate, grouped heads, a partial
    /// last tile of queries, a sliding window's cache as a ring that wrapped, against the f64
    /// definition (to f16's rounding of the operands).
    #[test]
    fn prefill_flash_attention_matches_definition() {
        let Some(be) = backend() else { return };
        assert!(be.bind());
        use super::decode::AttnP as Dap;
        let mut seed = 5;
        for (kn, d, nh, nkv) in [
            ("dfattn", 64usize, 4usize, 2usize),
            ("dfattn", 128, 4, 2),
            ("dfattn", 256, 4, 2),
            ("dfattn", 256, 8, 2),
            ("dfattn", 512, 4, 2),
            ("dfattn", 512, 8, 2),
            ("dfattnx", 256, 4, 2),
            ("dfattnx", 512, 8, 2),
            ("dfattn2", 64, 4, 2),
            ("dfattn2", 128, 4, 2),
            ("dfattn2", 128, 4, 1),
            ("dfattn2", 64, 3, 3),
            ("dfattn2", 128, 16, 2),
        ] {
            let t = 300usize;
            // Positions of the longest case (keys of every case: their first positions).
            let most = 500 + t;
            let (qs, gs) = (nh * d + 16, nh * d);
            let k: Vec<f32> = (0..most * nkv * d).map(|_| rnd(&mut seed) * 2.0).collect();
            let v: Vec<f32> = (0..most * nkv * d).map(|_| rnd(&mut seed) * 2.0).collect();
            let q: Vec<f32> = (0..t * qs).map(|_| rnd(&mut seed) * 2.0).collect();
            let gate: Vec<f32> = (0..t * gs).map(|_| rnd(&mut seed) * 4.0).collect();
            let up = |v: &[f32]| be.upload_bytes(v.as_ptr() as *const u8, v.len() * 4).unwrap();
            let (dq, dg) = (up(&q), up(&gate));
            let mut dout = 0u64;
            assert_eq!(unsafe { be.cu.cuMemAlloc_v2(&mut dout, t * nh * d * 4) }, 0);
            let f = be.graph_func(d, KvFmt::F32, &format!("{kn}_{d}")).unwrap();
            let two = kn == "dfattn2";
            let hb = dfattn2_heads(nh, nkv);
            if two {
                assert_eq!(unsafe { be.cu.cuFuncSetAttribute(f, 8, dfattn2_shmem(d) as c_int) }, 0);
            }
            let scale = 1.0 / (d as f32).sqrt();
            // (first position, window, gate, ring): the rings (`kv_rings`: a sliding layer's
            // device copy, position p at row p % ring) as small as the step allows, wrapped
            // (past positions overwritten by later ones) before and within the step.
            for (pos0, window, has_gate, ring) in [
                (37usize, 0u32, 0u32, 0u32),
                (37, 50, 0, 0),
                (37, 0, 1, 0),
                (37, 130, 1, 0),
                (500, 50, 0, 50 + t as u32 - 1),
                (500, 130, 1, 130 + t as u32 - 1),
            ] {
                let len = pos0 + t;
                let sp: Vec<u32> = (0..t).flat_map(|j| [(pos0 + j) as u32, pos0 as u32, t as u32, j as u32]).collect();
                let rows = |x: &[f32]| -> Vec<f32> {
                    let row = nkv * d;
                    if ring == 0 {
                        return x[..len * row].to_vec();
                    }
                    let mut r = vec![0f32; ring as usize * row];
                    for p in 0..len {
                        let at = p % ring as usize * row;
                        r[at..at + row].copy_from_slice(&x[p * row..(p + 1) * row]);
                    }
                    r
                };
                let (dk, dv) = (up(&rows(&k)), up(&rows(&v)));
                let dsp = be.upload_bytes(sp.as_ptr() as *const u8, sp.len() * 4).unwrap();
                let p = Dap {
                    nh: nh as u32,
                    nkv: nkv as u32,
                    window,
                    has_gate,
                    g_stride: d as u32,
                    block: 0,
                    scale,
                    _q: 0,
                    splits: 64,
                    ring,
                    tile: 0,
                };
                let (tt, qsu, os, gsu) = (t as u32, qs as u32, (nh * d) as u32, gs as u32);
                let mut args = [
                    &dq as *const _ as *mut c_void,
                    &dk as *const _ as *mut c_void,
                    &dv as *const _ as *mut c_void,
                    &dout as *const _ as *mut c_void,
                    &dg as *const _ as *mut c_void,
                    &dsp as *const _ as *mut c_void,
                    &p as *const _ as *mut c_void,
                    &tt as *const _ as *mut c_void,
                    &qsu as *const _ as *mut c_void,
                    &os as *const _ as *mut c_void,
                    &gsu as *const _ as *mut c_void,
                    &hb as *const _ as *mut c_void,
                ];
                assert!(if two {
                    let grid = ((t as u32).div_ceil(128 / hb), nh as u32 / hb, 1);
                    be.launch_shm(f, grid, 256, dfattn2_shmem(d), &mut args)
                } else if dfattn_shmem(d) != 0 {
                    assert_eq!(unsafe { be.cu.cuFuncSetAttribute(f, 8, dfattn_shmem(d) as c_int) }, 0);
                    let grid = ((t as u32).div_ceil(64), nh as u32, 1);
                    be.launch_shm(f, grid, 128, dfattn_shmem(d), &mut args[..11])
                } else {
                    be.launch(f, ((t as u32).div_ceil(64), nh as u32), 128, &mut args[..11])
                });
                let mut out = vec![0f32; t * nh * d];
                assert_eq!(
                    unsafe { be.cu.cuMemcpyDtoH_v2(out.as_mut_ptr() as *mut c_void, dout, out.len() * 4) },
                    0
                );
                let mut worst = 0f64;
                for j in 0..t {
                    let pos = pos0 + j;
                    let lo = if window != 0 && pos + 1 > window as usize {
                        pos + 1 - window as usize
                    } else {
                        0
                    };
                    for h in 0..nh {
                        let kvh = h / (nh / nkv);
                        let qr = &q[j * qs + h * d..j * qs + (h + 1) * d];
                        let sc: Vec<f64> = (lo..=pos)
                            .map(|kp| {
                                let kr = &k[(kp * nkv + kvh) * d..(kp * nkv + kvh + 1) * d];
                                qr.iter().zip(kr).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>() * scale as f64
                            })
                            .collect();
                        let m = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                        let e: Vec<f64> = sc.iter().map(|s| (s - m).exp()).collect();
                        let l: f64 = e.iter().sum();
                        for i in 0..d {
                            let mut r: f64 = (lo..=pos)
                                .zip(&e)
                                .map(|(kp, w)| w * v[(kp * nkv + kvh) * d + i] as f64)
                                .sum::<f64>()
                                / l;
                            if has_gate == 1 {
                                r /= 1.0 + (-(gate[j * gs + h * d + i] as f64)).exp();
                            }
                            worst = worst.max((out[j * nh * d + h * d + i] as f64 - r).abs());
                        }
                    }
                }
                // f16 operands: ~1e-4 measured, values up to 1 in magnitude.
                assert!(
                    worst < 1e-3,
                    "{kn}_{d} heads {nh}/{nkv} after {pos0} window {window} gate {has_gate} ring {ring}: \
                     error {worst:.2e}"
                );
                for ptr in [dk, dv, dsp] {
                    unsafe { be.cu.cuMemFree_v2(ptr) };
                }
            }
            for ptr in [dq, dg, dout] {
                unsafe { be.cu.cuMemFree_v2(ptr) };
            }
        }
    }

    /// QSA's sparse attention on the tensor cores (`dqsa_mask_t`, then `dfattns_D`): each query
    /// of a step after cached positions over its own blocks (random ones, in `dqsa_topk_t`'s
    /// list format, every block while at most `top` are complete), the incomplete tail and its
    /// own position, with an output gate, against the f64 definition.
    #[test]
    fn prefill_sparse_flash_attention_matches_definition() {
        let Some(be) = backend() else { return };
        assert!(be.bind());
        use super::decode::AttnP as Dap;
        let mut seed = 11;
        let (r, top) = (4usize, 9usize);
        for (d, nh, nkv) in [(64usize, 4usize, 2usize), (128, 4, 2), (256, 8, 2)] {
            let (t, pos0) = (300usize, 37usize);
            let len = pos0 + t;
            let (qs, gs) = (nh * d + 16, nh * d);
            let k: Vec<f32> = (0..len * nkv * d).map(|_| rnd(&mut seed) * 2.0).collect();
            let v: Vec<f32> = (0..len * nkv * d).map(|_| rnd(&mut seed) * 2.0).collect();
            let q: Vec<f32> = (0..t * qs).map(|_| rnd(&mut seed) * 2.0).collect();
            let gate: Vec<f32> = (0..t * gs).map(|_| rnd(&mut seed) * 4.0).collect();
            let sp: Vec<u32> = (0..t).flat_map(|j| [(pos0 + j) as u32, pos0 as u32, t as u32, j as u32]).collect();
            // Each token's positions: `top` random complete blocks in order, then the tail.
            let sels = top * r + r;
            let mut sel = vec![0u32; t * sels];
            let mut seen: Vec<Vec<usize>> = Vec::with_capacity(t);
            for j in 0..t {
                let pos = pos0 + j;
                let nb = (pos + 1) / r;
                if nb <= top {
                    seen.push((0..=pos).collect());
                    continue;
                }
                let mut blocks: Vec<usize> = (0..nb).collect();
                for i in 0..top {
                    let pick = i + ((rnd(&mut seed) + 1.0) * 0.5 * (nb - i) as f32) as usize % (nb - i);
                    blocks.swap(i, pick);
                }
                let mut b = blocks[..top].to_vec();
                b.sort_unstable();
                let mut list: Vec<usize> = b.iter().flat_map(|&b| b * r..(b + 1) * r).collect();
                list.extend(nb * r..=pos);
                for (i, &p) in list.iter().enumerate() {
                    sel[j * sels + i] = p as u32;
                }
                seen.push(list);
            }
            let up = |v: &[f32]| be.upload_bytes(v.as_ptr() as *const u8, v.len() * 4).unwrap();
            let (dk, dv, dq, dg) = (up(&k), up(&v), up(&q), up(&gate));
            let dsp = be.upload_bytes(sp.as_ptr() as *const u8, sp.len() * 4).unwrap();
            let dsel = be.upload_bytes(sel.as_ptr() as *const u8, sel.len() * 4).unwrap();
            let mw = len.div_ceil(r).div_ceil(32) as u32;
            let (mut dout, mut dmsk) = (0u64, 0u64);
            assert_eq!(unsafe { be.cu.cuMemAlloc_v2(&mut dout, t * nh * d * 4) }, 0);
            assert_eq!(unsafe { be.cu.cuMemAlloc_v2(&mut dmsk, t * mw as usize * 4) }, 0);
            let fm = be.func("dqsa_mask_t").unwrap();
            let scale = 1.0 / (d as f32).sqrt();
            let p = Dap {
                nh: nh as u32,
                nkv: nkv as u32,
                window: 0,
                has_gate: 1,
                g_stride: d as u32,
                block: 0,
                scale,
                _q: 0,
                splits: 64,
                ring: 0,
                tile: 0,
            };
            let (tt, qsu, os, gsu) = (t as u32, qs as u32, (nh * d) as u32, gs as u32);
            let (topu, rsh, selsu) = (top as u32, r.trailing_zeros(), sels as u32);
            let mut margs = [
                &dsel as *const _ as *mut c_void,
                &dsp as *const _ as *mut c_void,
                &dmsk as *const _ as *mut c_void,
                &topu as *const _ as *mut c_void,
                &rsh as *const _ as *mut c_void,
                &selsu as *const _ as *mut c_void,
                &mw as *const _ as *mut c_void,
            ];
            assert!(be.launch(fm, (tt, 1), 256, &mut margs));
            // f16 operands, as `prefill_flash_attention_matches_definition`; then the split
            // kernel (two f16 halves an operand: the plans of a graph with planes), which is
            // held to f32's rounding.
            for (name, tol) in [("dfattns", 1e-3), ("dfattnxs", 2e-6)] {
                let f = be.graph_func(d, KvFmt::F32, &format!("{name}_{d}")).unwrap();
                let mut args = [
                    &dq as *const _ as *mut c_void,
                    &dk as *const _ as *mut c_void,
                    &dv as *const _ as *mut c_void,
                    &dout as *const _ as *mut c_void,
                    &dg as *const _ as *mut c_void,
                    &dsp as *const _ as *mut c_void,
                    &p as *const _ as *mut c_void,
                    &tt as *const _ as *mut c_void,
                    &qsu as *const _ as *mut c_void,
                    &os as *const _ as *mut c_void,
                    &gsu as *const _ as *mut c_void,
                    &dmsk as *const _ as *mut c_void,
                    &mw as *const _ as *mut c_void,
                    &rsh as *const _ as *mut c_void,
                ];
                assert!(be.launch(f, (tt.div_ceil(64), nh as u32), 128, &mut args));
                let mut out = vec![0f32; t * nh * d];
                assert_eq!(
                    unsafe { be.cu.cuMemcpyDtoH_v2(out.as_mut_ptr() as *mut c_void, dout, out.len() * 4) },
                    0
                );
                let mut worst = 0f64;
                for (j, keys) in seen.iter().enumerate() {
                    for h in 0..nh {
                        let kvh = h / (nh / nkv);
                        let qr = &q[j * qs + h * d..j * qs + (h + 1) * d];
                        let sc: Vec<f64> = keys
                            .iter()
                            .map(|&kp| {
                                let kr = &k[(kp * nkv + kvh) * d..(kp * nkv + kvh + 1) * d];
                                qr.iter().zip(kr).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>() * scale as f64
                            })
                            .collect();
                        let m = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                        let e: Vec<f64> = sc.iter().map(|s| (s - m).exp()).collect();
                        let l: f64 = e.iter().sum();
                        for i in 0..d {
                            let mut r: f64 = keys
                                .iter()
                                .zip(&e)
                                .map(|(&kp, w)| w * v[(kp * nkv + kvh) * d + i] as f64)
                                .sum::<f64>()
                                / l;
                            r /= 1.0 + (-(gate[j * gs + h * d + i] as f64)).exp();
                            worst = worst.max((out[j * nh * d + h * d + i] as f64 - r).abs());
                        }
                    }
                }
                assert!(worst < tol, "{name}_{d} heads {nh}/{nkv}: error {worst:.2e}");
            }
            for ptr in [dk, dv, dq, dg, dsp, dsel, dout, dmsk] {
                unsafe { be.cu.cuMemFree_v2(ptr) };
            }
        }
    }

    /// The narrow GDN gates and router use a block per output. Check partial chunks at
    /// 2592 columns, the 8192-column shared-memory limit and a streamed bf16 alignment.
    #[test]
    fn narrow_float_matvecs_match_one_warp_per_four_rows() {
        let Some(be) = backend() else { return };
        assert!(be.bind());
        macro_rules! args {
            ($($v:ident),*) => { [$( &$v as *const _ as *mut c_void ),*] };
        }
        let mut seed = 29;
        let (no, mode, gate) = (49u32, 0u32, 0u64);
        let size = no as usize * 4;
        for ni in [1024u32, 2592, 5120, 8192] {
            let n = ni as usize;
            let x = f32s(n + 1, &mut seed);
            let dx = be.upload_bytes(x.as_ptr().cast(), 4 * x.len()).unwrap();
            let mut dy = 0u64;
            assert_eq!(unsafe { be.cu.cuMemAlloc_v2(&mut dy, size) }, 0);
            for (name, offset) in [("bf", 0), ("bf", 8), ("f32", 0)] {
                let count = no as usize * n;
                let w = if name == "bf" {
                    be.upload_bytes(bf16(count + 4, &mut seed).as_ptr().cast(), 2 * count + 8)
                } else {
                    be.upload_bytes(f32s(count, &mut seed).as_ptr().cast(), 4 * count)
                }
                .unwrap();
                let dw = [w + offset, 0, 0, 0]; // DW with just the data pointer
                let input = dx + if offset == 0 { 0 } else { 4 };
                let run = |row: bool| {
                    let mut v = vec![0u32; no as usize];
                    assert!(be.htod(dy, &vec![if row { 1f32 } else { 0f32 }; no as usize]));
                    if row {
                        let f = be.func(&format!("dmv_row_{name}")).unwrap();
                        assert!(be.launch(f, (no, 1), 256, &mut args![dw, input, dy, ni]));
                    } else {
                        let f = be.func(&format!("dmv_{name}")).unwrap();
                        assert!(be.launch(f, (no.div_ceil(16), 1), 128, &mut args![dw, dw, input, dy, no, ni, mode, gate]));
                    }
                    assert_eq!(unsafe { be.cu.cuMemcpyDtoH_v2(v.as_mut_ptr().cast(), dy, size) }, 0);
                    v
                };
                assert_eq!(run(false), run(true), "{name} {ni} columns, offset {offset}");
                unsafe {
                    be.cu.cuMemFree_v2(w);
                }
            }
            unsafe {
                be.cu.cuMemFree_v2(dx);
                be.cu.cuMemFree_v2(dy);
            }
        }
    }

    /// The decode matvecs (`cuda_decode.cu`): every format and output mode against the f64
    /// definition, and the multi-token kernel bit-identical to the single-token one per token
    /// (what makes a verification pass equal to one-token steps).
    #[test]
    fn decode_matvecs_match_definition_and_each_other() {
        let Some(be) = backend() else { return };
        assert!(be.bind());
        #[repr(C)]
        #[derive(Clone, Copy, Default)]
        struct Dw {
            q: u64,
            s: u64,
            o: u64,
            gpr: u32,
            gk: u32,
        }
        let dw = |cw: &CudaWeight| Dw {
            q: cw.data,
            s: cw.scales,
            o: cw.offsets,
            gpr: cw.gpr,
            gk: cw.gk,
        };
        // 100 rows: a partial group of 4 rows per warp, and of 16 per block.
        let (n_out, n_in, t) = (100, 2560, 5);
        let mut seed = 21;
        let w = bf16(n_out * n_in, &mut seed);
        let w2 = bf16(n_out * n_in, &mut seed);
        let (q8, q8b) = (quantize_bf16(&w, n_out, n_in), quantize_bf16(&w2, n_out, n_in));
        let (q4, q4b) = (quantize_q4(&w, n_out, n_in), quantize_q4(&w2, n_out, n_in));
        let (qa, _) = affine(n_out, n_in, 64, &mut seed);
        let (qa2, _) = affine(n_out, n_in, 64, &mut seed);
        type Case<'a> = (&'a str, WeightRef<'a>, WeightRef<'a>, Vec<f32>, Vec<f32>);
        let cases: Vec<Case> = vec![
            ("bf", WeightRef::Bf16(&w), WeightRef::Bf16(&w2), dense_bf(&w), dense_bf(&w2)),
            ("q8", WeightRef::Q8(&q8), WeightRef::Q8(&q8b), dense_q8(&q8), dense_q8(&q8b)),
            ("q4", WeightRef::Q4(&q4), WeightRef::Q4(&q4b), dense_q4(&q4), dense_q4(&q4b)),
            ("q4a", WeightRef::Q4(&qa), WeightRef::Q4(&qa2), dense_q4(&qa), dense_q4(&qa2)),
        ];
        // Token rows 800 floats apart (a multi-token plan's padded stride), one gate per token.
        let xs = 2624usize;
        let x: Vec<f32> = (0..t * xs).map(|_| rnd(&mut seed) * 2.0).collect();
        let gates: Vec<f32> = (0..t).map(|_| rnd(&mut seed) * 4.0).collect();
        let y0: Vec<f32> = (0..t * n_out).map(|_| rnd(&mut seed)).collect();
        let dx = be.upload_bytes(x.as_ptr() as *const u8, x.len() * 4).unwrap();
        let dg = be.upload_bytes(gates.as_ptr() as *const u8, gates.len() * 4).unwrap();
        let mut dy = 0u64;
        assert_eq!(unsafe { be.cu.cuMemAlloc_v2(&mut dy, t * n_out * 4) }, 0);
        let down = |n: usize| -> Vec<f32> {
            let mut v = vec![0f32; n];
            assert_eq!(unsafe { be.cu.cuMemcpyDtoH_v2(v.as_mut_ptr() as *mut c_void, dy, n * 4) }, 0);
            v
        };
        for (name, a, b, da, db) in &cases {
            let (ca, cb) = (dw(&be.upload_weight(a).unwrap()), dw(&be.upload_weight(b).unwrap()));
            let f1 = be.func(&format!("dmv_{name}")).unwrap();
            // The multi-token kernels with the tokens each takes (the Q4 formats' register
            // tiles of 2, 4 and 8 tokens).
            // (Their gate / up pairs' own kernels, `dmvk<T>p_q4`, for modes 2 and 3.)
            let fks = |pair: bool| -> Vec<(*mut c_void, usize)> {
                let p = if pair { "p" } else { "" };
                if name.starts_with("q4") {
                    vec![(format!("dmvk2{p}"), 2), (format!("dmvk4{p}"), 4), (format!("dmvk{p}"), t)]
                } else {
                    vec![("dmvk".to_string(), t)]
                }
                .into_iter()
                .map(|(k, n)| (be.func(&format!("{k}_{name}")).unwrap(), n))
                .collect()
            };
            for (mode, (fk, tk)) in (0u32..5).flat_map(|m| fks(m == 2 || m == 3).into_iter().map(move |f| (m, f))) {
                // Single-token kernel, token by token.
                assert!(be.htod(dy, &y0));
                for j in 0..t {
                    let (xj, yj, gj) = (dx + (j * xs * 4) as u64, dy + (j * n_out * 4) as u64, dg + (j * 4) as u64);
                    let (no, ni) = (n_out as u32, n_in as u32);
                    let mut args = [
                        &ca as *const _ as *mut c_void,
                        &cb as *const _ as *mut c_void,
                        &xj as *const _ as *mut c_void,
                        &yj as *const _ as *mut c_void,
                        &no as *const _ as *mut c_void,
                        &ni as *const _ as *mut c_void,
                        &mode as *const _ as *mut c_void,
                        &gj as *const _ as *mut c_void,
                    ];
                    assert!(be.launch(f1, ((n_out as u32).div_ceil(16), 1), 128, &mut args));
                }
                let single = down(t * n_out);
                // Multi-token kernel, all tokens at once.
                assert!(be.htod(dy, &y0));
                let (no, ni, xsu, ysu, gs, nt) = (n_out as u32, n_in as u32, xs as u32, n_out as u32, 1u32, tk as u32);
                let mut args = [
                    &ca as *const _ as *mut c_void,
                    &cb as *const _ as *mut c_void,
                    &dx as *const _ as *mut c_void,
                    &xsu as *const _ as *mut c_void,
                    &dy as *const _ as *mut c_void,
                    &ysu as *const _ as *mut c_void,
                    &no as *const _ as *mut c_void,
                    &ni as *const _ as *mut c_void,
                    &mode as *const _ as *mut c_void,
                    &dg as *const _ as *mut c_void,
                    &gs as *const _ as *mut c_void,
                    &nt as *const _ as *mut c_void,
                ];
                assert!(be.launch(fk, ((n_out as u32).div_ceil(32), 1), 256, &mut args));
                let mut multi = down(t * n_out);
                assert!(
                    single[..tk * n_out].iter().zip(&multi).all(|(p, q)| p.to_bits() == q.to_bits()),
                    "{name} mode {mode}, {tk} tokens: the multi-token kernel differs from the single-token one"
                );
                // (The tokens the kernel did not take are the single-token kernel's.)
                multi[tk * n_out..].copy_from_slice(&single[tk * n_out..]);
                // The definition, in f64.
                let mut r = vec![0f32; t * n_out];
                for j in 0..t {
                    let xr = &x[j * xs..j * xs + n_in];
                    for o in 0..n_out {
                        let dot = |m: &[f32]| (0..n_in).map(|k| m[o * n_in + k] as f64 * xr[k] as f64).sum::<f64>();
                        let (av, bv, y) = (dot(da), dot(db), y0[j * n_out + o] as f64);
                        let g = gates[j] as f64;
                        r[j * n_out + o] = match mode {
                            0 => av,
                            1 => y + av,
                            2 => av / (1.0 + (-av).exp()) * bv,
                            3 => 0.5 * av * (1.0 + (0.7978845608 * (av + 0.044715 * av * av * av)).tanh()) * bv,
                            _ => y + av / (1.0 + (-g).exp()),
                        } as f32;
                    }
                }
                let e = row_err(&multi, &r, n_out);
                assert!(e < 1e-5, "{name} mode {mode}: error {e} against the definition");
            }
        }
    }

    /// The int8 prefill GEMM (`cuda_gemmq.cu`) of every format that has one, on each of its
    /// tiles over row counts and shapes that leave parts of tiles to the scratch: against the
    /// exact GEMM over the rows it rounds x to (so only the order of the f32 sums differs), and
    /// its gate / up pair against the two GEMMs and the activation on the host.
    #[test]
    fn ggml_int8_gemm_matches_exact_over_rounded_rows() {
        use crate::ggml::{GgmlType, GgufMatrix, random_blocks};
        let Some(be) = backend() else { return };
        assert!(be.bind());
        let sync = || assert_eq!(unsafe { be.cu.cuCtxSynchronize() }, 0);
        let sms = SMS.load(Ordering::Relaxed) as usize;
        let mut seed = 11;
        // The tiles the plans take: by the rows, then by the length of a block's share.
        assert_eq!(gemmq_tile(2000, 290, 8192, 84), 0);
        assert_eq!(gemmq_tile(520, 300, 1024, 84), 1);
        assert_eq!(gemmq_tile(330, 100, 768, 84), 1);
        assert_eq!(gemmq_tile(16384, 64, 2048, 84), 2);
        assert_eq!(gemmq_tile(32, 2048, 2560, 84), 2);
        let mut fix = 0u64;
        assert_eq!(unsafe { be.cu.cuMemAlloc_v2(&mut fix, gemmq_fix_floats() * 4) }, 0);
        let words = vec![0u32; 1 + 2 * sms];
        let stw = be.upload_bytes(words.as_ptr() as *const u8, words.len() * 4).unwrap();
        for kind in [
            GgmlType::Q4_K,
            GgmlType::Q5_K,
            GgmlType::Q6_K,
            GgmlType::Q8_0,
            GgmlType::Q3_K,
            GgmlType::IQ4_XS,
            GgmlType::IQ4_NL,
            GgmlType::IQ3_S,
            GgmlType::IQ3_XXS,
            GgmlType::IQ2_XXS,
            GgmlType::IQ2_XS,
            GgmlType::IQ2_S,
            GgmlType::IQ1_S,
            GgmlType::IQ1_M,
        ] {
            // (rows, outputs, inputs).
            // (The last: outputs in whole blocks of 32 but not of 64, for the pairs' rounding.)
            for (t, n_out, n_in) in [
                (9usize, 200usize, 256usize),
                (64, 1100, 512),
                (100, 330, 768),
                (300, 520, 1024),
                (150, 352, 512),
            ] {
                let bytes = random_blocks(kind, n_out * n_in / kind.block_size(), &mut seed);
                let bytes2 = random_blocks(kind, n_out * n_in / kind.block_size(), &mut seed);
                let (m, m2) = (
                    GgufMatrix::from_bytes(kind, &bytes, n_out, n_in).unwrap(),
                    GgufMatrix::from_bytes(kind, &bytes2, n_out, n_in).unwrap(),
                );
                let (cw, cw2) = (
                    be.upload_weight(&WeightRef::Gguf(&m)).unwrap(),
                    be.upload_weight(&WeightRef::Gguf(&m2)).unwrap(),
                );
                let ((k, w), (_, w2)) = (Wg::of(&cw).unwrap(), Wg::of(&cw2).unwrap());
                assert!(k.for_plan(true).has_gemmq(), "{kind}");
                let low_iq = matches!(
                    kind,
                    GgmlType::IQ1_S | GgmlType::IQ1_M | GgmlType::IQ2_XXS | GgmlType::IQ2_XS | GgmlType::IQ2_S
                );
                assert_eq!(k.for_plan(false).has_gemmq(), !low_iq, "{kind}");
                assert_eq!(k.for_plan(false).gemmqx.is_null(), low_iq, "{kind}");
                let nb = n_in / 32;
                // Rows with a few large values, as a model's activations have.
                let x: Vec<f32> = (0..t * n_in)
                    .map(|i| rnd(&mut seed) * if i % 97 == 0 { 40.0 } else { 2.0 })
                    .collect();
                let dx = be.upload_bytes(x.as_ptr() as *const u8, x.len() * 4).unwrap();
                let (mut dy, mut xq, mut xd) = (0u64, 0u64, 0u64);
                assert_eq!(unsafe { be.cu.cuMemAlloc_v2(&mut dy, t * n_out * 4) }, 0);
                assert_eq!(unsafe { be.cu.cuMemAlloc_v2(&mut xq, t * n_in) }, 0);
                assert_eq!(unsafe { be.cu.cuMemAlloc_v2(&mut xd, t * nb * 8) }, 0);
                let (ni, no, tt) = (n_in as u32, n_out as u32, t as u32);
                let mut a = [
                    &dx as *const _ as *mut c_void,
                    &ni as *const _ as *mut c_void,
                    &ni as *const _ as *mut c_void,
                    &xq as *const _ as *mut c_void,
                    &xd as *const _ as *mut c_void,
                    &stw as *const _ as *mut c_void,
                ];
                assert!(be.launch(k.dq8_t, ((ni / 32).div_ceil(8), tt), 256, &mut a));
                // The pairs' rounding of their outputs (`GemmQ::oq`), and `dq8_t`'s of the same.
                let (mut oq, mut od, mut rq, mut rd) = (0u64, 0u64, 0u64, 0u64);
                for (b, n) in [
                    (&mut oq, t * n_out),
                    (&mut od, t * n_out / 4),
                    (&mut rq, t * n_out),
                    (&mut rd, t * n_out / 4),
                ] {
                    assert_eq!(unsafe { be.cu.cuMemAlloc_v2(b, n.max(4)) }, 0);
                }
                let rounds = |tile: usize| n_out.is_multiple_of(32) && gemmq_pair_rounds(tile);
                let run_q = |tile: usize, wa: Wg, pair: Option<Wg>, mode: u32, q8: bool| -> Vec<f32> {
                    let (f, g, threads, shm) = gemmq_launch_on(&k, pair.is_some(), tile, no, tt, ni).unwrap();
                    let pq = GemmQ {
                        xq,
                        xd,
                        y: dy,
                        st: stw + 4,
                        flag: stw,
                        n_in: ni,
                        n_out: no,
                        rows: tt,
                        ys: no,
                        mode,
                        seq: gemmq_seq(),
                        oq: if q8 { oq } else { 0 },
                        od: if q8 { od } else { 0 },
                    };
                    let wb = pair.unwrap_or(wa);
                    let mut a = [
                        &wa as *const _ as *mut c_void,
                        &wb as *const _ as *mut c_void,
                        &pq as *const _ as *mut c_void,
                        &fix as *const _ as *mut c_void,
                    ];
                    let a: &mut [*mut c_void] = if pair.is_some() { &mut a } else { &mut a[1..] };
                    assert!(be.launch_shm(f, (g, 1, 1), threads, shm, a));
                    sync();
                    let mut y = vec![0f32; t * n_out];
                    assert!(be.dtoh(&mut y, dy));
                    y
                };
                let run = |tile: usize, wa: Wg, pair: Option<Wg>, mode: u32| run_q(tile, wa, pair, mode, false);
                // x as rounded (d q per block), through the exact GEMM.
                let mut qb = vec![0f32; t * n_in / 4];
                let mut db = vec![0f32; t * nb * 2];
                sync();
                assert!(be.dtoh(&mut qb, xq) && be.dtoh(&mut db, xd));
                let qb: &[i8] = unsafe { std::slice::from_raw_parts(qb.as_ptr() as *const i8, t * n_in) };
                let xr: Vec<f32> = (0..t * n_in)
                    .map(|i| db[2 * ((i / n_in) * nb + (i % n_in) / 32)] * qb[i] as f32)
                    .collect();
                // The rounding is the decode kernels': within half a step of each value.
                for (i, (&a, &b)) in x.iter().zip(&xr).enumerate() {
                    let d = db[2 * ((i / n_in) * nb + (i % n_in) / 32)];
                    assert!((a - b).abs() <= 0.5001 * d, "{kind} t {t}: x[{i}] {a} rounded to {b} (step {d})");
                }
                let dxr = be.upload_bytes(xr.as_ptr() as *const u8, xr.len() * 4).unwrap();
                let exact = |wa: Wg| -> Vec<f32> {
                    let p = GemmP {
                        x: dxr,
                        y: dy,
                        n_in: ni,
                        n_out: no,
                        rows: tt,
                        xs: ni,
                        ys: no,
                        ..GemmP::default()
                    };
                    assert!(be.gemm_gg_p(k, wa, p));
                    sync();
                    let mut y = vec![0f32; t * n_out];
                    assert!(be.dtoh(&mut y, dy));
                    y
                };
                let (eg, eu) = (exact(w), exact(w2));
                let scale = eg.iter().chain(&eu).fold(0f32, |m, v| m.max(v.abs()));
                for tile in 0..GEMMQ_TILES.len() {
                    let (_, bm, bn, ..) = GEMMQ_TILES[tile];
                    let what = format!("{kind} {n_out} x {n_in} over {t} rows on {bm} x {bn} tiles");
                    let (yg, yu) = (run(tile, w, None, 0), run(tile, w2, None, 0));
                    for (which, e, y) in [("gate", &eg, &yg), ("up", &eu, &yu)] {
                        let worst = e.iter().zip(y).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
                        assert!(worst <= 2e-5 * scale, "{what} ({which}): {worst:e} of {scale:e}");
                    }
                    // mode 1 adds.
                    let ya = run(tile, w, None, 1);
                    let worst = ya
                        .iter()
                        .zip(yg.iter().zip(&yu))
                        .fold(0f32, |m, (a, (g, u))| m.max((a - (g + u)).abs()));
                    assert!(worst <= 2e-5 * scale, "{what} (add): {worst:e} of {scale:e}");
                    for gelu in 0..2u32 {
                        let yp = run(tile, w, Some(w2), gelu);
                        let (mut worst, mut ps) = (0f32, 0f32);
                        for ((&g, &u), &o) in yg.iter().zip(&yu).zip(&yp) {
                            let act = if gelu == 1 {
                                0.5 * g * (1.0 + (0.797_884_6 * (g + 0.044715 * g * g * g)).tanh())
                            } else {
                                g / (1.0 + (-g).exp())
                            };
                            worst = worst.max((act * u - o).abs());
                            ps = ps.max(o.abs());
                        }
                        assert!(worst <= 2e-5 * ps, "{what} (pair, gelu {gelu}): {worst:e} of {ps:e}");
                        if rounds(tile) {
                            // The same outputs, and their rounding: `dq8_t`'s bytes and scales.
                            let yq = run_q(tile, w, Some(w2), gelu, true);
                            assert!(yq.iter().zip(&yp).all(|(a, b)| a.to_bits() == b.to_bits()), "{what}: outputs");
                            let mut a = [
                                &dy as *const _ as *mut c_void,
                                &no as *const _ as *mut c_void,
                                &no as *const _ as *mut c_void,
                                &rq as *const _ as *mut c_void,
                                &rd as *const _ as *mut c_void,
                                &stw as *const _ as *mut c_void,
                            ];
                            assert!(be.launch(k.dq8_t, ((no / 32).div_ceil(8), tt), 256, &mut a));
                            sync();
                            let get = |d: u64, n: usize| {
                                let mut v = vec![0f32; n];
                                assert!(be.dtoh(&mut v, d));
                                v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>()
                            };
                            assert_eq!(
                                get(oq, t * n_out / 4),
                                get(rq, t * n_out / 4),
                                "{what} (pair, gelu {gelu}): rounded bytes"
                            );
                            assert_eq!(
                                get(od, t * n_out / 16),
                                get(rd, t * n_out / 16),
                                "{what} (pair, gelu {gelu}): rounded scales"
                            );
                        }
                    }
                }
                for b in [oq, od, rq, rd] {
                    unsafe { be.cu.cuMemFree_v2(b) };
                }
                // In three planes (`dq8_p`, a GEMM per plane, the first storing and the others
                // adding: the plans of a graph with `act_planes`): the product with x itself,
                // against the definition in f64.
                {
                    let np = 3u32;
                    let (mut xq3, mut xd3) = (0u64, 0u64);
                    assert_eq!(unsafe { be.cu.cuMemAlloc_v2(&mut xq3, np as usize * t * n_in) }, 0);
                    assert_eq!(unsafe { be.cu.cuMemAlloc_v2(&mut xd3, np as usize * t * nb * 8) }, 0);
                    let (qs, ds) = ((t * n_in) as u64, (t * nb) as u64);
                    let mut a = [
                        &dx as *const _ as *mut c_void,
                        &ni as *const _ as *mut c_void,
                        &ni as *const _ as *mut c_void,
                        &xq3 as *const _ as *mut c_void,
                        &xd3 as *const _ as *mut c_void,
                        &stw as *const _ as *mut c_void,
                        &np as *const _ as *mut c_void,
                        &qs as *const _ as *mut c_void,
                        &ds as *const _ as *mut c_void,
                    ];
                    assert!(be.launch(k.dq8_p, ((ni / 32).div_ceil(8), tt), 256, &mut a));
                    let mut wf = vec![0f32; n_out * n_in];
                    m.dequantize_rows(0, n_out, &mut wf);
                    let def: Vec<f64> = (0..t * n_out)
                        .map(|i| {
                            let (r, o) = (i / n_out, i % n_out);
                            (0..n_in).map(|c| x[r * n_in + c] as f64 * wf[o * n_in + c] as f64).sum()
                        })
                        .collect();
                    let scale = def.iter().fold(0f64, |m, v| m.max(v.abs()));
                    for tile in 0..GEMMQ_TILES.len() {
                        let (f, g, threads, shm) = gemmq_launch_on(&k, false, tile, no, tt, ni).unwrap();
                        for pl in 0..np {
                            let pq = GemmQ {
                                xq: xq3 + pl as u64 * qs,
                                xd: xd3 + 8 * pl as u64 * ds,
                                y: dy,
                                st: stw + 4,
                                flag: stw,
                                n_in: ni,
                                n_out: no,
                                rows: tt,
                                ys: no,
                                mode: (pl > 0) as u32,
                                seq: gemmq_seq(),
                                ..Default::default()
                            };
                            let mut a = [
                                &w as *const _ as *mut c_void,
                                &pq as *const _ as *mut c_void,
                                &fix as *const _ as *mut c_void,
                            ];
                            assert!(be.launch_shm(f, (g, 1, 1), threads, shm, &mut a));
                        }
                        sync();
                        let mut y = vec![0f32; t * n_out];
                        assert!(be.dtoh(&mut y, dy));
                        let worst = def.iter().zip(&y).fold(0f64, |m, (a, &b)| m.max((a - b as f64).abs()));
                        assert!(
                            worst <= 2e-6 * scale,
                            "{kind} {n_out} x {n_in} over {t} rows, three planes, tile {tile}: {worst:e} of {scale:e}"
                        );
                    }
                    unsafe {
                        be.cu.cuMemFree_v2(xq3);
                        be.cu.cuMemFree_v2(xd3);
                    }
                }
                let mut flag = [0f32; 1];
                assert!(be.dtoh(&mut flag, stw));
                assert_eq!(
                    flag[0].to_bits(),
                    0,
                    "{kind} {n_out} x {n_in} over {t} rows: a block gave up waiting"
                );
                be.free_weight(&cw);
                be.free_weight(&cw2);
                unsafe {
                    for b in [dx, dy, xq, xd, dxr] {
                        be.cu.cuMemFree_v2(b);
                    }
                }
            }
        }
        unsafe {
            be.cu.cuMemFree_v2(fix);
            be.cu.cuMemFree_v2(stw);
        }
        // A value that is not finite sets the flag.
        let x = [1.0f32, f32::INFINITY].repeat(16);
        let dx = be.upload_bytes(x.as_ptr() as *const u8, 128).unwrap();
        let out = be.upload_bytes([0u8; 64].as_ptr(), 64).unwrap();
        let (n, k) = (32u32, be.gg_kernels(GgmlType::Q4_K).unwrap());
        let (xq, xd, flag) = (out, out + 32, out + 48);
        let mut a = [
            &dx as *const _ as *mut c_void,
            &n as *const _ as *mut c_void,
            &n as *const _ as *mut c_void,
            &xq as *const _ as *mut c_void,
            &xd as *const _ as *mut c_void,
            &flag as *const _ as *mut c_void,
        ];
        assert!(be.launch(k.dq8_t, (1, 1), 256, &mut a));
        sync();
        let mut f = [0f32; 1];
        assert!(be.dtoh(&mut f, flag));
        assert_eq!(f[0].to_bits(), 1);
        unsafe {
            be.cu.cuMemFree_v2(dx);
            be.cu.cuMemFree_v2(out);
        }
    }

    /// Feed the Stream-K tail pass synthetic partials. Mark every unused
    /// slot with NaN so reading a whole tile or an empty block fails too.
    #[test]
    fn stream_k_fixes_partial_tiles_in_block_order() {
        let Some(be) = backend() else { return };
        assert!(be.bind());
        let k = be.gg_kernels(crate::ggml::GgmlType::BF16).unwrap();
        let mut seed = 99;
        // Include aligned and unaligned rows, partial tiles on both axes,
        // more blocks than steps, and blocks owning several whole tiles.
        for (bm, bn, rows, no, nb, blocks, stride, pad) in [
            (128u32, 128u32, 70u32, 101u32, 7u32, 40u32, 101u32, 0usize),
            (128, 128, 253, 133, 5, 17, 140, 1),
            (256, 128, 288, 260, 32, 48, 260, 0),
            (256, 128, 251, 249, 19, 21, 259, 2),
            (512, 64, 535, 195, 9, 3, 200, 0),
            (512, 64, 201, 397, 16, 7, 400, 0),
        ] {
            let mt = rows.div_ceil(bm);
            let steps = mt * no.div_ceil(bn) * nb;
            let mut fix = vec![f32::NAN; (blocks * bm * bn) as usize];
            let mut got = vec![0.037f32; pad + (rows * stride) as usize + 4];
            let mut tail = vec![0.0f32; got.len()];
            for h in 0..blocks {
                let lo = steps * h / blocks;
                let hi = steps * (h + 1) / blocks;
                if lo == hi || lo.is_multiple_of(nb) {
                    continue;
                }
                let tile = lo / nb;
                let (m, n) = (tile % mt * bm, tile / mt * bn);
                for i in 0..bm.min(rows - m) {
                    for j in 0..bn.min(no - n) {
                        let a = rnd(&mut seed) * if h % 2 == 0 { 1e4 } else { 0.001 };
                        fix[((h * bm + i) * bn + j) as usize] = a;
                        tail[pad + ((m + i) * stride + n + j) as usize] += a;
                    }
                }
            }
            let y = be.upload_bytes(got.as_ptr().cast(), got.len() * 4).unwrap();
            let f = be.upload_bytes(fix.as_ptr().cast(), fix.len() * 4).unwrap();
            let p = GemmH {
                y: y + 4 * pad as u64,
                n_in: 32 * nb,
                n_out: no,
                rows,
                ys: stride,
                ..GemmH::default()
            };
            let mut args = [
                &p as *const _ as *mut c_void,
                &f as *const _ as *mut c_void,
                &bm as *const _ as *mut c_void,
                &bn as *const _ as *mut c_void,
            ];
            assert!(be.launch(k.gemmhk_fix, (blocks, bm * bn / 1024), 256, &mut args));
            assert!(be.dtoh(&mut got, y));
            mem_free(&be.cu, f);
            mem_free(&be.cu, y);
            assert!(
                got.iter().zip(tail).all(|(&g, a)| g.to_bits() == (0.037 + a).to_bits()),
                "{rows} × {no}"
            );
        }
    }

    /// The ggml kernels (`inkling_cuda.cu` compiled per format): the matvec and the GEMM of every
    /// format with device kernels against the dequantized rows' products in f64.
    #[test]
    fn ggml_matvec_and_gemm_match_definition() {
        use crate::ggml::{GgmlType, GgufMatrix, random_blocks};
        use GgmlType::*;
        let Some(be) = backend() else { return };
        assert!(be.bind());
        // 100 rows: a partial block of 8 warps and a partial 64-row tile; 70 tokens: a partial
        // token tile.
        let (n_out, n_in, t) = (100usize, 1024usize, 70usize);
        let xs = 1088usize;
        let mut seed = 77;
        let x: Vec<f32> = (0..t * xs).map(|_| rnd(&mut seed) * 2.0).collect();
        let y0: Vec<f32> = (0..t * n_out).map(|_| rnd(&mut seed)).collect();
        let dx = be.upload_bytes(x.as_ptr() as *const u8, x.len() * 4).unwrap();
        let mut dy = 0u64;
        assert_eq!(unsafe { be.cu.cuMemAlloc_v2(&mut dy, t * n_out * 4) }, 0);
        for kind in [
            F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS,
            IQ3_S, IQ4_NL, IQ4_XS, MXFP4, NVFP4,
        ] {
            let bytes = random_blocks(kind, n_out * n_in / kind.block_size(), &mut seed);
            let m = GgufMatrix::from_bytes(kind, &bytes, n_out, n_in).unwrap();
            let mut dense = vec![0f32; n_out * n_in];
            m.dequantize_rows(0, n_out, &mut dense);
            let cw = be
                .upload_weight(&WeightRef::Gguf(&m))
                .unwrap_or_else(|| panic!("{kind}: no device weight"));
            let (k, w) = Wg::of(&cw).unwrap();
            // A second matrix of the format: the up half of a gate / up pair.
            let bytes2 = random_blocks(kind, n_out * n_in / kind.block_size(), &mut seed);
            let m2 = GgufMatrix::from_bytes(kind, &bytes2, n_out, n_in).unwrap();
            let mut dense2 = vec![0f32; n_out * n_in];
            m2.dequantize_rows(0, n_out, &mut dense2);
            let cw2 = be.upload_weight(&WeightRef::Gguf(&m2)).unwrap();
            // The two with a factor on their sums (`W::f`), for the sweeps' comparison: a
            // product and a sum the compiler may fuse in one kernel and not in the other.
            let scaled_m = [(&bytes, 0.37f32), (&bytes2, 1.9)].map(|(b, f)| {
                let mut m = GgufMatrix::from_bytes(kind, b, n_out, n_in).unwrap();
                m.set_factor(f).is_ok().then_some(m)
            });
            let scaled_cw = scaled_m
                .each_ref()
                .map(|m| m.as_ref().and_then(|m| be.upload_weight(&WeightRef::Gguf(m))));
            for mode in 0u32..2 {
                let mut r = vec![0f32; t * n_out];
                let mut mag = vec![0f64; t * n_out];
                for j in 0..t {
                    let xr = &x[j * xs..j * xs + n_in];
                    for o in 0..n_out {
                        let row = &dense[o * n_in..(o + 1) * n_in];
                        let dot: f64 = row.iter().zip(xr).map(|(&a, &b)| a as f64 * b as f64).sum();
                        mag[j * n_out + o] = row.iter().zip(xr).map(|(&a, &b)| (a as f64 * b as f64).abs()).sum();
                        r[j * n_out + o] = (dot + if mode == 1 { y0[j * n_out + o] as f64 } else { 0.0 }) as f32;
                    }
                }
                let check = |what: &str, tol: f64| {
                    let mut y = vec![0f32; t * n_out];
                    assert_eq!(unsafe { be.cu.cuMemcpyDtoH_v2(y.as_mut_ptr() as *mut c_void, dy, y.len() * 4) }, 0);
                    let worst = y
                        .iter()
                        .zip(&r)
                        .zip(&mag)
                        .map(|((&a, &b), &m)| (a as f64 - b as f64).abs() / (m + 1e-3))
                        .fold(0f64, f64::max);
                    assert!(worst < tol, "{kind} {what} mode {mode}: {worst:.2e} of the summed magnitudes");
                };
                // The matvec: a grid row per token.
                assert!(be.htod(dy, &y0));
                let (ni, no, xsu, ysu) = (n_in as u32, n_out as u32, xs as u32, n_out as u32);
                let mut args = [
                    &w as *const _ as *mut c_void,
                    &dx as *const _ as *mut c_void,
                    &dy as *const _ as *mut c_void,
                    &ni as *const _ as *mut c_void,
                    &no as *const _ as *mut c_void,
                    &xsu as *const _ as *mut c_void,
                    &ysu as *const _ as *mut c_void,
                    &mode as *const _ as *mut c_void,
                ];
                assert!(be.launch(k.mv, (no.div_ceil(k.mv_block), t as u32), k.mv_threads, &mut args));
                check("matvec", 2e-6);
                // One sweep of the weights for the tokens (`mvft` / `mvpft`, up to `MVQT` a
                // launch): each token's bits are its own grid row's (`mv` / `mvp`), with this
                // device's rows per warp and with the others.
                let (_, wg2s) = Wg::of(&cw2).unwrap();
                let mut sets = vec![(w, wg2s, "")];
                if let [Some(a), Some(b)] = &scaled_cw {
                    sets.push((Wg::of(a).unwrap().1, Wg::of(b).unwrap().1, ", scaled"));
                }
                let sweeps_same = |kk: &GgKernels, what: &str| {
                    for &(w, wg2s, scaled) in &sets {
                        let run = |pair: bool, sweep: bool| -> Vec<u32> {
                            assert!(be.htod(dy, &y0));
                            let (f, block) = match (pair, sweep) {
                                (false, false) => (kk.mv, kk.mv_block),
                                (false, true) => (kk.mvft, kk.mv_block),
                                (true, false) => (kk.mvp, kk.mvp_block),
                                (true, true) => (kk.mvpft, kk.mvp_block),
                            };
                            for j0 in (0..t).step_by(if sweep { MVQT as usize } else { t }) {
                                let nt = (t - j0).min(MVQT as usize) as u32;
                                let (dx, dy) = (dx + (j0 * xs * 4) as u64, dy + (j0 * n_out * 4) as u64);
                                let mut a = vec![&w as *const _ as *mut c_void];
                                if pair {
                                    a.push(&wg2s as *const _ as *mut c_void);
                                }
                                a.extend([
                                    &dx as *const _ as *mut c_void,
                                    &dy as *const _ as *mut c_void,
                                    &ni as *const _ as *mut c_void,
                                    &no as *const _ as *mut c_void,
                                    &xsu as *const _ as *mut c_void,
                                    &ysu as *const _ as *mut c_void,
                                    &mode as *const _ as *mut c_void,
                                ]);
                                if sweep {
                                    a.push(&nt as *const _ as *mut c_void);
                                }
                                let grid = (no.div_ceil(block), if sweep { 1 } else { t as u32 });
                                assert!(be.launch(f, grid, kk.mv_threads, &mut a));
                            }
                            let mut y = vec![0f32; t * n_out];
                            assert!(be.dtoh(&mut y, dy));
                            y.iter().map(|v| v.to_bits()).collect()
                        };
                        for pair in [false, true] {
                            if (if pair { kk.mvpft } else { kk.mvft }).is_null() {
                                continue;
                            }
                            let (a, b) = (run(pair, false), run(pair, true));
                            let n = a.iter().zip(&b).filter(|(a, b)| a != b).count();
                            assert!(
                                n == 0,
                                "{kind} {what}{scaled} mode {mode}, pair {pair}: {n} of {} values of the sweep differ from the grid rows'",
                                a.len()
                            );
                        }
                    }
                };
                sweeps_same(&k, "sweep");
                // The int8 matvec (`mvq`): x rounded by `dq8_x` (the CPU's `quantize_act` bytes and
                // scales), then against the definition over those values; and its gate / up pair.
                if !k.mvq.is_null() {
                    let nb = n_in / 32;
                    let (mut xq, mut xd) = (0u64, 0u64);
                    assert_eq!(unsafe { be.cu.cuMemAlloc_v2(&mut xq, t * n_in) }, 0);
                    assert_eq!(unsafe { be.cu.cuMemAlloc_v2(&mut xd, t * nb * 8) }, 0);
                    let mut a = [
                        &dx as *const _ as *mut c_void,
                        &ni as *const _ as *mut c_void,
                        &xsu as *const _ as *mut c_void,
                        &xq as *const _ as *mut c_void,
                        &xd as *const _ as *mut c_void,
                    ];
                    assert!(be.launch(k.dq8_x, (ni / 32, t as u32), 256, &mut a));
                    let rows: Vec<f32> = (0..t).flat_map(|j| x[j * xs..j * xs + n_in].iter().copied()).collect();
                    let qa = crate::quant::quantize_act(&rows, t, n_in);
                    let mut gq = vec![0i8; t * n_in];
                    let mut gd = vec![0f32; 2 * t * nb];
                    assert_eq!(unsafe { be.cu.cuMemcpyDtoH_v2(gq.as_mut_ptr() as *mut c_void, xq, gq.len()) }, 0);
                    assert!(be.dtoh(&mut gd, xd));
                    assert_eq!(gq, qa.q, "{kind}: dq8_x's bytes");
                    for i in 0..t * nb {
                        assert_eq!(gd[2 * i].to_bits(), qa.scales[i].to_bits(), "{kind}: dq8_x's scale {i}");
                        assert_eq!(gd[2 * i + 1], qa.scales[i] * qa.sums[i] as f32, "{kind}: dq8_x's sum {i}");
                    }
                    let xr: Vec<f64> = (0..t * n_in).map(|i| qa.q[i] as f64 * qa.scales[i / 32] as f64).collect();
                    let dot = |d: &[f32], j: usize, o: usize| -> f64 {
                        d[o * n_in..(o + 1) * n_in]
                            .iter()
                            .zip(&xr[j * n_in..(j + 1) * n_in])
                            .map(|(&a, &b)| a as f64 * b)
                            .sum()
                    };
                    let rws = k.mv_threads / 32;
                    assert!(be.htod(dy, &y0));
                    let mut a = [
                        &w as *const _ as *mut c_void,
                        &xq as *const _ as *mut c_void,
                        &xd as *const _ as *mut c_void,
                        &dy as *const _ as *mut c_void,
                        &ni as *const _ as *mut c_void,
                        &no as *const _ as *mut c_void,
                        &ysu as *const _ as *mut c_void,
                        &mode as *const _ as *mut c_void,
                    ];
                    assert!(be.launch(k.mvq, (no.div_ceil(rws), t as u32), k.mv_threads, &mut a));
                    let mut y = vec![0f32; t * n_out];
                    assert!(be.dtoh(&mut y, dy));
                    let worst = (0..t * n_out)
                        .map(|i| {
                            let (j, o) = (i / n_out, i % n_out);
                            let r = dot(&dense, j, o) + if mode == 1 { y0[i] as f64 } else { 0.0 };
                            (y[i] as f64 - r).abs() / (mag[i] + 1e-3)
                        })
                        .fold(0f64, f64::max);
                    assert!(worst < 2e-6, "{kind} int8 matvec mode {mode}: {worst:.2e}");
                    let (_, wg2) = Wg::of(&cw2).unwrap();
                    // One sweep of the weights for the tokens (`mvqt`, up to `MVQT` a launch): each
                    // token's bits are its own grid row's.
                    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                    if !k.mvqt.is_null() {
                        assert!(be.htod(dy, &y0));
                        for j0 in (0..t).step_by(MVQT as usize) {
                            let nt = (t - j0).min(MVQT as usize) as u32;
                            let (xq, xd, dy) = (
                                xq + (j0 * n_in) as u64,
                                xd + (j0 * nb * 8) as u64,
                                dy + (j0 * ysu as usize * 4) as u64,
                            );
                            let mut a = [
                                &w as *const _ as *mut c_void,
                                &xq as *const _ as *mut c_void,
                                &xd as *const _ as *mut c_void,
                                &dy as *const _ as *mut c_void,
                                &ni as *const _ as *mut c_void,
                                &no as *const _ as *mut c_void,
                                &ysu as *const _ as *mut c_void,
                                &mode as *const _ as *mut c_void,
                                &nt as *const _ as *mut c_void,
                            ];
                            assert!(be.launch(k.mvqt, (no.div_ceil(rws * k.mvqt_rows), 1), k.mv_threads, &mut a));
                        }
                        let mut yt = vec![0f32; t * n_out];
                        assert!(be.dtoh(&mut yt, dy));
                        let n = yt.iter().zip(&y).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                        let worst = yt
                            .iter()
                            .zip(&y)
                            .map(|(a, b)| (a - b).abs() / b.abs().max(1e-3))
                            .fold(0f32, f32::max);
                        assert!(
                            n == 0,
                            "{kind} mvqt mode {mode}: {n} of {} values differ from mvq's, by up to {worst:e}",
                            y.len()
                        );
                    }
                    // Three at once (`mvq3`: W, W2, W into three outputs): each the same bits as
                    // its own launch (W's), W2's within the same bound of its definition.
                    if mode == 0 && !k.mvq3.is_null() {
                        let (mut d1, mut d2) = (0u64, 0u64);
                        assert_eq!(unsafe { be.cu.cuMemAlloc_v2(&mut d1, t * n_out * 4) }, 0);
                        assert_eq!(unsafe { be.cu.cuMemAlloc_v2(&mut d2, t * n_out * 4) }, 0);
                        let (mut d0, blocks) = (0u64, 3 * no.div_ceil(rws));
                        assert_eq!(unsafe { be.cu.cuMemAlloc_v2(&mut d0, t * n_out * 4) }, 0);
                        let mut a = [
                            &w as *const _ as *mut c_void,
                            &wg2 as *const _ as *mut c_void,
                            &w as *const _ as *mut c_void,
                            &xq as *const _ as *mut c_void,
                            &xd as *const _ as *mut c_void,
                            &d0 as *const _ as *mut c_void,
                            &d1 as *const _ as *mut c_void,
                            &d2 as *const _ as *mut c_void,
                            &ni as *const _ as *mut c_void,
                            &no as *const _ as *mut c_void,
                            &no as *const _ as *mut c_void,
                            &no as *const _ as *mut c_void,
                            &ysu as *const _ as *mut c_void,
                            &ysu as *const _ as *mut c_void,
                            &ysu as *const _ as *mut c_void,
                        ];
                        assert!(be.launch(k.mvq3, (blocks, t as u32), k.mv_threads, &mut a));
                        let (mut y0b, mut y1b, mut y2b) = (vec![0f32; t * n_out], vec![0f32; t * n_out], vec![0f32; t * n_out]);
                        assert!(be.dtoh(&mut y0b, d0) && be.dtoh(&mut y1b, d1) && be.dtoh(&mut y2b, d2));
                        assert_eq!(bits(&y0b), bits(&y), "{kind}: mvq3's first output");
                        assert_eq!(bits(&y2b), bits(&y), "{kind}: mvq3's third output");
                        if !k.mvq3t.is_null() {
                            let (mut e0, mut e1, mut e2) = (0u64, 0u64, 0u64);
                            for e in [&mut e0, &mut e1, &mut e2] {
                                assert_eq!(unsafe { be.cu.cuMemAlloc_v2(e, t * n_out * 4) }, 0);
                            }
                            for j0 in (0..t).step_by(MVQT as usize) {
                                let nt = (t - j0).min(MVQT as usize) as u32;
                                let yo = (j0 * ysu as usize * 4) as u64;
                                let (xq, xd, e0, e1, e2) = (xq + (j0 * n_in) as u64, xd + (j0 * nb * 8) as u64, e0 + yo, e1 + yo, e2 + yo);
                                let mut a = [
                                    &w as *const _ as *mut c_void,
                                    &wg2 as *const _ as *mut c_void,
                                    &w as *const _ as *mut c_void,
                                    &xq as *const _ as *mut c_void,
                                    &xd as *const _ as *mut c_void,
                                    &e0 as *const _ as *mut c_void,
                                    &e1 as *const _ as *mut c_void,
                                    &e2 as *const _ as *mut c_void,
                                    &ni as *const _ as *mut c_void,
                                    &no as *const _ as *mut c_void,
                                    &no as *const _ as *mut c_void,
                                    &no as *const _ as *mut c_void,
                                    &ysu as *const _ as *mut c_void,
                                    &ysu as *const _ as *mut c_void,
                                    &ysu as *const _ as *mut c_void,
                                    &nt as *const _ as *mut c_void,
                                ];
                                assert!(be.launch(k.mvq3t, (3 * no.div_ceil(rws * k.mvqt_rows), 1), k.mv_threads, &mut a));
                            }
                            let (mut z0, mut z1, mut z2) = (vec![0f32; t * n_out], vec![0f32; t * n_out], vec![0f32; t * n_out]);
                            assert!(be.dtoh(&mut z0, e0) && be.dtoh(&mut z1, e1) && be.dtoh(&mut z2, e2));
                            assert_eq!(bits(&z0), bits(&y0b), "{kind}: mvq3t's first output");
                            assert_eq!(bits(&z1), bits(&y1b), "{kind}: mvq3t's second output");
                            assert_eq!(bits(&z2), bits(&y2b), "{kind}: mvq3t's third output");
                            for p in [e0, e1, e2] {
                                unsafe { be.cu.cuMemFree_v2(p) };
                            }
                        }
                        let worst = (0..t * n_out)
                            .map(|i| {
                                let (j, o) = (i / n_out, i % n_out);
                                let m2: f64 = dense2[o * n_in..(o + 1) * n_in]
                                    .iter()
                                    .zip(&xr[j * n_in..(j + 1) * n_in])
                                    .map(|(&a, &b)| (a as f64 * b).abs())
                                    .sum();
                                (y1b[i] as f64 - dot(&dense2, j, o)).abs() / (m2 + 1e-3)
                            })
                            .fold(0f64, f64::max);
                        assert!(worst < 2e-6, "{kind} mvq3's second output: {worst:.2e}");
                        for p in [d0, d1, d2] {
                            unsafe { be.cu.cuMemFree_v2(p) };
                        }
                    }
                    // The pair: act(W x) (W2 x), mode 0 SiLU, 1 GELU.
                    let mut a = [
                        &w as *const _ as *mut c_void,
                        &wg2 as *const _ as *mut c_void,
                        &xq as *const _ as *mut c_void,
                        &xd as *const _ as *mut c_void,
                        &dy as *const _ as *mut c_void,
                        &ni as *const _ as *mut c_void,
                        &no as *const _ as *mut c_void,
                        &ysu as *const _ as *mut c_void,
                        &mode as *const _ as *mut c_void,
                    ];
                    assert!(be.launch(k.mvqp, (no.div_ceil(rws), t as u32), k.mv_threads, &mut a));
                    assert!(be.dtoh(&mut y, dy));
                    // The pair that also rounds its output (`mvqpq`, 32 rows a block:
                    // the first 96 rows): its outputs the pair's bits, and the rounding
                    // `quantize_act`'s (which `dq8_x` matches) of them.
                    for (f, threads) in [(k.mvqpq, 256u32)] {
                        if f.is_null() {
                            continue;
                        }
                        let n32 = n_out / 32 * 32;
                        let (mut dy2, mut oq, mut od) = (0u64, 0u64, 0u64);
                        assert_eq!(unsafe { be.cu.cuMemAlloc_v2(&mut dy2, t * n_out * 4) }, 0);
                        assert_eq!(unsafe { be.cu.cuMemAlloc_v2(&mut oq, t * n32) }, 0);
                        assert_eq!(unsafe { be.cu.cuMemAlloc_v2(&mut od, t * n32 / 32 * 8) }, 0);
                        assert!(be.htod(dy2, &y0));
                        let no32 = n32 as u32;
                        let mut a = [
                            &w as *const _ as *mut c_void,
                            &wg2 as *const _ as *mut c_void,
                            &xq as *const _ as *mut c_void,
                            &xd as *const _ as *mut c_void,
                            &dy2 as *const _ as *mut c_void,
                            &ni as *const _ as *mut c_void,
                            &no32 as *const _ as *mut c_void,
                            &ysu as *const _ as *mut c_void,
                            &mode as *const _ as *mut c_void,
                            &oq as *const _ as *mut c_void,
                            &od as *const _ as *mut c_void,
                        ];
                        assert!(be.launch(f, (no32 / 32, t as u32), threads, &mut a));
                        let mut y2 = vec![0f32; t * n_out];
                        assert!(be.dtoh(&mut y2, dy2));
                        let rows: Vec<f32> = (0..t).flat_map(|j| y[j * n_out..j * n_out + n32].iter().copied()).collect();
                        let got: Vec<f32> = (0..t).flat_map(|j| y2[j * n_out..j * n_out + n32].iter().copied()).collect();
                        assert_eq!(bits(&got), bits(&rows), "{kind}: mvqpq ({threads} threads) outputs (mode {mode})");
                        let qa = crate::quant::quantize_act(&rows, t, n32);
                        let mut gq = vec![0i8; t * n32];
                        let mut gd = vec![0f32; 2 * t * n32 / 32];
                        assert_eq!(unsafe { be.cu.cuMemcpyDtoH_v2(gq.as_mut_ptr() as *mut c_void, oq, gq.len()) }, 0);
                        assert!(be.dtoh(&mut gd, od));
                        assert_eq!(gq, qa.q, "{kind}: mvqpq ({threads} threads) rounded bytes (mode {mode})");
                        for i in 0..t * n32 / 32 {
                            assert_eq!(gd[2 * i].to_bits(), qa.scales[i].to_bits(), "{kind}: mvqpq scale {i}");
                            assert_eq!(gd[2 * i + 1], qa.scales[i] * qa.sums[i] as f32, "{kind}: mvqpq sum {i}");
                        }
                        for p in [dy2, oq, od] {
                            unsafe { be.cu.cuMemFree_v2(p) };
                        }
                    }
                    if !k.mvqpt.is_null() {
                        assert!(be.htod(dy, &y0));
                        for j0 in (0..t).step_by(MVQT as usize) {
                            let nt = (t - j0).min(MVQT as usize) as u32;
                            let (xq, xd, dy) = (
                                xq + (j0 * n_in) as u64,
                                xd + (j0 * nb * 8) as u64,
                                dy + (j0 * ysu as usize * 4) as u64,
                            );
                            let mut a = [
                                &w as *const _ as *mut c_void,
                                &wg2 as *const _ as *mut c_void,
                                &xq as *const _ as *mut c_void,
                                &xd as *const _ as *mut c_void,
                                &dy as *const _ as *mut c_void,
                                &ni as *const _ as *mut c_void,
                                &no as *const _ as *mut c_void,
                                &ysu as *const _ as *mut c_void,
                                &mode as *const _ as *mut c_void,
                                &nt as *const _ as *mut c_void,
                            ];
                            assert!(be.launch(k.mvqpt, (no.div_ceil(rws * k.mvqt_rows), 1), k.mv_threads, &mut a));
                        }
                        let mut yt = vec![0f32; t * n_out];
                        assert!(be.dtoh(&mut yt, dy));
                        assert_eq!(bits(&yt), bits(&y), "{kind}: mvqpt's outputs (mode {mode})");
                    }
                    let mut worst = 0f64;
                    for j in 0..t {
                        for o in 0..n_out {
                            let (g, u) = (dot(&dense, j, o), dot(&dense2, j, o));
                            let act = if mode == 1 {
                                0.5 * g * (1.0 + (0.7978845608 * (g + 0.044715 * g * g * g)).tanh())
                            } else {
                                g / (1.0 + (-g).exp())
                            };
                            let (mg, mu): (f64, f64) = (
                                dense[o * n_in..(o + 1) * n_in]
                                    .iter()
                                    .zip(&xr[j * n_in..])
                                    .map(|(&a, &b)| (a as f64 * b).abs())
                                    .sum(),
                                dense2[o * n_in..(o + 1) * n_in]
                                    .iter()
                                    .zip(&xr[j * n_in..])
                                    .map(|(&a, &b)| (a as f64 * b).abs())
                                    .sum(),
                            );
                            let e = (y[j * n_out + o] as f64 - act * u).abs() / (mg * mu + 1e-3);
                            worst = worst.max(e);
                        }
                    }
                    assert!(worst < 2e-6, "{kind} int8 gate / up pair (mode {mode}): {worst:.2e}");
                    unsafe {
                        be.cu.cuMemFree_v2(xq);
                        be.cu.cuMemFree_v2(xd);
                    }
                }
                // The matvec with a lane per block of 32 (`MV_ROWS`: 1, and 3 rows per warp, a
                // partial last warp), and the one with a warp per row, whatever this device takes.
                for rows in [0u32, 1, 3] {
                    if mode == 1 && rows == 3 {
                        continue;
                    }
                    let kr = be
                        .gg_compile(kind, rows)
                        .unwrap_or_else(|| panic!("{kind}: no kernels with {rows} rows per warp"));
                    assert!(be.htod(dy, &y0));
                    assert!(be.launch(kr.mv, (no.div_ceil(kr.mv_block), t as u32), kr.mv_threads, &mut args));
                    check(&format!("matvec, {rows} rows per warp"), 2e-6);
                    sweeps_same(&kr, &format!("sweep, {rows} rows per warp"));
                }
                // The gate / up pair (`mvp`) with this matrix as the gate and `m2` as the up:
                // act(g) * u, SiLU (mode 0) or GELU (mode 1), against the f64 definition, to
                // 2e-6 of the product of the two dots' summed magnitudes.
                {
                    let gelu = mode;
                    let (w2, d2) = (&cw2, &dense2);
                    let (_, wg2) = Wg::of(w2).unwrap();
                    let mut args = [
                        &w as *const _ as *mut c_void,
                        &wg2 as *const _ as *mut c_void,
                        &dx as *const _ as *mut c_void,
                        &dy as *const _ as *mut c_void,
                        &ni as *const _ as *mut c_void,
                        &no as *const _ as *mut c_void,
                        &xsu as *const _ as *mut c_void,
                        &ysu as *const _ as *mut c_void,
                        &gelu as *const _ as *mut c_void,
                    ];
                    assert!(be.launch(k.mvp, (no.div_ceil(k.mvp_block), t as u32), k.mv_threads, &mut args));
                    let mut y = vec![0f32; t * n_out];
                    assert_eq!(unsafe { be.cu.cuMemcpyDtoH_v2(y.as_mut_ptr() as *mut c_void, dy, y.len() * 4) }, 0);
                    let mut worst = 0f64;
                    for j in 0..t {
                        let xr = &x[j * xs..j * xs + n_in];
                        for o in 0..n_out {
                            let dots = |d: &[f32]| {
                                let row = &d[o * n_in..(o + 1) * n_in];
                                let v: f64 = row.iter().zip(xr).map(|(&a, &b)| a as f64 * b as f64).sum();
                                let m: f64 = row.iter().zip(xr).map(|(&a, &b)| (a as f64 * b as f64).abs()).sum();
                                (v, m)
                            };
                            let ((g, mg), (u, mu)) = (dots(&dense), dots(d2));
                            let act = if gelu == 1 {
                                0.5 * g * (1.0 + (0.7978845608 * (g + 0.044715 * g * g * g)).tanh())
                            } else {
                                g / (1.0 + (-g).exp())
                            };
                            let e = (y[j * n_out + o] as f64 - act * u).abs() / ((mg + 1e-3) * (mu + 1e-3));
                            worst = worst.max(e);
                        }
                    }
                    assert!(worst < 2e-6, "{kind} gate / up pair (gelu {gelu}): {worst:.2e}");
                }
                // The GEMM (rows of x `xs` apart).
                assert!(be.htod(dy, &y0));
                let p = GemmP {
                    x: dx,
                    y: dy,
                    n_in: ni,
                    n_out: no,
                    rows: t as u32,
                    xs: xsu,
                    ys: ysu,
                    mode,
                    ..GemmP::default()
                };
                let mut args = [&w as *const _ as *mut c_void, &p as *const _ as *mut c_void];
                assert!(be.launch(k.gemmi, (no.div_ceil(64), (t as u32).div_ceil(64)), 128, &mut args));
                check("gemm", 2e-6);
                // The fast GEMM (`gemmh`): f16 rows of x (`dhalf_t`'s), f16 weight values.
                {
                    let xh: Vec<u16> = (0..t)
                        .flat_map(|j| x[j * xs..j * xs + n_in].iter().map(|&v| half::f16::from_f32(v).to_bits()))
                        .collect();
                    let dxh = be.upload_bytes(xh.as_ptr() as *const u8, xh.len() * 2).unwrap();
                    assert!(be.htod(dy, &y0));
                    let p = GemmH {
                        xh: dxh,
                        y: dy,
                        n_in: ni,
                        n_out: no,
                        rows: t as u32,
                        xs: ni,
                        ys: ysu,
                        mode,
                    };
                    let mut args = [&w as *const _ as *mut c_void, &p as *const _ as *mut c_void];
                    // Every tile shape.
                    for (f, bm, bn) in [(k.gemmh, 128, 128), (k.gemmhm, 64, 128), (k.gemmhs, 64, 64)] {
                        assert!(be.htod(dy, &y0));
                        assert!(be.launch(f, (no.div_ceil(bn), (t as u32).div_ceil(bm)), 256, &mut args));
                        // Both operands rounded to f16: ~2^-11 of each product.
                        check(&format!("fast gemm {bm} x {bn}"), 2e-3);
                    }
                    // Stream-K, the tile split over blocks at a few points (and blocks with no
                    // steps).
                    for (f, threads, bm, bn, shm) in [
                        (k.gemmhk, 256, 128u32, 128u32, 0),
                        (k.gemmhk2, 256, 256, 128, GEMMHK2_SHMEM),
                        (k.gemmhk5, 256, 512, 64, GEMMHK5_SHMEM),
                    ] {
                        for g in [1u32, 3, 7, 40] {
                            let mut fix = 0u64;
                            assert_eq!(unsafe { be.cu.cuMemAlloc_v2(&mut fix, (g * bm * bn) as usize * 4) }, 0);
                            assert!(be.htod(dy, &y0));
                            let mut a2 = [args[0], args[1], &fix as *const _ as *mut c_void];
                            assert!(be.launch_shm(f, (g, 1, 1), threads, shm, &mut a2));
                            let mut a3 = [
                                args[1],
                                &fix as *const _ as *mut c_void,
                                &bm as *const _ as *mut c_void,
                                &bn as *const _ as *mut c_void,
                            ];
                            assert!(be.launch(k.gemmhk_fix, (g, bm * bn / 1024), 256, &mut a3));
                            check(&format!("stream-k gemm, {bm} x {bn} tiles over {g} blocks"), 2e-3);
                            unsafe { be.cu.cuMemFree_v2(fix) };
                        }
                    }
                    unsafe { be.cu.cuMemFree_v2(dxh) };
                }
            }
            be.free_weight(&cw);
            be.free_weight(&cw2);
        }
        // Activations the GEMM's f16 halves cannot hold are declined too.
        {
            let bytes = random_blocks(Q4_K, 64 * n_in / Q4_K.block_size(), &mut seed);
            let m = GgufMatrix::from_bytes(Q4_K, &bytes, 64, n_in).unwrap();
            let dev = be.upload(&WeightRef::Gguf(&m), 64, n_in).unwrap();
            let mut xb: Vec<f32> = (0..64 * n_in).map(|_| rnd(&mut seed)).collect();
            let mut y = vec![0f32; 64 * 64];
            let mut go = |xb: &[f32]| {
                let mut jobs = [Job {
                    w: WeightRef::Gguf(&m),
                    dev: &dev,
                    n_out: 64,
                    y: &mut y,
                }];
                be.matmul(xb, 64, n_in, &mut jobs)
            };
            assert!(go(&xb));
            xb[7 * n_in + 3] = -4.0e4;
            assert!(!go(&xb));
            xb[7 * n_in + 3] = f32::NAN;
            assert!(!go(&xb));
        }
        // Formats without kernels are declined (the CPU path keeps them).
        let bytes = random_blocks(TQ2_0, n_out * n_in / TQ2_0.block_size(), &mut seed);
        let m = GgufMatrix::from_bytes(TQ2_0, &bytes, n_out, n_in).unwrap();
        assert!(be.upload_weight(&WeightRef::Gguf(&m)).is_none());
    }

    /// The matvecs that read their rows through shared memory (`MV_STAGE`: a unified-memory
    /// device's, compiled here for any card) over Q8_0 rows that end inside a superblock of 256
    /// values: 2688 values (Nemotron-H's hidden size: 84 blocks of 32), 352 and 96. The float
    /// matvec against the dequantized rows' products in f64, its sweep of a step's tokens the
    /// same bits, and the int8 matvec against the definition over the rounded x. Until
    /// December 2026 a group's bytes were counted in whole superblocks and the last blocks of
    /// such a row were read from the group before's: every product of a Q8_0 matrix of
    /// Nemotron-H on a DGX Spark was another number (its image model's head, 1.4 of 78 off).
    #[test]
    fn staged_matvecs_take_rows_that_end_inside_a_superblock() {
        use crate::ggml::{GgmlType::Q8_0, GgufMatrix, random_blocks};
        let Some(be) = backend() else { return };
        assert!(be.bind());
        let (n_out, t) = (37usize, 3usize);
        let mut seed = 4242;
        for n_in in [2688usize, 352, 96, 1024] {
            let x: Vec<f32> = (0..t * n_in).map(|_| rnd(&mut seed) * 2.0).collect();
            let dx = be.upload_bytes(x.as_ptr() as *const u8, x.len() * 4).unwrap();
            let mut dy = 0u64;
            assert_eq!(unsafe { be.cu.cuMemAlloc_v2(&mut dy, t * n_out * 4) }, 0);
            let bytes = random_blocks(Q8_0, n_out * n_in / Q8_0.block_size(), &mut seed);
            let m = GgufMatrix::from_bytes(Q8_0, &bytes, n_out, n_in).unwrap();
            let mut dense = vec![0f32; n_out * n_in];
            m.dequantize_rows(0, n_out, &mut dense);
            let cw = be.upload_weight(&WeightRef::Gguf(&m)).unwrap();
            let (_, w) = Wg::of(&cw).unwrap();
            let (ni, no, xsu, ysu, mode) = (n_in as u32, n_out as u32, n_in as u32, n_out as u32, 0u32);
            let dots = |xr: &dyn Fn(usize, usize) -> f64| -> (Vec<f64>, Vec<f64>) {
                let mut r = vec![0f64; t * n_out];
                let mut mag = vec![0f64; t * n_out];
                for j in 0..t {
                    for o in 0..n_out {
                        for (i, &a) in dense[o * n_in..(o + 1) * n_in].iter().enumerate() {
                            let p = a as f64 * xr(j, i);
                            r[j * n_out + o] += p;
                            mag[j * n_out + o] += p.abs();
                        }
                    }
                }
                (r, mag)
            };
            let worst = |y: &[f32], (r, mag): &(Vec<f64>, Vec<f64>)| {
                y.iter()
                    .zip(r)
                    .zip(mag)
                    .map(|((&a, &b), &m)| (a as f64 - b).abs() / (m + 1e-3))
                    .fold(0f64, f64::max)
            };
            let exact = dots(&|j, i| x[j * n_in + i] as f64);
            let qa = crate::quant::quantize_act(&x, t, n_in);
            let rounded = dots(&|j, i| qa.q[j * n_in + i] as f64 * qa.scales[(j * n_in + i) / 32] as f64);
            for rows in [1u32, 2] {
                let what = format!("{n_in} values, {rows} rows per warp");
                let k = be
                    .gg_compile_id(Q8_0.id(), "Q8_0-staged", rows, true, "#define MV_STAGE 1\n")
                    .unwrap_or_else(|| panic!("no staged kernels with {rows} rows per warp"));
                let run = |f, sweep: bool| -> Vec<f32> {
                    let nt = t as u32;
                    let mut a = vec![
                        &w as *const _ as *mut c_void,
                        &dx as *const _ as *mut c_void,
                        &dy as *const _ as *mut c_void,
                        &ni as *const _ as *mut c_void,
                        &no as *const _ as *mut c_void,
                        &xsu as *const _ as *mut c_void,
                        &ysu as *const _ as *mut c_void,
                        &mode as *const _ as *mut c_void,
                    ];
                    if sweep {
                        a.push(&nt as *const _ as *mut c_void);
                    }
                    let grid = (no.div_ceil(k.mv_block), if sweep { 1 } else { t as u32 });
                    assert!(be.launch(f, grid, k.mv_threads, &mut a));
                    let mut y = vec![0f32; t * n_out];
                    assert!(be.dtoh(&mut y, dy));
                    y
                };
                let y = run(k.mv, false);
                let e = worst(&y, &exact);
                assert!(e < 2e-6, "matvec, {what}: {e:.2e} of the summed magnitudes");
                if !k.mvft.is_null() {
                    let s = run(k.mvft, true);
                    assert!(
                        y.iter().zip(&s).all(|(a, b)| a.to_bits() == b.to_bits()),
                        "sweep, {what}: not the grid rows' bits"
                    );
                }
                // The int8 matvec over x as `dq8_x` rounds it.
                let nb = n_in / 32;
                let (mut xq, mut xd) = (0u64, 0u64);
                assert_eq!(unsafe { be.cu.cuMemAlloc_v2(&mut xq, t * n_in) }, 0);
                assert_eq!(unsafe { be.cu.cuMemAlloc_v2(&mut xd, t * nb * 8) }, 0);
                let mut a = [
                    &dx as *const _ as *mut c_void,
                    &ni as *const _ as *mut c_void,
                    &xsu as *const _ as *mut c_void,
                    &xq as *const _ as *mut c_void,
                    &xd as *const _ as *mut c_void,
                ];
                assert!(be.launch(k.dq8_x, (ni / 32, t as u32), 256, &mut a));
                let mut a = [
                    &w as *const _ as *mut c_void,
                    &xq as *const _ as *mut c_void,
                    &xd as *const _ as *mut c_void,
                    &dy as *const _ as *mut c_void,
                    &ni as *const _ as *mut c_void,
                    &no as *const _ as *mut c_void,
                    &ysu as *const _ as *mut c_void,
                    &mode as *const _ as *mut c_void,
                ];
                assert!(be.launch(k.mvq, (no.div_ceil(k.mv_threads / 32), t as u32), k.mv_threads, &mut a));
                let mut y = vec![0f32; t * n_out];
                assert!(be.dtoh(&mut y, dy));
                let e = worst(&y, &rounded);
                assert!(e < 2e-6, "int8 matvec, {what}: {e:.2e} of the summed magnitudes");
                unsafe {
                    be.cu.cuMemFree_v2(xq);
                    be.cu.cuMemFree_v2(xd);
                }
            }
            be.free_weight(&cw);
            unsafe {
                be.cu.cuMemFree_v2(dx);
                be.cu.cuMemFree_v2(dy);
            }
        }
    }

    /// An MoE block over GGUF weights (routing with a gated shared expert, routed experts with
    /// split and with fused gate / up rows, the shared expert's down projection added under its
    /// gate, `LinMode::AddGated`) as a single-token plan, a multi-token plan and a prefill plan:
    /// each token's output is the definition's (the experts' dequantized rows in f64) to f32
    /// rounding, and the multi-token plan's steps give the single-token steps' bits.
    #[test]
    fn ggml_experts_match_definition() {
        use crate::ggml::{GgmlType, GgufMatrix, random_blocks};
        use crate::gpu::decode::{DecodePlan, Experts, Graph, LinMode, Op, Slot, Step};
        use GgmlType::*;
        let Some(be) = backend() else { return };
        let (h, inter, ne, k) = (256usize, 256usize, 8usize, 3usize);
        let mut seed = 7u64;
        let mat = |kind: GgmlType, n_out: usize, n_in: usize, seed: &mut u64| {
            let bytes = random_blocks(kind, n_out * n_in / kind.block_size(), seed);
            let mut m = GgufMatrix::from_bytes(kind, &bytes, n_out, n_in).unwrap();
            m.set_factor(0.05).unwrap();
            m
        };
        let dense = |m: &GgufMatrix| {
            let mut v = vec![0f32; m.n_out * m.n_in];
            m.dequantize_rows(0, m.n_out, &mut v);
            v
        };
        // `i8`: the single- and multi-token plans with the int8 matvecs (`mvxq_K`, `mvxsq_K`,
        // x and the activations rounded to int8), within the rounding of the definition.
        for (fused, kg, kd, i8) in [
            (false, Q4_K, Q6_K, false),
            (true, IQ4_XS, Q5_K, false),
            (false, Q8_0, Q4_0, false),
            (false, IQ2_S, IQ2_XS, true),
            (true, IQ3_XXS, IQ3_S, true),
            (false, IQ1_S, IQ1_M, true),
            (true, IQ2_XXS, Q4_K, true),
            (false, Q6_K, IQ4_XS, true),
            (false, Q8_0, Q5_K, true),
            // (The formats of `mvq_rest` the experts took in floats before: Q2_K with its
            // minima, Q3_K's scales per 16, the blocks of 18 bytes.)
            (false, Q3_K, Q2_K, true),
            (true, Q2_K, Q3_K, true),
            (false, IQ4_NL, Q4_0, true),
            (true, Q4_0, IQ4_NL, true),
        ] {
            let gate: Vec<GgufMatrix> = (0..ne)
                .map(|_| mat(kg, if fused { 2 * inter } else { inter }, h, &mut seed))
                .collect();
            let up: Vec<GgufMatrix> = if fused {
                Vec::new()
            } else {
                (0..ne).map(|_| mat(kg, inter, h, &mut seed)).collect()
            };
            let down: Vec<GgufMatrix> = (0..ne).map(|_| mat(kd, h, inter, &mut seed)).collect();
            let sh_down = mat(Q8_0, h, inter, &mut seed);
            let sh_dev = be.upload(&WeightRef::Gguf(&sh_down), h, inter).expect("device weight");
            let router: Vec<f32> = (0..ne * h).map(|_| rnd(&mut seed) * 0.5).collect();
            let sgate: Vec<f32> = (0..h).map(|_| rnd(&mut seed) * 0.5).collect();
            let mut g = Graph::new();
            let x = g.buf(h);
            let logits = g.buf(ne + 1);
            let sel = g.buf(2 * k);
            let act = g.buf(k * inter);
            let y = g.buf(h);
            (g.input, g.hidden, g.n_hidden) = (x, y, h);
            // The shared expert's activation as the second input.
            let sact = g.buf(inter);
            g.input2 = Some((sact, inter));
            g.ops.push(Op::Route {
                x,
                router: &router,
                gate: Some(&sgate),
                n_exp: ne,
                h,
                k,
                logits,
                sel,
                expert_scale: None,
                sigmoid: None,
                renorm: true,
            });
            g.ops.push(Op::Experts(Experts {
                gate: gate.iter().map(WeightRef::Gguf).collect(),
                up: (!fused).then(|| up.iter().map(WeightRef::Gguf).collect()),
                down: down.iter().map(WeightRef::Gguf).collect(),
                h,
                inter,
                k,
                x,
                sel,
                act,
                y,
                gelu: false,
                relu2: false,
                add: false,
                edits: None,
                lora: None,
            }));
            g.ops.push(Op::Linear {
                w: WeightRef::Gguf(&sh_down),
                dev: &sh_dev,
                w2: None,
                n_out: h,
                n_in: inter,
                x: sact,
                y,
                mode: LinMode::AddGated(logits.at(ne)),
            });
            g.head_from = g.ops.len();

            // The definition, per token.
            let (gd, ud, dd, shd) = (
                gate.iter().map(dense).collect::<Vec<_>>(),
                up.iter().map(dense).collect::<Vec<_>>(),
                down.iter().map(dense).collect::<Vec<_>>(),
                dense(&sh_down),
            );
            let dot = |w: &[f32], x: &[f32]| w.iter().zip(x).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>();
            let reference = |xr: &[f32], sa: &[f32]| -> Vec<f32> {
                let lg: Vec<f64> = (0..ne).map(|e| dot(&router[e * h..(e + 1) * h], xr)).collect();
                let mut ids: Vec<usize> = (0..ne).collect();
                ids.sort_by(|&a, &b| lg[b].total_cmp(&lg[a]).then(a.cmp(&b)));
                let ids = &ids[..k];
                let m = lg[ids[0]];
                let ws: Vec<f64> = ids.iter().map(|&e| (lg[e] - m).exp()).collect();
                let tot: f64 = ws.iter().sum();
                let mut out = vec![0f64; h];
                for (&e, w) in ids.iter().zip(&ws) {
                    let a: Vec<f32> = (0..inter)
                        .map(|j| {
                            let gv = dot(&gd[e][j * h..(j + 1) * h], xr);
                            let ur = if fused {
                                &gd[e][(inter + j) * h..(inter + j + 1) * h]
                            } else {
                                &ud[e][j * h..(j + 1) * h]
                            };
                            let uv = dot(ur, xr);
                            (gv / (1.0 + (-gv).exp()) * uv) as f32
                        })
                        .collect();
                    for (r, o) in out.iter_mut().enumerate() {
                        *o += w / tot * dot(&dd[e][r * inter..(r + 1) * inter], &a);
                    }
                }
                let sg = 1.0 / (1.0 + (-dot(&sgate, xr)).exp());
                for (r, o) in out.iter_mut().enumerate() {
                    *o += sg * dot(&shd[r * inter..(r + 1) * inter], sa);
                }
                out.iter().map(|&v| v as f32).collect()
            };
            let n = 61usize;
            let xin: Vec<f32> = (0..n * h).map(|_| rnd(&mut seed) * 2.0).collect();
            let sain: Vec<f32> = (0..n * inter).map(|_| rnd(&mut seed)).collect();
            let run_on = |plan: &dyn DecodePlan, steps: &[usize], xin: &[f32], sain: &[f32]| -> Vec<f32> {
                let mut slot = Slot(None);
                let mut hs = vec![0f32; xin.len()];
                let mut pos = 0;
                for &t in steps {
                    assert!(
                        plan.step(
                            &mut slot,
                            Step {
                                pos,
                                t,
                                rope_cs: &[],
                                x: &xin[pos * h..(pos + t) * h],
                                x2: &sain[pos * inter..(pos + t) * inter],
                                kv: &mut [],
                                states: &mut [],
                                hidden: &mut hs[pos * h..(pos + t) * h],
                                logits: None,
                                params: None,
                                capture: None,
                                scratch: false,
                                states_kept: false,
                            },
                        ),
                        "step of {t} tokens at {pos}"
                    );
                    pos += t;
                }
                hs
            };
            let run = |plan: &dyn DecodePlan, steps: &[usize]| run_on(plan, steps, &xin, &sain);
            let want: Vec<f32> = (0..n)
                .flat_map(|i| reference(&xin[i * h..(i + 1) * h], &sain[i * inter..(i + 1) * inter]))
                .collect();
            let one = decode::with_pf_exact(!i8, || be.build_plan(&g, 1)).expect("single-token plan");
            let multi = decode::with_pf_exact(!i8, || be.build_plan(&g, 8)).expect("multi-token plan");
            let pf = decode::with_pf_exact(true, || be.build_plan_pf(&g, 2048)).expect("prefill plan");
            // At 32 tokens and more the fast prefill plan groups the experts. Explicitly
            // request int8 here so the optional IQ1/IQ2 grouped GEMMs are exercised too.
            let fast = decode::with_pf_i8(true, || decode::with_pf_exact(false, || be.build_plan_pf(&g, 2048))).expect("fast prefill plan");
            if matches!(kg, Q4_K | IQ4_XS) {
                // Force 16- and 17-row tails after a full tile. Splitting
                // at 32 keeps both steps grouped and avoids short tails.
                for n in [80, 81] {
                    let rows = xin[..h].repeat(n);
                    let zeros = vec![0f32; n * inter];
                    let together = run_on(&fast, &[n], &rows, &zeros);
                    let split = run_on(&fast, &[32, n - 32], &rows, &zeros);
                    assert!(
                        together.iter().zip(&split).all(|(a, b)| a.to_bits() == b.to_bits()),
                        "{kg} / {kd}: {n} rows"
                    );
                }
            }
            if matches!(kg, Q4_K | IQ1_S | IQ2_S | IQ2_XXS) {
                // Identical rows go to the same experts. Split the 65 rows (a full tile and
                // a tail) at the 32-row cutoff for gemmqx_K. Zero the shared expert's input
                // so only the routed experts contribute to the comparison.
                let rows = xin[..h].repeat(65);
                let zeros = vec![0f32; 65 * inter];
                let together = run_on(&fast, &[65], &rows, &zeros);
                let split = run_on(&fast, &[32, 33], &rows, &zeros);
                assert!(together.iter().zip(&split).all(|(a, b)| a.to_bits() == b.to_bits()));
                // Reuse the same plan for a short step (expert matvecs) between
                // grouped steps. Each path must fully overwrite its scratch.
                let alternating = run_on(&fast, &[32, 1, 32], &rows, &zeros);
                for i in (0..32 * h).chain(33 * h..65 * h) {
                    assert_eq!(alternating[i].to_bits(), together[i].to_bits(), "{kg} / {kd}: output {i}");
                }
            }
            let r1 = run(&one, &vec![1; n]);
            let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
            assert!(scale > 0.1, "{kg} / {kd}: outputs too small to tell ({scale})");
            if i8 {
                // (The int8 kernels ran: the exact plan's outputs are others.)
                let exact = decode::with_pf_exact(true, || be.build_plan(&g, 1)).expect("exact single-token plan");
                let re = run(&exact, &vec![1; n]);
                assert!(
                    re.iter().zip(&r1).any(|(a, b)| a.to_bits() != b.to_bits()),
                    "{kg} / {kd}: the int8 plan gave the exact plan's bits"
                );
            }
            for (what, got, tol) in [
                ("single-token", &r1, if i8 { 3e-2 } else { 1e-4f32 }),
                ("prefill", &run(&pf, &[13, 8, 40]), 2e-3),
                // (The fast prefill plan rounds x and the activations to int8 for the formats
                // with the int8 GEMM, `gemmqx_K`: the int8 decode plans' error, measured the same
                // to the digit on the pairs both take.)
                ("fast prefill", &run(&fast, &[21, 40]), 3e-2),
            ] {
                let worst = want.iter().zip(got.iter()).fold(0f32, |m, (p, q)| m.max((p - q).abs()));
                assert!(
                    worst <= tol * scale,
                    "{kg} / {kd} (fused {fused}): {what} plan differs from the definition by {worst:.2e} (largest {scale:.2e})"
                );
            }
            let rm = run(&multi, &[8, 8, 5, 8, 8, 8, 8, 8]);
            assert!(
                r1.iter().zip(&rm).all(|(a, b)| a.to_bits() == b.to_bits()),
                "{kg} / {kd}: the multi-token plan's steps are not the single-token steps' bits"
            );
            if i8 {
                // A graph with three planes (`Graph::act_planes`): the int8 kernels over x and
                // the activations in planes (`mvxqp_K`, `mvxsqp_K`, `mvqs_K`; the prefill plan's
                // grouped GEMMs once per plane) give the definition as the f32 kernels do.
                drop((one, multi, pf, fast));
                g.act_planes = 3;
                let one = decode::with_pf_exact(false, || be.build_plan(&g, 1)).expect("single-token plan, planes");
                let multi = decode::with_pf_exact(false, || be.build_plan(&g, 8)).expect("multi-token plan, planes");
                // A prefill plan keeps one plane unless asked (`pf_planes`): then on the exact
                // GEMM grouped by expert (`gemmix_K`), or on the int8 one once per plane.
                let pfp = |int8: bool| {
                    decode::with_pf_planes(3, int8, || decode::with_pf_exact(false, || be.build_plan_pf(&g, 2048)))
                        .expect("fast prefill plan, planes")
                };
                let (fast, fast_i8) = (pfp(false), pfp(true));
                let one_plane = decode::with_pf_exact(false, || be.build_plan_pf(&g, 2048)).expect("fast prefill plan");
                assert!(
                    run(&one_plane, &[21, 40])
                        .iter()
                        .zip(&run(&fast, &[21, 40]))
                        .any(|(a, b)| a.to_bits() != b.to_bits()),
                    "{kg} / {kd}: a prefill plan with planes gave the default plan's bits"
                );
                assert!(
                    decode::with_pf_exact(false, || be.build_plan_fast(&g, 8)).is_none(),
                    "a fast multi-token plan with planes"
                );
                let p1 = run(&one, &vec![1; n]);
                assert!(
                    p1.iter().zip(&r1).any(|(a, b)| a.to_bits() != b.to_bits()),
                    "{kg} / {kd}: three planes gave one plane's bits"
                );
                for (what, got, tol) in [
                    ("single-token", &p1, 1e-4f32),
                    ("prefill, exact GEMMs", &run(&fast, &[21, 40]), 2e-5),
                    ("prefill, int8 GEMMs", &run(&fast_i8, &[21, 40]), 1e-4),
                ] {
                    let worst = want.iter().zip(got.iter()).fold(0f32, |m, (p, q)| m.max((p - q).abs()));
                    assert!(
                        worst <= tol * scale,
                        "{kg} / {kd} (fused {fused}), three planes: {what} plan differs from the definition by {worst:.2e} (largest {scale:.2e})"
                    );
                }
                let pm = run(&multi, &[8, 8, 5, 8, 8, 8, 8, 8]);
                assert!(
                    p1.iter().zip(&pm).all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{kg} / {kd}: with planes the multi-token plan's steps are not the single-token steps' bits"
                );
            }
        }
    }

    /// The integers and scales the int8 kernels read from each format (`MQ` in `inkling_cuda.cu`,
    /// dumped by `mq_dump_K`): scale times integer is the CPU's dequantized value, bit for bit,
    /// for every value of random blocks.
    #[test]
    fn ggml_int8_blocks_match_dequantization() {
        use crate::ggml::{GgmlType, GgufMatrix, random_blocks};
        use GgmlType::*;
        let Some(be) = backend() else { return };
        assert!(be.bind());
        let n_in = 256 * 16;
        let mut seed = 11u64;
        for kind in [
            Q8_0, Q6_K, IQ4_XS, IQ4_NL, Q4_0, Q3_K, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S, IQ1_M, NVFP4,
        ] {
            let k = be.gg_kernels(kind).expect("kernels");
            assert!(!k.mq_dump.is_null(), "{kind}: no mq_dump");
            let bytes = random_blocks(kind, n_in / kind.block_size(), &mut seed);
            let m = GgufMatrix::from_bytes(kind, &bytes, 1, n_in).unwrap();
            let mut want = vec![0f32; n_in];
            m.dequantize_rows(0, 1, &mut want);
            let rp = be.upload_bytes(bytes.as_ptr(), bytes.len()).unwrap();
            let (mut q, mut sc) = (0u64, 0u64);
            assert_eq!(unsafe { be.cu.cuMemAlloc_v2(&mut q, n_in * 4) }, 0);
            assert_eq!(unsafe { be.cu.cuMemAlloc_v2(&mut sc, n_in / 16 * 4) }, 0);
            let nb = (n_in / 32) as u32;
            let mut args = [
                &rp as *const _ as *mut c_void,
                &nb as *const _ as *mut c_void,
                &q as *const _ as *mut c_void,
                &sc as *const _ as *mut c_void,
            ];
            assert!(be.launch(k.mq_dump, (1, 1), 32, &mut args));
            let mut qi = vec![0i32; n_in];
            let mut s = vec![0f32; n_in / 16];
            assert_eq!(unsafe { be.cu.cuCtxSynchronize() }, 0);
            assert_eq!(unsafe { be.cu.cuMemcpyDtoH_v2(qi.as_mut_ptr() as *mut c_void, q, n_in * 4) }, 0);
            assert_eq!(
                unsafe { be.cu.cuMemcpyDtoH_v2(s.as_mut_ptr() as *mut c_void, sc, n_in / 16 * 4) },
                0
            );
            for (i, &w) in want.iter().enumerate() {
                let got = s[i / 16] * qi[i] as f32;
                assert!(
                    got.to_bits() == w.to_bits() || (got == 0.0 && w == 0.0),
                    "{kind}: value {i} is {} x {} = {got}, the CPU's {w}",
                    s[i / 16],
                    qi[i]
                );
            }
            for p in [rp, q, sc] {
                unsafe { be.cu.cuMemFree_v2(p) };
            }
        }
    }

    /// A decode graph over GGUF weights (an attention layer with gated heads and a gate / up
    /// pair, a Gated DeltaNet layer) as a single-token plan, a multi-token plan and a prefill
    /// plan: the multi-token plan's steps give the single-token steps' bits, the prefill plan's
    /// (GEMMs, the other ops over all tokens at once, steps that start at a later position and
    /// end inside a token tile) their values up to the GEMMs' rounding, for the hidden states,
    /// the keys and values and the recurrent states.
    #[test]
    fn ggml_plans_match_single_token_steps() {
        ggml_plans_case(false);
    }

    /// The exact parts of [`ggml_plans_match_single_token_steps`] over other formats (IQ4_NL,
    /// IQ2_S, IQ2_XS, IQ2_XXS, IQ3_XXS, IQ1_S, IQ1_M, Q2_K, Q4_1 in the places of that graph's): multi-token
    /// steps and batched rows give the single-token steps' bits, on the f32 matvecs' sweeps
    /// (`mvft_K`, `mvpft_K`) and on the int8 ones where a format has them.
    #[test]
    fn ggml_plans_rows_match_in_other_formats() {
        ggml_plans_case(true);
    }

    /// `alt`: the other formats, and only the comparisons that are bit for bit.
    fn ggml_plans_case(alt: bool) {
        use crate::ggml::{GgmlType, GgufMatrix, random_blocks};
        use crate::gpu::decode::{DecodePlan, GdnRule, Graph, LinMode, Op, Slot, Step};
        use crate::model::LayerCache;
        use GgmlType::*;
        let Some(be) = backend() else { return };
        let (h, nh, nkv, hd, inter) = (256usize, 4usize, 2usize, 64usize, 512usize);
        let (nk, nv, hdk, hdv, kc) = (2usize, 4usize, 32usize, 32usize, 4usize);
        let (key_dim, value_dim) = (nk * hdk, nv * hdv);
        let conv_dim = 2 * key_dim + value_dim;
        let qw = 2 * nh * hd;
        let mut seed = 99u64;
        // (format, rows, columns, factor on the outputs: keeps the activations near 1).
        let specs = [
            (Q4_K, qw, h, 0.02f32),
            (Q8_0, nkv * hd, h, 0.02),
            (IQ4_XS, nkv * hd, h, 0.02),
            (Q6_K, h, nh * hd, 0.02),
            (IQ3_S, inter, h, 0.02),
            (IQ3_S, inter, h, 0.02),
            (Q5_K, h, inter, 0.02),
            (Q3_K, conv_dim, h, 0.02),
            (Q4_0, value_dim, h, 0.05),
            (F32, nv, h, 1.0),
            (Q8_0, nv, h, 0.05),
            (Q4_0, h, value_dim, 0.05),
        ];
        let specs = if alt {
            let kinds = [
                IQ4_NL, IQ2_XS, IQ3_XXS, IQ1_S, IQ2_S, IQ2_S, IQ1_M, IQ2_XXS, IQ4_NL, F32, Q2_K, Q4_1,
            ];
            let mut s = specs;
            for (spec, k) in s.iter_mut().zip(kinds) {
                spec.0 = k;
            }
            s
        } else {
            specs
        };
        let ms: Vec<GgufMatrix> = specs
            .iter()
            .map(|&(kind, n_out, n_in, f)| {
                let bytes = random_blocks(kind, n_out * n_in / kind.block_size(), &mut seed);
                let mut m = GgufMatrix::from_bytes(kind, &bytes, n_out, n_in).unwrap();
                if !kind.is_float() {
                    m.set_factor(f).unwrap();
                }
                m
            })
            .collect();
        let devs: Vec<DeviceWeight> = ms
            .iter()
            .map(|m| be.upload(&WeightRef::Gguf(m), m.n_out, m.n_in).expect("device weight"))
            .collect();
        let ones = vec![1f32; h];
        let qn: Vec<f32> = (0..hd).map(|_| 1.0 + rnd(&mut seed) * 0.2).collect();
        let conv_w: Vec<f32> = (0..conv_dim * kc).map(|_| rnd(&mut seed)).collect();
        let decay: Vec<f32> = (0..nv).map(|_| -0.5 - rnd(&mut seed).abs()).collect();
        let dt_bias: Vec<f32> = (0..nv).map(|_| rnd(&mut seed)).collect();
        let norm_w: Vec<f32> = (0..hdv).map(|_| 1.0 + rnd(&mut seed) * 0.2).collect();
        let mut g = Graph::new();
        let x = g.buf(h);
        let hn = g.buf(h);
        let qkv = g.buf(qw + 2 * nkv * hd);
        let qo = g.buf(nh * hd);
        let att = g.buf(nh * hd);
        let act = g.buf(inter);
        let gproj = g.buf(conv_dim + value_dim + 2 * nv);
        let gconv = g.buf(conv_dim);
        let gout = g.buf(value_dim);
        let hidden = g.buf(h);
        (g.input, g.hidden, g.n_hidden) = (x, hidden, h);
        g.rope_halves = vec![hd / 2];
        g.kv = vec![(nkv, hd)];
        g.states = vec![nv * hdk * hdv, (kc - 1) * conv_dim];
        // (Captured: the attention's output, which nothing writes after it; the batched rows
        // below read it back, `step_rows_capture`.)
        g.capture = Some((att, nh * hd));
        let lin = |i: usize, x, y, mode| Op::Linear {
            w: WeightRef::Gguf(&ms[i]),
            dev: &devs[i],
            w2: None,
            n_out: ms[i].n_out,
            n_in: ms[i].n_in,
            x,
            y,
            mode,
        };
        g.ops.push(Op::norm(x, hn, &ones, h, 1e-6));
        g.ops.push(lin(0, hn, qkv, LinMode::Store));
        g.ops.push(lin(1, hn, qkv.at(qw), LinMode::Store));
        g.ops.push(lin(2, hn, qkv.at(qw + nkv * hd), LinMode::Store));
        g.ops.push(Op::QkRope {
            qkv,
            q_out: qo,
            kv: 0,
            nh,
            nkv,
            hd,
            half_rot: hd / 2,
            q_stride: 2 * hd,
            k_off: qw,
            v_off: qw + nkv * hd,
            interleaved: false,
            q_norm: Some(&qn),
            k_norm: Some(&qn),
            eps: 1e-6,
            rope: 0,
            v_norm: false,
            v_from_k: false,
        });
        g.ops.push(Op::Attend {
            q: qo,
            out: att,
            kv: 0,
            nh,
            nkv,
            hd,
            scale: 0.05,
            window: None,
            gate: Some((qkv.at(hd), 2 * hd)),
            block: None,
        });
        g.ops.push(lin(3, att, x, LinMode::Add));
        g.ops.push(Op::norm(x, hn, &ones, h, 1e-6));
        g.ops.push(Op::Linear {
            w: WeightRef::Gguf(&ms[4]),
            dev: &devs[4],
            w2: Some((WeightRef::Gguf(&ms[5]), &devs[5])),
            n_out: inter,
            n_in: h,
            x: hn,
            y: act,
            mode: LinMode::SiluPair,
        });
        g.ops.push(lin(6, act, x, LinMode::Add));
        g.ops.push(Op::norm(x, hn, &ones, h, 1e-6));
        g.ops.push(lin(7, hn, gproj, LinMode::Store));
        g.ops.push(lin(8, hn, gproj.at(conv_dim), LinMode::Store));
        g.ops.push(lin(9, hn, gproj.at(conv_dim + value_dim), LinMode::Store));
        g.ops.push(lin(10, hn, gproj.at(conv_dim + value_dim + nv), LinMode::Store));
        g.ops.push(Op::GdnConv {
            x: gproj,
            out: gconv,
            state: 1,
            w: &conv_w,
            dim: conv_dim,
            kc,
            bias: None,
        });
        g.ops.push(Op::GdnRule(GdnRule {
            c: gconv,
            z: gproj.at(conv_dim),
            b: gproj.at(conv_dim + value_dim),
            a: gproj.at(conv_dim + value_dim + nv),
            out: gout,
            state: 0,
            nk,
            nv,
            hdk,
            hdv,
            tiled: true,
            sigmoid_gate: false,
            decay_coef: &decay,
            dt_bias: &dt_bias,
            norm_w: &norm_w,
            eps: 1e-6,
        }));
        g.ops.push(lin(11, gout, x, LinMode::Add));
        g.ops.push(Op::norm(x, hidden, &ones, h, 1e-6));
        g.head_from = g.ops.len();

        // 107 tokens: more than three attention batches, and a partial GEMM tile.
        let n = 107usize;
        let xin: Vec<f32> = (0..n * h).map(|_| rnd(&mut seed) * 2.0).collect();
        let half = hd / 2;
        let cs: Vec<f32> = (0..n)
            .flat_map(|p| {
                let ang = move |j: usize| p as f32 * 0.37f32.powf(j as f32 / half as f32);
                (0..half).map(move |j| ang(j).cos()).chain((0..half).map(move |j| ang(j).sin()))
            })
            .collect();
        // Runs the tokens in steps of the given sizes: hidden states, keys, values, states.
        let run = |plan: &dyn DecodePlan, steps: &[usize]| -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
            let mut slot = Slot(None);
            let mut cache = LayerCache::new(nkv, hd);
            let mut s0 = vec![0f32; nv * hdk * hdv];
            let mut s1 = vec![0f32; (kc - 1) * conv_dim];
            let mut hs = vec![0f32; n * h];
            let mut pos = 0;
            for &t in steps {
                let mut kv = [&mut cache];
                let mut states: [&mut [f32]; 2] = [&mut s0, &mut s1];
                assert!(
                    plan.step(
                        &mut slot,
                        Step {
                            pos,
                            t,
                            rope_cs: &cs[pos * hd..(pos + t) * hd],
                            x: &xin[pos * h..(pos + t) * h],
                            x2: &[],
                            kv: &mut kv,
                            states: &mut states,
                            hidden: &mut hs[pos * h..(pos + t) * h],
                            logits: None,
                            params: None,
                            capture: None,
                            scratch: false,
                            states_kept: false,
                        },
                    ),
                    "step of {t} tokens at {pos}"
                );
                pos += t;
            }
            assert_eq!(pos, n);
            let (k, v) = cache.data();
            s0.extend_from_slice(&s1);
            (hs, k.to_vec(), v.to_vec(), s0)
        };
        let one = decode::with_pf_exact(true, || be.build_plan(&g, 1)).expect("single-token plan");
        let multi = decode::with_pf_exact(true, || be.build_plan(&g, 8)).expect("multi-token plan");
        // The int8 matvecs (Q4_K, Q6_K, Q8_0 matrices; the default unless `gpu_exact`).
        let one_q = decode::with_pf_exact(false, || be.build_plan(&g, 1)).expect("int8 single-token plan");
        let multi_q = decode::with_pf_exact(false, || be.build_plan(&g, 8)).expect("int8 multi-token plan");
        let pf = decode::with_pf_exact(true, || be.build_plan_pf(&g, 2048)).expect("prefill plan");
        let pf_fast = decode::with_pf_i8(false, || decode::with_pf_exact(false, || be.build_plan_pf(&g, 2048))).expect("fast prefill plan");
        let pf_i8 = decode::with_pf_i8(true, || decode::with_pf_exact(false, || be.build_plan_pf(&g, 2048))).expect("int8 prefill plan");
        let r1 = run(&one, &vec![1; n]);
        assert!(r1.0.iter().all(|v| v.is_finite()) && r1.0.iter().any(|&v| v.abs() > 0.1));
        // Multi-token steps: a grid row per token of the same kernels.
        let rm = run(&multi, &[8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 3]);
        for (what, a, b) in [
            ("hidden", &r1.0, &rm.0),
            ("keys", &r1.1, &rm.1),
            ("values", &r1.2, &rm.2),
            ("states", &r1.3, &rm.3),
        ] {
            assert!(
                a.iter().zip(b).all(|(p, q)| p.to_bits() == q.to_bits()),
                "multi-token plan: {what} differ from single-token steps"
            );
        }
        // The int8 matvecs: multi-token steps the single-token ones' bits, and to x's rounding to
        // int8 of the f32 ones.
        let q1 = run(&one_q, &vec![1; n]);
        let qm = run(&multi_q, &[8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 3]);
        for (what, a, b, c) in [
            ("hidden", &r1.0, &q1.0, &qm.0),
            ("keys", &r1.1, &q1.1, &qm.1),
            ("values", &r1.2, &q1.2, &qm.2),
            ("states", &r1.3, &q1.3, &qm.3),
        ] {
            assert!(
                b.iter().zip(c).all(|(p, q)| p.to_bits() == q.to_bits()),
                "int8 multi-token plan: {what} differ from its single-token steps"
            );
            let scale = a.iter().fold(0f32, |m, v| m.max(v.abs()));
            let worst = a.iter().zip(b).fold(0f32, |m, (p, q)| m.max((p - q).abs()));
            // (The other formats' coarser grids: not bounded here.)
            assert!(
                alt || worst <= 3e-2 * scale,
                "int8 plan: {what} differ by {worst:.2e} (largest value {scale:.2e})"
            );
        }
        // Batched rows (`step_rows`, the server's concurrent requests): eight sequences at
        // different positions, a token of each per step, give each sequence's one-token steps'
        // bits (hidden states, keys, values, recurrent states, and every other step the captured
        // values, `step_rows_capture`), with the f32 and int8 matvecs; on the fast multi-token
        // plans (the rows in one GEMM) they are within the GEMMs' rounding of them.
        // `lazy`: the batch's states in page-locked buffers that the rows may leave on the
        // device (`Row::states_lazy`), with host reads, a host write, a slot dropped and a
        // buffer freed between the steps.
        let rows_case = |what: &str, one: &dyn DecodePlan, multi: &dyn DecodePlan, exact: bool, lazy: bool| {
            use crate::gpu::decode::Row;
            use crate::quant::PageVec;
            // (Starts past 256 positions: attention split over chunks of keys.)
            let (starts, steps) = ([0usize, 5, 11, 40, 130, 255, 300, 517], 19usize);
            let nseq = starts.len();
            // Sequence j's token i: input row (3 i + j) % n at position i.
            let tok = |j: usize, i: usize| (3 * i + j) % n;
            struct Seq {
                slot: Slot,
                cache: LayerCache,
                s0: PageVec<f32>,
                s1: PageVec<f32>,
                hs: Vec<f32>,
                caps: Vec<f32>,
            }
            let state = |n: usize| if lazy { PageVec::zeroed_pinned(n) } else { PageVec::zeroed(n) };
            let nc = nh * hd;
            // Whether batched step `st` reads the captured values back.
            let captured = |st: usize| st % 2 == 1 && st + 2 < steps;
            let fresh = || Seq {
                slot: Slot(None),
                cache: LayerCache::new(nkv, hd),
                s0: state(nv * hdk * hdv),
                s1: state((kc - 1) * conv_dim),
                hs: Vec::new(),
                caps: Vec::new(),
            };
            let single = |q: &mut Seq, j: usize, i: usize, kept: bool| {
                let mut hid = vec![0f32; h];
                let mut cap = vec![0f32; nc];
                let mut kv = [&mut q.cache];
                let mut states: [&mut [f32]; 2] = [&mut q.s0[..], &mut q.s1[..]];
                let r = tok(j, i);
                assert!(one.step(
                    &mut q.slot,
                    Step {
                        pos: i,
                        t: 1,
                        rope_cs: &cs[(i % n) * hd..(i % n + 1) * hd],
                        x: &xin[r * h..(r + 1) * h],
                        x2: &[],
                        kv: &mut kv,
                        states: &mut states,
                        hidden: &mut hid,
                        logits: None,
                        params: None,
                        capture: Some(&mut cap),
                        scratch: false,
                        states_kept: kept,
                    },
                ));
                q.hs.extend_from_slice(&hid);
                if i >= starts[j] && captured(i - starts[j]) {
                    q.caps.extend_from_slice(&cap);
                }
            };
            let mut alone: Vec<Seq> = (0..nseq).map(|_| fresh()).collect();
            let mut batch: Vec<Seq> = (0..nseq).map(|_| fresh()).collect();
            for j in 0..nseq {
                for i in 0..starts[j] + steps {
                    single(&mut alone[j], j, i, i > 0);
                }
                for i in 0..starts[j] {
                    single(&mut batch[j], j, i, i > 0);
                }
            }
            for st in 0..steps {
                // The last steps as one-token steps again: a slot goes from rows back to steps.
                if st + 2 >= steps {
                    for (j, q) in batch.iter_mut().enumerate() {
                        single(q, j, starts[j] + st, true);
                    }
                    continue;
                }
                let mut hid = vec![0f32; nseq * h];
                // What the host does to a session between two steps, per sequence: the states
                // read (a checkpoint), written (the same values put back: the next step takes
                // them from the host), the device state dropped (a session that leaves the
                // device), a state's buffer replaced by a copy.
                let mut wrote = vec![false; nseq];
                if lazy && st > 0 && st % 3 == 0 {
                    let kept0 = super::states_on_device();
                    // (On a card with page-locked states the rows kept them: not a test that
                    // passes because nothing was kept.)
                    let locked = super::is_pinned(&be.cu, batch[4].s0.device_mut().as_ptr() as *const c_void);
                    assert!(
                        kept0 > 0 || !(locked && super::keeps_states()),
                        "{what}: no session's states stayed on the device"
                    );
                    let was = alone[0].s0.len();
                    assert_eq!(batch[0].s0.to_vec().len(), was);
                    let v = batch[1].s0.to_vec();
                    batch[1].s0.copy_from_slice(&v);
                    wrote[1] = true;
                    batch[2].slot = Slot(None);
                    // (A clone is ordinary memory: that row's states go down every step from
                    // here on, beside rows that keep theirs.)
                    if st == 3 {
                        batch[3].s1 = batch[3].s1.clone();
                        wrote[3] = true;
                    }
                    let _ = batch[3].s0.to_vec();
                    if kept0 > 0 {
                        let all = if st == 3 { nseq } else { nseq - 1 };
                        assert_eq!(kept0, all, "{what}: the sessions' states were on the device");
                        assert_eq!(super::states_on_device(), nseq - 4, "{what}: four sessions' states came down");
                    }
                }
                #[allow(clippy::type_complexity)]
                let mut parts: Vec<(&mut Slot, [&mut LayerCache; 1], [&mut [f32]; 2])> = batch
                    .iter_mut()
                    .map(|q| {
                        let st: [&mut [f32]; 2] = if lazy {
                            [q.s0.device_mut(), q.s1.device_mut()]
                        } else {
                            [&mut q.s0[..], &mut q.s1[..]]
                        };
                        (&mut q.slot, [&mut q.cache], st)
                    })
                    .collect();
                let mut rows: Vec<Row> = parts
                    .iter_mut()
                    .enumerate()
                    .map(|(j, (slot, kv, states))| {
                        let (i, r) = (starts[j] + st, tok(j, starts[j] + st));
                        Row {
                            slot,
                            pos: i,
                            rope_cs: &cs[(i % n) * hd..(i % n + 1) * hd],
                            x: &xin[r * h..(r + 1) * h],
                            x2: &[],
                            kv: &mut kv[..],
                            states: &mut states[..],
                            states_kept: st > 0 && !wrote[j],
                            states_lazy: lazy,
                        }
                    })
                    .collect();
                let mut cap = vec![0f32; nseq * nc];
                if captured(st) {
                    assert!(
                        multi.step_rows_capture(&mut rows, &mut hid, None, &mut cap),
                        "{what}: step_rows_capture declined"
                    );
                } else {
                    assert!(multi.step_rows(&mut rows, &mut hid, None), "{what}: step_rows declined");
                }
                drop(rows);
                drop(parts);
                for (j, q) in batch.iter_mut().enumerate() {
                    q.hs.extend_from_slice(&hid[j * h..(j + 1) * h]);
                    if captured(st) {
                        q.caps.extend_from_slice(&cap[j * nc..(j + 1) * nc]);
                    }
                }
            }
            for (j, (a, b)) in alone.iter().zip(&batch).enumerate() {
                let same = |x: &[f32], y: &[f32]| {
                    let scale = x.iter().fold(0f32, |m, v| m.max(v.abs()));
                    x.len() == y.len()
                        && x.iter().zip(y).all(|(p, q)| {
                            if exact {
                                p.to_bits() == q.to_bits()
                            } else {
                                (p - q).abs() <= 5e-2 * scale
                            }
                        })
                };
                assert_eq!(b.cache.len, starts[j] + steps);
                assert!(same(&a.hs, &b.hs), "{what} rows: sequence {j}'s hidden states differ");
                assert_eq!(a.caps.len(), (steps - 2) / 2 * nc);
                assert!(same(&a.caps, &b.caps), "{what} rows: sequence {j}'s captured values differ");
                assert!(same(a.cache.data().0, b.cache.data().0), "{what} rows: sequence {j}'s keys differ");
                assert!(
                    same(a.cache.data().1, b.cache.data().1),
                    "{what} rows: sequence {j}'s values differ"
                );
                assert!(
                    same(&a.s0, &b.s0) && same(&a.s1, &b.s1),
                    "{what} rows: sequence {j}'s states differ"
                );
            }
        };
        if alt {
            rows_case("f32", &one, &multi, true, false);
            rows_case("int8", &one_q, &multi_q, true, false);
            rows_case("f32, states kept", &one, &multi, true, true);
            return;
        }
        // Prefill steps: 40 tokens, then 67 on top of them (GEMMs from 8 tokens on).
        let rp = run(&pf, &[40, 67]);
        for (what, a, b) in [
            ("hidden", &r1.0, &rp.0),
            ("keys", &r1.1, &rp.1),
            ("values", &r1.2, &rp.2),
            ("states", &r1.3, &rp.3),
        ] {
            let scale = a.iter().fold(0f32, |m, v| m.max(v.abs()));
            let worst = a.iter().zip(b).fold(0f32, |m, (p, q)| m.max((p - q).abs()));
            assert!(
                worst <= 2e-4 * scale,
                "prefill plan: {what} differ by {worst:.2e} (largest value {scale:.2e})"
            );
        }
        // The fast GEMM (f16 operands): to f16's rounding.
        let rf = run(&pf_fast, &[40, 67]);
        for (what, a, b) in [
            ("hidden", &r1.0, &rf.0),
            ("keys", &r1.1, &rf.1),
            ("values", &r1.2, &rf.2),
            ("states", &r1.3, &rf.3),
        ] {
            let scale = a.iter().fold(0f32, |m, v| m.max(v.abs()));
            let worst = a.iter().zip(b).fold(0f32, |m, (p, q)| m.max((p - q).abs()));
            assert!(
                worst <= 1e-2 * scale,
                "fast prefill plan: {what} differ by {worst:.2e} (largest value {scale:.2e})"
            );
        }
        // The int8 GEMM (and the gate / up pair in one launch of it): to x's rounding to int8
        // of the f32 steps, as the int8 matvecs' steps are, and of those (the same rounding of
        // the same x until the sums' order moves a value across a step). The recurrent states
        // are the furthest: 2.2% of their largest value from the int8 matvecs' on an RTX 5080,
        // 3.1% from the f32 steps' on a GB10 (where the formats with a scale per 16 keep the f16
        // GEMM).
        for steps in [&[40usize, 67][..], &[107], &[9, 64, 34]] {
            let ri = run(&pf_i8, steps);
            for (what, a, q, b) in [
                ("hidden", &r1.0, &q1.0, &ri.0),
                ("keys", &r1.1, &q1.1, &ri.1),
                ("values", &r1.2, &q1.2, &ri.2),
                ("states", &r1.3, &q1.3, &ri.3),
            ] {
                let scale = a.iter().fold(0f32, |m, v| m.max(v.abs()));
                let worst = a.iter().zip(b).fold(0f32, |m, (p, q)| m.max((p - q).abs()));
                assert!(
                    worst <= 5e-2 * scale,
                    "int8 prefill plan in steps of {steps:?}: {what} differ by {worst:.2e} (largest value {scale:.2e})"
                );
                let worst = q.iter().zip(b).fold(0f32, |m, (p, q)| m.max((p - q).abs()));
                assert!(
                    worst <= 5e-2 * scale,
                    "int8 prefill plan in steps of {steps:?}: {what} differ by {worst:.2e} from the int8 matvecs' (largest value {scale:.2e})"
                );
            }
        }
        // Fast multi-token plans (`build_plan_fast`: speculative verification and batched rows
        // on the prefill plans' GEMMs, f16 and int8): steps of 8 and fewer tokens to the int8
        // prefill plan's bounds, and a rewind inside a step (`replay_recurrent`: the recurrent
        // ops again over the tokens kept, from the inputs the step saved) gives the states of
        // one-token steps over those tokens to the same bounds.
        let fast_h =
            decode::with_pf_i8(false, || decode::with_pf_exact(false, || be.build_plan_fast(&g, 8))).expect("fast multi-token plan");
        let fast_q =
            decode::with_pf_i8(true, || decode::with_pf_exact(false, || be.build_plan_fast(&g, 8))).expect("int8 fast multi-token plan");
        assert!(
            decode::with_pf_exact(true, || be.build_plan_fast(&g, 8)).is_none(),
            "no fast multi-token plan when the device is to be exact"
        );
        for (name, plan) in [("f16", &fast_h), ("int8", &fast_q)] {
            for steps in [
                &[8usize, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 3][..],
                &[2, 5, 8, 1, 7, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 4],
            ] {
                let rq = run(plan, steps);
                for (what, a, b) in [
                    ("hidden", &r1.0, &rq.0),
                    ("keys", &r1.1, &rq.1),
                    ("values", &r1.2, &rq.2),
                    ("states", &r1.3, &rq.3),
                ] {
                    let scale = a.iter().fold(0f32, |m, v| m.max(v.abs()));
                    let worst = a.iter().zip(b).fold(0f32, |m, (p, q)| m.max((p - q).abs()));
                    assert!(
                        worst <= 5e-2 * scale,
                        "{name} fast multi-token plan in steps of {steps:?}: {what} differ by {worst:.2e} (largest value {scale:.2e})"
                    );
                }
            }
            // Eight tokens, then back to the first three.
            let mut slot = Slot(None);
            let mut cache = LayerCache::new(nkv, hd);
            let mut s0 = vec![0f32; nv * hdk * hdv];
            let mut s1 = vec![0f32; (kc - 1) * conv_dim];
            let mut hs = vec![0f32; 8 * h];
            {
                let mut kv = [&mut cache];
                let mut states: [&mut [f32]; 2] = [&mut s0, &mut s1];
                assert!(plan.step(
                    &mut slot,
                    Step {
                        pos: 0,
                        t: 8,
                        rope_cs: &cs[..8 * hd],
                        x: &xin[..8 * h],
                        x2: &[],
                        kv: &mut kv,
                        states: &mut states,
                        hidden: &mut hs,
                        logits: None,
                        params: None,
                        capture: None,
                        scratch: false,
                        states_kept: false,
                    },
                ));
            }
            s0.fill(0.0);
            s1.fill(0.0);
            {
                let mut states: [&mut [f32]; 2] = [&mut s0, &mut s1];
                assert!(plan.replay_recurrent(&mut slot, &mut states, 3), "{name}: replay declined");
            }
            // The same three tokens as one-token steps.
            let (mut slot1, mut cache1) = (Slot(None), LayerCache::new(nkv, hd));
            let mut t0 = vec![0f32; nv * hdk * hdv];
            let mut t1 = vec![0f32; (kc - 1) * conv_dim];
            for i in 0..3 {
                let mut hid = vec![0f32; h];
                let mut kv = [&mut cache1];
                let mut states: [&mut [f32]; 2] = [&mut t0, &mut t1];
                assert!(one.step(
                    &mut slot1,
                    Step {
                        pos: i,
                        t: 1,
                        rope_cs: &cs[i * hd..(i + 1) * hd],
                        x: &xin[i * h..(i + 1) * h],
                        x2: &[],
                        kv: &mut kv,
                        states: &mut states,
                        hidden: &mut hid,
                        logits: None,
                        params: None,
                        capture: None,
                        scratch: false,
                        states_kept: i > 0,
                    },
                ));
            }
            for (what, a, b) in [("rule", &t0, &s0), ("conv", &t1, &s1)] {
                let scale = a.iter().fold(0f32, |m, v| m.max(v.abs()));
                let worst = a.iter().zip(b).fold(0f32, |m, (p, q)| m.max((p - q).abs()));
                assert!(scale > 0.0, "{name}: the {what} states are empty");
                assert!(
                    worst <= 5e-2 * scale,
                    "{name} fast multi-token plan: the {what} states after a rewind differ by {worst:.2e} (largest value {scale:.2e})"
                );
            }
        }
        for (what, one, multi, exact) in [
            ("f32", &one, &multi, true),
            ("int8", &one_q, &multi_q, true),
            ("fast f16", &one, &fast_h, false),
            ("fast int8", &one_q, &fast_q, false),
        ] {
            rows_case(what, one, multi, exact, false);
        }
        // An input the GEMMs cannot take (here not a number) declines the step and leaves the
        // host's caches and states alone.
        {
            let mut slot = Slot(None);
            let mut cache = LayerCache::new(nkv, hd);
            let mut s0 = vec![0f32; nv * hdk * hdv];
            let mut s1 = vec![0f32; (kc - 1) * conv_dim];
            let mut bad = xin[..16 * h].to_vec();
            bad[5 * h + 9] = f32::NAN;
            let mut hs = vec![0f32; 16 * h];
            let mut kv = [&mut cache];
            let mut states: [&mut [f32]; 2] = [&mut s0, &mut s1];
            let ok = pf.step(
                &mut slot,
                Step {
                    pos: 0,
                    t: 16,
                    rope_cs: &cs[..16 * hd],
                    x: &bad,
                    x2: &[],
                    kv: &mut kv,
                    states: &mut states,
                    hidden: &mut hs,
                    logits: None,
                    params: None,
                    capture: None,
                    scratch: false,
                    states_kept: false,
                },
            );
            assert!(!ok, "a step with a non-finite activation must be declined");
            assert!(cache.len == 0 && s0.iter().chain(&s1).all(|&v| v == 0.0));
        }
        // Page-locked states (a prompt step's go up on the copy stream under its first kernels
        // and come down straight into the host's, `CudaPlan::states_up` and `pf_snapshot`): the
        // bits of ordinary memory's; and on a plan of its own (a decline can change its
        // inputs' scales), steps declined after one that kept its states on the device and
        // after one that sent them up again (their copies down already in the host's states)
        // leave the states from before them.
        {
            use crate::quant::PageVec;
            let steps = [40usize, 60, 4, 3];
            let want = run(&pf_fast, &steps);
            let pf_decl =
                decode::with_pf_i8(false, || decode::with_pf_exact(false, || be.build_plan_pf(&g, 2048))).expect("fast prefill plan");
            // (Its first step is not straight into the host's states: one first.)
            let _ = run(&pf_decl, &steps);
            for (plan, decline) in [(&pf_fast, false), (&pf_decl, true)] {
                let mut slot = Slot(None);
                let mut cache = LayerCache::new(nkv, hd);
                let mut s0 = PageVec::<f32>::zeroed_pinned(nv * hdk * hdv);
                let mut s1 = PageVec::<f32>::zeroed_pinned((kc - 1) * conv_dim);
                let mut hs = vec![0f32; n * h];
                let mut pos = 0;
                for (i, &t) in steps.iter().enumerate() {
                    let mut step = |x: &[f32], hs: &mut [f32], s0: &mut PageVec<f32>, s1: &mut PageVec<f32>, cache: &mut LayerCache| {
                        let mut kv = [cache];
                        let mut states: [&mut [f32]; 2] = [&mut s0[..], &mut s1[..]];
                        plan.step(
                            &mut slot,
                            Step {
                                pos,
                                t,
                                rope_cs: &cs[pos * hd..(pos + t) * hd],
                                x,
                                x2: &[],
                                kv: &mut kv,
                                states: &mut states,
                                hidden: hs,
                                logits: None,
                                params: None,
                                capture: None,
                                scratch: false,
                                states_kept: pos > 0,
                            },
                        )
                    };
                    for _ in 0..if decline && i == 1 { 2 } else { 0 } {
                        let before: Vec<u32> = s0.iter().chain(s1.iter()).map(|v| v.to_bits()).collect();
                        let mut bad = xin[pos * h..(pos + t) * h].to_vec();
                        bad[7 * h + 3] = f32::NAN;
                        let mut scratch = vec![0f32; t * h];
                        assert!(
                            !step(&bad, &mut scratch, &mut s0, &mut s1, &mut cache),
                            "a non-finite activation must decline"
                        );
                        let after: Vec<u32> = s0.iter().chain(s1.iter()).map(|v| v.to_bits()).collect();
                        assert!(before.iter().any(|&b| b != 0), "the states before the declined step are empty");
                        assert!(
                            before == after && cache.len == pos,
                            "a declined step changed the host's states or caches"
                        );
                    }
                    assert!(
                        step(
                            &xin[pos * h..(pos + t) * h],
                            &mut hs[pos * h..(pos + t) * h],
                            &mut s0,
                            &mut s1,
                            &mut cache
                        ),
                        "page-locked states: step of {t} tokens at {pos}"
                    );
                    pos += t;
                }
                if decline {
                    continue;
                }
                let (k, v) = cache.data();
                let st: Vec<f32> = s0.iter().chain(s1.iter()).copied().collect();
                for (what, a, b) in [
                    ("hidden", &want.0, &hs),
                    ("keys", &want.1, &k.to_vec()),
                    ("values", &want.2, &v.to_vec()),
                    ("states", &want.3, &st),
                ] {
                    assert!(
                        a.iter().zip(b.iter()).all(|(p, q)| p.to_bits() == q.to_bits()),
                        "page-locked states: {what} differ from ordinary memory's"
                    );
                }
            }
        }
    }

    /// A decode graph over Q8 and Q4 weights, and over a mix of them with bf16 (an attention
    /// layer with a gate / up pair), as a fast prefill plan: its steps (the fast GEMM over the
    /// stored values, 40 tokens and 60 on top of them, then steps below the GEMM's size) give the
    /// single-token plan's hidden states, keys and values to f16's rounding. The exact prefill
    /// plan is declined (those prompts keep the op-by-op path); one over affine Q4 is made (its
    /// codes' GEMM and its offsets' part: `tests/cuda_glimmer_int4.rs` holds its values to the
    /// CPU's).
    #[test]
    fn quant_weights_prefill_plan_matches_single_token_steps() {
        use crate::gpu::decode::{DecodePlan, Graph, LinMode, Op, Slot, Step};
        use crate::model::LayerCache;
        let Some(be) = backend() else { return };
        let (h, nh, nkv, hd, inter) = (256usize, 4usize, 2usize, 64usize, 512usize);
        let qw = nh * hd;
        let mut seed = 7u64;
        // Rows of small values (outputs near 1 for inputs near 1).
        let mut mat = |n_out: usize, n_in: usize| -> Vec<u16> {
            (0..n_out * n_in)
                .map(|_| half::bf16::from_f32(rnd(&mut seed) * 0.25).to_bits())
                .collect()
        };
        let shapes = [(qw, h), (nkv * hd, h), (nkv * hd, h), (h, qw), (inter, h), (inter, h), (h, inter)];
        let ws: Vec<Vec<u16>> = shapes.iter().map(|&(o, i)| mat(o, i)).collect();
        let q8: Vec<_> = ws.iter().zip(&shapes).map(|(w, &(o, i))| quantize_bf16(w, o, i)).collect();
        let q4: Vec<_> = ws.iter().zip(&shapes).map(|(w, &(o, i))| quantize_q4(w, o, i)).collect();
        // q bf16, k Q8, v Q4, out Q4, gate / up Q8, down bf16; then every matrix in one format.
        let weight = |layout: usize, i: usize| match (layout, i) {
            (0, 0 | 6) => WeightRef::Bf16(&ws[i]),
            (0, 1 | 4 | 5) | (1, _) => WeightRef::Q8(&q8[i]),
            _ => WeightRef::Q4(&q4[i]),
        };
        let ones = vec![1f32; h];
        let qn: Vec<f32> = (0..hd).map(|_| 1.0 + rnd(&mut seed) * 0.2).collect();
        let n = 107usize;
        let xin: Vec<f32> = (0..n * h).map(|_| rnd(&mut seed) * 2.0).collect();
        let half = hd / 2;
        let cs: Vec<f32> = (0..n)
            .flat_map(|p| {
                let ang = move |j: usize| p as f32 * 0.37f32.powf(j as f32 / half as f32);
                (0..half).map(move |j| ang(j).cos()).chain((0..half).map(move |j| ang(j).sin()))
            })
            .collect();
        for (layout, name) in ["mixed", "q8", "q4"].into_iter().enumerate() {
            let wref = |i: usize| weight(layout, i);
            let devs: Vec<DeviceWeight> = (0..shapes.len())
                .map(|i| be.upload(&wref(i), shapes[i].0, shapes[i].1).expect("device weight"))
                .collect();
            let mut g = Graph::new();
            let x = g.buf(h);
            let hn = g.buf(h);
            let qkv = g.buf(qw + 2 * nkv * hd);
            let qo = g.buf(nh * hd);
            let att = g.buf(nh * hd);
            let act = g.buf(inter);
            let hidden = g.buf(h);
            (g.input, g.hidden, g.n_hidden) = (x, hidden, h);
            g.rope_halves = vec![hd / 2];
            g.kv = vec![(nkv, hd)];
            let lin = |i: usize, x, y, mode| Op::Linear {
                w: wref(i),
                dev: &devs[i],
                w2: None,
                n_out: shapes[i].0,
                n_in: shapes[i].1,
                x,
                y,
                mode,
            };
            g.ops.push(Op::norm(x, hn, &ones, h, 1e-6));
            g.ops.push(lin(0, hn, qkv, LinMode::Store));
            g.ops.push(lin(1, hn, qkv.at(qw), LinMode::Store));
            g.ops.push(lin(2, hn, qkv.at(qw + nkv * hd), LinMode::Store));
            g.ops.push(Op::QkRope {
                qkv,
                q_out: qo,
                kv: 0,
                nh,
                nkv,
                hd,
                half_rot: hd / 2,
                q_stride: hd,
                k_off: qw,
                v_off: qw + nkv * hd,
                interleaved: false,
                q_norm: Some(&qn),
                k_norm: Some(&qn),
                eps: 1e-6,
                rope: 0,
                v_norm: false,
                v_from_k: false,
            });
            g.ops.push(Op::Attend {
                q: qo,
                out: att,
                kv: 0,
                nh,
                nkv,
                hd,
                scale: 0.05,
                window: None,
                gate: None,
                block: None,
            });
            g.ops.push(lin(3, att, x, LinMode::Add));
            g.ops.push(Op::norm(x, hn, &ones, h, 1e-6));
            g.ops.push(Op::Linear {
                w: wref(4),
                dev: &devs[4],
                w2: Some((wref(5), &devs[5])),
                n_out: inter,
                n_in: h,
                x: hn,
                y: act,
                mode: LinMode::SiluPair,
            });
            g.ops.push(lin(6, act, x, LinMode::Add));
            g.ops.push(Op::norm(x, hidden, &ones, h, 1e-6));
            g.head_from = g.ops.len();
            let run = |plan: &dyn DecodePlan, steps: &[usize]| -> (Vec<f32>, Vec<f32>, Vec<f32>) {
                let mut slot = Slot(None);
                let mut cache = LayerCache::new(nkv, hd);
                let mut hs = vec![0f32; n * h];
                let mut pos = 0;
                for &t in steps {
                    let mut kv = [&mut cache];
                    assert!(
                        plan.step(
                            &mut slot,
                            Step {
                                pos,
                                t,
                                rope_cs: &cs[pos * hd..(pos + t) * hd],
                                x: &xin[pos * h..(pos + t) * h],
                                x2: &[],
                                kv: &mut kv,
                                states: &mut [],
                                hidden: &mut hs[pos * h..(pos + t) * h],
                                logits: None,
                                params: None,
                                capture: None,
                                scratch: false,
                                states_kept: false,
                            },
                        ),
                        "{name}: step of {t} tokens at {pos}"
                    );
                    pos += t;
                }
                assert_eq!(pos, n);
                let (k, v) = cache.data();
                (hs, k.to_vec(), v.to_vec())
            };
            let one = decode::with_pf_exact(true, || be.build_plan(&g, 1)).expect("single-token plan");
            assert!(
                decode::with_pf_exact(true, || be.build_plan_pf(&g, 2048)).is_none(),
                "{name}: an exact prefill plan over these formats"
            );
            let pf = decode::with_pf_exact(false, || be.build_plan_pf(&g, 2048)).expect("fast prefill plan");
            let r1 = run(&one, &vec![1; n]);
            assert!(r1.0.iter().all(|v| v.is_finite()) && r1.0.iter().any(|&v| v.abs() > 0.1));
            // GEMMs, then steps under the GEMM's size (the matvec, a grid row per token).
            let rf = run(&pf, &[40, 60, 4, 3]);
            for (what, a, b) in [("hidden", &r1.0, &rf.0), ("keys", &r1.1, &rf.1), ("values", &r1.2, &rf.2)] {
                let scale = a.iter().fold(0f32, |m, v| m.max(v.abs()));
                let worst = a.iter().zip(b).fold(0f32, |m, (p, q)| m.max((p - q).abs()));
                assert!(
                    worst <= 1e-2 * scale,
                    "{name}, fast prefill plan: {what} differ by {worst:.2e} (largest value {scale:.2e})"
                );
            }
        }
        // Affine Q4: the plain Q4 kernels over its codes, then its offsets (`COp::QaFix`).
        let (m, _) = affine(nkv * hd, h, 64, &mut seed);
        let dev = be.upload(&WeightRef::Q4(&m), nkv * hd, h).expect("device weight");
        let mut g = Graph::new();
        let (x, y) = (g.buf(h), g.buf(nkv * hd));
        (g.input, g.hidden, g.n_hidden) = (x, y, nkv * hd);
        g.ops.push(Op::Linear {
            w: WeightRef::Q4(&m),
            dev: &dev,
            w2: None,
            n_out: nkv * hd,
            n_in: h,
            x,
            y,
            mode: LinMode::Store,
        });
        g.head_from = g.ops.len();
        assert!(decode::with_pf_exact(false, || be.build_plan_pf(&g, 2048)).is_some());
    }

    /// A quantized prompt with a live LoRA must stay on the device.
    /// The adapter copies the first 32 inputs across every output tile.
    #[test]
    fn quant_prefill_with_runtime_lora_tracks_strength() {
        use crate::gpu::decode::{DecodePlan, Graph, LinMode, Op, Slot, Step};
        use crate::lora::LoraAdapter;
        use crate::model::Lin;
        let Some(be) = backend() else { return };
        let (h, rank, t) = (1024usize, 32usize, 131usize);
        let zeros = vec![0u16; h * h];
        let input: Vec<_> = (0..t * h).map(|i| ((i * 83 % 127) as f32 - 63.) / 64.).collect();
        for mut lin in [Lin::q4(quantize_q4(&zeros, h, h)), Lin::q8(quantize_bf16(&zeros, h, h))] {
            let mut a = vec![0.; h * rank];
            let mut b = vec![0.; h * rank];
            for i in 0..rank {
                a[i * h + i] = 1.;
            }
            for i in 0..h {
                b[i * rank + i % rank] = 1.;
            }
            let mut ad = LoraAdapter::for_test(rank, 1., vec![("m".into(), a, b, h)]);
            ad.attach(&mut lin, "m", h, h, None, None).unwrap();
            let dev = be.upload(&lin.as_ref(), h, h).unwrap();
            let mut g = Graph::new();
            let (x, y) = (g.buf(h), g.buf(h));
            (g.input, g.hidden, g.n_hidden) = (x, y, h);
            g.ops.push(Op::Linear {
                w: lin.as_ref(),
                dev: &dev,
                w2: None,
                n_out: h,
                n_in: h,
                x,
                y,
                mode: LinMode::Store,
            });
            let (down, up) = g.lora_ops(&lin, x, y, None).unwrap().unwrap();
            g.ops.extend([down, up]);
            g.head_from = g.ops.len();
            let plan = decode::with_pf_exact(false, || be.build_plan_pf(&g, 256)).expect("quantized prompt with LoRA");
            for factor in [0.5f32, 0., -1.] {
                ad.set_strength(factor);
                let mut hidden = vec![f32::NAN; t * h];
                assert!(plan.step(
                    &mut Slot(None),
                    Step {
                        pos: 0,
                        t,
                        rope_cs: &[],
                        x: &input,
                        x2: &[],
                        kv: &mut [],
                        states: &mut [],
                        hidden: &mut hidden,
                        logits: None,
                        params: None,
                        capture: None,
                        scratch: false,
                        states_kept: false,
                    }
                ));
                for (row, src) in hidden.chunks_exact(h).zip(input.chunks_exact(h)) {
                    for (i, &v) in row.iter().enumerate() {
                        assert_eq!(v, factor * src[i % rank]);
                    }
                }
            }
        }
    }

    /// A model's GGUF device weights, its decode and prefill plans and a session's device state
    /// are freed with it. Check the driver's allocation IDs. Concurrent tests can change the
    /// card's free memory by more than a model and can reuse an address as soon as it is freed.
    #[test]
    fn ggml_weights_and_plans_are_freed_with_their_model() {
        use crate::ggml::{GgmlType, GgufMatrix, random_blocks};
        use crate::gpu::decode::{DecodePlan, Graph, LinMode, Op, Slot, Step};
        let Some(be) = backend() else { return };
        use dlsym::Bindings;
        type GetAttribute = unsafe extern "C" fn(*mut c_void, c_int, u64) -> c_int;
        // SAFETY: CUDA driver API signature with a CUdeviceptr and a C enum.
        let attr = unsafe { be.cu.library().get::<GetAttribute>("cuPointerGetAttribute") }.unwrap();
        let buffer_id = |ptr| {
            const CU_POINTER_ATTRIBUTE_BUFFER_ID: c_int = 7;
            const CUDA_ERROR_INVALID_VALUE: c_int = 1;
            let mut id = 0u64;
            // SAFETY: BUFFER_ID writes an unsigned long long. The driver validates the
            // address and assigns each allocation a unique ID for the process lifetime.
            match unsafe { attr.call((std::ptr::from_mut(&mut id).cast(), CU_POINTER_ATTRIBUTE_BUFFER_ID, ptr)) } {
                0 => Some(id),
                CUDA_ERROR_INVALID_VALUE => None,
                rc => panic!("cuPointerGetAttribute({ptr:#x}) returned {rc}"),
            }
        };
        let (h, inter) = (4096usize, 16384usize);
        let mut seed = 3u64;
        // 164 MB of weights: gate (Q8_0), up (Q4_K), down (Q6_K).
        let ms: Vec<GgufMatrix> = [(GgmlType::Q8_0, inter, h), (GgmlType::Q4_K, inter, h), (GgmlType::Q6_K, h, inter)]
            .iter()
            .map(|&(kind, n_out, n_in)| {
                let bytes = random_blocks(kind, n_out * n_in / kind.block_size(), &mut seed);
                let mut m = GgufMatrix::from_bytes(kind, &bytes, n_out, n_in).unwrap();
                m.set_factor(0.01).unwrap();
                m
            })
            .collect();
        let ones = vec![1f32; h];
        let xin: Vec<f32> = (0..16 * h).map(|_| rnd(&mut seed)).collect();
        let mut outs: Vec<Vec<f32>> = Vec::new();
        for load in 1..=2 {
            let devs: Vec<DeviceWeight> = ms
                .iter()
                .map(|m| be.upload(&WeightRef::Gguf(m), m.n_out, m.n_in).expect("device weight"))
                .collect();
            let mut g = Graph::new();
            let (x, hn, act, hidden) = (g.buf(h), g.buf(h), g.buf(inter), g.buf(h));
            (g.input, g.hidden, g.n_hidden) = (x, hidden, h);
            g.ops.push(Op::norm(x, hn, &ones, h, 1e-6));
            g.ops.push(Op::Linear {
                w: WeightRef::Gguf(&ms[0]),
                dev: &devs[0],
                w2: Some((WeightRef::Gguf(&ms[1]), &devs[1])),
                n_out: inter,
                n_in: h,
                x: hn,
                y: act,
                mode: LinMode::SiluPair,
            });
            g.ops.push(Op::Linear {
                w: WeightRef::Gguf(&ms[2]),
                dev: &devs[2],
                w2: None,
                n_out: h,
                n_in: inter,
                x: act,
                y: x,
                mode: LinMode::Add,
            });
            g.ops.push(Op::norm(x, hidden, &ones, h, 1e-6));
            g.head_from = g.ops.len();
            let one = decode::with_pf_exact(true, || be.build_plan(&g, 1)).expect("single-token plan");
            let pf = decode::with_pf_exact(true, || be.build_plan_pf(&g, 64)).expect("prefill plan");
            let mut slot = Slot(None);
            let mut hs = vec![0f32; 16 * h];
            let mut run = |plan: &dyn DecodePlan, t: usize| {
                assert!(plan.step(
                    &mut slot,
                    Step {
                        pos: 0,
                        t,
                        rope_cs: &[],
                        x: &xin[..t * h],
                        x2: &[],
                        kv: &mut [],
                        states: &mut [],
                        hidden: &mut hs[..t * h],
                        logits: None,
                        params: None,
                        capture: None,
                        scratch: true,
                        states_kept: false,
                    },
                ));
                hs[..t * h].to_vec()
            };
            let a = run(&one, 1);
            let b = run(&pf, 16);
            assert!(a.iter().all(|v| v.is_finite()) && a.iter().any(|&v| v != 0.0));
            let worst = a.iter().zip(&b).fold(0f32, |m, (p, q)| m.max((p - q).abs()));
            assert!(worst < 1e-3, "prefill and single-token steps differ by {worst:.2e}");
            let mut ptrs = decode::test_allocations(&[&one, &pf], &slot);
            assert!(ptrs.len() >= 4, "each plan owns an arena and constants");
            ptrs.extend(devs.iter().map(|w| w.downcast_ref::<CudaWeightBox>().unwrap().0.data));
            let live: Vec<_> = ptrs.into_iter().map(|p| (p, buffer_id(p).expect("live allocation"))).collect();
            outs.push(a);
            drop(slot);
            drop(pf);
            drop(one);
            drop(g);
            drop(devs);
            for (ptr, id) in live {
                assert_ne!(buffer_id(ptr), Some(id), "allocation {id} at {ptr:#x} survived unload {load}");
            }
        }
        assert!(
            outs[0].iter().zip(&outs[1]).all(|(p, q)| p.to_bits() == q.to_bits()),
            "the reloaded model's results differ"
        );
    }

    /// The one-token int8 matvecs of Muse Glimmer's shapes (`mvq_K` on 6656 x 19968, 6656 x 4096,
    /// 4096 x 6656 and the head's 202048 x 6656, `mvqpq_K` on the 19968 x 6656 gate / up pair),
    /// GB/s of weights read, over copies of the matrices that the L2 cache cannot hold.
    /// `BENCH_KINDS` (ggml ids, default Q4_K, Q6_K, Q8_0), `BENCH_DEFS`: kernel variants'
    /// definitions, `|` apart (`OXINFER_GGML_CU`: the kernels from a file).
    /// `cargo test --profile ci --lib glimmer_mv_bench -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn glimmer_mv_bench() {
        use crate::ggml::{GgmlType, GgufMatrix, random_blocks};
        let Some(be) = backend() else { return };
        assert!(be.bind());
        let kinds: Vec<u32> = std::env::var("BENCH_KINDS")
            .map(|v| v.split(',').map(|k| k.parse().unwrap()).collect())
            .unwrap_or_else(|_| vec![12, 14, 8]);
        let defs: Vec<String> = std::env::var("BENCH_DEFS")
            .map(|v| v.split('|').map(|d| d.replace("\\n", "\n")).collect())
            .unwrap_or_else(|_| vec![String::new()]);
        let sync = || assert_eq!(unsafe { be.cu.cuCtxSynchronize() }, 0);
        let mut seed = 5;
        // (`BENCH_SHAPES`: `OUTxIN` or `OUTxINp` for a pair, comma-separated.)
        let shapes: Vec<(usize, usize, bool)> = std::env::var("BENCH_SHAPES")
            .map(|v| {
                v.split(',')
                    .map(|s| {
                        let (a, b) = s.split_once('x').unwrap();
                        (a.parse().unwrap(), b.trim_end_matches('p').parse().unwrap(), b.ends_with('p'))
                    })
                    .collect()
            })
            .unwrap_or_else(|_| {
                vec![
                    (19968, 6656, true),
                    (6656, 19968, false),
                    (6656, 4096, false),
                    (4096, 6656, false),
                    (202048, 6656, false),
                ]
            });
        for id in kinds {
            let kind = GgmlType::from_id(id).unwrap();
            for (n_out, n_in, pair) in shapes.iter().copied() {
                let bytes = random_blocks(kind, n_out * n_in / kind.block_size(), &mut seed);
                let per = bytes.len() * if pair { 2 } else { 1 };
                let copies = 600_000_000usize.div_ceil(per).clamp(1, 64) * if pair { 2 } else { 1 };
                let m = GgufMatrix::from_bytes(kind, &bytes, n_out, n_in).unwrap();
                let cws: Vec<_> = (0..copies).map(|_| be.upload_weight(&WeightRef::Gguf(&m)).unwrap()).collect();
                let ws: Vec<Wg> = cws.iter().map(|c| Wg::of(c).unwrap().1).collect();
                let x: Vec<f32> = (0..n_in).map(|_| rnd(&mut seed)).collect();
                let dx = be.upload_bytes(x.as_ptr() as *const u8, x.len() * 4).unwrap();
                let (mut dy, mut xq, mut xd, mut oq, mut od) = (0u64, 0u64, 0u64, 0u64, 0u64);
                for (b, n) in [
                    (&mut dy, n_out * 4),
                    (&mut xq, n_in),
                    (&mut xd, n_in / 32 * 8),
                    (&mut oq, n_out),
                    (&mut od, n_out / 32 * 8),
                ] {
                    assert_eq!(unsafe { be.cu.cuMemAlloc_v2(b, n) }, 0);
                }
                let (ni, no, zero) = (n_in as u32, n_out as u32, 0u32);
                let mut line = format!("{kind} {n_out} x {n_in}{}:", if pair { " pair" } else { "" });
                let mut first: Option<Vec<f32>> = None;
                for d in &defs {
                    let k = be.gg_compile_id(id, &kind.to_string(), 0, true, d).unwrap();
                    // (A variant's rows a warp and threads a block: `MVQ_ROWS n`, `//THREADS n`.)
                    let num = |key: &str, or: u32| {
                        d.split(key)
                            .nth(1)
                            .and_then(|s| s.split_whitespace().next()?.parse().ok())
                            .unwrap_or(or)
                    };
                    let (rows, threads) = (num("MVQ_ROWS ", 1), num("//THREADS ", k.mv_threads));
                    let mut a = [
                        &dx as *const _ as *mut c_void,
                        &ni as *const _ as *mut c_void,
                        &ni as *const _ as *mut c_void,
                        &xq as *const _ as *mut c_void,
                        &xd as *const _ as *mut c_void,
                    ];
                    assert!(be.launch(k.dq8_x, ((ni / 32).div_ceil(8), 1), 256, &mut a));
                    let run = |i: usize| {
                        if pair {
                            let (w, w2) = (&ws[2 * (i % (copies / 2))], &ws[2 * (i % (copies / 2)) + 1]);
                            let mut a = [
                                w as *const _ as *mut c_void,
                                w2 as *const _ as *mut c_void,
                                &xq as *const _ as *mut c_void,
                                &xd as *const _ as *mut c_void,
                                &dy as *const _ as *mut c_void,
                                &ni as *const _ as *mut c_void,
                                &no as *const _ as *mut c_void,
                                &no as *const _ as *mut c_void,
                                &zero as *const _ as *mut c_void,
                                &oq as *const _ as *mut c_void,
                                &od as *const _ as *mut c_void,
                            ];
                            // (`//PAIR mvqp`: the pair without its rounding, `threads` a block.)
                            if d.contains("//PAIR mvqp") {
                                assert!(be.launch(k.mvqp, (no.div_ceil(threads / 32 * rows), 1), threads, &mut a[..9]));
                            } else {
                                assert!(be.launch(k.mvqpq, (no.div_ceil(32), 1), 256, &mut a));
                            }
                        } else {
                            let w = &ws[i % copies];
                            let mut a = [
                                w as *const _ as *mut c_void,
                                &xq as *const _ as *mut c_void,
                                &xd as *const _ as *mut c_void,
                                &dy as *const _ as *mut c_void,
                                &ni as *const _ as *mut c_void,
                                &no as *const _ as *mut c_void,
                                &no as *const _ as *mut c_void,
                                &zero as *const _ as *mut c_void,
                            ];
                            assert!(be.launch(k.mvq, (no.div_ceil(threads / 32 * rows), 1), threads, &mut a));
                        }
                    };
                    let n = 40usize.max(copies);
                    let mut best = f64::MAX;
                    for _ in 0..5 {
                        sync();
                        let t0 = Instant::now();
                        for i in 0..n {
                            run(i);
                        }
                        sync();
                        best = best.min(t0.elapsed().as_secs_f64() / n as f64);
                    }
                    let mut y = vec![0f32; n_out];
                    unsafe { be.cu.cuMemcpyDtoH_v2(y.as_mut_ptr() as *mut c_void, dy, n_out * 4) };
                    let same = match &first {
                        None => {
                            first = Some(y);
                            ""
                        }
                        Some(f) if f.iter().zip(&y).all(|(a, b)| a.to_bits() == b.to_bits()) => " =",
                        Some(_) => " DIFFERENT",
                    };
                    line += &format!(" {:.1} us ({:.0} GB/s){same};", best * 1e6, per as f64 / best / 1e9);
                }
                eprintln!("{line}");
                for c in &cws {
                    be.free_weight(c);
                }
                unsafe {
                    for b in [dx, dy, xq, xd, oq, od] {
                        be.cu.cuMemFree_v2(b);
                    }
                }
            }
        }
    }

    /// The affine Q4 matvecs of decode plans on int8 rows of x (`dq8a_x`, `dmvq*_q4a` in
    /// `cuda_decode.cu`, `COp::Mq4a`): `dq8a_x`'s bytes and scales are the CPU's `quantize_act`
    /// ones and its sums the blocks' sums within rounding; each result is the f64 product of the
    /// matrix's codes over those integers plus its offsets over x's sums; the sweeps over several
    /// tokens give each token its grid row's bits (single matvecs storing and adding, pairs).
    #[test]
    fn q4a_int8_matvecs_match_definition() {
        let Some(be) = backend() else { return };
        assert!(be.bind());
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Dw {
            q: u64,
            s: u64,
            o: u64,
            gpr: u32,
            gk: u32,
        }
        let (n_out, n_in, t, group) = (100usize, 512usize, 11usize, 128usize);
        let mut seed = 17;
        let mats: Vec<(crate::quant::Q4Matrix, Vec<f32>)> = (0..2)
            .map(|_| {
                let packed: Vec<u8> = (0..n_out * n_in / 2).map(|_| (rnd(&mut seed) * 1e4) as i64 as u8).collect();
                let h = |v: f32| half::f16::from_f32(v).to_bits();
                let scales: Vec<u16> = (0..n_out * n_in / group).map(|_| h(0.01 + rnd(&mut seed).abs() * 0.02)).collect();
                let offs: Vec<u16> = (0..n_out * n_in / group).map(|_| h(rnd(&mut seed) * 4.0)).collect();
                let m = crate::quant::from_packed_q4(&packed, &scales, &offs, n_out, n_in, group);
                let mut dense = vec![0f32; n_out * n_in];
                crate::quant::dequantize_rows_q4(&m, 0, n_out, &mut dense);
                (m, dense)
            })
            .collect();
        let cws: Vec<CudaWeight> = mats.iter().map(|(m, _)| be.upload_weight(&WeightRef::Q4(m)).unwrap()).collect();
        let dw = |c: &CudaWeight| Dw {
            q: c.data,
            s: c.scales,
            o: c.offsets,
            gpr: c.gpr,
            gk: c.gk,
        };
        let (w, w2) = (dw(&cws[0]), dw(&cws[1]));
        let x: Vec<f32> = (0..t * n_in).map(|_| rnd(&mut seed) * 2.0).collect();
        let y0: Vec<f32> = (0..t * n_out).map(|_| rnd(&mut seed)).collect();
        let dx = be.upload_bytes(x.as_ptr() as *const u8, x.len() * 4).unwrap();
        let (mut dy, mut xq, mut xd) = (0u64, 0u64, 0u64);
        assert_eq!(unsafe { be.cu.cuMemAlloc_v2(&mut dy, t * n_out * 4) }, 0);
        assert_eq!(unsafe { be.cu.cuMemAlloc_v2(&mut xq, 3 * t * n_in) }, 0);
        assert_eq!(unsafe { be.cu.cuMemAlloc_v2(&mut xd, 3 * t * n_in / 32 * 8) }, 0);
        let f = |n: &str| be.func(n).unwrap_or_else(|| panic!("no {n}"));
        let (ni, no, ys) = (n_in as u32, n_out as u32, n_out as u32);
        let (qs, ds) = ((t * n_in) as u64, (t * n_in / 32) as u64);
        for np in [1u32, 2] {
            let mut a = [
                &dx as *const _ as *mut c_void,
                &ni as *const _ as *mut c_void,
                &ni as *const _ as *mut c_void,
                &xq as *const _ as *mut c_void,
                &xd as *const _ as *mut c_void,
                &np as *const _ as *mut c_void,
                &qs as *const _ as *mut c_void,
                &ds as *const _ as *mut c_void,
            ];
            assert!(be.launch(f("dq8a_x"), ((ni / 32).div_ceil(8), t as u32), 256, &mut a));
            let qa = crate::quant::quantize_act(&x, t, n_in);
            let nb = n_in / 32;
            let mut gq = vec![0i8; t * n_in];
            let mut gd = vec![0f32; 2 * t * nb];
            assert_eq!(unsafe { be.cu.cuMemcpyDtoH_v2(gq.as_mut_ptr() as *mut c_void, xq, gq.len()) }, 0);
            assert!(be.dtoh(&mut gd, xd));
            assert_eq!(gq, qa.q, "dq8a_x's bytes");
            for i in 0..t * nb {
                assert_eq!(gd[2 * i].to_bits(), qa.scales[i].to_bits(), "dq8a_x's scale {i}");
                assert!(
                    (gd[2 * i + 1] - qa.fsums[i]).abs() <= 1e-5 * (1.0 + qa.fsums[i].abs()),
                    "dq8a_x's sum {i}"
                );
            }
            // The definition: (q - 8) d over the integers, the offsets over the exact sums.
            let reference = |m: &crate::quant::Q4Matrix, dense: &[f32], j: usize, o: usize| -> (f64, f64) {
                let offs = m.offsets.as_ref().unwrap();
                let (mut r, mut mag) = (0f64, 0f64);
                for b in 0..nb {
                    let mo = half::bf16::from_bits(offs.v[o * (n_in / group) + b * 32 / group]).to_f32() as f64;
                    for i in 0..32 {
                        let k = b * 32 + i;
                        let code = dense[o * n_in + k] as f64 - mo;
                        // (Two planes: x's own value, within their rounding.)
                        let xi = if np == 1 {
                            qa.q[j * n_in + k] as f64 * qa.scales[j * nb + b] as f64
                        } else {
                            x[j * n_in + k] as f64
                        };
                        r += code * xi + mo * x[j * n_in + k] as f64;
                        mag += (code * xi).abs() + (mo * x[j * n_in + k] as f64).abs();
                    }
                }
                (r, mag)
            };
            let run = |name: &str, pair: bool, sweep: bool, mode: u32| -> Vec<f32> {
                assert!(be.htod(dy, &y0));
                let step = if sweep { MVQT as usize } else { t };
                for j0 in (0..t).step_by(step) {
                    let nt = if sweep { (t - j0).min(MVQT as usize) as u32 } else { 1 };
                    let (xq, xd, y) = (xq + (j0 * n_in) as u64, xd + (j0 * nb * 8) as u64, dy + (j0 * n_out * 4) as u64);
                    let mut a = [
                        &w as *const _ as *mut c_void,
                        &w2 as *const _ as *mut c_void,
                        &xq as *const _ as *mut c_void,
                        &xd as *const _ as *mut c_void,
                        &y as *const _ as *mut c_void,
                        &ni as *const _ as *mut c_void,
                        &no as *const _ as *mut c_void,
                        &ys as *const _ as *mut c_void,
                        &mode as *const _ as *mut c_void,
                        &nt as *const _ as *mut c_void,
                        &np as *const _ as *mut c_void,
                        &qs as *const _ as *mut c_void,
                        &ds as *const _ as *mut c_void,
                    ];
                    let rows = 8 * if sweep { 2 } else { super::decode::q4a1_rows() };
                    assert!(be.launch(f(name), (no.div_ceil(rows), if sweep { 1 } else { t as u32 }), 256, &mut a));
                }
                let _ = pair;
                let mut y = vec![0f32; t * n_out];
                assert!(be.dtoh(&mut y, dy));
                y
            };
            for mode in 0u32..2 {
                let (g, s) = (run("dmvq_q4a", false, false, mode), run("dmvqt_q4a", false, true, mode));
                let n = g.iter().zip(&s).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                assert_eq!(n, 0, "dmvq_q4a mode {mode}: {n} values of the sweep differ from the grid rows'");
                let worst = (0..t * n_out)
                    .map(|i| {
                        let (r, m) = reference(&mats[0].0, &mats[0].1, i / n_out, i % n_out);
                        let r = r + if mode == 1 { y0[i] as f64 } else { 0.0 };
                        (g[i] as f64 - r).abs() / (m + 1e-3)
                    })
                    .fold(0f64, f64::max);
                let tol = if np == 1 { 2e-6 } else { 1e-4 };
                assert!(worst < tol, "dmvq_q4a np {np} mode {mode}: {worst:.2e} of the summed magnitudes");
            }
            let (g, s) = (run("dmvqp_q4a", true, false, 2), run("dmvqpt_q4a", true, true, 2));
            let n = g.iter().zip(&s).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            assert_eq!(n, 0, "dmvqp_q4a: {n} values of the sweep differ from the grid rows'");
            for i in 0..t * n_out {
                let gt = reference(&mats[0].0, &mats[0].1, i / n_out, i % n_out).0 as f32;
                let ut = reference(&mats[1].0, &mats[1].1, i / n_out, i % n_out).0 as f32;
                let r = gt / (1.0 + (-gt).exp()) * ut;
                assert!(
                    (g[i] - r).abs() <= 2e-3 * (1.0 + r.abs()),
                    "dmvqp_q4a np {np} value {i}: {} for {r}",
                    g[i]
                );
            }
        }
        for c in &cws {
            be.free_weight(c);
        }
        unsafe {
            for b in [dx, dy, xq, xd] {
                be.cu.cuMemFree_v2(b);
            }
        }
    }

    /// Launches an `mvf4*` kernel of `k` (`which`: 0 `mvf4`, 1 `mvf4p`, 2 `mvf4t`, 3 `mvf4pt`) over
    /// `t` rows of `df4_x` at (xq, xd) into y (rows `ys` floats apart): a grid row per token, or
    /// sweeps of up to `MVQT` tokens.
    #[allow(clippy::too_many_arguments)]
    fn f4_launch(
        be: &CudaBackend,
        k: &GgKernels,
        which: usize,
        w: &Wg,
        w2: &Wg,
        xq: u64,
        xd: u64,
        y: u64,
        n_in: u32,
        n_out: u32,
        ys: u32,
        mode: u32,
        t: u32,
    ) {
        let (pair, sweep) = (which % 2 == 1, which >= 2);
        let step = if sweep { MVQT } else { t };
        for j0 in (0..t).step_by(step as usize) {
            let nt = if sweep { (t - j0).min(MVQT) } else { 1 };
            let (xq, xd, y) = (
                xq + 2 * (j0 * n_in) as u64,
                xd + (j0 * (n_in / 32) * 8) as u64,
                y + 4 * (j0 * ys) as u64,
            );
            let mut a = vec![w as *const _ as *mut c_void];
            if pair {
                a.push(w2 as *const _ as *mut c_void);
            }
            a.extend([
                &xq as *const _ as *mut c_void,
                &xd as *const _ as *mut c_void,
                &y as *const _ as *mut c_void,
                &n_in as *const _ as *mut c_void,
                &n_out as *const _ as *mut c_void,
                &ys as *const _ as *mut c_void,
                &mode as *const _ as *mut c_void,
                &nt as *const _ as *mut c_void,
            ]);
            let rows = k.mv_threads / 32
                * if !sweep {
                    1
                } else if pair {
                    f4t_rows().1
                } else {
                    f4t_rows().0
                };
            let grid = (n_out.div_ceil(rows), if sweep { 1 } else { t });
            assert!(be.launch(k.mvf4[which], grid, k.mv_threads, &mut a));
        }
    }

    /// A wide NVFP4 down projection split both between and within
    /// stream-K tiles. Unit scales and signed unit inputs keep every
    /// sum exact, so all assignments must match an unsplit product.
    #[test]
    fn nvfp4_wide_stream_k_matches_whole_tiles() {
        use crate::ggml::{GgmlType, GgufMatrix, random_blocks};
        let Some(be) = backend() else { return };
        let (n, rows, tokens) = (16448usize, 145usize, 525usize);
        let mut seed = 59;
        let mut bytes = random_blocks(GgmlType::NVFP4, rows * n / 64, &mut seed);
        for b in bytes.as_chunks_mut::<36>().0 {
            b[..4].fill(0x38);
        }
        let m = GgufMatrix::from_bytes(GgmlType::NVFP4, &bytes, rows, n).unwrap();
        let cw = be.upload_weight(&WeightRef::Gguf(&m)).unwrap();
        let (k, w) = Wg::of(&cw).unwrap();
        let x: Vec<u16> = (0..n * tokens)
            .map(|_| half::f16::from_f32(rnd(&mut seed).signum()).to_bits())
            .collect();
        let xh = be.upload_bytes(x.as_ptr().cast(), 2 * x.len()).unwrap();
        let init = vec![1f32; rows * tokens];
        let y = be.upload_bytes(init.as_ptr().cast(), 4 * init.len()).unwrap();
        let p = GemmH {
            xh,
            y,
            n_in: n as u32,
            n_out: rows as u32,
            rows: tokens as u32,
            xs: n as u32,
            ys: rows as u32,
            mode: 1,
        };
        let mut args = [&w as *const _ as *mut c_void, &p as *const _ as *mut c_void];
        let mut want = init.clone();
        assert!(be.launch(k.gemmh, (2, 5), 256, &mut args));
        assert!(be.dtoh(&mut want, y));
        let (bm, bn) = (256u32, 128u32);
        for g in [1u32, 4, 7] {
            let mut fix = 0u64;
            assert_eq!(unsafe { be.cu.cuMemAlloc_v2(&mut fix, (g * bm * bn) as usize * 4) }, 0);
            assert!(be.htod(y, &init));
            let mut a = [args[0], args[1], &fix as *const _ as *mut c_void];
            assert!(be.launch_shm(k.gemmhk2, (g, 1, 1), 256, GEMMHK2_SHMEM, &mut a));
            let mut f = [args[1], a[2], &bm as *const _ as *mut c_void, &bn as *const _ as *mut c_void];
            assert!(be.launch(k.gemmhk_fix, (g, bm * bn / 1024), 256, &mut f));
            let mut got = vec![f32::NAN; want.len()];
            assert!(be.dtoh(&mut got, y));
            for (i, (&a, &b)) in got.iter().zip(&want).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "grid {g}, index {i}: {a} vs {b}");
            }
            mem_free(&be.cu, fix);
        }
        be.free_weight(&cw);
        mem_free(&be.cu, xh);
        mem_free(&be.cu, y);
    }

    /// Multiplying by the identity exposes the half GEMM's exact
    /// weight values. Exercise every code with all 256 scale bytes.
    #[test]
    fn nvfp4_half_gemm_reads_every_code_and_scale() {
        use crate::ggml::{GgmlType, GgufMatrix};
        let Some(be) = backend() else { return };
        let (n, rows) = (64usize, 256usize);
        let mut data = vec![0u8; rows * 36];
        for (r, block) in data.as_chunks_mut::<36>().0.iter_mut().enumerate() {
            for s in 0..4 {
                block[s] = (r + 19 * s) as u8;
                for j in 0..8 {
                    let code = (j + 4 * s) as u8;
                    block[4 + 8 * s + j] = (code & 15) | ((code + 8) << 4);
                }
            }
        }
        let m = GgufMatrix::from_bytes(GgmlType::NVFP4, &data, rows, n).unwrap();
        let mut dense = vec![0f32; rows * n];
        m.dequantize_rows(0, rows, &mut dense);
        let cw = be.upload_weight(&WeightRef::Gguf(&m)).unwrap();
        let (k, w) = Wg::of(&cw).unwrap();
        let mut identity = vec![0u16; n * n];
        for i in 0..n {
            identity[i * n + i] = half::f16::ONE.to_bits();
        }
        let xh = be.upload_bytes(identity.as_ptr().cast(), 2 * n * n).unwrap();
        let mut result = vec![f32::NAN; n * rows];
        let y = be.upload_bytes(result.as_ptr().cast(), 4 * result.len()).unwrap();
        let p = GemmH {
            xh,
            y,
            n_in: n as u32,
            n_out: rows as u32,
            rows: n as u32,
            xs: n as u32,
            ys: rows as u32,
            mode: 0,
        };
        let mut args = [&w as *const _ as *mut c_void, &p as *const _ as *mut c_void];
        assert!(be.launch(k.gemmh, (2, 1), 256, &mut args));
        assert!(be.dtoh(&mut result, y));
        for r in 0..rows {
            for i in 0..n {
                let want = 0.0 + dense[r * n + i];
                assert_eq!(result[i * rows + r].to_bits(), want.to_bits(), "row {r}, column {i}");
            }
        }
        be.free_weight(&cw);
        mem_free(&be.cu, xh);
        mem_free(&be.cu, y);
    }

    /// The NVFP4 matvecs over an MLP's quantized inputs as exact integers (`df4_x`, `mvf4*_K`):
    /// `df4_x`'s integers times their powers of two are the quantizer's values bit for bit; the
    /// sweeps over several tokens give each token its grid row's bits (single matvecs storing
    /// and adding, gate / up pairs, with and without a factor on the sums); and every result is
    /// the f64 product of the weights and those values within one rounding a block.
    #[test]
    fn nvfp4_f4_rows_match_definition() {
        use crate::ggml::{GgmlType, GgufMatrix, random_blocks};
        let Some(be) = backend() else { return };
        assert!(be.bind());
        // 100 rows: partial blocks of every rows a warp; 11 tokens: a sweep and a partial one.
        let (n_out, n_in, t) = (100usize, 1024usize, 11usize);
        let mut seed = 91;
        let mut x: Vec<f32> = (0..t * n_in).map(|_| rnd(&mut seed) * 3.0).collect();
        // (A 16 of zeros, one of a single value, one of tiny values.)
        x[32..48].fill(0.0);
        x[64..80].fill(0.0);
        x[70] = -1.25;
        for v in &mut x[n_in..n_in + 16] {
            *v *= 1e-30;
        }
        crate::glimmer::nvfp4_act(&mut x, n_in, 0.0015);
        let y0: Vec<f32> = (0..t * n_out).map(|_| rnd(&mut seed)).collect();
        let dx = be.upload_bytes(x.as_ptr() as *const u8, x.len() * 4).unwrap();
        let (mut dy, mut xq, mut xd) = (0u64, 0u64, 0u64);
        assert_eq!(unsafe { be.cu.cuMemAlloc_v2(&mut dy, t * n_out * 4) }, 0);
        assert_eq!(unsafe { be.cu.cuMemAlloc_v2(&mut xq, 2 * t * n_in) }, 0);
        assert_eq!(unsafe { be.cu.cuMemAlloc_v2(&mut xd, t * n_in / 32 * 8) }, 0);
        let kind = GgmlType::NVFP4;
        let mats: Vec<(GgufMatrix, Vec<f32>)> = (0..2)
            .map(|i| {
                let bytes = random_blocks(kind, n_out * n_in / kind.block_size(), &mut seed);
                let mut m = GgufMatrix::from_bytes(kind, &bytes, n_out, n_in).unwrap();
                if i == 1 {
                    m.set_factor(1.9).unwrap();
                }
                let mut dense = vec![0f32; n_out * n_in];
                m.dequantize_rows(0, n_out, &mut dense);
                (m, dense)
            })
            .collect();
        let cws: Vec<CudaWeight> = mats.iter().map(|(m, _)| be.upload_weight(&WeightRef::Gguf(m)).unwrap()).collect();
        let (k, w) = Wg::of(&cws[0]).unwrap();
        let w2 = Wg::of(&cws[1]).unwrap().1;
        assert!(!k.df4_x.is_null() && k.mvf4.iter().all(|f| !f.is_null()), "no F4 kernels");
        let (ni, no, ysu) = (n_in as u32, n_out as u32, n_out as u32);
        let mut a = [
            &dx as *const _ as *mut c_void,
            &ni as *const _ as *mut c_void,
            &ni as *const _ as *mut c_void,
            &xq as *const _ as *mut c_void,
            &xd as *const _ as *mut c_void,
        ];
        assert!(be.launch(k.df4_x, ((ni / 32).div_ceil(8), t as u32), 256, &mut a));
        let mut gq = vec![0i16; t * n_in];
        let mut gd = vec![0f32; t * n_in / 16];
        assert_eq!(
            unsafe { be.cu.cuMemcpyDtoH_v2(gq.as_mut_ptr() as *mut c_void, xq, 2 * gq.len()) },
            0
        );
        assert!(be.dtoh(&mut gd, xd));
        for i in 0..t * n_in {
            let v = gq[i] as f32 * gd[i / 16];
            assert!(
                v.to_bits() == x[i].to_bits() || (v == 0.0 && x[i] == 0.0),
                "value {i}: {} for {}",
                v,
                x[i]
            );
            assert!(gq[i].unsigned_abs() < 4096, "value {i}: integer {}", gq[i]);
        }
        let dot = |d: &[f32], j: usize, o: usize| -> (f64, f64) {
            let (r, xr) = (&d[o * n_in..(o + 1) * n_in], &x[j * n_in..(j + 1) * n_in]);
            (
                r.iter().zip(xr).map(|(&a, &b)| a as f64 * b as f64).sum(),
                r.iter().zip(xr).map(|(&a, &b)| (a as f64 * b as f64).abs()).sum(),
            )
        };
        let run = |which: usize, mode: u32, wa: &Wg| -> Vec<f32> {
            assert!(be.htod(dy, &y0));
            f4_launch(&be, &k, which, wa, &w2, xq, xd, dy, ni, no, ysu, mode, t as u32);
            let mut y = vec![0f32; t * n_out];
            assert!(be.dtoh(&mut y, dy));
            y
        };
        let w1 = Wg::of(&cws[1]).unwrap().1;
        for (wa, dense, what) in [(&w, &mats[0].1, ""), (&w1, &mats[1].1, ", factor")] {
            for mode in 0u32..2 {
                let (g, s) = (run(0, mode, wa), run(2, mode, wa));
                let n = g.iter().zip(&s).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                assert_eq!(n, 0, "mvf4{what} mode {mode}: {n} values of the sweep differ from the grid rows'");
                let worst = (0..t * n_out)
                    .map(|i| {
                        let (r, m) = dot(dense, i / n_out, i % n_out);
                        let r = r + if mode == 1 { y0[i] as f64 } else { 0.0 };
                        (g[i] as f64 - r).abs() / (m + 1e-3)
                    })
                    .fold(0f64, f64::max);
                assert!(worst < 5e-7, "mvf4{what} mode {mode}: {worst:.2e} of the summed magnitudes");
            }
        }
        for gelu in 0u32..2 {
            let (g, s) = (run(1, gelu, &w), run(3, gelu, &w));
            let n = g.iter().zip(&s).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            assert_eq!(n, 0, "mvf4p gelu {gelu}: {n} values of the sweep differ from the grid rows'");
            for i in 0..t * n_out {
                let (gt, ut) = (
                    dot(&mats[0].1, i / n_out, i % n_out).0 as f32,
                    dot(&mats[1].1, i / n_out, i % n_out).0 as f32,
                );
                let act = if gelu == 1 {
                    let c = 0.797_884_6 * (gt + 0.044715 * gt * gt * gt);
                    gt / (1.0 + (-2.0 * c).exp())
                } else {
                    gt / (1.0 + (-gt).exp())
                };
                let r = act * ut;
                assert!(
                    (g[i] - r).abs() <= 1e-4 * (1.0 + r.abs()),
                    "mvf4p gelu {gelu} value {i}: {} for {r}",
                    g[i]
                );
            }
        }
        for c in &cws {
            be.free_weight(c);
        }
        unsafe {
            for b in [dx, dy, xq, xd] {
                be.cu.cuMemFree_v2(b);
            }
        }
    }

    /// NVFP4's sweeps over rows in planes (`dq8_p`; `mvqst_40`, `mvq3st_40`, on the tensor cores
    /// unless `OXINFER_CUDA_PLANES_MMA=0`) give every token the bits of a grid row per token
    /// (`mvqs_40`, `mvq3s_40`), in 1 to 3 planes, storing and adding, with a factor, over rows that
    /// leave partial warps and a partial chunk of 32 blocks.
    #[test]
    fn nvfp4_plane_sweeps_match_rows() {
        let Some(be) = backend() else { return };
        assert!(be.bind());
        // (Rows of 1280 values are 16-byte aligned, for the tensor-core sweeps; of 1088 they are
        // not, and take the plain sweep in the same blocks.)
        for n_in in [1280usize, 1088, 4096, 6656] {
            plane_sweeps(&be, crate::ggml::GgmlType::NVFP4, n_in, if n_in == 6656 { 15 } else { 11 });
        }
    }

    /// The GB10 Q8_0 specializations give the grid rows' bits, including
    /// the last partial group of rows and the last unpaired token.
    #[test]
    fn gb10_q8_plane_sweeps_match_rows() {
        let Some(be) = backend() else { return };
        if be.sm != (12, 1) || !be.integrated {
            return;
        }
        assert!(be.bind());
        // Full and partial tiles, including a tail after a full sweep.
        for (n_in, t) in [
            (256, 11),
            (512, 11),
            (1024, 9),
            (2048, 15),
            (3072, 16),
            (4096, 23),
            (8192, 11),
            (1024, 17),
            (2048, 24),
            (3072, 25),
            (4096, 31),
            (2048, 32),
            (4096, 39),
        ] {
            plane_sweeps(&be, crate::ggml::GgmlType::Q8_0, n_in, t);
        }
    }

    #[test]
    fn gb10_k_plane_sweeps_match_rows() {
        use crate::ggml::GgmlType::*;
        let Some(be) = backend() else { return };
        if be.sm != (12, 1) || !be.integrated {
            return;
        }
        assert!(be.bind());
        for kind in [Q4_K, Q5_K, IQ4_XS] {
            for (n_in, t) in [(1536, 11), (2048, 8), (2048, 9), (2048, 16), (4096, 17), (2048, 32), (3072, 39)] {
                plane_sweeps(&be, kind, n_in, t);
            }
        }
    }

    fn plane_sweeps(be: &CudaBackend, kind: crate::ggml::GgmlType, n_in: usize, t: usize) {
        use crate::ggml::{GgmlType, GgufMatrix, random_blocks};
        let ns = [100usize, 24, 40];
        let mut seed = 17;
        let mut x: Vec<f32> = (0..t * n_in).map(|_| rnd(&mut seed) * 3.0).collect();
        // (Blocks of zeros, of tiny and of large values.)
        x[32..64].fill(0.0);
        for v in &mut x[n_in..n_in + 32] {
            *v *= 1e-6;
        }
        for v in &mut x[2 * n_in + 64..2 * n_in + 96] {
            *v *= 1e4;
        }
        let short = kind == GgmlType::Q8_0 && matches!(n_in, 256 | 512);
        let pairs = kind == GgmlType::Q8_0 && n_in == 8192;
        let cws: Vec<CudaWeight> = ns
            .iter()
            .enumerate()
            .map(|(i, &n)| {
                let bytes = random_blocks(kind, n * n_in / kind.block_size(), &mut seed);
                let mut m = GgufMatrix::from_bytes(kind, &bytes, n, n_in).unwrap();
                if i == 1 || kind == GgmlType::Q8_0 {
                    m.set_factor(1.9).unwrap();
                }
                be.upload_weight(&WeightRef::Gguf(&m)).unwrap()
            })
            .collect();
        let (k, _) = Wg::of(&cws[0]).unwrap();
        let ws: Vec<Wg> = cws.iter().map(|c| Wg::of(c).unwrap().1).collect();
        assert!(!k.dq8_p.is_null() && !k.mvqs.is_null() && !k.mvqst.is_null() && !k.mvq3s.is_null() && !k.mvq3st.is_null());
        assert!(!short || !k.mvqs_short.is_null());
        assert!(!pairs || (!k.mvq3s2.is_null() && !k.mvq3s4.is_null()));
        if n_in == 2048 && k.mvqst_mma > 0 && k.mvqst_mma <= MVQT {
            assert!(!k.mvqsm.is_null() && !k.mvq3sm.is_null());
            assert_eq!(k.mvqst_pick(MVQT, 3, 2048, &ws).0, k.mvq3sm);
            assert_eq!(k.mvqst_pick(MVQT, 2, 2048, &ws).0, k.mvq3st);
            let mut offset = ws[0];
            offset.q += 8;
            assert_eq!(k.mvqst_pick(MVQT, 3, 2048, &[offset]).0, k.mvqst);
            assert_eq!(k.mvqst_step(15, 3, 2048, &[offset]), MVQT);
            assert_eq!(k.mvqst_step(16, 2, 2048, &ws), MVQT);
            assert_eq!(k.mvqst_step(15, 3, 2048, &ws), 16);
            assert_eq!(k.mvqst_step(16, 3, 2048, &ws[..1]), 16);
            assert_eq!(k.mvqst_step(32, 3, 2048, &[offset]), MVQT);
            assert_eq!(k.mvqst_step(32, 2, 2048, &ws), MVQT);
            assert_eq!(k.mvqst_step(17, 3, 2048, &ws), 32);
            assert_eq!(k.mvqst_step(32, 3, 2048, &ws[..1]), 32);
            assert_eq!(k.mvqst_pick(17, 3, 2048, &ws).0, k.mvq3sm32);
            assert_eq!(k.mvqst_pick(32, 3, 2048, &ws[..1]).0, k.mvqsm32);
        }
        let ys = 128u32;
        let y0: Vec<f32> = (0..3 * t * ys as usize).map(|_| rnd(&mut seed)).collect();
        let dx = be.upload_bytes(x.as_ptr() as *const u8, x.len() * 4).unwrap();
        let (mut dy, mut xq, mut xd) = (0u64, 0u64, 0u64);
        assert_eq!(unsafe { be.cu.cuMemAlloc_v2(&mut dy, y0.len() * 4) }, 0);
        assert_eq!(unsafe { be.cu.cuMemAlloc_v2(&mut xq, 3 * t * n_in) }, 0);
        assert_eq!(unsafe { be.cu.cuMemAlloc_v2(&mut xd, 3 * t * n_in / 32 * 8) }, 0);
        let (ni, tt, no_flag) = (n_in as u32, t as u32, 0u64);
        let (qs, ds) = ((n_in * t) as u64, (n_in / 32 * t) as u64);
        let rows = k.mv_threads / 32;
        for np in 1u32..=3 {
            let mut a = [
                &dx as *const _ as *mut c_void,
                &ni as *const _ as *mut c_void,
                &ni as *const _ as *mut c_void,
                &xq as *const _ as *mut c_void,
                &xd as *const _ as *mut c_void,
                &no_flag as *const _ as *mut c_void,
                &np as *const _ as *mut c_void,
                &qs as *const _ as *mut c_void,
                &ds as *const _ as *mut c_void,
            ];
            assert!(be.launch(k.dq8_p, ((ni / 32).div_ceil(8), tt), 256, &mut a));
            // A grid row per token (sweep false) or sweeps of up to 8, 16 or 32 tokens; `three`: the
            // three matrices in one launch (`mvq3s` / `mvq3st`), else the first alone.
            let run = |sweep: bool, three: bool, mode: u32| -> Vec<f32> {
                assert!(be.htod(dy, &y0));
                let step = if sweep {
                    k.mvqst_step(tt, np, ni, if three { &ws } else { &ws[..1] })
                } else {
                    tt
                };
                for j0 in (0..tt).step_by(step as usize) {
                    let nt = if sweep { (tt - j0).min(step) } else { 1 };
                    let (xq, xd) = (xq + (j0 * ni) as u64, xd + (j0 * (ni / 32) * 8) as u64);
                    let y: Vec<u64> = (0..3).map(|i| dy + 4 * ((i * tt + j0) * ys) as u64).collect();
                    let pick = |three: bool| {
                        if sweep && !three && short {
                            (k.mvqs_short, 128 / (ni / 32), 128)
                        } else if sweep && three && pairs && np == 3 && k.mvqt_rows == 1 {
                            (k.mvq3s4, 2, 64)
                        } else if sweep && three && pairs {
                            (k.mvq3s2, rows * k.mvqt_rows, k.mv_threads)
                        } else if sweep {
                            k.mvqst_pick(nt, np, ni, if three { &ws } else { &ws[..1] })
                        } else {
                            (if three { k.mvq3s } else { k.mvqs }, rows, k.mv_threads)
                        }
                    };
                    let gy = if !sweep {
                        tt
                    } else if three && pairs && np == 3 && k.mvqt_rows == 1 {
                        nt.div_ceil(4)
                    } else if three && pairs {
                        nt.div_ceil(2)
                    } else {
                        1
                    };
                    if three {
                        let (n0, n1, n2) = (ns[0] as u32, ns[1] as u32, ns[2] as u32);
                        let (f, r, th) = pick(true);
                        let blocks = [n0, n1, n2].iter().map(|n| n.div_ceil(r)).sum::<u32>();
                        let mut a = [
                            &ws[0] as *const _ as *mut c_void,
                            &ws[1] as *const _ as *mut c_void,
                            &ws[2] as *const _ as *mut c_void,
                            &xq as *const _ as *mut c_void,
                            &xd as *const _ as *mut c_void,
                            &y[0] as *const _ as *mut c_void,
                            &y[1] as *const _ as *mut c_void,
                            &y[2] as *const _ as *mut c_void,
                            &ni as *const _ as *mut c_void,
                            &n0 as *const _ as *mut c_void,
                            &n1 as *const _ as *mut c_void,
                            &n2 as *const _ as *mut c_void,
                            &ys as *const _ as *mut c_void,
                            &ys as *const _ as *mut c_void,
                            &ys as *const _ as *mut c_void,
                            &np as *const _ as *mut c_void,
                            &qs as *const _ as *mut c_void,
                            &ds as *const _ as *mut c_void,
                            &nt as *const _ as *mut c_void,
                        ];
                        assert!(be.launch(f, (blocks, gy), th, &mut a));
                    } else {
                        let no = ns[0] as u32;
                        let mut a = [
                            &ws[0] as *const _ as *mut c_void,
                            &xq as *const _ as *mut c_void,
                            &xd as *const _ as *mut c_void,
                            &y[0] as *const _ as *mut c_void,
                            &ni as *const _ as *mut c_void,
                            &no as *const _ as *mut c_void,
                            &ys as *const _ as *mut c_void,
                            &mode as *const _ as *mut c_void,
                            &np as *const _ as *mut c_void,
                            &qs as *const _ as *mut c_void,
                            &ds as *const _ as *mut c_void,
                            &nt as *const _ as *mut c_void,
                        ];
                        let (f, r, th) = pick(false);
                        assert!(be.launch(f, (no.div_ceil(r), gy), th, &mut a));
                    }
                }
                let mut y = vec![0f32; y0.len()];
                assert!(be.dtoh(&mut y, dy));
                y
            };
            for (three, mode) in [(false, 0), (false, 1), (true, 0)] {
                let (g, s) = (run(false, three, mode), run(true, three, mode));
                let n = g.iter().zip(&s).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                assert_eq!(
                    n, 0,
                    "n_in {n_in}, np {np}, three {three}, mode {mode}: {n} values of the sweeps differ from the grid rows'"
                );
                let set = g.iter().zip(&y0).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                let want = if three { ns.iter().sum::<usize>() } else { ns[0] } * t;
                assert!(
                    set + 4 >= want,
                    "np {np}, three {three}, mode {mode}: {set} values written of {want}"
                );
            }
        }
        for c in &cws {
            be.free_weight(c);
        }
        unsafe {
            for b in [dx, dy, xq, xd] {
                be.cu.cuMemFree_v2(b);
            }
        }
    }

    /// The NVFP4 matvecs of Muse Glimmer's MLPs (the 19968 x 6656 gate / up pair, the 6656 x
    /// 19968 down projection) over 1 to 8 tokens of quantized inputs: in three int8 planes
    /// (`dq8_p`, `mvqps_K` / `mvqs_K` a grid row per token, `mvqpst_K` / `mvqst_K` sweeps) and as
    /// exact integers (`df4_x`, `mvf4*_K`), us a launch over copies of the matrices that the L2
    /// cache cannot hold (the rounding's launch included).
    /// `cargo test --profile ci --lib nvfp4_f4_bench -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn nvfp4_f4_bench() {
        use crate::ggml::{GgmlType, GgufMatrix, random_blocks};
        let Some(be) = backend() else { return };
        assert!(be.bind());
        let kind = GgmlType::NVFP4;
        let sync = || assert_eq!(unsafe { be.cu.cuCtxSynchronize() }, 0);
        let mut seed = 5;
        let ts: Vec<u32> = std::env::var("BENCH_T")
            .map(|v| v.split(',').map(|k| k.parse().unwrap()).collect())
            .unwrap_or_else(|_| vec![1, 2, 4, 8]);
        // (And the attention's 4096 x 6656 and 6656 x 4096, whose inputs have no quantizer: their
        // planes alone count there.)
        for (n_out, n_in, pair) in [
            (19968usize, 6656usize, true),
            (6656, 19968, false),
            (4096, 6656, false),
            (6656, 4096, false),
        ] {
            let bytes = random_blocks(kind, n_out * n_in / kind.block_size(), &mut seed);
            let per = bytes.len() * if pair { 2 } else { 1 };
            let copies = 400_000_000usize.div_ceil(per).clamp(1, 32) * if pair { 2 } else { 1 };
            let m = GgufMatrix::from_bytes(kind, &bytes, n_out, n_in).unwrap();
            let cws: Vec<_> = (0..copies).map(|_| be.upload_weight(&WeightRef::Gguf(&m)).unwrap()).collect();
            let (k, _) = Wg::of(&cws[0]).unwrap();
            let ws: Vec<Wg> = cws.iter().map(|c| Wg::of(c).unwrap().1).collect();
            let tmax = 8usize;
            let mut x: Vec<f32> = (0..tmax * n_in).map(|_| rnd(&mut seed) * 3.0).collect();
            crate::glimmer::nvfp4_act(&mut x, n_in, 0.0015);
            let dx = be.upload_bytes(x.as_ptr() as *const u8, x.len() * 4).unwrap();
            let (mut dy, mut xq, mut xd) = (0u64, 0u64, 0u64);
            assert_eq!(unsafe { be.cu.cuMemAlloc_v2(&mut dy, tmax * n_out * 4) }, 0);
            assert_eq!(unsafe { be.cu.cuMemAlloc_v2(&mut xq, 3 * tmax * n_in) }, 0);
            assert_eq!(unsafe { be.cu.cuMemAlloc_v2(&mut xd, 3 * tmax * n_in / 32 * 8) }, 0);
            let (ni, no) = (n_in as u32, n_out as u32);
            let timed = |f: &dyn Fn(usize)| {
                let n = 30usize.max(copies);
                let mut best = f64::MAX;
                for _ in 0..5 {
                    sync();
                    let t0 = Instant::now();
                    for i in 0..n {
                        f(i);
                    }
                    sync();
                    best = best.min(t0.elapsed().as_secs_f64() / n as f64);
                }
                best * 1e6
            };
            let wsel = |i: usize| {
                if pair {
                    (&ws[2 * (i % (copies / 2))], &ws[2 * (i % (copies / 2)) + 1])
                } else {
                    (&ws[i % copies], &ws[i % copies])
                }
            };
            let mut line = format!("NVFP4 {n_out} x {n_in}{}:", if pair { " pair" } else { "" });
            for &t in &ts {
                let (np, qs, ds, zero, no_flag) = (3u32, (n_in * t as usize) as u64, (n_in / 32 * t as usize) as u64, 0u32, 0u64);
                let planes = |i: usize| {
                    let (w, w2) = wsel(i);
                    let mut a = [
                        &dx as *const _ as *mut c_void,
                        &ni as *const _ as *mut c_void,
                        &ni as *const _ as *mut c_void,
                        &xq as *const _ as *mut c_void,
                        &xd as *const _ as *mut c_void,
                        &no_flag as *const _ as *mut c_void,
                        &np as *const _ as *mut c_void,
                        &qs as *const _ as *mut c_void,
                        &ds as *const _ as *mut c_void,
                    ];
                    assert!(be.launch(k.dq8_p, ((ni / 32).div_ceil(8), t), 256, &mut a));
                    let sweep = t > 1;
                    let nt = if sweep { t } else { 1 };
                    let mut a = vec![w as *const _ as *mut c_void];
                    if pair {
                        a.push(w2 as *const _ as *mut c_void);
                    }
                    a.extend([
                        &xq as *const _ as *mut c_void,
                        &xd as *const _ as *mut c_void,
                        &dy as *const _ as *mut c_void,
                        &ni as *const _ as *mut c_void,
                        &no as *const _ as *mut c_void,
                        &no as *const _ as *mut c_void,
                        &zero as *const _ as *mut c_void,
                        &np as *const _ as *mut c_void,
                        &qs as *const _ as *mut c_void,
                        &ds as *const _ as *mut c_void,
                        &nt as *const _ as *mut c_void,
                    ]);
                    let (f, rows, th) = match (pair, sweep) {
                        (true, true) => (k.mvqpst, k.mv_threads / 32 * k.mvqt_rows, k.mv_threads),
                        (true, false) => (k.mvqps, k.mv_threads / 32, k.mv_threads),
                        (false, true) => k.mvqst_pick(t, np, ni, std::slice::from_ref(w)),
                        (false, false) => (k.mvqs, k.mv_threads / 32, k.mv_threads),
                    };
                    assert!(be.launch(f, (no.div_ceil(rows), if sweep { 1 } else { t }), th, &mut a));
                };
                let f4 = |i: usize| {
                    let (w, w2) = wsel(i);
                    let mut a = [
                        &dx as *const _ as *mut c_void,
                        &ni as *const _ as *mut c_void,
                        &ni as *const _ as *mut c_void,
                        &xq as *const _ as *mut c_void,
                        &xd as *const _ as *mut c_void,
                    ];
                    assert!(be.launch(k.df4_x, ((ni / 32).div_ceil(8), t), 256, &mut a));
                    let which = pair as usize + if t > 1 { 2 } else { 0 };
                    f4_launch(&be, &k, which, w, w2, xq, xd, dy, ni, no, no, 0, t);
                };
                let (a, b) = (timed(&planes), timed(&f4));
                line += &format!(" t {t}: planes {a:.0} us, f4 {b:.0} us ({:.0} GB/s);", per as f64 / b * 1e-3);
            }
            eprintln!("{line}");
            for c in &cws {
                be.free_weight(c);
            }
            unsafe {
                for b in [dx, dy, xq, xd] {
                    be.cu.cuMemFree_v2(b);
                }
            }
        }
    }

    /// Times the matvecs of a step of `BENCH_T` tokens (default 8) per format (`BENCH_KINDS`,
    /// ggml type ids): one token, a grid row per token, and one sweep of the weights for the
    /// tokens (`mvft`; `mvqt` on the int8 rows), in microseconds (best of rounds).
    /// `cargo test --profile ci --lib ggml_sweep_bench -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn ggml_sweep_bench() {
        use crate::ggml::{GgmlType, GgufMatrix, random_blocks};
        let Some(be) = backend() else { return };
        assert!(be.bind());
        let kinds: Vec<u32> = std::env::var("BENCH_KINDS")
            .map(|v| v.split(',').map(|k| k.parse().unwrap()).collect())
            .unwrap_or_else(|_| vec![20, 21, 18, 11, 22, 23, 13]);
        let t: usize = std::env::var("BENCH_T").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
        let mut seed = 5;
        let sync = || assert_eq!(unsafe { be.cu.cuCtxSynchronize() }, 0);
        let timed = |f: &dyn Fn()| {
            let mut best = f64::MAX;
            for _ in 0..7 {
                sync();
                let t0 = Instant::now();
                for _ in 0..5 {
                    f();
                }
                sync();
                best = best.min(t0.elapsed().as_secs_f64() / 5.0);
            }
            best * 1e6
        };
        for id in kinds {
            let kind = GgmlType::from_id(id).unwrap();
            for (n_out, n_in) in [(17408usize, 5120usize), (5120, 17408)] {
                let bytes = random_blocks(kind, n_out * n_in / kind.block_size(), &mut seed);
                let m = GgufMatrix::from_bytes(kind, &bytes, n_out, n_in).unwrap();
                let cw = be.upload_weight(&WeightRef::Gguf(&m)).unwrap();
                let (k, w) = Wg::of(&cw).unwrap();
                let x: Vec<f32> = (0..t * n_in).map(|_| rnd(&mut seed)).collect();
                let dx = be.upload_bytes(x.as_ptr() as *const u8, x.len() * 4).unwrap();
                let (mut dy, mut xq, mut xd) = (0u64, 0u64, 0u64);
                assert_eq!(unsafe { be.cu.cuMemAlloc_v2(&mut dy, t * n_out * 4) }, 0);
                assert_eq!(unsafe { be.cu.cuMemAlloc_v2(&mut xq, t * n_in) }, 0);
                assert_eq!(unsafe { be.cu.cuMemAlloc_v2(&mut xd, t * n_in / 32 * 8) }, 0);
                let (ni, no, zero, nt) = (n_in as u32, n_out as u32, 0u32, t.min(MVQT as usize) as u32);
                let mv = |f: *mut c_void, gy: u32, sweep: bool| {
                    let mut a = vec![
                        &w as *const _ as *mut c_void,
                        &dx as *const _ as *mut c_void,
                        &dy as *const _ as *mut c_void,
                        &ni as *const _ as *mut c_void,
                        &no as *const _ as *mut c_void,
                        &ni as *const _ as *mut c_void,
                        &no as *const _ as *mut c_void,
                        &zero as *const _ as *mut c_void,
                    ];
                    if sweep {
                        a.push(&nt as *const _ as *mut c_void);
                    }
                    assert!(be.launch(f, (no.div_ceil(k.mv_block), gy), k.mv_threads, &mut a));
                };
                let mvq = |f: *mut c_void, gy: u32, sweep: bool| {
                    let mut a = vec![
                        &w as *const _ as *mut c_void,
                        &xq as *const _ as *mut c_void,
                        &xd as *const _ as *mut c_void,
                        &dy as *const _ as *mut c_void,
                        &ni as *const _ as *mut c_void,
                        &no as *const _ as *mut c_void,
                        &no as *const _ as *mut c_void,
                        &zero as *const _ as *mut c_void,
                    ];
                    if sweep {
                        a.push(&nt as *const _ as *mut c_void);
                    }
                    let rows = k.mv_threads / 32 * if sweep { k.mvqt_rows } else { 1 };
                    assert!(be.launch(f, (no.div_ceil(rows), gy), k.mv_threads, &mut a));
                };
                let gb = bytes.len() as f64 / 1e9;
                let mut line = format!("{kind} {n_out} x {n_in}, {nt} tokens:");
                let one = timed(&|| mv(k.mv, 1, false));
                line += &format!(
                    " f32 one {one:.0} us ({:.0} GB/s), grid {:.0}",
                    gb / one * 1e6,
                    timed(&|| mv(k.mv, nt, false))
                );
                if !k.mvft.is_null() {
                    line += &format!(", sweep {:.0}", timed(&|| mv(k.mvft, 1, true)));
                }
                if !k.mvq.is_null() {
                    let mut a = [
                        &dx as *const _ as *mut c_void,
                        &ni as *const _ as *mut c_void,
                        &ni as *const _ as *mut c_void,
                        &xq as *const _ as *mut c_void,
                        &xd as *const _ as *mut c_void,
                    ];
                    assert!(be.launch(k.dq8_x, ((ni / 32).div_ceil(8), t as u32), 256, &mut a));
                    line += &format!(
                        "; int8 one {:.0} us, grid {:.0}",
                        timed(&|| mvq(k.mvq, 1, false)),
                        timed(&|| mvq(k.mvq, nt, false))
                    );
                    if !k.mvqt.is_null() {
                        line += &format!(", sweep {:.0}", timed(&|| mvq(k.mvqt, 1, true)));
                    }
                }
                eprintln!("{line}");
                be.free_weight(&cw);
                unsafe {
                    for b in [dx, dy, xq, xd] {
                        be.cu.cuMemFree_v2(b);
                    }
                }
            }
        }
    }

    /// `cargo test --profile ci --lib ggml_bench -- --ignored --nocapture`: the ggml matvec (GB/s
    /// of weights read) and GEMM (TFLOP/s at 512 tokens) on matrices of Qwen3.8-27B's shapes.
    /// `OXINFER_GGML_CU=file` compiles the kernels from a file, `BENCH_KINDS=23,21` picks formats,
    /// `BENCH_T=64` the rows.
    #[test]
    #[ignore]
    fn ggml_bench() {
        use crate::ggml::{GgmlType, GgufMatrix, random_blocks};
        let Some(be) = backend() else { return };
        assert!(be.bind());
        let kinds: Vec<u32> = std::env::var("BENCH_KINDS")
            .map(|v| v.split(',').map(|k| k.parse().unwrap()).collect())
            .unwrap_or_else(|_| vec![23, 21, 12]);
        let t: usize = std::env::var("BENCH_T").ok().and_then(|v| v.parse().ok()).unwrap_or(512);
        let mut seed = 5;
        for id in kinds {
            let kind = GgmlType::from_id(id).unwrap();
            let shapes: Vec<(usize, usize)> = std::env::var("BENCH_SHAPES")
                .map(|v| {
                    v.split(',')
                        .map(|s| {
                            let (a, b) = s.split_once('x').unwrap();
                            (a.parse().unwrap(), b.parse().unwrap())
                        })
                        .collect()
                })
                .unwrap_or_else(|_| vec![(17408, 5120), (5120, 17408)]);
            for (n_out, n_in) in shapes {
                let bytes = random_blocks(kind, n_out * n_in / kind.block_size(), &mut seed);
                let m = GgufMatrix::from_bytes(kind, &bytes, n_out, n_in).unwrap();
                let cw = be.upload_weight(&WeightRef::Gguf(&m)).unwrap();
                let (k, w) = Wg::of(&cw).unwrap();
                let x: Vec<f32> = (0..t * n_in).map(|_| rnd(&mut seed)).collect();
                let dx = be.upload_bytes(x.as_ptr() as *const u8, x.len() * 4).unwrap();
                let mut dy = 0u64;
                assert_eq!(unsafe { be.cu.cuMemAlloc_v2(&mut dy, t * n_out * 4) }, 0);
                let sync = || assert_eq!(unsafe { be.cu.cuCtxSynchronize() }, 0);
                let (ni, no, zero) = (n_in as u32, n_out as u32, 0u32);
                let mv = || {
                    let mut args = [
                        &w as *const _ as *mut c_void,
                        &dx as *const _ as *mut c_void,
                        &dy as *const _ as *mut c_void,
                        &ni as *const _ as *mut c_void,
                        &no as *const _ as *mut c_void,
                        &zero as *const _ as *mut c_void,
                        &zero as *const _ as *mut c_void,
                        &zero as *const _ as *mut c_void,
                    ];
                    assert!(be.launch(k.mv, (no.div_ceil(k.mv_block), 1), k.mv_threads, &mut args));
                };
                let p = GemmP {
                    x: dx,
                    y: dy,
                    n_in: ni,
                    n_out: no,
                    rows: t as u32,
                    xs: ni,
                    ys: no,
                    ..GemmP::default()
                };
                let gemm = || assert!(be.gemm_gg_p(k, w, p));
                // The fast GEMM of the prefill plans, by tiles and by stream-K (x's bytes as
                // f16: only the time and the two's agreement count), best of rounds (the device
                // may be shared).
                {
                    let xh: Vec<u16> = x.iter().map(|&v| half::f16::from_f32(v).to_bits()).collect();
                    let dxh = be.upload_bytes(xh.as_ptr() as *const u8, xh.len() * 2).unwrap();
                    let ph = GemmH {
                        xh: dxh,
                        y: dy,
                        n_in: ni,
                        n_out: no,
                        rows: t as u32,
                        xs: ni,
                        ys: no,
                        mode: 0,
                    };
                    let g = 2 * SMS.load(Ordering::Relaxed);
                    let mut fix = 0u64;
                    assert_eq!(
                        unsafe { be.cu.cuMemAlloc_v2(&mut fix, (g as usize * 128 * 128).max(gemmq_fix_floats()) * 4) },
                        0
                    );
                    let sk_with = |f: *mut c_void, g: u32, threads: u32, bm: u32, bn: u32, shm: u32| {
                        let mut a = [
                            &w as *const _ as *mut c_void,
                            &ph as *const _ as *mut c_void,
                            &fix as *const _ as *mut c_void,
                        ];
                        assert!(be.launch_shm(f, (g, 1, 1), threads, shm, &mut a));
                        let mut a = [
                            &ph as *const _ as *mut c_void,
                            &fix as *const _ as *mut c_void,
                            &bm as *const _ as *mut c_void,
                            &bn as *const _ as *mut c_void,
                        ];
                        assert!(be.launch(k.gemmhk_fix, (g, bm * bn / 1024), 256, &mut a));
                    };
                    let sk2 = || sk_with(k.gemmhk2, g / 2, 256, 256, 128, GEMMHK2_SHMEM);
                    let sk5 = || sk_with(k.gemmhk5, g / 2, 256, 512, 64, GEMMHK5_SHMEM);
                    let tiles = || {
                        let (f, bm, bn) = gemmh_tile(&k, no, t as u32);
                        let mut a = [&w as *const _ as *mut c_void, &ph as *const _ as *mut c_void];
                        assert!(be.launch(f, (no.div_ceil(bn), (t as u32).div_ceil(bm)), 256, &mut a));
                    };
                    let sk = || sk_with(k.gemmhk, g, 256, 128, 128, 0);
                    let mut ya = vec![0f32; t * n_out];
                    let mut yb = vec![0f32; t * n_out];
                    tiles();
                    sync();
                    assert!(be.dtoh(&mut ya, dy));
                    sk();
                    sync();
                    assert!(be.dtoh(&mut yb, dy));
                    let scale = ya.iter().fold(0f32, |m, v| m.max(v.abs()));
                    let worst = ya.iter().zip(&yb).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
                    sk2();
                    sync();
                    assert!(be.dtoh(&mut yb, dy));
                    let worst2 = ya.iter().zip(&yb).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
                    let timed = |f: &dyn Fn()| {
                        let mut best = f64::MAX;
                        for _ in 0..7 {
                            sync();
                            let t0 = Instant::now();
                            for _ in 0..5 {
                                f();
                            }
                            sync();
                            best = best.min(t0.elapsed().as_secs_f64() / 5.0);
                        }
                        best
                    };
                    sk5();
                    sync();
                    assert!(be.dtoh(&mut yb, dy));
                    let worst5 = ya.iter().zip(&yb).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
                    let (a, b, c, d) = (timed(&tiles), timed(&sk), timed(&sk2), timed(&sk5));
                    let fl = 2.0 * (t * n_out * n_in) as f64;
                    eprintln!(
                        "{kind} {n_out} x {n_in}: fast gemm by tiles {:.0} us ({:.1} TFLOP/s), stream-k {:.0} us ({:.1}), 256-row stream-k {:.0} us ({:.1}), 512 x 64 stream-k {:.0} us ({:.1}); differ by {:.1e} / {:.1e} / {:.1e} of {scale:.1e}",
                        a * 1e6,
                        fl / a / 1e12,
                        b * 1e6,
                        fl / b / 1e12,
                        c * 1e6,
                        fl / c / 1e12,
                        d * 1e6,
                        fl / d / 1e12,
                        worst,
                        worst2,
                        worst5
                    );
                    // The int8 GEMM: against the exact GEMM over the rows it rounds x to, and
                    // its time.
                    if !k.gemmq[0].is_null() {
                        let nb = n_in / 32;
                        let (mut xq, mut xd) = (0u64, 0u64);
                        assert_eq!(unsafe { be.cu.cuMemAlloc_v2(&mut xq, t * n_in) }, 0);
                        assert_eq!(unsafe { be.cu.cuMemAlloc_v2(&mut xd, t * nb * 8) }, 0);
                        let stw = be.upload_bytes(vec![0u8; 4 * g as usize + 4].as_ptr(), 4 * g as usize + 4).unwrap();
                        let mut a = [
                            &dx as *const _ as *mut c_void,
                            &ni as *const _ as *mut c_void,
                            &ni as *const _ as *mut c_void,
                            &xq as *const _ as *mut c_void,
                            &xd as *const _ as *mut c_void,
                        ];
                        assert!(be.launch(k.dq8_x, ((ni / 32).div_ceil(8), t as u32), 256, &mut a));
                        let q = || {
                            let (f, gq, threads, shm) = gemmq_launch(&k, false, no, t as u32, ni).unwrap();
                            let pq = GemmQ {
                                xq,
                                xd,
                                y: dy,
                                st: stw,
                                flag: stw + 4 * g as u64,
                                n_in: ni,
                                n_out: no,
                                rows: t as u32,
                                ys: no,
                                mode: 0,
                                seq: gemmq_seq(),
                                ..Default::default()
                            };
                            let mut a = [
                                &w as *const _ as *mut c_void,
                                &pq as *const _ as *mut c_void,
                                &fix as *const _ as *mut c_void,
                            ];
                            assert!(be.launch_shm(f, (gq, 1, 1), threads, shm, &mut a));
                        };
                        q();
                        sync();
                        assert!(be.dtoh(&mut yb, dy));
                        let vs_f16 = ya.iter().zip(&yb).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
                        // x as rounded: d q per block.
                        let mut qb = vec![0f32; t * n_in / 4];
                        let mut db = vec![0f32; t * nb * 2];
                        assert!(be.dtoh(&mut qb, xq) && be.dtoh(&mut db, xd));
                        let qb: &[i8] = unsafe { std::slice::from_raw_parts(qb.as_ptr() as *const i8, t * n_in) };
                        let xr: Vec<f32> = (0..t * n_in)
                            .map(|i| db[2 * ((i / n_in) * nb + (i % n_in) / 32)] * qb[i] as f32)
                            .collect();
                        let dxr = be.upload_bytes(xr.as_ptr() as *const u8, xr.len() * 4).unwrap();
                        assert!(be.gemm_gg_p(k, w, GemmP { x: dxr, ..p }));
                        sync();
                        let mut yr = vec![0f32; t * n_out];
                        assert!(be.dtoh(&mut yr, dy));
                        let vs_exact = yr.iter().zip(&yb).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
                        let mut fl32 = [0f32; 1];
                        assert!(be.dtoh(&mut fl32, stw + 4 * g as u64));
                        let tq = timed(&q);
                        eprintln!(
                            "{kind} {n_out} x {n_in}: int8 gemm {:.0} us ({:.1} TFLOP/s); differs by {vs_exact:.1e} from the exact GEMM over its rounded rows and by {vs_f16:.1e} from the f16 GEMM, of {scale:.1e}; flag {}",
                            tq * 1e6,
                            fl / tq / 1e12,
                            fl32[0].to_bits()
                        );
                        // A gate / up pair (a second matrix as the up) against the two GEMMs
                        // and the activation on the host.
                        if !k.gemmqp[0].is_null() {
                            let bytes2 = random_blocks(kind, n_out * n_in / kind.block_size(), &mut seed);
                            let m2 = GgufMatrix::from_bytes(kind, &bytes2, n_out, n_in).unwrap();
                            let cw2 = be.upload_weight(&WeightRef::Gguf(&m2)).unwrap();
                            let (_, w2) = Wg::of(&cw2).unwrap();
                            let run = |wa: Wg, pair: Option<Wg>, gelu: u32| {
                                let (f, gq, threads, shm) = gemmq_launch(&k, pair.is_some(), no, t as u32, ni).unwrap();
                                let pq = GemmQ {
                                    xq,
                                    xd,
                                    y: dy,
                                    st: stw,
                                    flag: stw + 4 * g as u64,
                                    n_in: ni,
                                    n_out: no,
                                    rows: t as u32,
                                    ys: no,
                                    mode: gelu,
                                    seq: gemmq_seq(),
                                    ..Default::default()
                                };
                                let wb = pair.unwrap_or(wa);
                                let mut a = [
                                    &wa as *const _ as *mut c_void,
                                    &wb as *const _ as *mut c_void,
                                    &pq as *const _ as *mut c_void,
                                    &fix as *const _ as *mut c_void,
                                ];
                                let a: &mut [*mut c_void] = if pair.is_some() { &mut a } else { &mut a[1..] };
                                assert!(be.launch_shm(f, (gq, 1, 1), threads, shm, a));
                            };
                            let mut yg = vec![0f32; t * n_out];
                            let mut yu = vec![0f32; t * n_out];
                            run(w, None, 0);
                            sync();
                            assert!(be.dtoh(&mut yg, dy));
                            run(w2, None, 0);
                            sync();
                            assert!(be.dtoh(&mut yu, dy));
                            let mut worst = [0f32; 2];
                            for gelu in 0..2u32 {
                                run(w, Some(w2), gelu);
                                sync();
                                assert!(be.dtoh(&mut yb, dy));
                                for ((&g, &u), &o) in yg.iter().zip(&yu).zip(&yb) {
                                    let act = if gelu == 1 {
                                        0.5 * g * (1.0 + (0.797_884_6 * (g + 0.044715 * g * g * g)).tanh())
                                    } else {
                                        g / (1.0 + (-g).exp())
                                    };
                                    worst[gelu as usize] = worst[gelu as usize].max((act * u - o).abs());
                                }
                            }
                            let pscale = yb.iter().fold(0f32, |m, v| m.max(v.abs()));
                            let tp = timed(&|| run(w, Some(w2), 0));
                            eprintln!(
                                "{kind} {n_out} x {n_in}: int8 gate / up pair {:.0} us ({:.1} TFLOP/s); differs by {:.1e} (SiLU) and {:.1e} (GELU) from the two GEMMs and the activation, of {pscale:.1e}",
                                tp * 1e6,
                                2.0 * fl / tp / 1e12,
                                worst[0],
                                worst[1]
                            );
                            be.free_weight(&cw2);
                        }
                        unsafe {
                            be.cu.cuMemFree_v2(xq);
                            be.cu.cuMemFree_v2(xd);
                            be.cu.cuMemFree_v2(stw);
                            be.cu.cuMemFree_v2(dxr);
                        }
                    }
                    unsafe {
                        be.cu.cuMemFree_v2(dxh);
                        be.cu.cuMemFree_v2(fix);
                    }
                }
                if std::env::var_os("BENCH_FAST_ONLY").is_some() {
                    be.free_weight(&cw);
                    unsafe {
                        be.cu.cuMemFree_v2(dx);
                        be.cu.cuMemFree_v2(dy);
                    }
                    continue;
                }
                mv();
                gemm();
                sync();
                let t0 = Instant::now();
                for _ in 0..50 {
                    mv();
                }
                sync();
                let mv_s = t0.elapsed().as_secs_f64() / 50.0;
                if !k.mvq.is_null() {
                    let (mut xq, mut xd) = (0u64, 0u64);
                    assert_eq!(unsafe { be.cu.cuMemAlloc_v2(&mut xq, n_in) }, 0);
                    assert_eq!(unsafe { be.cu.cuMemAlloc_v2(&mut xd, n_in / 32 * 8) }, 0);
                    let quant = || {
                        let mut a = [
                            &dx as *const _ as *mut c_void,
                            &ni as *const _ as *mut c_void,
                            &ni as *const _ as *mut c_void,
                            &xq as *const _ as *mut c_void,
                            &xd as *const _ as *mut c_void,
                        ];
                        assert!(be.launch(k.dq8_x, ((ni / 32).div_ceil(8), 1), 256, &mut a));
                    };
                    let mvq = || {
                        let mut a = [
                            &w as *const _ as *mut c_void,
                            &xq as *const _ as *mut c_void,
                            &xd as *const _ as *mut c_void,
                            &dy as *const _ as *mut c_void,
                            &ni as *const _ as *mut c_void,
                            &no as *const _ as *mut c_void,
                            &zero as *const _ as *mut c_void,
                            &zero as *const _ as *mut c_void,
                        ];
                        assert!(be.launch(k.mvq, (no.div_ceil(k.mv_threads / 32), 1), k.mv_threads, &mut a));
                    };
                    let best = |f: &dyn Fn()| {
                        let mut b = f64::MAX;
                        for _ in 0..7 {
                            sync();
                            let t0 = Instant::now();
                            for _ in 0..20 {
                                f();
                            }
                            sync();
                            b = b.min(t0.elapsed().as_secs_f64() / 20.0);
                        }
                        b
                    };
                    let (a, b, c) = (
                        best(&mv),
                        best(&mvq),
                        best(&|| {
                            quant();
                            mvq()
                        }),
                    );
                    let gb = |s: f64| (n_out * m.row_bytes()) as f64 / s / 1e9;
                    eprintln!(
                        "{kind} {n_out} x {n_in}: matvec {:.1} us ({:.0} GB/s), int8 {:.1} us ({:.0}), with its rounding of x {:.1} us",
                        a * 1e6,
                        gb(a),
                        b * 1e6,
                        gb(b),
                        c * 1e6
                    );
                    unsafe {
                        be.cu.cuMemFree_v2(xq);
                        be.cu.cuMemFree_v2(xd);
                    }
                }
                let t0 = Instant::now();
                for _ in 0..5 {
                    gemm();
                }
                sync();
                let g_s = t0.elapsed().as_secs_f64() / 5.0;
                eprintln!(
                    "{kind} {n_out} x {n_in}: matvec {:.0} us = {:.0} GB/s; gemm of {t} tokens {:.2} ms = {:.1} TFLOP/s",
                    mv_s * 1e6,
                    (n_out * m.row_bytes()) as f64 / mv_s / 1e9,
                    g_s * 1e3,
                    2.0 * (t * n_out * n_in) as f64 / g_s / 1e12
                );
                be.free_weight(&cw);
                unsafe {
                    be.cu.cuMemFree_v2(dx);
                    be.cu.cuMemFree_v2(dy);
                }
            }
        }
    }

    /// `cargo test --profile ci --lib decode_matvec_bench -- --ignored --nocapture`: the decode
    /// matvecs on 12288 x 4096 matrices (8 copies taken in turn, more than the L2 cache holds),
    /// one token, and 1 to 8 tokens on the multi-token kernels (`OXINFER_BENCH_PAIR=1`: gate /
    /// up pairs with SiLU).
    #[test]
    #[ignore]
    fn decode_matvec_bench() {
        let Some(be) = backend() else { return };
        assert!(be.bind());
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Dw {
            q: u64,
            s: u64,
            o: u64,
            gpr: u32,
            gk: u32,
        }
        let (n_out, n_in, copies) = (12288usize, 4096usize, 8usize);
        let pair = std::env::var("OXINFER_BENCH_PAIR").is_ok_and(|v| v == "1");
        let mut seed = 5;
        for name in ["q4", "q8", "bf"] {
            let w = bf16(n_out * n_in, &mut seed);
            let (q4, q8) = (quantize_q4(&w, n_out, n_in), quantize_bf16(&w, n_out, n_in));
            let ds: Vec<Dw> = (0..copies)
                .map(|_| {
                    let cw = match name {
                        "q4" => be.upload_weight(&WeightRef::Q4(&q4)),
                        "q8" => be.upload_weight(&WeightRef::Q8(&q8)),
                        _ => be.upload_weight(&WeightRef::Bf16(&w)),
                    }
                    .unwrap();
                    // (Kept to the end of the process, as the matrices of the other tests.)
                    Dw {
                        q: cw.data,
                        s: cw.scales,
                        o: cw.offsets,
                        gpr: cw.gpr,
                        gk: cw.gk,
                    }
                })
                .collect();
            let x = vec![0.5f32; 8 * n_in];
            let dx = be.upload_bytes(x.as_ptr() as *const u8, x.len() * 4).unwrap();
            let mut dy = 0u64;
            unsafe { be.cu.cuMemAlloc_v2(&mut dy, 8 * n_out * 4) };
            let bytes = match name {
                "q4" => n_out * n_in / 2 + n_out * n_in / 16,
                "q8" => n_out * n_in + n_out * n_in / 8,
                _ => n_out * n_in * 2,
            } * if pair { 2 } else { 1 };
            let f1 = be.func(&format!("dmv_{name}")).unwrap();
            let (no, ni, mode, g0) = (n_out as u32, n_in as u32, if pair { 2u32 } else { 0 }, 0u64);
            let time = |f: &dyn Fn(usize)| {
                f(0);
                unsafe { be.cu.cuCtxSynchronize() };
                let t0 = std::time::Instant::now();
                for i in 0..200 {
                    f(i % copies);
                }
                unsafe { be.cu.cuCtxSynchronize() };
                t0.elapsed().as_secs_f64() / 200.0
            };
            let s1 = time(&|i| {
                let d = &ds[i];
                let d2 = &ds[(i + 1) % copies];
                let mut a = [
                    d as *const _ as *mut c_void,
                    d2 as *const _ as *mut c_void,
                    &dx as *const _ as *mut c_void,
                    &dy as *const _ as *mut c_void,
                    &no as *const _ as *mut c_void,
                    &ni as *const _ as *mut c_void,
                    &mode as *const _ as *mut c_void,
                    &g0 as *const _ as *mut c_void,
                ];
                be.launch(f1, (no.div_ceil(16), 1), 128, &mut a);
            });
            eprintln!("{name}: single {:.1} us ({:.0} GB/s)", s1 * 1e6, bytes as f64 / s1 / 1e9);
            for nt in 1u32..=8 {
                let k = match (name, nt) {
                    ("q4", 0..=2) => "dmvk2",
                    ("q4", 3..=4) => "dmvk4",
                    _ => "dmvk",
                };
                // (The Q4 pairs' own kernels; a module without the token classes: its one
                // multi-token kernel.)
                let p = if pair && name == "q4" { "p" } else { "" };
                let fk = be
                    .func(&format!("{k}{p}_{name}"))
                    .or_else(|| be.func(&format!("dmvk_{name}")))
                    .unwrap();
                let (xs, ys, gs) = (ni, no, 0u32);
                let sk = time(&|i| {
                    let d = &ds[i];
                    let d2 = &ds[(i + 1) % copies];
                    let mut a = [
                        d as *const _ as *mut c_void,
                        d2 as *const _ as *mut c_void,
                        &dx as *const _ as *mut c_void,
                        &xs as *const _ as *mut c_void,
                        &dy as *const _ as *mut c_void,
                        &ys as *const _ as *mut c_void,
                        &no as *const _ as *mut c_void,
                        &ni as *const _ as *mut c_void,
                        &mode as *const _ as *mut c_void,
                        &g0 as *const _ as *mut c_void,
                        &gs as *const _ as *mut c_void,
                        &nt as *const _ as *mut c_void,
                    ];
                    be.launch(fk, (no.div_ceil(32), 1), 256, &mut a);
                });
                eprintln!(
                    "{name}: t={nt} {:.1} us ({:.0} GB/s), {:.2}x a single token",
                    sk * 1e6,
                    bytes as f64 / sk / 1e9,
                    sk / s1
                );
            }
        }
    }

    #[test]
    fn concurrent_calls_do_not_mix() {
        let Some(be) = backend() else { return };
        let (n_out, n_in, t) = (64, 128, 128);
        let mut seed = 8;
        let w = bf16(n_out * n_in, &mut seed);
        let dense = dense_bf(&w);
        let wr = WeightRef::Bf16(&w);
        let dev = be.upload(&wr, n_out, n_in).unwrap();
        let inputs: Vec<Vec<f32>> = (0..8).map(|_| input(t, n_in, &mut seed)).collect();
        std::thread::scope(|s| {
            for x in &inputs {
                let (be, w, dense, dev) = (&be, &w, &dense, &dev);
                s.spawn(move || {
                    let r = gemm_ref(dense, n_out, n_in, x, t);
                    for _ in 0..8 {
                        let mut y = vec![0f32; t * n_out];
                        let mut jobs = [Job {
                            w: WeightRef::Bf16(w),
                            dev,
                            n_out,
                            y: &mut y,
                        }];
                        assert!(be.matmul(x, t, n_in, &mut jobs));
                        assert!(row_err(&y, &r, n_out) < 1e-4);
                    }
                });
            }
        });
    }
}
