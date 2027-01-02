//! Inkling-2 on CUDA: whole passes of the decoder (prefill chunks and decode steps) and the
//! unembedding on the device, kernels in `inkling_cuda.cu` (compiled by NVRTC at first use, only
//! for the weight kinds the model has).
//!
//! What runs there, per layer application (48 for Mini: layers 6-17 three times): the attention
//! residual's mixes of the block states, the loop's messages and their gates, the RMS norms, the
//! projections (matvecs for decode, f16 tensor-core GEMMs for prefill), the key / value
//! convolutions (static and per-token taps) with their histories, the query / key / relative
//! vector scales, clips and log scaling, the value norm, the cache appends (f32, f16 or q8 as
//! `--kv-cache`), the attention with its relative bias, sink and window (split over the keys and
//! merged), the output gate, the short convolutions after the attention and the MLP, the router
//! and its top k, and the routed experts (decode: the chosen experts' rows read directly; prefill:
//! segments per expert built on the device, grouped GEMMs with the activation in the epilogue).
//! The host looks up the token embeddings and samples.
//!
//! A session's caches and convolution histories live on the device while it runs there
//! ([`DevSess`]); a pass the device does not take (interventions, captured layers) first brings
//! them back to the host, and a session that ran on the host goes up at its next device pass.
//! Decode steps are captured once per session as a CUDA graph (positions are read on the device),
//! so a token is one graph launch.
//!
//! Runtime LoRA updates of the dense projections (the attention's seven, the dynamic
//! convolutions' `weight_proj`, the message gates' three, the unembedding) run as side paths
//! ([`LoraSet`], `lora_k`): the weights stay on the device as stored, the updates' factors beside
//! them, read again when the set of attached adapters changes; a pass launches the updates whose
//! strength is not 0 then, so an adapter switched off costs nothing and leaves the base model's
//! bits. The embedding's update is the host's. A pass with an update the engine has no kernel for
//! switched on (the routed experts', a rank over 256) is declined, that pass only.
//!
//! Declined (the CPU path runs): weight kinds without a kernel (the ternary and 1-bit GGUF types,
//! affine Q4), Hadamard-folded weights, streamed weights, head sizes other than
//! 128, more than 4 query heads per key/value head, and models that do not fit in VRAM
//! (`OXINFER_GPU_PLAN_DEBUG=1` says why; `OXINFER_INKLING_GPU=0` keeps the CPU path).

use super::{
    Checkpoint, DevBox, DevEngine, DevSession, Gate, InNorm, Inkling2Model, Inkling2Session, KvCache, KvConv, KvRows, LayerState, MIX_EPS,
    ROLLBACK, SlotCheckpoint,
};
use crate::cuda::{Cu, CudaBackend};
use crate::ggml::GgmlType;
use crate::model::{Lin, Weight};
use anyhow::{Result, anyhow, bail};
use std::collections::HashMap;
use std::ffi::{CString, c_int, c_void};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

dlsym::library! {
    /// Driver entry points beyond the backend's: streams, async copies and graphs.
    pub struct Cux {
        unsafe extern "C" {
            pub fn cuMemcpyHtoDAsync_v2(dst: u64, src: *const c_void, bytes: usize, stream: *mut c_void) -> c_int;
            pub fn cuMemcpyDtoHAsync_v2(dst: *mut c_void, src: u64, bytes: usize, stream: *mut c_void) -> c_int;
            pub fn cuMemcpyDtoDAsync_v2(dst: u64, src: u64, bytes: usize, stream: *mut c_void) -> c_int;
            pub fn cuMemsetD8Async(dst: u64, v: u8, n: usize, stream: *mut c_void) -> c_int;
            pub fn cuGraphCreate(graph: *mut *mut c_void, flags: u32) -> c_int;
            pub fn cuGraphAddMemcpyNode(
                node: *mut *mut c_void, graph: *mut c_void, deps: *const *mut c_void, n: usize, p: *const Memcpy3d, ctx: *mut c_void,
            ) -> c_int;
            pub fn cuGraphInstantiateWithFlags(exec: *mut *mut c_void, graph: *mut c_void, flags: u64) -> c_int;
            pub fn cuGraphLaunch(exec: *mut c_void, stream: *mut c_void) -> c_int;
            pub fn cuGraphExecDestroy(exec: *mut c_void) -> c_int;
            pub fn cuGraphDestroy(graph: *mut c_void) -> c_int;
            pub fn cuStreamCreate(stream: *mut *mut c_void, flags: u32) -> c_int;
            pub fn cuStreamSynchronize(stream: *mut c_void) -> c_int;
            pub fn cuStreamDestroy_v2(stream: *mut c_void) -> c_int;
            pub fn cuModuleGetFunction(f: *mut *mut c_void, module: *mut c_void, name: *const std::ffi::c_char) -> c_int;
            pub fn cuModuleUnload(module: *mut c_void) -> c_int;
            pub fn cuMemAlloc_v2(ptr: *mut u64, bytes: usize) -> c_int;
            pub fn cuMemFree_v2(ptr: u64) -> c_int;
            pub fn cuMemGetInfo_v2(free: *mut usize, total: *mut usize) -> c_int;
            pub fn cuCtxSetCurrent(ctx: *mut c_void) -> c_int;
            pub fn cuEventCreate(event: *mut *mut c_void, flags: u32) -> c_int;
            pub fn cuEventRecord(event: *mut c_void, stream: *mut c_void) -> c_int;
            pub fn cuEventElapsedTime(ms: *mut f32, start: *mut c_void, end: *mut c_void) -> c_int;
            pub fn cuEventDestroy_v2(event: *mut c_void) -> c_int;
            pub fn cuLaunchKernel(
                f: *mut c_void, gx: u32, gy: u32, gz: u32, bx: u32, by: u32, bz: u32,
                shmem: u32, stream: *mut c_void, params: *mut *mut c_void, extra: *mut *mut c_void,
            ) -> c_int;
        }
    }
}

type F = *mut c_void;

/// `CUDA_MEMCPY3D`, for a copy between two device buffers in a graph.
#[repr(C)]
pub struct Memcpy3d {
    src_x: usize,
    src_y: usize,
    src_z: usize,
    src_lod: usize,
    src_type: u32,
    src_host: *const c_void,
    src_dev: u64,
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
    dst_dev: u64,
    dst_array: *mut c_void,
    reserved1: *mut c_void,
    dst_pitch: usize,
    dst_height: usize,
    width: usize,
    height: usize,
    depth: usize,
}

std::thread_local! {
    /// While [`Engine::capture`] records a pass into a graph: the graph, its last node, and
    /// whether every node went in; launches and copies on this thread become nodes after it.
    static REC: std::cell::Cell<Option<(F, F, bool)>> = const { std::cell::Cell::new(None) };
}

/// Pointers to the kernel arguments, for `cuLaunchKernel` (in one statement with the launch, so
/// temporaries outlive it).
macro_rules! args {
    ($($v:expr),* $(,)?) => { [$( &$v as *const _ as *mut c_void ),*] };
}

/// Most tokens a pass runs on the decode kernels (more take the GEMMs and the tiled attention):
/// every token of such a pass is computed as in a pass of its own (speculative verification
/// stays exact).
const MV_T: usize = 16;
/// Tokens a launch of the matvec kernels over several tokens takes in one sweep of a matrix
/// (`MVT` in `inkling_cuda.cu`).
const MVT: usize = 8;
/// Most experts a token for the kernels that group a pass's tokens by expert (`MOE_GK`), and
/// for the one-token down kernel (`MOE_K_MAX`).
const MOE_GK: usize = 16;
const MOE_K_MAX: usize = 32;
/// Most tokens of one device pass (longer calls run in chunks).
const CHUNK: usize = 1024;
/// Key splits of a decode step's attention: full and sliding layers.
const SPLITS_FULL: usize = 32;
const SPLITS_SLIDING: usize = 16;
/// Block states the mixes take (`MAXS` in the kernels).
const MAX_STATES: usize = 11;
/// Most captured streams per token (`DevWant::capture`; DSpark drafts read four).
const MAX_CAPTURE: usize = 8;
/// Kept free on the device beyond the weights and activations.
const RESERVE: usize = 1 << 30;
/// Kept free when a session's caches are allocated or grown (the session then moves to the host).
const SESS_RESERVE: usize = 256 << 20;

fn debug(why: &str) {
    if debugging() {
        eprintln!("[inkling cuda: {why}]");
    }
}

/// `OXINFER_GPU_PLAN_DEBUG=1`.
fn debugging() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OXINFER_GPU_PLAN_DEBUG").is_ok_and(|v| v != "0"))
}

/// Seconds since the first call, for the debug lines that say when (what a request's time
/// went to between its passes: a session's buffers, its checkpoints).
fn stamp() -> f64 {
    static T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    T0.get_or_init(std::time::Instant::now).elapsed().as_secs_f64()
}

/// A weight matrix as the kernels take it (`W`).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct WArg {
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

/// A device matrix (or stack of experts) and its kernels.
#[derive(Clone, Copy)]
struct Dw {
    a: WArg,
    kind: u32,
    n_out: usize,
    n_in: usize,
    mv: F,
    gemm: F,
    gu: F,
    dn: F,
    mvm: F,
    gdown: F,
    gout: F,
    /// A message gate's down projection for prefill (a block per token).
    gdown_t: F,
    /// The split GEMM with the weights' exact values and per-16 scales (`gemmi_*`).
    gemmi: F,
    /// GB10 grouped split GEMM for pre-split activations.
    gemmi_group: F,
    /// `mv` and `mvm` over a pass of 2 to [`MV_T`] tokens, the matrix read once for a window of
    /// 8 of them (`mvt_*`, `mvmt_*`).
    mvt: F,
    mvmt: F,
    /// `gu` and `dn` over a pass of 2 to [`MV_T`] tokens grouped by expert (`moe_gut_*`,
    /// `moe_dnt_*`).
    gut: F,
    dnt: F,
}

/// Kernels per weight kind ([`Dw`]'s).
const NKF: usize = 14;

impl Dw {
    /// The prefill GEMM: by default the activations split into pairs of halves and the weights'
    /// exact values with their scales applied per 16 in f32 (5e-8 of the summed magnitudes, as
    /// f32: plain f16 operands moved this model's logits by KL ~2e-3), or f16 operands (~10%
    /// faster) with `gpu_exact=0` ([`crate::gpu::set_exact`]) or `OXINFER_INKLING_EXACT=0`
    /// (which wins); `split`: [`Engine::split_gemm`].
    fn gemm_f(&self, split: bool) -> F {
        if !split {
            self.gemm
        } else {
            // f32 / bf16 weights take the split of both operands (`gemmi_*` falls back to it).
            self.gemmi
        }
    }
    /// An expert GEMM has whole 32-value blocks and a tile table.
    /// Keep the general kernels if the split buffer is unavailable.
    fn expert_gemm(&self, split: bool, sp: (u64, u64)) -> F {
        if split && sp.0 != 0 && sp.1 != 0 && !self.gemmi_group.is_null() {
            self.gemmi_group
        } else {
            self.gemm_f(split)
        }
    }
}

/// See [`Dw::gemm_f`].
fn split_gemm() -> bool {
    static ENV: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    let env = *ENV.get_or_init(|| std::env::var("OXINFER_INKLING_EXACT").ok().map(|v| v != "0"));
    env.or_else(crate::gpu::exact_forced).unwrap_or(true)
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct MvJob {
    w: WArg,
    y: u64,
    n_out: u32,
    ys: u32,
    b0: u32,
    _p: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct MvJobs {
    j: [MvJob; 8],
    x: u64,
    n: u32,
    n_in: u32,
    xs: u32,
    _p: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct VecJob {
    x: u64,
    scale: u64,
    alpha: f64,
    n: u32,
    nv: u32,
    stride: u32,
    total: u32,
    mode: u32,
    b0: u32,
    clip: f32,
    _p: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct VecJobs {
    j: [VecJob; 4],
    info: u64,
    floor: f64,
    eps: f32,
    n: u32,
    /// 1: the tokens are the rows of a pass of rows, token i at position `info[4 i]`.
    rows: u32,
    _p: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ConvJob {
    x: u64,
    hist: u64,
    taps: u64,
    dyn_: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ConvJobs {
    j: [ConvJob; 2],
    info: u64,
    ch: u32,
    k: u32,
    t: u32,
    groups: u32,
    ring: u32,
    norm: f32,
}

/// A session's state for one layer application as the launches of a pass of rows read it
/// (`RowSt` in `inkling_cuda.cu`).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct RowSt {
    kc: u64,
    vc: u64,
    ks: u64,
    vs: u64,
    hist: [u64; 4],
    cap: u32,
    _p: u32,
}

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

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct MixP {
    st: [u64; MAX_STATES],
    out: [u64; 4],
    nw: [u64; 4],
    x: u64,
    q: u64,
    ns: u32,
    nq: u32,
    h: u32,
    eps: f32,
    neps: f32,
    _p: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct AttP {
    q: u64,
    r: u64,
    kc: u64,
    vc: u64,
    ks: u64,
    vs: u64,
    rel: u64,
    part: u64,
    info: u64,
    nh: u32,
    nkv: u32,
    dr: u32,
    extent: u32,
    window: u32,
    cap: u32,
    ns: u32,
    qs: u32,
    rs: u32,
    scaling: f32,
}

/// A weight as stored on the host: kernel kind, bytes, row bytes, block scales
/// (`(scales, rows, cols)`), factor.
struct HostW<'m> {
    kind: u32,
    data: &'m [u8],
    rb: usize,
    scales: Option<(std::borrow::Cow<'m, [f32]>, usize, usize)>,
    f: f32,
}

/// Kernel kinds: the GGUF ids, plus oxinfer's Q8 (200), Q4 (201) and FP8 E4M3 (202).
const KINDS: [u32; 28] = [
    0, 1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 30, 39, 40, 42, 200, 201, 202,
];
const K_OQ8: u32 = 200;
const K_OQ4: u32 = 201;
const K_F8: u32 = 202;

/// (The weight alone: its runtime LoRA updates are side paths, [`LoraSet`].)
fn host_w<'m>(l: &'m Lin, n_in: usize) -> Option<HostW<'m>> {
    if l.fold.is_some() {
        return None;
    }
    Some(match &l.w {
        Weight::Bf16(b, _) => {
            // SAFETY: u16 to bytes of the same memory.
            let data = unsafe { std::slice::from_raw_parts(b.as_ptr() as *const u8, b.len() * 2) };
            HostW {
                kind: 30,
                data,
                rb: n_in * 2,
                scales: None,
                f: 1.0,
            }
        }
        Weight::Q8(m) => HostW {
            kind: K_OQ8,
            // SAFETY: i8 to bytes of the same memory.
            data: unsafe { std::slice::from_raw_parts(m.q.as_ptr() as *const u8, m.q.len()) },
            rb: m.n_in,
            scales: Some((std::borrow::Cow::Borrowed(&m.scales[..]), 1, 32)),
            f: 1.0,
        },
        Weight::Q4(m) => {
            if m.offsets.is_some() {
                return None;
            }
            let s: Vec<f32> = m.scales.iter().map(|&h| half::f16::from_bits(h).to_f32()).collect();
            HostW {
                kind: K_OQ4,
                data: &m.q[..],
                rb: m.n_in / 2,
                scales: Some((std::borrow::Cow::Owned(s), 1, 32)),
                f: 1.0,
            }
        }
        Weight::Gguf(m) => {
            let kind = match m.kind {
                GgmlType::F8E4M3 => K_F8,
                GgmlType::I8 => K_OQ8,
                k => k as u32,
            };
            if !KINDS.contains(&kind) {
                return None;
            }
            let (mut scales, mut f) = (None, 1.0);
            if let Some(bs) = &m.block_scales {
                if kind == K_F8 || kind == K_OQ8 {
                    let cols = bs.cols.min(m.n_in);
                    if !cols.is_multiple_of(32) || bs.rows == 0 {
                        return None;
                    }
                    // (MXFP8's exponent bytes kept as stored: expanded for the kernels, which
                    // take f32 scales.)
                    let s = match &bs.e8m0 {
                        Some(e) => std::borrow::Cow::Owned(e.iter().map(|&b| crate::ggml::e8m0_to_f32(b)).collect()),
                        None => std::borrow::Cow::Borrowed(&bs.s[..]),
                    };
                    scales = Some((s, bs.rows, cols));
                } else if bs.rows >= m.n_out && bs.cols >= m.n_in && bs.s.len() == 1 {
                    f = bs.s[0];
                } else {
                    return None;
                }
            } else if kind == K_OQ8 {
                return None;
            }
            HostW {
                kind,
                data: &m.data[..],
                rb: m.row_bytes(),
                scales,
                f,
            }
        }
    })
}

/// The decoding state of one layer application on the device: keys and values at rows
/// `pos % cap` (`cap` positions; q8 scales beside them), and the four convolution histories.
struct Slot {
    k: u64,
    v: u64,
    ks: u64,
    vs: u64,
    cap: usize,
    /// The rows its cache grows to and stops at: a sliding layer's ring (`usize::MAX` for a
    /// full layer). Below it the cache has not wrapped: row `p` is position `p`.
    ring: usize,
    kw: usize,
    hist: [u64; 4],
    hist_len: [usize; 4],
}

/// A session's state on the device (authoritative while it exists).
pub(super) struct DevSess {
    x: Arc<Cux>,
    ctx: *mut c_void,
    slots: Vec<Slot>,
    /// 0 f32, 1 f16, 2 q8.
    fmt: u32,
    /// Captured passes of up to `MV_T` tokens.
    graphs: Vec<PassGraph>,
    /// The engine whose buffers a graph uses.
    engine: usize,
    /// Its buffers are the size a session starts with ([`Engine::new_sess`] at position 0).
    fresh: bool,
    /// The stream of the engine that made it (its passes' stream).
    stream: F,
    /// Its entry of [`HELD`].
    id: u64,
}

/// What a live device session holds and what its request was promised ([`HELD`]).
struct Held {
    id: u64,
    /// The engine it belongs to.
    engine: usize,
    /// The bytes of its buffers now.
    cur: usize,
    /// The bytes its buffers may grow to while its request runs (`DevEngine::claim` with the
    /// tokens the request may still take; 0: nothing promised, no request runs on it).
    target: usize,
}

/// Every live device session, with the room promised to the ones requests run on: a place is
/// given to a session only where the device holds it at the size its request may bring it to,
/// beside what the running ones may still grow by ([`Engine::promised`]). Sessions start small
/// and grow with their conversations, and a place given by what was free at that moment let
/// eight long replies start together on a 16 GB card and outgrow it together: the ones that
/// found no memory finished on the CPU, and every step batched with one went at its pace
/// (8 replies of 1500 tokens of Inkling-2 Mini: 9.1 tok/s each for 167 s; docs/inkling.md).
static HELD: std::sync::Mutex<Vec<Held>> = std::sync::Mutex::new(Vec::new());
static SESS_IDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
/// The bytes of a session's buffers as it starts ([`sess_min`] positions; 0: none made yet).
static FRESH: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Whether places are given by the room a request may take ([`HELD`]);
/// `OXINFER_INKLING_ROOM=0`: by what the device has free when the request comes, as before.
fn promises_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OXINFER_INKLING_ROOM").map_or(true, |v| v != "0"))
}

fn held() -> std::sync::MutexGuard<'static, Vec<Held>> {
    HELD.lock().unwrap_or_else(|p| p.into_inner())
}

/// The bytes of every live device session's buffers ([`HELD`]).
pub(super) fn sessions_bytes() -> usize {
    held().iter().map(|e| e.cur).sum()
}

/// A request stopped between two passes for want of room on the device
/// ([`Engine::await_room`]): it goes on when the room it needs is free.
struct Waiter {
    /// The order they came in: the oldest goes first.
    ticket: u64,
    engine: usize,
    /// Its session still has buffers on the device.
    holds: bool,
}

/// The requests waiting for room, oldest first. (Locked after [`HELD`] where both are.)
static WAITERS: std::sync::Mutex<Vec<Waiter>> = std::sync::Mutex::new(Vec::new());

/// The requests of an engine that wait for a place without a session of theirs yet
/// ([`DevEngine::claim`] said no, and they ask again): they stand in the line of
/// [`WAITERS`] together, with the ticket of the first refusal, for as long as they keep
/// asking. Only where places are given in turns ([`crate::inkling::place_rotate`]); without
/// turns a new request is given a place when no request waits.
struct Newcomers {
    engine: usize,
    ticket: u64,
    /// Until when they count as waiting, unless one asks again.
    alive: std::time::Instant,
}

static NEWCOMERS: std::sync::Mutex<Vec<Newcomers>> = std::sync::Mutex::new(Vec::new());

/// How long new requests count as waiting after one of them was last refused a place (they
/// ask again every 2 s, and at once when a place is free: [`Inkling2Model::wake_places`]),
/// and after one of them was given a place (the others ask again at once).
const NEWCOMERS_ALIVE: std::time::Duration = std::time::Duration::from_secs(5);
const NEWCOMERS_PLACED: std::time::Duration = std::time::Duration::from_millis(500);

/// The ticket of `engine`'s new requests waiting for a place, if any.
fn newcomers(engine: usize) -> Option<u64> {
    let now = std::time::Instant::now();
    let mut n = NEWCOMERS.lock().unwrap_or_else(|p| p.into_inner());
    n.retain(|e| e.alive > now);
    n.iter().find(|e| e.engine == engine).map(|e| e.ticket)
}

/// A new request of `engine` was refused a place (`placed`: given one): see [`Newcomers`].
fn newcomer(engine: usize, placed: bool) {
    let now = std::time::Instant::now();
    let mut n = NEWCOMERS.lock().unwrap_or_else(|p| p.into_inner());
    n.retain(|e| e.alive > now);
    match (n.iter_mut().find(|e| e.engine == engine), placed) {
        (Some(e), false) => e.alive = now + NEWCOMERS_ALIVE,
        (Some(e), true) => e.alive = e.alive.min(now + NEWCOMERS_PLACED),
        (None, false) => n.push(Newcomers {
            engine,
            ticket: TICKETS.fetch_add(1, Ordering::Relaxed),
            alive: now + NEWCOMERS_ALIVE,
        }),
        (None, true) => {}
    }
    drop(n);
    room_changed();
}
/// Told when room may be free again: a promise ended, a session left the device, a waiter
/// came or went. (With [`WAITERS`]' lock.)
static ROOM_CV: std::sync::Condvar = std::sync::Condvar::new();
static TICKETS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

fn waiters() -> std::sync::MutexGuard<'static, Vec<Waiter>> {
    WAITERS.lock().unwrap_or_else(|p| p.into_inner())
}

/// Wakes the requests waiting for room ([`ROOM_CV`]).
fn room_changed() {
    let _w = waiters();
    ROOM_CV.notify_all();
}

/// A waiter's entry of [`WAITERS`], removed when its wait ends (however it ends).
struct Waiting(u64);

impl Waiting {
    fn new(engine: usize, holds: bool) -> Waiting {
        let ticket = TICKETS.fetch_add(1, Ordering::Relaxed);
        waiters().push(Waiter { ticket, engine, holds });
        Waiting(ticket)
    }
    fn set_holds(&self, holds: bool) {
        let mut w = waiters();
        if let Some(e) = w.iter_mut().find(|e| e.ticket == self.0) {
            e.holds = holds;
        }
        ROOM_CV.notify_all();
    }
}

impl Drop for Waiting {
    fn drop(&mut self) {
        let mut w = waiters();
        w.retain(|e| e.ticket != self.0);
        ROOM_CV.notify_all();
    }
}

/// A captured pass of rows ([`Engine::run_rows`]): the device buffers and capacities of its
/// sessions' slots in row order (what the graph's launches hold), and the graph.
struct RowGraph {
    key: Vec<u64>,
    exec: F,
    graph: F,
}

/// Captured passes of rows an engine keeps (a set of sessions decoding together uses one; the
/// sets change as requests come and go, and when a session's caches grow).
const ROW_GRAPHS: usize = 16;

/// A captured pass: (tokens, captured steps, the cache capacities it was captured with,
/// executable, graph, the LoRA updates it launches as [`LoraPass::sig`]).
type PassGraph = (usize, Vec<usize>, Vec<usize>, F, F, u64);

// SAFETY: device addresses and driver handles; the driver API is thread-safe and the context is
// made current before use.
unsafe impl Send for DevSess {}
unsafe impl Sync for DevSess {}

impl DevSess {
    fn bind(&self) -> bool {
        unsafe { self.x.cuCtxSetCurrent(self.ctx) == 0 }
    }
    fn drop_graph(&mut self) {
        for (_, _, _, exec, g, _) in self.graphs.drain(..) {
            unsafe {
                self.x.cuGraphExecDestroy(exec);
                self.x.cuGraphDestroy(g);
            }
        }
    }
    fn alloc(x: &Cux, bytes: usize) -> Option<u64> {
        let mut d = 0u64;
        (unsafe { x.cuMemAlloc_v2(&mut d, bytes.max(256)) } == 0).then_some(d)
    }
    /// Copies `pieces` (host address, device address, bytes) from the device to the host
    /// (`down`) or from the host to the device, and waits for them; 0 when every call
    /// succeeded. The pieces go through one buffer on the device and one transfer. A
    /// checkpoint is 656 pieces for Inkling-2 Mini (the last rows of 48 slots' caches, three
    /// rows of each of their four convolution rings), 8 to 15 MB at the start of a
    /// conversation. On a DGX Spark, read with a transfer for each piece as its vector was
    /// allocated, a checkpoint took 0.53 s, twice in a new request's prompt; the same
    /// transfers after every vector is there take 0.02 to 0.06 s (what happens here when
    /// the device has no room for the buffer, and with `OXINFER_INKLING_CKPT_STAGE=0`), and
    /// through the buffer 0.01 s.
    ///
    /// The caller holds every piece's host memory for the call, exclusively when `down`.
    fn copy_pieces(&self, pieces: &[(usize, u64, usize)], down: bool) -> c_int {
        let null = std::ptr::null_mut();
        let total: usize = pieces.iter().map(|p| p.2).sum();
        if total == 0 {
            return 0;
        }
        let mut rc = 0;
        let stage = if pieces.len() > 8 && staged_copies() {
            DevSess::alloc(&self.x, total)
        } else {
            None
        };
        let Some(stage) = stage else {
            for &(host, dev, n) in pieces {
                // SAFETY: `n` bytes at `host` are the caller's, and `n` bytes at `dev` inside a
                // buffer of the session.
                rc |= unsafe {
                    if down {
                        self.x.cuMemcpyDtoHAsync_v2(host as *mut c_void, dev, n, null)
                    } else {
                        self.x.cuMemcpyHtoDAsync_v2(dev, host as *const c_void, n, null)
                    }
                };
            }
            // (The copies went to the default stream, which the engine's own does not wait for.)
            return rc | unsafe { self.x.cuStreamSynchronize(null) };
        };
        let mut buf = vec![0u8; total];
        crate::cuda::touch_before_download(&mut buf);
        let mut at = 0;
        if down {
            for &(_, dev, n) in pieces {
                rc |= unsafe { self.x.cuMemcpyDtoDAsync_v2(stage + at as u64, dev, n, null) };
                at += n;
            }
            // SAFETY: `total` bytes of `buf`, from the `total` bytes of `stage`.
            rc |= unsafe { self.x.cuMemcpyDtoHAsync_v2(buf.as_mut_ptr() as *mut c_void, stage, total, null) };
            rc |= unsafe { self.x.cuStreamSynchronize(null) };
            if rc == 0 {
                at = 0;
                for &(host, _, n) in pieces {
                    // SAFETY: `n` bytes at `host` are the caller's own, apart from `buf`.
                    unsafe { std::ptr::copy_nonoverlapping(buf[at..].as_ptr(), host as *mut u8, n) };
                    at += n;
                }
            }
        } else {
            for &(host, _, n) in pieces {
                // SAFETY: `n` bytes at `host` are the caller's, apart from `buf`.
                unsafe { std::ptr::copy_nonoverlapping(host as *const u8, buf[at..].as_mut_ptr(), n) };
                at += n;
            }
            // SAFETY: `total` bytes of `buf` into the `total` bytes of `stage`.
            rc |= unsafe { self.x.cuMemcpyHtoDAsync_v2(stage, buf.as_ptr() as *const c_void, total, null) };
            at = 0;
            for &(_, dev, n) in pieces {
                rc |= unsafe { self.x.cuMemcpyDtoDAsync_v2(dev, stage + at as u64, n, null) };
                at += n;
            }
            rc |= unsafe { self.x.cuStreamSynchronize(null) };
        }
        unsafe { self.x.cuMemFree_v2(stage) };
        rc
    }

    fn bytes_of(&self, s: &Slot) -> usize {
        let per = match self.fmt {
            0 => 4.0,
            1 => 2.0,
            _ => 1.125,
        };
        (2.0 * per * (s.cap * s.kw) as f64) as usize
    }
    /// The bytes of every buffer of the session: the caches and the convolutions' rings.
    fn held_bytes(&self) -> usize {
        self.slots
            .iter()
            .map(|s| self.bytes_of(s) + s.hist_len.iter().sum::<usize>() * 4)
            .sum()
    }
    /// Writes what the session holds now into [`HELD`] (its entry made when it has none).
    fn note_held(&self) {
        let cur = self.held_bytes();
        let mut h = held();
        match h.iter_mut().find(|e| e.id == self.id) {
            Some(e) => e.cur = cur,
            None => h.push(Held {
                id: self.id,
                engine: self.engine,
                cur,
                target: 0,
            }),
        }
    }
    /// The room its request was promised ([`Held::target`]; 0: none any more).
    fn promise(&self, target: usize) {
        if let Some(e) = held().iter_mut().find(|e| e.id == self.id) {
            e.target = target;
        }
        if target == 0 {
            room_changed();
        }
    }
    /// Whether every slot holds `pos` positions already (nothing to grow for them).
    fn holds(&self, pos: usize) -> bool {
        self.slots.iter().all(|s| s.cap >= pos.min(s.ring))
    }
}

/// The positions a session's caches start with room for (`OXINFER_INKLING_SESS_MIN=N`, 512
/// unless set; from 4096 the sliding layers' rings are whole from the start too, which is what
/// every session started with).
fn sess_min() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("OXINFER_INKLING_SESS_MIN")
            .ok()
            .and_then(|v| v.parse().ok())
            .map_or(512, |n: usize| n.clamp(256, 1 << 20))
    })
}

/// The device sessions alive (`OXINFER_INKLING_SESS_MAX`).
static LIVE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

impl Drop for DevSess {
    fn drop(&mut self) {
        let t_drop = std::time::Instant::now();
        // (Sessions kept on the host for want of device memory may try the device again.)
        crate::inkling::DEV_FREED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        LIVE.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        held().retain(|e| e.id != self.id);
        room_changed();
        if !self.bind() {
            return;
        }
        self.drop_graph();
        for s in &self.slots {
            for p in [s.k, s.v, s.ks, s.vs].into_iter().chain(s.hist) {
                if p != 0 {
                    unsafe { self.x.cuMemFree_v2(p) };
                }
            }
        }
        if debugging() {
            debug(&format!(
                "a session's buffers freed in {:.3} s (at {:.3} s)",
                t_drop.elapsed().as_secs_f64(),
                stamp()
            ));
        }
    }
}

impl DevSession for DevSess {
    fn clone_box(&self) -> Box<dyn DevSession> {
        assert!(self.bind(), "inkling cuda: context");
        let copy = |p: u64, n: usize| -> u64 {
            if p == 0 {
                return 0;
            }
            let d = DevSess::alloc(&self.x, n).expect("inkling cuda: out of device memory copying a session");
            unsafe { self.x.cuMemcpyDtoDAsync_v2(d, p, n, std::ptr::null_mut()) };
            d
        };
        let el = match self.fmt {
            0 => 4,
            1 => 2,
            _ => 1,
        };
        let slots = self
            .slots
            .iter()
            .map(|s| {
                let n = s.cap * s.kw;
                Slot {
                    k: copy(s.k, n * el),
                    v: copy(s.v, n * el),
                    ks: copy(s.ks, n / 32 * 4),
                    vs: copy(s.vs, n / 32 * 4),
                    cap: s.cap,
                    ring: s.ring,
                    kw: s.kw,
                    hist: std::array::from_fn(|i| copy(s.hist[i], s.hist_len[i] * 4)),
                    hist_len: s.hist_len,
                }
            })
            .collect();
        unsafe { self.x.cuStreamSynchronize(std::ptr::null_mut()) };
        LIVE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let copy = DevSess {
            x: self.x.clone(),
            ctx: self.ctx,
            slots,
            fmt: self.fmt,
            graphs: Vec::new(),
            engine: self.engine,
            fresh: self.fresh,
            stream: self.stream,
            id: SESS_IDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
        };
        copy.note_held();
        Box::new(copy)
    }
    /// The buffers zeroed, as [`Engine::new_sess`] leaves them (the caches and the rings are by
    /// position, so the captured passes stay good).
    fn reset(&mut self) -> bool {
        if !self.fresh || !self.bind() {
            return false;
        }
        let el = match self.fmt {
            0 => 4,
            1 => 2,
            _ => 1,
        };
        // On the passes' stream, before the session's next pass there: nothing is waited for
        // (another request's passes may be queued on it).
        let mut rc = 0;
        for s in &self.slots {
            let n = s.cap * s.kw;
            let bufs = [(s.k, n * el), (s.v, n * el), (s.ks, n / 32 * 4), (s.vs, n / 32 * 4)];
            for (p, bytes) in bufs.into_iter().chain((0..4).map(|i| (s.hist[i], s.hist_len[i] * 4))) {
                if p != 0 {
                    rc |= unsafe { self.x.cuMemsetD8Async(p, 0, bytes.max(256), self.stream) };
                }
            }
        }
        rc == 0
    }
    fn bytes(&self) -> usize {
        self.slots.iter().map(|s| self.bytes_of(s)).sum()
    }
    fn as_any(&mut self) -> &mut dyn std::any::Any {
        self
    }
    /// Nothing to undo: the caches are by position (the sliding rings keep `CHUNK` rows more
    /// than the window), and so are the convolutions' rings.
    fn truncate(&mut self, pos: usize, len: usize) -> bool {
        pos - len <= ROLLBACK
    }
    /// Read from the device buffers in place (nothing runs between two passes: each ends with
    /// its stream synchronized): the sliding slots' last window of rows and the convolution
    /// rings' rows before `pos`. The session stays on the device.
    fn checkpoint(&self, pos: usize, shape: &[LayerState], keep: &[usize]) -> Option<Vec<SlotCheckpoint>> {
        if !device_checkpoints() || shape.len() != self.slots.len() || keep.len() != self.slots.len() || !self.bind() {
            return None;
        }
        let t_ckpt = std::time::Instant::now();
        let mode = [KvCache::F32, KvCache::F16, KvCache::Q8][self.fmt as usize];
        let el = [4usize, 2, 1][self.fmt as usize];
        let mut rc = 0;
        let mut out = Vec::with_capacity(self.slots.len());
        // What to read, (host address, device address, bytes): read together below.
        let mut pieces: Vec<(usize, u64, usize)> = Vec::new();
        for ((s, st), &k) in self.slots.iter().zip(shape).zip(keep) {
            let lo = if k > 0 { pos.saturating_sub(k) } else { pos };
            let (kw, n) = (s.kw, pos - lo);
            if n > s.cap || st.hist.iter().zip(&s.hist_len).any(|(hr, &len)| hr.rows.len() != len) {
                return None;
            }
            let mut read = |dev: u64, devs: u64| -> KvRows {
                let mut kr = KvRows::new(mode);
                let dst: *mut u8 = match mode {
                    KvCache::F32 => {
                        kr.f = vec![0f32; n * kw];
                        crate::cuda::touch_before_download(&mut kr.f);
                        kr.f.as_mut_ptr() as *mut u8
                    }
                    KvCache::F16 => {
                        kr.h = vec![0u16; n * kw];
                        crate::cuda::touch_before_download(&mut kr.h);
                        kr.h.as_mut_ptr() as *mut u8
                    }
                    KvCache::Q8 => {
                        kr.q = vec![0i8; n * kw];
                        kr.s = vec![0f32; n * kw / 32];
                        crate::cuda::touch_before_download(&mut kr.q);
                        kr.q.as_mut_ptr() as *mut u8
                    }
                };
                for (p0, p1) in runs(lo, pos, s.cap) {
                    let (r, at, c) = (p0 - lo, p0 % s.cap, p1 - p0);
                    // `c` rows from row `r` of the `n` rows just allocated, read from rows
                    // `at..at + c` of the slot's `cap` rows.
                    // SAFETY: an address inside the `n * kw * el` bytes of `dst`.
                    let to = unsafe { dst.add(r * kw * el) } as usize;
                    pieces.push((to, dev + (at * kw * el) as u64, c * kw * el));
                    if mode == KvCache::Q8 {
                        let g = kw / 32;
                        pieces.push((kr.s[r * g..].as_mut_ptr() as usize, devs + (at * g * 4) as u64, c * g * 4));
                    }
                }
                kr
            };
            let (kr, vr) = (read(s.k, s.ks), read(s.v, s.vs));
            let mut conv: [Vec<f32>; 4] = Default::default();
            for ((c, hr), &hp) in conv.iter_mut().zip(&st.hist).zip(&s.hist) {
                let (back, ch) = (hr.back, hr.ch);
                c.resize(back * ch, 0.0);
                for j in 0..back {
                    let slot = hr.slot(pos as isize - (back - j) as isize);
                    // Row `j` of the `back` rows of `c`, from row `slot` of the ring.
                    pieces.push((c[j * ch..].as_mut_ptr() as usize, hp + (slot * ch * 4) as u64, ch * 4));
                }
            }
            out.push(SlotCheckpoint {
                first: lo,
                k: kr,
                v: vr,
                conv,
            });
        }
        // (The vectors the pieces point into are in `out` now: moved, their memory where it
        // was.)
        let t_sync = std::time::Instant::now();
        rc |= self.copy_pieces(&pieces, true);
        if debugging() {
            let bytes: usize = out
                .iter()
                .map(|c| {
                    let kv = |r: &KvRows| r.f.len() * 4 + r.h.len() * 2 + r.q.len() + r.s.len() * 4;
                    kv(&c.k) + kv(&c.v) + c.conv.iter().map(|v| v.len() * 4).sum::<usize>()
                })
                .sum();
            debug(&format!(
                "a checkpoint at {pos}: {:.1} MB in {} pieces read from the device in {:.3} s ({:.3} s of it the copies; at {:.3} s)",
                bytes as f64 / 1e6,
                pieces.len(),
                t_ckpt.elapsed().as_secs_f64(),
                t_sync.elapsed().as_secs_f64(),
                stamp()
            ));
        }
        (rc == 0).then_some(out)
    }
    /// Written into the device buffers in place: the sliding slots' rows of the checkpoint and
    /// the convolution rings' rows before its position (the full slots hold every row by
    /// position). Everything is checked before anything is written.
    fn restore(&mut self, cp: &Checkpoint, shape: &[LayerState]) -> bool {
        let pos = cp.pos;
        if !device_checkpoints() || cp.slots.len() != self.slots.len() || shape.len() != self.slots.len() || !self.bind() {
            return false;
        }
        let mode = [KvCache::F32, KvCache::F16, KvCache::Q8][self.fmt as usize];
        let el = [4usize, 2, 1][self.fmt as usize];
        for ((s, c), st) in self.slots.iter().zip(&cp.slots).zip(shape) {
            // (A cache still growing holds its rows by position, unwrapped: none past its end.)
            if c.first > pos || (s.cap < s.ring && pos > s.cap) {
                return false;
            }
            let n = (pos - c.first) * s.kw;
            let held = |r: &KvRows| {
                n == 0
                    || r.mode == mode
                        && match mode {
                            KvCache::F32 => r.f.len() == n,
                            KvCache::F16 => r.h.len() == n,
                            KvCache::Q8 => r.q.len() == n && r.s.len() == n / 32,
                        }
            };
            let conv_ok = c
                .conv
                .iter()
                .zip(&st.hist)
                .zip(&s.hist_len)
                .all(|((v, hr), &len)| hr.rows.len() == len && v.len() == hr.back * hr.ch);
            if pos - c.first > s.cap || !held(&c.k) || !held(&c.v) || !conv_ok {
                return false;
            }
        }
        let t_restore = std::time::Instant::now();
        // What to write, (host address, device address, bytes): written together below.
        let mut pieces: Vec<(usize, u64, usize)> = Vec::new();
        for ((s, c), st) in self.slots.iter().zip(&cp.slots).zip(shape) {
            let kw = s.kw;
            for (rows, dev, devs) in [(&c.k, s.k, s.ks), (&c.v, s.v, s.vs)] {
                for (p0, p1) in runs(c.first, pos, s.cap) {
                    let (r, at, n) = (p0 - c.first, p0 % s.cap, p1 - p0);
                    let src: *const c_void = match mode {
                        KvCache::F32 => rows.f[r * kw..].as_ptr() as *const c_void,
                        KvCache::F16 => rows.h[r * kw..].as_ptr() as *const c_void,
                        KvCache::Q8 => rows.q[r * kw..].as_ptr() as *const c_void,
                    };
                    // `n` rows from row `r` of the checkpoint's (their count checked above),
                    // into rows `at..at + n` of the slot's `cap` rows.
                    pieces.push((src as usize, dev + (at * kw * el) as u64, n * kw * el));
                    if mode == KvCache::Q8 {
                        let g = kw / 32;
                        pieces.push((rows.s[r * g..].as_ptr() as usize, devs + (at * g * 4) as u64, n * g * 4));
                    }
                }
            }
            for ((v, hr), &hp) in c.conv.iter().zip(&st.hist).zip(&s.hist) {
                let (back, ch) = (hr.back, hr.ch);
                for j in 0..back {
                    let slot = hr.slot(pos as isize - (back - j) as isize);
                    // Row `j` of the checkpoint's `back` rows into row `slot` of the ring.
                    pieces.push((v[j * ch..].as_ptr() as usize, hp + (slot * ch * 4) as u64, ch * 4));
                }
            }
        }
        let rc = self.copy_pieces(&pieces, false);
        assert!(rc == 0, "inkling cuda: restoring a checkpoint failed ({rc})");
        if debugging() {
            debug(&format!(
                "a checkpoint at {pos}: {:.1} MB in {} pieces written to the device in {:.3} s (at {:.3} s)",
                pieces.iter().map(|p| p.2).sum::<usize>() as f64 / 1e6,
                pieces.len(),
                t_restore.elapsed().as_secs_f64(),
                stamp()
            ));
        }
        true
    }
}

/// `OXINFER_INKLING_CKPT_STAGE=0`: a checkpoint's pieces each as a transfer of its own
/// ([`DevSess::copy_pieces`]).
fn staged_copies() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OXINFER_INKLING_CKPT_STAGE").map_or(true, |v| v != "0"))
}

/// Checkpoints taken from and restored into the device session (`OXINFER_INKLING_DEV_CKPT=0`:
/// the session moves to the host for them, as before, for comparisons).
fn device_checkpoints() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OXINFER_INKLING_DEV_CKPT").map_or(true, |v| v != "0"))
}

/// A LoRA update of a launch (`LoraJob` in the kernels).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct LoraJob {
    a: u64,
    bt: u64,
    st: u64,
    x: u64,
    y: u64,
    n_in: u32,
    n_out: u32,
    r: u32,
    xs: u32,
    ys: u32,
    _p: u32,
}

/// A LoRA update on the device: `A` (`[r, n_in]`), `B` transposed (`[r, n_out]`).
struct DLora {
    a: u64,
    bt: u64,
    r: usize,
    n_in: usize,
    n_out: usize,
    /// Its strength's place in [`LoraSet::st`].
    idx: usize,
}

/// The projections of a layer that take LoRA updates ([`LoraSet::layers`]): the attention's, the
/// dynamic convolutions' and, from `L_GATES`, down, forget and gain of the query, key, value and
/// MLP message gates.
const L_Q: usize = 0;
const L_K: usize = 1;
const L_V: usize = 2;
const L_R: usize = 3;
const L_GATE: usize = 4;
const L_SINK: usize = 5;
const L_O: usize = 6;
const L_KPROJ: usize = 7;
const L_VPROJ: usize = 8;
const L_GATES: usize = 9;
const L_SITES: usize = L_GATES + 12;
/// The highest rank `lora_k` takes (its shared `u`).
const LORA_MAX_RANK: usize = 256;

/// The runtime LoRA updates of the model's weights as the engine runs them, built from the model
/// at the first pass after the set of attached adapters changed
/// ([`DevEngine::adapters_changed`]): retired updates are left out.
#[derive(Default)]
struct LoraSet {
    /// Per layer, per projection (`L_*`), its chained updates.
    layers: Vec<Vec<Vec<DLora>>>,
    head: Vec<DLora>,
    /// The strengths (`[handles.len()]` f32), written before each pass that reads one.
    st: u64,
    handles: Vec<crate::lora::Strength>,
    /// The strengths of the updates without a kernel: a pass with one of them on is the CPU's.
    blocked: Vec<crate::lora::Strength>,
    /// This set's device allocations.
    bufs: Vec<u64>,
    /// Counts the sets built (a captured pass launches one set's buffers).
    generation: u64,
}

impl LoraSet {
    /// The updates to launch in a pass now: those whose strength is not 0.
    fn pass(&self) -> LoraPass {
        let st: Vec<f32> = self.handles.iter().map(|h| h.get()).collect();
        let on: Vec<bool> = st.iter().map(|&v| v != 0.0).collect();
        let mut sig = 0u64;
        if on.iter().any(|&b| b) {
            // (FNV-1a over the generation and the switches; never 0.)
            sig = 0xcbf2_9ce4_8422_2325 ^ self.generation;
            for &b in &on {
                sig = (sig ^ (1 + b as u64)).wrapping_mul(0x0000_0100_0000_01b3);
            }
            sig |= 1;
        }
        LoraPass {
            st_dev: self.st,
            st,
            on,
            sig,
        }
    }

    /// Whether an update without a kernel is switched on.
    fn is_blocked(&self) -> bool {
        self.blocked.iter().any(|h| h.get() != 0.0)
    }
}

/// The LoRA updates of one pass ([`LoraSet::pass`]).
struct LoraPass {
    st_dev: u64,
    st: Vec<f32>,
    on: Vec<bool>,
    /// 0 without updates; else the set and the updates launched (a captured pass is replayed
    /// only for the same ones).
    sig: u64,
}

impl LoraPass {
    /// A pass without updates.
    #[cfg(test)]
    fn off() -> LoraPass {
        LoraPass {
            st_dev: 0,
            st: Vec::new(),
            on: Vec::new(),
            sig: 0,
        }
    }

    fn any(&self, ds: &[Vec<DLora>]) -> bool {
        ds.iter().flatten().any(|d| self.on[d.idx])
    }
}

/// Projection `i` of a layer's updates (`ll` empty: none).
fn site(ll: &[Vec<DLora>], i: usize) -> &[DLora] {
    ll.get(i).map_or(&[], |v| &v[..])
}

struct DLoop {
    /// down, forget, gain of the query, key, value and MLP gates.
    gates: [(Dw, Dw, Dw); 4],
    /// `[4, H]`.
    query: u64,
}

struct DLayer {
    q: Dw,
    k: Dw,
    v: Dw,
    r: Dw,
    gate: Dw,
    sink: Dw,
    o: Dw,
    kproj: Option<Dw>,
    vproj: Option<Dw>,
    q_scale: u64,
    r_scale: u64,
    rel: u64,
    k_taps: u64,
    v_taps: u64,
    attn_taps: u64,
    mlp_taps: u64,
    /// One norm, or the query, key and value ones.
    ln: Vec<u64>,
    ln_post: u64,
    /// The attention residual's queries before the attention and their count (1 or 3).
    attn_query: Option<(u64, usize)>,
    mlp_query: u64,
    router: Dw,
    bias: u64,
    gu: Dw,
    dn: Dw,
    inter: bool,
    looped: Option<DLoop>,
    window: usize,
    extent: usize,
    nh: usize,
    nkv: usize,
    full: bool,
    boundary: bool,
}

/// The activation buffers of a pass of up to [`CHUNK`] tokens (one pass at a time).
struct Arena {
    info: u64,
    /// The positions of a pass of rows ([`Engine::run_rows`]): an `info` per row.
    infos: u64,
    /// The sessions' state of a pass of rows, `[slot][MV_T]` [`RowSt`] (the row's session's
    /// buffers for that layer application), written before the pass.
    rowtab: u64,
    x: u64,
    pre_x: u64,
    bank_x: u64,
    a: u64,
    hn: u64,
    hn2: u64,
    o: u64,
    out: u64,
    states: Vec<u64>,
    msgs: [u64; 4],
    mixed: [u64; 3],
    gated: [u64; 3],
    xn: [u64; 3],
    cat: u64,
    gd: u64,
    gf: u64,
    gg: u64,
    q: u64,
    r: u64,
    g: u64,
    sink: u64,
    k: u64,
    v: u64,
    kd: u64,
    vd: u64,
    att: u64,
    part: u64,
    logits: u64,
    ids: u64,
    wts: u64,
    mid: u64,
    dmoe: u64,
    perm: u64,
    inv: u64,
    tok: u64,
    wrow: u64,
    tiles: u64,
    ntiles: u64,
    cnt: u64,
    /// Captured streams, `[MAX_CAPTURE][tokens][hidden]`.
    cap: u64,
    /// The unembedding of up to 16 rows.
    head: u64,
    head_out: u64,
}

pub(super) struct Engine {
    cu: Arc<Cu>,
    x: Arc<Cux>,
    ctx: *mut c_void,
    module: F,
    stream: F,
    funcs: HashMap<&'static str, F>,
    kfuncs: HashMap<u32, [F; NKF]>,
    /// [`default_lanes`]: the kernels the module was built with.
    lanes: usize,
    /// `OXINFER_INKLING_PROFILE=1`: time per kernel (calls, seconds), launches synchronized.
    prof: Option<Mutex<HashMap<usize, (u64, f64)>>>,
    /// Two buffers of a pass's `[tokens, hidden]` for the prefill convolutions (0: none yet).
    conv_scratch: (u64, u64),
    /// The split halves of a GEMM's input (hi, lo, capacity in half pairs).
    xsplit: (u64, u64, usize),
    /// Launches whose events are not read yet (function, start, end).
    pending: Mutex<Vec<(usize, usize, usize)>>,
    owned: Mutex<Vec<u64>>,
    layers: Vec<DLayer>,
    head: Dw,
    final_norm: u64,
    final_query: u64,
    arena: Mutex<Arena>,
    h: usize,
    vocab: usize,
    unpadded: usize,
    softcap: f32,
    eps: f32,
    conv_k: usize,
    d_rel: usize,
    window: usize,
    k_top: usize,
    ne: usize,
    mi: usize,
    route_scale: f32,
    beta: f32,
    lbeta: f32,
    clip_qk: f32,
    clip_rel: f32,
    alpha: f64,
    n_floor: f64,
    max_heads: usize,
    max_kv_heads: usize,
    rank: usize,
    /// The LoRA side paths (locked after the arena, for the whole of a pass).
    lora: Mutex<LoraSet>,
    /// The adapters attached to the model changed since `lora` was built.
    lora_stale: AtomicBool,
    /// Captured passes of rows ([`Engine::run_rows`]), the most recently used last.
    row_graphs: Mutex<Vec<RowGraph>>,
    /// The GEMMs' operands whatever the process-wide setting ([`split_gemm`]) says: the kernel
    /// tests' engines take the split, as their tolerances are its.
    gemm_split: Option<bool>,
}
// SAFETY: as DevSess; one pass at a time (the arena's lock).
unsafe impl Send for Engine {}
unsafe impl Sync for Engine {}

impl Drop for Engine {
    fn drop(&mut self) {
        if let Some(p) = &self.prof {
            let p = p.lock().unwrap();
            let mut v: Vec<(String, (u64, f64))> = p.iter().map(|(&f, &e)| (self.name_of(f), e)).collect();
            v.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
            let tot: f64 = v.iter().map(|e| e.1.1).sum();
            eprintln!("[inkling cuda profile: {:.3} s in kernels (CUDA events around each launch)]", tot);
            for (n, (c, t)) in v {
                eprintln!(
                    "  {n:<14} {c:>8} calls {:>9.3} ms {:>6.1}%  {:>7.1} us/call",
                    t * 1e3,
                    100.0 * t / tot,
                    t * 1e6 / c as f64
                );
            }
        }
        if unsafe { self.x.cuCtxSetCurrent(self.ctx) } != 0 {
            return;
        }
        unsafe {
            self.x.cuStreamSynchronize(self.stream);
            for g in self.row_graphs.lock().unwrap_or_else(|p| p.into_inner()).drain(..) {
                self.x.cuGraphExecDestroy(g.exec);
                self.x.cuGraphDestroy(g.graph);
            }
            for &p in self.owned.lock().unwrap().iter() {
                self.x.cuMemFree_v2(p);
            }
            for &p in self.lora.lock().unwrap_or_else(|p| p.into_inner()).bufs.iter() {
                self.x.cuMemFree_v2(p);
            }
            self.x.cuStreamDestroy_v2(self.stream);
            self.x.cuModuleUnload(self.module);
        }
    }
}

/// The module for the weight kinds `kinds`.
pub(super) fn kernel_source(kinds: &[u32], lanes: usize) -> String {
    let mut s = crate::cuda::ggml_tables_src();
    if lanes > 0 {
        s.push_str(&format!("#define LANE_BLOCKS {lanes}\n"));
    }
    for k in kinds {
        s.push_str(&format!("#define HAS_{k} 1\n"));
    }
    s.push_str(include_str!("inkling_cuda.cu"));
    s
}

/// The module for `src` ([`CudaBackend::cached_module`]: compiled once per machine).
fn cached_module(be: &CudaBackend, src: &str, kinds: &[u32], lanes: usize) -> Result<F> {
    let ks: Vec<String> = kinds.iter().map(|k| k.to_string()).collect();
    let lb = if lanes > 0 { format!("-lb{lanes}") } else { String::new() };
    be.cached_module(src, &format!("inkling-{{sm}}-{}{lb}", ks.join("-")), "inkling.cu")
}

/// The rows that share a block of the input in the matvec and expert kernels whose lanes take
/// whole blocks of 32 values (`LANE_BLOCKS` in `inkling_cuda.cu`), or 0 for the kernels with a
/// lane per 4 values. On by default on unified-memory devices (measured on a DGX Spark's GB10,
/// where the matvecs are bound by their loads and arithmetic: docs/inkling.md);
/// `OXINFER_INKLING_LANES=N` sets it (2 or 4; 0: off).
fn default_lanes() -> usize {
    static ENV: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let env = *ENV.get_or_init(|| std::env::var("OXINFER_INKLING_LANES").ok().and_then(|v| v.parse().ok()));
    match env {
        Some(n) if n == 0 || n == 2 || n == 4 => n,
        _ if crate::cuda::integrated() => 2,
        _ => 0,
    }
}

/// `lb_groups` of `inkling_cuda.cu`: the row groups a warp takes so that its lanes, each group
/// starting `nb mod 32` blocks further round, walk the same number of blocks of rows of `nb`.
fn lb_groups(nb: usize) -> usize {
    match nb % 32 {
        0 => 1,
        e => 32 >> e.trailing_zeros(),
    }
}

const FIXED: [&str; 56] = [
    "moe_dsum",
    "sconv_r",
    "kv_store_r",
    "attnr_f32_1",
    "attnr_f16_1",
    "attnr_q8_1",
    "attnr_f32_2",
    "attnr_f16_2",
    "attnr_q8_2",
    "attnr_f32_3",
    "attnr_f16_3",
    "attnr_q8_3",
    "attnr_f32_4",
    "attnr_f16_4",
    "attnr_q8_4",
    "attnt_f32_1",
    "attnt_f16_1",
    "attnt_q8_1",
    "attnt_f32_2",
    "attnt_f16_2",
    "attnt_q8_2",
    "attnt_f32_3",
    "attnt_f16_3",
    "attnt_q8_3",
    "split_rows",
    "sconv_par",
    "sconv_hist",
    "rms_rows",
    "mix_1",
    "mix_3",
    "mix_4",
    "gate_cat",
    "gate_mix",
    "add_k",
    "sconv",
    "vec_post",
    "kv_store",
    "attn_f32_1",
    "attn_f16_1",
    "attn_q8_1",
    "attn_f32_2",
    "attn_f16_2",
    "attn_q8_2",
    "attn_f32_3",
    "attn_f16_3",
    "attn_q8_3",
    "attn_f32_4",
    "attn_f16_4",
    "attn_q8_4",
    "attn_merge",
    "route_k",
    "moe_plan",
    "moe_rows",
    "moe_combine",
    "softcap_k",
    "lora_k",
];

fn ceil(a: usize, b: usize) -> u32 {
    a.div_ceil(b) as u32
}

impl Engine {
    /// The engine for `m` on the active CUDA backend, or None (the CPU path).
    pub(super) fn new(m: &Inkling2Model) -> Option<Engine> {
        if std::env::var("OXINFER_INKLING_GPU").is_ok_and(|v| v == "0") || !crate::gpu::decode_enabled() {
            return None;
        }
        let be: &'static CudaBackend = crate::gpu::active()?.as_any()?.downcast_ref::<CudaBackend>()?;
        Self::new_on(be, m)
    }

    /// [`Self::new`] on the backend `be`.
    fn new_on(be: &CudaBackend, m: &Inkling2Model) -> Option<Engine> {
        if m.stream.is_some() {
            debug("streamed weights");
            return None;
        }
        let c = &m.cfg;
        for hd in [c.full, c.swa] {
            if hd.head_dim != 128 || hd.heads % hd.kv_heads != 0 || hd.heads / hd.kv_heads > 4 {
                debug("head layout (needs heads of 128, at most 4 query heads per key/value head)");
                return None;
            }
        }
        let h = c.hidden_size;
        let mi = c.moe_intermediate_size;
        if !h.is_multiple_of(64)
            || !mi.is_multiple_of(32)
            || c.d_rel > 32
            || c.conv_kernel_size > 8
            || c.conv_kernel_size < 2
            || c.n_routed_experts > 256
            || c.num_experts_per_tok > 32
        {
            debug("sizes");
            return None;
        }
        let rank = c.loop_cfg.map_or(0, |l| l.gate_rank);
        if !rank.is_multiple_of(32) {
            debug("gate rank");
            return None;
        }
        // Every weight as stored, and the kinds they need.
        let mut kinds: Vec<u32> = vec![0];
        let mut total = 0usize;
        let mut lins: Vec<&Lin> = vec![&m.lm_head];
        for l in &m.layers {
            let a = &l.attn;
            lins.extend([&a.q, &a.k, &a.v, &a.r, &a.gate, &a.sink, &a.o]);
            for cv in [&a.k_conv, &a.v_conv] {
                if let KvConv::Dynamic { proj, .. } = cv {
                    lins.push(proj);
                }
            }
            if let Some(li) = &l.looped {
                for g in &li.gates {
                    lins.extend([&g.down, &g.forget, &g.gain]);
                }
            }
            for gu in &l.experts.gate_up {
                match gu {
                    crate::moe::GateUp::Fused(w) => lins.push(w),
                    crate::moe::GateUp::Split(..) => {
                        debug("split gate / up experts");
                        return None;
                    }
                }
            }
            lins.extend(l.experts.down.iter());
            if !matches!(l.experts.act, crate::moe::Act::Situ { .. }) {
                debug("expert activation");
                return None;
            }
        }
        if c.num_experts_per_tok > MOE_K_MAX {
            debug("more experts a token than the kernels take");
            return None;
        }
        for l in &lins {
            let Some(hw) = host_w(l, 1) else {
                debug("a weight kind without a kernel or a folded weight");
                return None;
            };
            if !kinds.contains(&hw.kind) {
                kinds.push(hw.kind);
            }
            total += hw.data.len() + hw.scales.as_ref().map_or(0, |s| s.0.len() * 4);
        }
        kinds.sort_unstable();
        let mut e = match Self::bare(be, &kinds) {
            Ok(e) => e,
            Err(err) => {
                eprintln!("[inkling cuda: {err}]");
                return None;
            }
        };
        let (mut free, mut tot) = (0usize, 0usize);
        unsafe { e.x.cuMemGetInfo_v2(&mut free, &mut tot) };
        let free = crate::cuda::usable_free(free, tot);
        let arena_bytes = Self::arena_bytes(m);
        if free < total + arena_bytes + RESERVE || crate::cuda::plan_room_denied() {
            // (A card that could hold them, were it not for what it holds just now: other
            // sessions' or another process's. That is told as no room, and tried again.)
            if total + arena_bytes + RESERVE <= tot {
                crate::gpu::decode::alloc_failed(free >> 20);
            }
            debug(&format!(
                "{:.1} GB of weights and {:.1} GB of activations do not fit in {:.1} GB of free device memory",
                total as f64 / 1e9,
                arena_bytes as f64 / 1e9,
                free as f64 / 1e9
            ));
            return None;
        }
        let t0 = std::time::Instant::now();
        // On a unified-memory device the checkpoint is mapped, and the driver copies pages that
        // are not in the page table yet at 0.3 GB/s (`cuda::touch_before_upload`): every weight's
        // pages are read first, in one pass of the thread pool.
        let pages: Vec<&[u8]> = lins.iter().filter_map(|l| host_w(l, 1)).map(|hw| hw.data).collect();
        crate::cuda::touch_all_before_upload(&pages);
        let t_pages = t0.elapsed().as_secs_f64();
        e.h = h;
        e.vocab = c.vocab_size;
        e.unpadded = c.unpadded_vocab_size;
        e.softcap = c.final_logit_softcapping as f32;
        e.eps = c.rms_norm_eps as f32;
        e.conv_k = c.conv_kernel_size;
        e.d_rel = c.d_rel;
        e.window = c.sliding_window_size;
        e.k_top = c.num_experts_per_tok;
        e.ne = c.n_routed_experts;
        e.mi = mi;
        e.route_scale = c.route_scale as f32;
        e.clip_qk = c.qk_l2_clip_threshold as f32;
        e.clip_rel = c.rel_l2_clip_threshold as f32;
        e.alpha = c.log_scaling_alpha;
        e.n_floor = c.log_scaling_n_floor;
        e.max_heads = c.full.heads.max(c.swa.heads);
        e.max_kv_heads = c.full.kv_heads.max(c.swa.kv_heads);
        e.rank = rank;
        let kfuncs = e.kfuncs.clone();
        // (What fails from here on with the device short of memory, another process having
        // taken it meanwhile, is for want of room too.)
        let short = |e: &Engine| {
            let (mut free, mut tot) = (0usize, 0usize);
            unsafe { e.x.cuMemGetInfo_v2(&mut free, &mut tot) };
            let free = crate::cuda::usable_free(free, tot);
            if free < arena_bytes + RESERVE {
                crate::gpu::decode::alloc_failed(free >> 20);
            }
        };
        match e.upload_model(m, &kfuncs) {
            Ok(()) => {}
            Err(err) => {
                debug(&format!("upload: {err}"));
                short(&e);
                return None;
            }
        }
        let Some(arena) = e.make_arena(m) else {
            short(&e);
            return None;
        };
        *e.arena.lock().unwrap() = arena;
        let cw = (CHUNK * h.max(e.max_kv_heads * 128)) * 4;
        let scratch = |e: &Engine, bytes: usize| {
            let p = e.alloc(bytes).ok();
            if p.is_none() {
                short(e);
            }
            p
        };
        e.conv_scratch = (scratch(&e, cw)?, scratch(&e, cw)?);
        // The largest GEMM input: a chunk of the widest projection input, or the experts' rows.
        let widest = (2 * h).max(e.max_heads * 128).max(mi);
        let pairs = (CHUNK * widest).max(CHUNK * e.k_top * mi) / 2;
        e.xsplit = (scratch(&e, pairs * 4)?, scratch(&e, pairs * 4)?, pairs);
        debug(&format!(
            "{:.1} GB of weights on the device in {:.1} s ({t_pages:.1} s reading their pages; kinds {kinds:?}, lanes {})",
            total as f64 / 1e9,
            t0.elapsed().as_secs_f64(),
            e.lanes
        ));
        Some(e)
    }

    /// The kernels for weight kinds `kinds` (sorted) on `be`'s context, and nothing else.
    fn bare(be: &CudaBackend, kinds: &[u32]) -> Result<Engine> {
        Self::bare_with(be, kinds, default_lanes())
    }

    /// [`Self::bare`] with the kernels of `lanes` ([`default_lanes`]).
    fn bare_with(be: &CudaBackend, kinds: &[u32], lanes: usize) -> Result<Engine> {
        let x: Arc<Cux> = {
            use dlsym::Bindings;
            // SAFETY: libcuda is already initialised by the backend.
            Arc::new(
                unsafe { Cux::open_first(crate::platform::gpu::cuda::CANDIDATES.iter().copied()) }.map_err(|e| anyhow!("libcuda: {e}"))?,
            )
        };
        let ctx = be.context().ok_or_else(|| anyhow!("no context"))?;
        let module = cached_module(be, &kernel_source(kinds, lanes), kinds, lanes)?;
        let get = |name: &str| -> Result<F> {
            let cn = CString::new(name)?;
            let mut f = std::ptr::null_mut();
            if unsafe { x.cuModuleGetFunction(&mut f, module, cn.as_ptr()) } != 0 {
                bail!("kernel {name} missing");
            }
            Ok(f)
        };
        let mut funcs: HashMap<&'static str, F> = HashMap::new();
        for n in FIXED {
            funcs.insert(n, get(n)?);
        }
        let mut kfuncs: HashMap<u32, [F; NKF]> = HashMap::new();
        for &k in kinds {
            kfuncs.insert(
                k,
                [
                    get(&format!("mv_{k}"))?,
                    get(&format!("gemm_{k}"))?,
                    get(&format!("moe_gu_{k}"))?,
                    get(&format!("moe_dn_{k}"))?,
                    get(&format!("mvm_{k}"))?,
                    get(&format!("gate_down_{k}"))?,
                    get(&format!("gate_out_{k}"))?,
                    get(&format!("gemmi_{k}"))?,
                    get(&format!("gate_down_t_{k}"))?,
                    get(&format!("mvt_{k}"))?,
                    get(&format!("mvmt_{k}"))?,
                    if be.is_gb10() && lanes == 2 && k == 12 {
                        get("moe_gut_pair_12").or_else(|_| get("moe_gut_12"))?
                    } else {
                        get(&format!("moe_gut_{k}"))?
                    },
                    if be.is_gb10() && lanes == 2 && matches!(k, 6 | 8) {
                        get(&format!("moe_dnt_pair_{k}")).or_else(|_| get(&format!("moe_dnt_{k}")))?
                    } else {
                        get(&format!("moe_dnt_{k}"))?
                    },
                    if be.is_gb10() && matches!(k, 6 | 8 | 12 | 16..=18 | 20 | 22 | 40) {
                        get(&format!("gemmi_group_{k}")).unwrap_or(std::ptr::null_mut())
                    } else {
                        std::ptr::null_mut()
                    },
                ],
            );
        }
        let mut stream = std::ptr::null_mut();
        if unsafe { x.cuStreamCreate(&mut stream, 1) } != 0 {
            bail!("cuStreamCreate failed");
        }
        let null = std::ptr::null_mut();
        Ok(Engine {
            cu: be.driver().clone(),
            x,
            ctx,
            module,
            stream,
            funcs,
            kfuncs,
            lanes,
            prof: std::env::var("OXINFER_INKLING_PROFILE")
                .is_ok_and(|v| v != "0")
                .then(|| Mutex::new(HashMap::new())),
            pending: Mutex::new(Vec::new()),
            conv_scratch: (0, 0),
            xsplit: (0, 0, 0),
            owned: Mutex::new(Vec::new()),
            layers: Vec::new(),
            head: Dw {
                a: WArg::default(),
                kind: 0,
                n_out: 0,
                n_in: 0,
                mv: null,
                gemm: null,
                gu: null,
                dn: null,
                mvm: null,
                gdown: null,
                gout: null,
                gdown_t: null,
                gemmi: null,
                gemmi_group: null,
                mvt: null,
                mvmt: null,
                gut: null,
                dnt: null,
            },
            final_norm: 0,
            final_query: 0,
            arena: Mutex::new(Self::empty_arena()),
            h: 0,
            vocab: 0,
            unpadded: 0,
            softcap: 0.0,
            eps: 1e-6,
            conv_k: 4,
            d_rel: 0,
            window: 0,
            k_top: 0,
            ne: 0,
            mi: 0,
            route_scale: 1.0,
            beta: 0.0,
            lbeta: 0.0,
            clip_qk: 0.0,
            clip_rel: 0.0,
            alpha: 0.0,
            n_floor: 1.0,
            max_heads: 0,
            max_kv_heads: 0,
            rank: 0,
            lora: Mutex::new(LoraSet::default()),
            lora_stale: AtomicBool::new(true),
            row_graphs: Mutex::new(Vec::new()),
            gemm_split: None,
        })
    }

    /// The LoRA side paths for the adapters attached to `m` now, read again from the model when
    /// they changed since the last pass.
    fn lora_set(&self, m: &Inkling2Model) -> MutexGuard<'_, LoraSet> {
        let mut ls = self.lora.lock().unwrap_or_else(|p| p.into_inner());
        if self.lora_stale.swap(false, Ordering::SeqCst) {
            // (No pass is running: each holds this lock. The stream is idle before the buffers
            // of the old set go.)
            assert!(unsafe { self.x.cuCtxSetCurrent(self.ctx) } == 0, "inkling cuda: context");
            unsafe { self.x.cuStreamSynchronize(self.stream) };
            for p in ls.bufs.drain(..) {
                unsafe { self.x.cuMemFree_v2(p) };
            }
            let generation = ls.generation + 1;
            *ls = self.build_lora(m);
            ls.generation = generation;
        }
        ls
    }

    /// The updates attached to `m` on the device ([`LoraSet`]).
    fn build_lora(&self, m: &Inkling2Model) -> LoraSet {
        let mut ls = LoraSet::default();
        // Why updates stay without a side path, and how many.
        let mut why: Vec<(&'static str, usize)> = Vec::new();
        fn block(ls: &mut LoraSet, why: &mut Vec<(&'static str, usize)>, d: &crate::lora::LoraDelta, reason: &'static str) {
            let h = d.strength_handle();
            if !ls.blocked.iter().any(|b| b.same(&h)) {
                ls.blocked.push(h);
            }
            match why.iter_mut().find(|w| w.0 == reason) {
                Some(w) => w.1 += 1,
                None => why.push((reason, 1)),
            }
        }
        fn live<'l>(l: &'l Lin) -> impl Iterator<Item = &'l crate::lora::LoraDelta> {
            l.lora_delta().into_iter().flat_map(|d| d.links()).filter(|d| !d.retired())
        }
        let up = |ls: &mut LoraSet, v: &[f32]| -> Option<u64> {
            let mut d = 0u64;
            if unsafe { self.x.cuMemAlloc_v2(&mut d, (v.len() * 4).max(256)) } != 0 {
                return None;
            }
            ls.bufs.push(d);
            (unsafe { self.htod(d, v.as_ptr() as *const c_void, v.len() * 4) } == 0).then_some(d)
        };
        let add = |ls: &mut LoraSet, why: &mut Vec<(&'static str, usize)>, l: &Lin| -> Vec<DLora> {
            let mut out = Vec::new();
            for d in live(l) {
                let (a, bt, r) = d.factors();
                let (n_out, n_in) = d.shape();
                if r == 0 {
                    continue;
                }
                if r > LORA_MAX_RANK {
                    block(ls, why, d, "a rank over 256");
                    continue;
                }
                if !n_in.is_multiple_of(4) {
                    block(ls, why, d, "an input width that is not a multiple of 4");
                    continue;
                }
                let (Some(da), Some(db)) = (up(ls, a), up(ls, bt)) else {
                    block(ls, why, d, "no device memory for the factors");
                    continue;
                };
                out.push(DLora {
                    a: da,
                    bt: db,
                    r,
                    n_in,
                    n_out,
                    idx: ls.handles.len(),
                });
                ls.handles.push(d.strength_handle());
            }
            out
        };
        for l in &m.layers {
            let a = &l.attn;
            let mut sites: Vec<Vec<DLora>> = Vec::with_capacity(L_SITES);
            for lin in [&a.q, &a.k, &a.v, &a.r, &a.gate, &a.sink, &a.o] {
                sites.push(add(&mut ls, &mut why, lin));
            }
            for cv in [&a.k_conv, &a.v_conv] {
                sites.push(match cv {
                    KvConv::Dynamic { proj, .. } => add(&mut ls, &mut why, proj),
                    KvConv::Static(_) => Vec::new(),
                });
            }
            for g in 0..4 {
                match &l.looped {
                    Some(lp) => {
                        let gt = &lp.gates[g];
                        for lin in [&gt.down, &gt.forget, &gt.gain] {
                            sites.push(add(&mut ls, &mut why, lin));
                        }
                    }
                    None => sites.extend([Vec::new(), Vec::new(), Vec::new()]),
                }
            }
            debug_assert_eq!(sites.len(), L_SITES);
            ls.layers.push(sites);
            for lin in l.experts.lins().into_iter().flatten() {
                for d in live(lin) {
                    block(&mut ls, &mut why, d, "the routed experts");
                }
            }
        }
        ls.head = add(&mut ls, &mut why, &m.lm_head);
        if !ls.handles.is_empty() {
            let zeros = vec![0f32; ls.handles.len()];
            match up(&mut ls, &zeros) {
                Some(st) => ls.st = st,
                None => {
                    // Without the strengths' buffer no side path can run.
                    let hs = std::mem::take(&mut ls.handles);
                    ls.blocked.extend(hs);
                    ls.layers.clear();
                    ls.head.clear();
                    why.push(("no device memory for the strengths", 1));
                }
            }
        }
        debug(&format!(
            "{} LoRA updates on the device, {} adapter strengths without a GPU path",
            ls.handles.len(),
            ls.blocked.len()
        ));
        if !why.is_empty() {
            let list: Vec<String> = why.iter().map(|(r, n)| format!("{n} on {r}")).collect();
            crate::gpu::warn(format!(
                "Inkling-2 on CUDA has no side path for some LoRA updates ({}): the passes of requests with such an adapter switched on run on the CPU",
                list.join(", ")
            ));
        }
        ls
    }

    /// `y += s B (A x)` over `t` rows for each update that is on in this pass, of each job
    /// (updates, x, y, their strides in floats): one launch per 8 updates of different outputs.
    fn lora(&self, lo: &LoraPass, jobs: &[(&[DLora], u64, u64, usize, usize)], t: usize) {
        let mut p = [LoraJob::default(); 8];
        let (mut n, mut cols) = (0usize, 0usize);
        let launch = |p: &[LoraJob; 8], n: usize, cols: usize| {
            if n > 0 {
                self.go(self.f("lora_k"), (t as u32, ceil(cols, 2048), n as u32), 512, &mut args![*p]);
            }
        };
        for &(ds, x, y, xs, ys) in jobs {
            for d in ds.iter().filter(|d| lo.on[d.idx]) {
                debug_assert!(xs.is_multiple_of(4) && d.n_in.is_multiple_of(4));
                // (The jobs of a launch run at once: chained updates of one output take turns.)
                if p[..n].iter().any(|j| j.y == y) {
                    launch(&p, n, cols);
                    (n, cols) = (0, 0);
                }
                p[n] = LoraJob {
                    a: d.a,
                    bt: d.bt,
                    st: lo.st_dev + (d.idx * 4) as u64,
                    x,
                    y,
                    n_in: d.n_in as u32,
                    n_out: d.n_out as u32,
                    r: d.r as u32,
                    xs: xs as u32,
                    ys: ys as u32,
                    _p: 0,
                };
                n += 1;
                cols = cols.max(d.n_out);
                if n == 8 {
                    launch(&p, n, cols);
                    (n, cols) = (0, 0);
                }
            }
        }
        launch(&p, n, cols);
    }

    fn arena_bytes(m: &Inkling2Model) -> usize {
        let c = &m.cfg;
        let (h, t) = (c.hidden_size, CHUNK);
        let nh = c.full.heads.max(c.swa.heads);
        let kw = (c.full.kv_heads * c.full.head_dim).max(c.swa.kv_heads * c.swa.head_dim);
        let tk = t * c.num_experts_per_tok;
        4 * (t * h * 30
            + t * 2 * h
            + 3 * t * nh * 128
            + 2 * t * kw
            + t * nh * 130 * 2
            + tk * (c.moe_intermediate_size + h + 4)
            + 16 * c.vocab_size * 2)
    }

    fn empty_arena() -> Arena {
        Arena {
            info: 0,
            infos: 0,
            rowtab: 0,
            x: 0,
            pre_x: 0,
            bank_x: 0,
            a: 0,
            hn: 0,
            hn2: 0,
            o: 0,
            out: 0,
            states: Vec::new(),
            msgs: [0; 4],
            mixed: [0; 3],
            gated: [0; 3],
            xn: [0; 3],
            cat: 0,
            gd: 0,
            gf: 0,
            gg: 0,
            q: 0,
            r: 0,
            g: 0,
            sink: 0,
            k: 0,
            v: 0,
            kd: 0,
            vd: 0,
            att: 0,
            part: 0,
            logits: 0,
            ids: 0,
            wts: 0,
            mid: 0,
            dmoe: 0,
            perm: 0,
            inv: 0,
            tok: 0,
            wrow: 0,
            tiles: 0,
            ntiles: 0,
            cnt: 0,
            cap: 0,
            head: 0,
            head_out: 0,
        }
    }

    /// Whether the GEMMs split their operands ([`Dw::gemm_f`]): the engine's own `gemm_split`, or the
    /// process-wide [`split_gemm`] (read at each launch).
    fn split_gemm(&self) -> bool {
        self.gemm_split.unwrap_or_else(split_gemm)
    }

    /// A device allocation owned by the engine.
    fn alloc(&self, bytes: usize) -> Result<u64> {
        let mut d = 0u64;
        if unsafe { self.x.cuMemAlloc_v2(&mut d, bytes.max(256)) } != 0 {
            bail!("out of device memory ({bytes} bytes)");
        }
        self.owned.lock().unwrap().push(d);
        Ok(d)
    }

    /// `cuMemcpyHtoD`, returning once the bytes are on the device. The driver's call may return
    /// while a copy of 64 KB or less from pageable memory is still on its way, ordered on the
    /// default stream only, and this engine's kernels run on a stream that does not wait for that
    /// one (`CU_STREAM_NON_BLOCKING`): launched at once, a kernel could read the old contents,
    /// or have its output overwritten when the copy lands.
    ///
    /// # Safety
    /// `src` must be readable for `bytes` bytes and `dst` a device allocation of at least as many.
    unsafe fn htod(&self, dst: u64, src: *const c_void, bytes: usize) -> c_int {
        // SAFETY: the caller's contract; synchronizing the default stream has no precondition.
        unsafe {
            match self.cu.cuMemcpyHtoD_v2(dst, src, bytes) {
                0 => self.x.cuStreamSynchronize(std::ptr::null_mut()),
                rc => rc,
            }
        }
    }

    fn up_bytes(&self, b: &[u8]) -> Result<u64> {
        let d = self.alloc(b.len())?;
        if !b.is_empty() && unsafe { self.htod(d, b.as_ptr() as *const c_void, b.len()) } != 0 {
            bail!("copy to the device failed");
        }
        Ok(d)
    }

    fn upf(&self, v: &[f32]) -> Result<u64> {
        // SAFETY: f32 to bytes of the same memory.
        self.up_bytes(unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) })
    }

    /// One matrix, or (several) experts stacked at a common stride.
    fn up_lins(&self, ls: &[&Lin], n_out: usize, n_in: usize, kf: &HashMap<u32, [F; NKF]>) -> Result<Dw> {
        let hs: Vec<HostW> = ls
            .iter()
            .map(|l| host_w(l, n_in).ok_or_else(|| anyhow!("unsupported weight")))
            .collect::<Result<_>>()?;
        let k0 = hs[0].kind;
        let rb = hs[0].rb;
        if hs
            .iter()
            .any(|h| h.kind != k0 || h.rb != rb || h.data.len() != rb * n_out || h.scales.is_some() != hs[0].scales.is_some())
        {
            bail!("experts of different kinds or shapes");
        }
        if !n_in.is_multiple_of(32) || ((k0 == 40 || k0 == 42) && !n_in.is_multiple_of(64)) {
            bail!("rows of {n_in} values");
        }
        let es = (rb * n_out).next_multiple_of(256);
        let q = self.alloc(es * hs.len())?;
        for (i, hw) in hs.iter().enumerate() {
            if unsafe { self.htod(q + (i * es) as u64, hw.data.as_ptr() as *const c_void, hw.data.len()) } != 0 {
                bail!("copy to the device failed");
            }
        }
        let mut a = WArg {
            q,
            rb: rb as u64,
            es: es as u64,
            f: 1.0,
            sr: 1,
            sc: 32,
            ncb: 1,
            ..Default::default()
        };
        if let Some((s0, sr, sc)) = &hs[0].scales {
            let n = s0.len();
            let s = self.alloc(n * 4 * hs.len())?;
            for (i, hw) in hs.iter().enumerate() {
                let sv = &hw.scales.as_ref().unwrap().0;
                if sv.len() != n {
                    bail!("experts with different scale tables");
                }
                if unsafe { self.htod(s + (i * n * 4) as u64, sv.as_ptr() as *const c_void, n * 4) } != 0 {
                    bail!("copy to the device failed");
                }
            }
            a.s = s;
            a.ss = n as u64;
            a.sr = *sr as u32;
            a.sc = *sc as u32;
            a.ncb = n_in.div_ceil(*sc) as u32;
        }
        let fs: Vec<f32> = hs.iter().map(|h| h.f).collect();
        if fs.iter().all(|&f| f == fs[0]) {
            a.f = fs[0];
        } else {
            a.ef = self.upf(&fs)?;
        }
        let f = kf.get(&k0).ok_or_else(|| anyhow!("kind {k0} not compiled"))?;
        Ok(Dw {
            a,
            kind: k0,
            n_out,
            n_in,
            mv: f[0],
            gemm: f[1],
            gu: f[2],
            dn: f[3],
            mvm: f[4],
            gdown: f[5],
            gout: f[6],
            gemmi: f[7],
            gemmi_group: f[13],
            gdown_t: f[8],
            mvt: f[9],
            mvmt: f[10],
            gut: f[11],
            dnt: f[12],
        })
    }

    /// A float32 matrix from host values.
    fn up_f32(&self, w: &[f32], n_out: usize, n_in: usize, kf: &HashMap<u32, [F; NKF]>) -> Result<Dw> {
        let f = kf[&0];
        Ok(Dw {
            a: WArg {
                q: self.upf(w)?,
                rb: (n_in * 4) as u64,
                f: 1.0,
                sr: 1,
                sc: 32,
                ncb: 1,
                ..Default::default()
            },
            kind: 0,
            n_out,
            n_in,
            mv: f[0],
            gemm: f[1],
            gu: f[2],
            dn: f[3],
            mvm: f[4],
            gdown: f[5],
            gout: f[6],
            gemmi: f[7],
            gemmi_group: f[13],
            gdown_t: f[8],
            mvt: f[9],
            mvmt: f[10],
            gut: f[11],
            dnt: f[12],
        })
    }

    fn upload_model(&mut self, m: &Inkling2Model, kf: &HashMap<u32, [F; NKF]>) -> Result<()> {
        let c = &m.cfg;
        let (h, kn) = (c.hidden_size, c.conv_kernel_size);
        self.head = self.up_lins(&[&m.lm_head], c.vocab_size, h, kf)?;
        self.final_norm = self.upf(&m.final_norm)?;
        self.final_query = self.upf(&m.final_query)?;
        let mut layers = Vec::new();
        let mut acts = (0f32, 0f32);
        for (li, l) in m.layers.iter().enumerate() {
            let a = &l.attn;
            let hd = a.hd;
            let (w, kw) = (hd.heads * hd.head_dim, hd.kv_heads * hd.head_dim);
            let dr = c.d_rel;
            let one = |lin: &Lin, n_out: usize, n_in: usize| self.up_lins(&[lin], n_out, n_in, kf);
            let (k_taps, kproj) = match &a.k_conv {
                KvConv::Static(t) => (self.upf(t)?, None),
                KvConv::Dynamic { taps, proj } => (self.upf(taps)?, Some(one(proj, hd.kv_heads * kn, h)?)),
            };
            let (v_taps, vproj) = match &a.v_conv {
                KvConv::Static(t) => (self.upf(t)?, None),
                KvConv::Dynamic { taps, proj } => (self.upf(taps)?, Some(one(proj, hd.kv_heads * kn, h)?)),
            };
            let ln = match &l.ln_in {
                InNorm::One(w) => vec![self.upf(w)?],
                InNorm::Qkv(a, b, cc) => vec![self.upf(a)?, self.upf(b)?, self.upf(cc)?],
            };
            let looped = match &l.looped {
                None => None,
                Some(lp) => {
                    let g = |gt: &Gate| -> Result<(Dw, Dw, Dw)> {
                        Ok((
                            one(&gt.down, self.rank, 2 * h)?,
                            one(&gt.forget, h, self.rank)?,
                            one(&gt.gain, h, self.rank)?,
                        ))
                    };
                    Some(DLoop {
                        gates: [g(&lp.gates[0])?, g(&lp.gates[1])?, g(&lp.gates[2])?, g(&lp.gates[3])?],
                        query: self.upf(&lp.query)?,
                    })
                }
            };
            let ex = &l.experts;
            let gu: Vec<&Lin> = ex
                .gate_up
                .iter()
                .map(|g| match g {
                    crate::moe::GateUp::Fused(w) => w,
                    crate::moe::GateUp::Split(w, _) => w,
                })
                .collect();
            let dn: Vec<&Lin> = ex.down.iter().collect();
            if let crate::moe::Act::Situ { beta, linear_beta } = ex.act {
                acts = (beta, linear_beta);
            }
            layers.push(DLayer {
                q: one(&a.q, w, h)?,
                k: one(&a.k, kw, h)?,
                v: one(&a.v, kw, h)?,
                r: one(&a.r, hd.heads * dr, h)?,
                gate: one(&a.gate, w, h)?,
                sink: one(&a.sink, hd.heads, h)?,
                o: one(&a.o, h, w)?,
                kproj,
                vproj,
                q_scale: self.upf(&a.q_scale)?,
                r_scale: self.upf(&a.r_scale)?,
                rel: self.upf(&a.rel)?,
                k_taps,
                v_taps,
                attn_taps: self.upf(&l.attn_conv)?,
                mlp_taps: self.upf(&l.mlp_conv)?,
                ln,
                ln_post: self.upf(&l.ln_post)?,
                attn_query: match &l.attn_query {
                    Some(q) => Some((self.upf(q)?, q.len() / h)),
                    None => None,
                },
                mlp_query: self.upf(&l.mlp_query)?,
                router: self.up_f32(&l.router, c.n_routed_experts, h, kf)?,
                bias: self.upf(&l.bias)?,
                gu: self.up_lins(&gu, 2 * self.mi, h, kf)?,
                dn: self.up_lins(&dn, h, self.mi, kf)?,
                inter: ex.interleaved,
                looped,
                window: a.window.unwrap_or(0),
                extent: a.extent,
                nh: hd.heads,
                nkv: hd.kv_heads,
                full: a.window.is_none(),
                boundary: l.boundary,
            });
            let _ = li;
        }
        self.layers = layers;
        (self.beta, self.lbeta) = acts;
        Ok(())
    }

    fn make_arena(&self, m: &Inkling2Model) -> Option<Arena> {
        let c = &m.cfg;
        let (h, t) = (c.hidden_size, CHUNK);
        let nh = self.max_heads;
        let kw = self.max_kv_heads * 128;
        let tk = t * self.k_top;
        let f = |n: usize| self.alloc(n * 4).ok();
        let part = (t * nh).max(16 * nh * SPLITS_FULL) * 130;
        // Block states: the deepest stack plus the previous pass's.
        let n_states = (c.num_hidden_layers / c.n_layers_per_attn_res_block + 3).min(MAX_STATES + 2);
        Some(Arena {
            info: f(4)?,
            infos: f(4 * MV_T)?,
            rowtab: f(m.cfg.steps().len() * MV_T * std::mem::size_of::<RowSt>() / 4)?,
            x: f(t * h)?,
            pre_x: f(t * h)?,
            bank_x: f(t * h)?,
            a: f(t * h)?,
            hn: f(t * h)?,
            hn2: f(t * h)?,
            o: f(t * h)?,
            out: f(t * h)?,
            states: (0..n_states).map(|_| f(t * h)).collect::<Option<_>>()?,
            msgs: [f(t * h)?, f(t * h)?, f(t * h)?, f(t * h)?],
            mixed: [f(t * h)?, f(t * h)?, f(t * h)?],
            gated: [f(t * h)?, f(t * h)?, f(t * h)?],
            xn: [f(t * h)?, f(t * h)?, f(t * h)?],
            cat: f(t * 2 * h)?,
            gd: f(t * self.rank.max(1))?,
            gf: f(t * h)?,
            gg: f(t * h)?,
            q: f(t * nh * 128)?,
            r: f(t * nh * self.d_rel.max(1))?,
            g: f(t * nh * 128)?,
            sink: f(t * nh)?,
            k: f(t * kw)?,
            v: f(t * kw)?,
            kd: f(t * self.max_kv_heads * self.conv_k)?,
            vd: f(t * self.max_kv_heads * self.conv_k)?,
            att: f(t * nh * 128)?,
            part: f(part)?,
            logits: f(t * self.ne)?,
            ids: f(tk)?,
            wts: f(tk)?,
            mid: f(tk * self.mi)?,
            dmoe: f(tk * h)?,
            perm: f(tk)?,
            inv: f(tk)?,
            tok: f(tk)?,
            wrow: f(tk)?,
            tiles: f(3 * (tk / 64 + self.ne + 1))?,
            ntiles: f(1)?,
            cnt: f(self.ne)?,
            cap: f(MAX_CAPTURE * t * h)?,
            head: f(16 * self.vocab)?,
            head_out: f(16 * self.vocab)?,
        })
    }

    fn f(&self, name: &str) -> F {
        self.funcs[name]
    }

    /// The attention kernel for a cache format and query heads per key/value head.
    fn attn_f(&self, fmt: u32, g: usize) -> F {
        let n = [
            ["attn_f32_1", "attn_f32_2", "attn_f32_3", "attn_f32_4"],
            ["attn_f16_1", "attn_f16_2", "attn_f16_3", "attn_f16_4"],
            ["attn_q8_1", "attn_q8_2", "attn_q8_3", "attn_q8_4"],
        ][fmt as usize][g - 1];
        self.f(n)
    }

    /// Launches `f` on the engine's stream.
    fn go(&self, f: F, grid: (u32, u32, u32), block: u32, args: &mut [*mut c_void]) {
        if let Some((g, last, ok)) = REC.get() {
            // Recording: a node after the last one (the argument values read now).
            let p = crate::cuda::KernelNodeParams::new(f, (grid.0.max(1), grid.1.max(1), grid.2.max(1)), block, 0, args.as_mut_ptr());
            let mut node = std::ptr::null_mut();
            let added = ok && unsafe { self.cu.cuGraphAddKernelNode_v2(&mut node, g, &last, (!last.is_null()) as usize, &p) } == Some(0);
            REC.set(Some((g, if added { node } else { last }, added)));
            return;
        }
        let ev = self.prof.as_ref().map(|_| {
            let (mut a, mut b) = (std::ptr::null_mut(), std::ptr::null_mut());
            unsafe {
                self.x.cuEventCreate(&mut a, 0);
                self.x.cuEventCreate(&mut b, 0);
                self.x.cuEventRecord(a, self.stream);
            }
            (a, b)
        });
        let rc = unsafe {
            self.x.cuLaunchKernel(
                f,
                grid.0.max(1),
                grid.1.max(1),
                grid.2.max(1),
                block,
                1,
                1,
                0,
                self.stream,
                args.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        assert!(rc == 0, "inkling cuda: kernel launch failed ({rc})");
        if let Some((a, b)) = ev {
            unsafe { self.x.cuEventRecord(b, self.stream) };
            self.pending.lock().unwrap().push((f as usize, a as usize, b as usize));
        }
    }

    /// Adds the timed launches since the last call to the profile (after a synchronization).
    fn prof_collect(&self) {
        let Some(p) = &self.prof else { return };
        let mut p = p.lock().unwrap();
        for (f, a, b) in self.pending.lock().unwrap().drain(..) {
            let mut ms = 0f32;
            unsafe {
                self.x.cuEventElapsedTime(&mut ms, a as F, b as F);
                self.x.cuEventDestroy_v2(a as F);
                self.x.cuEventDestroy_v2(b as F);
            }
            let e = p.entry(f).or_insert((0, 0.0));
            e.0 += 1;
            e.1 += ms as f64 / 1e3;
        }
    }

    /// The kernel name of a function (profiles).
    fn name_of(&self, f: usize) -> String {
        if let Some((n, _)) = self.funcs.iter().find(|(_, g)| **g as usize == f) {
            return n.to_string();
        }
        for (k, fs) in &self.kfuncs {
            for (i, &g) in fs.iter().enumerate() {
                if g as usize == f {
                    return format!(
                        "{}_{k}",
                        [
                            "mv",
                            "gemm",
                            "moe_gu",
                            "moe_dn",
                            "mvm",
                            "gate_down",
                            "gate_out",
                            "gemmi",
                            "gate_down_t",
                            "mvt",
                            "mvmt",
                            "moe_gut",
                            "moe_dnt",
                            "gemmi_group"
                        ][i]
                    );
                }
            }
        }
        format!("{f:#x}")
    }

    /// [`default_lanes`] for a weight kind: the float kinds keep the kernels with a lane per 4
    /// values (`lb_ok` in `inkling_cuda.cu`).
    fn lanes_of(&self, kind: u32) -> usize {
        if matches!(kind, 0 | 1 | 30) { 0 } else { self.lanes }
    }

    /// The rows a warp of the matvec kernels takes of a matrix of `kind` over `n_in` values.
    fn warp_rows(&self, kind: u32, n_in: usize) -> usize {
        match self.lanes_of(kind) {
            0 => 1,
            n => lb_groups(n_in / 32) * n,
        }
    }

    fn copy(&self, dst: u64, src: u64, floats: usize) {
        if let Some((g, last, ok)) = REC.get() {
            const DEVICE: u32 = 2; // CU_MEMORYTYPE_DEVICE
            let bytes = floats * 4;
            let p = Memcpy3d {
                src_x: 0,
                src_y: 0,
                src_z: 0,
                src_lod: 0,
                src_type: DEVICE,
                src_host: std::ptr::null(),
                src_dev: src,
                src_array: std::ptr::null_mut(),
                reserved0: std::ptr::null_mut(),
                src_pitch: bytes,
                src_height: 1,
                dst_x: 0,
                dst_y: 0,
                dst_z: 0,
                dst_lod: 0,
                dst_type: DEVICE,
                dst_host: std::ptr::null_mut(),
                dst_dev: dst,
                dst_array: std::ptr::null_mut(),
                reserved1: std::ptr::null_mut(),
                dst_pitch: bytes,
                dst_height: 1,
                width: bytes,
                height: 1,
                depth: 1,
            };
            let mut node = std::ptr::null_mut();
            let added = ok
                && unsafe {
                    self.x
                        .cuGraphAddMemcpyNode(&mut node, g, &last, (!last.is_null()) as usize, &p, self.ctx)
                } == 0;
            REC.set(Some((g, if added { node } else { last }, added)));
            return;
        }
        unsafe { self.x.cuMemcpyDtoDAsync_v2(dst, src, floats * 4, self.stream) };
    }

    /// y (= or +=) W x over t rows (strides in floats).
    #[allow(clippy::too_many_arguments)]
    fn lin(&self, w: &Dw, x: u64, y: u64, t: usize, xs: usize, ys: usize, add: bool) {
        let (n_in, n_out) = (w.n_in as u32, w.n_out as u32);
        if t == 1 {
            self.go(
                w.mv,
                (ceil(w.n_out, 4 * self.warp_rows(w.kind, w.n_in)), 1, 1),
                128,
                &mut args![w.a, x, y, n_in, n_out, xs as u32, ys as u32, add as u32],
            );
        } else if t <= MV_T {
            self.mvt(w, x, y, t, xs, ys, add);
        } else {
            let sp = self.split(x, xs, t, w.n_in);
            self.gemm(w, x, y, t, xs, ys, add, sp);
        }
    }

    /// [`Self::lin`] over 2 or more tokens on the matvec kernel: the matrix read once for each
    /// window of 8 tokens, every token's row as its one-token launch computes it.
    #[allow(clippy::too_many_arguments)]
    fn mvt(&self, w: &Dw, x: u64, y: u64, t: usize, xs: usize, ys: usize, add: bool) {
        self.go(
            w.mvt,
            (ceil(w.n_out, 4 * self.warp_rows(w.kind, w.n_in)), ceil(t, MVT), 1),
            128,
            &mut args![w.a, x, y, w.n_in as u32, w.n_out as u32, xs as u32, ys as u32, add as u32, t as u32],
        );
    }

    /// The split halves of `rows` rows of `k` values (for the split GEMMs), in the engine's
    /// buffer; (0, 0) when the GEMMs take f16 operands or the buffer is too small.
    fn split(&self, x: u64, xs: usize, rows: usize, k: usize) -> (u64, u64) {
        let (hi, lo, cap) = self.xsplit;
        if !self.split_gemm() || hi == 0 || rows * k / 2 > cap {
            return (0, 0);
        }
        let n = (rows * k / 2) as u32;
        self.go(
            self.f("split_rows"),
            (n.div_ceil(256), 1, 1),
            256,
            &mut args![x, xs as u32, rows as u32, k as u32, hi, lo],
        );
        (hi, lo)
    }

    /// The GEMM of `w` over `t` rows of x (pre-split halves `sp`, or (0, 0)).
    #[allow(clippy::too_many_arguments)]
    fn gemm(&self, w: &Dw, x: u64, y: u64, t: usize, xs: usize, ys: usize, add: bool, sp: (u64, u64)) {
        let p = GemmP {
            x,
            y,
            xh: sp.0,
            xl: sp.1,
            n_in: w.n_in as u32,
            n_out: w.n_out as u32,
            rows: t as u32,
            xs: xs as u32,
            ys: ys as u32,
            mode: add as u32,
            ..Default::default()
        };
        self.go(
            w.gemm_f(self.split_gemm()),
            (ceil(w.n_out, 64), ceil(t, 64), 1),
            128,
            &mut args![w.a, p],
        );
    }

    /// Several matrices over one input (`jobs`: matrix, output, output stride): one launch per
    /// run of up to 8 of a kind on the matvec path.
    fn lin_many(&self, jobs: &[(&Dw, u64, usize)], x: u64, xs: usize, t: usize) {
        if t > MV_T {
            // One split of the input for all of them.
            let n_in = jobs[0].0.n_in;
            let sp = if jobs.iter().all(|j| j.0.n_in == n_in) {
                self.split(x, xs, t, n_in)
            } else {
                (0, 0)
            };
            for &(w, y, ys) in jobs {
                self.gemm(w, x, y, t, xs, ys, false, sp);
            }
            return;
        }
        let mut i = 0;
        while i < jobs.len() {
            let w0 = jobs[i].0;
            let mut p = MvJobs {
                x,
                n_in: w0.n_in as u32,
                xs: xs as u32,
                ..Default::default()
            };
            let mut blocks = 0u32;
            while i < jobs.len() && (p.n as usize) < 8 && jobs[i].0.kind == w0.kind && jobs[i].0.n_in == w0.n_in {
                let (w, y, ys) = jobs[i];
                p.j[p.n as usize] = MvJob {
                    w: w.a,
                    y,
                    n_out: w.n_out as u32,
                    ys: ys as u32,
                    b0: blocks,
                    _p: 0,
                };
                blocks += ceil(w.n_out, 8 * self.warp_rows(w.kind, w.n_in));
                p.n += 1;
                i += 1;
            }
            if t == 1 {
                self.go(w0.mvm, (blocks, 1, 1), 256, &mut args![p]);
            } else {
                self.go(w0.mvmt, (blocks, ceil(t, MVT), 1), 256, &mut args![p, t as u32]);
            }
        }
    }

    fn rms(&self, x: u64, y: u64, w: u64, n: usize, eps: f32, t: usize) {
        self.go(
            self.f("rms_rows"),
            (t as u32, 1, 1),
            256,
            &mut args![x, y, w, n as u32, eps, n as u32, n as u32],
        );
    }

    /// The softmax mixes of `states` and `x` for `nq` queries into `outs`, RMS-normed with the
    /// weights `norms` (one per query) when given.
    #[allow(clippy::too_many_arguments)]
    fn mix(&self, states: &[u64], x: u64, q: u64, nq: usize, outs: &[u64], norms: &[u64], t: usize) {
        assert!(states.len() <= MAX_STATES && matches!(nq, 1 | 3 | 4) && (norms.is_empty() || norms.len() == nq));
        let mut p = MixP {
            x,
            q,
            ns: states.len() as u32,
            nq: nq as u32,
            h: self.h as u32,
            eps: MIX_EPS,
            neps: self.eps,
            ..Default::default()
        };
        p.st[..states.len()].copy_from_slice(states);
        p.out[..nq].copy_from_slice(&outs[..nq]);
        p.nw[..norms.len()].copy_from_slice(norms);
        let f = match nq {
            1 => self.f("mix_1"),
            2 | 3 => self.f("mix_3"),
            _ => self.f("mix_4"),
        };
        // A query slot without a query reads the last one again (its output is unused).
        for i in nq..[1, 1, 3, 3, 4][nq] {
            p.out[i] = p.out[nq - 1];
            p.nw[i] = p.nw[nq - 1];
        }
        // Decode: as many threads as the kernel takes (latency); prefill: 256.
        let threads = if t > 16 {
            256
        } else if nq == 1 {
            1024
        } else {
            512
        };
        self.go(f, (t as u32, 1, 1), threads, &mut args![p]);
    }

    /// A message gate over input `x` and message `msg` into `out`; `gl`: the LoRA updates of
    /// its down, forget and gain projections (with one on, the three run as plain projections).
    #[allow(clippy::too_many_arguments)]
    fn gate(&self, ar: &Arena, g: &(Dw, Dw, Dw), x: u64, msg: u64, out: u64, t: usize, lo: &LoraPass, gl: &[Vec<DLora>]) {
        let h = self.h;
        let adapted = lo.any(gl);
        if !adapted && t <= MV_T && g.1.kind == g.2.kind {
            let r = self.rank as u32;
            self.go(
                g.0.gdown,
                (r, t as u32, 1),
                256,
                &mut args![g.0.a, x, msg, ar.gd, h as u32, r, self.eps],
            );
            self.go(
                g.1.gout,
                (ceil(h, 8), t as u32, 1),
                256,
                &mut args![g.1.a, g.2.a, ar.gd, x, msg, out, h as u32, r],
            );
            return;
        }
        if !adapted && 2 * h <= 4608 {
            // A block per token (`gate_down_t`'s shared input holds 4608 values).
            let r = self.rank as u32;
            self.go(
                g.0.gdown_t,
                (t as u32, 1, 1),
                256,
                &mut args![g.0.a, x, msg, ar.gd, h as u32, r, self.eps],
            );
        } else {
            self.go(
                self.f("gate_cat"),
                (t as u32, 1, 1),
                256,
                &mut args![x, msg, ar.cat, h as u32, self.eps],
            );
            self.lin(&g.0, ar.cat, ar.gd, t, 2 * h, self.rank, false);
            self.lora(lo, &[(site(gl, 0), ar.cat, ar.gd, 2 * h, self.rank)], t);
        }
        self.lin(&g.1, ar.gd, ar.gf, t, self.rank, h, false);
        self.lin(&g.2, ar.gd, ar.gg, t, self.rank, h, false);
        self.lora(
            lo,
            &[(site(gl, 1), ar.gd, ar.gf, self.rank, h), (site(gl, 2), ar.gd, ar.gg, self.rank, h)],
            t,
        );
        let n = (t * h) as u32;
        self.go(
            self.f("gate_mix"),
            (n.div_ceil(256), 1, 1),
            256,
            &mut args![x, msg, ar.gf, ar.gg, out, n],
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn sconv(&self, x: u64, hist: u64, taps: u64, dyn_: u64, ch: usize, groups: usize, t: usize, norm: f32, info: u64) {
        self.sconvs(&[ConvJob { x, hist, taps, dyn_ }], ch, groups, t, norm, info);
    }

    /// One or two convolutions of the same shape in one launch, for the positions from
    /// `info[0]`, their histories rings of `kernel - 1 + ROLLBACK` rows by position.
    #[allow(clippy::too_many_arguments)]
    fn sconvs(&self, jobs: &[ConvJob], ch: usize, groups: usize, t: usize, norm: f32, info: u64) {
        let ring = self.conv_k - 1 + ROLLBACK;
        let mut p = ConvJobs {
            info,
            ch: ch as u32,
            k: self.conv_k as u32,
            t: t as u32,
            groups: groups as u32,
            ring: ring as u32,
            norm,
            ..Default::default()
        };
        p.j[..jobs.len()].copy_from_slice(jobs);
        let ar = self.conv_scratch;
        if t < 8 || ar.0 == 0 {
            self.go(self.f("sconv"), (ceil(ch, 128), jobs.len() as u32, 1), 128, &mut args![p]);
            return;
        }
        // Prefill: a thread per (channel, token) into scratch, then the history, then the copy.
        let n = jobs.len() as u32;
        self.go(self.f("sconv_par"), (ceil(ch, 128), t as u32, n), 128, &mut args![p, ar.0, ar.1]);
        self.go(self.f("sconv_hist"), (ceil(t.min(ring) * ch, 128), 1, n), 128, &mut args![p]);
        for (j, y) in jobs.iter().zip([ar.0, ar.1]) {
            self.copy(j.x, y, t * ch);
        }
    }

    /// One or two convolutions of one token for each of the `t` rows of a pass of rows in one
    /// launch (`sconv_r`): jobs of (the first row's x, the ring's index in a row's state, taps,
    /// the first row's per-token taps or 0, the rows' strides of x and of those in floats),
    /// `tab` the rows' state, `infos` their positions.
    #[allow(clippy::too_many_arguments)]
    fn sconvs_r(&self, jobs: &[(u64, usize, u64, u64, usize, usize)], tab: u64, ch: usize, groups: usize, t: usize, norm: f32, infos: u64) {
        let mut p = ConvJobs {
            info: infos,
            ch: ch as u32,
            k: self.conv_k as u32,
            t: 1,
            groups: groups as u32,
            ring: (self.conv_k - 1 + ROLLBACK) as u32,
            norm,
            ..Default::default()
        };
        let mut st = [0u32; 4];
        for (i, &(x, ring, taps, dyn_, xs, ds)) in jobs.iter().enumerate() {
            p.j[i] = ConvJob {
                x,
                hist: ring as u64,
                taps,
                dyn_,
            };
            (st[i], st[2 + i]) = (xs as u32, ds as u32);
        }
        self.go(
            self.f("sconv_r"),
            (ceil(ch, 128), jobs.len() as u32, t as u32),
            128,
            &mut args![p, tab, st[0], st[1], st[2], st[3]],
        );
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn vec_post(&self, x: u64, scale: u64, n: usize, nv: usize, stride: usize, t: usize, mode: u32, clip: f32, alpha: f64, info: u64) {
        self.vec_posts(&[(x, scale, n, nv, stride, mode, clip, alpha)], t, info);
    }

    /// Up to 4 [`Self::vec_post`]s (x, scale, n, nv, stride, mode, clip, alpha) in one launch.
    #[allow(clippy::type_complexity)]
    fn vec_posts(&self, jobs: &[(u64, u64, usize, usize, usize, u32, f32, f64)], t: usize, info: u64) {
        self.vec_posts_at(jobs, t, info, false)
    }

    /// `rows`: the tokens are the rows of a pass of rows (`info`: a position per row).
    #[allow(clippy::type_complexity)]
    fn vec_posts_at(&self, jobs: &[(u64, u64, usize, usize, usize, u32, f32, f64)], t: usize, info: u64, rows: bool) {
        let mut p = VecJobs {
            info,
            floor: self.n_floor,
            eps: self.eps,
            n: jobs.len() as u32,
            rows: rows as u32,
            ..Default::default()
        };
        let mut blocks = 0u32;
        for (i, &(x, scale, n, nv, stride, mode, clip, alpha)) in jobs.iter().enumerate() {
            let total = t * nv;
            p.j[i] = VecJob {
                x,
                scale,
                alpha,
                n: n as u32,
                nv: nv as u32,
                stride: stride as u32,
                total: total as u32,
                mode,
                b0: blocks,
                clip,
                _p: 0.0,
            };
            blocks += ceil(total, 8);
        }
        self.go(self.f("vec_post"), (blocks, 1, 1), 256, &mut args![p]);
    }

    /// The convolution over a layer's output `x` (`[t, hidden]`) with ring `ring` of the
    /// session's slot, or of each row's in a pass of rows (`slots` as [`Self::attention`]'s).
    #[allow(clippy::too_many_arguments)]
    fn sconv_rows(&self, ar: &Arena, x: u64, slots: &[(&Slot, u32)], rt: Option<u64>, ring: usize, taps: u64, t: usize, norm: f32) {
        let h = self.h;
        if let [(s, _)] = slots {
            self.sconv(x, s.hist[ring], taps, 0, h, 1, t, norm, ar.info);
            return;
        }
        if let Some(tab) = rt {
            self.sconvs_r(&[(x, ring, taps, 0, h, 0)], tab, h, 1, t, norm, ar.infos);
            return;
        }
        for (j, (s, _)) in slots.iter().enumerate() {
            self.sconv(
                x + (j * h * 4) as u64,
                s.hist[ring],
                taps,
                0,
                h,
                1,
                1,
                norm,
                ar.infos + (16 * j) as u64,
            );
        }
    }

    /// The attention of layer `l` over the normed inputs into `ar.a`, appending to slot `s`.
    #[allow(clippy::too_many_arguments)]
    /// (`slots`: the session's slot and cache format, or one per row of a pass of rows.)
    fn attention(
        &self,
        ar: &Arena,
        l: &DLayer,
        xq: u64,
        xk: u64,
        xv: u64,
        slots: &[(&Slot, u32)],
        rt: Option<u64>,
        t: usize,
        lo: &LoraPass,
        ll: &[Vec<DLora>],
    ) {
        let (nh, nkv, d, dr, kn) = (l.nh, l.nkv, 128usize, self.d_rel, self.conv_k);
        let (w, kw, h) = (nh * d, nkv * d, self.h);
        let mut jq: Vec<(&Dw, u64, usize)> = vec![(&l.q, ar.q, w), (&l.r, ar.r, nh * dr), (&l.gate, ar.g, w), (&l.sink, ar.sink, nh)];
        let mut jk: Vec<(&Dw, u64, usize)> = vec![(&l.k, ar.k, kw)];
        let mut jv: Vec<(&Dw, u64, usize)> = vec![(&l.v, ar.v, kw)];
        if let Some(p) = &l.kproj {
            jk.push((p, ar.kd, nkv * kn));
        }
        if let Some(p) = &l.vproj {
            jv.push((p, ar.vd, nkv * kn));
        }
        if xq == xk && xq == xv {
            jq.append(&mut jk);
            jq.append(&mut jv);
            // Same kinds next to each other (fewer launches).
            jq.sort_by_key(|j| j.0.kind);
            self.lin_many(&jq, xq, h, t);
        } else {
            self.lin_many(&jq, xq, h, t);
            self.lin_many(&jk, xk, h, t);
            self.lin_many(&jv, xv, h, t);
        }
        // The projections' LoRA updates, each added to its output.
        self.lora(
            lo,
            &[
                (site(ll, L_Q), xq, ar.q, h, w),
                (site(ll, L_R), xq, ar.r, h, nh * dr),
                (site(ll, L_GATE), xq, ar.g, h, w),
                (site(ll, L_SINK), xq, ar.sink, h, nh),
                (site(ll, L_K), xk, ar.k, h, kw),
                (site(ll, L_KPROJ), xk, ar.kd, h, nkv * kn),
                (site(ll, L_V), xv, ar.v, h, kw),
                (site(ll, L_VPROJ), xv, ar.vd, h, nkv * kn),
            ],
            t,
        );
        let (dyn_k, dyn_v, norm) = match (&l.kproj, &l.vproj) {
            (Some(_), Some(_)) => (ar.kd, ar.vd, 1.0 / ((2 * kn + 1) as f32).sqrt()),
            _ => (0, 0, 1.0 / ((kn + 1) as f32).sqrt()),
        };
        // Up to MV_T tokens: each token's keys split as in a pass of its own.
        let ns = if t <= MV_T {
            if l.full { SPLITS_FULL } else { SPLITS_SLIDING }
        } else {
            (256 / (t * nkv)).clamp(1, if l.full { SPLITS_FULL } else { SPLITS_SLIDING })
        };
        let alpha = if l.full { self.alpha } else { 0.0 };
        // The ops on a session's state, for the `n` tokens from row `j` at the position in `info`.
        let state = |j: usize, n: usize, s: &Slot, fmt: u32, info: u64| -> AttP {
            let at = |p: u64, stride: usize| if p == 0 { 0 } else { p + (j * stride * 4) as u64 };
            let (k, v) = (at(ar.k, kw), at(ar.v, kw));
            self.sconvs(
                &[
                    ConvJob {
                        x: k,
                        hist: s.hist[0],
                        taps: l.k_taps,
                        dyn_: at(dyn_k, nkv * kn),
                    },
                    ConvJob {
                        x: v,
                        hist: s.hist[1],
                        taps: l.v_taps,
                        dyn_: at(dyn_v, nkv * kn),
                    },
                ],
                kw,
                nkv,
                n,
                norm,
                info,
            );
            self.vec_posts(
                &[
                    (at(ar.q, w), l.q_scale, d, nh, w, 0, self.clip_qk, alpha),
                    (at(ar.r, nh * dr), l.r_scale, dr, nh, nh * dr, 0, self.clip_rel, alpha),
                    (k, 0, d, nkv, kw, 0, self.clip_qk, 0.0),
                    (v, 0, d, nkv, kw, 1, 0.0, 0.0),
                ],
                n,
                info,
            );
            let groups = (2 * n * kw / 32) as u32;
            self.go(
                self.f("kv_store"),
                (groups.div_ceil(128), 1, 1),
                128,
                &mut args![k, v, s.k, s.v, s.ks, s.vs, kw as u32, n as u32, s.cap as u32, fmt, info],
            );
            AttP {
                q: at(ar.q, w),
                r: at(ar.r, nh * dr),
                kc: s.k,
                vc: s.v,
                ks: s.ks,
                vs: s.vs,
                rel: l.rel,
                part: at(ar.part, nh * ns * 130),
                info,
                nh: nh as u32,
                nkv: nkv as u32,
                dr: dr as u32,
                extent: l.extent as u32,
                window: l.window as u32,
                cap: s.cap as u32,
                ns: ns as u32,
                qs: w as u32,
                rs: (nh * dr) as u32,
                scaling: (d as f32).powf(-0.5),
            }
        };
        if slots.len() > 1 {
            // A pass of rows: each row's state ops and attention on its own session, as its
            // one-token pass computes them; the partial results side by side for one merge.
            if let Some(tab) = rt {
                // Every row's in one launch per op, the rows' state from the table.
                let fmt = slots[0].1;
                self.sconvs_r(
                    &[(ar.k, 0, l.k_taps, dyn_k, kw, nkv * kn), (ar.v, 1, l.v_taps, dyn_v, kw, nkv * kn)],
                    tab,
                    kw,
                    nkv,
                    t,
                    norm,
                    ar.infos,
                );
                self.vec_posts_at(
                    &[
                        (ar.q, l.q_scale, d, nh, w, 0, self.clip_qk, alpha),
                        (ar.r, l.r_scale, dr, nh, nh * dr, 0, self.clip_rel, alpha),
                        (ar.k, 0, d, nkv, kw, 0, self.clip_qk, 0.0),
                        (ar.v, 0, d, nkv, kw, 1, 0.0, 0.0),
                    ],
                    t,
                    ar.infos,
                    true,
                );
                let groups = (2 * t * kw / 32) as u32;
                self.go(
                    self.f("kv_store_r"),
                    (groups.div_ceil(128), 1, 1),
                    128,
                    &mut args![ar.k, ar.v, tab, kw as u32, t as u32, fmt, ar.infos],
                );
                let p = AttP {
                    q: ar.q,
                    r: ar.r,
                    rel: l.rel,
                    part: ar.part,
                    info: ar.infos,
                    nh: nh as u32,
                    nkv: nkv as u32,
                    dr: dr as u32,
                    extent: l.extent as u32,
                    window: l.window as u32,
                    ns: ns as u32,
                    qs: w as u32,
                    rs: (nh * dr) as u32,
                    scaling: (d as f32).powf(-0.5),
                    ..Default::default()
                };
                let name = format!("attnr_{}_{}", ["f32", "f16", "q8"][fmt as usize], nh / nkv);
                let f = *self.funcs.iter().find(|(k, _)| **k == name).unwrap().1;
                self.go(f, (nkv as u32, t as u32, ns as u32), 128, &mut args![p, tab]);
            } else {
                for (j, &(s, fmt)) in slots.iter().enumerate() {
                    let p = state(j, 1, s, fmt, ar.infos + (16 * j) as u64);
                    self.go(self.attn_f(fmt, nh / nkv), (nkv as u32, 1, ns as u32), 128, &mut args![p]);
                }
            }
            self.go(
                self.f("attn_merge"),
                (nh as u32, t as u32, 1),
                128,
                &mut args![ar.part, ar.sink, ar.g, ar.att, nh as u32, ns as u32, nh as u32, w as u32],
            );
            self.lin(&l.o, ar.att, ar.a, t, w, h, false);
            self.lora(lo, &[(site(ll, L_O), ar.att, ar.a, w, h)], t);
            return;
        }
        let (s, fmt) = slots[0];
        let p = state(0, t, s, fmt, ar.info);
        if t > MV_T && nh / nkv <= 3 {
            // Prefill: query tiles of 8 sharing their keys and values (`attnt_*`); splits of the
            // keys when the tiles alone do not fill the device.
            let tiles = t.div_ceil(8);
            // (The partial results hold 1024 x heads rows: tokens x splits stays within that.)
            let ns = (512 / (tiles * nkv)).clamp(1, (1024 / t).clamp(1, 32)) as u32;
            let mut p = p;
            p.ns = ns;
            let name = format!("attnt_{}_{}", ["f32", "f16", "q8"][fmt as usize], nh / nkv);
            let f = *self.funcs.iter().find(|(k, _)| **k == name).unwrap().1;
            self.go(f, (nkv as u32, tiles as u32, ns), 128, &mut args![p, t as u32]);
            self.go(
                self.f("attn_merge"),
                (nh as u32, t as u32, 1),
                128,
                &mut args![ar.part, ar.sink, ar.g, ar.att, nh as u32, ns, nh as u32, w as u32],
            );
            self.lin(&l.o, ar.att, ar.a, t, w, h, false);
            self.lora(lo, &[(site(ll, L_O), ar.att, ar.a, w, h)], t);
            return;
        }
        self.go(self.attn_f(fmt, nh / nkv), (nkv as u32, t as u32, ns as u32), 128, &mut args![p]);
        self.go(
            self.f("attn_merge"),
            (nh as u32, t as u32, 1),
            128,
            &mut args![ar.part, ar.sink, ar.g, ar.att, nh as u32, ns as u32, nh as u32, w as u32],
        );
        self.lin(&l.o, ar.att, ar.a, t, w, h, false);
        self.lora(lo, &[(site(ll, L_O), ar.att, ar.a, w, h)], t);
    }

    /// The routed experts of `l` over `x` into `y`.
    fn moe(&self, ar: &Arena, l: &DLayer, x: u64, y: u64, t: usize) {
        self.experts(ar, &l.router, l.bias, &l.gu, &l.dn, l.inter, x, y, t)
    }

    /// Routing (`router`, `bias`) and the routed experts (`gu`, `dn`) over `x` into `y`.
    #[allow(clippy::too_many_arguments)]
    fn experts(&self, ar: &Arena, router: &Dw, bias: u64, gu: &Dw, dn: &Dw, inter: bool, x: u64, y: u64, t: usize) {
        let (h, ne, k, mi) = (self.h, self.ne, self.k_top, self.mi);
        // The router in f32 on the matvec kernel whatever t (the choice of experts is sensitive).
        if t == 1 {
            self.go(
                router.mv,
                (ceil(ne, 4 * self.warp_rows(router.kind, h)), 1, 1),
                128,
                &mut args![router.a, x, ar.logits, h as u32, ne as u32, h as u32, ne as u32, 0u32],
            );
        } else {
            self.mvt(router, x, ar.logits, t, h, ne, false);
        }
        self.go(
            self.f("route_k"),
            (ceil(t, 4), 1, 1),
            128,
            &mut args![ar.logits, bias, ar.ids, ar.wts, ne as u32, k as u32, self.route_scale, t as u32],
        );
        if t <= MV_T {
            // (With `lanes`: a warp takes `lb_groups` groups of lanes / 2 gate / up pairs, and
            // lanes rows of the down projection.)
            let gu_rows = match self.lanes_of(gu.kind) {
                0 => 8,
                n => 8 * lb_groups(h / 32) * (n / 2),
            };
            let dn_rows = match self.lanes_of(dn.kind) {
                0 => 2,
                n => 8 * n,
            };
            if k <= MOE_GK && expert_groups(t) {
                // A pass of several tokens: the tokens that chose an expert read it once
                // (`moe_gut_K`, `moe_dnt_K`), then each token's sum over its slots.
                self.go(
                    gu.gut,
                    (ceil(mi, gu_rows), (t * k) as u32, 1),
                    256,
                    &mut args![
                        gu.a,
                        ar.ids,
                        x,
                        ar.mid,
                        h as u32,
                        mi as u32,
                        k as u32,
                        h as u32,
                        inter as u32,
                        self.beta,
                        self.lbeta,
                        t as u32
                    ],
                );
                let dnt_rows = match self.lanes_of(dn.kind) {
                    0 => 8,
                    n => 8 * n,
                };
                self.go(
                    dn.dnt,
                    (ceil(h, dnt_rows), (t * k) as u32, 1),
                    256,
                    &mut args![dn.a, ar.ids, ar.mid, ar.dmoe, h as u32, mi as u32, k as u32, t as u32],
                );
                let tot = (t * h) as u32;
                self.go(
                    self.f("moe_dsum"),
                    (tot.div_ceil(256), 1, 1),
                    256,
                    &mut args![dn.a, ar.ids, ar.wts, ar.dmoe, y, h as u32, k as u32, t as u32, h as u32],
                );
                return;
            }
            self.go(
                gu.gu,
                (ceil(mi, gu_rows), (t * k) as u32, 1),
                256,
                &mut args![
                    gu.a,
                    ar.ids,
                    x,
                    ar.mid,
                    h as u32,
                    mi as u32,
                    k as u32,
                    h as u32,
                    inter as u32,
                    self.beta,
                    self.lbeta
                ],
            );
            self.go(
                dn.dn,
                (ceil(h, dn_rows), t as u32, 1),
                256,
                &mut args![dn.a, ar.ids, ar.wts, ar.mid, y, h as u32, mi as u32, k as u32, h as u32],
            );
            return;
        }
        let n = (t * k) as u32;
        self.go(
            self.f("moe_plan"),
            (1, 1, 1),
            1024,
            &mut args![ar.ids, n, ne as u32, ar.perm, ar.inv, ar.tiles, ar.ntiles, ar.cnt],
        );
        self.go(
            self.f("moe_rows"),
            (n.div_ceil(256), 1, 1),
            256,
            &mut args![ar.perm, ar.wts, ar.tok, ar.wrow, n, k as u32],
        );
        let max_tiles = (t * k).div_ceil(64) + ne;
        let sp = self.split(x, h, t, h);
        let p = GemmP {
            x,
            xh: sp.0,
            xl: sp.1,
            y: ar.mid,
            gidx: ar.tok,
            tiles: ar.tiles,
            ntiles: ar.ntiles,
            n_in: h as u32,
            n_out: 2 * mi as u32,
            rows: n,
            xs: h as u32,
            ys: mi as u32,
            mode: 2,
            mi: mi as u32,
            inter: inter as u32,
            beta: self.beta,
            lbeta: self.lbeta,
            ..Default::default()
        };
        self.go(
            gu.expert_gemm(self.split_gemm(), sp),
            (ceil(mi, 32), max_tiles as u32, 1),
            128,
            &mut args![gu.a, p],
        );
        let sp = self.split(ar.mid, mi, t * k, mi);
        let p = GemmP {
            x: ar.mid,
            xh: sp.0,
            xl: sp.1,
            y: ar.dmoe,
            tiles: ar.tiles,
            ntiles: ar.ntiles,
            wrow: ar.wrow,
            n_in: mi as u32,
            n_out: h as u32,
            rows: n,
            xs: mi as u32,
            ys: h as u32,
            mode: 3,
            ..Default::default()
        };
        self.go(
            dn.expert_gemm(self.split_gemm(), sp),
            (ceil(h, 64), max_tiles as u32, 1),
            128,
            &mut args![dn.a, p],
        );
        let tot = (t * h) as u32;
        self.go(
            self.f("moe_combine"),
            (tot.div_ceil(256), 1, 1),
            256,
            &mut args![ar.dmoe, ar.inv, y, h as u32, k as u32, t as u32],
        );
    }

    /// One pass of `t` tokens (their embeddings in `ar.x`, the position in `ar.info`) into
    /// `ar.out` (final-normed hidden states), as `Inkling2Model::forward_capture`.
    /// `capture`: the steps whose entering stream goes to `ar.cap` (`[capture.len()][t][hidden]`;
    /// `steps().len()` the last layer's output).
    ///
    /// The tokens are `t` of the session `ss[0]`, or (several sessions, `t` of them) of one
    /// token of each: row `j` is then the token of `ss[j]` at the position in `ar.infos[j]`, the
    /// ops on a session's state (its convolutions' rings, its caches, its attention) launched
    /// for each row as its one-token pass launches them, everything else over the `t` rows on
    /// the decode kernels, which compute each row as alone.
    #[allow(clippy::too_many_arguments)]
    fn pass(&self, m: &Inkling2Model, ar: &Arena, ss: &[&DevSess], t: usize, capture: &[usize], ls: &LoraSet, lo: &LoraPass) {
        debug_assert!(ss.len() == 1 || (ss.len() == t && t <= MV_T));
        let c = &m.cfg;
        let h = self.h;
        let n = t * h;
        let conv_norm = 1.0 / ((self.conv_k + 1) as f32).sqrt();
        let mut free: Vec<u64> = ar.states.iter().rev().copied().collect();
        let mut states: Vec<u64> = Vec::new();
        let mut pre_n = 0usize;
        let mut bank: Option<Vec<u64>> = None;
        let steps = c.steps();
        let grab = |si: usize| {
            for (k, _) in capture.iter().enumerate().filter(|e| *e.1 == si) {
                self.copy(ar.cap + (k * n * 4) as u64, ar.x, n);
            }
        };
        for (si, step) in steps.iter().enumerate() {
            let l = &self.layers[step.layer];
            let slots: Vec<(&Slot, u32)> = ss.iter().map(|s| (&s.slots[step.slot], s.fmt)).collect();
            // A pass of rows whose sessions keep their caches in one format: the rows' state
            // from the table, one launch per op for all of them.
            let rt = (ss.len() > 1 && row_tables() && ss.iter().all(|s| s.fmt == ss[0].fmt))
                .then(|| ar.rowtab + (step.slot * MV_T * std::mem::size_of::<RowSt>()) as u64);
            // (A looped layer's updates are those of its weights: the same in every pass.)
            let ll: &[Vec<DLora>] = ls.layers.get(step.layer).map_or(&[], |v| &v[..]);
            let gl = |i: usize| -> &[Vec<DLora>] { ll.get(L_GATES + 3 * i..L_GATES + 3 * i + 3).unwrap_or(&[]) };
            if let Some(lc) = c.loop_cfg
                && step.layer == lc.start
            {
                if step.pass == 0 {
                    self.copy(ar.pre_x, ar.x, n);
                    pre_n = states.len();
                } else {
                    let prev = states.split_off(pre_n + 1);
                    free.extend(states.drain(pre_n..));
                    if let Some(old) = bank.replace(prev) {
                        free.extend(old);
                    }
                    self.copy(ar.bank_x, ar.x, n);
                    self.copy(ar.x, ar.pre_x, n);
                }
            }
            // (The stream entering the step: after the loop's restart, as the CPU captures it.)
            grab(si);
            let msgs = match (&bank, &l.looped) {
                (Some(bs), Some(lp)) if step.pass > 0 => {
                    self.mix(bs, ar.bank_x, lp.query, 4, &ar.msgs, &[], t);
                    Some(lp)
                }
                _ => None,
            };
            // Without messages the mixes go straight into the input norms.
            let fused = msgs.is_none() && l.attn_query.is_some();
            let input: Vec<u64> = match l.attn_query {
                Some((q, nq)) if fused => {
                    self.mix(&states, ar.x, q, nq, &ar.xn, &l.ln, t);
                    vec![]
                }
                Some((q, nq)) => {
                    self.mix(&states, ar.x, q, nq, &ar.mixed, &[], t);
                    (0..3).map(|i| ar.mixed[i.min(nq - 1)]).collect()
                }
                None => vec![ar.x; 3],
            };
            let xs: [u64; 3] = match (l.ln.len(), msgs) {
                (1, None) if fused => [ar.xn[0]; 3],
                (_, None) if fused => ar.xn,
                (1, None) => {
                    self.rms(input[0], ar.xn[0], l.ln[0], h, self.eps, t);
                    [ar.xn[0]; 3]
                }
                (1, Some(lp)) => {
                    for i in 0..3 {
                        self.gate(ar, &lp.gates[i], input[0], ar.msgs[i], ar.gated[i], t, lo, gl(i));
                        self.rms(ar.gated[i], ar.xn[i], l.ln[0], h, self.eps, t);
                    }
                    ar.xn
                }
                (_, mg) => {
                    for i in 0..3 {
                        let src = match mg {
                            Some(lp) => {
                                self.gate(ar, &lp.gates[i], input[i], ar.msgs[i], ar.gated[i], t, lo, gl(i));
                                ar.gated[i]
                            }
                            None => input[i],
                        };
                        self.rms(src, ar.xn[i], l.ln[i], h, self.eps, t);
                    }
                    ar.xn
                }
            };
            self.attention(ar, l, xs[0], xs[1], xs[2], &slots, rt, t, lo, ll);
            self.sconv_rows(ar, ar.a, &slots, rt, 2, l.attn_taps, t, conv_norm);
            if l.boundary {
                let st = free.pop().expect("inkling cuda: block states");
                self.rms(ar.x, st, 0, h, MIX_EPS, t);
                states.push(st);
                self.copy(ar.x, ar.a, n);
            } else {
                self.go(
                    self.f("add_k"),
                    ((n as u32).div_ceil(256), 1, 1),
                    256,
                    &mut args![ar.x, ar.a, n as u32],
                );
            }
            let hn = match msgs {
                Some(lp) => {
                    self.mix(&states, ar.x, l.mlp_query, 1, &[ar.hn], &[], t);
                    self.gate(ar, &lp.gates[3], ar.hn, ar.msgs[3], ar.hn2, t, lo, gl(3));
                    self.rms(ar.hn2, ar.hn2, l.ln_post, h, self.eps, t);
                    ar.hn2
                }
                None => {
                    self.mix(&states, ar.x, l.mlp_query, 1, &[ar.hn], &[l.ln_post], t);
                    ar.hn
                }
            };
            self.moe(ar, l, hn, ar.o, t);
            self.sconv_rows(ar, ar.o, &slots, rt, 3, l.mlp_taps, t, conv_norm);
            self.go(
                self.f("add_k"),
                ((n as u32).div_ceil(256), 1, 1),
                256,
                &mut args![ar.x, ar.o, n as u32],
            );
        }
        grab(steps.len());
        self.mix(&states, ar.x, self.final_query, 1, &[ar.out], &[self.final_norm], t);
    }

    /// The rows a sliding layer's cache stops growing at: its ring.
    fn ring(&self) -> usize {
        (self.window + CHUNK).next_multiple_of(256)
    }

    /// The cache capacity a slot starts with for `pos` positions: what they take, [`sess_min`]
    /// at least, in steps of 256 rows; a sliding layer's at most its ring. A session's buffers
    /// are then what its conversation takes (Mini, f32: 0.13 GB for one of up to 512 tokens)
    /// and grow with it ([`Self::grow`]), where every session started with the rings whole and
    /// 4096 positions of the full layers (1.0 GB, whatever its length: four sessions beside
    /// 8.2 GB of weights on a 16 GB card).
    fn cap_for(&self, l: &DLayer, pos: usize) -> usize {
        let cap = pos.max(sess_min()).next_multiple_of(256);
        if l.full {
            cap
        } else if sess_min() >= 4096 {
            // (As before: the ring whole from the start.)
            self.ring()
        } else {
            cap.min(self.ring())
        }
    }

    /// A zeroed device buffer, if the device keeps [`SESS_RESERVE`] free after it.
    fn try_alloc(&self, n: usize) -> Option<u64> {
        // Tests: `OXINFER_INKLING_SESS_LIMIT=BYTES` refuses larger buffers (the host fallback).
        static LIMIT: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
        if LIMIT
            .get_or_init(|| std::env::var("OXINFER_INKLING_SESS_LIMIT").ok().and_then(|v| v.parse().ok()))
            .is_some_and(|l| n > l)
        {
            return None;
        }
        let (mut free, mut tot) = (0usize, 0usize);
        unsafe { self.x.cuMemGetInfo_v2(&mut free, &mut tot) };
        let free = crate::cuda::usable_free(free, tot);
        if free < n + SESS_RESERVE {
            return None;
        }
        let p = DevSess::alloc(&self.x, n)?;
        unsafe { self.x.cuMemsetD8Async(p, 0, n.max(256), self.stream) };
        Some(p)
    }

    /// The bytes of a session's caches with room for `pos` positions (the sliding layers'
    /// rings whole).
    fn sess_bytes(&self, m: &Inkling2Model, pos: usize) -> usize {
        let el = match m.kv {
            KvCache::F32 => 4.0,
            KvCache::F16 => 2.0,
            KvCache::Q8 => 1.125,
        };
        let c = &m.cfg;
        let mut slot_layer = vec![0usize; c.n_slots()];
        for s in c.steps() {
            slot_layer[s.slot] = s.layer;
        }
        slot_layer
            .iter()
            .map(|&li| {
                let l = &self.layers[li];
                let rows = if l.full { pos } else { self.ring() };
                (2.0 * el * (rows * l.nkv * 128) as f64) as usize
            })
            .sum()
    }

    /// The bytes a session's buffers may reach by position `pos`: every slot at the capacity
    /// its growth may leave it with (a quarter past what the positions take, in steps of 256
    /// rows; a sliding slot's at most its ring), and the convolutions' rings.
    fn grown_bytes(&self, m: &Inkling2Model, pos: usize) -> usize {
        let el = match m.kv {
            KvCache::F32 => 4.0,
            KvCache::F16 => 2.0,
            KvCache::Q8 => 1.125,
        };
        let c = &m.cfg;
        let rows = (pos.max(sess_min()) + pos / 4).next_multiple_of(256);
        let rings = (c.conv_kernel_size - 1 + ROLLBACK) * 4;
        let mut slot_layer = vec![0usize; c.n_slots()];
        for s in c.steps() {
            slot_layer[s.slot] = s.layer;
        }
        slot_layer
            .iter()
            .map(|&li| {
                let l = &self.layers[li];
                let kw = l.nkv * 128;
                let rows = if l.full { rows } else { rows.min(self.ring()) };
                (2.0 * el * (rows * kw) as f64) as usize + rings * 2 * (kw + self.h)
            })
            .sum()
    }

    /// `OXINFER_INKLING_SESS_BUDGET=BYTES` (tests): a card with that much for its sessions'
    /// buffers in all; `Nx`: N times what a session starts with ([`FRESH`]; no limit until
    /// one was made).
    fn budget() -> Option<usize> {
        static BUDGET: std::sync::OnceLock<Option<(f64, bool)>> = std::sync::OnceLock::new();
        let (n, fresh) = (*BUDGET.get_or_init(|| {
            let v = std::env::var("OXINFER_INKLING_SESS_BUDGET").ok()?;
            match v.strip_suffix('x') {
                Some(f) => Some((f.parse().ok()?, true)),
                None => Some((v.parse().ok()?, false)),
            }
        }))?;
        if !fresh {
            return Some(n as usize);
        }
        match FRESH.load(Ordering::Relaxed) {
            0 => None,
            f => Some((n * f as f64) as usize),
        }
    }

    /// What the device can still give its sessions (its free memory less [`SESS_RESERVE`]; of
    /// [`Self::budget`], what the live sessions do not hold), and what the sessions requests
    /// run on were promised and have not grown into yet ([`HELD`]), `but` for session `but`'s
    /// own promise.
    fn promised_free(&self, but: Option<u64>) -> (usize, usize) {
        let me = self as *const Engine as usize;
        let h = held();
        let free = match Self::budget() {
            Some(b) => b.saturating_sub(h.iter().filter(|e| e.engine == me).map(|e| e.cur).sum()),
            None => {
                let (mut free, mut tot) = (0usize, 0usize);
                unsafe { self.x.cuMemGetInfo_v2(&mut free, &mut tot) };
                crate::cuda::usable_free(free, tot).saturating_sub(SESS_RESERVE)
            }
        };
        let owed: usize = h
            .iter()
            .filter(|e| e.engine == me && Some(e.id) != but)
            .map(|e| e.target.saturating_sub(e.cur))
            .sum();
        (free, owed)
    }

    /// Whether session `id`, holding `cur` bytes, may take `extra` more: inside what its
    /// request was promised, whatever is free; beyond it (or with nothing promised), only
    /// what the other sessions' promises leave.
    fn may_take(&self, id: u64, cur: usize, extra: usize) -> bool {
        if !promises_on() {
            return true;
        }
        let target = held().iter().find(|e| e.id == id).map_or(0, |e| e.target);
        let (free, owed) = self.promised_free(Some(id));
        if cur + extra <= target {
            // (The device says whether it has them, `try_alloc`; a budget is asked here.)
            Self::budget().is_none() || free >= extra
        } else {
            free.saturating_sub(owed) >= extra
        }
    }

    /// A fresh device session for `m` able to hold `pos` positions.
    fn new_sess(&self, m: &Inkling2Model, pos: usize) -> Option<DevSess> {
        let t_new = std::time::Instant::now();
        let c = &m.cfg;
        let fmt = match m.kv {
            KvCache::F32 => 0,
            KvCache::F16 => 1,
            KvCache::Q8 => 2,
        };
        let el = [4usize, 2, 1][fmt as usize];
        let back = c.conv_kernel_size - 1;
        let mut slot_layer = vec![0usize; c.n_slots()];
        for s in c.steps() {
            slot_layer[s.slot] = s.layer;
        }
        // Tests: `OXINFER_INKLING_SESS_MAX=N`, at most N sessions on the device at a time (a
        // card with room for N).
        static MAX: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
        if MAX
            .get_or_init(|| std::env::var("OXINFER_INKLING_SESS_MAX").ok().and_then(|v| v.parse().ok()))
            .is_some_and(|n| LIVE.load(std::sync::atomic::Ordering::Relaxed) >= n)
        {
            return None;
        }
        // Not into the room the running requests' sessions were promised.
        {
            let rows = back + ROLLBACK;
            let bytes: usize = slot_layer
                .iter()
                .map(|&li| {
                    let l = &self.layers[li];
                    let kw = l.nkv * 128;
                    let per = [4.0, 2.0, 1.125][fmt as usize];
                    (2.0 * per * (self.cap_for(l, pos) * kw) as f64) as usize + rows * 8 * (kw + self.h)
                })
                .sum();
            if pos <= sess_min() {
                FRESH.store(bytes, Ordering::Relaxed);
            }
            let (free, owed) = self.promised_free(None);
            if promises_on() && free.saturating_sub(owed) < bytes {
                debug(&format!(
                    "no place for a session of {pos} positions ({:.0} MB): {:.0} MB free, {:.0} MB promised",
                    bytes as f64 / 1e6,
                    free as f64 / 1e6,
                    owed as f64 / 1e6
                ));
                return None;
            }
        }
        LIVE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut sess = DevSess {
            x: self.x.clone(),
            ctx: self.ctx,
            slots: Vec::new(),
            fmt,
            graphs: Vec::new(),
            engine: self as *const Engine as usize,
            fresh: pos <= sess_min(),
            stream: self.stream,
            id: SESS_IDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
        };
        for &li in &slot_layer {
            let l = &self.layers[li];
            let kw = l.nkv * 128;
            let cap = self.cap_for(l, pos);
            // The convolutions' rings by position, as the host's (`ConvRing`).
            let rows = back + ROLLBACK;
            let hist_len = [rows * kw, rows * kw, rows * self.h, rows * self.h];
            // Every buffer of the slot, or none (what was allocated goes with `sess`).
            let mut slot = Slot {
                k: 0,
                v: 0,
                ks: 0,
                vs: 0,
                cap,
                ring: if l.full { usize::MAX } else { self.ring() },
                kw,
                hist: [0; 4],
                hist_len,
            };
            let q8 = fmt == 2;
            let ok = (|| -> Option<()> {
                slot.k = self.try_alloc(cap * kw * el)?;
                slot.v = self.try_alloc(cap * kw * el)?;
                if q8 {
                    slot.ks = self.try_alloc(cap * kw / 32 * 4)?;
                    slot.vs = self.try_alloc(cap * kw / 32 * 4)?;
                }
                for i in 0..4 {
                    slot.hist[i] = self.try_alloc(hist_len[i] * 4)?;
                }
                Some(())
            })();
            sess.slots.push(slot);
            ok?;
        }
        unsafe { self.x.cuStreamSynchronize(self.stream) };
        if std::env::var("OXINFER_GPU_PLAN_DEBUG").is_ok_and(|v| v != "0") {
            let rings: usize = sess.slots.iter().map(|s| s.hist_len.iter().sum::<usize>() * 4).sum();
            let (full, sliding): (Vec<&Slot>, Vec<&Slot>) = sess.slots.iter().partition(|s| s.ring == usize::MAX);
            let mb = |v: &[&Slot]| v.iter().map(|s| sess.bytes_of(s)).sum::<usize>() as f64 / 1e6;
            debug(&format!(
                "a session for {pos} positions: {:.0} MB of caches in {} full slots ({} rows), {:.0} MB in {} sliding ones ({} rows of {}), {:.0} MB of convolution rings, in {:.3} s (at {:.3} s)",
                mb(&full),
                full.len(),
                full.first().map_or(0, |s| s.cap),
                mb(&sliding),
                sliding.len(),
                sliding.first().map_or(0, |s| s.cap),
                self.ring(),
                rings as f64 / 1e6,
                t_new.elapsed().as_secs_f64(),
                stamp()
            ));
        }
        sess.note_held();
        Some(sess)
    }

    /// Grows the full layers' caches of `s` to hold `need` positions (copying what they hold), by
    /// a quarter at least; false when the device cannot hold them (the slots grown until then
    /// stay grown: each has its own capacity). One slot at a time, its old buffers freed before
    /// the next slot's new ones are made: the device holds one slot twice at most, where making
    /// every new buffer first took the whole cache twice (a prompt of 19k tokens beside another
    /// session on a 16 GB card: 1.6 GB more than the two hold, which it did not have).
    fn grow(&self, m: &Inkling2Model, s: &mut DevSess, need: usize) -> bool {
        let el = [4usize, 2, 1][s.fmt as usize];
        let c = &m.cfg;
        let mut slot_layer = vec![0usize; c.n_slots()];
        for st in c.steps() {
            slot_layer[st.slot] = st.layer;
        }
        let mut grown = false;
        let mut ok = true;
        for (i, &li) in slot_layer.iter().enumerate() {
            let l = &self.layers[li];
            let sl = &s.slots[i];
            // (A sliding layer's ring grows as a full layer's cache does until it is whole: up
            // to there it has not wrapped, and its rows are where the larger one has them.)
            if sl.cap >= need.min(sl.ring) {
                continue;
            }
            debug_assert!(l.full == (sl.ring == usize::MAX));
            let cap = need.max(sl.cap + sl.cap / 4).next_multiple_of(256).min(sl.ring);
            let n = cap * sl.kw;
            let n_old = sl.cap * sl.kw;
            let mut b = [0u64; 4];
            let sizes = [
                n * el,
                n * el,
                if sl.ks != 0 { n / 32 * 4 } else { 0 },
                if sl.vs != 0 { n / 32 * 4 } else { 0 },
            ];
            // Past what its request was promised, only what the other requests' promises
            // leave: the session that outgrows its room is the one that makes do.
            let extra = sizes.iter().sum::<usize>() - (2 * n_old * el + if sl.ks != 0 { n_old / 32 * 8 } else { 0 });
            if !self.may_take(s.id, s.held_bytes(), extra) {
                ok = false;
                debug(&format!(
                    "no room left for {need} positions of context beside the running requests'"
                ));
                break;
            }
            for (p, &bytes) in b.iter_mut().zip(&sizes) {
                if bytes > 0 {
                    match self.try_alloc(bytes) {
                        Some(d) => *p = d,
                        None => {
                            ok = false;
                            break;
                        }
                    }
                }
            }
            if !ok {
                for p in b {
                    if p != 0 {
                        unsafe { self.x.cuMemFree_v2(p) };
                    }
                }
                debug(&format!("no device memory for {need} positions of context"));
                break;
            }
            let sl = &mut s.slots[i];
            for (old, (d, bytes)) in [&mut sl.k, &mut sl.v, &mut sl.ks, &mut sl.vs].into_iter().zip(b.into_iter().zip([
                n_old * el,
                n_old * el,
                n_old / 32 * 4,
                n_old / 32 * 4,
            ])) {
                if *old != 0 {
                    unsafe { self.x.cuMemcpyDtoDAsync_v2(d, *old, bytes, self.stream) };
                    let o = std::mem::replace(old, d);
                    unsafe {
                        self.x.cuStreamSynchronize(self.stream);
                        self.x.cuMemFree_v2(o);
                    }
                }
            }
            sl.cap = cap;
            grown = true;
        }
        if grown {
            s.note_held();
            s.fresh = false;
            s.drop_graph();
            debug(&format!(
                "a session's caches grown for {need} positions: {:.0} MB",
                s.slots.iter().map(|sl| s.bytes_of(sl)).sum::<usize>() as f64 / 1e6
            ));
        }
        ok
    }

    /// Copies the host caches and histories of `sess` into a new device session with room for
    /// `room` more positions (None when the device cannot hold it).
    fn upload_sess(&self, m: &Inkling2Model, sess: &Inkling2Session, room: usize) -> Option<DevSess> {
        let pos = sess.pos;
        let ds = self.new_sess(m, pos + room)?;
        let el = [4usize, 2, 1][ds.fmt as usize];
        for (hs, d) in sess.layers.iter().zip(&ds.slots) {
            let kw = d.kw;
            for (i, hp) in d.hist.iter().enumerate() {
                // The host's ring by position, in the device's layout (a fresh session's is the
                // device's zeros already).
                if pos == 0 {
                    break;
                }
                let v = &hs.hist[i].rows;
                debug_assert_eq!(v.len(), d.hist_len[i]);
                unsafe { self.htod(*hp, v.as_ptr() as *const c_void, v.len() * 4) };
            }
            // Rows first..pos to rows p % cap: at most two runs (the ring wraps once).
            for (rows, dev, devs) in [(&hs.k, d.k, d.ks), (&hs.v, d.v, d.vs)] {
                // A ring holds the last `cap` positions (all a sliding layer reads).
                let from = hs.first.max(pos.saturating_sub(d.cap));
                for (p0, p1) in runs(from, pos, d.cap) {
                    let (r, at, n) = (p0 - hs.first, p0 % d.cap, p1 - p0);
                    let (src, bytes): (*const c_void, usize) = match rows.mode {
                        KvCache::F32 => (rows.f[r * kw..].as_ptr() as *const c_void, n * kw * 4),
                        KvCache::F16 => (rows.h[r * kw..].as_ptr() as *const c_void, n * kw * 2),
                        KvCache::Q8 => (rows.q[r * kw..].as_ptr() as *const c_void, n * kw),
                    };
                    unsafe { self.htod(dev + (at * kw * el) as u64, src, bytes) };
                    if rows.mode == KvCache::Q8 {
                        let g = kw / 32;
                        unsafe { self.htod(devs + (at * g * 4) as u64, rows.s[r * g..].as_ptr() as *const c_void, n * g * 4) };
                    }
                }
            }
        }
        Some(ds)
    }

    /// Writes a device session back into the host caches of `sess` (the device copy is dropped).
    fn download_sess(&self, m: &Inkling2Model, ds: &DevSess, sess: &mut Inkling2Session) {
        let pos = sess.pos;
        let c = &m.cfg;
        let mut slot_layer = vec![0usize; c.n_slots()];
        for st in c.steps() {
            slot_layer[st.slot] = st.layer;
        }
        let el = [4usize, 2, 1][ds.fmt as usize];
        let mode = [KvCache::F32, KvCache::F16, KvCache::Q8][ds.fmt as usize];
        let t0 = std::time::Instant::now();
        let mut moved = 0usize;
        for ((hs, d), &li) in sess.layers.iter_mut().zip(&ds.slots).zip(&slot_layer) {
            let kw = d.kw;
            for (i, hp) in d.hist.iter().enumerate() {
                let v = &mut hs.hist[i].rows;
                v.resize(d.hist_len[i], 0.0);
                unsafe { self.cu.cuMemcpyDtoH_v2(v.as_mut_ptr() as *mut c_void, *hp, v.len() * 4) };
            }
            let l = &self.layers[li];
            // (A sliding layer keeps `ROLLBACK` positions more than its window, as on the host.)
            let first = if l.full { 0 } else { pos.saturating_sub(self.window + ROLLBACK) };
            let n = pos - first;
            let rows_of = |dev: u64, devs: u64| -> KvRows {
                let mut kr = KvRows::new(mode);
                let mut raw = vec![0u8; n * kw * el];
                let mut sc = vec![0f32; if mode == KvCache::Q8 { n * kw / 32 } else { 0 }];
                // (Fresh buffers: `cuda::touch_before_download`.)
                crate::cuda::touch_before_download(&mut raw);
                crate::cuda::touch_before_download(&mut sc);
                for (p0, p1) in runs(first, pos, d.cap) {
                    let (r, at, c) = (p0 - first, p0 % d.cap, p1 - p0);
                    unsafe {
                        self.cu.cuMemcpyDtoH_v2(
                            raw[r * kw * el..].as_mut_ptr() as *mut c_void,
                            dev + (at * kw * el) as u64,
                            c * kw * el,
                        )
                    };
                    if mode == KvCache::Q8 {
                        let g = kw / 32;
                        unsafe {
                            self.cu
                                .cuMemcpyDtoH_v2(sc[r * g..].as_mut_ptr() as *mut c_void, devs + (at * g * 4) as u64, c * g * 4)
                        };
                    }
                }
                match mode {
                    KvCache::F32 => kr.f = raw.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect(),
                    KvCache::F16 => kr.h = raw.as_chunks::<2>().0.iter().map(|b| u16::from_le_bytes(*b)).collect(),
                    KvCache::Q8 => {
                        kr.q = raw.iter().map(|&b| b as i8).collect();
                        kr.s = sc;
                    }
                }
                kr
            };
            let k = rows_of(d.k, d.ks);
            let v = rows_of(d.v, d.vs);
            moved += 2 * n * kw * el;
            *hs = LayerState {
                k,
                v,
                first,
                hist: std::mem::take(&mut hs.hist),
            };
        }
        debug(&format!(
            "a session of {pos} positions back on the host: {:.0} MB of caches in {:.2} s",
            moved as f64 / 1e6,
            t0.elapsed().as_secs_f64()
        ));
    }

    /// Runs `x` (`[t, hidden]`) through the device session of `sess`.
    /// None, with `sess` as it was, when the device cannot hold its caches for this call.
    /// `capture`: the steps whose entering streams go to `feats` (`[t][capture.len()][hidden]`;
    /// the final-normed one, `steps().len() + 1`, is the caller's).
    fn run_pass(
        &self,
        m: &Inkling2Model,
        sess: &mut Inkling2Session,
        x: &[f32],
        t: usize,
        capture: &[usize],
        mut feats: Option<&mut Vec<f32>>,
    ) -> Option<Vec<f32>> {
        let nf = capture.len();
        if let Some(f) = feats.as_deref_mut() {
            f.clear();
            f.resize(t * nf * self.h, 0.0);
        }
        let h = self.h;
        assert!(unsafe { self.x.cuCtxSetCurrent(self.ctx) } == 0, "inkling cuda: context");
        // (Without device memory for it: the idle sessions' buffers first, `make_room`.)
        if sess.dev.is_none() {
            let ds = loop {
                match self.upload_sess(m, sess, t) {
                    Some(ds) => break ds,
                    None if m.make_room() => {}
                    None => return None,
                }
            };
            // (What its request was promised is this session's now.)
            ds.promise(sess.dev_room);
            sess.dev = Some(DevBox(Box::new(ds)));
        }
        // Room for the whole call before any of it runs.
        {
            let ds: &mut DevSess = sess.dev.as_mut().unwrap().0.as_any().downcast_mut::<DevSess>().unwrap();
            while !self.grow(m, ds, sess.pos + t) {
                if !m.make_room() {
                    return None;
                }
            }
        }
        let ar = self.arena.lock().unwrap();
        // The LoRA updates of this call: the strengths as they are now, on the device before the
        // passes that read them.
        let ls = self.lora_set(m);
        let lo = ls.pass();
        if lo.sig != 0 {
            unsafe {
                self.x
                    .cuMemcpyHtoDAsync_v2(lo.st_dev, lo.st.as_ptr() as *const c_void, lo.st.len() * 4, self.stream);
            }
        }
        // (A fresh buffer: on a unified-memory device the driver fills pages that are not in the
        // page table yet many times slower, `cuda::touch_before_download`.)
        let mut out = vec![0f32; t * h];
        crate::cuda::touch_before_download(&mut out);
        let mut done = 0;
        while done < t {
            let n = (t - done).min(CHUNK);
            let pos = sess.pos;
            let ds: &mut DevSess = sess.dev.as_mut().unwrap().0.as_any().downcast_mut::<DevSess>().unwrap();
            if ds.engine != self as *const Engine as usize {
                ds.drop_graph();
                ds.engine = self as *const Engine as usize;
            }
            let info = [pos as i32, 0, 0, 0];
            unsafe {
                self.x
                    .cuMemcpyHtoDAsync_v2(ar.info, info.as_ptr() as *const c_void, 16, self.stream);
                self.x
                    .cuMemcpyHtoDAsync_v2(ar.x, x[done * h..].as_ptr() as *const c_void, n * h * 4, self.stream);
            }
            if n <= MV_T && graphs() && self.prof.is_none() {
                // Passes of a few tokens as CUDA graphs, one per token count and captured steps.
                let caps: Vec<usize> = ds.slots.iter().map(|s| s.cap).collect();
                // (And one set of LoRA updates: a session that changes adapter captures again.)
                if ds.graphs.first().is_some_and(|g| g.2 != caps || g.5 != lo.sig) {
                    ds.drop_graph();
                }
                if !ds.graphs.iter().any(|g| g.0 == n && g.1 == capture)
                    && let Some((e, g)) = self.capture(m, &ar, &[&*ds], n, capture, &ls, &lo)
                {
                    ds.graphs.push((n, capture.to_vec(), caps, e, g, lo.sig));
                }
                match ds.graphs.iter().find(|g| g.0 == n && g.1 == capture) {
                    Some(g) => assert!(unsafe { self.x.cuGraphLaunch(g.3, self.stream) } == 0, "inkling cuda: graph launch"),
                    None => self.pass(m, &ar, &[&*ds], n, capture, &ls, &lo),
                }
            } else {
                self.pass(m, &ar, &[&*ds], n, capture, &ls, &lo);
            }
            let mut cap = vec![0f32; if feats.is_some() { nf * n * h } else { 0 }];
            crate::cuda::touch_before_download(&mut cap);
            unsafe {
                self.x
                    .cuMemcpyDtoHAsync_v2(out[done * h..].as_mut_ptr() as *mut c_void, ar.out, n * h * 4, self.stream);
                if !cap.is_empty() {
                    self.x
                        .cuMemcpyDtoHAsync_v2(cap.as_mut_ptr() as *mut c_void, ar.cap, cap.len() * 4, self.stream);
                }
                let rc = self.x.cuStreamSynchronize(self.stream);
                assert!(rc == 0, "inkling cuda: a pass failed ({rc})");
            }
            if let Some(f) = feats.as_deref_mut() {
                for k in 0..nf {
                    for ti in 0..n {
                        let dst = ((done + ti) * nf + k) * h;
                        f[dst..dst + h].copy_from_slice(&cap[(k * n + ti) * h..(k * n + ti + 1) * h]);
                    }
                }
            }
            self.prof_collect();
            sess.pos += n;
            done += n;
        }
        Some(out)
    }

    /// One token for each session of `sess` in one pass (`x`: `[rows, hidden]`), advancing them:
    /// the final-normed hidden states of the rows. None, the sessions' state as it was (one that
    /// was on the host may be on the device now), when the device does not take them: a session
    /// it cannot hold, an adapter without a kernel on, more rows than the decode kernels take.
    fn run_rows(&self, m: &Inkling2Model, sess: &mut [&mut Inkling2Session], x: &[f32]) -> Option<Vec<f32>> {
        let (b, h) = (sess.len(), self.h);
        if !(2..=MV_T).contains(&b) || !rows_on() || x.len() != b * h {
            return None;
        }
        assert!(unsafe { self.x.cuCtxSetCurrent(self.ctx) } == 0, "inkling cuda: context");
        // Every session on the device, with room for its token, before anything runs.
        let me = self as *const Engine as usize;
        for s in sess.iter_mut() {
            if s.dev.is_none() {
                let ds = loop {
                    match self.upload_sess(m, s, 1) {
                        Some(ds) => break ds,
                        None if m.make_room() => {}
                        None => return None,
                    }
                };
                ds.promise(s.dev_room);
                s.dev = Some(DevBox(Box::new(ds)));
            }
            let pos = s.pos;
            let ds: &mut DevSess = s.dev.as_mut().unwrap().0.as_any().downcast_mut::<DevSess>().unwrap();
            // (A session of an engine an adapter's attach replaced: its own pass sees to it.)
            if ds.engine != me {
                return None;
            }
            while !self.grow(m, ds, pos + 1) {
                if !m.make_room() {
                    return None;
                }
            }
        }
        let ar = self.arena.lock().unwrap();
        // The requests running at one time use the same adapter (the pool's gate), so the
        // updates of this pass are every row's; one without a kernel leaves the pass to the CPU.
        let ls = self.lora_set(m);
        if ls.is_blocked() {
            return None;
        }
        let lo = ls.pass();
        if lo.sig != 0 {
            unsafe {
                self.x
                    .cuMemcpyHtoDAsync_v2(lo.st_dev, lo.st.as_ptr() as *const c_void, lo.st.len() * 4, self.stream);
            }
        }
        // Rows in the order of the sessions' device state, whatever order their tokens came in:
        // the same sessions decoding together use one captured graph.
        let mut dss: Vec<(usize, &DevSess, usize)> = sess
            .iter_mut()
            .enumerate()
            .map(|(i, s)| {
                let pos = s.pos;
                let ds: &DevSess = s.dev.as_mut().unwrap().0.as_any().downcast_mut::<DevSess>().unwrap();
                (i, ds, pos)
            })
            .collect();
        dss.sort_by_key(|d| d.1 as *const DevSess as usize);
        let ss: Vec<&DevSess> = dss.iter().map(|d| d.1).collect();
        let mut info = vec![0i32; 4 * b];
        let mut xr = vec![0f32; b * h];
        for (j, &(i, _, pos)) in dss.iter().enumerate() {
            info[4 * j] = pos as i32;
            xr[j * h..(j + 1) * h].copy_from_slice(&x[i * h..(i + 1) * h]);
        }
        // The rows' state for the launches that take every row's at once.
        let n_slots = ss[0].slots.len();
        debug_assert!(n_slots <= m.cfg.steps().len());
        let tabled = row_tables() && ss.iter().all(|s| s.fmt == ss[0].fmt);
        let mut tab = vec![RowSt::default(); if tabled { n_slots * MV_T } else { 0 }];
        if tabled {
            for (j, d) in ss.iter().enumerate() {
                for (si, s) in d.slots.iter().enumerate() {
                    tab[si * MV_T + j] = RowSt {
                        kc: s.k,
                        vc: s.v,
                        ks: s.ks,
                        vs: s.vs,
                        hist: s.hist,
                        cap: s.cap as u32,
                        _p: 0,
                    };
                }
            }
        }
        unsafe {
            self.x
                .cuMemcpyHtoDAsync_v2(ar.infos, info.as_ptr() as *const c_void, 16 * b, self.stream);
            self.x
                .cuMemcpyHtoDAsync_v2(ar.x, xr.as_ptr() as *const c_void, b * h * 4, self.stream);
            if tabled {
                self.x.cuMemcpyHtoDAsync_v2(
                    ar.rowtab,
                    tab.as_ptr() as *const c_void,
                    std::mem::size_of_val(&tab[..]),
                    self.stream,
                );
            }
        }
        let exec = if graphs() && self.prof.is_none() {
            // A graph's launches hold what they were recorded with: with the table, the number
            // of rows and their cache format (any sessions then use it); without, the sessions'
            // buffers.
            let key: Vec<u64> = if tabled {
                vec![b as u64, ss[0].fmt as u64, lo.sig]
            } else {
                ss.iter()
                    .flat_map(|d| {
                        d.slots
                            .iter()
                            .flat_map(|s| [s.k, s.v, s.ks, s.vs, s.hist[0], s.hist[1], s.hist[2], s.hist[3], s.cap as u64])
                            .chain([d.fmt as u64, u64::MAX])
                    })
                    .chain([lo.sig])
                    .collect()
            };
            let mut gs = self.row_graphs.lock().unwrap();
            match gs.iter().position(|g| g.key == key) {
                Some(i) => {
                    let g = gs.remove(i);
                    gs.push(g);
                }
                None => {
                    if let Some((exec, graph)) = self.capture(m, &ar, &ss, b, &[], &ls, &lo) {
                        if gs.len() >= ROW_GRAPHS {
                            let old = gs.remove(0);
                            unsafe {
                                self.x.cuGraphExecDestroy(old.exec);
                                self.x.cuGraphDestroy(old.graph);
                            }
                        }
                        gs.push(RowGraph {
                            key: key.clone(),
                            exec,
                            graph,
                        });
                    }
                }
            }
            gs.last().filter(|g| g.key == key).map(|g| g.exec)
        } else {
            None
        };
        match exec {
            Some(e) => assert!(unsafe { self.x.cuGraphLaunch(e, self.stream) } == 0, "inkling cuda: graph launch"),
            None => self.pass(m, &ar, &ss, b, &[], &ls, &lo),
        }
        let mut out = vec![0f32; b * h];
        unsafe {
            self.x
                .cuMemcpyDtoHAsync_v2(out.as_mut_ptr() as *mut c_void, ar.out, b * h * 4, self.stream);
            let rc = self.x.cuStreamSynchronize(self.stream);
            assert!(rc == 0, "inkling cuda: a pass of rows failed ({rc})");
        }
        self.prof_collect();
        // Back in the callers' order.
        let mut hs = vec![0f32; b * h];
        for (j, &(i, ..)) in dss.iter().enumerate() {
            hs[i * h..(i + 1) * h].copy_from_slice(&out[j * h..(j + 1) * h]);
        }
        drop((dss, ss, ls, ar));
        for s in sess.iter_mut() {
            s.pos += 1;
        }
        Some(hs)
    }

    /// Records a pass of `t` tokens as a graph: its launches and copies added as nodes one after
    /// the other, not captured from the stream. A stream capture fails when another thread
    /// synchronizes the context meanwhile (`cuCtxSynchronize`, which the backend's matmuls and
    /// the decode plans call: it waits for the capturing stream too), and so does that thread's
    /// call: on a DGX Spark, `lora_side_paths_match_the_cpu_and_switch_per_pass` beside the
    /// backend's tests failed with launch error 901 (capture invalidated) and took one of them
    /// with it in about one run in three.
    #[allow(clippy::too_many_arguments)]
    fn capture(
        &self,
        m: &Inkling2Model,
        ar: &Arena,
        ss: &[&DevSess],
        t: usize,
        capture: &[usize],
        ls: &LoraSet,
        lo: &LoraPass,
    ) -> Option<(F, F)> {
        let t_graph = std::time::Instant::now();
        let mut g = std::ptr::null_mut();
        if unsafe { self.x.cuGraphCreate(&mut g, 0) } != 0 || g.is_null() {
            return None;
        }
        REC.set(Some((g, std::ptr::null_mut(), true)));
        self.pass(m, ar, ss, t, capture, ls, lo);
        let (_, last, ok) = REC.take().expect("inkling cuda: recording");
        if !ok || last.is_null() {
            unsafe { self.x.cuGraphDestroy(g) };
            debug("graph recording failed");
            return None;
        }
        let mut exec = std::ptr::null_mut();
        if unsafe { self.x.cuGraphInstantiateWithFlags(&mut exec, g, 0) } != 0 {
            unsafe { self.x.cuGraphDestroy(g) };
            debug("graph instantiation failed");
            return None;
        }
        if debugging() {
            debug(&format!(
                "a pass of {t} tokens ({} sessions) recorded as a graph in {:.3} s (at {:.3} s)",
                ss.len(),
                t_graph.elapsed().as_secs_f64(),
                stamp()
            ));
        }
        Some((exec, g))
    }

    /// The unembedding of `hidden` (`[t, hidden]`), soft-capped when `cap`, with the LoRA
    /// updates of `m`'s head.
    fn logits(&self, m: &Inkling2Model, hidden: &[f32], t: usize, cap: bool) -> Vec<f32> {
        let (h, v, u) = (self.h, self.vocab, self.unpadded);
        assert!(unsafe { self.x.cuCtxSetCurrent(self.ctx) } == 0, "inkling cuda: context");
        let ar = self.arena.lock().unwrap();
        let ls = self.lora_set(m);
        let lo = ls.pass();
        if lo.any(std::slice::from_ref(&ls.head)) {
            unsafe {
                self.x
                    .cuMemcpyHtoDAsync_v2(lo.st_dev, lo.st.as_ptr() as *const c_void, lo.st.len() * 4, self.stream);
            }
        }
        let mut out = vec![0f32; t * u];
        crate::cuda::touch_before_download(&mut out);
        let mut done = 0;
        while done < t {
            let n = (t - done).min(16);
            unsafe {
                self.x
                    .cuMemcpyHtoDAsync_v2(ar.x, hidden[done * h..].as_ptr() as *const c_void, n * h * 4, self.stream);
            }
            self.lin(&self.head, ar.x, ar.head, n, h, v, false);
            self.lora(&lo, &[(&ls.head, ar.x, ar.head, h, v)], n);
            let tot = (n * u) as u32;
            let cp = if cap { self.softcap } else { 0.0 };
            self.go(
                self.f("softcap_k"),
                (tot.div_ceil(256), 1, 1),
                256,
                &mut args![ar.head, ar.head_out, v as u32, u as u32, n as u32, cp],
            );
            unsafe {
                self.x
                    .cuMemcpyDtoHAsync_v2(out[done * u..].as_mut_ptr() as *mut c_void, ar.head_out, n * u * 4, self.stream);
                assert!(self.x.cuStreamSynchronize(self.stream) == 0, "inkling cuda: the unembedding failed");
            }
            self.prof_collect();
            done += n;
        }
        out
    }
}

/// Positions `a..b` of a ring of `cap` rows as runs of consecutive rows (at most two when
/// `b - a <= cap`).
fn runs(a: usize, b: usize, cap: usize) -> Vec<(usize, usize)> {
    let mut v = Vec::new();
    let mut p = a;
    while p < b {
        let end = b.min((p / cap + 1) * cap);
        v.push((p, end));
        p = end;
    }
    v
}

/// The decode steps of several sessions as one pass (`OXINFER_INKLING_ROWS=0`: one after the
/// other, as before, for comparisons).
fn rows_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OXINFER_INKLING_ROWS").map_or(true, |v| v != "0"))
}

/// Whether a pass of `t` tokens groups its routed experts by expert, each read once for the
/// tokens that chose it (the same bits as once per token). From 2 tokens where the device's
/// memory is the host's, whose passes are bound by reading the weights; from 4 on a discrete
/// card, where two or three tokens seldom choose the same expert and the groups' third launch
/// costs more than the reads saved (RTX 5080, Mini UD-IQ2_XXS, a step of 2 / 3 / 4 rows:
/// 14.5 / 17.4 / 19.7 ms grouped, 13.5 / 16.4 / 20.5 not). `OXINFER_INKLING_EXPERT_GROUPS=0`:
/// never (once per token, as before), `=1`: from 2 tokens whatever the device.
fn expert_groups(t: usize) -> bool {
    static FROM: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    t >= *FROM.get_or_init(|| match std::env::var("OXINFER_INKLING_EXPERT_GROUPS").as_deref() {
        Ok("0") => usize::MAX,
        Ok("1") => 2,
        _ if crate::cuda::integrated() => 2,
        _ => 4,
    })
}

/// The ops on the sessions' state of a pass of rows as one launch for all the rows, their
/// buffers from a table (`OXINFER_INKLING_ROW_TABLES=0`: a launch per row, as before).
fn row_tables() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OXINFER_INKLING_ROW_TABLES").map_or(true, |v| v != "0"))
}

/// Decode steps as CUDA graphs (`OXINFER_INKLING_GRAPH=0`: launched op by op).
fn graphs() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OXINFER_INKLING_GRAPH").map_or(true, |v| v != "0"))
}

impl DevEngine for Engine {
    fn rollback(&self) -> usize {
        ROLLBACK
    }
    /// Passes of up to `MV_T` tokens run on the decode kernels, each token as alone.
    fn exact_tokens(&self) -> usize {
        MV_T
    }
    fn run(&self, m: &Inkling2Model, sess: &mut Inkling2Session, x: &[f32], t: usize, want: super::DevWant) -> bool {
        let (capture, feats) = match want.capture {
            Some((c, f)) => (c, Some(f)),
            None => (&[][..], None),
        };
        if capture.len() > MAX_CAPTURE {
            return false;
        }
        // An update without a kernel is on: this pass is the CPU's (the session goes back to the
        // host; the passes of requests without that adapter come back here).
        if self.lora_set(m).is_blocked() {
            return false;
        }
        let Some(mut hs) = self.run_pass(m, sess, x, t, capture, feats) else {
            // The device cannot hold this session: it stays on the host until a session
            // leaves the device ([`crate::inkling::DEV_FREED`]).
            sess.dev_off = true;
            sess.dev_off_at = crate::inkling::DEV_FREED.load(std::sync::atomic::Ordering::Relaxed);
            return false;
        };
        crate::cuda::pass_ran(&mut hs);
        if let Some((l, rows)) = want.logits {
            let r = rows.min(t);
            *l = self.logits(m, &hs[(t - r) * self.h..], r, true);
        }
        if let Some(hv) = want.hidden {
            *hv = hs;
        }
        true
    }
    /// One pass for the rows ([`Engine::run_rows`]) and the head over them, as a one-token
    /// pass's ([`Engine::logits`], whose rows are each as alone).
    fn run_rows(&self, m: &Inkling2Model, sess: &mut [&mut Inkling2Session], x: &[f32]) -> Option<Vec<f32>> {
        let b = sess.len();
        let mut hs = Engine::run_rows(self, m, sess, x)?;
        crate::cuda::pass_ran(&mut hs);
        Some(self.logits(m, &hs, b, true))
    }
    fn forward(&self, m: &Inkling2Model, sess: &mut Inkling2Session, x: &[f32], t: usize) -> Vec<f32> {
        let mut hs = self
            .run_pass(m, sess, x, t, &[], None)
            .expect("inkling cuda: no device memory for the session");
        crate::cuda::pass_ran(&mut hs);
        hs
    }
    fn head(&self, m: &Inkling2Model, hidden: &[f32], t: usize, cap: bool) -> Option<Vec<f32>> {
        // (With an update without a kernel on, the pass was the CPU's and so is its head.)
        if self.lora_set(m).is_blocked() {
            return None;
        }
        Some(self.logits(m, hidden, t, cap))
    }
    /// The side paths are read again from the model at the next pass: the engine stays.
    fn adapters_changed(&self) -> bool {
        self.lora_stale.store(true, Ordering::SeqCst);
        true
    }
    fn to_host(&self, m: &Inkling2Model, sess: &mut Inkling2Session) {
        let Some(mut d) = sess.dev.take() else { return };
        assert!(unsafe { self.x.cuCtxSetCurrent(self.ctx) } == 0, "inkling cuda: context");
        let ds = d.0.as_any().downcast_mut::<DevSess>().unwrap();
        self.download_sess(m, ds, sess);
    }
    fn places(&self) -> bool {
        true
    }
    fn claim(&self, m: &Inkling2Model, sess: &mut Inkling2Session, reach: usize) -> Option<bool> {
        if unsafe { self.x.cuCtxSetCurrent(self.ctx) } != 0 {
            return None;
        }
        // A place is given where the device holds the session at the size its request may
        // bring it to, beside what the sessions of the running requests may still grow by: a
        // request that does not fit waits for a place, or has an idle session make room,
        // instead of taking the room the running ones grow into and sending one of them to
        // the CPU in the middle of its reply.
        if !promises_on() {
            // As before: a place while the device could still hold a session of 4096
            // positions, whatever the running ones may grow by.
            if sess.dev.is_some() {
                return Some(true);
            }
            let (mut free, mut tot) = (0usize, 0usize);
            unsafe { self.x.cuMemGetInfo_v2(&mut free, &mut tot) };
            if crate::cuda::usable_free(free, tot) < SESS_RESERVE + self.sess_bytes(m, 4096).min(1 << 30) {
                return Some(false);
            }
            let Some(ds) = self.upload_sess(m, sess, 1) else {
                return Some(false);
            };
            sess.dev = Some(DevBox(Box::new(ds)));
            sess.dev_off = false;
            return Some(true);
        }
        let target = self.grown_bytes(m, reach);
        // The requests stopped in the middle for want of room go first ([`Self::await_room`]):
        // what a finished request leaves is theirs before it is a new request's.
        let me = self as *const Engine as usize;
        // (With places taken in turns the new requests have a ticket in that line: the
        // waiters that came before it go first, and those that gave their place since
        // come after.)
        let turns = crate::inkling::place_rotate() > 0;
        let mine = if turns { newcomers(me) } else { None };
        let behind = waiters().iter().any(|w| w.engine == me && mine.is_none_or(|t| w.ticket < t));
        if let Some(d) = sess.dev.as_mut() {
            let ds = d.0.as_any().downcast_mut::<DevSess>().unwrap();
            let (free, owed) = self.promised_free(Some(ds.id));
            if behind || free.saturating_sub(owed) < target.saturating_sub(ds.held_bytes()) {
                if turns {
                    newcomer(me, false);
                }
                debug(&format!(
                    "no place for {reach} positions ({:.0} MB, {:.0} held): {:.0} MB free, {:.0} promised",
                    target as f64 / 1e6,
                    ds.held_bytes() as f64 / 1e6,
                    free as f64 / 1e6,
                    owed as f64 / 1e6
                ));
                // (It keeps its buffers while it waits: an idle session's, which make room
                // for another request like any other's.)
                ds.promise(0);
                sess.dev_room = 0;
                return Some(false);
            }
            ds.promise(target);
            sess.dev_room = target;
            if turns {
                newcomer(me, true);
            }
            return Some(true);
        }
        let (free, owed) = self.promised_free(None);
        if behind || free.saturating_sub(owed) < target {
            if turns {
                newcomer(me, false);
            }
            debug(&format!(
                "no place for {reach} positions ({:.0} MB): {:.0} MB free, {:.0} promised",
                target as f64 / 1e6,
                free as f64 / 1e6,
                owed as f64 / 1e6
            ));
            return Some(false);
        }
        let Some(ds) = self.upload_sess(m, sess, 1) else {
            return Some(false);
        };
        if turns {
            newcomer(me, true);
        }
        debug(&format!(
            "a place for {reach} positions: {:.0} MB promised, {:.0} held",
            target as f64 / 1e6,
            ds.held_bytes() as f64 / 1e6
        ));
        ds.promise(target);
        sess.dev_room = target;
        sess.dev = Some(DevBox(Box::new(ds)));
        sess.dev_off = false;
        Some(true)
    }
    fn settle(&self, sess: &mut Inkling2Session) {
        if let Some(d) = sess.dev.as_mut() {
            d.0.as_any().downcast_mut::<DevSess>().unwrap().promise(0);
        }
    }
    fn await_room(&self, m: &Inkling2Model, sess: &mut Inkling2Session, need: usize) -> bool {
        if !promises_on() || sess.dev_step == 0 {
            return true;
        }
        // (While the prompt is read: the whole of it, so that a request waits before its
        // prompt rather than in the middle of it.)
        let must = need.max(sess.dev_prompt);
        let need_bytes = self.grown_bytes(m, must);
        let me = self as *const Engine as usize;
        // Places taken in turns ([`crate::inkling::set_place_rotate`]): a reply that has had
        // its place for that many tokens, while a request waits for one, gives it up here,
        // between two passes: its session goes to the host, and it waits in the line for
        // its next turn. (The places were held for whole replies: with 32 requests and nine
        // places the tenth request's first token came when the first reply ended.)
        let turn = crate::inkling::place_rotate();
        let from = sess.dev_from.max(sess.dev_prompt);
        let yields = turn > 0
            && sess.dev.is_some()
            && need >= from + turn
            && !crate::batch::in_batch()
            && (newcomers(me).is_some() || waiters().iter().any(|w| w.engine == me));
        if !yields {
            // A session without buffers on the device has them made by its pass, with what it
            // was promised (`run_pass`); one that holds the positions, or was promised them,
            // goes on.
            let Some(d) = sess.dev.as_mut() else { return true };
            let ds = d.0.as_any().downcast_mut::<DevSess>().unwrap();
            if ds.holds(must) || held().iter().any(|e| e.id == ds.id && need_bytes <= e.target) {
                return true;
            }
            // (A batched step runs other requests' rows: each row asked on its own thread.)
            if crate::batch::in_batch() {
                return true;
            }
        }
        // What follows is the device's work and the places' accounts: in the model's turn, as
        // a place is taken ([`DevEngine::claim`]), so one request at a time.
        crate::batch::ensure_turn();
        if unsafe { self.x.cuCtxSetCurrent(self.ctx) } != 0 {
            return true;
        }
        let want_bytes = self.grown_bytes(m, must + sess.dev_step);
        let mut waiting: Option<Waiting> = None;
        // (It has waited since it last found no request running: see below.)
        let mut looked = false;
        let t0 = std::time::Instant::now();
        if yields {
            debug(&format!(
                "a reply gives its place to a waiting request after {} tokens",
                need - from
            ));
            self.to_host(m, sess);
            sess.dev_room = 0;
            crate::inkling::ROOM_WAITS[2].fetch_add(1, Ordering::Relaxed);
            waiting = Some(Waiting::new(me, false));
            // (The new requests wait outside the model: they ask again now.)
            m.wake_places();
        }
        // (The requests running with room promised, those waiting and those of them that
        // hold buffers, and whether new requests wait: a wait ends when any of it changes.)
        let state = || {
            let running = held().iter().filter(|e| e.engine == me && e.target > 0).count();
            let new = turn > 0 && newcomers(me).is_some();
            let ws = waiters();
            let mine = ws.iter().filter(|x| x.engine == me);
            (running, mine.clone().count(), mine.filter(|x| x.holds).count(), new)
        };
        let ok = loop {
            let (id, cur) = match sess.dev.as_mut() {
                Some(d) => {
                    let ds = d.0.as_any().downcast_mut::<DevSess>().unwrap();
                    (Some(ds.id), ds.held_bytes())
                }
                None => (None, 0),
            };
            // The requests that wait go on in the order they came: what is free is the oldest
            // one's first, so that a request with a long prompt is not passed for ever by
            // those that need less.
            // (The new requests waiting for a place stand in that line too, where places
            // are taken in turns.)
            let new = if turn > 0 { newcomers(me) } else { None };
            let (older, youngest_holder, others_hold) = match &waiting {
                Some(w) => {
                    let ws = waiters();
                    let mine = ws.iter().filter(|x| x.engine == me);
                    (
                        mine.clone().any(|x| x.ticket < w.0) || new.is_some_and(|t| t < w.0),
                        mine.clone().filter(|x| x.holds).map(|x| x.ticket).max() == Some(w.0),
                        mine.clone().any(|x| x.ticket != w.0 && x.holds),
                    )
                }
                None => (waiters().iter().any(|x| x.engine == me) || new.is_some(), false, false),
            };
            let (free, owed) = self.promised_free(id);
            let avail = free.saturating_sub(owed);
            // The room: all of the next step of the reply, or what this pass needs at least.
            let grant = [want_bytes, need_bytes]
                .into_iter()
                .find(|b| !older && avail >= b.saturating_sub(cur));
            if let Some(bytes) = grant {
                match sess.dev.as_mut() {
                    Some(d) => {
                        d.0.as_any().downcast_mut::<DevSess>().unwrap().promise(bytes);
                        sess.dev_room = bytes;
                        break true;
                    }
                    // (A session that left the device to let an older request go on, or
                    // for its turn to come again: on the device again now, so that what it
                    // is promised is counted.)
                    None => {
                        if let Some(ds) = self.upload_sess(m, sess, 1) {
                            ds.promise(bytes);
                            sess.dev_room = bytes;
                            sess.dev = Some(DevBox(Box::new(ds)));
                            sess.dev_off = false;
                            sess.dev_from = need;
                            break true;
                        }
                    }
                }
            }
            // No room: the idle sessions' buffers first.
            if !older && m.make_room() {
                continue;
            }
            // Then it waits, holding what it has and promised nothing meanwhile.
            if let Some(d) = sess.dev.as_mut() {
                d.0.as_any().downcast_mut::<DevSess>().unwrap().promise(0);
            }
            sess.dev_room = 0;
            // The buffers of the requests that wait are room the older of them wait for: the
            // youngest waiter that holds some moves its session to the host while an older one
            // waits, and comes back when its turn comes. So the oldest requests run to their
            // end with the card's room and the youngest wait, rather than all of them holding
            // a part of it and few running (16 replies of 4096 tokens: two ran while seven
            // waited with 0.8 GB each). When no request runs any more and no waiter holds
            // anything, nothing frees room by itself, and the oldest goes on as it is: its
            // pass then finds what the device has, or runs on the CPU as before, and the
            // request asks no more.
            let now = state();
            let running = now.0;
            // (What it may do after a wait: see above.)
            let leaves = older && youngest_holder;
            let goes_on = !older && !others_hold;
            if waiting.is_some() && looked && leaves {
                debug("a waiting request's session leaves the device for an older one");
                self.to_host(m, sess);
                crate::inkling::ROOM_WAITS[1].fetch_add(1, Ordering::Relaxed);
                if let Some(w) = &waiting {
                    w.set_holds(false);
                }
                looked = false;
                continue;
            }
            if running == 0 && waiting.is_some() && looked {
                if goes_on {
                    debug("nothing to wait for: the request goes on without the room");
                    sess.dev_step = 0;
                    break true;
                }
            } else if running == 0 && waiting.is_none() && !older {
                // (Alone on the device: nothing to wait for.)
                sess.dev_step = 0;
                break true;
            }
            if crate::batch::cancelled() {
                break false;
            }
            if waiting.is_none() {
                debug(&format!(
                    "a request waits for room: {must} positions ({:.0} MB, {:.0} held), {:.0} MB free, {:.0} promised",
                    need_bytes as f64 / 1e6,
                    cur as f64 / 1e6,
                    free as f64 / 1e6,
                    owed as f64 / 1e6
                ));
                crate::inkling::ROOM_WAITS[0].fetch_add(1, Ordering::Relaxed);
                waiting = Some(Waiting::new(me, id.is_some()));
                continue;
            }
            // The wait, without the model's turn and as a request that is not running, until
            // something changed: a request ended or was given room, a waiter came, went or
            // left the device, the device has the room (another process freed it).
            let short = need_bytes.saturating_sub(cur);
            let cancelled = crate::batch::parked(|| {
                loop {
                    {
                        let ws = waiters();
                        let _ = ROOM_CV.wait_timeout(ws, std::time::Duration::from_millis(50));
                    }
                    if crate::batch::cancelled() {
                        return true;
                    }
                    let then = state();
                    if then != now || leaves || (then.0 == 0 && goes_on) {
                        return false;
                    }
                    let (free, owed) = self.promised_free(id);
                    if !older && free.saturating_sub(owed) >= short {
                        return false;
                    }
                }
            });
            if cancelled {
                break false;
            }
            looked = true;
            if unsafe { self.x.cuCtxSetCurrent(self.ctx) } != 0 {
                break true;
            }
        };
        if waiting.is_some() {
            debug(&format!("the request waited {:.2} s for room", t0.elapsed().as_secs_f64()));
        }
        ok
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ggml::{GgufMatrix, random_blocks};
    use crate::quant::PageVec;

    fn backend() -> Option<&'static CudaBackend> {
        static B: std::sync::OnceLock<Option<CudaBackend>> = std::sync::OnceLock::new();
        B.get_or_init(|| {
            CudaBackend::new(0)
                .map_err(|e| eprintln!("inkling cuda tests: no CUDA backend ({e:#})"))
                .ok()
        })
        .as_ref()
    }

    /// A test engine on the split GEMMs whatever the process-wide setting: the tests' tolerances
    /// are the split's, and another test of the process may leave `gpu::set_exact(false)` behind
    /// (until December 26 the Qwen-Image tiny pipeline's restore did: these GEMMs then took f16
    /// operands, -14.485 against -14.483 at a magnitude of 241, and the routed experts' sums 0.1 to 0.2% off).
    fn split(mut e: Engine) -> Engine {
        e.gemm_split = Some(true);
        e
    }

    fn rnd(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn rnds(n: usize, seed: &mut u64, scale: f32) -> Vec<f32> {
        (0..n).map(|_| rnd(seed) * scale).collect()
    }

    fn zeros(e: &Engine, n: usize) -> u64 {
        let p = e.alloc(n * 4).unwrap();
        unsafe { e.x.cuMemsetD8Async(p, 0, (n * 4).max(256), e.stream) };
        p
    }
    fn down(e: &Engine, p: u64, n: usize) -> Vec<f32> {
        let mut v = vec![0f32; n];
        unsafe {
            assert_eq!(e.x.cuStreamSynchronize(e.stream), 0, "a kernel failed");
            e.cu.cuMemcpyDtoH_v2(v.as_mut_ptr() as *mut c_void, p, n * 4);
        }
        v
    }
    fn down_bytes(e: &Engine, p: u64, n: usize) -> Vec<u8> {
        let mut v = vec![0u8; n];
        unsafe {
            assert_eq!(e.x.cuStreamSynchronize(e.stream), 0, "a kernel failed");
            e.cu.cuMemcpyDtoH_v2(v.as_mut_ptr() as *mut c_void, p, n);
        }
        v
    }
    fn set_info(e: &Engine, p: u64, pos: usize) {
        let info = [pos as i32, 0, 0, 0];
        unsafe {
            e.x.cuStreamSynchronize(e.stream);
            e.htod(p, info.as_ptr() as *const c_void, 16);
        }
    }

    fn gguf(kind: GgmlType, n_out: usize, n_in: usize, seed: &mut u64) -> Lin<'static> {
        let raw = random_blocks(kind, n_out * n_in / kind.block_size(), seed);
        let mut pv = PageVec::<u8>::zeroed(raw.len());
        pv.copy_from_slice(&raw);
        Lin::gguf(GgufMatrix::new(kind, pv.into(), n_out, n_in).unwrap())
    }

    /// The matrix as float32 rows, as the CPU reads it.
    fn dense(l: &Lin, n_out: usize, n_in: usize) -> Vec<f32> {
        let mut d = vec![0f32; n_out * n_in];
        match &l.w {
            Weight::Gguf(m) => m.dequantize_rows(0, n_out, &mut d),
            Weight::Q8(m) => crate::quant::dequantize_rows(m, 0, n_out, &mut d),
            Weight::Q4(m) => crate::quant::dequantize_rows_q4(m, 0, n_out, &mut d),
            Weight::Bf16(b, _) => {
                for (o, &v) in d.iter_mut().zip(b.iter()) {
                    *o = half::bf16::from_bits(v).to_f32();
                }
            }
        }
        d
    }

    /// Every weight kind through the matvec (1 and 3 rows) and the GEMM (70 rows, partial tiles),
    /// against the product of the CPU's dequantized rows in f64; the matvecs with a lane per 4
    /// values and with a lane per block (`LANE_BLOCKS`: rows of 16, 72 and 36 or 40 blocks, so
    /// one, four and eight or four row groups a warp).
    /// Adapters attached to a loaded model as the server attaches a profile's
    /// (`lora::attach_switched`, on the tiny looped checkpoint in the engine's shapes): switched
    /// off the device gives the base model's bits, switched on the CPU path's logits with the
    /// same adapter (prefill, a pass of a few tokens and one-token steps), each token of a pass
    /// of a few the bits of its one-token pass; two adapters side by side, one retired; an
    /// adapter on the routed experts sends its own passes to the CPU and no others.
    #[test]
    fn lora_side_paths_match_the_cpu_and_switch_per_pass() {
        use crate::lora::attach_switched;
        use crate::safetensors::ModelFiles;
        let Some(be) = backend() else { return };
        let dir = crate::testdir::path("ink-cuda-lora");
        let _ = std::fs::remove_dir_all(&dir);
        let (model, a1, a2, a3) = (dir.join("model"), dir.join("a1"), dir.join("a2"), dir.join("a3"));
        super::super::tiny::write_tiny_metal(&model, 4).unwrap();
        let mut dense = vec![
            "attn.wq_du".to_string(),
            "attn.wk_dv".into(),
            "attn.wv_dv".into(),
            "attn.wr_du".into(),
            "attn.gate_attn".into(),
            "attn.attn_sink_proj".into(),
            "attn.wo_ud".into(),
            "attn.k_sconv.weight_proj".into(),
            "attn.v_sconv.weight_proj".into(),
            "lm_head".into(),
        ];
        for kind in ["attn", "k", "v", "mlp"] {
            for w in ["down_weight", "forget_weight", "gain_weight"] {
                dense.push(format!("controllers.{kind}.{w}"));
            }
        }
        let dense: Vec<&str> = dense.iter().map(|s| s.as_str()).collect();
        super::super::tiny::write_adapter_metal(&a1, 21, 0.25, &dense).unwrap();
        super::super::tiny::write_adapter_metal(&a2, 22, 0.25, &["attn.wo_ud"]).unwrap();
        super::super::tiny::write_adapter_metal(&a3, 23, 0.25, &["attn.wo_ud", "mlp.experts"]).unwrap();
        let files = ModelFiles::open(&model, true).unwrap();
        let load = |device: bool| {
            let cfg = super::super::Inkling2Config::load(&model).unwrap();
            let m = Inkling2Model::load(cfg, &files, crate::model::Quant::Bf16).unwrap();
            let dev = device.then(|| Box::new(Engine::new_on(be, &m).expect("no engine for the tiny model")) as Box<dyn DevEngine>);
            m.device.set(dev);
            m
        };
        let (mut mc, mut md) = (load(false), load(true));
        let toks: Vec<u32> = (0..70u32).map(|i| (i * 29 + 3) % 250).collect();
        // Every position's logits: a prefill pass (the GEMMs), a pass of 7 (the decode kernels),
        // then one-token steps; and whether the session ended on the device.
        let run = |m: &Inkling2Model| -> (Vec<f32>, bool) {
            let mut s = m.new_session();
            let mut out = Vec::new();
            for c in [&toks[..40], &toks[40..47]].into_iter().chain(toks[47..].chunks(1)) {
                let hs = m.forward_hidden(&mut s, c);
                out.extend(m.logits(&hs, c.len()));
            }
            (out, s.dev.is_some())
        };
        let diff = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        let bits = |v: &[f32]| -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() };
        let (base_c, _) = run(&mc);
        let (base_d, on_dev) = run(&md);
        assert!(on_dev, "the base model did not run on the device");
        let d0 = diff(&base_c, &base_d);
        let tol = (4.0 * d0).max(2e-3);
        eprintln!("[base model, device against CPU: max logit diff {d0:.3e}]");
        assert!(d0 < 2e-2, "base model: {d0}");
        let attach = |mc: &mut Inkling2Model, md: &mut Inkling2Model, p: &std::path::Path| {
            (
                attach_switched(mc, p, &model, 1.0).unwrap(),
                attach_switched(md, p, &model, 1.0).unwrap(),
            )
        };
        let (s1c, s1d) = attach(&mut mc, &mut md, &a1);
        let (s2c, s2d) = attach(&mut mc, &mut md, &a2);
        // Attached and off: the base model's bits, on the device.
        let (off, on_dev) = run(&md);
        assert!(on_dev);
        assert!(bits(&off) == bits(&base_d), "an adapter switched off changes the device's logits");
        let mut seen: Vec<Vec<f32>> = vec![base_d.clone()];
        let mut check = |name: &str, mc: &Inkling2Model, md: &Inkling2Model| {
            let (c, _) = run(mc);
            let (d, on_dev) = run(md);
            assert!(on_dev, "{name}: not on the device");
            let (e, moved) = (diff(&c, &d), diff(&d, &base_d));
            eprintln!("[{name}: device against CPU {e:.3e}; the adapter moves the logits by {moved:.3e}]");
            assert!(e < tol, "{name}: device against CPU {e} (base {d0})");
            assert!(moved > 20.0 * tol, "{name}: the adapter moves the logits by {moved} only");
            assert!(
                seen.iter().all(|s| diff(s, &d) > 20.0 * tol),
                "{name}: the logits of another set of adapters"
            );
            seen.push(d);
        };
        for (name, on1, on2) in [("every dense module", true, false), ("wo_ud", false, true), ("both", true, true)] {
            s1c.set(on1);
            s1d.set(on1);
            s2c.set(on2);
            s2d.set(on2);
            check(name, &mc, &md);
        }
        // A token of a pass of several is its one-token pass, with the updates on.
        {
            let mut s = md.new_session();
            md.forward_hidden(&mut s, &toks[..40]);
            let mut t = s.clone();
            let hs = md.forward_hidden(&mut s, &toks[40..53]);
            let many = md.logits(&hs, 13);
            let mut single = Vec::new();
            for &tk in &toks[40..53] {
                let hs = md.forward_hidden(&mut t, &[tk]);
                single.extend(md.logits(&hs, 1));
            }
            assert!(
                bits(&many) == bits(&single),
                "a pass of 13 differs from 13 one-token passes with adapters on"
            );
        }
        // Off again: the base bits; then the first adapter retired, the second on: the model
        // that only has the second.
        s1d.set(false);
        s2d.set(false);
        assert!(bits(&run(&md).0) == bits(&base_d), "switched off after being on");
        s2c.set(true);
        s2d.set(true);
        let (only2, _) = run(&md);
        s1c.retire();
        s1d.retire();
        mc.reset_device();
        md.reset_device();
        let (after, on_dev) = run(&md);
        assert!(on_dev);
        assert!(bits(&after) == bits(&only2), "retiring another adapter changes the logits");
        // An adapter on the routed experts: its passes are the CPU's, the others stay.
        let (s3c, s3d) = attach(&mut mc, &mut md, &a3);
        let (still, on_dev) = run(&md);
        assert!(on_dev, "an adapter on the experts, switched off, takes the model off the device");
        assert!(bits(&still) == bits(&only2));
        s2c.set(false);
        s2d.set(false);
        s3c.set(true);
        s3d.set(true);
        let (c, _) = run(&mc);
        let (d, on_dev) = run(&md);
        assert!(!on_dev, "expert updates have no kernel: the pass should have been the CPU's");
        let e = diff(&c, &d);
        assert!(e < tol, "expert adapter on the CPU path: {e}");
        assert!(diff(&d, &base_d) > 20.0 * tol);
        assert!(
            crate::gpu::warnings().iter().any(|w| w.contains("the routed experts")),
            "no warning recorded"
        );
        s3c.set(false);
        s3d.set(false);
        let (back, on_dev) = run(&md);
        assert!(on_dev);
        assert!(bits(&back) == bits(&base_d), "the base model after an expert adapter's request");
        drop((mc, md));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn matvecs_and_gemms_match_definition() {
        let Some(be) = backend() else { return };
        for (lanes, n_in) in [(0usize, 512usize), (2, 512), (2, 2304), (4, 1152)] {
            matvecs_and_gemms(be, lanes, n_in);
        }
    }

    fn matvecs_and_gemms(be: &CudaBackend, lanes: usize, n_in: usize) {
        let e = split(Engine::bare_with(be, &KINDS, lanes).unwrap());
        let n_out = 70usize;
        let mut seed = 7u64;
        let mut mats: Vec<(String, Lin<'static>, usize)> = Vec::new();
        for &k in &KINDS {
            // (Whole blocks: the formats with blocks of 256 take 1280 values for 1152.)
            let n_in = GgmlType::from_id(k).map_or(n_in, |g| n_in.next_multiple_of(g.block_size()));
            mats.push((format!("kind {k}, lanes {lanes}"), random_lin(k, n_out, n_in, &mut seed), n_in));
        }
        let n_k = n_in.next_multiple_of(256);
        let mut scaled = gguf(GgmlType::Q4_K, n_out, n_k, &mut seed);
        if let Weight::Gguf(m) = &mut scaled.w {
            m.set_factor(0.37).unwrap();
        }
        mats.push((format!("Q4_K with a factor, lanes {lanes}"), scaled, n_k));
        let kf = e.kfuncs.clone();
        for (name, lin, n_in) in &mats {
            let n_in = *n_in;
            let dw = e.up_lins(&[lin], n_out, n_in, &kf).unwrap();
            let w = dense(lin, n_out, n_in);
            // (The GEMMs do not depend on the lanes: once.)
            for t in if lanes == 0 { vec![1usize, 3, 70] } else { vec![1, 3] } {
                let x = rnds(t * n_in, &mut seed, 1.0);
                let y0 = rnds(t * n_out, &mut seed, 1.0);
                let (px, py) = (e.upf(&x).unwrap(), e.upf(&y0).unwrap());
                let add = t == 3;
                e.lin(&dw, px, py, t, n_in, n_out, add);
                let y = down(&e, py, t * n_out);
                // Of the summed magnitudes: the matvec sums in f32, the GEMM in split halves
                // (measured: ~3e-8 and ~7e-8).
                let tol = if t <= MV_T { 2e-7 } else { 4e-7 };
                for tok in 0..t {
                    for r in 0..n_out {
                        let (mut s, mut mag) = (0f64, 0f64);
                        for k in 0..n_in {
                            let p = w[r * n_in + k] as f64 * x[tok * n_in + k] as f64;
                            s += p;
                            mag += p.abs();
                        }
                        if add {
                            s += y0[tok * n_out + r] as f64;
                        }
                        let got = y[tok * n_out + r] as f64;
                        assert!(
                            (got - s).abs() <= tol * mag + 1e-9,
                            "{name}, {n_in} values, {t} rows, row {r} token {tok}: {got} against {s} (magnitude {mag})"
                        );
                    }
                }
            }
        }
    }

    /// A pass of several tokens on the decode kernels computes each token as a pass of its own,
    /// bit for bit (what keeps a batched row its session's one-token step, and a speculative
    /// verification exact): the matvecs that read a matrix once for a window of 8 tokens
    /// (`mvt_K`, `mvmt_K`) and the routed experts grouped by expert (`moe_gut_K`, `moe_dnt_K`,
    /// `moe_dsum`), in every weight kind, with a lane per 4 values and per block. 11 tokens (two
    /// windows); for the experts 12 experts and 4 a token, so that most are chosen by several
    /// tokens at different slots, and two tokens with the same input.
    #[test]
    fn several_tokens_are_one_token_passes_bit_for_bit() {
        let Some(be) = backend() else { return };
        let bits = |v: &[f32]| -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() };
        let t = 11usize;
        for (lanes, n_in, h, mi) in [(0usize, 512usize, 256usize, 256usize), (2, 2304, 256, 1280), (4, 1152, 1280, 256)] {
            let mut e = split(Engine::bare_with(be, &KINDS, lanes).unwrap());
            let kf = e.kfuncs.clone();
            let mut seed = 5u64;
            // The matvecs.
            for &k in &KINDS {
                let n_in = GgmlType::from_id(k).map_or(n_in, |g| n_in.next_multiple_of(g.block_size()));
                let (n0, n1) = (70usize, 37usize);
                let (l0, l1) = (random_lin(k, n0, n_in, &mut seed), random_lin(k, n1, n_in, &mut seed));
                let (d0, d1) = (e.up_lins(&[&l0], n0, n_in, &kf).unwrap(), e.up_lins(&[&l1], n1, n_in, &kf).unwrap());
                let x = rnds(t * n_in, &mut seed, 1.0);
                let y0 = rnds(t * n0, &mut seed, 1.0);
                let px = e.upf(&x).unwrap();
                let at = |p: u64, tok: usize, stride: usize| p + (tok * stride * 4) as u64;
                for add in [false, true] {
                    let (pa, pb) = (e.upf(&y0).unwrap(), e.upf(&y0).unwrap());
                    e.lin(&d0, px, pa, t, n_in, n0, add);
                    for tok in 0..t {
                        e.lin(&d0, at(px, tok, n_in), at(pb, tok, n0), 1, n_in, n0, add);
                    }
                    assert!(
                        bits(&down(&e, pa, t * n0)) == bits(&down(&e, pb, t * n0)),
                        "kind {k}, lanes {lanes}, add {add}: a matvec over {t} tokens differs from one token at a time"
                    );
                }
                let (pa0, pa1, pb0, pb1) = (zeros(&e, t * n0), zeros(&e, t * n1), zeros(&e, t * n0), zeros(&e, t * n1));
                e.lin_many(&[(&d0, pa0, n0), (&d1, pa1, n1)], px, n_in, t);
                for tok in 0..t {
                    e.lin_many(
                        &[(&d0, at(pb0, tok, n0), n0), (&d1, at(pb1, tok, n1), n1)],
                        at(px, tok, n_in),
                        n_in,
                        1,
                    );
                }
                assert!(
                    bits(&down(&e, pa0, t * n0)) == bits(&down(&e, pb0, t * n0))
                        && bits(&down(&e, pa1, t * n1)) == bits(&down(&e, pb1, t * n1)),
                    "kind {k}, lanes {lanes}: matvecs of one launch over {t} tokens differ from one token at a time"
                );
            }
            // The routed experts.
            let (ne, k) = (12usize, 4usize);
            (e.h, e.mi, e.ne, e.k_top, e.route_scale, e.beta, e.lbeta) = (h, mi, ne, k, 2.5, 0.8, 1.5);
            let mut ar = Engine::empty_arena();
            let tk = t * k;
            ar.logits = zeros(&e, t * ne);
            ar.ids = zeros(&e, tk);
            ar.wts = zeros(&e, tk);
            ar.mid = zeros(&e, tk * mi);
            ar.dmoe = zeros(&e, tk * h);
            let router = rnds(ne * h, &mut seed, 0.2);
            let bias = rnds(ne, &mut seed, 0.05);
            let r_dw = e.up_f32(&router, ne, h, &kf).unwrap();
            let b_dev = e.upf(&bias).unwrap();
            let mut x = rnds(t * h, &mut seed, 1.0);
            x.copy_within(0..h, 3 * h);
            let px = e.upf(&x).unwrap();
            for &kind in &KINDS {
                let gus: Vec<Lin> = (0..ne).map(|_| random_lin(kind, 2 * mi, h, &mut seed)).collect();
                let mut dns: Vec<Lin> = (0..ne).map(|_| random_lin(kind, h, mi, &mut seed)).collect();
                // (A factor per expert where the format takes one.)
                for (i, l) in dns.iter_mut().enumerate() {
                    if let Weight::Gguf(m) = &mut l.w {
                        let _ = m.set_factor(0.5 + 0.1 * i as f32);
                    }
                }
                let gu_dw = e.up_lins(&gus.iter().collect::<Vec<_>>(), 2 * mi, h, &kf).unwrap();
                let dn_dw = e.up_lins(&dns.iter().collect::<Vec<_>>(), h, mi, &kf).unwrap();
                for inter in [false, true] {
                    let (pa, pb) = (zeros(&e, t * h), zeros(&e, t * h));
                    e.experts(&ar, &r_dw, b_dev, &gu_dw, &dn_dw, inter, px, pa, t);
                    let ids = down_bytes(&e, ar.ids, tk * 4);
                    for tok in 0..t {
                        let o = (tok * h * 4) as u64;
                        e.experts(&ar, &r_dw, b_dev, &gu_dw, &dn_dw, inter, px + o, pb + o, 1);
                    }
                    assert!(
                        bits(&down(&e, pa, t * h)) == bits(&down(&e, pb, t * h)),
                        "kind {kind}, lanes {lanes}, interleaved {inter}: the experts of {t} tokens differ from one token at a time"
                    );
                    // (The case the groups are for: experts chosen by several tokens.)
                    let mut chosen: Vec<i32> = ids.as_chunks::<4>().0.iter().map(|b| i32::from_le_bytes(*b)).collect();
                    chosen.sort_unstable();
                    chosen.dedup();
                    assert!(chosen.len() < tk, "no expert shared by two tokens");
                }
            }
        }
    }

    /// An MXFP8 matrix whose E8M0 exponent bytes are kept as stored (as every loader keeps them
    /// since December 26, CUDA included) goes to the device as the f32 expansion the loaders
    /// made before: the same kind, bytes and scale bits as the expanded matrix.
    #[test]
    fn e8m0_bytes_upload_as_their_f32_expansion() {
        let (n_out, n_in) = (8usize, 64usize);
        let q: Vec<u8> = (0..n_out * n_in).map(|i| (i * 37 % 251) as u8 & 0x7e).collect();
        let e8: Vec<u8> = (0..n_out * n_in / 32).map(|i| [0u8, 1, 120, 127, 133, 254, 255][i % 7]).collect();
        let pv = |v: &[u8]| {
            let mut p = PageVec::<u8>::zeroed(v.len());
            p.copy_from_slice(v);
            p
        };
        let mut f = PageVec::<f32>::zeroed(e8.len());
        for (d, &b) in f.iter_mut().zip(&e8) {
            *d = if b == 255 { f32::NAN } else { (2f32).powi(b as i32 - 127) };
        }
        let a = Lin::gguf(GgufMatrix::fp8(pv(&q).into(), f.into(), n_out, n_in, (1, 32)).unwrap());
        let b = Lin::gguf(GgufMatrix::fp8_e8m0(pv(&q).into(), pv(&e8).into(), n_out, n_in, (1, 32)).unwrap());
        let (ha, hb) = (host_w(&a, n_in).unwrap(), host_w(&b, n_in).unwrap());
        assert_eq!((ha.kind, ha.rb, ha.data), (hb.kind, hb.rb, hb.data));
        let ((sa, ra, ca), (sb, rb, cb)) = (ha.scales.unwrap(), hb.scales.unwrap());
        assert_eq!((ra, ca), (rb, cb));
        assert_eq!(
            sa.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            sb.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
    }

    /// A random matrix of weight kind `k` (the kinds of [`KINDS`]).
    fn random_lin(k: u32, n_out: usize, n_in: usize, seed: &mut u64) -> Lin<'static> {
        match k {
            K_OQ8 => Lin::q8(crate::quant::quantize_f32(&rnds(n_out * n_in, seed, 0.5), n_out, n_in)),
            K_OQ4 => Lin::q4(crate::quant::quantize_q4_f32(&rnds(n_out * n_in, seed, 0.5), n_out, n_in)),
            K_F8 => {
                let mut q = PageVec::<u8>::zeroed(n_out * n_in);
                for b in q.iter_mut() {
                    let v = (rnd(seed) * 128.0 + 128.0) as u8;
                    *b = if v & 0x7f == 0x7f { 0 } else { v };
                }
                let mut s = PageVec::<f32>::zeroed(n_out * n_in / 32);
                for v in s.iter_mut() {
                    *v = (2f32).powi(-((rnd(seed).abs() * 8.0) as i32) - 4);
                }
                Lin::gguf(GgufMatrix::fp8(q.into(), s.into(), n_out, n_in, (1, 32)).unwrap())
            }
            k => gguf(GgmlType::from_id(k).unwrap(), n_out, n_in, seed),
        }
    }

    /// The decode kernels on Inkling-2 Mini's shapes with random weights, timed with CUDA events
    /// and printed (no assertion): `INK_BENCH_KINDS=8,12,40` picks the weight kinds,
    /// `INK_BENCH_T=1,4` the tokens per pass.
    /// `cargo test --release --lib inkling::cuda::tests::bench_decode_kernels -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn bench_decode_kernels() {
        let Some(be) = backend() else { return };
        let list = |name: &str, default: &str| -> Vec<u32> {
            std::env::var(name)
                .unwrap_or_else(|_| default.to_string())
                .split(',')
                .filter_map(|s| s.trim().parse().ok())
                .collect()
        };
        let (h, mi, ne, k, vocab) = (2304usize, 1152usize, 32usize, 8usize, 201_024usize);
        let tmax = 16usize;
        let reps = 24usize;
        for kind in list("INK_BENCH_KINDS", "8,12,6,18,40,202,30") {
            // (Down rows of 1152 values: the formats with blocks of 256 keep Q5_0 there, as
            // AtomicChat's files do.)
            let dn_kind = if GgmlType::from_id(kind).is_some_and(|g| !mi.is_multiple_of(g.block_size())) {
                6
            } else {
                kind
            };
            let mut ks = vec![0, kind, dn_kind];
            ks.sort_unstable();
            ks.dedup();
            let mut e = split(Engine::bare(be, &ks).unwrap());
            (e.h, e.mi, e.ne, e.k_top, e.route_scale, e.beta, e.lbeta) = (h, mi, ne, k, 8.0, 4.0, 25.0);
            let mut seed = 21u64;
            let tk = tmax * k;
            let mut ar = Engine::empty_arena();
            ar.logits = zeros(&e, tmax * ne);
            ar.ids = zeros(&e, tk);
            ar.wts = zeros(&e, tk);
            ar.mid = zeros(&e, tk * mi);
            let kf = e.kfuncs.clone();
            let r_dw = e.up_f32(&rnds(ne * h, &mut seed, 0.2), ne, h, &kf).unwrap();
            let b_dev = e.upf(&rnds(ne, &mut seed, 0.05)).unwrap();
            // One expert's bytes for all of them (each its own device memory).
            let gu = random_lin(kind, 2 * mi, h, &mut seed);
            let dn = random_lin(dn_kind, h, mi, &mut seed);
            let gu_dw = e.up_lins(&vec![&gu; ne], 2 * mi, h, &kf).unwrap();
            let dn_dw = e.up_lins(&vec![&dn; ne], h, mi, &kf).unwrap();
            let bytes = |l: &Lin, n_in: usize| -> f64 {
                let hw = host_w(l, n_in).unwrap();
                (hw.data.len() + hw.scales.as_ref().map_or(0, |s| s.0.len() * 4)) as f64
            };
            let (gu_b, dn_b) = (bytes(&gu, h), bytes(&dn, mi));
            // A layer's projections (q, gate: 3072; k, v: 1024; r: 384; sink: 24) and o, 16 copies
            // of each on the device (a pass reads every layer's once), and the head.
            let shapes = [3072usize, 384, 3072, 24, 1024, 1024];
            let lins: Vec<Lin> = shapes.iter().map(|&n| random_lin(kind, n, h, &mut seed)).collect();
            let dws: Vec<Vec<Dw>> = (0..16)
                .map(|_| {
                    lins.iter()
                        .zip(&shapes)
                        .map(|(l, &n)| e.up_lins(&[l], n, h, &kf).unwrap())
                        .collect()
                })
                .collect();
            let outs: Vec<u64> = shapes.iter().map(|&n| zeros(&e, tmax * n)).collect();
            let proj_b: f64 = lins.iter().map(|l| bytes(l, h)).sum();
            let o = random_lin(kind, h, 3072, &mut seed);
            let o_dws: Vec<Dw> = (0..16).map(|_| e.up_lins(&[&o], h, 3072, &kf).unwrap()).collect();
            let o_b = bytes(&o, 3072);
            let head = random_lin(kind, vocab, h, &mut seed);
            let head_dw = e.up_lins(&[&head], vocab, h, &kf).unwrap();
            let head_b = bytes(&head, h);
            let (py, pw, plog) = (zeros(&e, tmax * h), zeros(&e, tmax * 3072), zeros(&e, tmax * vocab));
            let xs: Vec<u64> = (0..8).map(|_| e.upf(&rnds(tmax * h, &mut seed, 1.0)).unwrap()).collect();
            unsafe { e.x.cuMemcpyDtoDAsync_v2(pw, xs[0], tmax * h * 4, e.stream) };
            e.prof = Some(Mutex::new(HashMap::new()));
            println!("kind {kind}: {:.2} bits a weight (experts)", gu_b * 8.0 / (2 * mi * h) as f64);
            for t in list("INK_BENCH_T", "1,4") {
                let t = (t as usize).clamp(1, tmax);
                let phase = |name: &str, bytes: f64, run: &dyn Fn(usize)| {
                    for i in 0..reps + 2 {
                        if i == 2 {
                            unsafe { e.x.cuStreamSynchronize(e.stream) };
                            e.prof_collect();
                            e.prof.as_ref().unwrap().lock().unwrap().clear();
                        }
                        run(i);
                    }
                    unsafe { e.x.cuStreamSynchronize(e.stream) };
                    e.prof_collect();
                    let mut p = e.prof.as_ref().unwrap().lock().unwrap();
                    let mut rows: Vec<(String, f64)> = p.iter().map(|(f, v)| (e.name_of(*f), v.1 / reps as f64)).collect();
                    rows.sort_by(|a, b| a.0.cmp(&b.0));
                    let tot: f64 = rows.iter().map(|r| r.1).sum();
                    let parts: Vec<String> = rows.iter().map(|r| format!("{} {:.0}", r.0, r.1 * 1e6)).collect();
                    println!(
                        "  t={t} {name}: {:.0} us ({:.0} GB/s over {:.1} MB) [{}]",
                        tot * 1e6,
                        bytes / tot / 1e9,
                        bytes / 1e6,
                        parts.join(", ")
                    );
                    p.clear();
                };
                // (Up to t * k distinct experts: an upper bound of the bytes read for t > 1.)
                phase("experts", (t * k) as f64 * (gu_b + dn_b), &|i| {
                    e.experts(&ar, &r_dw, b_dev, &gu_dw, &dn_dw, false, xs[i % 8], py, t)
                });
                phase("projections", proj_b, &|i| {
                    let jobs: Vec<(&Dw, u64, usize)> = dws[i % 16].iter().zip(&outs).zip(&shapes).map(|((d, &o), &n)| (d, o, n)).collect();
                    e.lin_many(&jobs, xs[i % 8], h, t)
                });
                phase("o", o_b, &|i| e.lin(&o_dws[i % 16], pw, py, t, 3072, h, false));
                phase("head", head_b, &|i| e.lin(&head_dw, xs[i % 8], plog, t, h, vocab, false));
            }
        }
    }

    fn situ(g: f64, u: f64, beta: f64, lbeta: f64) -> f64 {
        beta * (g / beta).tanh() / (1.0 + (-g).exp()) * lbeta * (u / lbeta).tanh()
    }

    /// The GB10 grouped GEMM must match the split reference, also for
    /// partially filled expert tiles and output groups. Exercise both
    /// orders of the gate/up rows and the weighted down projection.
    #[test]
    fn gb10_grouped_prompts_match_split() {
        let Some(be) = backend() else { return };
        if !be.is_gb10() {
            return;
        }
        let mut e = split(Engine::bare(be, &[6, 8, 12, 16, 17, 18, 20, 22, 40]).unwrap());
        let mut seed = 997;
        let n = 512;
        let lengths = [1, 15, 16, 17, 31, 32, 33, 63, 64];
        let rows: usize = lengths.iter().sum();
        let mut tiles = Vec::new();
        let mut pos = 0;
        for (i, &len) in lengths.iter().enumerate() {
            tiles.extend([(i % 2) as u32, pos, len as u32]);
            pos += len as u32;
        }
        let indices = |v: &[u32]| e.up_bytes(&v.iter().flat_map(|w| w.to_ne_bytes()).collect::<Vec<_>>()).unwrap();
        let ntiles = indices(&[lengths.len() as u32]);
        let tiles = indices(&tiles);
        let gidx = indices(&(0..rows as u32).rev().collect::<Vec<_>>());
        let wrow = e.upf(&rnds(rows, &mut seed, 0.3)).unwrap();
        let x = e.upf(&rnds(rows * n, &mut seed, 1.0)).unwrap();
        let pairs = rows * n / 2;
        e.xsplit = (zeros(&e, pairs), zeros(&e, pairs), pairs);
        let (xh, xl) = e.split(x, n, rows, n);
        assert_ne!(xh, 0);
        use GgmlType::{IQ2_S, IQ2_XS, IQ2_XXS, IQ3_XXS, IQ4_NL, NVFP4, Q4_K, Q5_0, Q8_0};
        for kind in [Q5_0, Q8_0, Q4_K, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ4_NL, IQ2_S, NVFP4] {
            let mi = 41;
            let ws = [(); 2].map(|_| gguf(kind, 2 * mi, n, &mut seed));
            let dw = e.up_lins(&[&ws[0], &ws[1]], 2 * mi, n, &e.kfuncs).unwrap();
            assert!(!dw.gemmi_group.is_null());
            assert_eq!(dw.expert_gemm(false, (xh, xl)), dw.gemm);
            assert_eq!(dw.expert_gemm(true, (0, 0)), dw.gemmi);
            assert_eq!(dw.expert_gemm(true, (xh, xl)), dw.gemmi_group);
            for (mode, inter) in [(2, 0), (2, 1), (3, 0)] {
                let ys = if mode == 2 { mi + 1 } else { 2 * mi + 1 };
                let run = |f| {
                    let p = GemmP {
                        x,
                        y: zeros(&e, rows * ys),
                        gidx: if mode == 2 { gidx } else { 0 },
                        tiles,
                        ntiles,
                        wrow,
                        xh,
                        xl,
                        n_in: n as u32,
                        n_out: (2 * mi) as u32,
                        rows: rows as u32,
                        xs: n as u32,
                        ys: ys as u32,
                        mode,
                        mi: mi as u32,
                        inter,
                        beta: 2.75,
                        lbeta: 1.5,
                        ..Default::default()
                    };
                    e.go(f, (2, lengths.len() as u32 + 1, 1), 128, &mut args![dw.a, p]);
                    down_bytes(&e, p.y, rows * ys * 4)
                };
                assert!(run(dw.gemmi_group) == run(dw.gemmi), "{kind:?} mode {mode} inter {inter}");
            }
        }
    }

    /// The router, the top k and the experts, on the decode path (2 tokens) and the prefill path
    /// (segments, grouped GEMMs; 50 tokens), interleaved and fused gate / up rows, per-expert factors.
    #[test]
    fn moe_matches_definition() {
        let Some(be) = backend() else { return };
        // (A lane per block: rows of 8 and 40 blocks, so four row groups a warp of the gate / up
        // kernel and four experts starting 8 blocks apart in the down kernel, and the reverse.)
        for (lanes, h, mi) in [(0usize, 256usize, 256usize), (2, 256, 1280), (4, 1280, 256)] {
            moe_matches(be, lanes, h, mi, GgmlType::Q4_K);
        }
        if be.is_gb10() {
            // Both down projections used by the two-block launch
            // with the 36-block expert rows of Inkling-2-Mini.
            for kind in [GgmlType::Q5_0, GgmlType::Q8_0] {
                moe_matches(be, 2, 256, 1152, kind);
            }
        }
    }

    fn moe_matches(be: &CudaBackend, lanes: usize, h: usize, mi: usize, down_kind: GgmlType) {
        let mut e = split(Engine::bare_with(be, &[0, 6, 8, 12], lanes).unwrap());
        let (ne, k) = (16usize, 4usize);
        (e.h, e.mi, e.ne, e.k_top, e.route_scale, e.beta, e.lbeta) = (h, mi, ne, k, 2.5, 0.8, 1.5);
        let mut seed = 11u64;
        let tmax = 64;
        let mut ar = Engine::empty_arena();
        let tk = tmax * k;
        ar.logits = zeros(&e, tmax * ne);
        ar.ids = zeros(&e, tk);
        ar.wts = zeros(&e, tk);
        ar.mid = zeros(&e, tk * mi);
        ar.dmoe = zeros(&e, tk * h);
        ar.perm = zeros(&e, tk);
        ar.inv = zeros(&e, tk);
        ar.tok = zeros(&e, tk);
        ar.wrow = zeros(&e, tk);
        ar.tiles = zeros(&e, 3 * (tk / 64 + ne + 1));
        ar.ntiles = zeros(&e, 1);
        ar.cnt = zeros(&e, ne);
        let kf = e.kfuncs.clone();
        let router = rnds(ne * h, &mut seed, 0.2);
        let bias = rnds(ne, &mut seed, 0.05);
        let r_dw = e.up_f32(&router, ne, h, &kf).unwrap();
        let b_dev = e.upf(&bias).unwrap();
        let gate_kind = if down_kind == GgmlType::Q5_0 {
            GgmlType::Q4_K
        } else {
            GgmlType::Q8_0
        };
        let gus: Vec<Lin> = (0..ne).map(|_| gguf(gate_kind, 2 * mi, h, &mut seed)).collect();
        let mut dns: Vec<Lin> = (0..ne).map(|_| gguf(down_kind, h, mi, &mut seed)).collect();
        for (i, l) in dns.iter_mut().enumerate() {
            if let Weight::Gguf(m) = &mut l.w {
                m.set_factor(0.5 + 0.1 * i as f32).unwrap();
            }
        }
        let gu_dw = e.up_lins(&gus.iter().collect::<Vec<_>>(), 2 * mi, h, &kf).unwrap();
        let dn_dw = e.up_lins(&dns.iter().collect::<Vec<_>>(), h, mi, &kf).unwrap();
        let gw: Vec<Vec<f32>> = gus.iter().map(|l| dense(l, 2 * mi, h)).collect();
        let dw: Vec<Vec<f32>> = dns.iter().map(|l| dense(l, h, mi)).collect();
        for inter in [false, true] {
            for t in [2usize, 50] {
                let x = rnds(t * h, &mut seed, 1.0);
                let px = e.upf(&x).unwrap();
                let py = zeros(&e, t * h);
                e.experts(&ar, &r_dw, b_dev, &gu_dw, &dn_dw, inter, px, py, t);
                let y = down(&e, py, t * h);
                let ids = down_bytes(&e, ar.ids, t * k * 4);
                let tol = 5e-6;
                for tok in 0..t {
                    let xr = &x[tok * h..(tok + 1) * h];
                    let lg: Vec<f32> = (0..ne)
                        .map(|j| router[j * h..(j + 1) * h].iter().zip(xr).map(|(a, b)| a * b).sum())
                        .collect();
                    let routes = crate::moe::route_sigmoid(&lg, &bias, k, 2.5);
                    for (sl, &(ex, _)) in routes.iter().enumerate() {
                        let at = 4 * (tok * k + sl);
                        assert_eq!(
                            i32::from_le_bytes(ids[at..at + 4].try_into().unwrap()) as usize,
                            ex,
                            "token {tok} slot {sl}"
                        );
                    }
                    let mut yr = vec![0f64; h];
                    let mut mag = vec![0f64; h];
                    for &(ex, wt) in &routes {
                        let act: Vec<f64> = (0..mi)
                            .map(|j| {
                                let (rg, ru) = if inter { (2 * j, 2 * j + 1) } else { (j, mi + j) };
                                let dot = |r: usize| -> f64 { (0..h).map(|c| gw[ex][r * h + c] as f64 * xr[c] as f64).sum() };
                                situ(dot(rg), dot(ru), 0.8, 1.5)
                            })
                            .collect();
                        for r in 0..h {
                            for j in 0..mi {
                                let p = wt as f64 * dw[ex][r * mi + j] as f64 * act[j];
                                yr[r] += p;
                                mag[r] += p.abs();
                            }
                        }
                    }
                    for r in 0..h {
                        let got = y[tok * h + r] as f64;
                        assert!(
                            (got - yr[r]).abs() <= tol * mag[r] + 1e-5,
                            "lanes {lanes}, interleaved {inter}, {t} tokens, token {tok} row {r}: {got} against {}",
                            yr[r]
                        );
                    }
                }
            }
        }
    }

    /// Cache appends in the three formats, then the attention (relative bias, sink, window, a
    /// ring that wraps, splits of the keys) and the gated merge, against the definition over the
    /// stored keys and values.
    #[test]
    fn attention_matches_definition() {
        let Some(be) = backend() else { return };
        let e = split(Engine::bare(be, &[0]).unwrap());
        let (nh, nkv, d, dr, extent) = (24usize, 8usize, 128usize, 16usize, 1024usize);
        let (kw, w) = (nkv * d, nh * d);
        let mut seed = 5u64;
        let info = zeros(&e, 4);
        let rel = rnds(dr * extent, &mut seed, 0.5);
        let p_rel = e.upf(&rel).unwrap();
        for fmt in 0..3u32 {
            // (window, queries, position of the first): three queries on the per-query kernel, more
            // on the tiled one (`attnt_*`, tiles of 8), the model's window and extent last.
            for (window, t, t0) in [
                (0usize, 3usize, 40usize),
                (13, 3, 40),
                (0, 21, 40),
                (13, 21, 40),
                (0, 100, 40),
                (37, 100, 40),
                (1024, 200, 900),
            ] {
                let cap = 2048;
                let el = [4usize, 2, 1][fmt as usize];
                let kc = e.alloc(cap * kw * el).unwrap();
                let vc = e.alloc(cap * kw * el).unwrap();
                let ks = e.alloc(cap * kw / 32 * 4).unwrap();
                let vs = e.alloc(cap * kw / 32 * 4).unwrap();
                let store = |pos: usize, n: usize, seed: &mut u64| {
                    let kv = (e.upf(&rnds(n * kw, seed, 1.0)).unwrap(), e.upf(&rnds(n * kw, seed, 1.0)).unwrap());
                    set_info(&e, info, pos);
                    let groups = (2 * n * kw / 32) as u32;
                    e.go(
                        e.f("kv_store"),
                        (groups.div_ceil(128), 1, 1),
                        128,
                        &mut args![kv.0, kv.1, kc, vc, ks, vs, kw as u32, n as u32, cap as u32, fmt, info],
                    );
                    down(&e, kv.0, 1);
                };
                if t0 >= 20 {
                    store(0, t0 - 20, &mut seed);
                    store(t0 - 20, 20, &mut seed);
                }
                store(t0, t, &mut seed);
                set_info(&e, info, t0);
                // The stored rows, decoded.
                let decode = |c: u64, s: u64| -> Vec<f32> {
                    let raw = down_bytes(&e, c, cap * kw * el);
                    let sc = down(&e, s, cap * kw / 32);
                    (0..cap * kw)
                        .map(|i| match fmt {
                            0 => f32::from_le_bytes(raw[4 * i..4 * i + 4].try_into().unwrap()),
                            1 => half::f16::from_bits(u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]])).to_f32(),
                            _ => raw[i] as i8 as f32 * sc[i / 32],
                        })
                        .collect()
                };
                let (kd, vd) = (decode(kc, ks), decode(vc, vs));
                let q = rnds(t * w, &mut seed, 3.0);
                let r = rnds(t * nh * dr, &mut seed, 1.0);
                let sink = rnds(t * nh, &mut seed, 1.0);
                let gate = rnds(t * w, &mut seed, 2.0);
                let (pq, pr, ps, pg) = (e.upf(&q).unwrap(), e.upf(&r).unwrap(), e.upf(&sink).unwrap(), e.upf(&gate).unwrap());
                for ns in [1usize, 4] {
                    let part = zeros(&e, t * nh * ns * 130);
                    let out = zeros(&e, t * w);
                    let p = AttP {
                        q: pq,
                        r: pr,
                        kc,
                        vc,
                        ks,
                        vs,
                        rel: p_rel,
                        part,
                        info,
                        nh: nh as u32,
                        nkv: nkv as u32,
                        dr: dr as u32,
                        extent: extent as u32,
                        window: window as u32,
                        cap: cap as u32,
                        ns: ns as u32,
                        qs: w as u32,
                        rs: (nh * dr) as u32,
                        scaling: (d as f32).powf(-0.5),
                    };
                    if t >= 16 {
                        let name = format!("attnt_{}_{}", ["f32", "f16", "q8"][fmt as usize], nh / nkv);
                        let f = *e.funcs.iter().find(|(k, _)| **k == name).unwrap().1;
                        e.go(f, (nkv as u32, t.div_ceil(8) as u32, ns as u32), 128, &mut args![p, t as u32]);
                    } else {
                        e.go(e.attn_f(fmt, nh / nkv), (nkv as u32, t as u32, ns as u32), 128, &mut args![p]);
                    }
                    e.go(
                        e.f("attn_merge"),
                        (nh as u32, t as u32, 1),
                        128,
                        &mut args![part, ps, pg, out, nh as u32, ns as u32, nh as u32, w as u32],
                    );
                    let got = down(&e, out, t * w);
                    for i in 0..t {
                        let pos = t0 + i;
                        let lo = if window > 0 { (pos + 1).saturating_sub(window) } else { 0 };
                        for hh in 0..nh {
                            let g = hh / (nh / nkv);
                            let qh = &q[i * w + hh * d..i * w + (hh + 1) * d];
                            let mut sc: Vec<f64> = (lo..=pos)
                                .map(|j| {
                                    let row = (j % cap) * kw + g * d;
                                    let dot: f64 = (0..d).map(|c| qh[c] as f64 * kd[row + c] as f64).sum::<f64>() / (d as f64).sqrt();
                                    let dist = pos - j;
                                    let b: f64 = if dist < extent {
                                        (0..dr)
                                            .map(|z| r[(i * nh + hh) * dr + z] as f64 * rel[z * extent + dist] as f64)
                                            .sum()
                                    } else {
                                        0.0
                                    };
                                    dot + b
                                })
                                .collect();
                            let sk = sink[i * nh + hh] as f64;
                            let m = sc.iter().fold(sk, |a, &b| a.max(b));
                            let mut l = (sk - m).exp();
                            for v in sc.iter_mut() {
                                *v = (*v - m).exp();
                                l += *v;
                            }
                            for c in 0..d {
                                let o: f64 = (lo..=pos)
                                    .zip(&sc)
                                    .map(|(j, &pj)| pj * vd[(j % cap) * kw + g * d + c] as f64)
                                    .sum::<f64>()
                                    / l;
                                let gv = gate[i * w + hh * d + c] as f64;
                                let want = o / (1.0 + (-gv).exp());
                                let have = got[i * w + hh * d + c] as f64;
                                assert!(
                                    (have - want).abs() < 2e-6 * (1.0 + want.abs()),
                                    "format {fmt} window {window} splits {ns}, {t} queries: query {i} head {hh} dim {c}: {have} against {want}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    /// The top k is the CPU's (`route_sigmoid`) on ordinary logits, ties included, and picks k
    /// distinct valid experts whatever NaNs the logits hold.
    #[test]
    fn routing_matches_cpu_and_survives_nan() {
        let Some(be) = backend() else { return };
        let e = split(Engine::bare(be, &[0]).unwrap());
        let (ne, k, t) = (128usize, 8usize, 6usize);
        let mut seed = 9u64;
        let bias = rnds(ne, &mut seed, 0.05);
        let mut lg = rnds(t * ne, &mut seed, 3.0);
        // Token 1: ties; token 3: a few NaNs; token 4: all NaN; token 5: infinities.
        for j in 0..ne {
            lg[ne + j] = (j % 4) as f32;
        }
        for j in [3usize, 50, 90] {
            lg[3 * ne + j] = f32::NAN;
        }
        for j in 0..ne {
            lg[4 * ne + j] = f32::NAN;
        }
        lg[5 * ne + 7] = f32::INFINITY;
        lg[5 * ne + 8] = f32::NEG_INFINITY;
        let (pl, pb, ids, wts) = (e.upf(&lg).unwrap(), e.upf(&bias).unwrap(), zeros(&e, t * k), zeros(&e, t * k));
        e.go(
            e.f("route_k"),
            (ceil(t, 4), 1, 1),
            128,
            &mut args![pl, pb, ids, wts, ne as u32, k as u32, 2.5f32, t as u32],
        );
        let raw = down_bytes(&e, ids, t * k * 4);
        let got: Vec<i32> = raw.as_chunks::<4>().0.iter().map(|c| i32::from_le_bytes(*c)).collect();
        let w = down(&e, wts, t * k);
        for tok in 0..t {
            let row = &got[tok * k..(tok + 1) * k];
            let mut u: Vec<i32> = row.to_vec();
            u.sort_unstable();
            u.dedup();
            assert_eq!(u.len(), k, "token {tok}: {row:?}");
            assert!(row.iter().all(|&i| (0..ne as i32).contains(&i)), "token {tok}: {row:?}");
            if [0usize, 1, 2].contains(&tok) {
                let want = crate::moe::route_sigmoid(&lg[tok * ne..(tok + 1) * ne], &bias, k, 2.5);
                for (sl, &(ex, wt)) in want.iter().enumerate() {
                    assert_eq!(row[sl] as usize, ex, "token {tok} slot {sl}");
                    assert!(
                        (w[tok * k + sl] - wt).abs() < 1e-5,
                        "token {tok} slot {sl}: {} against {wt}",
                        w[tok * k + sl]
                    );
                }
            }
        }
    }

    /// The convolutions, the mixes, the vector post-processing and the message gate's pieces
    /// against the CPU's functions.
    #[test]
    fn small_ops_match_cpu() {
        let Some(be) = backend() else { return };
        crate::pool::init(4);
        let mut e = split(Engine::bare(be, &[0]).unwrap());
        let mut seed = 3u64;
        // Short convolutions, static and with per-token taps, over rings by position: one token
        // and seven (the decode kernel), 70 (the prefill kernels; more than the ring holds), from
        // position 100 (the ring wraps).
        let (ch, kn, groups) = (96usize, 4usize, 3usize);
        e.conv_k = kn;
        e.conv_scratch = (zeros(&e, 70 * ch), zeros(&e, 70 * ch));
        let info = zeros(&e, 4);
        for dynamic in [false, true] {
            for t in [1usize, 7, 70] {
                let pos = 100usize;
                set_info(&e, info, pos);
                let taps = rnds(kn * ch, &mut seed, 0.5);
                let mut ring = super::super::ConvRing::new(kn, ch);
                ring.rows = rnds(ring.rows.len(), &mut seed, 1.0);
                let mut x = rnds(t * ch, &mut seed, 1.0);
                let dy = rnds(t * groups * kn, &mut seed, 0.3);
                let (px, ph, pt) = (e.upf(&x).unwrap(), e.upf(&ring.rows).unwrap(), e.upf(&taps).unwrap());
                let pd = if dynamic { e.upf(&dy).unwrap() } else { 0 };
                e.sconv(px, ph, pt, pd, ch, groups, t, 0.4, info);
                let (gx, gh) = (down(&e, px, t * ch), down(&e, ph, ring.rows.len()));
                super::super::short_conv(&taps, dynamic.then_some((&dy[..], groups)), &mut ring, &mut x, ch, 0.4, pos);
                for (a, b) in gx.iter().zip(&x).chain(gh.iter().zip(&ring.rows)) {
                    assert!((a - b).abs() < 1e-5, "short conv (dynamic {dynamic}, {t} tokens): {a} against {b}");
                }
            }
        }
        // Mixes: 3 states, 3 queries, 5 tokens, and none of the states.
        let (h, t) = (256usize, 5usize);
        e.h = h;
        for ns in [0usize, 3] {
            let states: Vec<Vec<f32>> = (0..ns)
                .map(|_| {
                    let mut s = rnds(t * h, &mut seed, 1.0);
                    for r in s.chunks_mut(h) {
                        super::super::rms_unit(r, MIX_EPS);
                    }
                    s
                })
                .collect();
            let x = rnds(t * h, &mut seed, 3.0);
            let q = rnds(3 * h, &mut seed, 2.0);
            let pst: Vec<u64> = states.iter().map(|s| e.upf(s).unwrap()).collect();
            let (px, pq) = (e.upf(&x).unwrap(), e.upf(&q).unwrap());
            let outs = [zeros(&e, t * h), zeros(&e, t * h), zeros(&e, t * h)];
            e.mix(&pst, px, pq, 3, &outs, &[], t);
            let want = super::super::mix(&states, &x, &q, h);
            for (o, w) in outs.iter().zip(&want) {
                for (a, b) in down(&e, *o, t * h).iter().zip(w) {
                    assert!((a - b).abs() < 1e-5, "mix ({ns} states): {a} against {b}");
                }
            }
            // The same mixes RMS-normed with weights.
            let nws: Vec<Vec<f32>> = (0..3).map(|_| rnds(h, &mut seed, 1.0)).collect();
            let pnw: Vec<u64> = nws.iter().map(|w| e.upf(w).unwrap()).collect();
            e.mix(&pst, px, pq, 3, &outs, &pnw, t);
            for ((o, w), nw) in outs.iter().zip(&want).zip(&nws) {
                let got = down(&e, *o, t * h);
                for (gr, wr) in got.chunks(h).zip(w.chunks(h)) {
                    let r = 1.0 / (wr.iter().map(|v| v * v).sum::<f32>() / h as f32 + e.eps).sqrt();
                    for ((a, b), g) in gr.iter().zip(wr).zip(nw) {
                        assert!((a - b * r * g).abs() < 2e-5, "normed mix ({ns} states): {a} against {}", b * r * g);
                    }
                }
            }
        }
        // Scale, clip and log scaling (position 9000 against a floor of 8192); RMS norm.
        let (n, nv) = (128usize, 6usize);
        e.n_floor = 8192.0;
        let info = zeros(&e, 4);
        set_info(&e, info, 9000);
        let x = rnds(t * nv * n, &mut seed, 3.0);
        let sc = rnds(nv * n, &mut seed, 1.0);
        let (px, ps) = (e.upf(&x).unwrap(), e.upf(&sc).unwrap());
        e.vec_post(px, ps, n, nv, nv * n, t, 0, 5.0, 0.1, info);
        let got = down(&e, px, t * nv * n);
        for (i, v) in x.chunks(n).enumerate() {
            let mut v: Vec<f32> = v.iter().zip(&sc[(i % nv) * n..(i % nv + 1) * n]).map(|(a, b)| a * b).collect();
            super::super::l2_clip(&mut v, 5.0);
            let tau = (1.0 + 0.1 * ((9000 + i / nv + 1) as f64 / 8192.0).max(1.0).ln()) as f32;
            for (a, b) in got[i * n..(i + 1) * n].iter().zip(&v) {
                assert!((a - b * tau).abs() < 1e-5, "clip and scale: {a} against {}", b * tau);
            }
        }
        let px = e.upf(&x).unwrap();
        e.vec_post(px, 0, n, nv, nv * n, t, 1, 0.0, 0.0, info);
        let got = down(&e, px, t * nv * n);
        for (i, v) in x.chunks(n).enumerate() {
            let mut v = v.to_vec();
            super::super::rms_unit(&mut v, e.eps);
            for (a, b) in got[i * n..(i + 1) * n].iter().zip(&v) {
                assert!((a - b).abs() < 1e-5, "value norm: {a} against {b}");
            }
        }
        // A message gate (rank 32) against its definition.
        let r = 32usize;
        e.rank = r;
        let kf = e.kfuncs.clone();
        let (wd, wf, wg) = (
            rnds(r * 2 * h, &mut seed, 0.1),
            rnds(h * r, &mut seed, 0.3),
            rnds(h * r, &mut seed, 0.3),
        );
        let g = (
            e.up_f32(&wd, r, 2 * h, &kf).unwrap(),
            e.up_f32(&wf, h, r, &kf).unwrap(),
            e.up_f32(&wg, h, r, &kf).unwrap(),
        );
        let mut ar = Engine::empty_arena();
        (ar.cat, ar.gd, ar.gf, ar.gg) = (zeros(&e, t * 2 * h), zeros(&e, t * r), zeros(&e, t * h), zeros(&e, t * h));
        let x = rnds(t * h, &mut seed, 2.0);
        let m = rnds(t * h, &mut seed, 2.0);
        let (px, pm, po) = (e.upf(&x).unwrap(), e.upf(&m).unwrap(), zeros(&e, t * h));
        e.gate(&ar, &g, px, pm, po, t, &LoraPass::off(), &[]);
        let got = down(&e, po, t * h);
        for tok in 0..t {
            let mut cat = [&x[tok * h..(tok + 1) * h], &m[tok * h..(tok + 1) * h]].concat();
            super::super::rms_unit(&mut cat[..h], e.eps);
            super::super::rms_unit(&mut cat[h..], e.eps);
            let dd: Vec<f64> = (0..r)
                .map(|i| (0..2 * h).map(|c| wd[i * 2 * h + c] as f64 * cat[c] as f64).sum())
                .collect();
            for j in 0..h {
                let f: f64 = (0..r).map(|i| wf[j * r + i] as f64 * dd[i]).sum();
                let gn: f64 = (0..r).map(|i| wg[j * r + i] as f64 * dd[i]).sum();
                let want = (1.0 - f.tanh()) * x[tok * h + j] as f64 + gn.tanh() * m[tok * h + j] as f64;
                let have = got[tok * h + j] as f64;
                assert!((have - want).abs() < 2e-5, "gate token {tok} {j}: {have} against {want}");
            }
        }
    }
}
